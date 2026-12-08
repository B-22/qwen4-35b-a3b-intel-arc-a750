// CPU-only checks for MoeWorkerPool: bit-exactness against moe_cpu_subset_f32
// and the per-layer latency of the pool versus the OpenMP path.
#include "cpu_ops.hpp"
#include "gguf_loader.hpp"
#include "moe_bridge.hpp"
#include "quant.hpp"
#include "runtime_env.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace qwen4;

namespace {

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Rng {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(s >> 33);
    }
    float uniform() { return (static_cast<int32_t>(next() % 20001) - 10000) / 10000.0f; }
};

template <typename T>
T *alloc_aligned() {
    void * p = std::aligned_alloc(64, ((sizeof(T) + 63) / 64) * 64);
    std::memset(p, 0, ((sizeof(T) + 63) / 64) * 64);
    return static_cast<T *>(p);
}

} // namespace

int main(int argc, char ** argv) {
    const std::string model_path = argc > 1 ? argv[1]
        : model_path_from_env();
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s <model.gguf> [solo|cpu ...] (model can come from QWEN4_MODEL_PATH)\n", argv[0]);
        return 1;
    }
    std::vector<int> worker_cpus;
    for (int i = 2; i < argc; ++i) worker_cpus.push_back(std::atoi(argv[i]));
    if (argc <= 2) {
        cpu_set_t allowed;
        if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
            worker_cpus = available_core_cpus(allowed);
            if (!worker_cpus.empty()) worker_cpus.erase(worker_cpus.begin());
            if (worker_cpus.size() > static_cast<size_t>(MoeWorkerPool::max_workers())) {
                worker_cpus.resize(MoeWorkerPool::max_workers());
            }
        }
    }
    if (argc > 2 && std::string(argv[2]) == "solo") worker_cpus.clear();

    Qwen4Weights weights;
    std::string err;
    omp_set_num_threads(omp_get_num_procs());
    if (!load_qwen4_gguf(model_path, weights, err)) {
        std::fprintf(stderr, "Failed loading weights: %s\n", err.c_str());
        return 1;
    }

    MoeWorkerPool pool;
    if (!pool.start(weights, worker_cpus, err)) {
        std::fprintf(stderr, "pool start failed: %s\n", err.c_str());
        return 1;
    }
    pool.set_spin_us(2000000);

    auto * db = alloc_aligned<MoeDoorbell>();
    auto * out = alloc_aligned<MoeCpuOut>();
    std::vector<float> ref_y(BRIDGE_MAX_ROWS * D_MODEL);
    Rng rng{12345};
    bool all_ok = true;

    // 1. Exactness over random miss patterns (rows, miss counts, layers).
    for (int trial = 0; trial < 160; ++trial) {
        const int n_rows = 1 + (trial % 2);
        const int32_t il = (trial * 7) % N_LAYERS;
        const auto & lw = weights.layers[il];
        for (int r = 0; r < n_rows; ++r) {
            for (int i = 0; i < D_MODEL; ++i) db->x[r][i] = rng.uniform();
            const int nm = static_cast<int>(rng.next() % (N_EXPERTS_USED + 1));
            bool used[N_EXPERTS] = {};
            float wsum = 0.0f;
            for (int k = 0; k < nm; ++k) {
                int32_t e;
                do { e = static_cast<int32_t>(rng.next() % N_EXPERTS); } while (used[e]);
                used[e] = true;
                db->miss_ids[r][k] = e;
                const float wv = 0.05f + 0.95f * (static_cast<float>(rng.next() % 1000) / 1000.0f);
                db->miss_w[r][k] = wv;
                wsum += wv;
            }
            for (int k = 0; k < nm; ++k) db->miss_w[r][k] /= wsum;
            db->n_miss[r] = nm;
        }
        db->seq = static_cast<uint32_t>(trial + 1);
        std::atomic_ref<uint32_t>(out->seq).store(0);

        for (int r = 0; r < n_rows; ++r) {
            std::memset(ref_y.data() + r * D_MODEL, 0, D_MODEL * sizeof(float));
            moe_cpu_subset_f32(lw, db->x[r], db->miss_ids[r], db->miss_w[r], db->n_miss[r],
                               ref_y.data() + r * D_MODEL);
        }
        if (!pool.run(lw, db, out, n_rows)) {
            std::printf("[FAIL] trial %d: pool reported an error\n", trial);
            all_ok = false;
            continue;
        }
        int mismatches = 0;
        double max_abs = 0.0;
        int64_t total_miss = 0;
        for (int r = 0; r < n_rows; ++r) {
            total_miss += db->n_miss[r];
            for (int i = 0; i < D_MODEL; ++i) {
                const float a = ref_y[r * D_MODEL + i];
                const float b = out->y[r][i];
                if (std::memcmp(&a, &b, sizeof(float)) != 0 && !(std::isnan(a) && std::isnan(b))) ++mismatches;
                max_abs = std::max<double>(max_abs, std::abs(static_cast<double>(a) - b));
            }
        }
        if (total_miss == 0 && std::atomic_ref<uint32_t>(out->seq).load() != db->seq) {
            std::printf("[FAIL] trial %d: zero-miss job did not publish\n", trial);
            all_ok = false;
        }
        // Zero-miss jobs leave y untouched (the GPU is told not to add it).
        if (mismatches != 0 && total_miss != 0) {
            std::printf("[FAIL] trial %d: rows=%d misses=%d mismatches=%d max_abs=%.3e\n",
                        trial, n_rows, static_cast<int>(total_miss), mismatches, max_abs);
            if (std::getenv("MOE_BRIDGE_DEBUG")) {
                int shown = 0;
                for (int r = 0; r < n_rows && shown < 24; ++r) {
                    for (int i = 0; i < D_MODEL && shown < 24; ++i) {
                        const float a = ref_y[r * D_MODEL + i];
                        const float b = out->y[r][i];
                        if (std::memcmp(&a, &b, sizeof(float)) != 0) {
                            std::printf("    row %d idx %4d (task %2d) ref %.6f got %.6f |", r, i, i / 64, a, b);
                            for (int k = 0; k < db->n_miss[r]; ++k) std::printf(" %d", db->miss_ids[r][k]);
                            std::printf("\n");
                            ++shown;
                        }
                    }
                }
            }
            all_ok = false;
        }
    }
    std::printf("%s exactness: 160 random jobs vs moe_cpu_subset_f32 (jobs=%llu experts=%llu)\n",
                all_ok ? "[PASS]" : "[FAIL]",
                static_cast<unsigned long long>(pool.jobs_done()),
                static_cast<unsigned long long>(pool.experts_done()));

    // 1b. The two-token row kernel must be bit-identical to two separate calls even when
    // the two rows share experts (the dedup path reads each shared weight row once).
    {
        const int32_t il = 5;
        const auto & lw = weights.layers[il];
        std::vector<float> x0(D_MODEL), x1(D_MODEL);
        std::vector<float> ref0(D_MODEL), ref1(D_MODEL), got0(D_MODEL), got1(D_MODEL);
        bool rows_ok = true;
        for (int trial = 0; trial < 40; ++trial) {
            for (int i = 0; i < D_MODEL; ++i) {
                x0[i] = rng.uniform();
                x1[i] = rng.uniform();
            }
            int32_t ids0[N_EXPERTS_USED], ids1[N_EXPERTS_USED];
            float w0[N_EXPERTS_USED], w1[N_EXPERTS_USED];
            int32_t n0 = 1 + static_cast<int32_t>(rng.next() % N_EXPERTS_USED);
            int32_t n1 = 1 + static_cast<int32_t>(rng.next() % N_EXPERTS_USED);
            bool used0[N_EXPERTS] = {}, used1[N_EXPERTS] = {};
            float sw0 = 0.0f, sw1 = 0.0f;
            for (int k = 0; k < n0; ++k) {
                int32_t e;
                do { e = static_cast<int32_t>(rng.next() % N_EXPERTS); } while (used0[e]);
                used0[e] = true;
                ids0[k] = e;
                w0[k] = 0.05f + 0.95f * (static_cast<float>(rng.next() % 1000) / 1000.0f);
                sw0 += w0[k];
            }
            for (int k = 0; k < n1; ++k) {
                int32_t e;
                if (k < n0) {
                    e = ids0[k];
                } else {
                    do { e = static_cast<int32_t>(rng.next() % N_EXPERTS); } while (used1[e]);
                }
                used1[e] = true;
                ids1[k] = e;
                w1[k] = 0.05f + 0.95f * (static_cast<float>(rng.next() % 1000) / 1000.0f);
                sw1 += w1[k];
            }
            for (int k = 0; k < n0; ++k) w0[k] /= sw0;
            for (int k = 0; k < n1; ++k) w1[k] /= sw1;

            std::fill(ref0.begin(), ref0.end(), 0.0f);
            std::fill(ref1.begin(), ref1.end(), 0.0f);
            moe_cpu_subset_f32(lw, x0.data(), ids0, w0, n0, ref0.data());
            moe_cpu_subset_f32(lw, x1.data(), ids1, w1, n1, ref1.data());

            int32_t ids[2 * N_EXPERTS_USED], tok[2 * N_EXPERTS_USED];
            float w[2 * N_EXPERTS_USED];
            for (int k = 0; k < n0; ++k) { ids[k] = ids0[k]; tok[k] = 0; w[k] = w0[k]; }
            for (int k = 0; k < n1; ++k) { ids[n0 + k] = ids1[k]; tok[n0 + k] = 1; w[n0 + k] = w1[k]; }
            std::fill(got0.begin(), got0.end(), 0.0f);
            std::fill(got1.begin(), got1.end(), 0.0f);
            const float * xs[2] = {x0.data(), x1.data()};
            float * outs[2] = {got0.data(), got1.data()};
            moe_cpu_subset_rows_f32(lw, xs, 2, ids, tok, w, n0 + n1, outs);

            int mism = 0;
            for (int i = 0; i < D_MODEL; ++i) {
                if (std::memcmp(&ref0[i], &got0[i], sizeof(float)) != 0) ++mism;
                if (std::memcmp(&ref1[i], &got1[i], sizeof(float)) != 0) ++mism;
            }
            if (mism) {
                std::printf("[FAIL] two-token row kernel trial %d: n0=%d n1=%d mismatches=%d\n",
                            trial, n0, n1, mism);
                rows_ok = false;
                break;
            }
        }
        std::printf("%s two-token row kernel vs two separate calls (40 trials)\n",
                    rows_ok ? "[PASS]" : "[FAIL]");
        all_ok = all_ok && rows_ok;
    }

    // 1c. CPU latency of the two-token row kernel with four shared experts.  The weights are
    // rotated so every run reads cold bytes; the pool workers are parked for the measurement.
    {
        pool.suspend();
        omp_set_num_threads(omp_get_num_procs());
        const int32_t il = 5;
        const auto & lw = weights.layers[il];
        std::vector<float> x0(D_MODEL), x1(D_MODEL), o0(D_MODEL), o1(D_MODEL);
        int32_t ids0[N_EXPERTS_USED], ids1[N_EXPERTS_USED];
        float w0[N_EXPERTS_USED], w1[N_EXPERTS_USED];
        int32_t ids[2 * N_EXPERTS_USED], tok[2 * N_EXPERTS_USED];
        float w[2 * N_EXPERTS_USED];
        auto fill = [&](int run) {
            for (int i = 0; i < D_MODEL; ++i) {
                x0[i] = rng.uniform();
                x1[i] = rng.uniform();
            }
            const int32_t base = (run * 13) % (N_EXPERTS - 16);
            for (int k = 0; k < 8; ++k) ids0[k] = base + k;
            for (int k = 0; k < 4; ++k) ids1[k] = base + k;       // four shared
            for (int k = 4; k < 8; ++k) ids1[k] = base + 4 + k;   // four row-1 only
            for (int k = 0; k < 8; ++k) {
                w0[k] = 1.0f / 8.0f;
                w1[k] = 1.0f / 8.0f;
                ids[k] = ids0[k]; tok[k] = 0; w[k] = w0[k];
                ids[8 + k] = ids1[k]; tok[8 + k] = 1; w[8 + k] = w1[k];
            }
        };
        auto run_two = [&]() {
            std::fill(o0.begin(), o0.end(), 0.0f);
            std::fill(o1.begin(), o1.end(), 0.0f);
            moe_cpu_subset_f32(lw, x0.data(), ids0, w0, 8, o0.data());
            moe_cpu_subset_f32(lw, x1.data(), ids1, w1, 8, o1.data());
        };
        auto run_dedup = [&]() {
            std::fill(o0.begin(), o0.end(), 0.0f);
            std::fill(o1.begin(), o1.end(), 0.0f);
            const float * xs[2] = {x0.data(), x1.data()};
            float * outs[2] = {o0.data(), o1.data()};
            moe_cpu_subset_rows_f32(lw, xs, 2, ids, tok, w, 16, outs);
        };
        for (int i = 0; i < 8; ++i) { fill(i); run_two(); fill(i); run_dedup(); }
        const int RUNS = 64;
        std::vector<double> t_two, t_dedup;
        for (int rep = 0; rep < 2; ++rep) {
            for (int run = 0; run < RUNS / 2; ++run) {
                const int r = rep * RUNS / 2 + run;
                fill(r);
                const double a = now_us();
                run_two();
                t_two.push_back(now_us() - a);
                fill(r);
                const double b = now_us();
                run_dedup();
                t_dedup.push_back(now_us() - b);
            }
        }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::printf("two-token CPU experts: separate %.1f us, dedup %.1f us (%.1f%%)\n",
                    med(t_two), med(t_dedup), 100.0 * (med(t_two) / med(t_dedup) - 1.0));
        pool.resume();
    }

    // 2. Latency: one layer's misses, pool (workers + main) versus OpenMP.
    const int32_t il = 5;
    const auto & lw = weights.layers[il];
    std::printf("%-10s %6s %12s %12s\n", "path", "misses", "us/layer", "us/expert");
    for (int nm = 1; nm <= 8; nm *= 2) {
        for (int i = 0; i < D_MODEL; ++i) db->x[0][i] = rng.uniform();
        std::vector<int32_t> ids_pool(256);
        std::iota(ids_pool.begin(), ids_pool.end(), 0);
        std::vector<float> wv(nm, 1.0f / nm);
        // Rotate through many experts so every run reads cold weight bytes.
        auto pick = [&](int run, int k) {
            return ((run * 37 + k * 61) * 7 + il * 13) % N_EXPERTS;
        };
        auto fill = [&](int run) {
            bool used[N_EXPERTS] = {};
            int n = 0;
            for (int k = 0; k < nm; ++k) {
                int32_t e = pick(run, k);
                while (used[e]) e = (e + 1) % N_EXPERTS;
                used[e] = true;
                db->miss_ids[0][n++] = e;
            }
            for (int k = 0; k < n; ++k) db->miss_w[0][k] = 1.0f / n;
            db->n_miss[0] = n;
        };
        const int RUNS = 128;
        std::vector<double> t_pool, t_omp;
        // Pool runs with the workers hot (no suspend/resume in between), then the
        // OpenMP path with the pool parked.
        for (int rep = 0; rep < 2; ++rep) {
            for (int run = 0; run < RUNS / 2; ++run) {
                fill(run);
                const double t0 = now_us();
                db->seq = static_cast<uint32_t>(run + 1000);
                pool.run(lw, db, out, 1);
                t_pool.push_back(now_us() - t0);
            }
        }
        for (int run = 0; run < 8; ++run) {
            fill(run);
            db->seq = static_cast<uint32_t>(run + 2000);
            pool.run(lw, db, out, 1); // warm the pages used by the OMP arm
        }
        pool.suspend();
        for (int rep = 0; rep < 2; ++rep) {
            for (int run = 0; run < RUNS / 2; ++run) {
                fill(run);
                const double t1 = now_us();
                std::memset(ref_y.data(), 0, D_MODEL * sizeof(float));
                moe_cpu_subset_f32(lw, db->x[0], db->miss_ids[0], db->miss_w[0], db->n_miss[0], ref_y.data());
                t_omp.push_back(now_us() - t1);
            }
        }
        pool.resume();
        auto med = [](std::vector<double> & v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double mp = med(t_pool);
        const double mo = med(t_omp);
        std::printf("%-10s %6d %12.1f %12.1f   (min %.1f p90 %.1f)\n", "pool", nm, mp, mp / nm,
                    *std::min_element(t_pool.begin(), t_pool.end()), t_pool[t_pool.size() * 9 / 10]);
        std::printf("%-10s %6d %12.1f %12.1f   (min %.1f p90 %.1f)\n", "omp", nm, mo, mo / nm,
                    *std::min_element(t_omp.begin(), t_omp.end()), t_omp[t_omp.size() * 9 / 10]);
    }

    // 3. suspend/resume sanity: a solo job while suspended must still complete.
    pool.suspend();
    db->n_miss[0] = 2;
    db->miss_ids[0][0] = 11;
    db->miss_ids[0][1] = 200;
    db->miss_w[0][0] = 0.5f;
    db->miss_w[0][1] = 0.5f;
    db->seq = 777;
    const bool solo_ok = pool.run(lw, db, out, 1);
    pool.resume();
    db->seq = 778;
    const bool resumed_ok = pool.run(lw, db, out, 1);
    std::printf("%s suspend/resume: solo=%s resumed=%s\n", (solo_ok && resumed_ok) ? "[PASS]" : "[FAIL]",
                solo_ok ? "ok" : "FAIL", resumed_ok ? "ok" : "FAIL");
    pool.stop();
    std::free(db);
    std::free(out);
    return (all_ok && solo_ok && resumed_ok) ? 0 : 1;
}
