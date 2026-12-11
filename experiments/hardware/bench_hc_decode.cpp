// ============================================================================
// bench_hc_decode.cpp -- Accuracy verification & cold-L2 microbenchmark for
// Qwen4-35B-A3B HC Decode (NT=2, 81 calls/step) and PLE wait-copy on Arc A750.
//
// Compile & run on A750:
//   icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device acm-g10" \
//        experiments/hardware/bench_hc_decode.cpp -o /tmp/bench_hc_decode
//   ONEAPI_DEVICE_SELECTOR=level_zero:gpu /tmp/bench_hc_decode
// ============================================================================
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../../src/hc_dec_fast.hpp"
#include "../../src/hcnext.hpp"

using namespace qwen4;
using namespace qwen4::gpu;
using namespace qwen4::gpu::hcdec;

static double bench_median_us(sycl::queue & q, int warmup, int samples, int iters, auto fn) {
    for (int i = 0; i < warmup; ++i) fn(i);
    q.wait_and_throw();
    std::vector<double> ts;
    ts.reserve(samples);
    for (int s = 0; s < samples; ++s) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn(s * iters + i);
        q.wait_and_throw();
        const auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
};

static ErrStats compare_vec(const std::vector<float> & a, const std::vector<float> & b) {
    double ma = 0.0, num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double da = a[i], db = b[i], d = std::fabs(da - db);
        if (d > ma) ma = d;
        num += d * d;
        den += db * db;
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    return {ma, std::sqrt(num / std::max(den, 1e-30)), dot / std::sqrt(std::max(na * nb, 1e-60))};
}

// CPU reference for Q8_0 SoA x BlockQ8_1 (exact integer dot + silu / inject)
static void cpu_hc_down_q8_ref(
        const uint8_t * w_soa, int32_t down_rows, const BlockQ8_1 * xn_q8,
        float * lo_silu, float * inject_out) {
    constexpr int K = HC_DIM, NB = K / 32;
    const uint8_t * qs = w_soa;
    const sycl::half * ds = reinterpret_cast<const sycl::half *>(w_soa + q8soa::soa_d_offset(K, down_rows));
    for (int r = 0; r < down_rows; ++r) {
        double sum = 0.0;
        const int8_t * rq = reinterpret_cast<const int8_t *>(qs + static_cast<size_t>(r) * K);
        const sycl::half * rd = ds + static_cast<size_t>(r) * NB;
        for (int b = 0; b < NB; ++b) {
            int32_t idot = 0;
            const int8_t * xq = reinterpret_cast<const int8_t *>(xn_q8[b].qs);
            for (int i = 0; i < 32; ++i) idot += static_cast<int32_t>(rq[b * 32 + i]) * static_cast<int32_t>(xq[i]);
            sum += static_cast<double>(static_cast<float>(rd[b]) * xn_q8[b].d) * static_cast<double>(idot);
        }
        const float v = static_cast<float>(sum) * (1.0f / static_cast<float>(HC_MULT));
        if (r < HC_LOW_RANK) {
            lo_silu[r] = v / (1.0f + std::exp(-v));
        } else {
            inject_out[r - HC_LOW_RANK] = v;
        }
    }
}

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    constexpr int32_t NT = 2;
    constexpr int32_t DOWN_ROWS = HC_DOWN_INJ_ROWS; // 260
    constexpr int32_t NB_DOWN   = HC_DIM / 32;      // 256
    constexpr size_t  AOS_DOWN_BYTES = static_cast<size_t>(DOWN_ROWS) * NB_DOWN * 36;
    const size_t      SOA_DOWN_BYTES = q8soa::soa_total_bytes(HC_DIM, DOWN_ROWS);
    constexpr size_t  UP_Q6K_BYTES   = static_cast<size_t>(HC_DIM) * 212;
    constexpr int     N_SLOTS        = 12; // 12 * 2.4 MB = 28.8 MB > 16 MB L2 (cold weight streaming)

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<int> id(-120, 120);

    // Host test tensors
    std::vector<float> h_res_init(NT * HC_DIM), h_block(NT * D_MODEL), h_extra(NT * D_MODEL);
    std::vector<float> h_inj(NT * HC_MULT), h_norm(HC_DIM);
    for (auto & v : h_res_init) v = nd(rng);
    for (auto & v : h_block)    v = nd(rng);
    for (auto & v : h_extra)    v = nd(rng);
    for (auto & v : h_inj)      v = nd(rng);
    for (auto & v : h_norm)     v = 0.8f + 0.2f * nd(rng);

    // Synthetic device-padded Q8_0 AoS w_down (36 B/blk) + lossless SoA repack
    std::vector<uint8_t> h_w_down_aos(AOS_DOWN_BYTES, 0);
    for (int32_t r = 0; r < DOWN_ROWS; ++r) {
        for (int32_t b = 0; b < NB_DOWN; ++b) {
            uint8_t * bp = h_w_down_aos.data() + (static_cast<size_t>(r) * NB_DOWN + b) * 36;
            const sycl::half d = sycl::half(0.01f + 0.005f * std::fabs(nd(rng)));
            std::memcpy(bp, &d, 2);
            for (int i = 0; i < 32; ++i) bp[4 + i] = static_cast<uint8_t>(static_cast<int8_t>(id(rng)));
        }
    }
    std::vector<uint8_t> h_w_down_soa(SOA_DOWN_BYTES, 0);
    repack_dev_q8_0_to_soa(h_w_down_aos.data(), HC_DIM, DOWN_ROWS, h_w_down_soa.data());

    // Synthetic Q6_K w_up
    std::vector<uint8_t> h_w_up(UP_Q6K_BYTES, 0x33);
    for (int32_t r = 0; r < HC_DIM; ++r) {
        const sycl::half d = sycl::half(0.01f);
        std::memcpy(h_w_up.data() + static_cast<size_t>(r) * 212 + 208, &d, 2);
    }

    // Device allocations
    float * d_res_ref   = sycl::malloc_device<float>(NT * HC_DIM, q);
    float * d_res_new   = sycl::malloc_device<float>(NT * HC_DIM, q);
    float * d_block     = sycl::malloc_device<float>(NT * D_MODEL, q);
    float * d_extra     = sycl::malloc_device<float>(NT * D_MODEL, q);
    float * d_inj       = sycl::malloc_device<float>(NT * HC_MULT, q);
    float * d_norm      = sycl::malloc_device<float>(HC_DIM, q);
    float * d_xn_ref    = sycl::malloc_device<float>(NT * HC_DIM, q);
    float * d_xn_new    = sycl::malloc_device<float>(NT * HC_DIM, q);
    BlockQ8_1 * d_xn_q8 = sycl::malloc_device<BlockQ8_1>(NT * NB_DOWN, q);
    float * d_lo_ref    = sycl::malloc_device<float>(NT * HC_LOW_RANK, q);
    float * d_lo_new    = sycl::malloc_device<float>(NT * HC_LOW_RANK, q);
    float * d_inj_ref   = sycl::malloc_device<float>(NT * HC_MULT, q);
    float * d_inj_new   = sycl::malloc_device<float>(NT * HC_MULT, q);
    float * d_mixed     = sycl::malloc_device<float>(NT * D_MODEL, q);
    BlockQ8_1 * d_mixq8 = sycl::malloc_device<BlockQ8_1>(NT * (D_MODEL / 32), q);

    uint8_t * d_w_down_aos_ring = sycl::malloc_device<uint8_t>(N_SLOTS * AOS_DOWN_BYTES, q);
    uint8_t * d_w_down_soa_ring = sycl::malloc_device<uint8_t>(N_SLOTS * SOA_DOWN_BYTES, q);
    uint8_t * d_w_up_ring       = sycl::malloc_device<uint8_t>(N_SLOTS * UP_Q6K_BYTES, q);

    q.memcpy(d_res_ref, h_res_init.data(), NT * HC_DIM * sizeof(float));
    q.memcpy(d_res_new, h_res_init.data(), NT * HC_DIM * sizeof(float));
    q.memcpy(d_block, h_block.data(), NT * D_MODEL * sizeof(float));
    q.memcpy(d_extra, h_extra.data(), NT * D_MODEL * sizeof(float));
    q.memcpy(d_inj, h_inj.data(), NT * HC_MULT * sizeof(float));
    q.memcpy(d_norm, h_norm.data(), HC_DIM * sizeof(float));
    for (int s = 0; s < N_SLOTS; ++s) {
        q.memcpy(d_w_down_aos_ring + s * AOS_DOWN_BYTES, h_w_down_aos.data(), AOS_DOWN_BYTES);
        q.memcpy(d_w_down_soa_ring + s * SOA_DOWN_BYTES, h_w_down_soa.data(), SOA_DOWN_BYTES);
        q.memcpy(d_w_up_ring       + s * UP_Q6K_BYTES,   h_w_up.data(),       UP_Q6K_BYTES);
    }
    q.wait_and_throw();

    // ---- 1. Accuracy Verification ----
    std::printf("\n=== 1. Accuracy Verification ===\n");
    hcfast::launch_hc_combine_rmsnorm_f32_batch<2>(q, d_res_ref, d_block, d_extra, d_inj, d_norm, d_xn_ref);
    launch_hc_combine_rmsnorm_q8_batch<2, 512>(q, d_res_new, d_block, d_extra, d_inj, d_norm, d_xn_new, d_xn_q8);
    q.wait_and_throw();

    std::vector<float> h_xn_ref(NT * HC_DIM), h_xn_new(NT * HC_DIM);
    std::vector<BlockQ8_1> h_xn_q8(NT * NB_DOWN);
    q.memcpy(h_xn_ref.data(), d_xn_ref, NT * HC_DIM * sizeof(float));
    q.memcpy(h_xn_new.data(), d_xn_new, NT * HC_DIM * sizeof(float));
    q.memcpy(h_xn_q8.data(),  d_xn_q8,  NT * NB_DOWN * sizeof(BlockQ8_1));
    q.wait_and_throw();
    auto e_xn = compare_vec(h_xn_new, h_xn_ref);
    std::printf("combine_rmsnorm_q8<2,512> xn vs baseline: max_abs=%.3e rel_l2=%.3e cos=%.9f\n",
                e_xn.max_abs, e_xn.rel_l2, e_xn.cos_sim);

    // Reference hc_down (AoS FP32 WG=256)
    hcfast::launch_hc_down_f32_t2(q, d_w_down_aos_ring, DOWN_ROWS, true,
                                  d_xn_ref, d_xn_ref + HC_DIM,
                                  d_lo_ref, d_lo_ref + HC_LOW_RANK,
                                  d_inj_ref, d_inj_ref + HC_MULT);
    q.wait_and_throw();
    std::vector<float> h_lo_ref(NT * HC_LOW_RANK), h_inj_ref(NT * HC_MULT);
    q.memcpy(h_lo_ref.data(), d_lo_ref, NT * HC_LOW_RANK * sizeof(float));
    q.memcpy(h_inj_ref.data(), d_inj_ref, NT * HC_MULT * sizeof(float));
    q.wait_and_throw();

    // Test AoS FP32 WG=512
    launch_hc_down_f32_t2_wg512(q, d_w_down_aos_ring, DOWN_ROWS, true,
                                d_xn_ref, d_xn_ref + HC_DIM,
                                d_lo_new, d_lo_new + HC_LOW_RANK,
                                d_inj_new, d_inj_new + HC_MULT);
    q.wait_and_throw();
    std::vector<float> h_lo_new(NT * HC_LOW_RANK), h_inj_new(NT * HC_MULT);
    q.memcpy(h_lo_new.data(), d_lo_new, NT * HC_LOW_RANK * sizeof(float));
    q.memcpy(h_inj_new.data(), d_inj_new, NT * HC_MULT * sizeof(float));
    q.wait_and_throw();
    auto e_wg512 = compare_vec(h_lo_new, h_lo_ref);
    std::printf("hc_down_f32_t2_wg512 vs baseline:         max_abs=%.3e rel_l2=%.3e cos=%.9f\n",
                e_wg512.max_abs, e_wg512.rel_l2, e_wg512.cos_sim);

    // Test Q8_0 SoA + dp4a_ss
    launch_hc_down_q8_soa_t2<256, 8>(q, d_w_down_soa_ring, DOWN_ROWS, true,
                                     d_xn_q8, d_xn_q8 + NB_DOWN,
                                     d_lo_new, d_lo_new + HC_LOW_RANK,
                                     d_inj_new, d_inj_new + HC_MULT);
    q.wait_and_throw();
    q.memcpy(h_lo_new.data(), d_lo_new, NT * HC_LOW_RANK * sizeof(float));
    q.memcpy(h_inj_new.data(), d_inj_new, NT * HC_MULT * sizeof(float));
    q.wait_and_throw();

    std::vector<float> h_lo_cpu_q8(NT * HC_LOW_RANK), h_inj_cpu_q8(NT * HC_MULT);
    for (int t = 0; t < NT; ++t) {
        cpu_hc_down_q8_ref(h_w_down_soa.data(), DOWN_ROWS, h_xn_q8.data() + t * NB_DOWN,
                           h_lo_cpu_q8.data() + t * HC_LOW_RANK, h_inj_cpu_q8.data() + t * HC_MULT);
    }
    auto e_soa_exact = compare_vec(h_lo_new, h_lo_cpu_q8);
    auto e_soa_f32   = compare_vec(h_lo_new, h_lo_ref);
    auto e_inj_f32   = compare_vec(h_inj_new, h_inj_ref);
    std::printf("hc_down_q8_soa_t2 vs CPU Q8 exact:        max_abs=%.3e rel_l2=%.3e cos=%.9f\n",
                e_soa_exact.max_abs, e_soa_exact.rel_l2, e_soa_exact.cos_sim);
    std::printf("hc_down_q8_soa_t2 vs FP32 baseline (lo):  max_abs=%.3e rel_l2=%.3e cos=%.9f\n",
                e_soa_f32.max_abs, e_soa_f32.rel_l2, e_soa_f32.cos_sim);
    std::printf("hc_down_q8_soa_t2 vs FP32 baseline (inj): max_abs=%.3e rel_l2=%.3e cos=%.9f\n",
                e_inj_f32.max_abs, e_inj_f32.rel_l2, e_inj_f32.cos_sim);

    // Test PLE wait-copy
    float * h_ple_pin = sycl::malloc_host<float>(2 * PLE_EMB_DIM, q);
    uint32_t * h_ple_flag = sycl::malloc_host<uint32_t>(16, q);
    float * d_ple_emb = sycl::malloc_device<float>(2 * PLE_EMB_DIM, q);
    for (int i = 0; i < 2 * PLE_EMB_DIM; ++i) h_ple_pin[i] = static_cast<float>(i) * 0.001f;
    h_ple_flag[0] = 1u;
    launch_ple_wait_copy_t2(q, d_ple_emb, h_ple_pin, h_ple_flag, 100000u);
    q.wait_and_throw();
    std::vector<float> h_ple_chk(2 * PLE_EMB_DIM);
    q.memcpy(h_ple_chk.data(), d_ple_emb, 2 * PLE_EMB_DIM * sizeof(float)).wait_and_throw();
    double ple_err = 0.0;
    for (int i = 0; i < 2 * PLE_EMB_DIM; ++i) ple_err = std::max(ple_err, std::fabs(double(h_ple_chk[i]) - h_ple_pin[i]));
    std::printf("ple_wait_copy_t2 max_abs=%.3e\n", ple_err);

    // ---- 2. Cold-L2 Performance Benchmark (NT=2, 81 calls/step equivalent) ----
    std::printf("\n=== 2. Performance Benchmark (Cold-L2 Ring=%d, 81x/step) ===\n", N_SLOTS);
    const double t_comb_base = bench_median_us(q, 20, 15, 24, [&](int) {
        hcfast::launch_hc_combine_rmsnorm_f32_batch<2>(q, d_res_ref, d_block, nullptr, d_inj, d_norm, d_xn_ref);
    });
    const double t_comb_q8_256 = bench_median_us(q, 20, 15, 24, [&](int) {
        launch_hc_combine_rmsnorm_q8_batch<2, 256>(q, d_res_new, d_block, nullptr, d_inj, d_norm, d_xn_new, d_xn_q8);
    });
    const double t_comb_q8_512 = bench_median_us(q, 20, 15, 24, [&](int) {
        launch_hc_combine_rmsnorm_q8_batch<2, 512>(q, d_res_new, d_block, nullptr, d_inj, d_norm, d_xn_new, d_xn_q8);
    });

    const double t_down_base = bench_median_us(q, 24, 15, 24, [&](int i) {
        const uint8_t * w = d_w_down_aos_ring + (i % N_SLOTS) * AOS_DOWN_BYTES;
        hcfast::launch_hc_down_f32_t2(q, w, DOWN_ROWS, true, d_xn_ref, d_xn_ref + HC_DIM,
                                      d_lo_ref, d_lo_ref + HC_LOW_RANK, d_inj_ref, d_inj_ref + HC_MULT);
    });
    const double t_down_wg512 = bench_median_us(q, 24, 15, 24, [&](int i) {
        const uint8_t * w = d_w_down_aos_ring + (i % N_SLOTS) * AOS_DOWN_BYTES;
        launch_hc_down_f32_t2_wg512(q, w, DOWN_ROWS, true, d_xn_ref, d_xn_ref + HC_DIM,
                                    d_lo_new, d_lo_new + HC_LOW_RANK, d_inj_new, d_inj_new + HC_MULT);
    });
    const double t_down_soa_256_4 = bench_median_us(q, 24, 15, 24, [&](int i) {
        const uint8_t * w = d_w_down_soa_ring + (i % N_SLOTS) * SOA_DOWN_BYTES;
        launch_hc_down_q8_soa_t2<256, 4>(q, w, DOWN_ROWS, true, d_xn_q8, d_xn_q8 + NB_DOWN,
                                         d_lo_new, d_lo_new + HC_LOW_RANK, d_inj_new, d_inj_new + HC_MULT);
    });
    const double t_down_soa_256_8 = bench_median_us(q, 24, 15, 24, [&](int i) {
        const uint8_t * w = d_w_down_soa_ring + (i % N_SLOTS) * SOA_DOWN_BYTES;
        launch_hc_down_q8_soa_t2<256, 8>(q, w, DOWN_ROWS, true, d_xn_q8, d_xn_q8 + NB_DOWN,
                                         d_lo_new, d_lo_new + HC_LOW_RANK, d_inj_new, d_inj_new + HC_MULT);
    });
    const double t_down_soa_512_8 = bench_median_us(q, 24, 15, 24, [&](int i) {
        const uint8_t * w = d_w_down_soa_ring + (i % N_SLOTS) * SOA_DOWN_BYTES;
        launch_hc_down_q8_soa_t2<512, 8>(q, w, DOWN_ROWS, true, d_xn_q8, d_xn_q8 + NB_DOWN,
                                         d_lo_new, d_lo_new + HC_LOW_RANK, d_inj_new, d_inj_new + HC_MULT);
    });
    const double t_down_soa_512_16 = bench_median_us(q, 24, 15, 24, [&](int i) {
        const uint8_t * w = d_w_down_soa_ring + (i % N_SLOTS) * SOA_DOWN_BYTES;
        launch_hc_down_q8_soa_t2<512, 16>(q, w, DOWN_ROWS, true, d_xn_q8, d_xn_q8 + NB_DOWN,
                                          d_lo_new, d_lo_new + HC_LOW_RANK, d_inj_new, d_inj_new + HC_MULT);
    });
    const double t_up_base = bench_median_us(q, 24, 15, 24, [&](int i) {
        const uint8_t * w = d_w_up_ring + (i % N_SLOTS) * UP_Q6K_BYTES;
        hcnext::launch_hc_up_stream_mix_f32<GGMLType::Q6_K, 2>(q, w, d_lo_ref, d_xn_ref, d_mixed, d_mixq8);
    });
    const double t_ple_wc = bench_median_us(q, 20, 15, 48, [&](int) {
        launch_ple_wait_copy_t2(q, d_ple_emb, h_ple_pin, h_ple_flag, 100000u);
    });

    auto p_row = [](const char * name, double us, double bytes) {
        const double gbps = (bytes > 0.0) ? (bytes / (us * 1e3)) : 0.0;
        std::printf("%-32s %7.2f us/call | %6.3f ms (81x) | %6.1f GB/s\n", name, us, us * 81e-3, gbps);
    };
    p_row("combine_rmsnorm (base WG=256)",   t_comb_base,      176.0 * 1024.0);
    p_row("combine_rmsnorm_q8 (WG=256)",     t_comb_q8_256,    196.0 * 1024.0);
    p_row("combine_rmsnorm_q8 (WG=512)",     t_comb_q8_512,    196.0 * 1024.0);
    p_row("hc_down AoS f32 (base WG=256)",   t_down_base,      double(AOS_DOWN_BYTES));
    p_row("hc_down AoS f32 (WG=512)",        t_down_wg512,     double(AOS_DOWN_BYTES));
    p_row("hc_down Q8_0 SoA (256, TPR=4)",   t_down_soa_256_4, double(SOA_DOWN_BYTES));
    p_row("hc_down Q8_0 SoA (256, TPR=8)",   t_down_soa_256_8, double(SOA_DOWN_BYTES));
    p_row("hc_down Q8_0 SoA (512, TPR=8)",   t_down_soa_512_8, double(SOA_DOWN_BYTES));
    p_row("hc_down Q8_0 SoA (512, TPR=16)",  t_down_soa_512_16,double(SOA_DOWN_BYTES));
    p_row("hc_up Q6_K NT=2 (hcnext base)",   t_up_base,        double(UP_Q6K_BYTES));
    std::printf("%-32s %7.2f us/call (1x/step)\n", "ple_wait_copy_t2 (0-spin)", t_ple_wc);

    const double best_comb = std::min(t_comb_q8_256, t_comb_q8_512);
    const double best_down = std::min({t_down_soa_256_4, t_down_soa_256_8, t_down_soa_512_8, t_down_soa_512_16});
    const double base_chain_ms = (t_comb_base + t_down_base + t_up_base) * 81e-3;
    const double new_chain_ms  = (best_comb + best_down + t_up_base) * 81e-3;
    std::printf("\nHC 81x chain estimate: %.3f ms -> %.3f ms (delta = %+.3f ms/step)\n",
                base_chain_ms, new_chain_ms, new_chain_ms - base_chain_ms);

    sycl::free(d_res_ref, q); sycl::free(d_res_new, q); sycl::free(d_block, q); sycl::free(d_extra, q);
    sycl::free(d_inj, q); sycl::free(d_norm, q); sycl::free(d_xn_ref, q); sycl::free(d_xn_new, q);
    sycl::free(d_xn_q8, q); sycl::free(d_lo_ref, q); sycl::free(d_lo_new, q);
    sycl::free(d_inj_ref, q); sycl::free(d_inj_new, q); sycl::free(d_mixed, q); sycl::free(d_mixq8, q);
    sycl::free(d_w_down_aos_ring, q); sycl::free(d_w_down_soa_ring, q); sycl::free(d_w_up_ring, q);
    sycl::free(h_ple_pin, q); sycl::free(h_ple_flag, q); sycl::free(d_ple_emb, q);
    return 0;
}
