// ============================================================================
// bench_moe_hit_soa.cpp -- Standalone accuracy & GDDR6 bandwidth microbenchmark
// comparing stock AoS MoE hit decode (moe_hit_fast.hpp: t2_reuse) against
// zero-extra-VRAM SoA MoE hit decode (moe_hit_soa.hpp: gate_up_soa_t2 + down_soa_t2).
//
// Uses 4 independent expert/shexp weight sets (~110 MB >> 16 MB A750 L2) to
// measure true cold-L2 GDDR6 bandwidth.
//
// Compile on a750:
//   source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
//   icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device acm-g10" -O3 -std=c++20 \
//     -Isrc experiments/hardware/bench_moe_hit_soa.cpp -o /tmp/bench_moe_hit_soa
// ============================================================================
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../../src/moe_hit_fast.hpp"
#include "../../src/moe_hit_soa.hpp"

using namespace qwen4;
using namespace qwen4::gpu;
using namespace qwen4::gpu::moehit;
using namespace qwen4::gpu::moesoa;

static double bench_median_us(sycl::queue & q, int warmup, int samples, int iters_per_sample, auto fn) {
    for (int i = 0; i < warmup; ++i) fn(i);
    q.wait();

    std::vector<double> us_list;
    us_list.reserve(samples);
    for (int s = 0; s < samples; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters_per_sample; ++i) fn(s * iters_per_sample + i);
        q.wait();
        double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        us_list.push_back(dt / iters_per_sample);
    }
    std::sort(us_list.begin(), us_list.end());
    return us_list[us_list.size() / 2];
}

struct Scenario {
    const char * name;
    int hit0;
    int hit1;
    int overlap; // shared experts between tok0 and tok1
};

static void fill_deterministic_iq4xs(uint8_t * dst, size_t n_bytes, uint32_t seed) {
    for (size_t i = 0; i < n_bytes; ++i) {
        dst[i] = static_cast<uint8_t>(((i * 37u + seed * 131u + 17u) ^ (i >> 5)) & 0xFFu);
    }
    constexpr size_t N_BLKS = EXP_GATE_BYTES / 136u;
    const uint16_t fp16_d[4] = {0x2400, 0x2600, 0x2800, 0x2A00}; // ~0.015..0.0625
    for (size_t b = 0; b < N_BLKS; ++b) {
        uint8_t * blk = dst + b * 136u;
        uint16_t d = fp16_d[(b + seed) & 3u];
        std::memcpy(blk, &d, 2);
    }
}

static void fill_deterministic_q4k(uint8_t * dst, size_t n_bytes, uint32_t seed) {
    for (size_t i = 0; i < n_bytes; ++i) {
        dst[i] = static_cast<uint8_t>(((i * 29u + seed * 97u + 11u) ^ (i >> 4)) & 0xFFu);
    }
    constexpr size_t N_BLKS = EXP_DOWN_BYTES / 144u;
    const uint16_t fp16_d[4] = {0x2400, 0x2600, 0x2800, 0x2A00};
    for (size_t b = 0; b < N_BLKS; ++b) {
        uint8_t * blk = dst + b * 144u;
        uint16_t d    = fp16_d[(b + seed) & 3u];
        uint16_t dmin = fp16_d[(b * 3 + seed + 1) & 3u];
        std::memcpy(blk + 0, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
    }
}

static void fill_deterministic_q8_0(uint8_t * dst, size_t n_blks, uint32_t seed) {
    const uint16_t fp16_d[4] = {0x2800, 0x2A00, 0x2C00, 0x2E00};
    for (size_t b = 0; b < n_blks; ++b) {
        uint8_t * blk = dst + b * 36u;
        uint16_t d = fp16_d[(b + seed) & 3u];
        uint16_t pad = 0;
        std::memcpy(blk + 0, &d, 2);
        std::memcpy(blk + 2, &pad, 2);
        for (int j = 0; j < 32; ++j) {
            int8_t v = static_cast<int8_t>(((b * 13 + j * 7 + seed * 5) % 121) - 60);
            blk[4 + j] = static_cast<uint8_t>(v);
        }
    }
}

static void fill_deterministic_q8_1(BlockQ8_1 * dst, size_t n_blks, uint32_t seed) {
    for (size_t b = 0; b < n_blks; ++b) {
        dst[b].d = 0.01f * static_cast<float>(1 + ((b + seed) & 7));
        int32_t sum = 0;
        int8_t qbytes[32];
        for (int j = 0; j < 32; ++j) {
            int8_t v = static_cast<int8_t>(((b * 19 + j * 11 + seed * 3) % 101) - 50);
            qbytes[j] = v;
            sum += v;
        }
        std::memcpy(dst[b].qs, qbytes, 32);
        dst[b].s = dst[b].d * static_cast<float>(sum);
    }
}

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    // 4 independent weight sets (> 100 MB total) to defeat 16 MB A750 L2 cache
    constexpr int N_SETS = 4;
    constexpr int EXPS_PER_SET = 16;
    constexpr size_t SHEXP_GU_BLKS   = static_cast<size_t>(D_FF_SHEXP) * (D_MODEL / 32);   // 32768
    constexpr size_t SHEXP_DOWN_BLKS = static_cast<size_t>(D_MODEL) * (D_FF_SHEXP / 32);   // 32768
    constexpr size_t SHEXP_GU_BYTES  = SHEXP_GU_BLKS * 36u;                                // 1,179,648
    constexpr size_t SHEXP_DN_BYTES  = SHEXP_DOWN_BLKS * 36u;                              // 1,179,648

    std::printf("Allocating %d cold-L2 weight sets (%d experts/set = %.1f MB AoS + %.1f MB SoA)...\n",
                N_SETS, EXPS_PER_SET,
                N_SETS * EXPS_PER_SET * EXP_TOTAL_BYTES / 1e6,
                N_SETS * EXPS_PER_SET * EXP_TOTAL_BYTES / 1e6);

    // Prepare 1 base expert set on host, measure host repack latency, then upload N_SETS copies
    std::vector<uint8_t> h_exp_aos(EXPS_PER_SET * EXP_TOTAL_BYTES);
    std::vector<uint8_t> h_exp_soa(EXPS_PER_SET * EXP_TOTAL_BYTES);
    for (int e = 0; e < EXPS_PER_SET; ++e) {
        uint8_t * base = h_exp_aos.data() + static_cast<size_t>(e) * EXP_TOTAL_BYTES;
        fill_deterministic_iq4xs(base, EXP_GATE_BYTES, 100u + e * 3u);
        fill_deterministic_iq4xs(base + EXP_GATE_BYTES, EXP_UP_BYTES, 200u + e * 3u);
        fill_deterministic_q4k(base + EXP_GATE_BYTES + EXP_UP_BYTES, EXP_DOWN_BYTES, 300u + e * 3u);
    }

    // Measure host repack speed
    auto ht0 = std::chrono::steady_clock::now();
    for (int e = 0; e < EXPS_PER_SET; ++e) {
        const uint8_t * src = h_exp_aos.data() + static_cast<size_t>(e) * EXP_TOTAL_BYTES;
        uint8_t * dst       = h_exp_soa.data() + static_cast<size_t>(e) * EXP_TOTAL_BYTES;
        pack_expert_bytes_soa_host(src, src + EXP_GATE_BYTES, src + EXP_GATE_BYTES + EXP_UP_BYTES, dst);
    }
    double host_repack_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - ht0).count() / EXPS_PER_SET;
    std::printf("Host repack_expert_aos_to_soa: %.1f us/expert (%.2f GB/s)\n",
                host_repack_us, (EXP_TOTAL_BYTES / 1e9) / (host_repack_us * 1e-6));

    // Shared expert weights
    std::vector<uint8_t> h_shexp_gate(SHEXP_GU_BYTES);
    std::vector<uint8_t> h_shexp_up(SHEXP_GU_BYTES);
    std::vector<uint8_t> h_shexp_down(SHEXP_DN_BYTES);
    fill_deterministic_q8_0(h_shexp_gate.data(), SHEXP_GU_BLKS, 11u);
    fill_deterministic_q8_0(h_shexp_up.data(),   SHEXP_GU_BLKS, 22u);
    fill_deterministic_q8_0(h_shexp_down.data(), SHEXP_DOWN_BLKS, 33u);

    // Device allocations
    uint8_t * d_exp_aos = sycl::malloc_device<uint8_t>(static_cast<size_t>(N_SETS) * EXPS_PER_SET * EXP_TOTAL_BYTES, q);
    uint8_t * d_exp_soa = sycl::malloc_device<uint8_t>(static_cast<size_t>(N_SETS) * EXPS_PER_SET * EXP_TOTAL_BYTES, q);
    uint8_t * d_sh_gate = sycl::malloc_device<uint8_t>(static_cast<size_t>(N_SETS) * SHEXP_GU_BYTES, q);
    uint8_t * d_sh_up   = sycl::malloc_device<uint8_t>(static_cast<size_t>(N_SETS) * SHEXP_GU_BYTES, q);
    uint8_t * d_sh_down = sycl::malloc_device<uint8_t>(static_cast<size_t>(N_SETS) * SHEXP_DN_BYTES, q);

    for (int s = 0; s < N_SETS; ++s) {
        q.memcpy(d_exp_aos + static_cast<size_t>(s) * EXPS_PER_SET * EXP_TOTAL_BYTES,
                 h_exp_aos.data(), h_exp_aos.size());
        q.memcpy(d_exp_soa + static_cast<size_t>(s) * EXPS_PER_SET * EXP_TOTAL_BYTES,
                 h_exp_soa.data(), h_exp_soa.size());
        q.memcpy(d_sh_gate + static_cast<size_t>(s) * SHEXP_GU_BYTES, h_shexp_gate.data(), SHEXP_GU_BYTES);
        q.memcpy(d_sh_up   + static_cast<size_t>(s) * SHEXP_GU_BYTES, h_shexp_up.data(),   SHEXP_GU_BYTES);
        q.memcpy(d_sh_down + static_cast<size_t>(s) * SHEXP_DN_BYTES, h_shexp_down.data(), SHEXP_DN_BYTES);
    }
    q.wait();

    // Verify GPU repack matches host repack bit-for-bit + time GPU repack
    {
        uint8_t * d_repack_test = sycl::malloc_device<uint8_t>(EXP_TOTAL_BYTES, q);
        launch_repack_expert_aos_to_soa_gpu(q, d_exp_aos, d_repack_test);
        q.wait();
        std::vector<uint8_t> h_gpu_repack(EXP_TOTAL_BYTES);
        q.memcpy(h_gpu_repack.data(), d_repack_test, EXP_TOTAL_BYTES).wait();
        int diff_bytes = 0;
        for (size_t i = 0; i < EXP_TOTAL_BYTES; ++i) {
            if (h_gpu_repack[i] != h_exp_soa[i]) ++diff_bytes;
        }
        double gpu_repack_us = bench_median_us(q, 5, 11, 10, [&](int it) {
            const int idx = it % (N_SETS * EXPS_PER_SET);
            launch_repack_expert_aos_to_soa_gpu(q, d_exp_aos + static_cast<size_t>(idx) * EXP_TOTAL_BYTES, d_repack_test);
        });
        std::printf("GPU repack_expert_aos_to_soa : %.1f us/expert (diff_bytes=%d -> %s)\n",
                    gpu_repack_us, diff_bytes, diff_bytes == 0 ? "BIT-EXACT PASS" : "FAIL");
        sycl::free(d_repack_test, q);
    }

    // Activations & outputs
    constexpr int X_BLKS = D_MODEL / 32; // 64
    constexpr int HID_BLKS = D_FF_EXP / 32; // 16
    std::vector<BlockQ8_1> h_x_q8(2 * X_BLKS);
    fill_deterministic_q8_1(h_x_q8.data(), 2 * X_BLKS, 77u);
    BlockQ8_1 * d_x_q8 = sycl::malloc_device<BlockQ8_1>(2 * X_BLKS, q);
    q.memcpy(d_x_q8, h_x_q8.data(), 2 * X_BLKS * sizeof(BlockQ8_1));

    std::vector<float> h_logits(2 * (N_EXPERTS + 1), 0.35f);
    h_logits[0] = 0.7f;
    h_logits[N_EXPERTS + 1] = -0.4f;
    float * d_logits = sycl::malloc_device<float>(h_logits.size(), q);
    q.memcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float));

    BlockQ8_1 * d_sh_hid_ref  = sycl::malloc_device<BlockQ8_1>(2 * HID_BLKS, q);
    BlockQ8_1 * d_hit_hid_ref = sycl::malloc_device<BlockQ8_1>(2 * N_EXPERTS_USED * HID_BLKS, q);
    float     * d_out_ref     = sycl::malloc_device<float>(2 * D_MODEL, q);

    BlockQ8_1 * d_sh_hid_soa  = sycl::malloc_device<BlockQ8_1>(2 * HID_BLKS, q);
    BlockQ8_1 * d_hit_hid_soa = sycl::malloc_device<BlockQ8_1>(2 * N_EXPERTS_USED * HID_BLKS, q);
    float     * d_out_soa     = sycl::malloc_device<float>(2 * D_MODEL, q);

    DeviceHitPlan * d_plan_aos = sycl::malloc_device<DeviceHitPlan>(2 * N_SETS, q);
    DeviceHitPlan * d_plan_soa = sycl::malloc_device<DeviceHitPlan>(2 * N_SETS, q);
    q.wait();

    // Scenarios:
    //  1) 7.5-hit Roofline target: hit0=5, hit1=5, overlap=2 -> 8 unique routed + 1 shexp (40% overlap)
    //  2) 7.5-hit lower bound    : hit0=5, hit1=5, overlap=3 -> 7 unique routed + 1 shexp (60% overlap)
    //  3) High-hit verify2       : hit0=8, hit1=8, overlap=3 -> 13 unique routed + 1 shexp (37.5% overlap)
    const Scenario scenarios[] = {
        {"Realistic ~7.5-hit (5+5, ov=2 -> 8 uniq, 40% ov)", 5, 5, 2},
        {"Realistic ~7.5-hit (5+5, ov=3 -> 7 uniq, 60% ov)", 5, 5, 3},
        {"Full-hit verify2   (8+8, ov=3 -> 13 uniq, 37.5% ov)", 8, 8, 3},
    };

    for (const auto & sc : scenarios) {
        const int uniq_exp = sc.hit0 + sc.hit1 - sc.overlap;
        const size_t gu_bytes = 2 * SHEXP_GU_BYTES + static_cast<size_t>(uniq_exp) * (EXP_GATE_BYTES + EXP_UP_BYTES);
        const size_t dn_bytes = SHEXP_DN_BYTES     + static_cast<size_t>(uniq_exp) * EXP_DOWN_BYTES;
        const size_t tot_bytes = gu_bytes + dn_bytes;

        std::vector<DeviceHitPlan> hp_aos(2 * N_SETS), hp_soa(2 * N_SETS);
        for (int s = 0; s < N_SETS; ++s) {
            const uint8_t * set_aos = d_exp_aos + static_cast<size_t>(s) * EXPS_PER_SET * EXP_TOTAL_BYTES;
            const uint8_t * set_soa = d_exp_soa + static_cast<size_t>(s) * EXPS_PER_SET * EXP_TOTAL_BYTES;
            DeviceHitPlan & a0 = hp_aos[s * 2 + 0]; DeviceHitPlan & a1 = hp_aos[s * 2 + 1];
            DeviceHitPlan & b0 = hp_soa[s * 2 + 0]; DeviceHitPlan & b1 = hp_soa[s * 2 + 1];
            std::memset(&a0, 0, sizeof(a0)); std::memset(&a1, 0, sizeof(a1));
            std::memset(&b0, 0, sizeof(b0)); std::memset(&b1, 0, sizeof(b1));
            a0.hit_count = b0.hit_count = sc.hit0;
            a1.hit_count = b1.hit_count = sc.hit1;
            for (int k = 0; k < sc.hit0; ++k) {
                const int e = k;
                a0.gate_ptrs[k] = set_aos + static_cast<size_t>(e) * EXP_TOTAL_BYTES;
                a0.up_ptrs[k]   = a0.gate_ptrs[k] + EXP_GATE_BYTES;
                a0.down_ptrs[k] = a0.up_ptrs[k]   + EXP_UP_BYTES;
                b0.gate_ptrs[k] = set_soa + static_cast<size_t>(e) * EXP_TOTAL_BYTES;
                b0.up_ptrs[k]   = b0.gate_ptrs[k] + EXP_GATE_BYTES;
                b0.down_ptrs[k] = b0.up_ptrs[k]   + EXP_UP_BYTES;
                a0.weights[k] = b0.weights[k] = 0.12f + 0.02f * k;
            }
            for (int k = 0; k < sc.hit1; ++k) {
                const int e = (k < sc.overlap) ? k : (sc.hit0 + (k - sc.overlap));
                a1.gate_ptrs[k] = set_aos + static_cast<size_t>(e) * EXP_TOTAL_BYTES;
                a1.up_ptrs[k]   = a1.gate_ptrs[k] + EXP_GATE_BYTES;
                a1.down_ptrs[k] = a1.up_ptrs[k]   + EXP_UP_BYTES;
                b1.gate_ptrs[k] = set_soa + static_cast<size_t>(e) * EXP_TOTAL_BYTES;
                b1.up_ptrs[k]   = b1.gate_ptrs[k] + EXP_GATE_BYTES;
                b1.down_ptrs[k] = b1.up_ptrs[k]   + EXP_UP_BYTES;
                a1.weights[k] = b1.weights[k] = 0.11f + 0.025f * k;
            }
        }
        q.memcpy(d_plan_aos, hp_aos.data(), hp_aos.size() * sizeof(DeviceHitPlan));
        q.memcpy(d_plan_soa, hp_soa.data(), hp_soa.size() * sizeof(DeviceHitPlan));
        q.wait();

        // Accuracy check (set 0)
        launch_shexp_and_moe_hit_gate_up_q8_t2_reuse(
            q, d_sh_gate, d_sh_up, d_plan_aos, d_x_q8, d_sh_hid_ref, d_hit_hid_ref);
        launch_shexp_and_moe_hit_down_q8_t2_reuse(
            q, d_sh_down, d_sh_hid_ref, d_logits, d_plan_aos, d_hit_hid_ref, d_out_ref);

        launch_moe_hit_gate_up_soa_t2<256, 0>(
            q, d_sh_gate, d_sh_up, d_plan_soa, d_x_q8, d_sh_hid_soa, d_hit_hid_soa);
        launch_moe_hit_down_soa_t2<256, 1>(
            q, d_sh_down, d_sh_hid_soa, d_logits, d_plan_soa, d_hit_hid_soa, d_out_soa);
        q.wait();

        std::vector<float> h_ref(2 * D_MODEL), h_soa(2 * D_MODEL);
        q.memcpy(h_ref.data(), d_out_ref, 2 * D_MODEL * sizeof(float));
        q.memcpy(h_soa.data(), d_out_soa, 2 * D_MODEL * sizeof(float));
        q.wait();

        double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            double err = std::fabs(static_cast<double>(h_soa[i]) - static_cast<double>(h_ref[i]));
            if (err > max_abs) max_abs = err;
            sum_sq_err += err * err;
            sum_sq_ref += static_cast<double>(h_ref[i]) * static_cast<double>(h_ref[i]);
        }
        double rel_l2 = std::sqrt(sum_sq_err / (sum_sq_ref + 1e-30));

        std::printf("\n================================================================================\n");
        std::printf("Scenario: %s\n", sc.name);
        std::printf("Traffic : GU=%.2f MB | Down=%.2f MB | Total=%.2f MB/layer (40L=%.1f MB)\n",
                    gu_bytes / 1e6, dn_bytes / 1e6, tot_bytes / 1e6, 40.0 * tot_bytes / 1e6);
        std::printf("Accuracy: max_abs_diff=%.6e | rel_l2=%.6e (%s)\n",
                    max_abs, rel_l2, (rel_l2 < 1e-4 ? "PASS" : "CHECK"));

        // Benchmark Stock AoS (t2_reuse)
        double stock_gu_us = bench_median_us(q, 8, 15, 8, [&](int it) {
            int s = it % N_SETS;
            launch_shexp_and_moe_hit_gate_up_q8_t2_reuse(
                q, d_sh_gate + s * SHEXP_GU_BYTES, d_sh_up + s * SHEXP_GU_BYTES,
                d_plan_aos + s * 2, d_x_q8, d_sh_hid_ref, d_hit_hid_ref);
        });
        double stock_dn_us = bench_median_us(q, 8, 15, 8, [&](int it) {
            int s = it % N_SETS;
            launch_shexp_and_moe_hit_down_q8_t2_reuse(
                q, d_sh_down + s * SHEXP_DN_BYTES, d_sh_hid_ref, d_logits,
                d_plan_aos + s * 2, d_hit_hid_ref, d_out_ref);
        });
        double stock_tot_us = stock_gu_us + stock_dn_us;

        std::printf("  [Stock AoS t2_reuse] GU=%6.1f us (%5.1f GB/s) | DN=%6.1f us (%5.1f GB/s) | TOT=%6.1f us (%5.1f GB/s) | 40L=%5.2f ms\n",
                    stock_gu_us, (gu_bytes / 1e9) / (stock_gu_us * 1e-6),
                    stock_dn_us, (dn_bytes / 1e9) / (stock_dn_us * 1e-6),
                    stock_tot_us, (tot_bytes / 1e9) / (stock_tot_us * 1e-6),
                    stock_tot_us * 40.0 / 1000.0);

        // Sweep SoA Gate+Up configs
        auto run_gu = [&](const char * label, auto launcher) {
            double us = bench_median_us(q, 8, 15, 8, [&](int it) {
                int s = it % N_SETS;
                launcher(s);
            });
            std::printf("  [SoA GU %-12s] GU=%6.1f us (%5.1f GB/s, %5.2fx vs stock, 40L delta=%+6.3f ms)\n",
                        label, us, (gu_bytes / 1e9) / (us * 1e-6),
                        stock_gu_us / us, (us - stock_gu_us) * 40.0 / 1000.0);
            return us;
        };

        double gu_128_0 = run_gu("WG=128 SLM=0", [&](int s) {
            launch_moe_hit_gate_up_soa_t2<128, 0>(q, d_sh_gate + s * SHEXP_GU_BYTES, d_sh_up + s * SHEXP_GU_BYTES,
                                                  d_plan_soa + s * 2, d_x_q8, d_sh_hid_soa, d_hit_hid_soa);
        });
        double gu_256_0 = run_gu("WG=256 SLM=0", [&](int s) {
            launch_moe_hit_gate_up_soa_t2<256, 0>(q, d_sh_gate + s * SHEXP_GU_BYTES, d_sh_up + s * SHEXP_GU_BYTES,
                                                  d_plan_soa + s * 2, d_x_q8, d_sh_hid_soa, d_hit_hid_soa);
        });
        double gu_256_1 = run_gu("WG=256 SLM=1", [&](int s) {
            launch_moe_hit_gate_up_soa_t2<256, 1>(q, d_sh_gate + s * SHEXP_GU_BYTES, d_sh_up + s * SHEXP_GU_BYTES,
                                                  d_plan_soa + s * 2, d_x_q8, d_sh_hid_soa, d_hit_hid_soa);
        });
        double gu_512_0 = run_gu("WG=512 SLM=0", [&](int s) {
            launch_moe_hit_gate_up_soa_t2<512, 0>(q, d_sh_gate + s * SHEXP_GU_BYTES, d_sh_up + s * SHEXP_GU_BYTES,
                                                  d_plan_soa + s * 2, d_x_q8, d_sh_hid_soa, d_hit_hid_soa);
        });
        double gu_512_1 = run_gu("WG=512 SLM=1", [&](int s) {
            launch_moe_hit_gate_up_soa_t2<512, 1>(q, d_sh_gate + s * SHEXP_GU_BYTES, d_sh_up + s * SHEXP_GU_BYTES,
                                                  d_plan_soa + s * 2, d_x_q8, d_sh_hid_soa, d_hit_hid_soa);
        });
        double best_gu = std::min({gu_128_0, gu_256_0, gu_256_1, gu_512_0, gu_512_1});

        // Sweep SoA Down configs
        auto run_dn = [&](const char * label, auto launcher) {
            double us = bench_median_us(q, 8, 15, 8, [&](int it) {
                int s = it % N_SETS;
                launcher(s);
            });
            std::printf("  [SoA DN %-12s] DN=%6.1f us (%5.1f GB/s, %5.2fx vs stock, 40L delta=%+6.3f ms)\n",
                        label, us, (dn_bytes / 1e9) / (us * 1e-6),
                        stock_dn_us / us, (us - stock_dn_us) * 40.0 / 1000.0);
            return us;
        };

        double dn_128_1 = run_dn("WG=128 GS=1", [&](int s) {
            launch_moe_hit_down_soa_t2<128, 1>(q, d_sh_down + s * SHEXP_DN_BYTES, d_sh_hid_soa, d_logits,
                                               d_plan_soa + s * 2, d_hit_hid_soa, d_out_soa);
        });
        double dn_128_2 = run_dn("WG=128 GS=2", [&](int s) {
            launch_moe_hit_down_soa_t2<128, 2>(q, d_sh_down + s * SHEXP_DN_BYTES, d_sh_hid_soa, d_logits,
                                               d_plan_soa + s * 2, d_hit_hid_soa, d_out_soa);
        });
        double dn_256_1 = run_dn("WG=256 GS=1", [&](int s) {
            launch_moe_hit_down_soa_t2<256, 1>(q, d_sh_down + s * SHEXP_DN_BYTES, d_sh_hid_soa, d_logits,
                                               d_plan_soa + s * 2, d_hit_hid_soa, d_out_soa);
        });
        double dn_256_2 = run_dn("WG=256 GS=2", [&](int s) {
            launch_moe_hit_down_soa_t2<256, 2>(q, d_sh_down + s * SHEXP_DN_BYTES, d_sh_hid_soa, d_logits,
                                               d_plan_soa + s * 2, d_hit_hid_soa, d_out_soa);
        });
        double best_dn = std::min({dn_128_1, dn_128_2, dn_256_1, dn_256_2});

        double best_tot = best_gu + best_dn;
        std::printf("  >>> BEST SoA TOTAL   : %6.1f us (%5.1f GB/s) | 40L=%5.2f ms (saved %+.3f ms/step, %.2fx)\n",
                    best_tot, (tot_bytes / 1e9) / (best_tot * 1e-6),
                    best_tot * 40.0 / 1000.0,
                    (best_tot - stock_tot_us) * 40.0 / 1000.0,
                    stock_tot_us / best_tot);
    }

    sycl::free(d_exp_aos, q); sycl::free(d_exp_soa, q);
    sycl::free(d_sh_gate, q); sycl::free(d_sh_up, q); sycl::free(d_sh_down, q);
    sycl::free(d_x_q8, q); sycl::free(d_logits, q);
    sycl::free(d_sh_hid_ref, q); sycl::free(d_hit_hid_ref, q); sycl::free(d_out_ref, q);
    sycl::free(d_sh_hid_soa, q); sycl::free(d_hit_hid_soa, q); sycl::free(d_out_soa, q);
    sycl::free(d_plan_aos, q); sycl::free(d_plan_soa, q);
    return 0;
}
