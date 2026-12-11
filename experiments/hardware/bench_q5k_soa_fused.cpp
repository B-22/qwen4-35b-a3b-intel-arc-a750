// ============================================================================
// bench_q5k_soa_fused.cpp -- Microbenchmark & accuracy verification comparing
// stock launch_gdn_qkvz_ba_q8_t2_fast (AoS Q5_K + Q8_0) against single-launch
// fused launch_gdn_qkvz_ba_q5k_soa_t2 (SoA Q5_K + Q8_0).
//
// Tunable compile-time macros (compatible with experiments/tools/autotuner.py):
//   -DWG=<int>   Workgroup size (default: 256, multiple of 16)
//   -DGS=<int>   Q5_K rows per subgroup (default: 1)
// ============================================================================
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../../src/q5k_soa_fused.hpp"

#ifndef TUNE_WG
#define TUNE_WG 256
#endif

#ifndef TUNE_GS
#define TUNE_GS 1
#endif

using namespace qwen4;
using namespace qwen4::gpu;
using namespace qwen4::gpu::fast;
using namespace qwen4::gpu::q45ksoa;

static double bench_median_us(sycl::queue & q, int warmup, int samples, int iters_per_sample, auto fn) {
    for (int i = 0; i < warmup; ++i) fn();
    q.wait();

    std::vector<double> us_list;
    us_list.reserve(samples);
    for (int s = 0; s < samples; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters_per_sample; ++i) fn();
        q.wait();
        double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        us_list.push_back(dt / iters_per_sample);
    }
    std::sort(us_list.begin(), us_list.end());
    return us_list[us_list.size() / 2];
}

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("Device: %s | Config: WG=%d GS=%d\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), TUNE_WG, TUNE_GS);

    constexpr int32_t K       = D_MODEL;            // 2048
    constexpr int32_t QKVZ_N  = SSM_QKV_GATE_ROWS;  // 12288
    constexpr int32_t BA_N    = 2 * SSM_DT_RANK;    // 64
    constexpr int32_t NB_Q5K  = K / 256;            // 8
    constexpr int32_t NB_Q8   = K / 32;             // 64

    const size_t qkvz_aos_bytes = static_cast<size_t>(QKVZ_N) * NB_Q5K * 176u;
    const size_t qkvz_soa_bytes = q5k_soa_total(K, QKVZ_N);
    const size_t ba_bytes       = static_cast<size_t>(BA_N) * NB_Q8 * Dec2Q8_0::BLK_BYTES;
    const size_t total_w_bytes  = qkvz_aos_bytes + ba_bytes;

    // ---- Deterministic non-trivial Q5_K AoS weights + SoA repack ----
    std::vector<uint8_t> h_qkvz_aos(qkvz_aos_bytes);
    std::vector<uint8_t> h_qkvz_soa(qkvz_soa_bytes);
    for (size_t i = 0; i < qkvz_aos_bytes; ++i) {
        h_qkvz_aos[i] = static_cast<uint8_t>((i * 31u + 17u) & 0xFFu);
    }
    const uint16_t fp16_scales[4] = {0x2800, 0x2C00, 0x2E00, 0x3000};
    for (int32_t r = 0; r < QKVZ_N; ++r) {
        for (int32_t b = 0; b < NB_Q5K; ++b) {
            uint8_t * blk = h_qkvz_aos.data() + (static_cast<size_t>(r) * NB_Q5K + b) * 176u;
            uint16_t d    = fp16_scales[(r + b) & 3];
            uint16_t dmin = fp16_scales[(r + 2 * b + 1) & 3];
            std::memcpy(blk + 0, &d, 2);
            std::memcpy(blk + 2, &dmin, 2);
        }
    }
    repack_q5k_aos_to_soa(h_qkvz_aos.data(), K, QKVZ_N, h_qkvz_soa.data());

    // ---- Deterministic non-trivial Q8_0 (36 B/blk) weights for ssm_beta_alpha ----
    std::vector<uint8_t> h_ba(ba_bytes, 0);
    for (int32_t r = 0; r < BA_N; ++r) {
        for (int32_t b = 0; b < NB_Q8; ++b) {
            uint8_t * blk = h_ba.data() + (static_cast<size_t>(r) * NB_Q8 + b) * Dec2Q8_0::BLK_BYTES;
            uint16_t d = fp16_scales[(r * 3 + b) & 3];
            std::memcpy(blk + 0, &d, 2);
            for (int i = 0; i < 32; ++i) {
                int8_t v = static_cast<int8_t>(((r * 13 + b * 7 + i * 5) % 127) - 63);
                blk[4 + i] = static_cast<uint8_t>(v);
            }
        }
    }

    // ---- Deterministic distinct 2-token BlockQ8_1 activations ----
    std::vector<BlockQ8_1> h_x(2 * NB_Q8);
    for (int t = 0; t < 2; ++t) {
        for (int b = 0; b < NB_Q8; ++b) {
            auto & bx = h_x[t * NB_Q8 + b];
            bx.d = 0.03f + 0.01f * static_cast<float>((t + b) & 3);
            bx.s = 0.5f + 0.25f * static_cast<float>((t * 3 + b) & 3);
            for (int i = 0; i < 8; ++i) {
                uint32_t w = 0;
                for (int c = 0; c < 4; ++c) {
                    int8_t qv = static_cast<int8_t>(((t * 19 + b * 11 + i * 7 + c * 3) % 61) - 30);
                    w |= static_cast<uint32_t>(static_cast<uint8_t>(qv)) << (8 * c);
                }
                bx.qs[i] = w;
            }
        }
    }

    // ---- Device allocations & upload ----
    uint8_t * d_qkvz_aos = sycl::malloc_device<uint8_t>(qkvz_aos_bytes, q);
    uint8_t * d_qkvz_soa = sycl::malloc_device<uint8_t>(qkvz_soa_bytes, q);
    uint8_t * d_ba       = sycl::malloc_device<uint8_t>(ba_bytes, q);
    BlockQ8_1 * d_x      = sycl::malloc_device<BlockQ8_1>(h_x.size(), q);
    float * d_qkvz_ref   = sycl::malloc_device<float>(2 * QKVZ_N, q);
    float * d_ba_ref     = sycl::malloc_device<float>(2 * BA_N, q);
    float * d_qkvz_out   = sycl::malloc_device<float>(2 * QKVZ_N, q);
    float * d_ba_out     = sycl::malloc_device<float>(2 * BA_N, q);

    q.memcpy(d_qkvz_aos, h_qkvz_aos.data(), qkvz_aos_bytes);
    q.memcpy(d_qkvz_soa, h_qkvz_soa.data(), qkvz_soa_bytes);
    q.memcpy(d_ba,       h_ba.data(),       ba_bytes);
    q.memcpy(d_x,        h_x.data(),        h_x.size() * sizeof(BlockQ8_1)).wait();

    // ---- Accuracy check ----
    launch_gdn_qkvz_ba_q8_t2_fast(q, d_qkvz_aos, d_ba, d_x, d_qkvz_ref, d_ba_ref);
    launch_gdn_qkvz_ba_q5k_soa_t2<K, TUNE_WG, TUNE_GS>(q, d_qkvz_soa, d_ba, d_x, d_qkvz_out, d_ba_out);
    q.wait();

    std::vector<float> h_qkvz_ref(2 * QKVZ_N), h_qkvz_out(2 * QKVZ_N);
    std::vector<float> h_ba_ref(2 * BA_N),     h_ba_out(2 * BA_N);
    q.memcpy(h_qkvz_ref.data(), d_qkvz_ref, h_qkvz_ref.size() * sizeof(float));
    q.memcpy(h_qkvz_out.data(), d_qkvz_out, h_qkvz_out.size() * sizeof(float));
    q.memcpy(h_ba_ref.data(),   d_ba_ref,   h_ba_ref.size() * sizeof(float));
    q.memcpy(h_ba_out.data(),   d_ba_out,   h_ba_out.size() * sizeof(float)).wait();

    float max_diff_qkvz = 0.0f;
    float max_diff_ba   = 0.0f;
    bool finite_ok = true;
    for (size_t i = 0; i < h_qkvz_ref.size(); ++i) {
        if (!std::isfinite(h_qkvz_out[i]) || !std::isfinite(h_qkvz_ref[i])) finite_ok = false;
        max_diff_qkvz = std::max(max_diff_qkvz, std::fabs(h_qkvz_ref[i] - h_qkvz_out[i]));
    }
    for (size_t i = 0; i < h_ba_ref.size(); ++i) {
        if (!std::isfinite(h_ba_out[i]) || !std::isfinite(h_ba_ref[i])) finite_ok = false;
        max_diff_ba = std::max(max_diff_ba, std::fabs(h_ba_ref[i] - h_ba_out[i]));
    }
    const float max_abs_diff = std::max(max_diff_qkvz, max_diff_ba);
    const bool pass = finite_ok && (max_abs_diff < 1e-3f);

    std::printf("Accuracy: qkvz_max_abs_diff = %.3e | ba_max_abs_diff = %.3e | max_abs_diff = %.3e [%s]\n",
                max_diff_qkvz, max_diff_ba, max_abs_diff, pass ? "PASS" : "FAIL");

    // ---- Performance benchmark (median of 15 samples x 20 iters) ----
    const double stock_us = bench_median_us(q, 30, 15, 20, [&] {
        launch_gdn_qkvz_ba_q8_t2_fast(q, d_qkvz_aos, d_ba, d_x, d_qkvz_ref, d_ba_ref);
    });
    const double fused_us = bench_median_us(q, 30, 15, 20, [&] {
        launch_gdn_qkvz_ba_q5k_soa_t2<K, TUNE_WG, TUNE_GS>(q, d_qkvz_soa, d_ba, d_x, d_qkvz_out, d_ba_out);
    });

    const double stock_gbps = (static_cast<double>(total_w_bytes) / 1e9) / (stock_us * 1e-6);
    const double fused_gbps = (static_cast<double>(total_w_bytes) / 1e9) / (fused_us * 1e-6);
    const double stock_30l_ms = stock_us * 30e-3;
    const double fused_30l_ms = fused_us * 30e-3;
    const double saved_30l_ms = stock_30l_ms - fused_30l_ms;

    std::printf("Stock AoS fused (WG=64)          : med = %6.2f us | %6.1f GB/s | 30L = %.3f ms\n",
                stock_us, stock_gbps, stock_30l_ms);
    std::printf("SoA fused (WG=%3d, GS=%d)         : med = %6.2f us | %6.1f GB/s | 30L = %.3f ms | 30L saved = %+.3f ms\n",
                TUNE_WG, TUNE_GS, fused_us, fused_gbps, fused_30l_ms, saved_30l_ms);
    std::printf("MEDIAN_US=%.3f GBPS=%.2f 30L_SAVED_MS=%+.4f max_abs_diff=%.3e [%s]\n",
                fused_us, fused_gbps, saved_30l_ms, max_abs_diff, pass ? "PASS" : "FAIL");

    sycl::free(d_qkvz_aos, q);
    sycl::free(d_qkvz_soa, q);
    sycl::free(d_ba, q);
    sycl::free(d_x, q);
    sycl::free(d_qkvz_ref, q);
    sycl::free(d_ba_ref, q);
    sycl::free(d_qkvz_out, q);
    sycl::free(d_ba_out, q);

    return pass ? 0 : 1;
}
