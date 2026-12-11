// Standalone E2E accuracy + speed microbenchmark for the fused W4A8 Q4_K MoE Down pipeline:
//   Baseline  (src/moe_esimd_bf16.hpp):
//     launch_moe_swiglu_gu_to_bf16_esimd -> launch_moe_unpack_down_q4k_to_vnni2
//     -> launch_esimd_bf16_grouped_gemm<D_MODEL, D_FF_EXP, true>
//   Candidate (src/moe_esimd_w4a8.hpp):
//     launch_swiglu_to_q8_1_soa -> launch_esimd_w4a8_q4k_grouped_gemm_scatter<D_MODEL, D_FF_EXP, true>
//
// Compile on a750 (AOT acm-g10):
//   source /opt/intel/oneapi/setvars.sh --force
//   icpx -O3 -std=c++20 -fsycl -fsycl-targets=spir64_gen -Xs "-device acm-g10" \
//        -Isrc experiments/hardware/bench_moe_w4a8_fused_e2e.cpp -o /tmp/bench_moe_w4a8_fused_e2e
// Run:
//   ONEAPI_DEVICE_SELECTOR=level_zero:gpu /tmp/bench_moe_w4a8_fused_e2e

#include "moe_esimd_bf16.hpp"
#include "moe_esimd_w4a8.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace qwen4;
using namespace qwen4::gpu;

namespace {

static void fill_random_q4k_down(uint8_t * exp_down, size_t n_rows, size_t k_dim, std::mt19937 & rng) {
    const size_t n_sb = k_dim / 256;
    std::uniform_real_distribution<float> dist_d(0.002f, 0.015f);
    std::uniform_int_distribution<uint32_t> dist_b(0, 255);
    for (size_t r = 0; r < n_rows; ++r) {
        for (size_t sb = 0; sb < n_sb; ++sb) {
            uint8_t * blk = exp_down + (r * n_sb + sb) * 144;
            uint16_t d16    = sycl::bit_cast<uint16_t>(sycl::half(dist_d(rng)));
            uint16_t dmin16 = sycl::bit_cast<uint16_t>(sycl::half(dist_d(rng)));
            blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
            blk[1] = static_cast<uint8_t>(d16 >> 8);
            blk[2] = static_cast<uint8_t>(dmin16 & 0xFFu);
            blk[3] = static_cast<uint8_t>(dmin16 >> 8);
            for (int i = 4; i < 144; ++i) {
                blk[i] = static_cast<uint8_t>(dist_b(rng));
            }
        }
    }
}

static void cpu_dequant_q4k_row(const uint8_t * row_ptr, int K, float * out) {
    const int n_sb = K / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t * blk = row_ptr + static_cast<size_t>(sb) * 144;
        uint32_t dd, s0, s1, s2;
        std::memcpy(&dd, blk + 0, 4);
        std::memcpy(&s0, blk + 4, 4);
        std::memcpy(&s1, blk + 8, 4);
        std::memcpy(&s2, blk + 12, 4);
        const float d    = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(dd & 0xFFFFu)));
        const float dmin = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(dd >> 16)));
        for (int j = 0; j < 8; ++j) {
            const int c  = j >> 1;
            const int hi = j & 1;
            uint32_t sc, mn;
            if (c < 2) {
                const int sh = c * 16 + hi * 8;
                sc = (s0 >> sh) & 63u;
                mn = (s1 >> sh) & 63u;
            } else {
                const int sh = (c & 1) * 16 + hi * 8;
                sc = ((s2 >> sh) & 0x0Fu)       | (((s0 >> (sh + 6)) & 3u) << 4);
                mn = ((s2 >> (sh + 4)) & 0x0Fu) | (((s1 >> (sh + 6)) & 3u) << 4);
            }
            const float dl = d * static_cast<float>(sc);
            const float ml = dmin * static_cast<float>(mn);
            for (int l = 0; l < 32; ++l) {
                const uint8_t qb = blk[16 + c * 32 + l];
                const uint32_t q = (qb >> (4 * hi)) & 0x0Fu;
                out[sb * 256 + j * 32 + l] = dl * static_cast<float>(q) - ml;
            }
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
};

static ErrStats compute_err(const std::vector<float> & got, const std::vector<float> & ref) {
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        max_abs = std::max(max_abs, std::fabs(d));
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return {max_abs, (den > 0.0) ? std::sqrt(num / den) : 0.0};
}

static inline float bf16_to_f32(uint16_t u) {
    return static_cast<float>(sycl::bit_cast<sycl_bf16>(u));
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(u);
}

} // namespace

int main() {
    sycl::queue q(sycl::gpu_selector_v);
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    constexpr int N = D_MODEL;                    // 2048
    constexpr int K = D_FF_EXP;                   // 512
    constexpr int NB32 = K / 32;                  // 16
    constexpr size_t ROW_BYTES = (K / 256) * 144; // 288

    // =========================================================================
    // 1. E2E Numerical Accuracy Check (SwiGLU -> Q8_1 SoA -> W4A8 Down + scatter_bf16)
    //    2 experts, M = {64, 53} (tests partial tile boundary & shuffled scatter)
    // =========================================================================
    {
        constexpr int ACC_EXP = 2;
        const int exp_m[ACC_EXP] = {64, 53};
        const int total_pairs = exp_m[0] + exp_m[1]; // 117
        const int n_tokens_acc = 20;                 // 20 * 8 = 160 slots (43 untouched -> must stay 0)
        const int total_slots  = n_tokens_acc * N_EXPERTS_USED;

        std::mt19937 rng(1337);
        std::normal_distribution<float> dist_gu(0.0f, 0.8f);

        std::vector<uint8_t> h_raw(ACC_EXP * EXP_TOTAL_BYTES, 0);
        for (int e = 0; e < ACC_EXP; ++e) {
            fill_random_q4k_down(h_raw.data() + e * EXP_TOTAL_BYTES + EXP_GATE_BYTES + EXP_UP_BYTES, N, K, rng);
        }

        std::vector<float> h_gu(static_cast<size_t>(total_pairs) * (2 * K));
        for (float & v : h_gu) v = dist_gu(rng);

        // Assign unique shuffled (tok, slot) destinations for each pair
        std::vector<int32_t> perm(total_slots);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int32_t> h_tok(total_pairs), h_slot(total_pairs);
        std::vector<bool> slot_touched(total_slots, false);
        for (int p = 0; p < total_pairs; ++p) {
            const int32_t dst = perm[p];
            h_tok[p]  = dst / N_EXPERTS_USED;
            h_slot[p] = dst % N_EXPERTS_USED;
            slot_touched[dst] = true;
        }

        // CPU FP32 SwiGLU + Q8_1-dequantized SwiGLU reference
        std::vector<float> h_hid_f32(static_cast<size_t>(total_pairs) * K);
        std::vector<float> h_hid_q8deq(static_cast<size_t>(total_pairs) * K);
        for (int p = 0; p < total_pairs; ++p) {
            const float * row = h_gu.data() + static_cast<size_t>(p) * (2 * K);
            for (int k = 0; k < K; ++k) {
                const float g = row[k];
                const float u = row[K + k];
                h_hid_f32[p * K + k] = (g / (1.0f + std::exp(-g))) * u;
            }
            for (int kb = 0; kb < NB32; ++kb) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(h_hid_f32[p * K + kb * 32 + i]));
                const float d = amax / 127.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const int qi = std::clamp(static_cast<int>(std::rint(h_hid_f32[p * K + kb * 32 + i] * inv_d)), -127, 127);
                    h_hid_q8deq[p * K + kb * 32 + i] = d * static_cast<float>(qi);
                }
            }
        }

        std::vector<float> ref_f32_scattered(static_cast<size_t>(total_slots) * N, 0.0f);
        std::vector<float> ref_q8_bf16_scattered(static_cast<size_t>(total_slots) * N, 0.0f);
        std::vector<float> w_row(K);
        for (int e = 0, off = 0; e < ACC_EXP; off += exp_m[e], ++e) {
            const uint8_t * down_base = h_raw.data() + e * EXP_TOTAL_BYTES + EXP_GATE_BYTES + EXP_UP_BYTES;
            for (int n = 0; n < N; ++n) {
                cpu_dequant_q4k_row(down_base + static_cast<size_t>(n) * ROW_BYTES, K, w_row.data());
                for (int m = 0; m < exp_m[e]; ++m) {
                    const int p = off + m;
                    const size_t dst = static_cast<size_t>(h_tok[p]) * N_EXPERTS_USED + h_slot[p];
                    double s_f32 = 0.0, s_q8 = 0.0;
                    for (int k = 0; k < K; ++k) {
                        s_f32 += static_cast<double>(h_hid_f32[p * K + k])   * static_cast<double>(w_row[k]);
                        s_q8  += static_cast<double>(h_hid_q8deq[p * K + k]) * static_cast<double>(w_row[k]);
                    }
                    ref_f32_scattered[dst * N + n]     = static_cast<float>(s_f32);
                    ref_q8_bf16_scattered[dst * N + n] = bf16_to_f32(f32_to_bf16_rne(static_cast<float>(s_q8)));
                }
            }
        }

        // Device buffers
        uint8_t * d_raw   = sycl::malloc_device<uint8_t>(h_raw.size(), q);
        uint8_t ** d_ptrs = sycl::malloc_device<uint8_t *>(ACC_EXP, q);
        std::vector<uint8_t *> h_ptrs(ACC_EXP);
        for (int e = 0; e < ACC_EXP; ++e) h_ptrs[e] = d_raw + e * EXP_TOTAL_BYTES;
        q.memcpy(d_raw, h_raw.data(), h_raw.size());
        q.memcpy(d_ptrs, h_ptrs.data(), ACC_EXP * sizeof(uint8_t *));

        std::vector<EsimdMoeTile> h_tiles = {
            {0, 0, exp_m[0]},
            {1, exp_m[0], exp_m[1]},
        };
        EsimdMoeTile * d_tiles = sycl::malloc_device<EsimdMoeTile>(h_tiles.size(), q);
        int32_t * d_tok  = sycl::malloc_device<int32_t>(total_pairs, q);
        int32_t * d_slot = sycl::malloc_device<int32_t>(total_pairs, q);
        float * d_gu     = sycl::malloc_device<float>(h_gu.size(), q);
        uint16_t * d_esimd_a = sycl::malloc_device<uint16_t>(static_cast<size_t>(total_pairs) * D_MODEL, q);
        uint16_t * d_b_vnni  = sycl::malloc_device<uint16_t>(static_cast<size_t>(ACC_EXP) * N * K, q);
        uint16_t * d_tokexp_bf16 = sycl::malloc_device<uint16_t>(static_cast<size_t>(total_slots) * N, q);
        uint16_t * d_tokexp_w4a8 = sycl::malloc_device<uint16_t>(static_cast<size_t>(total_slots) * N, q);

        q.memcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(EsimdMoeTile));
        q.memcpy(d_tok, h_tok.data(), total_pairs * sizeof(int32_t));
        q.memcpy(d_slot, h_slot.data(), total_pairs * sizeof(int32_t));
        q.memcpy(d_gu, h_gu.data(), h_gu.size() * sizeof(float));
        q.memset(d_tokexp_bf16, 0, static_cast<size_t>(total_slots) * N * sizeof(uint16_t));
        q.memset(d_tokexp_w4a8, 0, static_cast<size_t>(total_slots) * N * sizeof(uint16_t));
        q.wait();

        // Run Baseline BF16 pipeline
        launch_moe_swiglu_gu_to_bf16_esimd(q, d_gu, d_esimd_a, total_pairs);
        launch_moe_unpack_down_q4k_to_vnni2(q, d_ptrs, ACC_EXP, d_b_vnni);
        launch_esimd_bf16_grouped_gemm<N, K, true>(
            q, d_tiles, static_cast<int32_t>(h_tiles.size()), d_esimd_a, d_b_vnni, nullptr,
            d_tok, d_slot, d_tokexp_bf16);
        q.wait();

        // Run Candidate W4A8 Fused pipeline (reusing d_esimd_a with 0 extra VRAM)
        int8_t * d_a_q = nullptr;
        sycl::float2 * d_a_ds = nullptr;
        split_esimd_w4a8_act_buf(d_esimd_a, total_pairs, d_a_q, d_a_ds, K);
        launch_swiglu_to_q8_1_soa<K>(q, d_gu, d_a_q, d_a_ds, total_pairs);
        launch_esimd_w4a8_q4k_grouped_gemm_scatter<N, K, true>(
            q, d_tiles, static_cast<int32_t>(h_tiles.size()), d_a_q, d_a_ds, d_ptrs, nullptr,
            d_tok, d_slot, d_tokexp_w4a8);
        q.wait();

        std::vector<uint16_t> h_out_bf16(static_cast<size_t>(total_slots) * N);
        std::vector<uint16_t> h_out_w4a8(static_cast<size_t>(total_slots) * N);
        q.memcpy(h_out_bf16.data(), d_tokexp_bf16, h_out_bf16.size() * sizeof(uint16_t));
        q.memcpy(h_out_w4a8.data(), d_tokexp_w4a8, h_out_w4a8.size() * sizeof(uint16_t));
        q.wait();

        std::vector<float> got_bf16(h_out_bf16.size()), got_w4a8(h_out_w4a8.size());
        size_t untouched_nonzero = 0;
        for (int s = 0; s < total_slots; ++s) {
            for (int n = 0; n < N; ++n) {
                const size_t idx = static_cast<size_t>(s) * N + n;
                got_bf16[idx] = bf16_to_f32(h_out_bf16[idx]);
                got_w4a8[idx] = bf16_to_f32(h_out_w4a8[idx]);
                if (!slot_touched[s] && h_out_w4a8[idx] != 0) ++untouched_nonzero;
            }
        }

        const auto e_w4a8_q8   = compute_err(got_w4a8, ref_q8_bf16_scattered);
        const auto e_w4a8_f32  = compute_err(got_w4a8, ref_f32_scattered);
        const auto e_bf16_f32  = compute_err(got_bf16, ref_f32_scattered);
        const auto e_w4a8_bf16 = compute_err(got_w4a8, got_bf16);

        std::printf("\n=== E2E Accuracy (SwiGLU + Down + scatter_bf16, M={64,53}, shuffled slots) ===\n");
        std::printf("  W4A8 Fused vs CPU Q8-Q4-BF16 ref : max_abs=%.6f  rel_l2=%.6f\n", e_w4a8_q8.max_abs, e_w4a8_q8.rel_l2);
        std::printf("  W4A8 Fused vs CPU FP32 ref       : max_abs=%.6f  rel_l2=%.6f\n", e_w4a8_f32.max_abs, e_w4a8_f32.rel_l2);
        std::printf("  BF16 Base  vs CPU FP32 ref       : max_abs=%.6f  rel_l2=%.6f\n", e_bf16_f32.max_abs, e_bf16_f32.rel_l2);
        std::printf("  W4A8 Fused vs BF16 Base          : max_abs=%.6f  rel_l2=%.6f\n", e_w4a8_bf16.max_abs, e_w4a8_bf16.rel_l2);
        std::printf("  Untouched slot guard             : %zu non-zero (expected 0)\n", untouched_nonzero);

        sycl::free(d_raw, q); sycl::free(d_ptrs, q); sycl::free(d_tiles, q);
        sycl::free(d_tok, q); sycl::free(d_slot, q); sycl::free(d_gu, q);
        sycl::free(d_esimd_a, q); sycl::free(d_b_vnni, q);
        sycl::free(d_tokexp_bf16, q); sycl::free(d_tokexp_w4a8, q);
    }

    // =========================================================================
    // 2. E2E Speed Benchmark (64 exp x M=512 = 32,768 pairs; x160 = 40L 16K eq)
    // =========================================================================
    {
        constexpr int NB = 64;
        constexpr int M_PER_EXP = 512;
        constexpr int TILES_PER_EXP = M_PER_EXP / 64;
        constexpr int TOTAL_PAIRS = NB * M_PER_EXP;     // 32,768
        constexpr int TOTAL_TILES = NB * TILES_PER_EXP; // 512
        constexpr int N_TOK_SIM   = TOTAL_PAIRS / N_EXPERTS_USED; // 4,096
        constexpr int REPS = 10;

        uint8_t * d_raw   = sycl::malloc_device<uint8_t>(static_cast<size_t>(NB) * EXP_TOTAL_BYTES, q);
        uint8_t ** d_ptrs = sycl::malloc_device<uint8_t *>(NB, q);
        std::vector<uint8_t *> h_ptrs(NB);
        for (int e = 0; e < NB; ++e) h_ptrs[e] = d_raw + static_cast<size_t>(e) * EXP_TOTAL_BYTES;
        q.memset(d_raw, 0x35, static_cast<size_t>(NB) * EXP_TOTAL_BYTES);
        q.memcpy(d_ptrs, h_ptrs.data(), NB * sizeof(uint8_t *));

        std::vector<EsimdMoeTile> h_tiles;
        h_tiles.reserve(TOTAL_TILES);
        for (int e = 0; e < NB; ++e) {
            for (int t = 0; t < TILES_PER_EXP; ++t) {
                h_tiles.push_back({e, e * M_PER_EXP + t * 64, 64});
            }
        }
        std::vector<int32_t> h_tok(TOTAL_PAIRS), h_slot(TOTAL_PAIRS);
        for (int p = 0; p < TOTAL_PAIRS; ++p) {
            // Strided realistic scatter pattern across 4,096 tokens x 8 slots
            const int32_t dst = (p * 131) % TOTAL_PAIRS;
            h_tok[p]  = dst / N_EXPERTS_USED;
            h_slot[p] = dst % N_EXPERTS_USED;
        }

        EsimdMoeTile * d_tiles = sycl::malloc_device<EsimdMoeTile>(TOTAL_TILES, q);
        int32_t * d_tok        = sycl::malloc_device<int32_t>(TOTAL_PAIRS, q);
        int32_t * d_slot       = sycl::malloc_device<int32_t>(TOTAL_PAIRS, q);
        float * d_gu           = sycl::malloc_device<float>(static_cast<size_t>(TOTAL_PAIRS) * (2 * K), q);
        uint16_t * d_esimd_a   = sycl::malloc_device<uint16_t>(static_cast<size_t>(TOTAL_PAIRS) * K, q);
        uint16_t * d_b_vnni    = sycl::malloc_device<uint16_t>(static_cast<size_t>(NB) * N * K, q);
        uint16_t * d_tokexp    = sycl::malloc_device<uint16_t>(static_cast<size_t>(N_TOK_SIM) * N_EXPERTS_USED * N, q);

        q.memcpy(d_tiles, h_tiles.data(), TOTAL_TILES * sizeof(EsimdMoeTile));
        q.memcpy(d_tok, h_tok.data(), TOTAL_PAIRS * sizeof(int32_t));
        q.memcpy(d_slot, h_slot.data(), TOTAL_PAIRS * sizeof(int32_t));
        q.fill(d_gu, 0.35f, static_cast<size_t>(TOTAL_PAIRS) * (2 * K));
        q.memset(d_esimd_a, 0, static_cast<size_t>(TOTAL_PAIRS) * K * sizeof(uint16_t));
        q.memset(d_tokexp, 0, static_cast<size_t>(N_TOK_SIM) * N_EXPERTS_USED * N * sizeof(uint16_t));
        q.wait();

        int8_t * d_a_q = nullptr;
        sycl::float2 * d_a_ds = nullptr;
        split_esimd_w4a8_act_buf(d_esimd_a, TOTAL_PAIRS, d_a_q, d_a_ds, K);

        auto time_ms = [&](auto && fn) {
            fn();
            q.wait();
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < REPS; ++r) fn();
            q.wait();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / REPS;
        };

        const double ms_base_swiglu = time_ms([&]() {
            launch_moe_swiglu_gu_to_bf16_esimd(q, d_gu, d_esimd_a, TOTAL_PAIRS);
        });
        const double ms_base_unpack = time_ms([&]() {
            launch_moe_unpack_down_q4k_to_vnni2(q, d_ptrs, NB, d_b_vnni);
        });
        const double ms_base_gemm = time_ms([&]() {
            launch_esimd_bf16_grouped_gemm<N, K, true>(
                q, d_tiles, TOTAL_TILES, d_esimd_a, d_b_vnni, nullptr, d_tok, d_slot, d_tokexp);
        });
        const double ms_base_e2e = time_ms([&]() {
            launch_moe_swiglu_gu_to_bf16_esimd(q, d_gu, d_esimd_a, TOTAL_PAIRS);
            launch_moe_unpack_down_q4k_to_vnni2(q, d_ptrs, NB, d_b_vnni);
            launch_esimd_bf16_grouped_gemm<N, K, true>(
                q, d_tiles, TOTAL_TILES, d_esimd_a, d_b_vnni, nullptr, d_tok, d_slot, d_tokexp);
        });

        const double ms_w4a8_swiglu = time_ms([&]() {
            launch_swiglu_to_q8_1_soa<K>(q, d_gu, d_a_q, d_a_ds, TOTAL_PAIRS);
        });
        const double ms_w4a8_gemm = time_ms([&]() {
            launch_esimd_w4a8_q4k_grouped_gemm_scatter<N, K, true>(
                q, d_tiles, TOTAL_TILES, d_a_q, d_a_ds, d_ptrs, nullptr, d_tok, d_slot, d_tokexp);
        });
        const double ms_w4a8_e2e = time_ms([&]() {
            launch_swiglu_to_q8_1_soa<K>(q, d_gu, d_a_q, d_a_ds, TOTAL_PAIRS);
            launch_esimd_w4a8_q4k_grouped_gemm_scatter<N, K, true>(
                q, d_tiles, TOTAL_TILES, d_a_q, d_a_ds, d_ptrs, nullptr, d_tok, d_slot, d_tokexp);
        });

        constexpr double SCALE_40L = 4.0 * 40.0; // 64 exp -> 256 exp/layer x 40 layers
        const double ops = 2.0 * NB * M_PER_EXP * N * K;

        std::printf("\n=== E2E Speed (64 exp x M=512 x N=%d x K=%d; 40L 16K eq = x160) ===\n", N, K);
        std::printf("  [Baseline] swiglu_gu_to_bf16        : %6.3f ms  | 40L eq: %6.1f ms\n",
                    ms_base_swiglu, ms_base_swiglu * SCALE_40L);
        std::printf("  [Baseline] unpack_down_q4k_to_vnni2 : %6.3f ms  | 40L eq: %6.1f ms\n",
                    ms_base_unpack, ms_base_unpack * SCALE_40L);
        std::printf("  [Baseline] bf16_gemm_scatter        : %6.3f ms  | 40L eq: %6.1f ms  (%5.2f TFLOPS)\n",
                    ms_base_gemm, ms_base_gemm * SCALE_40L, ops / (ms_base_gemm * 1e-3) / 1e12);
        std::printf("  [Baseline] E2E TOTAL (3 kernels)    : %6.3f ms  | 40L eq: %6.1f ms\n",
                    ms_base_e2e, ms_base_e2e * SCALE_40L);
        std::printf("  [W4A8]     swiglu_to_q8_1_soa       : %6.3f ms  | 40L eq: %6.1f ms\n",
                    ms_w4a8_swiglu, ms_w4a8_swiglu * SCALE_40L);
        std::printf("  [W4A8]     w4a8_q4k_gemm_scatter    : %6.3f ms  | 40L eq: %6.1f ms  (%5.2f eff TOPS)\n",
                    ms_w4a8_gemm, ms_w4a8_gemm * SCALE_40L, ops / (ms_w4a8_gemm * 1e-3) / 1e12);
        std::printf("  [W4A8]     E2E TOTAL (2 kernels)    : %6.3f ms  | 40L eq: %6.1f ms  [%.2fx, delta: %+.1f ms]\n",
                    ms_w4a8_e2e, ms_w4a8_e2e * SCALE_40L, ms_base_e2e / ms_w4a8_e2e,
                    (ms_w4a8_e2e - ms_base_e2e) * SCALE_40L);

        sycl::free(d_raw, q); sycl::free(d_ptrs, q); sycl::free(d_tiles, q);
        sycl::free(d_tok, q); sycl::free(d_slot, q); sycl::free(d_gu, q);
        sycl::free(d_esimd_a, q); sycl::free(d_b_vnni, q); sycl::free(d_tokexp, q);
    }

    return 0;
}
