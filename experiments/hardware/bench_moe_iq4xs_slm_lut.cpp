// Standalone accuracy + speed microbenchmark:
//   Baseline: launch_moe_unpack_gu_iq4xs_to_vnni2 + launch_esimd_bf16_grouped_gemm<1024, 2048>
//   Candidate: 128-GRF 64x64 SLM BF16 DPAS with In-Kernel 1 KB SLM 256-entry IQ4_XS Byte-Pair Codebook
//              (ported from llama.cpp grouped_gemm_xehpg into our 64x64 128-GRF SLM kernel;
//               total SLM = 9 KB, zero global unpack_gu!)
//
// Compile on a750 (AOT acm-g10):
//   source /opt/intel/oneapi/setvars.sh --force
//   icpx -O3 -std=c++20 -fsycl -fsycl-targets=spir64_gen -Xs "-device acm-g10" \
//        -Isrc experiments/hardware/bench_moe_iq4xs_slm_lut.cpp -o /tmp/bench_moe_iq4xs_slm_lut

#include "moe_esimd_bf16.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace qwen4;
using namespace qwen4::gpu;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx   = sycl::ext::intel::esimd::xmx;

namespace {

static constexpr int8_t IQ4XS_KV[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// 128-GRF 64x64 SLM BF16 DPAS Grouped GEMM with In-Kernel 1 KB SLM IQ4_XS Byte-Pair Codebook
// - Zero global unpack_gu: reads raw IQ4_XS directly from exp_ptrs[exp_idx] (gate + up)
// - SLM = 9 KB:
//     SLM_A   (4096 B): [2][64][16] bf16
//     SLM_B   (4096 B): [2][8][128] bf16 (VNNI-2 packed)
//     SLM_LUT (1024 B): 256 x uint32_t (low 16b = int16 KV[b & 0xF], high 16b = int16 KV[b >> 4])
// - 16 ESIMD threads/WG (4x4), each thread computes 16x16 (2x2 BF16 DPAS 8x8x16)
// - Peak GRF ~72-76 < 128 -> 0 spills in 128-GRF mode, 8 HW threads/XVE
template <int N_DIM, int K_DIM>
inline void launch_esimd_iq4xs_slm_lut_grouped_gemm(
        sycl::queue & q,
        const EsimdMoeTile * tiles,
        int32_t n_tiles,
        const uint16_t * A_bf16,
        uint8_t * const * exp_ptrs,
        float * C_f32) {
    if (n_tiles <= 0) return;
    constexpr int BN = 64, WG = 16;
    constexpr int GN = N_DIM / BN;
    constexpr int NB32 = K_DIM / 32;
    constexpr size_t ROW_BYTES = (K_DIM / 256) * 136; // 1088 B for K=2048
    const size_t n_wgs = static_cast<size_t>(n_tiles) * GN;

    q.parallel_for(sycl::nd_range<1>(n_wgs * WG, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<9216>();
        constexpr uint32_t SLM_A   = 0;    // 4096 B: [2][64][16] bf16
        constexpr uint32_t SLM_B   = 4096; // 4096 B: [2][8][128] bf16 (VNNI-2)
        constexpr uint32_t SLM_LUT = 8192; // 1024 B: 256 x uint32_t byte-pair LUT

        const size_t wg  = item.get_group(0);
        const int lid    = static_cast<int>(item.get_local_id(0));
        const int tm     = lid >> 2; // 0..3
        const int tn     = lid & 3;  // 0..3
        const int n_blk  = lid >> 1; // 0..7 (8-col DPAS block for cooperative B load)

        // 0. Cooperative 1 KB SLM LUT init (16 threads x 16 entries = 256 byte pairs)
        {
            static constexpr int8_t KV[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10,
                   1,   13,  25,  38,  53,  69,  89, 113
            };
            esimd::simd<uint32_t, 16> lut_v;
            const uint32_t hi_u16 = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(KV[lid])));
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t lo_u16 = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(KV[j])));
                lut_v[j] = lo_u16 | (hi_u16 << 16);
            }
            esimd::slm_block_store<uint32_t, 16>(SLM_LUT + static_cast<uint32_t>(lid) * 64u, lut_v);
            esimd::barrier();
        }

        const int32_t t_idx = static_cast<int32_t>(wg / GN);
        const int32_t bn    = static_cast<int32_t>(wg % GN);
        const int32_t n0    = bn * BN;

        const EsimdMoeTile tile = tiles[t_idx];
        const int32_t tok_off = tile.tok_off;
        const int32_t tok_cnt = tile.tok_cnt;

        const uint16_t * a_base = A_bf16 + static_cast<size_t>(tok_off) * K_DIM;
        const uint8_t * exp_base = exp_ptrs[tile.exp_idx];
        // BN=64 divides D_FF_EXP=512, so all 64 rows in this WG belong to either gate or up
        const uint8_t * row_base = (n0 < D_FF_EXP)
            ? (exp_base + static_cast<size_t>(n0 + lid * 4) * ROW_BYTES)
            : (exp_base + EXP_GATE_BYTES + static_cast<size_t>(n0 - D_FF_EXP + lid * 4) * ROW_BYTES);

        auto f32_16_to_bf16_u32_8 = [](esimd::simd<float, 16> v) SYCL_ESIMD_FUNCTION -> esimd::simd<uint32_t, 8> {
            esimd::simd<uint32_t, 16> u = v.template bit_cast_view<uint32_t>();
            u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
            esimd::simd<uint16_t, 16> b16 = esimd::convert<uint16_t>(u);
            return b16.template bit_cast_view<uint32_t>();
        };

        esimd::simd<float, 64> acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

        #pragma unroll 1
        for (int kb = 0; kb < NB32; ++kb) {
            // 1. Cooperative load A [64][32] bf16 -> SLM_A [2][64][16]
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = lid * 4 + r;
                const int r_c = (row < tok_cnt) ? row : (tok_cnt - 1);
                esimd::simd<uint16_t, 32> av =
                    esimd::block_load<uint16_t, 32>(a_base + static_cast<size_t>(r_c) * K_DIM + kb * 32);
                esimd::slm_block_store<uint16_t, 16>(SLM_A + (0 * 64 + row) * 32, av.template select<16, 1>(0));
                esimd::slm_block_store<uint16_t, 16>(SLM_A + (1 * 64 + row) * 32, av.template select<16, 1>(16));
            }

            // 2. Cooperative load + 1 KB SLM LUT decode IQ4_XS -> BF16 VNNI-2 in SLM_B
            const int sb = kb >> 3;
            const int ib = kb & 7;
            const int lane_base = (lid & 1) << 2; // 0 or 4

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t * blk = row_base + static_cast<size_t>(r) * ROW_BYTES + static_cast<size_t>(sb) * 136;
                esimd::simd<uint32_t, 2> hdr = esimd::block_load<uint32_t, 2>(reinterpret_cast<const uint32_t *>(blk));
                const uint32_t hdr0 = hdr[0];
                const uint32_t hdr1 = hdr[1];
                const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(hdr0 & 0xFFFFu)));
                const uint32_t sc_h = hdr0 >> 16;
                const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4));
                const float dl = d * static_cast<float>(ls - 32);

                esimd::simd<uint8_t, 16> q_bytes = esimd::block_load<uint8_t, 16>(blk + 8 + ib * 16);
                esimd::simd<uint32_t, 16> lut_off = SLM_LUT + (esimd::convert<uint32_t>(q_bytes) << 2);
                esimd::simd<uint32_t, 16> pairs_u32 = esimd::slm_gather<uint32_t, 16>(lut_off);
                esimd::simd<int16_t, 32> pairs = pairs_u32.template bit_cast_view<int16_t>();

                // Low nibbles -> k=0..15 (ks=0); High nibbles -> k=16..31 (ks=1)
                esimd::simd<float, 16> w_lo = esimd::convert<float>(esimd::simd<int16_t, 16>(pairs.template select<16, 2>(0))) * dl;
                esimd::simd<float, 16> w_hi = esimd::convert<float>(esimd::simd<int16_t, 16>(pairs.template select<16, 2>(1))) * dl;

                esimd::simd<uint32_t, 8> b0_u32 = f32_16_to_bf16_u32_8(w_lo);
                esimd::simd<uint32_t, 8> b1_u32 = f32_16_to_bf16_u32_8(w_hi);

                const uint32_t n_lane = static_cast<uint32_t>(lane_base + r);
                const uint32_t dst0 = SLM_B + (static_cast<uint32_t>((0 * 8 + n_blk) * 64) + n_lane) * 4u;
                const uint32_t dst1 = SLM_B + (static_cast<uint32_t>((1 * 8 + n_blk) * 64) + n_lane) * 4u;
                esimd::simd<uint32_t, 8> off0(dst0, 32u);
                esimd::simd<uint32_t, 8> off1(dst1, 32u);
                esimd::slm_scatter<uint32_t, 8>(off0, b0_u32);
                esimd::slm_scatter<uint32_t, 8>(off1, b1_u32);
            }

            esimd::barrier();

            // 3. 2x (ks=0..1) of 2x2 BF16 DPAS 8x8x16
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                esimd::simd<uint16_t, 128> a0 = esimd::slm_block_load<uint16_t, 128>(SLM_A + (ks * 64 + tm * 16 + 0) * 32);
                esimd::simd<uint16_t, 128> a1 = esimd::slm_block_load<uint16_t, 128>(SLM_A + (ks * 64 + tm * 16 + 8) * 32);
                esimd::simd<uint16_t, 128> b0 = esimd::slm_block_load<uint16_t, 128>(SLM_B + ((ks * 8 + tn * 2 + 0) * 128) * 2);
                esimd::simd<uint16_t, 128> b1 = esimd::slm_block_load<uint16_t, 128>(SLM_B + ((ks * 8 + tn * 2 + 1) * 128) * 2);
                acc00 = xmx::dpas<8, 8, float, float, uint16_t, uint16_t, xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc00, b0, a0);
                acc01 = xmx::dpas<8, 8, float, float, uint16_t, uint16_t, xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc01, b1, a0);
                acc10 = xmx::dpas<8, 8, float, float, uint16_t, uint16_t, xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc10, b0, a1);
                acc11 = xmx::dpas<8, 8, float, float, uint16_t, uint16_t, xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc11, b1, a1);
            }

            esimd::barrier();
        }

        float * c_base = C_f32 + static_cast<size_t>(tok_off) * N_DIM;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int r0 = tm * 16 + r;
            if (r0 < tok_cnt) {
                esimd::block_store<float, 8>(c_base + static_cast<size_t>(r0) * N_DIM + n0 + tn * 16 + 0, acc00.template select<8, 1>(r * 8));
                esimd::block_store<float, 8>(c_base + static_cast<size_t>(r0) * N_DIM + n0 + tn * 16 + 8, acc01.template select<8, 1>(r * 8));
            }
            const int r1 = r0 + 8;
            if (r1 < tok_cnt) {
                esimd::block_store<float, 8>(c_base + static_cast<size_t>(r1) * N_DIM + n0 + tn * 16 + 0, acc10.template select<8, 1>(r * 8));
                esimd::block_store<float, 8>(c_base + static_cast<size_t>(r1) * N_DIM + n0 + tn * 16 + 8, acc11.template select<8, 1>(r * 8));
            }
        }
    });
}

static void fill_random_iq4xs_matrix(uint8_t * dst, size_t n_rows, size_t k_dim, std::mt19937 & rng) {
    const size_t n_sb = k_dim / 256;
    std::uniform_real_distribution<float> dist_d(0.0005f, 0.004f);
    std::uniform_int_distribution<uint32_t> dist_b(0, 255);
    for (size_t r = 0; r < n_rows; ++r) {
        for (size_t sb = 0; sb < n_sb; ++sb) {
            uint8_t * blk = dst + (r * n_sb + sb) * 136;
            uint16_t d16 = sycl::bit_cast<uint16_t>(sycl::half(dist_d(rng)));
            blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
            blk[1] = static_cast<uint8_t>(d16 >> 8);
            for (int i = 2; i < 136; ++i) {
                blk[i] = static_cast<uint8_t>(dist_b(rng));
            }
        }
    }
}

static void cpu_dequant_iq4xs_row(const uint8_t * row_ptr, int K, float * out) {
    const int n_sb = K / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t * blk = row_ptr + static_cast<size_t>(sb) * 136;
        uint32_t hdr0, hdr1;
        std::memcpy(&hdr0, blk + 0, 4);
        std::memcpy(&hdr1, blk + 4, 4);
        const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(hdr0 & 0xFFFFu)));
        const uint32_t sc_h = hdr0 >> 16;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            for (int l = 0; l < 16; ++l) {
                const uint8_t qb = blk[8 + ib * 16 + l];
                out[sb * 256 + ib * 32 + l]      = dl * static_cast<float>(IQ4XS_KV[qb & 0x0Fu]);
                out[sb * 256 + ib * 32 + 16 + l] = dl * static_cast<float>(IQ4XS_KV[qb >> 4]);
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

} // namespace

int main() {
    sycl::queue q(sycl::gpu_selector_v);
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    constexpr int N = 2 * D_FF_EXP;                // 1024 (gate + up)
    constexpr int K = D_MODEL;                     // 2048
    constexpr size_t ROW_BYTES = (K / 256) * 136;  // 1088

    // =========================================================================
    // 1. Exact numerical accuracy check (2 experts, including partial tile M=53)
    // =========================================================================
    {
        constexpr int ACC_EXP = 2;
        const int exp_m[ACC_EXP] = {64, 53};
        const int total_pairs = exp_m[0] + exp_m[1];

        std::mt19937 rng(123);
        std::normal_distribution<float> dist_x(0.0f, 0.5f);

        std::vector<uint8_t> h_raw(ACC_EXP * EXP_TOTAL_BYTES, 0);
        for (int e = 0; e < ACC_EXP; ++e) {
            fill_random_iq4xs_matrix(h_raw.data() + e * EXP_TOTAL_BYTES, D_FF_EXP, K, rng);
            fill_random_iq4xs_matrix(h_raw.data() + e * EXP_TOTAL_BYTES + EXP_GATE_BYTES, D_FF_EXP, K, rng);
        }
        std::vector<float> h_x(static_cast<size_t>(total_pairs) * K);
        for (float & v : h_x) v = dist_x(rng);

        // CPU FP32 reference
        std::vector<float> ref_f32(static_cast<size_t>(total_pairs) * N, 0.0f);
        std::vector<float> w_row(K);
        for (int e = 0, off = 0; e < ACC_EXP; off += exp_m[e], ++e) {
            const uint8_t * exp_base = h_raw.data() + e * EXP_TOTAL_BYTES;
            for (int n = 0; n < N; ++n) {
                const uint8_t * row_ptr = (n < D_FF_EXP)
                    ? (exp_base + static_cast<size_t>(n) * ROW_BYTES)
                    : (exp_base + EXP_GATE_BYTES + static_cast<size_t>(n - D_FF_EXP) * ROW_BYTES);
                cpu_dequant_iq4xs_row(row_ptr, K, w_row.data());
                for (int m = 0; m < exp_m[e]; ++m) {
                    double acc = 0.0;
                    const float * xp = h_x.data() + static_cast<size_t>(off + m) * K;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(xp[k]) * static_cast<double>(w_row[k]);
                    }
                    ref_f32[static_cast<size_t>(off + m) * N + n] = static_cast<float>(acc);
                }
            }
        }

        uint8_t * d_raw = sycl::malloc_device<uint8_t>(h_raw.size(), q);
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
        q.memcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(EsimdMoeTile));

        float * d_x = sycl::malloc_device<float>(h_x.size(), q);
        uint16_t * d_a_bf16 = sycl::malloc_device<uint16_t>(h_x.size(), q);
        uint16_t * d_b_vnni = sycl::malloc_device<uint16_t>(static_cast<size_t>(ACC_EXP) * N * K, q);
        float * d_c_base = sycl::malloc_device<float>(static_cast<size_t>(total_pairs) * N, q);
        float * d_c_lut  = sycl::malloc_device<float>(static_cast<size_t>(total_pairs) * N, q);
        q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(float)).wait();

        launch_f32_to_bf16_vec(q, d_x, d_a_bf16, h_x.size());

        // Run Baseline
        launch_moe_unpack_gu_iq4xs_to_vnni2(q, d_ptrs, ACC_EXP, d_b_vnni);
        launch_esimd_bf16_grouped_gemm<N, K>(q, d_tiles, static_cast<int32_t>(h_tiles.size()), d_a_bf16, d_b_vnni, d_c_base);

        // Run In-Kernel 1 KB SLM LUT
        launch_esimd_iq4xs_slm_lut_grouped_gemm<N, K>(q, d_tiles, static_cast<int32_t>(h_tiles.size()), d_a_bf16, d_ptrs, d_c_lut);
        q.wait();

        std::vector<float> h_c_base(ref_f32.size()), h_c_lut(ref_f32.size());
        q.memcpy(h_c_base.data(), d_c_base, h_c_base.size() * sizeof(float));
        q.memcpy(h_c_lut.data(),  d_c_lut,  h_c_lut.size() * sizeof(float));
        q.wait();

        auto e_base    = compute_err(h_c_base, ref_f32);
        auto e_lut     = compute_err(h_c_lut,  ref_f32);
        auto e_vs_base = compute_err(h_c_lut,  h_c_base);
        std::printf("\n=== Accuracy (2 experts, M={64,53}, N=%d, K=%d) ===\n", N, K);
        std::printf("  Baseline BF16 vs CPU FP32       : max_abs=%.6f  rel_l2=%.6f\n", e_base.max_abs, e_base.rel_l2);
        std::printf("  SLM-LUT  BF16 vs CPU FP32       : max_abs=%.6f  rel_l2=%.6f\n", e_lut.max_abs, e_lut.rel_l2);
        std::printf("  SLM-LUT  BF16 vs Baseline BF16  : max_abs=%.6f  rel_l2=%.6f\n", e_vs_base.max_abs, e_vs_base.rel_l2);

        sycl::free(d_raw, q); sycl::free(d_ptrs, q); sycl::free(d_tiles, q);
        sycl::free(d_x, q); sycl::free(d_a_bf16, q); sycl::free(d_b_vnni, q);
        sycl::free(d_c_base, q); sycl::free(d_c_lut, q);
    }

    // =========================================================================
    // 2. Speed benchmark: 64 experts x M=512 (1/4 layer -> x4 = 256 exp, x160 = 40L 16K eq)
    // =========================================================================
    {
        constexpr int NB = 64;
        constexpr int M_PER_EXP = 512;
        constexpr int TILES_PER_EXP = M_PER_EXP / 64;
        constexpr int TOTAL_PAIRS = NB * M_PER_EXP;     // 32,768
        constexpr int TOTAL_TILES = NB * TILES_PER_EXP; // 512
        constexpr int REPS = 10;

        uint8_t * d_raw = sycl::malloc_device<uint8_t>(static_cast<size_t>(NB) * EXP_TOTAL_BYTES, q);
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
        EsimdMoeTile * d_tiles = sycl::malloc_device<EsimdMoeTile>(TOTAL_TILES, q);
        q.memcpy(d_tiles, h_tiles.data(), TOTAL_TILES * sizeof(EsimdMoeTile));

        uint16_t * d_a_bf16 = sycl::malloc_device<uint16_t>(static_cast<size_t>(TOTAL_PAIRS) * K, q);
        uint16_t * d_b_vnni = sycl::malloc_device<uint16_t>(static_cast<size_t>(NB) * N * K, q);
        float * d_c = sycl::malloc_device<float>(static_cast<size_t>(TOTAL_PAIRS) * N, q);
        q.memset(d_a_bf16, 0x3c, static_cast<size_t>(TOTAL_PAIRS) * K * sizeof(uint16_t));
        q.memset(d_c, 0, static_cast<size_t>(TOTAL_PAIRS) * N * sizeof(float));
        q.wait();

        auto time_ms = [&](auto && fn) {
            fn();
            q.wait();
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < REPS; ++r) fn();
            q.wait();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / REPS;
        };

        const double ms_unpack = time_ms([&]() {
            launch_moe_unpack_gu_iq4xs_to_vnni2(q, d_ptrs, NB, d_b_vnni);
        });
        const double ms_bf16 = time_ms([&]() {
            launch_esimd_bf16_grouped_gemm<N, K>(q, d_tiles, TOTAL_TILES, d_a_bf16, d_b_vnni, d_c);
        });
        const double ms_base_tot = ms_unpack + ms_bf16;

        const double ms_lut = time_ms([&]() {
            launch_esimd_iq4xs_slm_lut_grouped_gemm<N, K>(q, d_tiles, TOTAL_TILES, d_a_bf16, d_ptrs, d_c);
        });

        constexpr double SCALE_40L = 4.0 * 40.0; // 64 exp -> 256 exp/layer x 40 layers
        const double ops = 2.0 * NB * M_PER_EXP * N * K;

        std::printf("\n=== Speed (64 exp x M=512 x N=%d x K=%d; 40L 16K eq = x160) ===\n", N, K);
        std::printf("  [Baseline] unpack_gu_iq4xs_to_vnni2 : %6.3f ms  | 40L eq: %6.1f ms\n",
                    ms_unpack, ms_unpack * SCALE_40L);
        std::printf("  [Baseline] bf16_grouped_gemm        : %6.3f ms  | 40L eq: %6.1f ms  (%5.2f TFLOPS)\n",
                    ms_bf16, ms_bf16 * SCALE_40L, ops / (ms_bf16 * 1e-3) / 1e12);
        std::printf("  [Baseline] TOTAL (unpack + gemm)    : %6.3f ms  | 40L eq: %6.1f ms  (%5.2f eff TFLOPS)\n",
                    ms_base_tot, ms_base_tot * SCALE_40L, ops / (ms_base_tot * 1e-3) / 1e12);
        std::printf("  [SLM-LUT]  iq4xs_slm_lut_gemm       : %6.3f ms  | 40L eq: %6.1f ms  (%5.2f eff TFLOPS) [%.2fx vs Baseline TOTAL]\n",
                    ms_lut, ms_lut * SCALE_40L, ops / (ms_lut * 1e-3) / 1e12, ms_base_tot / ms_lut);

        sycl::free(d_raw, q); sycl::free(d_ptrs, q); sycl::free(d_tiles, q);
        sycl::free(d_a_bf16, q); sycl::free(d_b_vnni, q); sycl::free(d_c, q);
    }

    return 0;
}
