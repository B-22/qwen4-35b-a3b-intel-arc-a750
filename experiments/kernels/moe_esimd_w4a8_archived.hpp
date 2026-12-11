#pragma once
// Production Native Xe-HPG W4A8 (u4 x s8) DPAS Q4_K MoE Down Pipeline for Intel Arc A750 (DG2).
//
// Replaces the 3-step BF16 Down path in prefill:
//   OLD: launch_moe_swiglu_gu_to_bf16_esimd -> launch_moe_unpack_down_q4k_to_vnni2 -> launch_esimd_bf16_grouped_gemm<D_MODEL, D_FF_EXP, true>
//   NEW: launch_swiglu_to_q8_1_soa          -> launch_esimd_w4a8_q4k_grouped_gemm_scatter<D_MODEL, D_FF_EXP, true>
//
// Key properties:
//   - Zero global weight pre-unpack: reads raw Q4_K directly from exp_ptrs[exp_idx] + EXP_GATE_BYTES + EXP_UP_BYTES.
//   - Zero extra VRAM: A_q (int8_t[n_pairs, 512]) + A_ds (float2[n_pairs, 16]) <= 7.5 MiB for 12,288 pairs,
//     fitting directly inside the existing 48 MiB d_esimd_a scratch buffer via split_esimd_w4a8_act_buf().
//   - 4 KB SLM, 16 ESIMD threads/WG (4x4, 16x16/thread = 2x2 DPAS 8x8x32), 0 spills in 128-GRF mode.
//   - Hardware-verified exact u4 x s8 DPAS src1 layout: [4 depth-pairs of 8 nibbles][8 cols] uint32_t (stride 32 B).

#include "moe_esimd_bf16.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <cstddef>
#include <cstdint>

namespace qwen4::gpu {

// Carve SoA Q8_1 activation buffers (A_q + A_ds, both 64B-aligned) inside an existing scratch buffer
// (e.g. d_esimd_a, 48 MiB >= 7.5 MiB needed for ESIMD_MAX_PAIRS = 12,288).
inline void split_esimd_w4a8_act_buf(
        void * scratch_base,
        int32_t n_pairs,
        int8_t * & out_a_q,
        sycl::float2 * & out_a_ds,
        int32_t k_dim = D_FF_EXP) {
    const size_t q_bytes = (static_cast<size_t>(n_pairs) * static_cast<size_t>(k_dim) + 63u) & ~size_t(63u);
    uint8_t * base = reinterpret_cast<uint8_t *>(scratch_base);
    out_a_q  = reinterpret_cast<int8_t *>(base);
    out_a_ds = reinterpret_cast<sycl::float2 *>(base + q_bytes);
}

// Fused SwiGLU(gate, up) -> SoA Q8_1 quantization:
//   Input : gu_f32 [n_pairs, 2 * K_DIM] float (gate = [0..K_DIM-1], up = [K_DIM..2*K_DIM-1])
//   Output: dst_q  [n_pairs, K_DIM]      int8_t (32-element sub-blocks)
//           dst_ds [n_pairs, K_DIM / 32] sycl::float2 ({d = amax/127, S_x = d * sum(q)})
//
// 1 SG16 per 32-element sub-block (2 elements/lane): 100% coalesced float2 reads and uint16_t writes,
// hardware subgroup max/sum reductions, zero BF16 intermediate and zero separate quantization pass.
template <int K_DIM = D_FF_EXP>
inline void launch_swiglu_to_q8_1_soa(
        sycl::queue & q,
        const float * gu_f32,
        int8_t * dst_q,
        sycl::float2 * dst_ds,
        int32_t n_pairs) {
    static_assert(K_DIM % 32 == 0, "K_DIM must be a multiple of 32");
    if (n_pairs <= 0) return;

    constexpr int32_t NB32 = K_DIM / 32;
    constexpr int32_t SG   = 16;
    constexpr size_t  WG   = 256; // 16 subgroups/WG -> 16 sub-blocks/WG
    constexpr size_t  SGS_PER_WG = WG / SG;
    const size_t total_blks = static_cast<size_t>(n_pairs) * NB32;
    const size_t n_wgs      = (total_blks + SGS_PER_WG - 1) / SGS_PER_WG;

    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const size_t blk = item.get_global_id(0) / SG;
            if (blk >= total_blks) return;

            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const size_t p  = blk / NB32;
            const size_t kb = blk % NB32;

            const float * row = gu_f32 + p * static_cast<size_t>(2 * K_DIM);
            const size_t off  = kb * 32 + static_cast<size_t>(lid) * 2;
            const sycl::float2 g = *reinterpret_cast<const sycl::float2 *>(row + off);
            const sycl::float2 u = *reinterpret_cast<const sycl::float2 *>(row + K_DIM + off);

            auto silu = [](float x) { return x / (1.0f + sycl::exp(-x)); };
            const float v0 = silu(g.x()) * u.x();
            const float v1 = silu(g.y()) * u.y();

            const float local_amax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
            const float amax = sycl::reduce_over_group(sg, local_amax, sycl::maximum<float>());
            const float d     = amax * (1.0f / 127.0f);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;

            const int32_t q0 = sycl::clamp(static_cast<int32_t>(sycl::rint(v0 * inv_d)), -127, 127);
            const int32_t q1 = sycl::clamp(static_cast<int32_t>(sycl::rint(v1 * inv_d)), -127, 127);

            const uint16_t packed =
                static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
            reinterpret_cast<uint16_t *>(dst_q + blk * 32)[lid] = packed;

            const int32_t sum_q = sycl::reduce_over_group(sg, q0 + q1, sycl::plus<int32_t>());
            if (lid == 0) {
                dst_ds[blk] = sycl::float2(d, d * static_cast<float>(sum_q));
            }
        });
}

// 128-GRF 64x64 SLM-shared Native W4A8 (u4 x s8) DPAS Q4_K Grouped GEMM with fused BF16 scatter epilogue.
// - Reads raw Q4_K Down weights directly from exp_ptrs[exp_idx] + EXP_GATE_BYTES + EXP_UP_BYTES.
// - SLM = 4,096 B:
//     SLM_A   (2048 B): [64][32] int8_t
//     SLM_B   (1024 B): [8 n_blks][4 depth-pairs of 8 nibbles][8 cols] uint32_t (stride 32 B)
//     SLM_A_D ( 256 B): [64] float (s_x)
//     SLM_A_S ( 256 B): [64] float (S_x)
//     SLM_B_D ( 256 B): [64] float (d_w)
//     SLM_B_M ( 256 B): [64] float (m_w)
// - When SCATTER_BF16 == true (production): scatters BF16 outputs directly to
//   tok_exp_bf16[(tok_list[p] * N_EXPERTS_USED + slot_list[p]) * N_DIM] (matching launch_esimd_bf16_grouped_gemm).
// - When SCATTER_BF16 == false (testing/debug): writes contiguous FP32 outputs to C_f32[tok_off * N_DIM].
template <int N_DIM = D_MODEL, int K_DIM = D_FF_EXP, bool SCATTER_BF16 = true>
inline void launch_esimd_w4a8_q4k_grouped_gemm_scatter(
        sycl::queue & q,
        const EsimdMoeTile * tiles,
        int32_t n_tiles,
        const int8_t * A_q,
        const sycl::float2 * A_ds,
        uint8_t * const * exp_ptrs,
        float * C_f32 = nullptr,
        const int32_t * tok_list = nullptr,
        const int32_t * slot_list = nullptr,
        uint16_t * tok_exp_bf16 = nullptr) {
    static_assert(N_DIM % 64 == 0 && K_DIM % 256 == 0, "N_DIM must be mult of 64, K_DIM mult of 256");
    if (n_tiles <= 0) return;

    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx   = sycl::ext::intel::esimd::xmx;

    constexpr int BN = 64, WG = 16;
    constexpr int GN = N_DIM / BN;
    constexpr int NB32 = K_DIM / 32;
    constexpr size_t ROW_BYTES = (K_DIM / 256) * 144;
    const size_t n_wgs = static_cast<size_t>(n_tiles) * GN;

    q.parallel_for(sycl::nd_range<1>(n_wgs * WG, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<4096>();
        constexpr uint32_t SLM_A   = 0;    // 2048 B
        constexpr uint32_t SLM_B   = 2048; // 1024 B
        constexpr uint32_t SLM_A_D = 3072; //  256 B
        constexpr uint32_t SLM_A_S = 3328; //  256 B
        constexpr uint32_t SLM_B_D = 3584; //  256 B
        constexpr uint32_t SLM_B_M = 3840; //  256 B

        const size_t wg  = item.get_group(0);
        const int lid    = static_cast<int>(item.get_local_id(0));
        const int tm     = lid >> 2; // 0..3 (row tile of 16)
        const int tn     = lid & 3;  // 0..3 (col tile of 16)
        const int n_blk  = lid >> 1; // 0..7 (8-col DPAS block for cooperative B load)

        const int32_t t_idx = static_cast<int32_t>(wg / GN);
        const int32_t bn    = static_cast<int32_t>(wg % GN);
        const int32_t n0    = bn * BN;

        const EsimdMoeTile tile = tiles[t_idx];
        const int32_t tok_off = tile.tok_off;
        const int32_t tok_cnt = tile.tok_cnt;

        const int8_t * aq_base        = A_q + static_cast<size_t>(tok_off) * K_DIM;
        const sycl::float2 * ads_base = A_ds + static_cast<size_t>(tok_off) * NB32;
        const uint8_t * w_down_base   = exp_ptrs[tile.exp_idx] + EXP_GATE_BYTES + EXP_UP_BYTES;
        const uint8_t * w_thr_base    = w_down_base + static_cast<size_t>(n0 + lid * 4) * ROW_BYTES;

        esimd::simd<float, 64> acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

        auto accum_tile = [](esimd::simd<float, 64> & acc,
                             const esimd::simd<int32_t, 64> & p,
                             const esimd::simd<float, 8> & ad,
                             const esimd::simd<float, 8> & as,
                             const esimd::simd<float, 8> & bd,
                             const esimd::simd<float, 8> & bm) SYCL_ESIMD_FUNCTION {
            esimd::simd<float, 64> pf = esimd::convert<float>(p);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float s_x = ad[r];
                const float S_x = as[r];
                auto row = acc.template select<8, 1>(r * 8);
                auto pr  = pf.template select<8, 1>(r * 8);
                row = row + pr * (bd * s_x) - bm * S_x;
            }
        };

        #pragma unroll 1
        for (int kb = 0; kb < NB32; ++kb) {
            // 1. Cooperative load A_q [64][32] int8 + A_ds [64] {s_x, S_x}
            esimd::simd<float, 4> ad_v, as_v;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = lid * 4 + r;
                const int r_c = (row < tok_cnt) ? row : (tok_cnt - 1);
                esimd::simd<int8_t, 32> av =
                    esimd::block_load<int8_t, 32>(aq_base + static_cast<size_t>(r_c) * K_DIM + kb * 32);
                esimd::slm_block_store<int8_t, 32>(SLM_A + row * 32, av);
                const float * dsp = reinterpret_cast<const float *>(ads_base + static_cast<size_t>(r_c) * NB32 + kb);
                ad_v[r] = dsp[0];
                as_v[r] = dsp[1];
            }
            esimd::slm_block_store<float, 4>(SLM_A_D + lid * 16, ad_v);
            esimd::slm_block_store<float, 4>(SLM_A_S + lid * 16, as_v);

            // 2. Cooperative load + in-register nibble-pack B (raw Q4_K -> u4 VNNI-4)
            const int sb = kb >> 3;
            const int j  = kb & 7;
            const int c  = j >> 1;
            const int hi = j & 1;
            const uint32_t sh_nib = static_cast<uint32_t>(hi * 4);

            esimd::simd<float, 4> bd_v, bm_v;
            const uint32_t b_col_base = SLM_B + static_cast<uint32_t>(n_blk * 128 + (lid & 1) * 16);

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t * blk = w_thr_base + static_cast<size_t>(r) * ROW_BYTES + static_cast<size_t>(sb) * 144;
                esimd::simd<uint32_t, 4> hdr = esimd::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t *>(blk));
                const uint32_t dd = hdr[0];
                const uint32_t s0 = hdr[1];
                const uint32_t s1 = hdr[2];
                const uint32_t s2 = hdr[3];
                const float d    = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(dd & 0xFFFFu)));
                const float dmin = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(dd >> 16)));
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
                bd_v[r] = d * static_cast<float>(sc);
                bm_v[r] = dmin * static_cast<float>(mn);

                esimd::simd<uint32_t, 8> raw =
                    esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(blk + 16 + c * 32));
                esimd::simd<uint32_t, 8> t = (raw >> sh_nib) & 0x0F0F0F0Fu;
                esimd::simd<uint32_t, 8> p16 = (t & 0x0Fu)
                                             | ((t >> 4) & 0xF0u)
                                             | ((t >> 8) & 0xF00u)
                                             | ((t >> 12) & 0xF000u);
                // Hardware u4 x s8 DPAS src1 layout: [4 depth-pairs of 8 nibbles][8 cols] uint32_t (stride 32 B)
                esimd::simd<uint32_t, 4> pk32 = p16.template select<4, 2>(0)
                                              | (p16.template select<4, 2>(1) << 16);
                esimd::simd<uint32_t, 4> off(b_col_base + static_cast<uint32_t>(r * 4), 32u);
                esimd::slm_scatter<uint32_t, 4>(off, pk32);
            }
            esimd::slm_block_store<float, 4>(SLM_B_D + lid * 16, bd_v);
            esimd::slm_block_store<float, 4>(SLM_B_M + lid * 16, bm_v);

            esimd::barrier();

            // 3. Load A/B/meta from SLM and run 2x2 native u4 x s8 DPAS + delayed FP32 FMA
            esimd::simd<int8_t, 256> a0 = esimd::slm_block_load<int8_t, 256>(SLM_A + (tm * 16 + 0) * 32);
            esimd::simd<int8_t, 256> a1 = esimd::slm_block_load<int8_t, 256>(SLM_A + (tm * 16 + 8) * 32);
            esimd::simd<uint8_t, 128> b0 = esimd::slm_block_load<uint8_t, 128>(SLM_B + (tn * 2 + 0) * 128);
            esimd::simd<uint8_t, 128> b1 = esimd::slm_block_load<uint8_t, 128>(SLM_B + (tn * 2 + 1) * 128);

            esimd::simd<float, 8> ad0 = esimd::slm_block_load<float, 8>(SLM_A_D + (tm * 16 + 0) * 4);
            esimd::simd<float, 8> ad1 = esimd::slm_block_load<float, 8>(SLM_A_D + (tm * 16 + 8) * 4);
            esimd::simd<float, 8> as0 = esimd::slm_block_load<float, 8>(SLM_A_S + (tm * 16 + 0) * 4);
            esimd::simd<float, 8> as1 = esimd::slm_block_load<float, 8>(SLM_A_S + (tm * 16 + 8) * 4);
            esimd::simd<float, 8> bd0 = esimd::slm_block_load<float, 8>(SLM_B_D + (tn * 16 + 0) * 4);
            esimd::simd<float, 8> bd1 = esimd::slm_block_load<float, 8>(SLM_B_D + (tn * 16 + 8) * 4);
            esimd::simd<float, 8> bm0 = esimd::slm_block_load<float, 8>(SLM_B_M + (tn * 16 + 0) * 4);
            esimd::simd<float, 8> bm1 = esimd::slm_block_load<float, 8>(SLM_B_M + (tn * 16 + 8) * 4);

            {
                esimd::simd<int32_t, 64> p = xmx::dpas<8, 8, int32_t, uint8_t, int8_t,
                    xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(b0, a0);
                accum_tile(acc00, p, ad0, as0, bd0, bm0);
            }
            {
                esimd::simd<int32_t, 64> p = xmx::dpas<8, 8, int32_t, uint8_t, int8_t,
                    xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(b1, a0);
                accum_tile(acc01, p, ad0, as0, bd1, bm1);
            }
            {
                esimd::simd<int32_t, 64> p = xmx::dpas<8, 8, int32_t, uint8_t, int8_t,
                    xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(b0, a1);
                accum_tile(acc10, p, ad1, as1, bd0, bm0);
            }
            {
                esimd::simd<int32_t, 64> p = xmx::dpas<8, 8, int32_t, uint8_t, int8_t,
                    xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(b1, a1);
                accum_tile(acc11, p, ad1, as1, bd1, bm1);
            }

            esimd::barrier();
        }

        if constexpr (SCATTER_BF16) {
            auto f32_to_bf16_8 = [](esimd::simd<float, 8> v) SYCL_ESIMD_FUNCTION -> esimd::simd<uint16_t, 8> {
                esimd::simd<uint32_t, 8> u = v.template bit_cast_view<uint32_t>();
                u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
                return esimd::convert<uint16_t>(u);
            };
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int r0 = tm * 16 + r;
                if (r0 < tok_cnt) {
                    const int32_t p0 = tok_off + r0;
                    const size_t dst0 = static_cast<size_t>(tok_list[p0]) * N_EXPERTS_USED + slot_list[p0];
                    uint16_t * dp0 = tok_exp_bf16 + dst0 * N_DIM + n0 + tn * 16;
                    esimd::block_store<uint16_t, 8>(dp0 + 0, f32_to_bf16_8(acc00.template select<8, 1>(r * 8)));
                    esimd::block_store<uint16_t, 8>(dp0 + 8, f32_to_bf16_8(acc01.template select<8, 1>(r * 8)));
                }
                const int r1 = r0 + 8;
                if (r1 < tok_cnt) {
                    const int32_t p1 = tok_off + r1;
                    const size_t dst1 = static_cast<size_t>(tok_list[p1]) * N_EXPERTS_USED + slot_list[p1];
                    uint16_t * dp1 = tok_exp_bf16 + dst1 * N_DIM + n0 + tn * 16;
                    esimd::block_store<uint16_t, 8>(dp1 + 0, f32_to_bf16_8(acc10.template select<8, 1>(r * 8)));
                    esimd::block_store<uint16_t, 8>(dp1 + 8, f32_to_bf16_8(acc11.template select<8, 1>(r * 8)));
                }
            }
        } else {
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
        }
    });
}

} // namespace qwen4::gpu
