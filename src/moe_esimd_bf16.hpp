#pragma once

#include "mkl_prefill.hpp"
#include "moe_hit_soa.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

namespace qwen4::gpu {

struct EsimdMoeTile {
    int32_t exp_idx;  // 0 .. nb-1 inside current batch
    int32_t tok_off;  // start pair index in d_moe_a / d_moe_out
    int32_t tok_cnt;  // 1 .. 64 valid pairs in this tile
};

inline void launch_f32_to_bf16_vec(
        sycl::queue & q,
        const float * src,
        uint16_t * dst,
        size_t n_elems) {
    const size_t n4 = n_elems / 4;
    constexpr size_t WG = 256;
    const size_t global = ((n4 + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= n4) return;
        const sycl::float4 v = reinterpret_cast<const sycl::float4 *>(src)[idx];
        sycl::ushort4 out;
        out.x() = sycl::bit_cast<uint16_t>(sycl_bf16(v.x()));
        out.y() = sycl::bit_cast<uint16_t>(sycl_bf16(v.y()));
        out.z() = sycl::bit_cast<uint16_t>(sycl_bf16(v.z()));
        out.w() = sycl::bit_cast<uint16_t>(sycl_bf16(v.w()));
        reinterpret_cast<sycl::ushort4 *>(dst)[idx] = out;
    });
}

inline void launch_moe_gather_bf16_esimd(
        sycl::queue & q,
        const uint16_t * src_super,
        const int32_t * tok_list,
        uint16_t * dst_a,
        int32_t n_pairs) {
    if (n_pairs <= 0) return;
    constexpr size_t VEC_PER_ROW = D_MODEL / 8;
    const size_t total = static_cast<size_t>(n_pairs) * VEC_PER_ROW;
    constexpr size_t WG = 256;
    const size_t global = ((total + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total) return;
        const int32_t p = static_cast<int32_t>(idx / VEC_PER_ROW);
        const size_t v  = idx % VEC_PER_ROW;
        const int32_t tok = tok_list[p];
        reinterpret_cast<sycl::ushort8 *>(dst_a)[idx] =
            reinterpret_cast<const sycl::ushort8 *>(src_super + static_cast<size_t>(tok) * D_MODEL)[v];
    });
}

// Unpack nb experts' IQ4_XS gate+up [1024, 2048] directly into VNNI-2 BF16 [nb][1024/8][2048/16][8][8][2]
inline uint16_t finite_bf16_bits(float f) {
    // Decode directly from FP32 so finite weights > 65504 (which overflow FP16) are preserved in BF16;
    // only genuinely non-finite values (e.g. raw NaN scale in GGUF) are zeroed.
    const uint16_t b = sycl::bit_cast<uint16_t>(sycl_bf16(f));
    return ((b & 0x7f80u) == 0x7f80u) ? uint16_t(0) : b;
}

inline void launch_moe_unpack_gu_iq4xs_to_vnni2(
        sycl::queue & q,
        uint8_t * const * exp_ptrs,
        int32_t nb,
        uint16_t * dst_vnni) {
    if (nb <= 0) return;
    constexpr int32_t NB32 = D_MODEL / 32;              // 64
    constexpr int32_t NB16 = D_MODEL / 16;              // 128
    constexpr int32_t ROWS = 2 * D_FF_EXP;              // 1024
    constexpr size_t ROW_BYTES = (D_MODEL / 256) * 136; // 1088
    constexpr size_t EXP_VNNI_U32 = static_cast<size_t>(ROWS / 8) * NB16 * 64; // 1024*2048/2 u32
    const size_t blks_per_exp = static_cast<size_t>(ROWS) * NB32;
    const size_t total_blks = static_cast<size_t>(nb) * blks_per_exp;
    constexpr size_t WG = 256;
    const size_t global = ((total_blks + WG - 1) / WG) * WG;
    uint32_t * dst_u32 = reinterpret_cast<uint32_t *>(dst_vnni);
    const bool use_soa = !moesoa::moe_hit_soa_disabled();

    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total_blks) return;
        const int32_t bi   = static_cast<int32_t>(idx / blks_per_exp);
        const size_t  rem  = idx % blks_per_exp;
        const int32_t nl   = static_cast<int32_t>(rem & 7);
        const size_t  grp  = rem >> 3;
        const int32_t kb32 = static_cast<int32_t>(grp % NB32);
        const int32_t nblk = static_cast<int32_t>(grp / NB32);
        const int32_t row  = (nblk << 3) | nl;
        const uint8_t * base = exp_ptrs[bi];
        float w[32];
        if (use_soa) {
            const uint8_t * mat = (row < D_FF_EXP) ? base : (base + EXP_GATE_BYTES);
            const int32_t r_loc = (row < D_FF_EXP) ? row : (row - D_FF_EXP);
            moesoa::decode_iq4xs_soa_sub32(mat, r_loc, kb32, w);
        } else {
            const uint8_t * row_ptr = (row < D_FF_EXP)
                ? (base + static_cast<size_t>(row) * ROW_BYTES)
                : (base + EXP_GATE_BYTES + static_cast<size_t>(row - D_FF_EXP) * ROW_BYTES);
            xmx_detail::decode_sub32<GGMLType::IQ4_XS>(row_ptr, kb32, w);
        }


        uint32_t * d0 = dst_u32 + static_cast<size_t>(bi) * EXP_VNNI_U32
                                + (static_cast<size_t>(nblk) * NB16 + kb32 * 2 + 0) * 64 + nl;
        uint32_t * d1 = d0 + 64;
        #pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            const uint16_t a0 = finite_bf16_bits(w[kp * 2 + 0]);
            const uint16_t a1 = finite_bf16_bits(w[kp * 2 + 1]);
            d0[kp * 8] = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
            const uint16_t b0 = finite_bf16_bits(w[16 + kp * 2 + 0]);
            const uint16_t b1 = finite_bf16_bits(w[16 + kp * 2 + 1]);
            d1[kp * 8] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
    });
}

// Unpack nb experts' IQ4_XS gate+up [2*D_FF_EXP, D_MODEL] into contiguous row-major BF16
// [nb][2*D_FF_EXP][D_MODEL] for oneMKL BF16 XMX GEMM (preserves FP16-overflow finite values).
inline void launch_moe_unpack_gu_iq4xs_to_bf16_linear(
        sycl::queue & q,
        uint8_t * const * exp_ptrs,
        int32_t nb,
        uint16_t * dst_bf16) {
    if (nb <= 0) return;
    constexpr int32_t NB32 = D_MODEL / 32;              // 64
    constexpr int32_t ROWS = 2 * D_FF_EXP;              // 1024
    constexpr size_t ROW_BYTES = (D_MODEL / 256) * 136; // 1088
    constexpr size_t EXP_U16 = static_cast<size_t>(ROWS) * D_MODEL;
    const size_t blks_per_exp = static_cast<size_t>(ROWS) * NB32;
    const size_t total_blks = static_cast<size_t>(nb) * blks_per_exp;
    constexpr size_t WG = 256;
    const size_t global = ((total_blks + WG - 1) / WG) * WG;
    const bool use_soa = !moesoa::moe_hit_soa_disabled();

    // Order threads so consecutive lanes write consecutive uint4 (16B) chunks via SLM transpose
    // (or direct 16B uint4 writes with sub32 decoded into 4 x uint4 = 64B per block).
    // Even simpler: each work-group handles 4 rows x 64 kb32 (256 threads), packing into 16 KB SLM
    // or writing 4x sycl::uint4 directly with minimal store instructions.
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::uint4, 1> slm(sycl::range<1>(4 * NB32 * 4), h); // 16 KB: 4 rows * 2048 bf16
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(nb) * (ROWS / 4) * WG, WG),
            [=](sycl::nd_item<1> item) {
                const int32_t g_all = static_cast<int32_t>(item.get_group(0));
                const int32_t r_groups = ROWS / 4;
                const int32_t bi = g_all / r_groups;
                const int32_t rg = g_all % r_groups;
                const int32_t tid = static_cast<int32_t>(item.get_local_id(0));
                const int32_t r_loc_g = tid >> 6;     // 0..3
                const int32_t kb32    = tid & 63;     // 0..63
                const int32_t row     = rg * 4 + r_loc_g;
                const uint8_t * base  = exp_ptrs[bi];
                float w[32];
                if (use_soa) {
                    const uint8_t * mat = (row < D_FF_EXP) ? base : (base + EXP_GATE_BYTES);
                    const int32_t r_m   = (row < D_FF_EXP) ? row : (row - D_FF_EXP);
                    moesoa::decode_iq4xs_soa_sub32(mat, r_m, kb32, w);
                } else {
                    const uint8_t * row_ptr = (row < D_FF_EXP)
                        ? (base + static_cast<size_t>(row) * ROW_BYTES)
                        : (base + EXP_GATE_BYTES + static_cast<size_t>(row - D_FF_EXP) * ROW_BYTES);
                    xmx_detail::decode_sub32<GGMLType::IQ4_XS>(row_ptr, kb32, w);
                }
                sycl::uint4 * sp = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                const int32_t s_row = r_loc_g * (NB32 * 4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t p0 = static_cast<uint32_t>(finite_bf16_bits(w[i * 8 + 0])) | (static_cast<uint32_t>(finite_bf16_bits(w[i * 8 + 1])) << 16);
                    uint32_t p1 = static_cast<uint32_t>(finite_bf16_bits(w[i * 8 + 2])) | (static_cast<uint32_t>(finite_bf16_bits(w[i * 8 + 3])) << 16);
                    uint32_t p2 = static_cast<uint32_t>(finite_bf16_bits(w[i * 8 + 4])) | (static_cast<uint32_t>(finite_bf16_bits(w[i * 8 + 5])) << 16);
                    uint32_t p3 = static_cast<uint32_t>(finite_bf16_bits(w[i * 8 + 6])) | (static_cast<uint32_t>(finite_bf16_bits(w[i * 8 + 7])) << 16);
                    sp[s_row + kb32 * 4 + i] = sycl::uint4(p0, p1, p2, p3);
                }
                sycl::group_barrier(item.get_group());
                sycl::uint4 * dst_u4 = reinterpret_cast<sycl::uint4 *>(
                    dst_bf16 + static_cast<size_t>(bi) * EXP_U16 + static_cast<size_t>(rg * 4) * D_MODEL);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = i * WG + tid;
                    dst_u4[idx] = sp[idx];
                }
            });
    });
}

// Unpack nb experts' Q4_K down [2048, 512] directly into VNNI-2 BF16 [nb][2048/8][512/16][8][8][2]
inline void launch_moe_unpack_down_q4k_to_vnni2(
        sycl::queue & q,
        uint8_t * const * exp_ptrs,
        int32_t nb,
        uint16_t * dst_vnni) {
    if (nb <= 0) return;
    constexpr int32_t NB32 = D_FF_EXP / 32;              // 16
    constexpr int32_t NB16 = D_FF_EXP / 16;              // 32
    constexpr size_t ROW_BYTES = (D_FF_EXP / 256) * 144; // 288
    constexpr size_t EXP_VNNI_U32 = static_cast<size_t>(D_MODEL / 8) * NB16 * 64;
    const size_t blks_per_exp = static_cast<size_t>(D_MODEL) * NB32;
    const size_t total_blks = static_cast<size_t>(nb) * blks_per_exp;
    constexpr size_t WG = 256;
    const size_t global = ((total_blks + WG - 1) / WG) * WG;
    uint32_t * dst_u32 = reinterpret_cast<uint32_t *>(dst_vnni);
    const bool use_soa = !moesoa::moe_hit_soa_disabled();

    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total_blks) return;
        const int32_t bi   = static_cast<int32_t>(idx / blks_per_exp);
        const size_t  rem  = idx % blks_per_exp;
        const int32_t nl   = static_cast<int32_t>(rem & 7);
        const size_t  grp  = rem >> 3;
        const int32_t kb32 = static_cast<int32_t>(grp % NB32);
        const int32_t nblk = static_cast<int32_t>(grp / NB32);
        const int32_t row  = (nblk << 3) | nl;
        float w[32];
        if (use_soa) {
            moesoa::decode_q4k_soa_sub32(exp_ptrs[bi] + EXP_GATE_BYTES + EXP_UP_BYTES, row, kb32, w);
        } else {
            const uint8_t * row_ptr = exp_ptrs[bi] + EXP_GATE_BYTES + EXP_UP_BYTES + static_cast<size_t>(row) * ROW_BYTES;
            xmx_detail::decode_sub32<GGMLType::Q4_K>(row_ptr, kb32, w);
        }


        uint32_t * d0 = dst_u32 + static_cast<size_t>(bi) * EXP_VNNI_U32
                                + (static_cast<size_t>(nblk) * NB16 + kb32 * 2 + 0) * 64 + nl;
        uint32_t * d1 = d0 + 64;
        #pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            const uint16_t a0 = finite_bf16_bits(w[kp * 2 + 0]);
            const uint16_t a1 = finite_bf16_bits(w[kp * 2 + 1]);
            d0[kp * 8] = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
            const uint16_t b0 = finite_bf16_bits(w[16 + kp * 2 + 0]);
            const uint16_t b1 = finite_bf16_bits(w[16 + kp * 2 + 1]);
            d1[kp * 8] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
    });
}

// Single-launch 0-spill 64x64 SLM-shared ESIMD BF16->FP32 Grouped GEMM
template <int N_DIM, int K_DIM, bool SCATTER_BF16 = false>
inline void launch_esimd_bf16_grouped_gemm(
        sycl::queue & q,
        const EsimdMoeTile * tiles,
        int32_t n_tiles,
        const uint16_t * A_bf16,
        const uint16_t * B_vnni,
        float * C_f32,
        const int32_t * tok_list = nullptr,
        const int32_t * slot_list = nullptr,
        uint16_t * tok_exp_bf16 = nullptr) {
    if (n_tiles <= 0) return;
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx   = sycl::ext::intel::esimd::xmx;
    constexpr int BN = 64, WG = 16;
    constexpr int GN = N_DIM / BN;
    constexpr int NB32 = K_DIM / 32;
    constexpr int NB16 = K_DIM / 16;
    constexpr size_t EXP_B_ELEMS = static_cast<size_t>(N_DIM / 8) * NB16 * 128;
    const size_t n_wgs = static_cast<size_t>(n_tiles) * GN;

    q.parallel_for(sycl::nd_range<1>(n_wgs * WG, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<8192>();
        constexpr uint32_t SLM_A = 0;    // 4 KB: [2][64][16] bf16
        constexpr uint32_t SLM_B = 4096; // 4 KB: [2][8][128] bf16

        const size_t wg  = item.get_group(0);
        const int lid    = static_cast<int>(item.get_local_id(0));
        const int tm     = lid >> 2;
        const int tn     = lid & 3;

        const int32_t t_idx = static_cast<int32_t>(wg / GN);
        const int32_t bn    = static_cast<int32_t>(wg % GN);
        const int32_t n0    = bn * BN;

        const EsimdMoeTile tile = tiles[t_idx];
        const int32_t tok_off = tile.tok_off;
        const int32_t tok_cnt = tile.tok_cnt;
        const uint16_t * a_base = A_bf16 + static_cast<size_t>(tok_off) * K_DIM;
        const uint16_t * b_base = B_vnni + static_cast<size_t>(tile.exp_idx) * EXP_B_ELEMS;

        esimd::simd<float, 64> acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

        #pragma unroll 1
        for (int kb = 0; kb < NB32; ++kb) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = lid * 4 + r;
                const int r_c = (row < tok_cnt) ? row : (tok_cnt - 1);
                esimd::simd<uint16_t, 32> av = esimd::block_load<uint16_t, 32>(a_base + static_cast<size_t>(r_c) * K_DIM + kb * 32);
                esimd::slm_block_store<uint16_t, 16>(SLM_A + (0 * 64 + row) * 32, av.template select<16, 1>(0));
                esimd::slm_block_store<uint16_t, 16>(SLM_A + (1 * 64 + row) * 32, av.template select<16, 1>(16));
            }
            {
                const int nb_l = lid >> 1;
                const int ks   = lid & 1;
                const int nb_g = (n0 >> 3) + nb_l;
                esimd::simd<uint16_t, 128> bv =
                    esimd::block_load<uint16_t, 128>(b_base + (static_cast<size_t>(nb_g) * NB16 + kb * 2 + ks) * 128);
                esimd::slm_block_store<uint16_t, 128>(SLM_B + ((ks * 8 + nb_l) * 128) * 2, bv);
            }
            esimd::barrier();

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

inline void launch_moe_swiglu_gu_to_bf16_esimd(
        sycl::queue & q,
        const float * gu_f32,
        uint16_t * hid_bf16,
        int32_t n_pairs) {
    if (n_pairs <= 0) return;
    constexpr size_t VEC_PER_ROW = D_FF_EXP / 4;
    const size_t total = static_cast<size_t>(n_pairs) * VEC_PER_ROW;
    constexpr size_t WG = 256;
    const size_t global = ((total + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total) return;
        const size_t p = idx / VEC_PER_ROW;
        const size_t v = idx % VEC_PER_ROW;
        const float * row = gu_f32 + p * (2 * D_FF_EXP);
        const sycl::float4 g = reinterpret_cast<const sycl::float4 *>(row)[v];
        const sycl::float4 u = reinterpret_cast<const sycl::float4 *>(row + D_FF_EXP)[v];
        auto silu = [](float x) { return x / (1.0f + sycl::exp(-x)); };
        sycl::ushort4 out;
        out.x() = sycl::bit_cast<uint16_t>(sycl_bf16(silu(g.x()) * u.x()));
        out.y() = sycl::bit_cast<uint16_t>(sycl_bf16(silu(g.y()) * u.y()));
        out.z() = sycl::bit_cast<uint16_t>(sycl_bf16(silu(g.z()) * u.z()));
        out.w() = sycl::bit_cast<uint16_t>(sycl_bf16(silu(g.w()) * u.w()));
        reinterpret_cast<sycl::ushort4 *>(hid_bf16)[idx] = out;
    });
}

inline void launch_moe_scatter_bf16_esimd(
        sycl::queue & q,
        const float * down_f32,
        const int32_t * tok_list,
        const int32_t * slot_list,
        uint16_t * tok_exp_bf16,
        int32_t n_pairs) {
    if (n_pairs <= 0) return;
    constexpr size_t VEC_PER_ROW = D_MODEL / 4;
    const size_t total = static_cast<size_t>(n_pairs) * VEC_PER_ROW;
    constexpr size_t WG = 256;
    const size_t global = ((total + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total) return;
        const int32_t p = static_cast<int32_t>(idx / VEC_PER_ROW);
        const size_t v  = idx % VEC_PER_ROW;
        const size_t dst_row = static_cast<size_t>(tok_list[p]) * N_EXPERTS_USED + slot_list[p];
        const sycl::float4 x = reinterpret_cast<const sycl::float4 *>(down_f32)[idx];
        sycl::ushort4 out;
        out.x() = sycl::bit_cast<uint16_t>(sycl_bf16(x.x()));
        out.y() = sycl::bit_cast<uint16_t>(sycl_bf16(x.y()));
        out.z() = sycl::bit_cast<uint16_t>(sycl_bf16(x.z()));
        out.w() = sycl::bit_cast<uint16_t>(sycl_bf16(x.w()));
        reinterpret_cast<sycl::ushort4 *>(tok_exp_bf16 + dst_row * D_MODEL)[v] = out;
    });
}

inline void launch_moe_reduce_hc_add_bf16_esimd(
        sycl::queue & q,
        const uint16_t * tok_exp_bf16,
        const float * top_w,
        const float * hc_inject,
        float * res_hc_super,
        int32_t n_tokens) {
    constexpr size_t VEC_PER_TOK = D_MODEL / 4;
    const size_t total = static_cast<size_t>(n_tokens) * VEC_PER_TOK;
    constexpr size_t WG = 256;
    const size_t global = ((total + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total) return;
        const size_t t = idx / VEC_PER_TOK;
        const size_t v = idx % VEC_PER_TOK;
        const float * tw = top_w + t * N_EXPERTS_USED;
        sycl::float4 acc(0.0f);
        #pragma unroll
        for (int k = 0; k < N_EXPERTS_USED; ++k) {
            const float w = tw[k];
            const sycl::ushort4 b = reinterpret_cast<const sycl::ushort4 *>(
                tok_exp_bf16 + (t * N_EXPERTS_USED + k) * D_MODEL)[v];
            acc.x() = sycl::fma(w, static_cast<float>(sycl::bit_cast<sycl_bf16>(b.x())), acc.x());
            acc.y() = sycl::fma(w, static_cast<float>(sycl::bit_cast<sycl_bf16>(b.y())), acc.y());
            acc.z() = sycl::fma(w, static_cast<float>(sycl::bit_cast<sycl_bf16>(b.z())), acc.z());
            acc.w() = sycl::fma(w, static_cast<float>(sycl::bit_cast<sycl_bf16>(b.w())), acc.w());
        }
        const float * inj = hc_inject + t * HC_MULT;
        sycl::float4 * rbase = reinterpret_cast<sycl::float4 *>(res_hc_super + t * HC_DIM);
        #pragma unroll
        for (int s = 0; s < HC_MULT; ++s) {
            const float hw = 2.0f / (1.0f + sycl::exp(-inj[s]));
            rbase[s * VEC_PER_TOK + v] = sycl::fma(sycl::float4(hw), acc, rbase[s * VEC_PER_TOK + v]);
        }
    });
}

} // namespace qwen4::gpu
