#pragma once
// 2-Pass Chunk-32 ESIMD FP16 XMX WY V3 GDN (DeltaNet) Prefill for Intel Arc A750 (DG2).
//
// Zero-spill, 100%-vectorized SLM version (no scalar SLM scatter loops):
//   - Pass 1 (launch_gdn_wy_prep_v3_esimd): Grid (h_k=16, n_chunks), WG=16, SLM=21 KB
//   - Pass 2 (launch_gdn_wy_scan_v3_esimd): Grid (v_tiles=4, h_v=32) = 128 WGs, WG=16, SLM=16 KB
//
// Fallback switch: QWEN4_NO_GDN_WY=1

#include "qwen4_config.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace qwen4::gpu {

struct alignas(16) GdnWyChunkRec {
    sycl::half t_f16[32][32];     // 2,048 B: T * t_scale (unit lower-triangular)
    sycl::half p_f16[32][32];     // 2,048 B: P * p_scale (lower-triangular)
    float  beta[32];              //   128 B
    float  exp_G[32];             //   128 B: exp(G[t])
    float  exp_Glast_m_G[32];     //   128 B: exp(G_last - G[t])
    float  G_last_exp;            //     4 B: exp(G_last)
    float  t_inv_scale;           //     4 B: 1.0f / t_scale
    float  p_inv_scale;           //     4 B: 1.0f / p_scale
    int32_t nb;                   //     4 B: valid tokens in this chunk (1..32)
    uint32_t pad[92];             //   368 B -> total 4,864 B
};
static_assert(sizeof(GdnWyChunkRec) == 4864u);

namespace gdn_wy_detail {

// Transpose 8x8 u32 [n=0..7][kp=0..7] -> VNNI-2 [kp=0..7][n=0..7] for DPAS B operand (K=16, N=8).
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<sycl::half, 128>
pack_bt_vnni(sycl::ext::intel::esimd::simd<uint32_t, 64> raw) {
    namespace esimd = sycl::ext::intel::esimd;
    esimd::simd<uint32_t, 64> vnni;
    #pragma unroll
    for (int kp = 0; kp < 8; ++kp) {
        vnni.template select<8, 1>(kp * 8) = raw.template select<8, 8>(kp);
    }
    return vnni.template bit_cast_view<sycl::half>();
}

// Pack 16x8 row-major [k=0..15][n=0..7] fp16 from SLM (row stride = row_stride_bytes)
// into VNNI-2 [kp=0..7][n=0..7] of (half, half) for DPAS B operand!
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<sycl::half, 128>
load_b_rowmajor_vnni(uint32_t base_byte_off, uint32_t row_stride_bytes) {
    namespace esimd = sycl::ext::intel::esimd;
    esimd::simd<sycl::half, 128> out;
    #pragma unroll
    for (int kp = 0; kp < 8; ++kp) {
        esimd::simd<sycl::half, 8> e = esimd::slm_block_load<sycl::half, 8>(base_byte_off + static_cast<uint32_t>(2 * kp) * row_stride_bytes);
        esimd::simd<sycl::half, 8> o = esimd::slm_block_load<sycl::half, 8>(base_byte_off + static_cast<uint32_t>(2 * kp + 1) * row_stride_bytes);
        auto dst = out.template select<16, 1>(kp * 16);
        dst.template select<8, 2>(0) = e;
        dst.template select<8, 2>(1) = o;
    }
    return out;
}

SYCL_ESIMD_FUNCTION inline void pow2_scale_for_fp16(float max_abs, float & scale, float & inv_scale) {
    if (!(max_abs > 1e-12f)) {
        scale = 1.0f;
        inv_scale = 1.0f;
        return;
    }
    uint32_t bits = sycl::bit_cast<uint32_t>(max_abs);
    int32_t exp_val = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    int32_t shift = 2 - exp_val;
    if (shift > 14) shift = 14;
    if (shift < -120) shift = -120;
    scale     = sycl::bit_cast<float>(static_cast<uint32_t>(shift + 127) << 23);
    inv_scale = sycl::bit_cast<float>(static_cast<uint32_t>(-shift + 127) << 23);
}

template <int N>
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<sycl::half, N>
to_fp16_clamped(sycl::ext::intel::esimd::simd<float, N> v) {
    namespace esimd = sycl::ext::intel::esimd;
    v = esimd::max(esimd::min(v, esimd::simd<float, N>(65504.0f)), esimd::simd<float, N>(-65504.0f));
    esimd::simd<sycl::half, N> h = v;
    return h;
}

template <typename StateT>
SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<float, 16>
load_state16(const StateT * ptr) {
    namespace esimd = sycl::ext::intel::esimd;
    if constexpr (std::is_same_v<StateT, sycl::half>) {
        return esimd::block_load<sycl::half, 16>(ptr);
    } else {
        return esimd::block_load<float, 16>(ptr);
    }
}

template <typename StateT>
SYCL_ESIMD_FUNCTION inline void
store_state16(StateT * ptr, sycl::ext::intel::esimd::simd<float, 16> v) {
    namespace esimd = sycl::ext::intel::esimd;
    if constexpr (std::is_same_v<StateT, sycl::half>) {
        esimd::simd<sycl::half, 16> h = to_fp16_clamped<16>(v);
        esimd::block_store<sycl::half, 16>(ptr, h);
    } else {
        esimd::block_store<float, 16>(ptr, v);
    }
}

} // namespace gdn_wy_detail

struct alignas(16) GdnWyQKChunk {
    sycl::half q_f16[8][32][16];  // 8,192 B: [ks=0..7][t=0..31][16 fp16], exact SLM layout!
    sycl::half k_f16[8][32][16];  // 8,192 B: [ks=0..7][t=0..31][16 fp16], exact SLM layout!
};
static_assert(sizeof(GdnWyQKChunk) == 16384u);

// Pass 1: Grid (h_k=16, n_chunks), WG=16 ESIMD threads, SLM=21,504 B.
inline void launch_gdn_wy_prep_v3_esimd(
        sycl::queue & q,
        const float * conv_out,
        const float * ba,
        const float * dt_bias,
        const float * ssm_a,
        GdnWyChunkRec * recs,
        GdnWyQKChunk * qk_chunks,     // [16 * n_chunks] contiguous FP16 Q/K for L2-resident Pass 2
        int32_t n_tokens) {
    constexpr int C = 32;
    const int32_t n_chunks = (n_tokens + C - 1) / C;
    if (n_chunks <= 0) return;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(SSM_N_GROUP) * 16, static_cast<size_t>(n_chunks)),
                              sycl::range<2>(16, 1)),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                namespace esimd = sycl::ext::intel::esimd;
                namespace xmx   = sycl::ext::intel::esimd::xmx;

                constexpr uint32_t SLM_BYTES = 21504u;
                esimd::slm_init<SLM_BYTES>();

                constexpr uint32_t SLM_Q = 0u;
                constexpr uint32_t SLM_K = 8192u;

                const int32_t kh  = static_cast<int32_t>(item.get_group(0));
                const int32_t ci  = static_cast<int32_t>(item.get_group(1));
                const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
                const int32_t t0  = ci * C;
                const int32_t nb  = (n_tokens - t0 < C) ? (n_tokens - t0) : C;

                GdnWyQKChunk & qkc = qk_chunks[static_cast<size_t>(kh) * n_chunks + ci];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int32_t row = lid + r * 16;
                    if (row < nb) {
                        const float * cptr = conv_out + static_cast<size_t>(t0 + row) * SSM_CONV_DIM;
                        const float * qptr = cptr + kh * SSM_D_STATE;
                        const float * kptr = cptr + SSM_KEY_DIM + kh * SSM_D_STATE;
                        #pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            esimd::simd<sycl::half, 16> qh  = esimd::block_load<float, 16>(qptr + ks * 16);
                            esimd::simd<sycl::half, 16> khv = esimd::block_load<float, 16>(kptr + ks * 16);
                            esimd::slm_block_store<sycl::half, 16>(SLM_Q + static_cast<uint32_t>((ks * 32 + row) * 32), qh);
                            esimd::slm_block_store<sycl::half, 16>(SLM_K + static_cast<uint32_t>((ks * 32 + row) * 32), khv);
                            esimd::block_store<sycl::half, 16>(&qkc.q_f16[ks][row][0], qh);
                            esimd::block_store<sycl::half, 16>(&qkc.k_f16[ks][row][0], khv);
                        }
                    } else {
                        esimd::simd<sycl::half, 16> z(sycl::half(0.0f));
                        #pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            esimd::slm_block_store<sycl::half, 16>(SLM_Q + static_cast<uint32_t>((ks * 32 + row) * 32), z);
                            esimd::slm_block_store<sycl::half, 16>(SLM_K + static_cast<uint32_t>((ks * 32 + row) * 32), z);
                            esimd::block_store<sycl::half, 16>(&qkc.q_f16[ks][row][0], z);
                            esimd::block_store<sycl::half, 16>(&qkc.k_f16[ks][row][0], z);
                        }
                    }
                }
                esimd::barrier();

                const int32_t r_tile = lid >> 2;
                const int32_t c_tile = lid & 3;
                esimd::simd<float, 64> qk_acc(0.0f);
                esimd::simd<float, 64> kk_acc(0.0f);

                if (c_tile <= r_tile) {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        esimd::simd<sycl::half, 128> a_q = esimd::slm_block_load<sycl::half, 128>(
                            SLM_Q + static_cast<uint32_t>((ks * 32 + r_tile * 8) * 32));
                        esimd::simd<sycl::half, 128> a_k = esimd::slm_block_load<sycl::half, 128>(
                            SLM_K + static_cast<uint32_t>((ks * 32 + r_tile * 8) * 32));
                        esimd::simd<uint32_t, 64> b_k_raw = esimd::slm_block_load<uint32_t, 64>(
                            SLM_K + static_cast<uint32_t>((ks * 32 + c_tile * 8) * 32));
                        esimd::simd<sycl::half, 128> b_k = gdn_wy_detail::pack_bt_vnni(b_k_raw);

                        qk_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                                           xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(qk_acc, b_k, a_q);
                        kk_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                                           xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(kk_acc, b_k, a_k);
                    }
                }
                esimd::barrier();

                constexpr uint32_t SLM_QK   = 0u;
                constexpr uint32_t SLM_KK   = 4096u;
                constexpr uint32_t SLM_A    = 8192u;
                constexpr uint32_t SLM_T    = 12288u;
                constexpr uint32_t SLM_P    = 16384u;
                constexpr uint32_t SLM_G    = 20480u;
                constexpr uint32_t SLM_BETA = 20608u;
                constexpr uint32_t SLM_MAXT = 20736u;
                constexpr uint32_t SLM_MAXP = 20800u;

                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t off = static_cast<uint32_t>(((r_tile * 8 + i) * 32 + c_tile * 8) * 4);
                    esimd::slm_block_store<float, 8>(SLM_QK + off, qk_acc.template select<8, 1>(i * 8));
                    esimd::slm_block_store<float, 8>(SLM_KK + off, kk_acc.template select<8, 1>(i * 8));
                }
                esimd::barrier();

                for (int vr = 0; vr < 2; ++vr) {
                    const int32_t vh = kh + vr * SSM_N_GROUP;
                    GdnWyChunkRec & rec = recs[static_cast<size_t>(vh) * n_chunks + ci];

                    // All 16 threads compute beta & log_g for 2 tokens in parallel (eliminates Thread-0 serial exp/log!)
                    {
                        const float dt_b = dt_bias[vh];
                        const float sa   = ssm_a[vh];
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const int32_t t = lid + r * 16;
                            float bv = 0.0f;
                            float lg = 0.0f;
                            if (t < nb) {
                                const float beta_raw  = ba[static_cast<size_t>(t0 + t) * 2 * SSM_DT_RANK + vh];
                                const float alpha_raw = ba[static_cast<size_t>(t0 + t) * 2 * SSM_DT_RANK + SSM_DT_RANK + vh];
                                bv = 1.0f / (1.0f + esimd::exp(-beta_raw));
                                const float a_dt = alpha_raw + dt_b;
                                const float sp = (a_dt > 20.0f) ? a_dt : esimd::log(1.0f + esimd::exp(a_dt));
                                lg = sp * sa;
                            }
                            esimd::slm_scalar_store<float>(SLM_BETA + static_cast<uint32_t>(t * 4), bv);
                            esimd::slm_scalar_store<float>(SLM_G    + static_cast<uint32_t>(t * 4), lg);
                        }
                    }
                    esimd::barrier();
                    if (lid == 0) {
                        esimd::simd<float, 32> lg_v = esimd::slm_block_load<float, 32>(SLM_G);
                        esimd::simd<float, 32> bv_v = esimd::slm_block_load<float, 32>(SLM_BETA);
                        float g_acc = 0.0f;
                        esimd::simd<float, 32> g_v;
                        for (int t = 0; t < C; ++t) {
                            if (t < nb) g_acc += static_cast<float>(lg_v[t]);
                            g_v[t] = g_acc;
                        }
                        esimd::slm_block_store<float, 32>(SLM_G, g_v);
                        esimd::block_store<float, 32>(rec.beta, bv_v);
                        esimd::simd<int32_t, 32> idx32_0(0, 1);
                        esimd::simd<float, 32> exp_g_v = esimd::exp(g_v);
                        exp_g_v.merge(0.0f, idx32_0 >= nb);
                        esimd::block_store<float, 32>(rec.exp_G, exp_g_v);
                        const float g_last = static_cast<float>(g_v[nb - 1]);
                        rec.G_last_exp = esimd::exp(g_last);
                        rec.nb = nb;
                        esimd::simd<float, 32> exp_gm_v = esimd::exp(g_last - g_v);
                        exp_gm_v.merge(0.0f, idx32_0 >= nb);
                        esimd::block_store<float, 32>(rec.exp_Glast_m_G, exp_gm_v);
                    }
                    esimd::barrier();

                    float local_p_max = 0.0f;
                    esimd::simd<float, 32> g_vec = esimd::slm_block_load<float, 32>(SLM_G);
                    esimd::simd<int32_t, 32> idx32(0, 1);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int32_t t = lid + r * 16;
                        esimd::simd<float, 32> a_row(0.0f);
                        esimd::simd<float, 32> p_row(0.0f);
                        if (t < nb) {
                            const float gt = static_cast<float>(g_vec[t]);
                            const float bt = esimd::slm_scalar_load<float>(SLM_BETA + static_cast<uint32_t>(t * 4));
                            esimd::simd<float, 32> qk_row = esimd::slm_block_load<float, 32>(SLM_QK + static_cast<uint32_t>(t * 128));
                            esimd::simd<float, 32> kk_row = esimd::slm_block_load<float, 32>(SLM_KK + static_cast<uint32_t>(t * 128));
                            esimd::simd<float, 32> diff = gt - g_vec;
                            diff.merge(0.0f, idx32 > t);
                            esimd::simd<float, 32> dec = esimd::exp(diff);
                            p_row = dec * qk_row;
                            p_row.merge(0.0f, idx32 > t);
                            a_row = (bt * dec) * kk_row;
                            a_row.merge(0.0f, idx32 >= t);
                            const float row_pmax = esimd::hmax<float>(esimd::abs(p_row));
                            if (row_pmax > local_p_max) local_p_max = row_pmax;
                        }
                        esimd::slm_block_store<float, 32>(SLM_A + static_cast<uint32_t>(t * 128), a_row);
                        esimd::slm_block_store<float, 32>(SLM_P + static_cast<uint32_t>(t * 128), p_row);
                    }
                    esimd::slm_scalar_store<float>(SLM_MAXP + static_cast<uint32_t>(lid * 4), local_p_max);
                    esimd::barrier();

                    // Transpose A -> SLM_T temporarily so column k of A is contiguous [32] fp32!
                    // Then solve T = (I + A)^{-1} column-by-column using 32-wide SIMD FMA (0 scalar SLM loads!)
                    // Wait: we can read A_col[k] directly using 4x4 block transpose of SLM_A -> SLM_T:
                    {
                        esimd::simd<float, 64> blk_a;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            blk_a.template select<8, 1>(i * 8) = esimd::slm_block_load<float, 8>(
                                SLM_A + static_cast<uint32_t>(((r_tile * 8 + i) * 32 + c_tile * 8) * 4));
                        }
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            esimd::slm_block_store<float, 8>(
                                SLM_T + static_cast<uint32_t>(((c_tile * 8 + j) * 32 + r_tile * 8) * 4),
                                blk_a.template select<8, 8>(j));
                        }
                    }
                    esimd::barrier();

                    // Now SLM_T[k][0..31] holds column k of A! Solve 2 columns of T per thread in 32-wide SIMD
                    // and write T_transposed[s][0..31] into SLM_A (reusing SLM_A!).
                    float local_t_max = 1.0f;
                    #pragma unroll
                    for (int c_idx = 0; c_idx < 2; ++c_idx) {
                        const int32_t s = lid + c_idx * 16;
                        esimd::simd<float, 32> col_t(0.0f);
                        if (s < nb) {
                            col_t[s] = 1.0f;
                            for (int k = s; k < nb - 1; ++k) {
                                const float ck = static_cast<float>(col_t[k]);
                                esimd::simd<float, 32> a_col = esimd::slm_block_load<float, 32>(SLM_T + static_cast<uint32_t>(k * 128));
                                col_t -= ck * a_col;
                            }
                            const float col_tmax = esimd::hmax<float>(esimd::abs(col_t));
                            if (col_tmax > local_t_max) local_t_max = col_tmax;
                        }
                        esimd::slm_block_store<float, 32>(SLM_A + static_cast<uint32_t>(s * 128), col_t);
                    }
                    esimd::slm_scalar_store<float>(SLM_MAXT + static_cast<uint32_t>(lid * 4), local_t_max);
                    esimd::barrier();

                    // Transpose T_T (in SLM_A) -> row-major T (in SLM_T) via 8x8 register block transpose!
                    {
                        esimd::simd<float, 64> blk_t;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            blk_t.template select<8, 1>(i * 8) = esimd::slm_block_load<float, 8>(
                                SLM_A + static_cast<uint32_t>(((r_tile * 8 + i) * 32 + c_tile * 8) * 4));
                        }
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            esimd::slm_block_store<float, 8>(
                                SLM_T + static_cast<uint32_t>(((c_tile * 8 + j) * 32 + r_tile * 8) * 4),
                                blk_t.template select<8, 8>(j));
                        }
                    }
                    esimd::barrier();

                    float t_scale = 1.0f, t_inv = 1.0f;
                    float p_scale = 1.0f, p_inv = 1.0f;
                    {
                        esimd::simd<float, 16> mt = esimd::slm_block_load<float, 16>(SLM_MAXT);
                        esimd::simd<float, 16> mp = esimd::slm_block_load<float, 16>(SLM_MAXP);
                        gdn_wy_detail::pow2_scale_for_fp16(esimd::hmax<float>(mt), t_scale, t_inv);
                        gdn_wy_detail::pow2_scale_for_fp16(esimd::hmax<float>(mp), p_scale, p_inv);
                        if (lid == 0) {
                            rec.t_inv_scale = t_inv;
                            rec.p_inv_scale = p_inv;
                        }
                    }

                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int32_t t = lid + r * 16;
                        esimd::simd<sycl::half, 32> th = gdn_wy_detail::to_fp16_clamped<32>(esimd::slm_block_load<float, 32>(SLM_T + static_cast<uint32_t>(t * 128)) * t_scale);
                        esimd::simd<sycl::half, 32> ph = gdn_wy_detail::to_fp16_clamped<32>(esimd::slm_block_load<float, 32>(SLM_P + static_cast<uint32_t>(t * 128)) * p_scale);
                        esimd::block_store<sycl::half, 32>(&rec.t_f16[t][0], th);
                        esimd::block_store<sycl::half, 32>(&rec.p_f16[t][0], ph);
                    }
                    esimd::barrier();
                }
            });
    });
}

// Pass 2: Grid (v_tiles=4, h_v=32) = 128 WGs, WG=16 ESIMD threads, SLM=16,384 B (0 spill!).
template <typename StateT = float>
inline void launch_gdn_wy_scan_v3_esimd(
        sycl::queue & q,
        const float * conv_out,
        const GdnWyChunkRec * recs,
        const GdnWyQKChunk * qk_chunks,
        StateT * ssm_state,
        float * attn_out,
        int32_t n_tokens) {
    constexpr int C = 32;
    const int32_t n_chunks = (n_tokens + C - 1) / C;
    if (n_chunks <= 0) return;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(SSM_D_STATE));

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(4 * 16, static_cast<size_t>(SSM_DT_RANK)),
                              sycl::range<2>(16, 1)),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                namespace esimd = sycl::ext::intel::esimd;
                namespace xmx   = sycl::ext::intel::esimd::xmx;

                constexpr uint32_t SLM_BYTES = 16384u;
                esimd::slm_init<SLM_BYTES>();

                constexpr uint32_t SLM_BUF0 = 0u;     // 8,192 B
                constexpr uint32_t SLM_BUF1 = 8192u;  // 8,192 B

                const int32_t v_tile = static_cast<int32_t>(item.get_group(0));
                const int32_t vh     = static_cast<int32_t>(item.get_group(1));
                const int32_t kh     = vh % SSM_N_GROUP;
                const int32_t lid    = static_cast<int32_t>(item.get_local_id(0));
                const int32_t r_tile = lid >> 2;
                const int32_t c_tile = lid & 3;
                const int32_t v_base = v_tile * 32;

                // Resident S[8, 32] FP32 per thread = 2 * 128 floats = 32 GRFs
                esimd::simd<float, 128> s_blk0;
                esimd::simd<float, 128> s_blk1;

                StateT * S_vh = ssm_state + static_cast<size_t>(vh) * SSM_D_STATE * SSM_D_STATE;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const StateT * row_p = S_vh + static_cast<size_t>(v_base + r_tile * 8 + r) * SSM_D_STATE + c_tile * 32;
                    s_blk0.template select<16, 1>(r * 16) = gdn_wy_detail::load_state16(row_p);
                    s_blk1.template select<16, 1>(r * 16) = gdn_wy_detail::load_state16(row_p + 16);
                }

                for (int32_t ci = 0; ci < n_chunks; ++ci) {
                    const int32_t t0 = ci * C;
                    const GdnWyChunkRec & rec = recs[static_cast<size_t>(vh) * n_chunks + ci];
                    const GdnWyQKChunk & qkc  = qk_chunks[static_cast<size_t>(kh) * n_chunks + ci];
                    const int32_t nb = rec.nb;

                    // --- Phase A1: KS0 = K @ S^T [32, 32] ---
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int32_t vr = r_tile * 8 + r;
                        esimd::simd<sycl::half, 16> h0 = s_blk0.template select<16, 1>(r * 16);
                        esimd::simd<sycl::half, 16> h1 = s_blk1.template select<16, 1>(r * 16);
                        esimd::slm_block_store<sycl::half, 16>(SLM_BUF1 + static_cast<uint32_t>(((c_tile * 2 + 0) * 32 + vr) * 32), h0);
                        esimd::slm_block_store<sycl::half, 16>(SLM_BUF1 + static_cast<uint32_t>(((c_tile * 2 + 1) * 32 + vr) * 32), h1);
                    }
                    // Contiguous L2-resident 8 KB copy of k_f16 (16 threads x 8 x 32 halves = 8 KB!)
                    {
                        const sycl::half * k_src = &qkc.k_f16[0][0][0];
                        #pragma unroll
                        for (int blk = 0; blk < 8; ++blk) {
                            const uint32_t off = static_cast<uint32_t>((blk * 16 + lid) * 32);
                            esimd::slm_block_store<sycl::half, 32>(SLM_BUF0 + off * 2, esimd::block_load<sycl::half, 32>(k_src + off));
                        }
                    }
                    esimd::barrier();

                    esimd::simd<float, 64> ks0_acc(0.0f);
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        esimd::simd<sycl::half, 128> a_k = esimd::slm_block_load<sycl::half, 128>(
                            SLM_BUF0 + static_cast<uint32_t>((ks * 32 + r_tile * 8) * 32));
                        esimd::simd<uint32_t, 64> b_s_raw = esimd::slm_block_load<uint32_t, 64>(
                            SLM_BUF1 + static_cast<uint32_t>((ks * 32 + c_tile * 8) * 32));
                        ks0_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                                            xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(
                                                ks0_acc, gdn_wy_detail::pack_bt_vnni(b_s_raw), a_k);
                    }
                    esimd::barrier();

                    // --- Phase A2: QS0 = Q @ S^T [32, 32] (SLM_BUF1 still holds S!) ---
                    {
                        const sycl::half * q_src = &qkc.q_f16[0][0][0];
                        #pragma unroll
                        for (int blk = 0; blk < 8; ++blk) {
                            const uint32_t off = static_cast<uint32_t>((blk * 16 + lid) * 32);
                            esimd::slm_block_store<sycl::half, 32>(SLM_BUF0 + off * 2, esimd::block_load<sycl::half, 32>(q_src + off));
                        }
                    }
                    esimd::barrier();

                    esimd::simd<float, 64> qs0_acc(0.0f);
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        esimd::simd<sycl::half, 128> a_q = esimd::slm_block_load<sycl::half, 128>(
                            SLM_BUF0 + static_cast<uint32_t>((ks * 32 + r_tile * 8) * 32));
                        esimd::simd<uint32_t, 64> b_s_raw = esimd::slm_block_load<uint32_t, 64>(
                            SLM_BUF1 + static_cast<uint32_t>((ks * 32 + c_tile * 8) * 32));
                        qs0_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                                            xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(
                                                qs0_acc, gdn_wy_detail::pack_bt_vnni(b_s_raw), a_q);
                    }
                    esimd::barrier();

                    // --- Phase C/D: RHS (row-major [32][32]) -> U (row-major [32][32]) -> O ---
                    // Zero scalar SLM stores! Everything is row-major [t][v] (stride 64B = 32 halves)
                    // and load_b_rowmajor_vnni packs B directly from row-major SLM!
                    // SLM_BUF0 (8 KB): T[32][32] @ 0, P[32][32] @ 2048, RHS[32][32] @ 4096, U[32][32] @ 6144
                    // SLM_BUF1 (8 KB): US_T[32][32] @ 8192 (transposed [v][t] for Phase E), meta @ 10240
                    constexpr uint32_t SLM_T_F16 = 0u;
                    constexpr uint32_t SLM_P_F16 = 2048u;
                    constexpr uint32_t SLM_RHS   = 4096u;
                    constexpr uint32_t SLM_U     = 6144u;
                    constexpr uint32_t SLM_US_T  = 8192u;
                    constexpr uint32_t SLM_BETA  = 10240u;
                    constexpr uint32_t SLM_EXPG  = 10368u;
                    constexpr uint32_t SLM_EXPGM = 10496u;

                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int32_t row = lid + r * 16;
                        esimd::slm_block_store<sycl::half, 32>(SLM_T_F16 + static_cast<uint32_t>(row * 64),
                                                               esimd::block_load<sycl::half, 32>(&rec.t_f16[row][0]));
                        esimd::slm_block_store<sycl::half, 32>(SLM_P_F16 + static_cast<uint32_t>(row * 64),
                                                               esimd::block_load<sycl::half, 32>(&rec.p_f16[row][0]));
                    }
                    if (lid == 0) {
                        esimd::slm_block_store<float, 32>(SLM_BETA,  esimd::block_load<float, 32>(rec.beta));
                        esimd::slm_block_store<float, 32>(SLM_EXPG,  esimd::block_load<float, 32>(rec.exp_G));
                        esimd::slm_block_store<float, 32>(SLM_EXPGM, esimd::block_load<float, 32>(rec.exp_Glast_m_G));
                    }
                    esimd::barrier();

                    esimd::simd<float, 8> beta_r  = esimd::slm_block_load<float, 8>(SLM_BETA + static_cast<uint32_t>(r_tile * 32));
                    esimd::simd<float, 8> expg_r  = esimd::slm_block_load<float, 8>(SLM_EXPG + static_cast<uint32_t>(r_tile * 32));
                    esimd::simd<float, 8> expgm_r = esimd::slm_block_load<float, 8>(SLM_EXPGM + static_cast<uint32_t>(r_tile * 32));

                    // Compute RHS[t, v] and store row-major with vector block_store<half, 8>!
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int32_t t = r_tile * 8 + i;
                        esimd::simd<float, 8> v_val(0.0f);
                        if (t < nb) {
                            const float * vptr = conv_out + static_cast<size_t>(t0 + t) * SSM_CONV_DIM
                                               + 2 * SSM_KEY_DIM + vh * SSM_D_STATE + v_base + c_tile * 8;
                            v_val = esimd::block_load<float, 8>(vptr);
                        }
                        const float bi  = static_cast<float>(beta_r[i]);
                        const float egi = static_cast<float>(expg_r[i]);
                        esimd::simd<sycl::half, 8> rhs_h = gdn_wy_detail::to_fp16_clamped<8>(bi * (v_val - egi * ks0_acc.template select<8, 1>(i * 8)));
                        esimd::slm_block_store<sycl::half, 8>(SLM_RHS + static_cast<uint32_t>((t * 32 + c_tile * 8) * 2), rhs_h);
                    }
                    esimd::barrier();

                    // U = T @ RHS (row-major B loaded via load_b_rowmajor_vnni)
                    const int k_iters = (r_tile >= 2) ? 2 : 1;
                    {
                        esimd::simd<float, 64> u_acc(0.0f);
                        for (int ks = 0; ks < k_iters; ++ks) {
                            esimd::simd<sycl::half, 128> a_t;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                a_t.template select<16, 1>(i * 16) = esimd::slm_block_load<sycl::half, 16>(
                                    SLM_T_F16 + static_cast<uint32_t>(((r_tile * 8 + i) * 32 + ks * 16) * 2));
                            }
                            esimd::simd<sycl::half, 128> b_rhs = gdn_wy_detail::load_b_rowmajor_vnni(
                                SLM_RHS + static_cast<uint32_t>((ks * 16 * 32 + c_tile * 8) * 2), 64u);
                            u_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                                              xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(u_acc, b_rhs, a_t);
                        }
                        u_acc *= rec.t_inv_scale;

                        // Store U row-major to SLM_U (vector block_store<half, 8>)
                        // AND store U_scaled transposed [v][t] to SLM_US_T via register 8x8 transpose!
                        esimd::simd<sycl::half, 64> us_blk;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int32_t t = r_tile * 8 + i;
                            esimd::simd<float, 8> u_row = u_acc.template select<8, 1>(i * 8);
                            esimd::simd<sycl::half, 8> u_h = gdn_wy_detail::to_fp16_clamped<8>(u_row);
                            esimd::slm_block_store<sycl::half, 8>(SLM_U + static_cast<uint32_t>((t * 32 + c_tile * 8) * 2), u_h);
                            const float egmi = static_cast<float>(expgm_r[i]);
                            us_blk.template select<8, 1>(i * 8) = gdn_wy_detail::to_fp16_clamped<8>(u_row * egmi);
                        }
                        // Transpose 8x8 half in registers -> 8 vector stores of 8 halves to SLM_US_T[c_tile*8+j, r_tile*8..+7]
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            esimd::simd<sycl::half, 8> col_j = us_blk.template select<8, 8>(j);
                            esimd::slm_block_store<sycl::half, 8>(
                                SLM_US_T + static_cast<uint32_t>(((c_tile * 8 + j) * 32 + r_tile * 8) * 2), col_j);
                        }
                    }
                    esimd::barrier();

                    // O = q_scale * (exp_G * QS0 + P @ U)
                    {
                        esimd::simd<float, 64> pu_acc(0.0f);
                        for (int ks = 0; ks < k_iters; ++ks) {
                            esimd::simd<sycl::half, 128> a_p;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                a_p.template select<16, 1>(i * 16) = esimd::slm_block_load<sycl::half, 16>(
                                    SLM_P_F16 + static_cast<uint32_t>(((r_tile * 8 + i) * 32 + ks * 16) * 2));
                            }
                            esimd::simd<sycl::half, 128> b_u = gdn_wy_detail::load_b_rowmajor_vnni(
                                SLM_U + static_cast<uint32_t>((ks * 16 * 32 + c_tile * 8) * 2), 64u);
                            pu_acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                                               xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(pu_acc, b_u, a_p);
                        }
                        const float p_inv = rec.p_inv_scale;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int32_t t = r_tile * 8 + i;
                            if (t < nb) {
                                const float egi = static_cast<float>(expg_r[i]);
                                esimd::simd<float, 8> o_row =
                                    (egi * qs0_acc.template select<8, 1>(i * 8) +
                                     p_inv * pu_acc.template select<8, 1>(i * 8)) * q_scale;
                                esimd::block_store<float, 8>(
                                    attn_out + static_cast<size_t>(t0 + t) * SSM_VAL_DIM + vh * SSM_D_STATE + v_base + c_tile * 8,
                                    o_row);
                            }
                        }
                    }
                    esimd::barrier();

                    // --- Phase E: S = G_last_exp * S + U_scaled^T @ K [32, 128] ---
                    // Load K from L2-resident qkc.k_f16[ks=0..7][t=0..31][16] directly into SLM_BUF0 (8 KB contiguous)!
                    {
                        const sycl::half * k_src = &qkc.k_f16[0][0][0];
                        #pragma unroll
                        for (int blk = 0; blk < 8; ++blk) {
                            const uint32_t off = static_cast<uint32_t>((blk * 16 + lid) * 32);
                            esimd::slm_block_store<sycl::half, 32>(SLM_BUF0 + off * 2, esimd::block_load<sycl::half, 32>(k_src + off));
                        }
                    }
                    esimd::barrier();

                    const float gl_exp = rec.G_last_exp;
                    s_blk0 *= gl_exp;
                    s_blk1 *= gl_exp;

                    // Hoist ks outside q_idx: SLM_BUF0 holds K as [kb=0..7][t=0..31][16 fp16] (row stride = 32B!)
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        esimd::simd<sycl::half, 128> a_us;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            a_us.template select<16, 1>(i * 16) = esimd::slm_block_load<sycl::half, 16>(
                                SLM_US_T + static_cast<uint32_t>(((r_tile * 8 + i) * 32 + ks * 16) * 2));
                        }
                        #pragma unroll
                        for (int q_idx = 0; q_idx < 4; ++q_idx) {
                            esimd::simd<float, 64> ds(0.0f);
                            const int32_t kb = c_tile * 2 + (q_idx >> 1);
                            const int32_t half_off = (q_idx & 1) * 16; // 0 or 16 bytes (8 halves)
                            esimd::simd<sycl::half, 128> b_k = gdn_wy_detail::load_b_rowmajor_vnni(
                                SLM_BUF0 + static_cast<uint32_t>((kb * 32 + ks * 16) * 32 + half_off), 32u);
                            ds = xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                                           xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(ds, b_k, a_us);
                            if (q_idx == 0) {
                                #pragma unroll
                                for (int r = 0; r < 8; ++r) s_blk0.template select<8, 1>(r * 16 + 0) += ds.template select<8, 1>(r * 8);
                            } else if (q_idx == 1) {
                                #pragma unroll
                                for (int r = 0; r < 8; ++r) s_blk0.template select<8, 1>(r * 16 + 8) += ds.template select<8, 1>(r * 8);
                            } else if (q_idx == 2) {
                                #pragma unroll
                                for (int r = 0; r < 8; ++r) s_blk1.template select<8, 1>(r * 16 + 0) += ds.template select<8, 1>(r * 8);
                            } else {
                                #pragma unroll
                                for (int r = 0; r < 8; ++r) s_blk1.template select<8, 1>(r * 16 + 8) += ds.template select<8, 1>(r * 8);
                            }
                        }
                    }
                    esimd::barrier();
                }

                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    StateT * row_p = S_vh + static_cast<size_t>(v_base + r_tile * 8 + r) * SSM_D_STATE + c_tile * 32;
                    gdn_wy_detail::store_state16(row_p,      s_blk0.template select<16, 1>(r * 16));
                    gdn_wy_detail::store_state16(row_p + 16, s_blk1.template select<16, 1>(r * 16));
                }
            });
    });
}

} // namespace qwen4::gpu

