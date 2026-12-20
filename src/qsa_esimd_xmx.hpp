#pragma once
// Single-Query (R=1) ESIMD FP16 XMX Sparse Attention kernel for Qwen4 QSA on Intel Arc A750 (DG2).
//
// Maps GQA_GROUP = 8 query heads sharing 1 KV head directly to Xe-HPG 8x8x16 FP16 DPAS:
//   - S = Q * K^T : [8, 256] x [256, 16] -> [8, 16] FP32 (2 DPAS/thread across 16 K-slices)
//   - O += P * V  : [8,  16] x [ 16, 256] -> [8, 256] FP32 (2 DPAS/thread across 16 D-slices)
//
// Hardware budget (DG2 acm-g10, 128-GRF mode):
//   - WG size : 16 ESIMD threads
//   - SLM     : 16,384 bytes exact (SLM_BUF0 = 8 KB K->V reused; SLM_BUF1 = 8 KB S-partials->P+alpha reused)
//   - Occupancy: 4 WGs/Xe-core * 16 threads = 64 HW threads/Xe-core (100% EU occupancy)
//   - Peak GRF: ~75 GRFs/thread (0 spills in 128-GRF mode)
//
// Drop-in replacement for launch_qsa_attn_sel_v3<NT, SPLITS, 16>; merges with launch_qsa_attn_merge_v2.

#include "qsa_sparse_gpu.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <cmath>
#include <cstdint>

namespace qwen4::gpu {

namespace qsa_xmx_detail {

SYCL_ESIMD_FUNCTION inline int32_t find_cached_way_esimd(
        const int32_t * cache_tags,
        int32_t set,
        int32_t b) {
    namespace esimd = sycl::ext::intel::esimd;
    esimd::simd<int32_t, QSA_HCACHE_WAYS> tags =
        esimd::block_load<int32_t, QSA_HCACHE_WAYS>(cache_tags + static_cast<size_t>(set) * QSA_HCACHE_WAYS);
    #pragma unroll
    for (int w = 0; w < QSA_HCACHE_WAYS; ++w) {
        if (tags[w] == b) return w;
    }
    return -1;
}

// Cooperatively loads 1 KV row (for token index lid in 0..15):
//   - K[lid, 0..255] -> SLM_BUF0 as [ks=0..15][r=lid][16 fp16] (32B per slice)
//   - V[lid, 0..255] -> v_row register (256 fp16 = 16 GRFs)
SYCL_ESIMD_FUNCTION inline void load_kv_row_esimd(
        const QsaKvSource & kv,
        int32_t p,
        int32_t kvh,
        int32_t cp0,
        int32_t cp1,
        int lid,
        bool valid,
        uint32_t slm_k_base,
        sycl::ext::intel::esimd::simd<sycl::half, HEAD_DIM> & v_row) {
    namespace esimd = sycl::ext::intel::esimd;

    if (!valid) {
        const esimd::simd<sycl::half, 16> z16(sycl::half(0.0f));
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            esimd::slm_block_store<sycl::half, 16>(
                slm_k_base + static_cast<uint32_t>((ks * 16 + lid) * 32), z16);
        }
        v_row = sycl::half(0.0f);
        return;
    }

    if (!kv.i8_pages || p == cp0 || p == cp1 || p < kv.stage_rows) {
        const uint16_t * kp = nullptr;
        const uint16_t * vp = nullptr;
        if (p == cp0) {
            const size_t off = static_cast<size_t>(kvh) * HEAD_DIM;
            kp = kv.cur_k0 + off;
            vp = kv.cur_v0 + off;
        } else if (p == cp1) {
            const size_t off = static_cast<size_t>(kvh) * HEAD_DIM;
            kp = kv.cur_k1 + off;
            vp = kv.cur_v1 + off;
        } else if (p < kv.stage_rows) {
            const size_t off = (static_cast<size_t>(p) * N_KV_HEADS + kvh) * HEAD_DIM;
            kp = kv.k_stage + off;
            vp = kv.v_stage + off;
        } else {
            if (kv.cache_blocks > 0) {
                const int32_t b   = p / IDX_KPOOL;
                const int32_t set = qsa_hcache_set(b, kv.cache_blocks / QSA_HCACHE_WAYS - 1);
                const int32_t way = find_cached_way_esimd(kv.cache_tags, set, b);
                if (way >= 0) {
                    const int32_t slot = set * QSA_HCACHE_WAYS + way;
                    const size_t off = ((static_cast<size_t>(slot) * IDX_KPOOL + p % IDX_KPOOL) * N_KV_HEADS + kvh) * HEAD_DIM;
                    kp = kv.cache_k + off;
                    vp = kv.cache_v + off;
                }
            }
            if (!kp) {
                const int32_t pg = p / KV_PAGE_TOKENS;
                const size_t off = (static_cast<size_t>(p % KV_PAGE_TOKENS) * N_KV_HEADS + kvh) * HEAD_DIM;
                kp = kv.k_pages[pg] + off;
                vp = kv.v_pages[pg] + off;
            }
        }

        const sycl::half * kh = reinterpret_cast<const sycl::half *>(kp);
        const sycl::half * vh = reinterpret_cast<const sycl::half *>(vp);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            esimd::simd<sycl::half, 64> kc = esimd::block_load<sycl::half, 64>(kh + c * 64);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                esimd::slm_block_store<sycl::half, 16>(
                    slm_k_base + static_cast<uint32_t>(((c * 4 + s) * 16 + lid) * 32),
                    kc.template select<16, 1>(s * 16));
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            v_row.template select<64, 1>(c * 64) = esimd::block_load<sycl::half, 64>(vh + c * 64);
        }
        return;
    }

    // Paged INT8 (K) + INT8/V4 (V) path
    const int32_t vr = kv.vram_rows_dev ? *kv.vram_rows_dev : kv.stage_rows;
    const uint8_t * kp_i8 = nullptr;
    const uint8_t * vp_i8 = nullptr;
    const size_t v_row_b  = kv.v4_pages ? QSA_V4_ROW_BYTES  : QSA_I8_ROW_BYTES;
    const size_t v_head_b = kv.v4_pages ? QSA_V4_HEAD_BYTES : QSA_I8_HEAD_BYTES;

    if (p >= vr && kv.cache_blocks > 0) {
        const int32_t b   = p / IDX_KPOOL;
        const int32_t set = qsa_hcache_set(b, kv.cache_blocks / QSA_HCACHE_WAYS - 1);
        const int32_t way = find_cached_way_esimd(kv.cache_tags, set, b);
        if (way >= 0) {
            const int32_t slot   = set * QSA_HCACHE_WAYS + way;
            const size_t row_idx = static_cast<size_t>(slot) * IDX_KPOOL + p % IDX_KPOOL;
            kp_i8 = reinterpret_cast<const uint8_t *>(kv.cache_k) + row_idx * QSA_I8_ROW_BYTES + static_cast<size_t>(kvh) * QSA_I8_HEAD_BYTES;
            vp_i8 = reinterpret_cast<const uint8_t *>(kv.cache_v) + row_idx * v_row_b + static_cast<size_t>(kvh) * v_head_b;
        }
    }
    if (!kp_i8) {
        const int32_t pg     = p / KV_PAGE_TOKENS;
        const size_t row_idx = static_cast<size_t>(p % KV_PAGE_TOKENS);
        kp_i8 = reinterpret_cast<const uint8_t *>(kv.k_pages[pg]) + row_idx * QSA_I8_ROW_BYTES + static_cast<size_t>(kvh) * QSA_I8_HEAD_BYTES;
        vp_i8 = reinterpret_cast<const uint8_t *>(kv.v_pages[pg]) + row_idx * v_row_b + static_cast<size_t>(kvh) * v_head_b;
    }

    // Dequantize K (8 x 32 int8 + 8 fp16 scales) -> SLM_BUF0
    {
        esimd::simd<float, 8> k_sc = esimd::convert<float>(
            esimd::block_load<sycl::half, 8>(reinterpret_cast<const sycl::half *>(kp_i8 + HEAD_DIM)));
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            esimd::simd<int8_t, 32> q = esimd::block_load<int8_t, 32>(
                reinterpret_cast<const int8_t *>(kp_i8) + b * 32);
            esimd::simd<sycl::half, 32> kh32 = esimd::convert<sycl::half>(
                esimd::convert<float>(q) * static_cast<float>(k_sc[b]));
            esimd::slm_block_store<sycl::half, 16>(
                slm_k_base + static_cast<uint32_t>(((b * 2 + 0) * 16 + lid) * 32),
                kh32.template select<16, 1>(0));
            esimd::slm_block_store<sycl::half, 16>(
                slm_k_base + static_cast<uint32_t>(((b * 2 + 1) * 16 + lid) * 32),
                kh32.template select<16, 1>(16));
        }
    }

    // Dequantize V -> v_row
    if (!kv.v4_pages) {
        esimd::simd<float, 8> v_sc = esimd::convert<float>(
            esimd::block_load<sycl::half, 8>(reinterpret_cast<const sycl::half *>(vp_i8 + HEAD_DIM)));
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            esimd::simd<int8_t, 32> q = esimd::block_load<int8_t, 32>(
                reinterpret_cast<const int8_t *>(vp_i8) + b * 32);
            v_row.template select<32, 1>(b * 32) = esimd::convert<sycl::half>(
                esimd::convert<float>(q) * static_cast<float>(v_sc[b]));
        }
    } else {
        esimd::simd<float, 8> v_sc = esimd::convert<float>(
            esimd::block_load<sycl::half, 8>(reinterpret_cast<const sycl::half *>(vp_i8 + (HEAD_DIM / 2))));
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            esimd::simd<uint8_t, 16> qb = esimd::block_load<uint8_t, 16>(vp_i8 + b * 16);
            esimd::simd<int32_t, 16> qi = esimd::convert<int32_t>(qb);
            esimd::simd<sycl::half, 16> lo = esimd::convert<sycl::half>(
                esimd::convert<float>((qi & 0x0F) - 8) * static_cast<float>(v_sc[b]));
            esimd::simd<sycl::half, 16> hi = esimd::convert<sycl::half>(
                esimd::convert<float>(((qi >> 4) & 0x0F) - 8) * static_cast<float>(v_sc[b]));
            v_row.template select<16, 2>(b * 32 + 0) = lo;
            v_row.template select<16, 2>(b * 32 + 1) = hi;
        }
    }
}

} // namespace qsa_xmx_detail

template <int NT, int SPLITS, int KV_TILE = 16>
inline void launch_qsa_attn_sel_esimd_xmx(
        sycl::queue & q,
        const float * q0_in,
        const float * q1_in,
        QsaKvSource kv,
        const int32_t * sel_pos,   // [NT][QSA_SEL_MAX]
        const int32_t * n_sel_dev, // [NT]
        float * part_o,            // [NT][N_KV_HEADS * SPLITS * GQA_GROUP][HEAD_DIM]
        float * part_ml,           // [NT][N_KV_HEADS * SPLITS * GQA_GROUP][2]
        int32_t n_tok = NT) {
    static_assert(KV_TILE == 16 && GQA_GROUP == 8 && HEAD_DIM == 256);
    if (n_tok <= 0) return;

    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx   = sycl::ext::intel::esimd::xmx;

    constexpr int WG   = 16;
    constexpr int ROWS = N_KV_HEADS * SPLITS * GQA_GROUP;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    const size_t n_wgs = static_cast<size_t>(n_tok) * N_KV_HEADS * SPLITS;

    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG, WG),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            esimd::slm_init<16384>();
            // SLM_BUF0 (8 KB): K [16 ks][16 r][16 fp16], reused for V [16 ds][16 r][16 fp16]
            // SLM_BUF1 (8 KB): S partials [16 ks][2 nb][64 f32], reused for P [8 gh][16 fp16] + alphas [8 gh][4 f32]
            constexpr uint32_t SLM_BUF0 = 0;
            constexpr uint32_t SLM_BUF1 = 8192;

            const int32_t wg_all = static_cast<int32_t>(item.get_group(0));
            const int32_t tok    = wg_all / (N_KV_HEADS * SPLITS);
            const int32_t w      = wg_all % (N_KV_HEADS * SPLITS);
            const int32_t kvh    = w / SPLITS;
            const int32_t sp     = w % SPLITS;
            const int lid        = static_cast<int>(item.get_local_id(0));

            const int32_t n_sel = n_sel_dev[tok];
            const int32_t lo    = static_cast<int32_t>((static_cast<int64_t>(n_sel) * sp) / SPLITS);
            const int32_t hi    = static_cast<int32_t>((static_cast<int64_t>(n_sel) * (sp + 1)) / SPLITS);
            const int32_t row_base = tok * ROWS + (kvh * SPLITS + sp) * GQA_GROUP;

            if (lo >= hi) {
                if (lid < GQA_GROUP) {
                    const int32_t row = row_base + lid;
                    part_ml[row * 2 + 0] = -1e30f;
                    part_ml[row * 2 + 1] = 0.0f;
                }
                const esimd::simd<float, 16> z16(0.0f);
                #pragma unroll
                for (int gh = 0; gh < GQA_GROUP; ++gh) {
                    float * dst = part_o + static_cast<size_t>(row_base + gh) * HEAD_DIM + lid * 16;
                    esimd::block_store<float, 16>(dst, z16);
                }
                return;
            }

            // Load Q slice [8 heads, 16 dims] -> register-resident FP16 A matrix (8 GRFs)
            const float * q_base = (NT == 0)
                ? (q0_in + static_cast<size_t>(tok) * N_Q_HEADS * HEAD_DIM)
                : (tok == 0 ? q0_in : q1_in);
            esimd::simd<sycl::half, 128> q_tile;
            #pragma unroll
            for (int gh = 0; gh < GQA_GROUP; ++gh) {
                esimd::simd<float, 16> qf = esimd::block_load<float, 16>(
                    q_base + static_cast<size_t>(kvh * GQA_GROUP + gh) * HEAD_DIM + lid * 16);
                q_tile.template select<16, 1>(gh * 16) = esimd::convert<sycl::half>(qf * kq_scale);
            }

            // Persistent O accumulators: [8 heads, 16 dims] = two 8x8 FP32 tiles (16 GRFs)
            esimd::simd<float, 64> o0(0.0f);
            esimd::simd<float, 64> o1(0.0f);
            float m_max = -1e30f;
            float l_sum = 0.0f;

            const int32_t * sp_tok = sel_pos + static_cast<size_t>(tok) * QSA_SEL_MAX;
            const int32_t cp0 = (kv.cur_n >= 1 && kv.cur_pos_dev) ? kv.cur_pos_dev[0] : -1;
            const int32_t cp1 = (kv.cur_n >= 2 && kv.cur_pos_dev) ? kv.cur_pos_dev[1] : -1;

            #pragma unroll 1
            for (int32_t j0 = lo; j0 < hi; j0 += KV_TILE) {
                const int32_t rem = hi - j0;
                const int32_t cnt = (rem < KV_TILE) ? rem : KV_TILE;

                // 1. Cooperative load: K -> SLM_BUF0, V -> v_row (16 GRFs)
                esimd::simd<sycl::half, HEAD_DIM> v_row;
                const bool valid = (lid < cnt);
                const int32_t p  = valid ? sp_tok[j0 + lid] : 0;
                qsa_xmx_detail::load_kv_row_esimd(kv, p, kvh, cp0, cp1, lid, valid, SLM_BUF0, v_row);
                esimd::barrier();

                // 2. S = Q * K^T partial (2 DPAS/thread over K-slice lid) -> SLM_BUF1
                #pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    // Load K[nb*8 .. nb*8+7, lid*16 .. lid*16+15] as [nl=0..7][kp=0..7] u32
                    esimd::simd<uint32_t, 64> raw = esimd::slm_block_load<uint32_t, 64>(
                        SLM_BUF0 + static_cast<uint32_t>((lid * 16 + nb * 8) * 32));
                    // Transpose 8x8 u32 -> VNNI-2 [kp=0..7][nl=0..7] u32
                    esimd::simd<uint32_t, 64> vnni;
                    #pragma unroll
                    for (int kp = 0; kp < 8; ++kp) {
                        vnni.template select<8, 1>(kp * 8) = raw.template select<8, 8>(kp);
                    }
                    esimd::simd<sycl::half, 128> k_mat = vnni.template bit_cast_view<sycl::half>();
                    esimd::simd<float, 64> s_part(0.0f);
                    s_part = xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                                       xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(
                                           s_part, k_mat, q_tile);
                    esimd::slm_block_store<float, 64>(
                        SLM_BUF1 + static_cast<uint32_t>((lid * 2 + nb) * 256), s_part);
                }
                esimd::barrier();

                // 3a. All 16 threads store V[lid, 0..255] -> SLM_BUF0 as [ds=0..15][r=lid][16 fp16]
                #pragma unroll
                for (int ds = 0; ds < 16; ++ds) {
                    esimd::slm_block_store<sycl::half, 16>(
                        SLM_BUF0 + static_cast<uint32_t>((ds * 16 + lid) * 32),
                        v_row.template select<16, 1>(ds * 16));
                }

                // 3b. Overlapped on threads 0..7 (gh = lid): reduce S across 16 K-slices & online softmax
                esimd::simd<sycl::half, 16> p_row(sycl::half(0.0f));
                float alpha_head = 0.0f;
                if (lid < GQA_GROUP) {
                    esimd::simd<float, 8> s_lo(0.0f);
                    esimd::simd<float, 8> s_hi(0.0f);
                    #pragma unroll
                    for (int ks = 0; ks < 16; ++ks) {
                        s_lo += esimd::slm_block_load<float, 8>(
                            SLM_BUF1 + static_cast<uint32_t>(ks * 512 + lid * 32));
                        s_hi += esimd::slm_block_load<float, 8>(
                            SLM_BUF1 + static_cast<uint32_t>(ks * 512 + 256 + lid * 32));
                    }
                    esimd::simd<float, 16> s16;
                    s16.template select<8, 1>(0) = s_lo;
                    s16.template select<8, 1>(8) = s_hi;
                    if (cnt < KV_TILE) {
                        esimd::simd<int32_t, 16> idx(0, 1);
                        s16.merge(esimd::simd<float, 16>(-1e30f), idx >= cnt);
                    }
                    const float tile_max = esimd::hmax<float>(s16);
                    const float new_max  = (m_max > tile_max) ? m_max : tile_max;
                    alpha_head = (j0 > lo) ? esimd::exp(m_max - new_max) : 0.0f;
                    m_max = new_max;

                    esimd::simd<float, 16> p16 = esimd::exp(s16 - new_max);
                    if (cnt < KV_TILE) {
                        esimd::simd<int32_t, 16> idx(0, 1);
                        p16.merge(esimd::simd<float, 16>(0.0f), idx >= cnt);
                    }
                    esimd::simd<float, 8> p8 = p16.template select<8, 1>(0) + p16.template select<8, 1>(8);
                    esimd::simd<float, 4> p4 = p8.template select<4, 1>(0) + p8.template select<4, 1>(4);
                    const float psum = (p4[0] + p4[1]) + (p4[2] + p4[3]);
                    l_sum = l_sum * alpha_head + psum;
                    p_row = esimd::convert<sycl::half>(p16);
                }
                esimd::barrier();

                // 4. Broadcast P [8, 16] fp16 (256B) and alpha [8] (128B padded 16B) via SLM_BUF1
                if (lid < GQA_GROUP) {
                    esimd::slm_block_store<sycl::half, 16>(
                        SLM_BUF1 + static_cast<uint32_t>(lid * 32), p_row);
                    esimd::slm_block_store<float, 4>(
                        SLM_BUF1 + 256u + static_cast<uint32_t>(lid * 16), esimd::simd<float, 4>(alpha_head));
                }
                esimd::barrier();

                // 5. O = O * alpha + P * V (2 DPAS/thread over D-slice lid)
                esimd::simd<sycl::half, 128> p_mat = esimd::slm_block_load<sycl::half, 128>(SLM_BUF1);
                esimd::simd<float, 32> alphas      = esimd::slm_block_load<float, 32>(SLM_BUF1 + 256u);
                #pragma unroll
                for (int gh = 0; gh < GQA_GROUP; ++gh) {
                    const float a = alphas[gh * 4];
                    o0.template select<8, 1>(gh * 8) *= a;
                    o1.template select<8, 1>(gh * 8) *= a;
                }

                // Load V[0..15, lid*16 .. lid*16+15] from SLM_BUF0
                esimd::simd<sycl::half, 128> raw_v0 = esimd::slm_block_load<sycl::half, 128>(
                    SLM_BUF0 + static_cast<uint32_t>(lid * 512));
                esimd::simd<sycl::half, 128> raw_v1 = esimd::slm_block_load<sycl::half, 128>(
                    SLM_BUF0 + static_cast<uint32_t>(lid * 512 + 256));

                // Pack VNNI-2 for d_local = 0..7 -> o0
                {
                    esimd::simd<sycl::half, 128> v_vnni;
                    #pragma unroll
                    for (int kp = 0; kp < 4; ++kp) {
                        v_vnni.template select<8, 2>(kp * 16 + 0) = raw_v0.template select<8, 1>((kp * 2 + 0) * 16 + 0);
                        v_vnni.template select<8, 2>(kp * 16 + 1) = raw_v0.template select<8, 1>((kp * 2 + 1) * 16 + 0);
                    }
                    #pragma unroll
                    for (int kp = 0; kp < 4; ++kp) {
                        v_vnni.template select<8, 2>((kp + 4) * 16 + 0) = raw_v1.template select<8, 1>((kp * 2 + 0) * 16 + 0);
                        v_vnni.template select<8, 2>((kp + 4) * 16 + 1) = raw_v1.template select<8, 1>((kp * 2 + 1) * 16 + 0);
                    }
                    o0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                                   xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(
                                       o0, v_vnni, p_mat);
                }

                // Pack VNNI-2 for d_local = 8..15 -> o1
                {
                    esimd::simd<sycl::half, 128> v_vnni;
                    #pragma unroll
                    for (int kp = 0; kp < 4; ++kp) {
                        v_vnni.template select<8, 2>(kp * 16 + 0) = raw_v0.template select<8, 1>((kp * 2 + 0) * 16 + 8);
                        v_vnni.template select<8, 2>(kp * 16 + 1) = raw_v0.template select<8, 1>((kp * 2 + 1) * 16 + 8);
                    }
                    #pragma unroll
                    for (int kp = 0; kp < 4; ++kp) {
                        v_vnni.template select<8, 2>((kp + 4) * 16 + 0) = raw_v1.template select<8, 1>((kp * 2 + 0) * 16 + 8);
                        v_vnni.template select<8, 2>((kp + 4) * 16 + 1) = raw_v1.template select<8, 1>((kp * 2 + 1) * 16 + 8);
                    }
                    o1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half,
                                   xmx::dpas_argument_type::fp16, xmx::dpas_argument_type::fp16>(
                                       o1, v_vnni, p_mat);
                }

                if (j0 + KV_TILE < hi) {
                    esimd::barrier();
                }
            }

            if (lid < GQA_GROUP) {
                const int32_t row = row_base + lid;
                part_ml[row * 2 + 0] = m_max;
                part_ml[row * 2 + 1] = l_sum;
            }
            #pragma unroll
            for (int gh = 0; gh < GQA_GROUP; ++gh) {
                float * dst = part_o + static_cast<size_t>(row_base + gh) * HEAD_DIM + lid * 16;
                esimd::block_store<float, 8>(dst + 0, o0.template select<8, 1>(gh * 8));
                esimd::block_store<float, 8>(dst + 8, o1.template select<8, 1>(gh * 8));
            }
        });
}

} // namespace qwen4::gpu
