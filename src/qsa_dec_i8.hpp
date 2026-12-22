#pragma once
// Direct-INT8 / V4 Long-Context QSA Sparse Decode Attention for Intel Arc A750 (Xe-HPG).
//
// Drop-in replacement for qwen4::gpu::launch_qsa_attn_sel_v3<NT, SPLITS, KV_TILE>:
//   1. Hoists vram_rows_dev and cur_pos_dev reads once before the j0 tile loop.
//   2. Resolves KV row pointers + FP16/quantized flags once per row (subgroup 0 only,
//      overlapped with the end-of-tile barrier via double-buffered SLM metadata) —
//      32x fewer page-table / host-cache tag lookups than stock.
//   3. Direct-INT8/V4 SLM fast path: loads raw INT8 K via coalesced sycl::uint2 (8 B/lane)
//      and raw V4 V via uint32_t (4 B/lane) or INT8 V via sycl::uint2 (8 B/lane) directly
//      into 4.57 KB SLM (vs 8.19 KB stock), eliminating i8->f32->f16->SLM->f16->f32
//      double-conversion and scalar 1-byte loads.
//   4. Applies per-32-dim fp16 scale ONCE per 16-dim dot (K) and ONCE per row (pk * v_sc),
//      and uses 4-row QSAROWS XOR scatter-reduce (5 XOR + 4 select vs 16 XOR shuffles).
//   5. Seamlessly handles mixed tiles (FP16 stage/cur rows + quantized paged rows) and
//      pure-FP16 mode using the same 4.57 KB SLM via 4-row sub-tiling.

#include "qsa_sparse_gpu.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>

namespace qwen4::gpu {

// Default split count for NT=2 decode/verify: 2 * 2 * 32 = 128 WGs (4.6 WGs/Xe-core on A750),
// halving part_o traffic from 40 MB/step to 20 MB/step vs SPLITS=64.
inline constexpr int QSA_DEC_I8_SPLITS = 32;

namespace detail {

inline void resolve_qsa_kv_row(
        const QsaKvSource & kv,
        int32_t p,
        int32_t kvh,
        int32_t cp0,
        int32_t cp1,
        int32_t cp2,
        int32_t cp3,
        int32_t vr,
        const uint8_t *& kp_out,
        const uint8_t *& vp_out,
        uint32_t & is_fp16_out) {
    if (p == cp0) {
        const size_t off = static_cast<size_t>(kvh) * HEAD_DIM;
        kp_out = reinterpret_cast<const uint8_t *>(kv.cur_k0 + off);
        vp_out = reinterpret_cast<const uint8_t *>(kv.cur_v0 + off);
        is_fp16_out = 1u;
        return;
    }
    if (p == cp1) {
        const size_t off = static_cast<size_t>(kvh) * HEAD_DIM;
        kp_out = reinterpret_cast<const uint8_t *>(kv.cur_k1 + off);
        vp_out = reinterpret_cast<const uint8_t *>(kv.cur_v1 + off);
        is_fp16_out = 1u;
        return;
    }
    if (p == cp2) {
        const size_t off = static_cast<size_t>(kvh) * HEAD_DIM;
        kp_out = reinterpret_cast<const uint8_t *>(kv.cur_k2 + off);
        vp_out = reinterpret_cast<const uint8_t *>(kv.cur_v2 + off);
        is_fp16_out = 1u;
        return;
    }
    if (p == cp3) {
        const size_t off = static_cast<size_t>(kvh) * HEAD_DIM;
        kp_out = reinterpret_cast<const uint8_t *>(kv.cur_k3 + off);
        vp_out = reinterpret_cast<const uint8_t *>(kv.cur_v3 + off);
        is_fp16_out = 1u;
        return;
    }
    if (p < kv.stage_rows) {
        const size_t off = (static_cast<size_t>(p) * N_KV_HEADS + kvh) * HEAD_DIM;
        kp_out = reinterpret_cast<const uint8_t *>(kv.k_stage + off);
        vp_out = reinterpret_cast<const uint8_t *>(kv.v_stage + off);
        is_fp16_out = 1u;
        return;
    }
    if (!kv.i8_pages) {
        if (kv.cache_blocks > 0) {
            const int32_t b = p / IDX_KPOOL;
            const int32_t set = qsa_hcache_set(b, kv.cache_blocks / QSA_HCACHE_WAYS - 1);
            const int32_t way = kv.find_cached_way(set, b);
            if (way >= 0) {
                const int32_t slot = set * QSA_HCACHE_WAYS + way;
                const size_t off = ((static_cast<size_t>(slot) * IDX_KPOOL + p % IDX_KPOOL) * N_KV_HEADS + kvh) * HEAD_DIM;
                kp_out = reinterpret_cast<const uint8_t *>(kv.cache_k + off);
                vp_out = reinterpret_cast<const uint8_t *>(kv.cache_v + off);
                is_fp16_out = 1u;
                return;
            }
        }
        const int32_t pg = p / KV_PAGE_TOKENS;
        const size_t off = (static_cast<size_t>(p % KV_PAGE_TOKENS) * N_KV_HEADS + kvh) * HEAD_DIM;
        kp_out = reinterpret_cast<const uint8_t *>(kv.k_pages[pg] + off);
        vp_out = reinterpret_cast<const uint8_t *>(kv.v_pages[pg] + off);
        is_fp16_out = 1u;
        return;
    }
    const size_t v_row_b  = kv.v4_pages ? QSA_V4_ROW_BYTES  : QSA_I8_ROW_BYTES;
    const size_t v_head_b = kv.v4_pages ? QSA_V4_HEAD_BYTES : QSA_I8_HEAD_BYTES;
    if (p >= vr && kv.cache_blocks > 0) {
        const int32_t b = p / IDX_KPOOL;
        const int32_t set = qsa_hcache_set(b, kv.cache_blocks / QSA_HCACHE_WAYS - 1);
        const int32_t way = kv.find_cached_way(set, b);
        if (way >= 0) {
            const int32_t slot = set * QSA_HCACHE_WAYS + way;
            const size_t row_idx = static_cast<size_t>(slot) * IDX_KPOOL + p % IDX_KPOOL;
            kp_out = reinterpret_cast<const uint8_t *>(kv.cache_k) + row_idx * QSA_I8_ROW_BYTES + static_cast<size_t>(kvh) * QSA_I8_HEAD_BYTES;
            vp_out = reinterpret_cast<const uint8_t *>(kv.cache_v) + row_idx * v_row_b + static_cast<size_t>(kvh) * v_head_b;
            is_fp16_out = 0u;
            return;
        }
    }
    const int32_t pg = p / KV_PAGE_TOKENS;
    const size_t row_idx = static_cast<size_t>(p % KV_PAGE_TOKENS);
    kp_out = reinterpret_cast<const uint8_t *>(kv.k_pages[pg]) + row_idx * QSA_I8_ROW_BYTES + static_cast<size_t>(kvh) * QSA_I8_HEAD_BYTES;
    vp_out = reinterpret_cast<const uint8_t *>(kv.v_pages[pg]) + row_idx * v_row_b + static_cast<size_t>(kvh) * v_head_b;
    is_fp16_out = 0u;
}

template <int NT, int SPLITS, int KV_TILE, bool V4_MODE>
inline void launch_qsa_attn_sel_dec_i8_impl(
        sycl::queue & q,
        const float * q0_in,
        const float * q1_in,
        QsaKvSource kv,
        const int32_t * sel_pos,
        const int32_t * n_sel_dev,
        float * part_o,
        float * part_ml,
        int32_t n_tok) {
    static_assert(KV_TILE == 8, "launch_qsa_attn_sel_dec_i8 requires KV_TILE == 8");
    static_assert(SG_SIZE == 16 && WG_SIZE == 128 && HEAD_DIM == 256);
    if (n_tok <= 0) return;

    constexpr int ROWS = N_KV_HEADS * SPLITS * GQA_GROUP;
    constexpr int FP16_ROW_U4 = HEAD_DIM / 8; // 32 uint4 (512 B) per FP16 row
    // SLM raw storage: 128 uint4 = 2048 B each for K and V.
    //   Fast path: 8 INT8 rows (8 * 256 B = 2048 B) or 8 V4 rows (8 * 128 B = 1024 B).
    //   Mixed/FP16 fallback: 4 FP16 rows (4 * 512 B = 2048 B) per sub-tile.
    constexpr int SLM_KV_U4 = 128;
    const float kq_scale = 1.0f / sycl::sqrt(static_cast<float>(HEAD_DIM));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::uint4, 1> slm_k(sycl::range<1>(SLM_KV_U4), h);         // 2048 B
        sycl::local_accessor<sycl::uint4, 1> slm_v(sycl::range<1>(SLM_KV_U4), h);         // 2048 B
        sycl::local_accessor<uint16_t, 1>    slm_k_sc(sycl::range<1>(KV_TILE * 8), h);    //  128 B
        sycl::local_accessor<uint16_t, 1>    slm_v_sc(sycl::range<1>(KV_TILE * 8), h);    //  128 B
        sycl::local_accessor<uintptr_t, 1>   slm_kp(sycl::range<1>(2 * KV_TILE), h);      //  128 B
        sycl::local_accessor<uintptr_t, 1>   slm_vp(sycl::range<1>(2 * KV_TILE), h);      //  128 B
        sycl::local_accessor<uint32_t, 1>    slm_fp16(sycl::range<1>(2 * KV_TILE + 2), h);//   72 B
        // Total SLM = 4680 B (~4.57 KB) per WG.

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_tok * N_KV_HEADS * SPLITS) * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg  = item.get_sub_group();
                auto grp = item.get_group();
                const int32_t wg_all = static_cast<int32_t>(item.get_group(0));
                const int32_t tok    = wg_all / (N_KV_HEADS * SPLITS);
                const int32_t w      = wg_all % (N_KV_HEADS * SPLITS);
                const int32_t kvh    = w / SPLITS;
                const int32_t sp     = w % SPLITS;
                const int32_t n_sel  = n_sel_dev[tok];
                const int32_t lo     = static_cast<int32_t>((static_cast<int64_t>(n_sel) * sp) / SPLITS);
                const int32_t hi     = static_cast<int32_t>((static_cast<int64_t>(n_sel) * (sp + 1)) / SPLITS);
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = static_cast<int>(sg.get_local_id()[0]);
                const int32_t row = tok * ROWS + (kvh * SPLITS + sp) * GQA_GROUP + sg_id;
                float * dst = part_o + static_cast<size_t>(row) * HEAD_DIM + lid * 16;

                if (lo >= hi) {
                    if (lid == 0) {
                        part_ml[row * 2 + 0] = -1e30f;
                        part_ml[row * 2 + 1] = 0.0f;
                    }
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) dst[i] = 0.0f;
                    return;
                }

                sycl::uint4 * kt_u4 = slm_k.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::uint4 * vt_u4 = slm_v.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::uint2 * kt_u2 = reinterpret_cast<sycl::uint2 *>(kt_u4);
                sycl::uint2 * vt_u2 = reinterpret_cast<sycl::uint2 *>(vt_u4);
                uint32_t    * vt_u1 = reinterpret_cast<uint32_t *>(vt_u4);
                uint16_t    * k_sc  = slm_k_sc.template get_multi_ptr<sycl::access::decorated::no>().get();
                uint16_t    * v_sc  = slm_v_sc.template get_multi_ptr<sycl::access::decorated::no>().get();
                uintptr_t   * kp_m  = slm_kp.template get_multi_ptr<sycl::access::decorated::no>().get();
                uintptr_t   * vp_m  = slm_vp.template get_multi_ptr<sycl::access::decorated::no>().get();
                uint32_t    * fp_m  = slm_fp16.template get_multi_ptr<sycl::access::decorated::no>().get();

                const int32_t * sp_tok = sel_pos + static_cast<size_t>(tok) * QSA_SEL_MAX;

                float q_reg[16];
                {
                    const sycl::float4 * q4 = reinterpret_cast<const sycl::float4 *>(
                        (NT == 0 ? q0_in + static_cast<size_t>(tok) * N_Q_HEADS * HEAD_DIM : tok == 0 ? q0_in : q1_in)
                        + static_cast<size_t>(kvh * GQA_GROUP + sg_id) * HEAD_DIM + lid * 16);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const sycl::float4 x = q4[v];
                        q_reg[v * 4 + 0] = x.x() * kq_scale;
                        q_reg[v * 4 + 1] = x.y() * kq_scale;
                        q_reg[v * 4 + 2] = x.z() * kq_scale;
                        q_reg[v * 4 + 3] = x.w() * kq_scale;
                    }
                }

                float o_reg[16]{};
                float m_max = -1e30f;
                float l_sum = 0.0f;
                bool first_step = true;

                const int k_row = tid >> 5;   // 0..3
                const int d8    = tid & 31;   // 0..31
                const int blk   = lid >> 1;   // 0..7 (32-dim scale block for this lane's 16 dims)
                const bool hi8  = (lid >= 8);
                const bool hi4  = ((lid & 4) != 0);

                // Hoist device metadata reads once before the tile loop.
                const int32_t cp0 = (kv.cur_n >= 1 && kv.cur_pos_dev) ? kv.cur_pos_dev[0] : -1;
                const int32_t cp1 = (kv.cur_n >= 2 && kv.cur_pos_dev) ? kv.cur_pos_dev[1] : -1;
                const int32_t cp2 = (kv.cur_n >= 3 && kv.cur_pos_dev && kv.cur_k2) ? kv.cur_pos_dev[2] : -1;
                const int32_t cp3 = (kv.cur_n >= 4 && kv.cur_pos_dev && kv.cur_k3) ? kv.cur_pos_dev[3] : -1;
                const int32_t vr  = kv.vram_rows_dev ? *kv.vram_rows_dev : kv.stage_rows;

                // Resolve one tile's row pointers/types using only subgroup 0 (1 lane/row).
                auto resolve_tile = [&](int32_t base_j, int32_t cnt, int buf) {
                    if (sg_id == 0) {
                        uint32_t row_fp16 = 0u;
                        if (lid < cnt) {
                            const uint8_t * kp = nullptr;
                            const uint8_t * vp = nullptr;
                            resolve_qsa_kv_row(kv, sp_tok[base_j + lid], kvh, cp0, cp1, cp2, cp3, vr, kp, vp, row_fp16);
                            kp_m[buf * KV_TILE + lid] = reinterpret_cast<uintptr_t>(kp);
                            vp_m[buf * KV_TILE + lid] = reinterpret_cast<uintptr_t>(vp);
                            fp_m[buf * KV_TILE + lid] = row_fp16;
                        }
                        const uint32_t any_fp16 = sycl::reduce_over_group(sg, row_fp16, sycl::bit_or<uint32_t>());
                        if (lid == 0) fp_m[2 * KV_TILE + buf] = any_fp16;
                    }
                };

                // QSAROWS 4-row XOR scatter-reduce (SG_SIZE=16): 5 XOR + 4 select vs 16 XOR.
                auto reduce4_rows = [&](float d0, float d1, float d2, float d3,
                                        float & s0, float & s1, float & s2, float & s3) {
                    const float r0 = (hi8 ? d2 : d0) + sycl::permute_group_by_xor(sg, hi8 ? d0 : d2, 8);
                    const float r1 = (hi8 ? d3 : d1) + sycl::permute_group_by_xor(sg, hi8 ? d1 : d3, 8);
                    float r = (hi4 ? r1 : r0) + sycl::permute_group_by_xor(sg, hi4 ? r0 : r1, 4);
                    r += sycl::permute_group_by_xor(sg, r, 2);
                    r += sycl::permute_group_by_xor(sg, r, 1);
                    s0 = sycl::select_from_group(sg, r, 0);
                    s1 = sycl::select_from_group(sg, r, 4);
                    s2 = sycl::select_from_group(sg, r, 8);
                    s3 = sycl::select_from_group(sg, r, 12);
                };

                // 16-dim Q·K dot on raw INT8 packed in uint4, scaled once at the end.
                auto dot16_i8 = [&](const sycl::uint4 & kw, float sc) -> float {
                    const uint32_t u[4] = {kw.x(), kw.y(), kw.z(), kw.w()};
                    float d0 = 0.0f, d1 = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t word = u[i];
                        d0 = sycl::fma(q_reg[i * 4 + 0], static_cast<float>(static_cast<int8_t>(word)),       d0);
                        d1 = sycl::fma(q_reg[i * 4 + 1], static_cast<float>(static_cast<int8_t>(word >> 8)),  d1);
                        d0 = sycl::fma(q_reg[i * 4 + 2], static_cast<float>(static_cast<int8_t>(word >> 16)), d0);
                        d1 = sycl::fma(q_reg[i * 4 + 3], static_cast<float>(static_cast<int8_t>(word >> 24)), d1);
                    }
                    return (d0 + d1) * sc;
                };

                // 16-dim Q·K dot on FP16 packed in two uint4s (for mixed/FP16 fallback).
                auto dot16_f16 = [&](const sycl::uint4 & u0, const sycl::uint4 & u1) -> float {
                    const uint32_t w0[4] = {u0.x(), u0.y(), u0.z(), u0.w()};
                    const uint32_t w1[4] = {u1.x(), u1.y(), u1.z(), u1.w()};
                    float d0 = 0.0f, d1 = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        d0 = sycl::fma(q_reg[2 * i + 0], static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w0[i] & 0xFFFFu))), d0);
                        d1 = sycl::fma(q_reg[2 * i + 1], static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w0[i] >> 16))),      d1);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        d0 = sycl::fma(q_reg[8 + 2 * i + 0], static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w1[i] & 0xFFFFu))), d0);
                        d1 = sycl::fma(q_reg[8 + 2 * i + 1], static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w1[i] >> 16))),      d1);
                    }
                    return d0 + d1;
                };

                // Pre-resolve tile 0 metadata before entering the loop.
                resolve_tile(lo, sycl::min(KV_TILE, hi - lo), 0);
                sycl::group_barrier(grp);

                int buf = 0;
                for (int32_t j0 = lo; j0 < hi; j0 += KV_TILE) {
                    const int32_t cnt = sycl::min(KV_TILE, hi - j0);
                    const uint32_t any_fp16 = fp_m[2 * KV_TILE + buf];

                    if (any_fp16 == 0u) {
                        // ===== FAST PATH: Direct INT8 K + Direct V4/INT8 V =====
                        #pragma unroll
                        for (int r4 = 0; r4 < KV_TILE; r4 += 4) {
                            const int r = r4 + k_row;
                            if (r < cnt) {
                                const uint8_t * kp = reinterpret_cast<const uint8_t *>(kp_m[buf * KV_TILE + r]);
                                const uint8_t * vp = reinterpret_cast<const uint8_t *>(vp_m[buf * KV_TILE + r]);
                                // Coalesced 8-byte K INT8 load (32 lanes * 8 B = 256 B)
                                kt_u2[r * 32 + d8] = reinterpret_cast<const sycl::uint2 *>(kp)[d8];
                                if (d8 < 8) {
                                    k_sc[r * 8 + d8] = reinterpret_cast<const uint16_t *>(kp + HEAD_DIM)[d8];
                                }
                                if constexpr (V4_MODE) {
                                    // Coalesced 4-byte V4 load (32 lanes * 4 B = 128 B)
                                    vt_u1[r * 32 + d8] = reinterpret_cast<const uint32_t *>(vp)[d8];
                                    if (d8 < 8) {
                                        v_sc[r * 8 + d8] = reinterpret_cast<const uint16_t *>(vp + (HEAD_DIM / 2))[d8];
                                    }
                                } else {
                                    // Coalesced 8-byte V INT8 load (32 lanes * 8 B = 256 B)
                                    vt_u2[r * 32 + d8] = reinterpret_cast<const sycl::uint2 *>(vp)[d8];
                                    if (d8 < 8) {
                                        v_sc[r * 8 + d8] = reinterpret_cast<const uint16_t *>(vp + HEAD_DIM)[d8];
                                    }
                                }
                            }
                        }
                        sycl::group_barrier(grp);

                        // Q·K in two 4-row batches with QSAROWS XOR scatter-reduce.
                        float s[KV_TILE];
                        float tile_max = -1e30f;
                        #pragma unroll
                        for (int k4 = 0; k4 < KV_TILE; k4 += 4) {
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            #pragma unroll
                            for (int m = 0; m < 4; ++m) {
                                const int k = k4 + m;
                                if (k < cnt) {
                                    const float sc = static_cast<float>(sycl::bit_cast<sycl::half>(k_sc[k * 8 + blk]));
                                    d[m] = dot16_i8(kt_u4[k * 16 + lid], sc);
                                }
                            }
                            float s0, s1, s2, s3;
                            reduce4_rows(d[0], d[1], d[2], d[3], s0, s1, s2, s3);
                            const float sr[4] = {s0, s1, s2, s3};
                            #pragma unroll
                            for (int m = 0; m < 4; ++m) {
                                const int k = k4 + m;
                                if (k < cnt) {
                                    s[k] = sr[m];
                                    tile_max = sycl::fmax(tile_max, sr[m]);
                                } else {
                                    s[k] = -1e30f;
                                }
                            }
                        }

                        const float new_max = sycl::fmax(m_max, tile_max);
                        const float alpha   = first_step ? 0.0f : sycl::exp(m_max - new_max);
                        first_step = false;
                        m_max = new_max;
                        float psum = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) o_reg[i] *= alpha;

                        #pragma unroll
                        for (int k = 0; k < KV_TILE; ++k) {
                            if (k < cnt) {
                                const float pk = sycl::exp(s[k] - new_max);
                                psum += pk;
                                const float sc = static_cast<float>(sycl::bit_cast<sycl::half>(v_sc[k * 8 + blk]));
                                const float pk_sc = pk * sc;
                                if constexpr (V4_MODE) {
                                    const sycl::uint2 vw = vt_u2[k * 16 + lid];
                                    const uint32_t words[2] = {vw.x(), vw.y()};
                                    #pragma unroll
                                    for (int widx = 0; widx < 2; ++widx) {
                                        const uint32_t u = words[widx];
                                        #pragma unroll
                                        for (int i = 0; i < 4; ++i) {
                                            const uint32_t b = (u >> (i * 8)) & 0xFFu;
                                            const float v0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                                            const float v1 = static_cast<float>(static_cast<int>(b >> 4) - 8);
                                            o_reg[widx * 8 + i * 2 + 0] = sycl::fma(pk_sc, v0, o_reg[widx * 8 + i * 2 + 0]);
                                            o_reg[widx * 8 + i * 2 + 1] = sycl::fma(pk_sc, v1, o_reg[widx * 8 + i * 2 + 1]);
                                        }
                                    }
                                } else {
                                    const sycl::uint4 vw = vt_u4[k * 16 + lid];
                                    const uint32_t u[4] = {vw.x(), vw.y(), vw.z(), vw.w()};
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        const uint32_t word = u[i];
                                        o_reg[i * 4 + 0] = sycl::fma(pk_sc, static_cast<float>(static_cast<int8_t>(word)),       o_reg[i * 4 + 0]);
                                        o_reg[i * 4 + 1] = sycl::fma(pk_sc, static_cast<float>(static_cast<int8_t>(word >> 8)),  o_reg[i * 4 + 1]);
                                        o_reg[i * 4 + 2] = sycl::fma(pk_sc, static_cast<float>(static_cast<int8_t>(word >> 16)), o_reg[i * 4 + 2]);
                                        o_reg[i * 4 + 3] = sycl::fma(pk_sc, static_cast<float>(static_cast<int8_t>(word >> 24)), o_reg[i * 4 + 3]);
                                    }
                                }
                            }
                        }
                        l_sum = l_sum * alpha + psum;
                    } else {
                        // ===== MIXED / FP16 FALLBACK: 4-row sub-tiles in the same 4 KB SLM =====
                        for (int sub = 0; sub < cnt; sub += 4) {
                            const int sub_cnt = sycl::min(4, cnt - sub);
                            if (k_row < sub_cnt) {
                                const int r = sub + k_row;
                                const uint8_t * kp = reinterpret_cast<const uint8_t *>(kp_m[buf * KV_TILE + r]);
                                const uint8_t * vp = reinterpret_cast<const uint8_t *>(vp_m[buf * KV_TILE + r]);
                                if (fp_m[buf * KV_TILE + r] != 0u) {
                                    kt_u4[k_row * FP16_ROW_U4 + d8] = reinterpret_cast<const sycl::uint4 *>(kp)[d8];
                                    vt_u4[k_row * FP16_ROW_U4 + d8] = reinterpret_cast<const sycl::uint4 *>(vp)[d8];
                                } else {
                                    kt_u4[k_row * FP16_ROW_U4 + d8] = QsaKvSource::dequant_i8_u4(kp, d8);
                                    vt_u4[k_row * FP16_ROW_U4 + d8] = V4_MODE ? QsaKvSource::dequant_v4_u4(vp, d8)
                                                                               : QsaKvSource::dequant_i8_u4(vp, d8);
                                }
                            }
                            sycl::group_barrier(grp);

                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            #pragma unroll
                            for (int m = 0; m < 4; ++m) {
                                if (m < sub_cnt) {
                                    d[m] = dot16_f16(kt_u4[m * FP16_ROW_U4 + lid * 2 + 0],
                                                     kt_u4[m * FP16_ROW_U4 + lid * 2 + 1]);
                                }
                            }
                            float s0, s1, s2, s3;
                            reduce4_rows(d[0], d[1], d[2], d[3], s0, s1, s2, s3);
                            const float sr[4] = {s0, s1, s2, s3};
                            float tile_max = -1e30f;
                            #pragma unroll
                            for (int m = 0; m < 4; ++m) {
                                if (m < sub_cnt) tile_max = sycl::fmax(tile_max, sr[m]);
                            }

                            const float new_max = sycl::fmax(m_max, tile_max);
                            const float alpha   = first_step ? 0.0f : sycl::exp(m_max - new_max);
                            first_step = false;
                            m_max = new_max;
                            float psum = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) o_reg[i] *= alpha;

                            #pragma unroll
                            for (int m = 0; m < 4; ++m) {
                                if (m < sub_cnt) {
                                    const float pk = sycl::exp(sr[m] - new_max);
                                    psum += pk;
                                    const sycl::uint4 v0 = vt_u4[m * FP16_ROW_U4 + lid * 2 + 0];
                                    const sycl::uint4 v1 = vt_u4[m * FP16_ROW_U4 + lid * 2 + 1];
                                    const uint32_t w0[4] = {v0.x(), v0.y(), v0.z(), v0.w()};
                                    const uint32_t w1[4] = {v1.x(), v1.y(), v1.z(), v1.w()};
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        o_reg[2 * i + 0]     = sycl::fma(pk, static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w0[i] & 0xFFFFu))), o_reg[2 * i + 0]);
                                        o_reg[2 * i + 1]     = sycl::fma(pk, static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w0[i] >> 16))),      o_reg[2 * i + 1]);
                                        o_reg[8 + 2 * i + 0] = sycl::fma(pk, static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w1[i] & 0xFFFFu))), o_reg[8 + 2 * i + 0]);
                                        o_reg[8 + 2 * i + 1] = sycl::fma(pk, static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w1[i] >> 16))),      o_reg[8 + 2 * i + 1]);
                                    }
                                }
                            }
                            l_sum = l_sum * alpha + psum;
                            if (sub + 4 < cnt) {
                                sycl::group_barrier(grp);
                            }
                        }
                    }

                    // Overlap next tile's metadata resolution with the end-of-tile barrier.
                    const int nbuf = buf ^ 1;
                    if (j0 + KV_TILE < hi) {
                        resolve_tile(j0 + KV_TILE, sycl::min(KV_TILE, hi - (j0 + KV_TILE)), nbuf);
                    }
                    sycl::group_barrier(grp);
                    buf = nbuf;
                }

                if (lid == 0) {
                    part_ml[row * 2 + 0] = m_max;
                    part_ml[row * 2 + 1] = l_sum;
                }
                sycl::float4 * d4 = reinterpret_cast<sycl::float4 *>(dst);
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    d4[v] = sycl::float4(o_reg[v * 4], o_reg[v * 4 + 1], o_reg[v * 4 + 2], o_reg[v * 4 + 3]);
                }
            });
    });
}

} // namespace detail

template <int NT = 2, int SPLITS = QSA_DEC_I8_SPLITS, int KV_TILE = 8>
inline void launch_qsa_attn_sel_dec_i8(
        sycl::queue & q,
        const float * q0_in,
        const float * q1_in,
        QsaKvSource kv,
        const int32_t * sel_pos,   // [NT][QSA_SEL_MAX]
        const int32_t * n_sel_dev, // [NT]
        float * part_o,            // [NT][N_KV_HEADS * SPLITS * GQA_GROUP][HEAD_DIM]
        float * part_ml,           // [NT][N_KV_HEADS * SPLITS * GQA_GROUP][2]
        int32_t n_tok = NT) {
    if (kv.v4_pages) {
        detail::launch_qsa_attn_sel_dec_i8_impl<NT, SPLITS, KV_TILE, true>(
            q, q0_in, q1_in, kv, sel_pos, n_sel_dev, part_o, part_ml, n_tok);
    } else {
        detail::launch_qsa_attn_sel_dec_i8_impl<NT, SPLITS, KV_TILE, false>(
            q, q0_in, q1_in, kv, sel_pos, n_sel_dev, part_o, part_ml, n_tok);
    }
}

} // namespace qwen4::gpu
