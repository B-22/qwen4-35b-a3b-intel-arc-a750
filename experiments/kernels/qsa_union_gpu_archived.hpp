#pragma once

#include "qsa_sparse_gpu.hpp"

namespace qwen4::gpu {

// Build per-tile union of R consecutive queries' IDX_TOP_BLOCKS (512) selected block IDs
// using an SLM open-addressing hash table (inspired by vLLM #55394 & vllm-xpu-kernels hisparse).
// Output per tile t in [0, n_tiles):
//   union_blocks[t * MAX_U + i] = block_id
//   union_masks[t * MAX_U + i]  = R-bit membership bitmask (bit r == 1 iff query t*R+r selected block_id)
//   union_n[t]                  = number of unique blocks in tile t (<= R * IDX_TOP_BLOCKS)
template <int R_TILE>
inline void launch_qsa_union_build(
        sycl::queue & q,
        const int32_t * sel_blocks,  // [n_tiles * R_TILE][IDX_TOP_BLOCKS]
        int32_t * union_blocks,      // [n_tiles][R_TILE * IDX_TOP_BLOCKS]
        uint8_t * union_masks,       // [n_tiles][R_TILE * IDX_TOP_BLOCKS]
        int32_t * union_n,           // [n_tiles]
        int32_t n_tiles) {
    static_assert(R_TILE == 2 || R_TILE == 4);
    if (n_tiles <= 0) return;
    constexpr int TOP     = IDX_TOP_BLOCKS; // 512
    constexpr int MAX_U   = R_TILE * TOP;   // 1024 (R=2) or 2048 (R=4)
    constexpr int HT_SIZE = MAX_U * 2;      // 2048 (R=2) or 4096 (R=4), load factor <= 0.5
    constexpr int HT_MASK = HT_SIZE - 1;
    constexpr int WG      = 256;

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<int32_t, 1>  slm_keys(sycl::range<1>(HT_SIZE), h);
        sycl::local_accessor<uint32_t, 1> slm_masks(sycl::range<1>(HT_SIZE), h);
        sycl::local_accessor<int32_t, 1>  slm_cnt(sycl::range<1>(1), h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_tiles) * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int32_t tile = static_cast<int32_t>(item.get_group(0));
                const int tid      = static_cast<int>(item.get_local_id(0));

                int32_t  * keys  = slm_keys.template get_multi_ptr<sycl::access::decorated::no>().get();
                uint32_t * masks = slm_masks.template get_multi_ptr<sycl::access::decorated::no>().get();
                int32_t  * cnt_p = slm_cnt.template get_multi_ptr<sycl::access::decorated::no>().get();

                for (int i = tid; i < HT_SIZE; i += WG) {
                    keys[i]  = -1;
                    masks[i] = 0u;
                }
                if (tid == 0) cnt_p[0] = 0;
                sycl::group_barrier(item.get_group());

                const int32_t * sb_base = sel_blocks + static_cast<size_t>(tile) * R_TILE * TOP;
                constexpr int TOTAL_IN = R_TILE * TOP;
                for (int i = tid; i < TOTAL_IN; i += WG) {
                    const int r   = i / TOP;
                    const int32_t key = sb_base[i];
                    if (key < 0) continue;
                    const uint32_t bit = 1u << r;
                    uint32_t slot = (static_cast<uint32_t>(key) * 2654435761u) >> (R_TILE == 2 ? 21 : 20);
                    slot &= static_cast<uint32_t>(HT_MASK);
                    for (int probe = 0; probe < HT_SIZE; ++probe) {
                        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space> kref(keys[slot]);
                        int32_t cur = kref.load();
                        if (cur == key) {
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space> mref(masks[slot]);
                            mref.fetch_or(bit);
                            break;
                        }
                        if (cur == -1) {
                            int32_t expected = -1;
                            if (kref.compare_exchange_strong(expected, key)) {
                                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                 sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space> mref(masks[slot]);
                                mref.fetch_or(bit);
                                break;
                            }
                            if (expected == key) {
                                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                 sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space> mref(masks[slot]);
                                mref.fetch_or(bit);
                                break;
                            }
                        }
                        slot = (slot + 1u) & static_cast<uint32_t>(HT_MASK);
                    }
                }
                sycl::group_barrier(item.get_group());

                int32_t * ub_out = union_blocks + static_cast<size_t>(tile) * MAX_U;
                uint8_t * um_out = union_masks  + static_cast<size_t>(tile) * MAX_U;
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> cref(cnt_p[0]);
                for (int i = tid; i < HT_SIZE; i += WG) {
                    const int32_t k = keys[i];
                    if (k != -1) {
                        const int32_t out_idx = cref.fetch_add(1);
                        ub_out[out_idx] = k;
                        um_out[out_idx] = static_cast<uint8_t>(masks[i]);
                    }
                }
                sycl::group_barrier(item.get_group());
                if (tid == 0) union_n[tile] = cnt_p[0];
            });
    });
}

// Tile-Union QSA Sparse Prefill Attention (R_TILE = 2 or 4 consecutive queries per WG).
// - Keeps SLM at exact 8 KB (slm_k + slm_v for 2 compressed blocks = 8 KV rows), preserving
//   high Xe-core occupancy and ZERO extra per-thread register pressure vs launch_qsa_attn_sel_v3.
// - Each subgroup owns 1 (query_in_tile, gqa_head) pair, so per-block membership check
//   (mask & (1u << q_local)) has ZERO SIMD divergence within a subgroup.
// - Exact causal tail (<= 3 tokens) is accumulated by the last split directly in registers.
template <int R_TILE, int SPLITS>
inline void launch_qsa_attn_union_v1(
        sycl::queue & q,
        const float * q_in,            // [n_tiles * R_TILE][N_Q_HEADS * HEAD_DIM]
        QsaKvSource kv,
        const int32_t * union_blocks,  // [n_tiles][R_TILE * IDX_TOP_BLOCKS]
        const uint8_t * union_masks,   // [n_tiles][R_TILE * IDX_TOP_BLOCKS]
        const int32_t * union_n,       // [n_tiles]
        int32_t start_pos,             // global position of token 0 in q_in
        float * part_o,                // [n_tiles * R_TILE][N_KV_HEADS * SPLITS * GQA_GROUP][HEAD_DIM]
        float * part_ml,               // [n_tiles * R_TILE][N_KV_HEADS * SPLITS * GQA_GROUP][2]
        int32_t n_tiles) {
    static_assert(R_TILE == 2 || R_TILE == 4);
    if (n_tiles <= 0) return;
    constexpr int MAX_U   = R_TILE * IDX_TOP_BLOCKS;
    constexpr int WG_SIZE = R_TILE * GQA_GROUP * SG_SIZE; // 256 (R=2) or 512 (R=4)
    constexpr int ROWS    = N_KV_HEADS * SPLITS * GQA_GROUP;
    constexpr int ROW_U4  = HEAD_DIM / 8; // 32 uint4 per K or V row
    constexpr int BLK_T   = 2;            // 2 compressed blocks = 8 KV rows per SLM tile (8 KB SLM)
    constexpr int KV_ROWS = BLK_T * IDX_KPOOL; // 8
    const float kq_scale  = 1.0f / sycl::sqrt(static_cast<float>(HEAD_DIM));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::uint4, 1> slm_k(sycl::range<1>(KV_ROWS * ROW_U4), h);
        sycl::local_accessor<sycl::uint4, 1> slm_v(sycl::range<1>(KV_ROWS * ROW_U4), h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_tiles * N_KV_HEADS * SPLITS) * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t wg_all = static_cast<int32_t>(item.get_group(0));
                const int32_t tile   = wg_all / (N_KV_HEADS * SPLITS);
                const int32_t w      = wg_all % (N_KV_HEADS * SPLITS);
                const int32_t kvh    = w / SPLITS;
                const int32_t sp     = w % SPLITS;

                const int tid      = static_cast<int>(item.get_local_id(0));
                const int sg_id    = tid / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int q_local  = sg_id / GQA_GROUP;
                const int qh_local = sg_id % GQA_GROUP;
                const int32_t tok  = tile * R_TILE + q_local;
                const uint32_t qbit = 1u << q_local;

                const int32_t n_u = union_n[tile];
                const int32_t lo  = static_cast<int32_t>((static_cast<int64_t>(n_u) * sp) / SPLITS);
                const int32_t hi  = static_cast<int32_t>((static_cast<int64_t>(n_u) * (sp + 1)) / SPLITS);

                const int32_t row = tok * ROWS + (kvh * SPLITS + sp) * GQA_GROUP + qh_local;
                float * dst = part_o + static_cast<size_t>(row) * HEAD_DIM + lid * 16;

                float q_reg[16];
                {
                    const sycl::float4 * q4 = reinterpret_cast<const sycl::float4 *>(
                        q_in + static_cast<size_t>(tok) * N_Q_HEADS * HEAD_DIM
                             + static_cast<size_t>(kvh * GQA_GROUP + qh_local) * HEAD_DIM + lid * 16);
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const sycl::float4 x = q4[v];
                        q_reg[v * 4 + 0] = x.x() * kq_scale;
                        q_reg[v * 4 + 1] = x.y() * kq_scale;
                        q_reg[v * 4 + 2] = x.z() * kq_scale;
                        q_reg[v * 4 + 3] = x.w() * kq_scale;
                    }
                }

                sycl::uint4 * kt = slm_k.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::uint4 * vt = slm_v.template get_multi_ptr<sycl::access::decorated::no>().get();
                const int32_t * ub_tile = union_blocks + static_cast<size_t>(tile) * MAX_U;
                const uint8_t * um_tile = union_masks  + static_cast<size_t>(tile) * MAX_U;

                float o_reg[16]{};
                float m_max = -1e30f;
                float l_sum = 0.0f;
                const int32_t cp0 = (kv.cur_n >= 1 && kv.cur_pos_dev) ? kv.cur_pos_dev[0] : -1;
                const int32_t cp1 = (kv.cur_n >= 2 && kv.cur_pos_dev) ? kv.cur_pos_dev[1] : -1;

                auto halves = [](const sycl::uint4 & u, float * out) {
                    const uint32_t w4[4] = {u.x(), u.y(), u.z(), u.w()};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        out[2 * i + 0] = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w4[i] & 0xFFFFu)));
                        out[2 * i + 1] = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w4[i] >> 16)));
                    }
                };

                // Cooperative load mapping: 256 threads cover KV_ROWS (8) * ROW_U4 (32) = 256 uint4s in 1 load!
                const int load_r  = tid >> 5;  // 0..7 (for tid < 256)
                const int load_d8 = tid & 31;  // 0..31
                const int load_bi = load_r >> 2; // 0 or 1
                const int load_j  = load_r & 3;  // 0..3

                for (int32_t u0 = lo; u0 < hi; u0 += BLK_T) {
                    const int32_t cnt_b = sycl::min(BLK_T, hi - u0);
                    if (tid < KV_ROWS * ROW_U4 && load_bi < cnt_b) {
                        const int32_t p = ub_tile[u0 + load_bi] * IDX_KPOOL + load_j;
                        sycl::uint4 ku, vu;
                        kv.load_kv_u4(p, kvh, cp0, cp1, load_d8, ku, vu);
                        kt[load_r * ROW_U4 + load_d8] = ku;
                        vt[load_r * ROW_U4 + load_d8] = vu;
                    }
                    const uint32_t m0 = (cnt_b > 0) ? static_cast<uint32_t>(um_tile[u0 + 0]) : 0u;
                    const uint32_t m1 = (cnt_b > 1) ? static_cast<uint32_t>(um_tile[u0 + 1]) : 0u;
                    sycl::group_barrier(item.get_group());

                    const bool do0 = (m0 & qbit) != 0u;
                    const bool do1 = (m1 & qbit) != 0u;
                    if (do0 || do1) {
                        float s[KV_ROWS];
                        float tile_max = -1e30f;
                        #pragma unroll
                        for (int bi = 0; bi < BLK_T; ++bi) {
                            const bool active = (bi == 0) ? do0 : do1;
                            if (active) {
                                #pragma unroll
                                for (int j = 0; j < IDX_KPOOL; ++j) {
                                    const int k = bi * IDX_KPOOL + j;
                                    float kf[16];
                                    halves(kt[k * ROW_U4 + lid * 2 + 0], kf);
                                    halves(kt[k * ROW_U4 + lid * 2 + 1], kf + 8);
                                    float d0 = 0.0f, d1 = 0.0f;
                                    #pragma unroll
                                    for (int i = 0; i < 16; i += 2) {
                                        d0 = sycl::fma(q_reg[i + 0], kf[i + 0], d0);
                                        d1 = sycl::fma(q_reg[i + 1], kf[i + 1], d1);
                                    }
                                    const float sc = sycl::reduce_over_group(sg, d0 + d1, sycl::plus<float>());
                                    s[k] = sc;
                                    tile_max = sycl::fmax(tile_max, sc);
                                }
                            } else {
                                #pragma unroll
                                for (int j = 0; j < IDX_KPOOL; ++j) s[bi * IDX_KPOOL + j] = -1e30f;
                            }
                        }
                        const float new_max = sycl::fmax(m_max, tile_max);
                        const float alpha   = (l_sum > 0.0f) ? sycl::exp(m_max - new_max) : 0.0f;
                        m_max = new_max;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) o_reg[i] *= alpha;
                        float psum = 0.0f;
                        #pragma unroll
                        for (int bi = 0; bi < BLK_T; ++bi) {
                            const bool active = (bi == 0) ? do0 : do1;
                            if (active) {
                                #pragma unroll
                                for (int j = 0; j < IDX_KPOOL; ++j) {
                                    const int k = bi * IDX_KPOOL + j;
                                    const float pval = sycl::exp(s[k] - new_max);
                                    psum += pval;
                                    float vf[16];
                                    halves(vt[k * ROW_U4 + lid * 2 + 0], vf);
                                    halves(vt[k * ROW_U4 + lid * 2 + 1], vf + 8);
                                    #pragma unroll
                                    for (int i = 0; i < 16; ++i) o_reg[i] = sycl::fma(pval, vf[i], o_reg[i]);
                                }
                            }
                        }
                        l_sum = l_sum * alpha + psum;
                    }
                    sycl::group_barrier(item.get_group());
                }

                // Last split handles the <= 3 causal tail tokens for this query directly in registers
                if (sp == SPLITS - 1) {
                    const int32_t pos    = start_pos + tok;
                    const int32_t nv     = (pos + 1) / IDX_KPOOL;
                    const int32_t n_tail = (pos + 1) % IDX_KPOOL;
                    if (n_tail > 0) {
                        const int32_t tail_start = nv * IDX_KPOOL;
                        for (int32_t j = 0; j < n_tail; ++j) {
                            sycl::uint4 ku0, vu0, ku1, vu1;
                            kv.load_kv_u4(tail_start + j, kvh, cp0, cp1, lid * 2 + 0, ku0, vu0);
                            kv.load_kv_u4(tail_start + j, kvh, cp0, cp1, lid * 2 + 1, ku1, vu1);
                            float kf[16], vf[16];
                            halves(ku0, kf);
                            halves(ku1, kf + 8);
                            halves(vu0, vf);
                            halves(vu1, vf + 8);
                            float d0 = 0.0f, d1 = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 16; i += 2) {
                                d0 = sycl::fma(q_reg[i + 0], kf[i + 0], d0);
                                d1 = sycl::fma(q_reg[i + 1], kf[i + 1], d1);
                            }
                            const float sc = sycl::reduce_over_group(sg, d0 + d1, sycl::plus<float>());
                            const float new_max = sycl::fmax(m_max, sc);
                            const float alpha   = (l_sum > 0.0f) ? sycl::exp(m_max - new_max) : 0.0f;
                            const float pval    = sycl::exp(sc - new_max);
                            m_max = new_max;
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) o_reg[i] = sycl::fma(pval, vf[i], o_reg[i] * alpha);
                            l_sum = l_sum * alpha + pval;
                        }
                    }
                }

                #pragma unroll
                for (int i = 0; i < 16; ++i) dst[i] = o_reg[i];
                if (lid == 0) {
                    part_ml[row * 2 + 0] = m_max;
                    part_ml[row * 2 + 1] = l_sum;
                }
            });
    });
}

} // namespace qwen4::gpu
