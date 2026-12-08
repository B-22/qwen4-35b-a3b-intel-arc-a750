// ============================================================================
// gemv_next.hpp -- next-generation single-token (NT=1) GEMV kernels for the
// Qwen4-35B-A3B decoder on Intel Arc A750 (ACM-G10), namespace
// qwen4::gpu::fastnext.
//
// Contents
//   1. launch_gdn_qkvz_ba_fused_fast  -- gdn qkvz (Q5_K 2048->12288) and
//      beta/alpha (Q8_0 2048->64) in ONE launch; they share the same q8_1
//      activation vector, so the second launch (and its ~4-5 us of GPU launch
//      overhead) disappears.
//   2. launch_matmul_bf16_t1_fast     -- plain streaming BF16 x F32 GEMV
//      (PLE key/value, indexer q/k projections), 16 B per lane per step.
//   3. launch_matmul_q8_1_t1_fast2    -- drop-in replacement for the engine's
//      launch_matmul_q8_1_t1 with a wider tuning table (Q8_0 2048/4096/8192,
//      Q5_K 2048).
//
// Everything here is a plain functor + parallel_for inside q.submit, so it
// records into the engine's SYCL command graph exactly like the engine
// kernels.  Weight layouts are the engine's device layouts
// (gpu_dense_row_bytes): Q8_0 36 B/block, Q5_K 176 B/block, BF16 2 B/value.
//
// The namespace is deliberately NOT qwen4::gpu::fast so that this header can
// be included next to src/gemv_fast2.hpp without clashes.
// ============================================================================
#pragma once
#include "gguf_loader.hpp"
#include "gpu_kernels.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cmath>
#include <utility>
#include <type_traits>

namespace qwen4::gpu { namespace fastnext {

using BlockQ8_1 = gpu::BlockQ8_1;
static_assert(sizeof(BlockQ8_1) == 40, "BlockQ8_1 must be 40 bytes");

inline constexpr int SGL = 16;   // sub-group size of every kernel here

// ---------------------------------------------------------------- helpers ---
inline float load_f16(uint32_t w, int shift = 0) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>((w >> shift) & 0xFFFFu)));
}
inline int32_t dp4a_ss(int32_t a, int32_t b, int32_t c) {
    const auto va = sycl::vec<int32_t, 1>(a).as<sycl::vec<int8_t, 4>>().convert<int32_t>();
    const auto vb = sycl::vec<int32_t, 1>(b).as<sycl::vec<int8_t, 4>>().convert<int32_t>();
    return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
}
inline uint32_t rd32(const uint8_t * p) { return *reinterpret_cast<const uint32_t *>(p); }
inline int8_t sc_i8(uint32_t w, int idx) { return static_cast<int8_t>((w >> (8 * idx)) & 0xFFu); }
inline float bf16_lo(uint32_t w) { return sycl::bit_cast<float>((w & 0xFFFFu) << 16); }
inline float bf16_hi(uint32_t w) { return sycl::bit_cast<float>(w & 0xFFFF0000u); }

template <class F, size_t... Is>
inline void unroll_impl(F && f, std::index_sequence<Is...>) { (f(std::integral_constant<int, (int)Is>{}), ...); }
template <int N, class F>
inline void static_for(F && f) { unroll_impl(f, std::make_index_sequence<N>{}); }

// Q4_K / Q5_K 6-bit scale and min for sub-block J (0..7).
template <int J>
inline void k4_scale_min(uint32_t s0, uint32_t s1, uint32_t s2, int & sc, int & mn) {
    if constexpr (J < 4) {
        sc = (s0 >> (8 * J)) & 63; mn = (s1 >> (8 * J)) & 63;
    } else {
        constexpr int JJ = J - 4;
        sc = ((s2 >> (8 * JJ)) & 0xF) | (((s0 >> (6 + 8 * JJ)) & 3) << 4);
        mn = ((s2 >> (8 * JJ + 4)) & 0xF) | (((s1 >> (6 + 8 * JJ)) & 3) << 4);
    }
}

// ================================================================ decoders ==
// A decoder describes one quant block; see the driver below for the lane map
// (lane m = lid>>2 owns block m of the chunk, residue q = lid&3 owns dwords
// 16*a + 4*q of that block).

// ---- Q8_0: 36 B/block.  lane q owns qs bytes [8q, 8q+8) ----
struct DecQ8_0 {
    static constexpr int KBLK = 32, BLK_BYTES = 36, XBLK = 1, NLOAD = 3, LPB = 4;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) {
        v[0] = rd32(blk + 4 + 8 * q);
        v[1] = rd32(blk + 8 + 8 * q);
        v[2] = rd32(blk);
    }
    static inline float compute(const uint32_t * v, const uint8_t *, int q, const BlockQ8_1 * xb) {
        const float d = load_f16(v[2], 0);
        const BlockQ8_1 & x = xb[0];
        const int32_t s = dp4a_ss(static_cast<int32_t>(v[0]), x.qs[2 * q], 0)
                        + dp4a_ss(static_cast<int32_t>(v[1]), x.qs[2 * q + 1], 0);
        return (d * x.d) * static_cast<float>(s);
    }
};

// ---- Q8_0 wide: 16 B per lane per block.  2 lanes per block (q = lid&1 owns
//      qs bytes [16q, 16q+16)), so one 16-lane instruction covers 8 blocks =
//      288 B of row with 8 four-byte holes and 256 B of payload.  Same
//      arithmetic as DecQ8_0, only the lane -> address map changes.
struct DecQ8_0W16 {
    static constexpr int KBLK = 32, BLK_BYTES = 36, XBLK = 1, NLOAD = 5, LPB = 2;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) {
        const sycl::uint4 t = *reinterpret_cast<const sycl::uint4 *>(blk + 4 + 16 * q);
        v[0] = t.x(); v[1] = t.y(); v[2] = t.z(); v[3] = t.w();
        v[4] = rd32(blk);
    }
    static inline float compute(const uint32_t * v, const uint8_t *, int q, const BlockQ8_1 * xb) {
        const float d = load_f16(v[4], 0);
        const BlockQ8_1 & x = xb[0];
        const int32_t s = dp4a_ss(static_cast<int32_t>(v[0]), x.qs[4 * q + 0], 0)
                        + dp4a_ss(static_cast<int32_t>(v[1]), x.qs[4 * q + 1], 0)
                        + dp4a_ss(static_cast<int32_t>(v[2]), x.qs[4 * q + 2], 0)
                        + dp4a_ss(static_cast<int32_t>(v[3]), x.qs[4 * q + 3], 0);
        return (d * x.d) * static_cast<float>(s);
    }
};

// ---- Q5_K: 176 B/block.  v[0..7] = qs dwords ; v[8],v[9] = qh ; v[10..13] = header ----
struct DecQ5_K {
    static constexpr int KBLK = 256, BLK_BYTES = 176, XBLK = 8, NLOAD = 14, LPB = 4;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) {
        static_for<8>([&](auto ac) { constexpr int a = decltype(ac)::value; v[a] = rd32(blk + 48 + 16 * a + 4 * q); });
        v[8] = rd32(blk + 16 + 4 * q);
        v[9] = rd32(blk + 32 + 4 * q);
        static_for<4>([&](auto ac) { constexpr int a = decltype(ac)::value; v[10 + a] = rd32(blk + 4 * a); });
    }
    static inline float compute(const uint32_t * v, const uint8_t *, int q, const BlockQ8_1 * xb) {
        const float d = load_f16(v[10], 0), dmin = load_f16(v[10], 16);
        const uint32_t s0 = v[11], s1 = v[12], s2 = v[13];
        float acc = 0.0f;
        static_for<8>([&](auto ac) {
            constexpr int a = decltype(ac)::value;
            constexpr int g = a >> 1, jl = 2 * g, jh = jl + 1;
            const uint32_t qs = v[a], qh = v[8 + (a & 1)];
            const int xw = 4 * (a & 1) + q;
            int scl, mnl, sch, mnh;
            k4_scale_min<jl>(s0, s1, s2, scl, mnl);
            k4_scale_min<jh>(s0, s1, s2, sch, mnh);
            const int32_t qlo = static_cast<int32_t>((qs & 0x0F0F0F0Fu) | (((qh >> (2 * g)) & 0x01010101u) << 4));
            const int32_t qhi = static_cast<int32_t>(((qs >> 4) & 0x0F0F0F0Fu) | (((qh >> (2 * g + 1)) & 0x01010101u) << 4));
            const float cl = d * static_cast<float>(scl), ch = d * static_cast<float>(sch);
            acc += (cl * xb[jl].d) * static_cast<float>(dp4a_ss(qlo, xb[jl].qs[xw], 0))
                 + (ch * xb[jh].d) * static_cast<float>(dp4a_ss(qhi, xb[jh].qs[xw], 0));
        });
        if (q == 0) {
            float mn = 0.0f;
            static_for<8>([&](auto jc) {
                constexpr int j = decltype(jc)::value;
                int sc_, mn_;
                k4_scale_min<j>(s0, s1, s2, sc_, mn_);
                mn += static_cast<float>(mn_) * xb[j].s;
            });
            acc -= dmin * mn;
        }
        return acc;
    }
};

// ================================================================== driver ==
// One sub-group covers BLK = 4*GS quant blocks; TPR = NB/BLK sub-groups
// cooperate on one row through SLM.  Only the NB % BLK == 0 tiling is used
// here (the fused kernel needs a uniform work-group shape).
template <class Dec, int K, int GS, int WG>
struct RowPart {
    static constexpr int KBLK = Dec::KBLK;
    static constexpr int LPB  = Dec::LPB;              // lanes per quant block
    static constexpr int NCH  = SGL / LPB;             // blocks per 16-lane instruction
    static constexpr int NB   = K / KBLK;
    static constexpr int BLK  = NCH * GS;
    static_assert(NB % BLK == 0, "blocks per sub-group must divide the row");
    static constexpr int TPR  = NB / BLK;
    static constexpr int SGW  = TPR * SGL;
    static constexpr int RWG  = WG / SGW;
    static_assert(RWG >= 1 && WG % SGW == 0, "WG must be a multiple of TPR*16");
    static constexpr int SLM  = RWG * TPR;
    static constexpr size_t RB = (size_t)NB * Dec::BLK_BYTES;
    static constexpr int NPAIR = (LPB == 2) ? 1 : 2;   // shuffle steps to sum a block

    // wg is the work-group index *within this part*.
    static inline void run(sycl::nd_item<1> it, int wg, int n_rows, const uint8_t * w,
                           const BlockQ8_1 * xq, float * y, sycl::local_accessor<float, 1> slm) {
        const int lz = (int)it.get_local_id(0);
        const int lid = lz & 15, sg_in_wg = lz >> 4;
        const int local_r = sg_in_wg / TPR;
        const int tpr = sg_in_wg % TPR;
        const int row0 = wg * RWG + local_r;
        const int rowc = (row0 < n_rows) ? row0 : (n_rows - 1);
        const int m = lid / LPB, q = lid % LPB;
        auto sgr = it.get_sub_group();

        const uint8_t * bp[GS];
        static_for<GS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            const int b = tpr * BLK + NCH * s + m;
            bp[s] = w + (size_t)rowc * RB + (size_t)b * Dec::BLK_BYTES;
        });

        uint32_t v[GS][Dec::NLOAD];
        static_for<GS>([&](auto sc) { constexpr int s = decltype(sc)::value; Dec::load(bp[s], q, v[s]); });

        float acc[GS];
        static_for<GS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            const int b = tpr * BLK + NCH * s + m;
            acc[s] = Dec::compute(v[s], bp[s], q, xq + (size_t)b * Dec::XBLK);
        });

        static_for<GS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            float a = acc[s];
            if constexpr (NPAIR >= 1) a = a + sycl::select_from_group(sgr, a, lid ^ 1);
            if constexpr (NPAIR >= 2) a = a + sycl::select_from_group(sgr, a, lid ^ 2);
            acc[s] = a;
        });

        float part = 0.0f;
        static_for<GS>([&](auto sc) { constexpr int s = decltype(sc)::value; if (q == 0) part += acc[s]; });
        const float tot = sycl::reduce_over_group(sgr, part, sycl::plus<float>());

        if constexpr (TPR > 1) {
            if (lid == 0) slm[local_r * TPR + tpr] = tot;
            sycl::group_barrier(it.get_group());
            if (tpr == 0 && lid == 0 && row0 < n_rows) {
                float sum = 0.0f;
                for (int t = 0; t < TPR; ++t) sum += slm[local_r * TPR + t];
                y[row0] = sum;
            }
        } else {
            if (lid == 0 && row0 < n_rows) y[row0] = tot;
        }
    }
};

// ------------------------------------------------------- fused qkvz + ba ---
// One launch computes qkvz (Q5_K, n5 rows) and ba (Q8_0, n8 rows) from the
// same q8_1 activation vector.  The ba work-groups are appended to the qkvz
// grid; both branches are uniform per work-group.
template <int K, int GS5, int GS8, int WG>
struct FusedQkvzBa {
    using P5 = RowPart<DecQ5_K, K, GS5, WG>;
    using P8 = RowPart<DecQ8_0, K, GS8, WG>;
    static constexpr int NQ_WG = 12288 / P5::RWG;
    static constexpr int NB_WG = 64 / P8::RWG;
    static constexpr int SLMSZ = (P5::SLM > P8::SLM) ? P5::SLM : P8::SLM;

    const uint8_t * w5;
    const uint8_t * w8;
    const BlockQ8_1 * xq;
    float * y5;
    float * y8;
    int32_t n5;
    int32_t n8;
    int32_t nq_wg;
    sycl::local_accessor<float, 1> slm;

    [[sycl::reqd_sub_group_size(SGL)]] void operator()(sycl::nd_item<1> it) const {
        const int wg = (int)it.get_group(0);
        if (wg < nq_wg) P5::run(it, wg, n5, w5, xq, y5, slm);
        else            P8::run(it, wg - nq_wg, n8, w8, xq, y8, slm);
    }
};

template <int K, int GS5, int GS8, int WG>
inline void launch_gdn_qkvz_ba_fused(sycl::queue & q, const uint8_t * w5, const uint8_t * w8,
                                     int32_t n5, int32_t n8, const BlockQ8_1 * xq,
                                     float * y5, float * y8) {
    using F = FusedQkvzBa<K, GS5, GS8, WG>;
    const int nq_wg = (n5 + F::P5::RWG - 1) / F::P5::RWG;
    const int nb_wg = (n8 + F::P8::RWG - 1) / F::P8::RWG;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(F::SLMSZ), h);
        h.parallel_for(sycl::nd_range<1>((size_t)(nq_wg + nb_wg) * WG, WG),
                       F{w5, w8, xq, y5, y8, n5, n8, nq_wg, slm});
    });
}

// Drop-in for the engine's two calls
//   mm_t1<Q5_K>(attn_qkv_gate, D_MODEL, SSM_QKV_GATE_ROWS, x, qkvz)
//   mm_t1<Q8_0>(ssm_beta_alpha, D_MODEL, 2*SSM_DT_RANK,   x, ba)
inline void launch_gdn_qkvz_ba_fused_fast(sycl::queue & q, const uint8_t * w5, const uint8_t * w8,
                                          const BlockQ8_1 * x_q8, float * qkvz_out, float * ba_out,
                                          int32_t n5 = 12288, int32_t n8 = 64, int variant = 0) {
    // variant 0 is the tuned default: qkvz GS=2 (one sub-group per row) and ba
    // GS=4 (4 sub-groups per row) in 64-thread work-groups.
    switch (variant) {
        case 0: launch_gdn_qkvz_ba_fused<2048, 2, 4, 64>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 1: launch_gdn_qkvz_ba_fused<2048, 2, 4, 128>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 2: launch_gdn_qkvz_ba_fused<2048, 2, 2, 128>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 3: launch_gdn_qkvz_ba_fused<2048, 1, 4, 128>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 4: launch_gdn_qkvz_ba_fused<2048, 2, 8, 256>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 5: launch_gdn_qkvz_ba_fused<2048, 2, 8, 128>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 6: launch_gdn_qkvz_ba_fused<2048, 1, 8, 128>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 7: launch_gdn_qkvz_ba_fused<2048, 2, 16, 128>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 8: launch_gdn_qkvz_ba_fused<2048, 2, 8, 64>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 9: launch_gdn_qkvz_ba_fused<2048, 2, 16, 64>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 10: launch_gdn_qkvz_ba_fused<2048, 1, 4, 64>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        case 11: launch_gdn_qkvz_ba_fused<2048, 2, 8, 32>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out); return;
        default: break;
    }
    launch_gdn_qkvz_ba_fused<2048, 2, 4, 64>(q, w5, w8, n5, n8, x_q8, qkvz_out, ba_out);
}

// ------------------------------------------------------- plain GEMV (q8_1) --
template <class Dec, int K, int GS, int WG>
inline void launch_gemv_q8_t1(sycl::queue & q, const uint8_t * w, int32_t n_out,
                               const BlockQ8_1 * xq, float * y) {
    using P = RowPart<Dec, K, GS, WG>;
    const size_t n_wg = ((size_t)n_out + P::RWG - 1) / P::RWG;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(P::SLM), h);
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGL)]] {
                           P::run(it, (int)it.get_group(0), n_out, w, xq, y, slm);
                       });
    });
}

// ====================================================== BF16 x F32 GEMV ====
// y[row] = sum_k bf16(W[row][k]) * x[k].  A "step" is one load instruction of
// VW bytes per lane, i.e. 16*VW contiguous bytes per sub-group.  A thread does
// NS steps; TPR = steps-per-row / NS sub-groups cooperate on a row through
// SLM.  All weight loads of a thread are issued before any arithmetic.
template <int K, int VW, int NS, int WG>
struct GemvBf16 {
    static constexpr int RB    = 2 * K;              // row bytes
    static constexpr int SB    = SGL * VW;           // bytes per sub-group step
    static constexpr int NSTEP = RB / SB;            // steps per row
    static_assert(RB % SB == 0, "row must be a multiple of the step");
    static_assert(NSTEP % NS == 0, "steps per row must divide NS");
    static constexpr int TPR   = NSTEP / NS;
    static constexpr int SGW   = TPR * SGL;
    static constexpr int RWG   = WG / SGW;
    static_assert(RWG >= 1 && WG % SGW == 0, "WG must be a multiple of TPR*16");
    static constexpr int SLMSZ = (TPR > 1) ? RWG * TPR : 1;
    static constexpr int NDW   = VW / 4;             // dwords per lane per step

    const uint16_t * w;
    const float * x;
    float * y;
    int32_t n_out;
    sycl::local_accessor<float, 1> slm;

    [[sycl::reqd_sub_group_size(SGL)]] void operator()(sycl::nd_item<1> it) const {
        const int lz = (int)it.get_local_id(0);
        const int lid = lz & 15, sg_in_wg = lz >> 4;
        const int local_r = sg_in_wg / TPR;
        const int tpr = sg_in_wg % TPR;
        const int row0 = (int)it.get_group(0) * RWG + local_r;
        const int rowc = (row0 < n_out) ? row0 : (n_out - 1);
        auto sgr = it.get_sub_group();

        const uint8_t * rp = reinterpret_cast<const uint8_t *>(w) + (size_t)rowc * RB;
        uint32_t v[NS][NDW];
        static_for<NS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            const uint8_t * p = rp + (size_t)(tpr * NS + s) * SB + (size_t)lid * VW;
            if constexpr (VW == 16) {
                const sycl::uint4 t = *reinterpret_cast<const sycl::uint4 *>(p);
                v[s][0] = t.x(); v[s][1] = t.y(); v[s][2] = t.z(); v[s][3] = t.w();
            } else if constexpr (VW == 8) {
                const sycl::uint2 t = *reinterpret_cast<const sycl::uint2 *>(p);
                v[s][0] = t.x(); v[s][1] = t.y();
            } else {
                static_for<NDW>([&](auto ic) { constexpr int i = decltype(ic)::value; v[s][i] = rd32(p + 4 * i); });
            }
        });

        float acc = 0.0f;
        static_for<NS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            const int k0 = (int)((size_t)(tpr * NS + s) * SB / 2 + (size_t)lid * (VW / 2));
            static_for<NDW>([&](auto ic) {
                constexpr int i = decltype(ic)::value;
                const sycl::float2 xv = *reinterpret_cast<const sycl::float2 *>(x + k0 + 2 * i);
                acc = sycl::fma(bf16_lo(v[s][i]), xv.x(), acc);
                acc = sycl::fma(bf16_hi(v[s][i]), xv.y(), acc);
            });
        });

        const float tot = sycl::reduce_over_group(sgr, acc, sycl::plus<float>());
        if constexpr (TPR > 1) {
            if (lid == 0) slm[local_r * TPR + tpr] = tot;
            sycl::group_barrier(it.get_group());
            if (tpr == 0 && lid == 0 && row0 < n_out) {
                float sum = 0.0f;
                for (int t = 0; t < TPR; ++t) sum += slm[local_r * TPR + t];
                y[row0] = sum;
            }
        } else {
            if (lid == 0 && row0 < n_out) y[row0] = tot;
        }
    }
};

template <int K, int VW, int NS, int WG>
inline void launch_gemv_bf16(sycl::queue & q, const uint16_t * w, int32_t n_out, const float * x, float * y) {
    using G = GemvBf16<K, VW, NS, WG>;
    const size_t n_wg = ((size_t)n_out + G::RWG - 1) / G::RWG;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(G::SLMSZ), h);
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG), G{w, x, y, n_out, slm});
    });
}

// variant: 0 = default (tuned), others are the sweep points used in the lab.
inline void launch_matmul_bf16_t1_fast(sycl::queue & q, const uint16_t * w, int32_t n_in, int32_t n_out,
                                       const float * x, float * y, int variant = 0) {
    if (n_in == 2048) {
        switch (variant) {
            case 0: launch_gemv_bf16<2048, 16, 4, 256>(q, w, n_out, x, y); return;
            case 1: launch_gemv_bf16<2048, 16, 2, 256>(q, w, n_out, x, y); return;
            case 2: launch_gemv_bf16<2048, 16, 8, 256>(q, w, n_out, x, y); return;
            case 3: launch_gemv_bf16<2048, 16, 4, 128>(q, w, n_out, x, y); return;
            case 4: launch_gemv_bf16<2048, 16, 2, 128>(q, w, n_out, x, y); return;
            case 5: launch_gemv_bf16<2048, 16, 16, 256>(q, w, n_out, x, y); return;
            case 6: launch_gemv_bf16<2048, 8, 4, 256>(q, w, n_out, x, y); return;
            case 7: launch_gemv_bf16<2048, 8, 8, 256>(q, w, n_out, x, y); return;
            case 8: launch_gemv_bf16<2048, 16, 8, 128>(q, w, n_out, x, y); return;
            case 9: launch_gemv_bf16<2048, 8, 2, 256>(q, w, n_out, x, y); return;
            default: break;
        }
    }
    gpu::launch_matmul(q, GGMLType::BF16, reinterpret_cast<const uint8_t *>(w), n_in, n_out, x, n_in, y, n_out, 1);
}

// ============================================================ drop-in API ===
template <GGMLType W> struct FastDec2 { using Dec = void; };
template <> struct FastDec2<GGMLType::Q8_0> { using Dec = DecQ8_0; };
template <> struct FastDec2<GGMLType::Q5_K> { using Dec = DecQ5_K; };

// y[n_out] = W[n_out][n_in] . x_q8.  Falls back to the engine kernel for any
// (type, n_in) combination that is not listed.
template <GGMLType W>
inline void launch_matmul_q8_1_t1_fast2(sycl::queue & q, const uint8_t * w, int32_t n_in, int32_t n_out,
                                        const BlockQ8_1 * x_q8, float * y, int variant = 0) {
    using Dec = typename FastDec2<W>::Dec;
    if constexpr (std::is_void_v<Dec>) {
        gpu::launch_matmul_q8_1_t1<W>(q, w, n_in, n_out, reinterpret_cast<const gpu::BlockQ8_1 *>(x_q8), y);
        return;
    }
    if constexpr (W == GGMLType::Q8_0) {
        switch (n_in) {
            case 2048:
                switch (variant) {
                    case 0: launch_gemv_q8_t1<Dec, 2048, 8, 128>(q, w, n_out, x_q8, y); return;
                    case 1: launch_gemv_q8_t1<Dec, 2048, 4, 128>(q, w, n_out, x_q8, y); return;
                    case 2: launch_gemv_q8_t1<Dec, 2048, 2, 128>(q, w, n_out, x_q8, y); return;
                    case 3: launch_gemv_q8_t1<Dec, 2048, 1, 256>(q, w, n_out, x_q8, y); return;
                    case 4: launch_gemv_q8_t1<Dec, 2048, 16, 128>(q, w, n_out, x_q8, y); return;
                    case 5: launch_gemv_q8_t1<Dec, 2048, 8, 256>(q, w, n_out, x_q8, y); return;
                    case 6: launch_gemv_q8_t1<Dec, 2048, 8, 64>(q, w, n_out, x_q8, y); return;
                    case 7: launch_gemv_q8_t1<Dec, 2048, 4, 256>(q, w, n_out, x_q8, y); return;
                    default: break;
                }
                break;
            case 4096:
                switch (variant) {
                    case 0: launch_gemv_q8_t1<Dec, 4096, 8, 128>(q, w, n_out, x_q8, y); return;
                    case 1: launch_gemv_q8_t1<Dec, 4096, 4, 128>(q, w, n_out, x_q8, y); return;
                    case 2: launch_gemv_q8_t1<Dec, 4096, 2, 256>(q, w, n_out, x_q8, y); return;
                    case 3: launch_gemv_q8_t1<Dec, 4096, 16, 128>(q, w, n_out, x_q8, y); return;
                    case 4: launch_gemv_q8_t1<Dec, 4096, 8, 256>(q, w, n_out, x_q8, y); return;
                    case 5: launch_gemv_q8_t1<Dec, 4096, 8, 64>(q, w, n_out, x_q8, y); return;
                    case 6: launch_gemv_q8_t1<Dec, 4096, 4, 256>(q, w, n_out, x_q8, y); return;
                    case 7: launch_gemv_q8_t1<Dec, 4096, 1, 512>(q, w, n_out, x_q8, y); return;
                    default: break;
                }
                break;
            default: break;
        }
    } else if constexpr (W == GGMLType::Q5_K) {
        switch (n_in) {
            case 2048:
                switch (variant) {
                    case 0: launch_gemv_q8_t1<Dec, 2048, 2, 128>(q, w, n_out, x_q8, y); return;
                    case 1: launch_gemv_q8_t1<Dec, 2048, 1, 128>(q, w, n_out, x_q8, y); return;
                    case 2: launch_gemv_q8_t1<Dec, 2048, 2, 256>(q, w, n_out, x_q8, y); return;
                    case 3: launch_gemv_q8_t1<Dec, 2048, 2, 64>(q, w, n_out, x_q8, y); return;
                    default: break;
                }
                break;
            default: break;
        }
    }
    gpu::launch_matmul_q8_1_t1<W>(q, w, n_in, n_out, reinterpret_cast<const gpu::BlockQ8_1 *>(x_q8), y);
}

// Q8_0 with the wide (16 B/lane) lane map.  Same numerics as DecQ8_0.
template <GGMLType W>
inline void launch_matmul_q8_1_t1_w16(sycl::queue & q, const uint8_t * w, int32_t n_in, int32_t n_out,
                                      const BlockQ8_1 * x_q8, float * y, int variant = 0) {
    if constexpr (W == GGMLType::Q8_0) {
        switch (n_in) {
            case 2048:
                switch (variant) {
                    case 0: launch_gemv_q8_t1<DecQ8_0W16, 2048, 4, 128>(q, w, n_out, x_q8, y); return;
                    case 1: launch_gemv_q8_t1<DecQ8_0W16, 2048, 2, 128>(q, w, n_out, x_q8, y); return;
                    case 2: launch_gemv_q8_t1<DecQ8_0W16, 2048, 8, 128>(q, w, n_out, x_q8, y); return;
                    case 3: launch_gemv_q8_t1<DecQ8_0W16, 2048, 4, 256>(q, w, n_out, x_q8, y); return;
                    case 4: launch_gemv_q8_t1<DecQ8_0W16, 2048, 2, 256>(q, w, n_out, x_q8, y); return;
                    case 5: launch_gemv_q8_t1<DecQ8_0W16, 2048, 4, 64>(q, w, n_out, x_q8, y); return;
                    case 6: launch_gemv_q8_t1<DecQ8_0W16, 2048, 1, 128>(q, w, n_out, x_q8, y); return;
                    default: break;
                }
                break;
            case 4096:
                switch (variant) {
                    case 0: launch_gemv_q8_t1<DecQ8_0W16, 4096, 4, 128>(q, w, n_out, x_q8, y); return;
                    case 1: launch_gemv_q8_t1<DecQ8_0W16, 4096, 8, 128>(q, w, n_out, x_q8, y); return;
                    case 2: launch_gemv_q8_t1<DecQ8_0W16, 4096, 2, 128>(q, w, n_out, x_q8, y); return;
                    case 3: launch_gemv_q8_t1<DecQ8_0W16, 4096, 4, 256>(q, w, n_out, x_q8, y); return;
                    case 4: launch_gemv_q8_t1<DecQ8_0W16, 4096, 8, 256>(q, w, n_out, x_q8, y); return;
                    case 5: launch_gemv_q8_t1<DecQ8_0W16, 4096, 4, 64>(q, w, n_out, x_q8, y); return;
                    case 6: launch_gemv_q8_t1<DecQ8_0W16, 4096, 16, 128>(q, w, n_out, x_q8, y); return;
                    case 7: launch_gemv_q8_t1<DecQ8_0W16, 4096, 2, 256>(q, w, n_out, x_q8, y); return;
                    default: break;
                }
                break;
            default: break;
        }
    }
    launch_matmul_q8_1_t1_fast2<W>(q, w, n_in, n_out, x_q8, y, 0);
}


} }   // namespace qwen4::gpu::fastnext
