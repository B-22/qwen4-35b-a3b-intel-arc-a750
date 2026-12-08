// ============================================================================
// gemv_fast2.hpp -- bandwidth-bound single-token GEMV kernels for Intel Arc
// (DG2 / A750), namespace qwen4::gpu::fast.
//
//   y[row] = sum_k W[row][k] * x[k]      (x given as BlockQ8_1, n_in values)
//
// Drop-in API:
//   template <GGMLType W> void launch_matmul_q8_1_t1_fast(sycl::queue &,
//       const uint8_t * w, int32_t n_in, int32_t n_out, const BlockQ8_1 * x_q8, float * y);
// plus the tunable building block
//   template <class Dec, int K, int GS, int WG> void launch_gemv_t1(...)
//
// Layout: one sub-group (16 lanes) owns a "chunk" of 4 quant blocks; lane
// m = lid>>2 owns block m of the chunk, lane residue q = lid&3 owns dwords
// 16*a + 4*q of that block.  Every 16-lane load instruction therefore reads
// four contiguous 16-byte pieces (the pattern that reached 411 GB/s on
// lm_head in a standalone kernel benchmark). All weight loads of a thread are issued before
// any arithmetic (compile-time unrolled), so the kernel is bytes-in-flight
// bound, not latency bound.
//
// Weight layouts are the engine's device layouts (gpu_dense_row_bytes):
//   Q8_0    36 B/block  [d:f16][pad:u16][qs:i8 x32]
//   Q6_K   212 B/block  [ql:u8 x128][qh:u8 x64][scales:i8 x16][d:f16][pad:u16]
//   Q5_K   176 B/block  [d:f16][dmin:f16][scales:u8 x12][qh:u8 x32][qs:u8 x128]
//   Q4_K   144 B/block  [d:f16][dmin:f16][scales:u8 x12][qs:u8 x128]
//   IQ4_XS 136 B/block  [d:f16][scales_h:u16][scales_l:u8 x4][qs:u8 x128]
// ============================================================================
#pragma once
#include "gguf_loader.hpp"
#include "gpu_kernels.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cmath>
#include <utility>
#include <type_traits>

namespace qwen4::gpu { namespace fast {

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
inline int32_t byte_sub_4(uint32_t a, uint32_t b) {
    return static_cast<int32_t>(((a | 0x80808080u) - b) ^ 0x80808080u);
}
inline uint32_t rd32(const uint8_t * p) { return *reinterpret_cast<const uint32_t *>(p); }
inline int8_t sc_i8(uint32_t w, int idx) { return static_cast<int8_t>((w >> (8 * idx)) & 0xFFu); }

template <class F, size_t... Is>
inline void unroll_impl(F && f, std::index_sequence<Is...>) { (f(std::integral_constant<int, (int)Is>{}), ...); }
// compile-time unrolled loop: f(std::integral_constant<int,k>) for k in [0,N)
template <int N, class F>
inline void static_for(F && f) { unroll_impl(f, std::make_index_sequence<N>{}); }

// Q4_K / Q5_K 6-bit scale and min for sub-block J (0..7); s0..s2 are the three
// scale dwords (scales[0..11]).  Matches ggml get_scale_min_k4.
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

// IQ4_NL codebook (ggml kvalues_iq4nl).
inline int8_t IQ4_KVAL_I8(int n) {
    static constexpr int8_t K[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return K[n];
}

// ================================================================ decoders ==
// A decoder describes one quant block:
//   KBLK      values per block (32 or 256)
//   BLK_BYTES device bytes per block
//   XBLK      BlockQ8_1 blocks per quant block (1 or 8)
//   NLOAD     dwords loaded per lane
//   load()    issues every weight load of the lane (called for all blocks of
//             the thread before any compute)
//   compute() returns this lane's partial dot product for the block; the four
//             lanes of a block are summed by the driver, so a term that must
//             be counted once per block is added by lane q == 0 only.

// ---- Q8_0: 36 B.  lane q owns qs bytes [8q,8q+8) (one 8-byte load per lane,
//      so a 4-lane group covers the 32 B of qs in a single instruction) ----
struct DecQ8_0 {
    static constexpr int KBLK = 32, BLK_BYTES = 36, XBLK = 1, NLOAD = 3;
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

// ---- Q6_K: 212 B.  13 rounds of 16 B cover ql+qh+scales, plus d ----
struct DecQ6_K {
    static constexpr int KBLK = 256, BLK_BYTES = 212, XBLK = 8, NLOAD = 14;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) {
        static_for<13>([&](auto ac) { constexpr int a = decltype(ac)::value; v[a] = rd32(blk + 16 * a + 4 * q); });
        v[13] = rd32(blk + 208);
    }
    static inline float compute(const uint32_t * v, const uint8_t * blk, int q, const BlockQ8_1 * xb) {
        uint32_t sw[4];
        static_for<4>([&](auto ic) { constexpr int i = decltype(ic)::value; sw[i] = rd32(blk + 192 + 4 * i); });
        const float d = load_f16(v[13], 0);
        float acc = 0.0f;
        static_for<8>([&](auto jc) {
            constexpr int j = decltype(jc)::value;
            constexpr int h = (j >> 1) & 1;
            const uint32_t ql = v[j], qh = v[8 + 2 * (j >> 2) + (j & 1)];
            const int32_t vlo = byte_sub_4((ql & 0x0F0F0F0Fu) | ((qh & (h ? 0x0C0C0C0Cu : 0x03030303u)) << (h ? 2 : 4)), 0x20202020u);
            const int32_t vhi = byte_sub_4(((ql >> 4) & 0x0F0F0F0Fu) | ((qh >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
            constexpr int jlo = 4 * (j >> 2) + h, jhi = jlo + 2;
            constexpr int slo = (j & 4) ? j + 4 : j, shi = slo + 4;
            const int xw = 4 * (j & 1) + q;
            const float sclo = d * static_cast<float>(sc_i8(sw[slo >> 2], slo & 3));
            const float schi = d * static_cast<float>(sc_i8(sw[shi >> 2], shi & 3));
            const int32_t ilo = dp4a_ss(vlo, xb[jlo].qs[xw], 0);
            const int32_t ihi = dp4a_ss(vhi, xb[jhi].qs[xw], 0);
            acc += (sclo * xb[jlo].d) * static_cast<float>(ilo) + (schi * xb[jhi].d) * static_cast<float>(ihi);
        });
        return acc;
    }
};

// ---- Q4_K: 144 B.  v[0..7] = qs dwords 16a+4q ; v[8..11] = header ----
// value V = 64g + 32hi + l : qs[32g+l] nibble(hi), sub-block 2g+hi, x block 2g+hi
struct DecQ4_K {
    static constexpr int KBLK = 256, BLK_BYTES = 144, XBLK = 8, NLOAD = 12;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) {
        static_for<8>([&](auto ac) { constexpr int a = decltype(ac)::value; v[a] = rd32(blk + 16 + 16 * a + 4 * q); });
        static_for<4>([&](auto ac) { constexpr int a = decltype(ac)::value; v[8 + a] = rd32(blk + 4 * a); });
    }
    static inline float compute(const uint32_t * v, const uint8_t *, int q, const BlockQ8_1 * xb) {
        const float d = load_f16(v[8], 0), dmin = load_f16(v[8], 16);
        const uint32_t s0 = v[9], s1 = v[10], s2 = v[11];
        float acc = 0.0f;
        static_for<8>([&](auto ac) {
            constexpr int a = decltype(ac)::value;
            constexpr int g = a >> 1, jl = 2 * g, jh = jl + 1;
            const int xw = 4 * (a & 1) + q;
            int scl, mnl, sch, mnh;
            k4_scale_min<jl>(s0, s1, s2, scl, mnl);
            k4_scale_min<jh>(s0, s1, s2, sch, mnh);
            const int32_t qlo = static_cast<int32_t>(v[a] & 0x0F0F0F0Fu);
            const int32_t qhi = static_cast<int32_t>((v[a] >> 4) & 0x0F0F0F0Fu);
            const float cl = d * static_cast<float>(scl), ch = d * static_cast<float>(sch);
            acc += (cl * xb[jl].d) * static_cast<float>(dp4a_ss(qlo, xb[jl].qs[xw], 0))
                 + (ch * xb[jh].d) * static_cast<float>(dp4a_ss(qhi, xb[jh].qs[xw], 0));
        });
        if (q == 0) {   // -dmin * sum_j m_j * sum(x_j), counted once per block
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

// ---- Q5_K: 176 B.  v[0..7] = qs dwords ; v[8],v[9] = qh dwords ; v[10..13] = header ----
struct DecQ5_K {
    static constexpr int KBLK = 256, BLK_BYTES = 176, XBLK = 8, NLOAD = 14;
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

// ---- IQ4_XS: 136 B.  v[0..7] = qs dwords (lane q: sub-block a, word q) ; v[8],v[9] = header ----
struct DecIQ4_XS {
    static constexpr int KBLK = 256, BLK_BYTES = 136, XBLK = 8, NLOAD = 10;
    static inline void load(const uint8_t * blk, int q, uint32_t * v) {
        static_for<8>([&](auto ac) { constexpr int a = decltype(ac)::value; v[a] = rd32(blk + 8 + 16 * a + 4 * q); });
        v[8] = rd32(blk);
        v[9] = rd32(blk + 4);
    }
    static inline float compute(const uint32_t * v, const uint8_t *, int q, const BlockQ8_1 * xb) {
        const float d = load_f16(v[8], 0);
        const uint32_t sh = v[8] >> 16, sl = v[9];
        float acc = 0.0f;
        static_for<8>([&](auto ac) {
            constexpr int a = decltype(ac)::value;   // = sub-block index
            const uint32_t qw = v[a];
            const int ls = static_cast<int>(((sl >> (4 * a)) & 0x0Fu) | (((sh >> (2 * a)) & 0x3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            uint32_t lo = 0, hi = 0;
            static_for<4>([&](auto ic) {
                constexpr int i = decltype(ic)::value;
                const uint32_t byte = (qw >> (8 * i)) & 0xFFu;
                lo |= static_cast<uint32_t>(static_cast<uint8_t>(IQ4_KVAL_I8(static_cast<int>(byte & 0x0Fu)))) << (8 * i);
                hi |= static_cast<uint32_t>(static_cast<uint8_t>(IQ4_KVAL_I8(static_cast<int>(byte >> 4)))) << (8 * i);
            });
            const BlockQ8_1 & x = xb[a];
            const int32_t s = dp4a_ss(static_cast<int32_t>(lo), x.qs[q], 0)
                            + dp4a_ss(static_cast<int32_t>(hi), x.qs[4 + q], 0);
            acc += (dl * x.d) * static_cast<float>(s);
        });
        return acc;
    }
};

// ================================================================== driver ==
// One thread covers BLK = 4*GS quant blocks.  Two tilings are supported:
//   NB % BLK == 0 : TPR = NB/BLK sub-groups cooperate on one row (SLM reduce)
//   BLK % NB == 0 : RPT = BLK/NB rows per sub-group, no SLM
template <class Dec, int K, int GS, int WG = 128>
struct GemvT1 {
    static constexpr int KBLK = Dec::KBLK;
    static constexpr int NB   = K / KBLK;                 // blocks per row
    static constexpr int BLK  = 4 * GS;                   // blocks per thread
    static_assert((NB % BLK == 0) || (BLK % NB == 0), "thread blocks must tile the row");
    static constexpr int TPR  = (NB % BLK == 0) ? NB / BLK : 1;   // sub-groups per row
    static constexpr int RPT  = (NB % BLK == 0) ? 1 : BLK / NB;   // rows per sub-group
    static constexpr int SGW  = TPR * SGL;
    static constexpr int RWG  = (WG / SGW) * RPT;        // rows per work-group
    static_assert(RWG >= 1 && WG % SGW == 0, "WG must be a multiple of TPR*16");
    static constexpr int SLMSZ = (TPR > 1) ? RWG * TPR : 1;

    const uint8_t * w;
    const BlockQ8_1 * xq;
    float * y;
    int32_t n_out;
    sycl::local_accessor<float, 1> slm;

    [[sycl::reqd_sub_group_size(SGL)]] void operator()(sycl::nd_item<1> it) const {
        constexpr size_t RB = (size_t)NB * Dec::BLK_BYTES;
        const int lz = (int)it.get_local_id(0);
        const int lid = lz & 15, sg_in_wg = lz >> 4;
        const int wg = (int)it.get_group(0);
        const int local_r = sg_in_wg / TPR;
        const int tpr = sg_in_wg % TPR;
        const int row0 = wg * RWG + local_r * RPT;
        const int rowc = (row0 < n_out) ? row0 : (n_out - 1);
        const int m = lid >> 2, q = lid & 3;
        auto sgr = it.get_sub_group();

        const uint8_t * bp[GS];
        int bi[GS];
        static_for<GS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            const int idx = 4 * s + m;
            int row, b;
            if constexpr (TPR > 1) { row = rowc; b = tpr * BLK + idx; }
            else { row = rowc + idx / NB; b = idx % NB; if (row > n_out - 1) row = n_out - 1; }
            bi[s] = b;
            bp[s] = w + (size_t)row * RB + (size_t)b * Dec::BLK_BYTES;
        });

        uint32_t v[GS][Dec::NLOAD];
        static_for<GS>([&](auto sc) { constexpr int s = decltype(sc)::value; Dec::load(bp[s], q, v[s]); });

        float acc[GS];
        static_for<GS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            acc[s] = Dec::compute(v[s], bp[s], q, xq + (size_t)bi[s] * Dec::XBLK);
        });

        // sum the four lanes of each block
        static_for<GS>([&](auto sc) {
            constexpr int s = decltype(sc)::value;
            float a = acc[s] + sycl::select_from_group(sgr, acc[s], lid ^ 1);
            a += sycl::select_from_group(sgr, a, lid ^ 2);
            acc[s] = a;
        });

        float tot[RPT];
        static_for<RPT>([&](auto rc) {
            constexpr int r = decltype(rc)::value;
            float part = 0.0f;
            static_for<GS>([&](auto sc) {
                constexpr int s = decltype(sc)::value;
                if constexpr (TPR > 1) { if (q == 0) part += acc[s]; }
                else { if (q == 0 && ((4 * s + m) / NB == r)) part += acc[s]; }
            });
            tot[r] = sycl::reduce_over_group(sgr, part, sycl::plus<float>());
        });

        if constexpr (TPR > 1) {
            if (lid == 0) slm[local_r * TPR + tpr] = tot[0];
            sycl::group_barrier(it.get_group());
            if (tpr == 0 && lid == 0 && row0 < n_out) {
                float sum = 0.0f;
                for (int t = 0; t < TPR; ++t) sum += slm[local_r * TPR + t];
                y[row0] = sum;
            }
        } else {
            static_for<RPT>([&](auto rc) {
                constexpr int r = decltype(rc)::value;
                const int row = row0 + r;
                if (lid == 0 && row < n_out) y[row] = tot[r];
            });
        }
    }
};

template <class Dec, int K, int GS, int WG = 128>
inline void launch_gemv_t1(sycl::queue & q, const uint8_t * w, int32_t n_out, const BlockQ8_1 * xq, float * y) {
    using Krn = GemvT1<Dec, K, GS, WG>;
    const size_t n_wg = ((size_t)n_out + Krn::RWG - 1) / Krn::RWG;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(Krn::SLMSZ), h);
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG), Krn{w, xq, y, n_out, slm});
    });
}

// ============================================================ drop-in API ===
template <GGMLType W> struct FastDec { using Dec = void; };
template <> struct FastDec<GGMLType::Q8_0>   { using Dec = DecQ8_0;   };
template <> struct FastDec<GGMLType::Q6_K>   { using Dec = DecQ6_K;   };
template <> struct FastDec<GGMLType::Q5_K>   { using Dec = DecQ5_K;   };
template <> struct FastDec<GGMLType::Q4_K>   { using Dec = DecQ4_K;   };
template <> struct FastDec<GGMLType::IQ4_XS> { using Dec = DecIQ4_XS; };

// y[n_out] = W[n_out][n_in] . x_q8.  Falls back to the engine kernel for any
// (type, n_in) combination that is not listed below.
template <GGMLType W>
inline void launch_matmul_q8_1_t1_fast(sycl::queue & q, const uint8_t * w, int32_t n_in, int32_t n_out,
                                       const BlockQ8_1 * x_q8, float * y) {
    using Dec = typename FastDec<W>::Dec;
    if constexpr (std::is_void_v<Dec>) {
        gpu::launch_matmul_q8_1_t1<W>(q, w, n_in, n_out, reinterpret_cast<const gpu::BlockQ8_1 *>(x_q8), y);
        return;
    }
    if constexpr (W == GGMLType::Q8_0) {
        switch (n_in) {
            case 2048: launch_gemv_t1<Dec, 2048, 8, 128>(q, w, n_out, x_q8, y); return;  // TPR=2
            case 4096: launch_gemv_t1<Dec, 4096, 8, 128>(q, w, n_out, x_q8, y); return;  // TPR=4
            case 8192: launch_gemv_t1<Dec, 8192, 8, 256>(q, w, n_out, x_q8, y); return;  // TPR=8
            default: break;
        }
    } else if constexpr (W == GGMLType::Q6_K) {
        switch (n_in) {
            case 2048: launch_gemv_t1<Dec, 2048, 2, 128>(q, w, n_out, x_q8, y); return;  // RPT=1
            case 256:  launch_gemv_t1<Dec, 256, 1, 128>(q, w, n_out, x_q8, y); return;   // RPT=4
            default: break;
        }
    } else if constexpr (W == GGMLType::Q5_K) {
        switch (n_in) {
            case 2048: launch_gemv_t1<Dec, 2048, 2, 128>(q, w, n_out, x_q8, y); return;  // RPT=1
            case 4096: launch_gemv_t1<Dec, 4096, 2, 128>(q, w, n_out, x_q8, y); return;  // TPR=2
            default: break;
        }
    } else if constexpr (W == GGMLType::Q4_K) {
        switch (n_in) {
            case 512:  launch_gemv_t1<Dec, 512, 1, 128>(q, w, n_out, x_q8, y); return;   // RPT=2
            case 2048: launch_gemv_t1<Dec, 2048, 2, 128>(q, w, n_out, x_q8, y); return;  // RPT=1
            default: break;
        }
    } else if constexpr (W == GGMLType::IQ4_XS) {
        switch (n_in) {
            case 512:  launch_gemv_t1<Dec, 512, 1, 128>(q, w, n_out, x_q8, y); return;   // RPT=2
            case 2048: launch_gemv_t1<Dec, 2048, 2, 128>(q, w, n_out, x_q8, y); return;  // RPT=1
            default: break;
        }
    }
    gpu::launch_matmul_q8_1_t1<W>(q, w, n_in, n_out, reinterpret_cast<const gpu::BlockQ8_1 *>(x_q8), y);
}

} }   // namespace qwen4::gpu::fast
