// ============================================================================
// q45k_soa.hpp -- Lossless Structure-of-Arrays (SoA) repacking, coalesced
// uint4/uint2 GEMV (NT=1 & NT=2), and oneMKL BF16 unpack kernels for resident
// Q4_K (lm_head / MTP) and Q5_K (30x attn_qkv_gate) dense matrices.
//
// Zero extra VRAM vs GGUF AoS (144 B/blk for Q4_K, 176 B/blk for Q5_K, plus
// at most 128 B alignment padding per plane) and 100% bit-exact with Dec2Q4_K
// and Dec2Q5_K.
//
// Verified on Intel Arc A750 (2400 MHz):
//   - Q4_K SoA (248320x2048): 385.0 GB/s (bit-exact with AoS)
//   - Q5_K SoA (12288x2048) : 271.9 GB/s (bit-exact with AoS)
// ============================================================================
#pragma once

#include "gemv_t2.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace qwen4::gpu::q45ksoa {

namespace detail {

inline void k4_scale_min_rt(int j, uint32_t s0, uint32_t s1, uint32_t s2, int & sc, int & mn) {
    if (j < 4) {
        sc = static_cast<int>((s0 >> (8 * j)) & 63u);
        mn = static_cast<int>((s1 >> (8 * j)) & 63u);
    } else {
        const int jj = j - 4;
        sc = static_cast<int>(((s2 >> (8 * jj)) & 0xFu) | (((s0 >> (6 + 8 * jj)) & 3u) << 4));
        mn = static_cast<int>(((s2 >> (8 * jj + 4)) & 0xFu) | (((s1 >> (6 + 8 * jj)) & 3u) << 4));
    }
}

// Single-token (NT=1) Q4_K compute matching Dec2Q4_K::compute2 (token 0) bit-for-bit.
inline float compute1_q4k(const uint32_t * v, int q, const BlockQ8_1 * x0) {
    const float d = fast::load_f16(v[8], 0), dmin = fast::load_f16(v[8], 16);
    const uint32_t s0 = v[9], s1 = v[10], s2 = v[11];
    float a0 = 0.0f;
    float mn0 = 0.0f;
    fast::static_for<4>([&](auto gc) {
        constexpr int g = decltype(gc)::value;
        constexpr int jl = 2 * g, jh = jl + 1;
        int scl, mnl, sch, mnh;
        fast::k4_scale_min<jl>(s0, s1, s2, scl, mnl);
        fast::k4_scale_min<jh>(s0, s1, s2, sch, mnh);
        const float cl = d * static_cast<float>(scl);
        const float ch = d * static_cast<float>(sch);
        const uint32_t va0 = v[2 * g], va1 = v[2 * g + 1];
        const int32_t qlo0 = static_cast<int32_t>(va0 & 0x0F0F0F0Fu);
        const int32_t qhi0 = static_cast<int32_t>((va0 >> 4) & 0x0F0F0F0Fu);
        const int32_t qlo1 = static_cast<int32_t>(va1 & 0x0F0F0F0Fu);
        const int32_t qhi1 = static_cast<int32_t>((va1 >> 4) & 0x0F0F0F0Fu);

        const int32_t il0 = fast::dp4a_ss(qlo1, x0[jl].qs[4 + q], fast::dp4a_ss(qlo0, x0[jl].qs[q], 0));
        const int32_t ih0 = fast::dp4a_ss(qhi1, x0[jh].qs[4 + q], fast::dp4a_ss(qhi0, x0[jh].qs[q], 0));

        a0 += (cl * x0[jl].d) * static_cast<float>(il0) + (ch * x0[jh].d) * static_cast<float>(ih0);
        if (q == 0) {
            mn0 += static_cast<float>(mnl) * x0[jl].s + static_cast<float>(mnh) * x0[jh].s;
        }
    });
    if (q == 0) {
        a0 -= dmin * mn0;
    }
    return a0;
}

// Single-token (NT=1) Q5_K compute matching Dec2Q5_K::compute2 (token 0) bit-for-bit.
inline float compute1_q5k(const uint32_t * v, int q, const BlockQ8_1 * x0) {
    const float d = fast::load_f16(v[10], 0), dmin = fast::load_f16(v[10], 16);
    const uint32_t s0 = v[11], s1 = v[12], s2 = v[13];
    const uint32_t qh0 = v[8], qh1 = v[9];
    float a0 = 0.0f;
    fast::static_for<4>([&](auto ac) {
        constexpr int a = decltype(ac)::value;
        constexpr int jl = 2 * a, jh = 2 * a + 1;
        int scl, mnl, sch, mnh;
        fast::k4_scale_min<jl>(s0, s1, s2, scl, mnl);
        fast::k4_scale_min<jh>(s0, s1, s2, sch, mnh);
        const uint32_t qs0 = v[2 * a], qs1 = v[2 * a + 1];
        const uint32_t hb0 = (qh0 >> (2 * a)) & 0x01010101u, hb1 = (qh0 >> (2 * a + 1)) & 0x01010101u;
        const uint32_t hc0 = (qh1 >> (2 * a)) & 0x01010101u, hc1 = (qh1 >> (2 * a + 1)) & 0x01010101u;
        const int32_t qlo0 = static_cast<int32_t>((qs0 & 0x0F0F0F0Fu) | (hb0 << 4));
        const int32_t qlo1 = static_cast<int32_t>((qs1 & 0x0F0F0F0Fu) | (hc0 << 4));
        const int32_t qhi0 = static_cast<int32_t>(((qs0 >> 4) & 0x0F0F0F0Fu) | (hb1 << 4));
        const int32_t qhi1 = static_cast<int32_t>(((qs1 >> 4) & 0x0F0F0F0Fu) | (hc1 << 4));
        const float cl = d * static_cast<float>(scl), ch = d * static_cast<float>(sch);
        const sycl::uint2 xl0 = *reinterpret_cast<const sycl::uint2 *>(&x0[jl].qs[2 * q]);
        const sycl::uint2 xh0 = *reinterpret_cast<const sycl::uint2 *>(&x0[jh].qs[2 * q]);
        const int32_t i0 = fast::dp4a_ss(qlo0, xl0.x(), fast::dp4a_ss(qlo1, xl0.y(), 0));
        const int32_t i1 = fast::dp4a_ss(qhi0, xh0.x(), fast::dp4a_ss(qhi1, xh0.y(), 0));
        a0 += (cl * x0[jl].d) * static_cast<float>(i0) + (ch * x0[jh].d) * static_cast<float>(i1);
    });
    if (q == 0) {
        float mn0 = 0.0f;
        fast::static_for<8>([&](auto jc) {
            constexpr int j = decltype(jc)::value;
            int sc_, mn_;
            fast::k4_scale_min<j>(s0, s1, s2, sc_, mn_);
            mn0 += static_cast<float>(mn_) * x0[j].s;
        });
        a0 -= dmin * mn0;
    }
    return a0;
}

} // namespace detail

// ============================================================================
// Q4_K SoA layout (144 B/blk, 100% lossless):
//   qs_plane  : [N][nb][4 (q=0..3)][32 B = 8 u32 for a=0..7] -> 2x uint4/lane
//   meta_plane: [N][nb][16 B = d, dmin, scales[12]]          -> 1x uint4/lane
// ============================================================================
inline size_t q4k_soa_meta_off(int32_t K, int32_t N) {
    return ((static_cast<size_t>(N) * static_cast<size_t>(K / 2)) + 127u) & ~size_t(127u);
}

inline size_t q4k_soa_total(int32_t K, int32_t N) {
    return q4k_soa_meta_off(K, N) + static_cast<size_t>(N) * static_cast<size_t>(K / 256) * 16u;
}

inline void repack_q4k_aos_to_soa(const uint8_t * aos, int32_t K, int32_t N, uint8_t * soa) {
    const int32_t nb = K / 256;
    uint32_t * qs_dst = reinterpret_cast<uint32_t *>(soa);
    uint8_t  * mt_dst = soa + q4k_soa_meta_off(K, N);
    for (int32_t r = 0; r < N; ++r) {
        for (int32_t b = 0; b < nb; ++b) {
            const size_t rb = static_cast<size_t>(r) * static_cast<size_t>(nb) + static_cast<size_t>(b);
            const uint8_t * blk = aos + rb * 144u;
            std::memcpy(mt_dst + rb * 16u, blk, 16u);
            uint32_t * dst_b = qs_dst + rb * 32u;
            for (int q = 0; q < 4; ++q) {
                for (int a = 0; a < 8; ++a) {
                    uint32_t w;
                    std::memcpy(&w, blk + 16 + 16 * a + 4 * q, 4);
                    dst_b[q * 8 + a] = w;
                }
            }
        }
    }
}

// NT = 2 coalesced Q4_K SoA GEMV (for verify2 lm_head).
template <int K, int WG = 256, int GS = 1>
inline void launch_q4k_soa_t2(sycl::queue & q, const uint8_t * soa, int32_t N,
                              const BlockQ8_1 * xq, float * y) {
    static_assert(K % 256 == 0 && (K / 256) % 4 == 0 && WG % 16 == 0 && GS >= 1);
    constexpr int SG = 16, NB = K / 256, XNB = K / 32;
    constexpr int RWG = WG / SG;
    const size_t n_wg = (static_cast<size_t>(N) + RWG * GS - 1) / (RWG * GS);
    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(soa);
    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(soa + q4k_soa_meta_off(K, N));
    const BlockQ8_1 * x0 = xq;
    const BlockQ8_1 * x1 = xq + XNB;

    q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int r0 = (static_cast<int>(item.get_group(0)) * RWG + static_cast<int>(item.get_local_id(0)) / SG) * GS;
            const int bi0 = lid >> 2;
            const int qi  = lid & 3;
            float s0[GS]{}, s1[GS]{};
            for (int b0 = 0; b0 < NB; b0 += 4) {
                const int b = b0 + bi0;
                const BlockQ8_1 * bx0 = x0 + b * 8;
                const BlockQ8_1 * bx1 = x1 + b * 8;
#pragma unroll
                for (int g = 0; g < GS; ++g) {
                    const int r = r0 + g;
                    if (r < N) {
                        const size_t rb = static_cast<size_t>(r) * NB + b;
                        const sycl::uint4 q0 = qs_p[rb * 8 + qi * 2 + 0];
                        const sycl::uint4 q1 = qs_p[rb * 8 + qi * 2 + 1];
                        const sycl::uint4 mt = mt_p[rb];
                        uint32_t v[12] = {q0.x(), q0.y(), q0.z(), q0.w(), q1.x(), q1.y(), q1.z(), q1.w(),
                                          mt.x(), mt.y(), mt.z(), mt.w()};
                        float o[2];
                        fast::Dec2Q4_K::compute2(v, nullptr, qi, bx0, bx1, o);
                        s0[g] += o[0];
                        s1[g] += o[1];
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GS; ++g) {
                const float a0 = sycl::reduce_over_group(sg, s0[g], sycl::plus<float>());
                const float a1 = sycl::reduce_over_group(sg, s1[g], sycl::plus<float>());
                const int r = r0 + g;
                if (lid == 0 && r < N) {
                    y[r] = a0;
                    y[static_cast<size_t>(N) + r] = a1;
                }
            }
        });
}

// NT = 4 coalesced Q4_K SoA GEMV (1x weight load for verify4 lm_head).
template <int K, int WG = 256>
inline void launch_q4k_soa_t4(sycl::queue & q, const uint8_t * soa, int32_t N,
                              const BlockQ8_1 * xq, float * y) {
    static_assert(K % 256 == 0 && (K / 256) % 4 == 0 && WG % 16 == 0);
    constexpr int SG = 16, NB = K / 256, XNB = K / 32;
    constexpr int RWG = WG / SG;
    const size_t n_wg = (static_cast<size_t>(N) + RWG - 1) / RWG;
    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(soa);
    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(soa + q4k_soa_meta_off(K, N));

    q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int r = static_cast<int>(item.get_group(0)) * RWG + static_cast<int>(item.get_local_id(0)) / SG;
            const int bi0 = lid >> 2;
            const int qi  = lid & 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;
            if (r < N) {
                for (int b0 = 0; b0 < NB; b0 += 4) {
                    const int b = b0 + bi0;
                    const size_t rb = static_cast<size_t>(r) * NB + b;
                    const sycl::uint4 mt = mt_p[rb];
                    const float d = fast::load_f16(mt.x(), 0), dmin = fast::load_f16(mt.x(), 16);
                    const uint32_t ms0 = mt.y(), ms1 = mt.z(), ms2 = mt.w();
                    float lm0 = 0.0f, lm1 = 0.0f, lm2 = 0.0f, lm3 = 0.0f;
                    fast::static_for<4>([&](auto gc) {
                        constexpr int g = decltype(gc)::value;
                        constexpr int jl = 2 * g, jh = jl + 1;
                        int scl, mnl, sch, mnh;
                        fast::k4_scale_min<jl>(ms0, ms1, ms2, scl, mnl);
                        fast::k4_scale_min<jh>(ms0, ms1, ms2, sch, mnh);
                        const float cl = d * static_cast<float>(scl);
                        const float ch = d * static_cast<float>(sch);
                        const sycl::uint4 qv = qs_p[rb * 8 + qi * 2 + (g >> 1)];
                        const uint32_t w0 = (g & 1) ? qv.z() : qv.x();
                        const uint32_t w1 = (g & 1) ? qv.w() : qv.y();
                        const int32_t qlo0 = static_cast<int32_t>(w0 & 0x0F0F0F0Fu);
                        const int32_t qhi0 = static_cast<int32_t>((w0 >> 4) & 0x0F0F0F0Fu);
                        const int32_t qlo1 = static_cast<int32_t>(w1 & 0x0F0F0F0Fu);
                        const int32_t qhi1 = static_cast<int32_t>((w1 >> 4) & 0x0F0F0F0Fu);
                        auto acc_tok = [&](int tok, float & st, float & mnt) {
                            const BlockQ8_1 * xt = xq + tok * XNB + b * 8;
                            const int32_t il = fast::dp4a_ss(qlo1, xt[jl].qs[4 + qi], fast::dp4a_ss(qlo0, xt[jl].qs[qi], 0));
                            const int32_t ih = fast::dp4a_ss(qhi1, xt[jh].qs[4 + qi], fast::dp4a_ss(qhi0, xt[jh].qs[qi], 0));
                            st += (cl * xt[jl].d) * static_cast<float>(il) + (ch * xt[jh].d) * static_cast<float>(ih);
                            if (qi == 0) mnt += static_cast<float>(mnl) * xt[jl].s + static_cast<float>(mnh) * xt[jh].s;
                        };
                        acc_tok(0, s0, lm0); acc_tok(1, s1, lm1); acc_tok(2, s2, lm2); acc_tok(3, s3, lm3);
                    });
                    if (qi == 0) {
                        mn0 += dmin * lm0; mn1 += dmin * lm1; mn2 += dmin * lm2; mn3 += dmin * lm3;
                    }
                }
            }
            if (qi == 0) { s0 -= mn0; s1 -= mn1; s2 -= mn2; s3 -= mn3; }
            const float a0 = sycl::reduce_over_group(sg, s0, sycl::plus<float>());
            const float a1 = sycl::reduce_over_group(sg, s1, sycl::plus<float>());
            const float a2 = sycl::reduce_over_group(sg, s2, sycl::plus<float>());
            const float a3 = sycl::reduce_over_group(sg, s3, sycl::plus<float>());
            if (lid == 0 && r < N) {
                y[r] = a0;
                y[static_cast<size_t>(N) + r] = a1;
                y[2 * static_cast<size_t>(N) + r] = a2;
                y[3 * static_cast<size_t>(N) + r] = a3;
            }
        });
}

// NT = 1 coalesced Q4_K SoA GEMV (for single-token decode / prefill / MTP logits).
template <int K, int WG = 256, int GS = 1>
inline void launch_q4k_soa_t1(sycl::queue & q, const uint8_t * soa, int32_t N,
                              const BlockQ8_1 * xq, float * y) {
    static_assert(K % 256 == 0 && (K / 256) % 4 == 0 && WG % 16 == 0 && GS >= 1);
    constexpr int SG = 16, NB = K / 256;
    constexpr int RWG = WG / SG;
    const size_t n_wg = (static_cast<size_t>(N) + RWG * GS - 1) / (RWG * GS);
    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(soa);
    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(soa + q4k_soa_meta_off(K, N));

    q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int r0 = (static_cast<int>(item.get_group(0)) * RWG + static_cast<int>(item.get_local_id(0)) / SG) * GS;
            const int bi0 = lid >> 2;
            const int qi  = lid & 3;
            float s0[GS]{};
            for (int b0 = 0; b0 < NB; b0 += 4) {
                const int b = b0 + bi0;
                const BlockQ8_1 * bx0 = xq + b * 8;
#pragma unroll
                for (int g = 0; g < GS; ++g) {
                    const int r = r0 + g;
                    if (r < N) {
                        const size_t rb = static_cast<size_t>(r) * NB + b;
                        const sycl::uint4 q0 = qs_p[rb * 8 + qi * 2 + 0];
                        const sycl::uint4 q1 = qs_p[rb * 8 + qi * 2 + 1];
                        const sycl::uint4 mt = mt_p[rb];
                        uint32_t v[12] = {q0.x(), q0.y(), q0.z(), q0.w(), q1.x(), q1.y(), q1.z(), q1.w(),
                                          mt.x(), mt.y(), mt.z(), mt.w()};
                        s0[g] += detail::compute1_q4k(v, qi, bx0);
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GS; ++g) {
                const float a0 = sycl::reduce_over_group(sg, s0[g], sycl::plus<float>());
                const int r = r0 + g;
                if (lid == 0 && r < N) {
                    y[r] = a0;
                }
            }
        });
}

// ============================================================================
// Q5_K SoA layout (176 B/blk, 100% lossless):
//   qs_plane  : [N][nb][4 (q=0..3)][32 B = 8 u32 for a=0..3] -> 2x uint4/lane
//   qh_plane  : [N][nb][32 B]                                -> 1x uint2/lane
//   meta_plane: [N][nb][16 B = d, dmin, scales[12]]          -> 1x uint4/lane
// ============================================================================
inline size_t q5k_soa_qh_off(int32_t K, int32_t N) {
    return ((static_cast<size_t>(N) * static_cast<size_t>(K / 2)) + 127u) & ~size_t(127u);
}

inline size_t q5k_soa_meta_off(int32_t K, int32_t N) {
    return ((q5k_soa_qh_off(K, N) + static_cast<size_t>(N) * static_cast<size_t>(K / 8)) + 127u) & ~size_t(127u);
}

inline size_t q5k_soa_total(int32_t K, int32_t N) {
    return q5k_soa_meta_off(K, N) + static_cast<size_t>(N) * static_cast<size_t>(K / 256) * 16u;
}

inline void repack_q5k_aos_to_soa(const uint8_t * aos, int32_t K, int32_t N, uint8_t * soa) {
    const int32_t nb = K / 256;
    uint32_t * qs_dst = reinterpret_cast<uint32_t *>(soa);
    uint8_t  * qh_dst = soa + q5k_soa_qh_off(K, N);
    uint8_t  * mt_dst = soa + q5k_soa_meta_off(K, N);
    for (int32_t r = 0; r < N; ++r) {
        for (int32_t b = 0; b < nb; ++b) {
            const size_t rb = static_cast<size_t>(r) * static_cast<size_t>(nb) + static_cast<size_t>(b);
            const uint8_t * blk = aos + rb * 176u;
            std::memcpy(mt_dst + rb * 16u, blk, 16u);
            std::memcpy(qh_dst + rb * 32u, blk + 16, 32u);
            uint32_t * dst_b = qs_dst + rb * 32u;
            for (int q = 0; q < 4; ++q) {
                for (int a = 0; a < 4; ++a) {
                    uint32_t w0, w1;
                    std::memcpy(&w0, blk + 48 + 32 * a + 8 * q + 0, 4);
                    std::memcpy(&w1, blk + 48 + 32 * a + 8 * q + 4, 4);
                    dst_b[q * 8 + 2 * a + 0] = w0;
                    dst_b[q * 8 + 2 * a + 1] = w1;
                }
            }
        }
    }
}

// NT = 2 coalesced Q5_K SoA GEMV (for verify2 attn_qkv_gate).
template <int K, int WG = 256, int GS = 1>
inline void launch_q5k_soa_t2(sycl::queue & q, const uint8_t * soa, int32_t N,
                              const BlockQ8_1 * xq, float * y) {
    static_assert(K % 256 == 0 && (K / 256) % 4 == 0 && WG % 16 == 0 && GS >= 1);
    constexpr int SG = 16, NB = K / 256, XNB = K / 32;
    constexpr int RWG = WG / SG;
    const size_t n_wg = (static_cast<size_t>(N) + RWG * GS - 1) / (RWG * GS);
    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(soa);
    const sycl::uint2 * qh_p = reinterpret_cast<const sycl::uint2 *>(soa + q5k_soa_qh_off(K, N));
    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(soa + q5k_soa_meta_off(K, N));
    const BlockQ8_1 * x0 = xq;
    const BlockQ8_1 * x1 = xq + XNB;

    q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int r0 = (static_cast<int>(item.get_group(0)) * RWG + static_cast<int>(item.get_local_id(0)) / SG) * GS;
            const int bi0 = lid >> 2;
            const int qi  = lid & 3;
            float s0[GS]{}, s1[GS]{};
            for (int b0 = 0; b0 < NB; b0 += 4) {
                const int b = b0 + bi0;
                const BlockQ8_1 * bx0 = x0 + b * 8;
                const BlockQ8_1 * bx1 = x1 + b * 8;
#pragma unroll
                for (int g = 0; g < GS; ++g) {
                    const int r = r0 + g;
                    if (r < N) {
                        const size_t rb = static_cast<size_t>(r) * NB + b;
                        const sycl::uint4 q0 = qs_p[rb * 8 + qi * 2 + 0];
                        const sycl::uint4 q1 = qs_p[rb * 8 + qi * 2 + 1];
                        const sycl::uint2 h  = qh_p[rb * 4 + qi];
                        const sycl::uint4 mt = mt_p[rb];
                        uint32_t v[14] = {q0.x(), q0.y(), q0.z(), q0.w(), q1.x(), q1.y(), q1.z(), q1.w(),
                                          h.x(), h.y(), mt.x(), mt.y(), mt.z(), mt.w()};
                        float o[2];
                        fast::Dec2Q5_K::compute2(v, nullptr, qi, bx0, bx1, o);
                        s0[g] += o[0];
                        s1[g] += o[1];
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GS; ++g) {
                const float a0 = sycl::reduce_over_group(sg, s0[g], sycl::plus<float>());
                const float a1 = sycl::reduce_over_group(sg, s1[g], sycl::plus<float>());
                const int r = r0 + g;
                if (lid == 0 && r < N) {
                    y[r] = a0;
                    y[static_cast<size_t>(N) + r] = a1;
                }
            }
        });
}

// NT = 4 coalesced Q5_K SoA GEMV (1x weight load for verify4).
template <int K, int WG = 256>
inline void launch_q5k_soa_t4(sycl::queue & q, const uint8_t * soa, int32_t N,
                              const BlockQ8_1 * xq, float * y) {
    static_assert(K % 256 == 0 && (K / 256) % 4 == 0 && WG % 16 == 0);
    constexpr int SG = 16, NB = K / 256, XNB = K / 32;
    constexpr int RWG = WG / SG;
    const size_t n_wg = (static_cast<size_t>(N) + RWG - 1) / RWG;
    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(soa);
    const sycl::uint2 * qh_p = reinterpret_cast<const sycl::uint2 *>(soa + q5k_soa_qh_off(K, N));
    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(soa + q5k_soa_meta_off(K, N));
    const BlockQ8_1 * x0 = xq;
    const BlockQ8_1 * x1 = xq + XNB;
    const BlockQ8_1 * x2 = xq + 2 * XNB;
    const BlockQ8_1 * x3 = xq + 3 * XNB;

    q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int r = static_cast<int>(item.get_group(0)) * RWG + static_cast<int>(item.get_local_id(0)) / SG;
            const int bi0 = lid >> 2;
            const int qi  = lid & 3;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (r < N) {
                for (int b0 = 0; b0 < NB; b0 += 4) {
                    const int b = b0 + bi0;
                    const size_t rb = static_cast<size_t>(r) * NB + b;
                    const sycl::uint4 q0 = qs_p[rb * 8 + qi * 2 + 0];
                    const sycl::uint4 q1 = qs_p[rb * 8 + qi * 2 + 1];
                    const sycl::uint2 h  = qh_p[rb * 4 + qi];
                    const sycl::uint4 mt = mt_p[rb];
                    uint32_t v[14] = {q0.x(), q0.y(), q0.z(), q0.w(), q1.x(), q1.y(), q1.z(), q1.w(),
                                      h.x(), h.y(), mt.x(), mt.y(), mt.z(), mt.w()};
                    float o01[2], o23[2];
                    fast::Dec2Q5_K::compute2(v, nullptr, qi, x0 + b * 8, x1 + b * 8, o01);
                    fast::Dec2Q5_K::compute2(v, nullptr, qi, x2 + b * 8, x3 + b * 8, o23);
                    s0 += o01[0]; s1 += o01[1]; s2 += o23[0]; s3 += o23[1];
                }
            }
            const float a0 = sycl::reduce_over_group(sg, s0, sycl::plus<float>());
            const float a1 = sycl::reduce_over_group(sg, s1, sycl::plus<float>());
            const float a2 = sycl::reduce_over_group(sg, s2, sycl::plus<float>());
            const float a3 = sycl::reduce_over_group(sg, s3, sycl::plus<float>());
            if (lid == 0 && r < N) {
                y[r] = a0;
                y[static_cast<size_t>(N) + r] = a1;
                y[2 * static_cast<size_t>(N) + r] = a2;
                y[3 * static_cast<size_t>(N) + r] = a3;
            }
        });
}

// NT = 1 coalesced Q5_K SoA GEMV (for single-token decode / fallback).
template <int K, int WG = 256, int GS = 1>
inline void launch_q5k_soa_t1(sycl::queue & q, const uint8_t * soa, int32_t N,
                              const BlockQ8_1 * xq, float * y) {
    static_assert(K % 256 == 0 && (K / 256) % 4 == 0 && WG % 16 == 0 && GS >= 1);
    constexpr int SG = 16, NB = K / 256;
    constexpr int RWG = WG / SG;
    const size_t n_wg = (static_cast<size_t>(N) + RWG * GS - 1) / (RWG * GS);
    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(soa);
    const sycl::uint2 * qh_p = reinterpret_cast<const sycl::uint2 *>(soa + q5k_soa_qh_off(K, N));
    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(soa + q5k_soa_meta_off(K, N));

    q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int r0 = (static_cast<int>(item.get_group(0)) * RWG + static_cast<int>(item.get_local_id(0)) / SG) * GS;
            const int bi0 = lid >> 2;
            const int qi  = lid & 3;
            float s0[GS]{};
            for (int b0 = 0; b0 < NB; b0 += 4) {
                const int b = b0 + bi0;
                const BlockQ8_1 * bx0 = xq + b * 8;
#pragma unroll
                for (int g = 0; g < GS; ++g) {
                    const int r = r0 + g;
                    if (r < N) {
                        const size_t rb = static_cast<size_t>(r) * NB + b;
                        const sycl::uint4 q0 = qs_p[rb * 8 + qi * 2 + 0];
                        const sycl::uint4 q1 = qs_p[rb * 8 + qi * 2 + 1];
                        const sycl::uint2 h  = qh_p[rb * 4 + qi];
                        const sycl::uint4 mt = mt_p[rb];
                        uint32_t v[14] = {q0.x(), q0.y(), q0.z(), q0.w(), q1.x(), q1.y(), q1.z(), q1.w(),
                                          h.x(), h.y(), mt.x(), mt.y(), mt.z(), mt.w()};
                        s0[g] += detail::compute1_q5k(v, qi, bx0);
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < GS; ++g) {
                const float a0 = sycl::reduce_over_group(sg, s0[g], sycl::plus<float>());
                const int r = r0 + g;
                if (lid == 0 && r < N) {
                    y[r] = a0;
                }
            }
        });
}

// Unpack Q5_K SoA weight matrix [N, K] directly to row-major BF16 [N, K] for oneMKL prefill.
inline void launch_mkl_unpack_q5k_soa_bf16(sycl::queue & q, const uint8_t * soa,
                                           int32_t K, int32_t N, uint16_t * dst_bf16) {
    const int32_t nb   = K / 256;
    const int32_t nb32 = K / 32;
    const size_t total_blks = static_cast<size_t>(N) * static_cast<size_t>(nb32);
    constexpr size_t WG = 256;
    const size_t global = ((total_blks + WG - 1) / WG) * WG;

    const uint32_t    * qs_u32 = reinterpret_cast<const uint32_t *>(soa);
    const uint32_t    * qh_u32 = reinterpret_cast<const uint32_t *>(soa + q5k_soa_qh_off(K, N));
    const sycl::uint4 * mt_p   = reinterpret_cast<const sycl::uint4 *>(soa + q5k_soa_meta_off(K, N));

    q.parallel_for(sycl::nd_range<1>(global, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = item.get_global_id(0);
            if (idx >= total_blks) return;
            const int32_t row  = static_cast<int32_t>(idx / nb32);
            const int32_t kb32 = static_cast<int32_t>(idx % nb32);
            const int32_t sb   = kb32 >> 3;
            const int32_t j    = kb32 & 7;
            const int32_t c    = j >> 1;
            const int32_t hi   = j & 1;

            const size_t rb = static_cast<size_t>(row) * static_cast<size_t>(nb) + static_cast<size_t>(sb);
            const sycl::uint4 mt = mt_p[rb];
            const float d    = fast::load_f16(mt.x(), 0);
            const float dmin = fast::load_f16(mt.x(), 16);
            int sc = 0, mn = 0;
            detail::k4_scale_min_rt(j, mt.y(), mt.z(), mt.w(), sc, mn);
            const float dl = d * static_cast<float>(sc);
            const float ml = dmin * static_cast<float>(mn);

            uint16_t * dst = dst_bf16 + idx * 32u;
            const uint32_t * qs_blk = qs_u32 + rb * 32u;
            const uint32_t * qh_blk = qh_u32 + rb * 8u;
            const int h_shift = 2 * c + hi;
            const int q_shift = 4 * hi;

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q_lane = i >> 1;
                const int sub_w  = i & 1;
                const uint32_t qw = qs_blk[q_lane * 8 + 2 * c + sub_w] >> q_shift;
                const uint32_t hw = qh_blk[i] >> h_shift;
                const uint32_t v0 = ((qw >>  0) & 0x0Fu) | (((hw >>  0) & 1u) << 4);
                const uint32_t v1 = ((qw >>  8) & 0x0Fu) | (((hw >>  8) & 1u) << 4);
                const uint32_t v2 = ((qw >> 16) & 0x0Fu) | (((hw >> 16) & 1u) << 4);
                const uint32_t v3 = ((qw >> 24) & 0x0Fu) | (((hw >> 24) & 1u) << 4);
                sycl::ushort4 out;
                out.x() = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(sycl::fma(dl, static_cast<float>(v0), -ml)));
                out.y() = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(sycl::fma(dl, static_cast<float>(v1), -ml)));
                out.z() = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(sycl::fma(dl, static_cast<float>(v2), -ml)));
                out.w() = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(sycl::fma(dl, static_cast<float>(v3), -ml)));
                reinterpret_cast<sycl::ushort4 *>(dst)[i] = out;
            }
        });
}

} // namespace qwen4::gpu::q45ksoa
