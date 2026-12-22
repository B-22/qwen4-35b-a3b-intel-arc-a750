// ============================================================================
// q6k_soa.hpp -- Lossless Structure-of-Arrays (SoA) repacking and coalesced
// uint2/uint4 GEMV (NT=1 & NT=2) for resident Q6_K dense matrices
// (lm_head [248320x2048] and 80x hc_up [8192x256]).
//
// GGUF Q6_K AoS is 210 B/block ([128B ql][64B qh][16B scales][2B f16 d]);
// device-padded AoS is 212 B/block, which breaks 8B/16B alignment on every odd
// block and forces 17 scalar 4B loads per block in Dec2Q6_K.
//
// Repacking once on GPU load into 4 contiguous 64B-aligned planes:
//   [ql_plane: n_out * (n_in/256) * 128 B]  (16B aligned uint4/uint2)
//   [qh_plane: n_out * (n_in/256) *  64 B]  (16B aligned uint4/uint2)
//   [sc_plane: n_out * (n_in/256) *  16 B]  (16B aligned uint4)
//   [d_plane : n_out * (n_in/256) *   2 B]  (f16 scales)
// is 100% bit-lossless with Dec2Q6_K, SAVES ~3.97 MB on lm_head + ~1.31 MB on
// 80x hc_up (total ~5.28 MB freed for MoE cache), and cuts 17 scalar loads to
// 7 coalesced vector loads + 1 f16 load.
//
// Disable at runtime via QWEN4_NO_Q6K_SOA=1 (lm_head) / QWEN4_NO_HC_Q6K_SOA=1 (hc_up).
// ============================================================================
#pragma once

#include "gemv_t2.hpp"

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace qwen4::gpu::q6ksoa {

inline constexpr size_t align64(size_t v) { return (v + 63u) & ~size_t(63u); }

inline size_t ql_bytes(int32_t n_in, int32_t n_out) {
    return static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 256) * 128u;
}
inline size_t qh_offset(int32_t n_in, int32_t n_out) {
    return align64(ql_bytes(n_in, n_out));
}
inline size_t sc_offset(int32_t n_in, int32_t n_out) {
    return align64(qh_offset(n_in, n_out) + static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 256) * 64u);
}
inline size_t d_offset(int32_t n_in, int32_t n_out) {
    return align64(sc_offset(n_in, n_out) + static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 256) * 16u);
}
inline size_t total_bytes(int32_t n_in, int32_t n_out) {
    return d_offset(n_in, n_out) + static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 256) * 2u;
}

// Host repack from raw GGUF Q6_K AoS (210 B/block) into 4-plane SoA.
inline void repack_q6k_aos_to_soa(const uint8_t * src_aos, int32_t n_in, int32_t n_out, uint8_t * dst_soa) {
    const size_t n_blks = static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 256);
    uint8_t * ql_p = dst_soa;
    uint8_t * qh_p = dst_soa + qh_offset(n_in, n_out);
    uint8_t * sc_p = dst_soa + sc_offset(n_in, n_out);
    uint8_t * d_p  = dst_soa + d_offset(n_in, n_out);
    for (size_t bi = 0; bi < n_blks; ++bi) {
        const uint8_t * s = src_aos + bi * 210u;
        std::memcpy(ql_p + bi * 128u, s, 128u);
        std::memcpy(qh_p + bi * 64u,  s + 128u, 64u);
        std::memcpy(sc_p + bi * 16u,  s + 192u, 16u);
        std::memcpy(d_p  + bi * 2u,   s + 208u, 2u);
    }
}

// Coalesced Q6_K SoA GEMV for NT=1 and NT=2 (bit-exact with Dec2Q6_K arithmetic).
template <int K, int NT, int GS = 1, int WG = 256>
inline void launch_q6k_soa_gemv(
        sycl::queue & q,
        const uint8_t * w_soa,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        float * y) {
    static_assert((NT == 1 || NT == 2) && (K % 256 == 0) && (WG % 16 == 0));
    constexpr int SG  = 16;
    constexpr int NB  = K / 256;
    constexpr int RWG = WG / (GS * SG);
    static_assert(RWG >= 1);

    const uint8_t * ql_p    = w_soa;
    const uint8_t * qh_p    = w_soa + qh_offset(K, n_out);
    const uint8_t * sc_p    = w_soa + sc_offset(K, n_out);
    const sycl::half * d_p  = reinterpret_cast<const sycl::half *>(w_soa + d_offset(K, n_out));
    const BlockQ8_1 * x0    = x_q8;
    const BlockQ8_1 * x1    = x_q8 + (K / 32);
    const size_t n_wg       = (static_cast<size_t>(n_out) + RWG - 1) / RWG;

    q.parallel_for(
        sycl::nd_range<1>(n_wg * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int lz       = static_cast<int>(item.get_local_id(0));
            const int lid      = lz & 15;
            const int sg_in_wg = lz >> 4;
            const int row      = static_cast<int>(item.get_group(0)) * RWG + sg_in_wg / GS;
            const int gs_id    = sg_in_wg % GS;
            if (row >= n_out) return;

            const int ql_lane = lid & 3; // 0..3 -> 8-byte lane inside 32-byte slice (matches Dec2Q6_K q)
            const int b_start = (lid >> 2) + gs_id * 4;
            const int b_step  = GS * 4;
            const int qh_off_lane = 16 * (ql_lane >> 1) + 8 * (ql_lane & 1);

            float a0 = 0.0f, a1 = 0.0f;
            for (int b = b_start; b < NB; b += b_step) {
                const size_t bi = static_cast<size_t>(row) * NB + b;
                // 4x uint2 from ql_plane (identical dword layout to Dec2Q6_K v[0..7])
                const uint8_t * qlb = ql_p + bi * 128u + ql_lane * 8;
                const sycl::uint2 ql01 = *reinterpret_cast<const sycl::uint2 *>(qlb + 0);
                const sycl::uint2 ql23 = *reinterpret_cast<const sycl::uint2 *>(qlb + 32);
                const sycl::uint2 ql45 = *reinterpret_cast<const sycl::uint2 *>(qlb + 64);
                const sycl::uint2 ql67 = *reinterpret_cast<const sycl::uint2 *>(qlb + 96);
                const uint32_t v_ql[8] = {ql01.x(), ql01.y(), ql23.x(), ql23.y(), ql45.x(), ql45.y(), ql67.x(), ql67.y()};

                // 2x uint2 from qh_plane (identical dword layout to Dec2Q6_K v[8..11])
                const uint8_t * qhb = qh_p + bi * 64u + qh_off_lane;
                const sycl::uint2 qh01 = *reinterpret_cast<const sycl::uint2 *>(qhb);
                const sycl::uint2 qh23 = *reinterpret_cast<const sycl::uint2 *>(qhb + 32);
                const uint32_t v_qh[4] = {qh01.x(), qh01.y(), qh23.x(), qh23.y()};

                // 1x uint4 from sc_plane + 1x f16 from d_plane
                const sycl::uint4 scv = *reinterpret_cast<const sycl::uint4 *>(sc_p + bi * 16u);
                const uint32_t v_sc[4] = {scv.x(), scv.y(), scv.z(), scv.w()};
                const float d = static_cast<float>(d_p[bi]);

                const BlockQ8_1 * xb0 = x0 + b * 8;
                const BlockQ8_1 * xb1 = x1 + b * 8;

                fast::static_for<4>([&](auto ac) {
                    constexpr int a = decltype(ac)::value;
                    constexpr int h = a & 1;
                    const uint32_t ql0 = v_ql[2 * a], ql1 = v_ql[2 * a + 1];
                    const uint32_t qh0 = v_qh[2 * (a >> 1)], qh1 = v_qh[1 + 2 * (a >> 1)];
                    const uint32_t mlo = h ? 0x0C0C0C0Cu : 0x03030303u;
                    const int32_t vlo0 = fast::byte_sub_4((ql0 & 0x0F0F0F0Fu) | ((qh0 & mlo) << (h ? 2 : 4)), 0x20202020u);
                    const int32_t vlo1 = fast::byte_sub_4((ql1 & 0x0F0F0F0Fu) | ((qh1 & mlo) << (h ? 2 : 4)), 0x20202020u);
                    const int32_t vhi0 = fast::byte_sub_4(((ql0 >> 4) & 0x0F0F0F0Fu) | ((qh0 >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
                    const int32_t vhi1 = fast::byte_sub_4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh1 >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
                    constexpr int jlo = 4 * (a >> 1) + h, jhi = jlo + 2;
                    const int j = 2 * a + (ql_lane >> 1);
                    const int slo = (j & 4) ? j + 4 : j, shi = slo + 4;
                    const float sclo = d * static_cast<float>(fast::sc_i8(v_sc[slo >> 2], slo & 3));
                    const float schi = d * static_cast<float>(fast::sc_i8(v_sc[shi >> 2], shi & 3));
                    const sycl::uint2 xl0 = *reinterpret_cast<const sycl::uint2 *>(&xb0[jlo].qs[2 * ql_lane]);
                    const sycl::uint2 xh0 = *reinterpret_cast<const sycl::uint2 *>(&xb0[jhi].qs[2 * ql_lane]);
                    const int32_t i0 = fast::dp4a_ss(vlo0, xl0.x(), fast::dp4a_ss(vlo1, xl0.y(), 0));
                    const int32_t i1 = fast::dp4a_ss(vhi0, xh0.x(), fast::dp4a_ss(vhi1, xh0.y(), 0));
                    a0 += (sclo * xb0[jlo].d) * static_cast<float>(i0) + (schi * xb0[jhi].d) * static_cast<float>(i1);
                    if constexpr (NT == 2) {
                        const sycl::uint2 xl1 = *reinterpret_cast<const sycl::uint2 *>(&xb1[jlo].qs[2 * ql_lane]);
                        const sycl::uint2 xh1 = *reinterpret_cast<const sycl::uint2 *>(&xb1[jhi].qs[2 * ql_lane]);
                        const int32_t j0 = fast::dp4a_ss(vlo0, xl1.x(), fast::dp4a_ss(vlo1, xl1.y(), 0));
                        const int32_t j1 = fast::dp4a_ss(vhi0, xh1.x(), fast::dp4a_ss(vhi1, xh1.y(), 0));
                        a1 += (sclo * xb1[jlo].d) * static_cast<float>(j0) + (schi * xb1[jhi].d) * static_cast<float>(j1);
                    }
                });
            }
            a0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
            if constexpr (NT == 2) a1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
            if (lid == 0) {
                if constexpr (GS == 1) {
                    y[row] = a0;
                    if constexpr (NT == 2) y[n_out + row] = a1;
                } else {
                    // GS > 1 not used for lm_head (GS=1 measured fastest: 409.4 GB/s)
                    sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device> ref0(y[row]);
                    ref0.fetch_add(a0);
                    if constexpr (NT == 2) {
                        sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device> ref1(y[n_out + row]);
                        ref1.fetch_add(a1);
                    }
                }
            }
        });
}


template <int K, int WG = 256>
inline void launch_q6k_soa_t4(sycl::queue & q, const uint8_t * w_soa, int32_t n_out,
                              const BlockQ8_1 * x_q8, float * y) {
    static_assert((K % 256 == 0) && (WG % 16 == 0));
    constexpr int SG = 16, NB = K / 256, XNB = K / 32, RWG = WG / SG;
    const uint8_t * ql_p = w_soa;
    const uint8_t * qh_p = w_soa + qh_offset(K, n_out);
    const uint8_t * sc_p = w_soa + sc_offset(K, n_out);
    const sycl::half * d_p = reinterpret_cast<const sycl::half *>(w_soa + d_offset(K, n_out));
    const size_t n_wg = (static_cast<size_t>(n_out) + RWG - 1) / RWG;
    q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int row = static_cast<int>(item.get_group(0)) * RWG + static_cast<int>(item.get_local_id(0)) / SG;
            if (row >= n_out) return;
            const int ql_lane = lid & 3;
            const int qh_off_lane = 16 * (ql_lane >> 1) + 8 * (ql_lane & 1);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int b = (lid >> 2); b < NB; b += 4) {
                const size_t bi = static_cast<size_t>(row) * NB + b;
                const uint8_t * qlb = ql_p + bi * 128u + ql_lane * 8;
                const sycl::uint2 ql01 = *reinterpret_cast<const sycl::uint2 *>(qlb + 0);
                const sycl::uint2 ql23 = *reinterpret_cast<const sycl::uint2 *>(qlb + 32);
                const sycl::uint2 ql45 = *reinterpret_cast<const sycl::uint2 *>(qlb + 64);
                const sycl::uint2 ql67 = *reinterpret_cast<const sycl::uint2 *>(qlb + 96);
                const uint32_t v_ql[8] = {ql01.x(), ql01.y(), ql23.x(), ql23.y(), ql45.x(), ql45.y(), ql67.x(), ql67.y()};
                const uint8_t * qhb = qh_p + bi * 64u + qh_off_lane;
                const sycl::uint2 qh01 = *reinterpret_cast<const sycl::uint2 *>(qhb);
                const sycl::uint2 qh23 = *reinterpret_cast<const sycl::uint2 *>(qhb + 32);
                const uint32_t v_qh[4] = {qh01.x(), qh01.y(), qh23.x(), qh23.y()};
                const sycl::uint4 scv = *reinterpret_cast<const sycl::uint4 *>(sc_p + bi * 16u);
                const uint32_t v_sc[4] = {scv.x(), scv.y(), scv.z(), scv.w()};
                const float d = static_cast<float>(d_p[bi]);
                fast::static_for<4>([&](auto ac) {
                    constexpr int a = decltype(ac)::value;
                    constexpr int h = a & 1;
                    const uint32_t ql0 = v_ql[2 * a], ql1 = v_ql[2 * a + 1];
                    const uint32_t qh0 = v_qh[2 * (a >> 1)], qh1 = v_qh[1 + 2 * (a >> 1)];
                    const uint32_t mlo = h ? 0x0C0C0C0Cu : 0x03030303u;
                    const int32_t vlo0 = fast::byte_sub_4((ql0 & 0x0F0F0F0Fu) | ((qh0 & mlo) << (h ? 2 : 4)), 0x20202020u);
                    const int32_t vlo1 = fast::byte_sub_4((ql1 & 0x0F0F0F0Fu) | ((qh1 & mlo) << (h ? 2 : 4)), 0x20202020u);
                    const int32_t vhi0 = fast::byte_sub_4(((ql0 >> 4) & 0x0F0F0F0Fu) | ((qh0 >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
                    const int32_t vhi1 = fast::byte_sub_4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh1 >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
                    constexpr int jlo = 4 * (a >> 1) + h, jhi = jlo + 2;
                    const int j = 2 * a + (ql_lane >> 1);
                    const int slo = (j & 4) ? j + 4 : j, shi = slo + 4;
                    const float sclo = d * static_cast<float>(fast::sc_i8(v_sc[slo >> 2], slo & 3));
                    const float schi = d * static_cast<float>(fast::sc_i8(v_sc[shi >> 2], shi & 3));
                    auto dot_tok = [&](int tok, float & acc) {
                        const BlockQ8_1 * xb = x_q8 + tok * XNB + b * 8;
                        const sycl::uint2 xl = *reinterpret_cast<const sycl::uint2 *>(&xb[jlo].qs[2 * ql_lane]);
                        const sycl::uint2 xh = *reinterpret_cast<const sycl::uint2 *>(&xb[jhi].qs[2 * ql_lane]);
                        const int32_t i0 = fast::dp4a_ss(vlo0, xl.x(), fast::dp4a_ss(vlo1, xl.y(), 0));
                        const int32_t i1 = fast::dp4a_ss(vhi0, xh.x(), fast::dp4a_ss(vhi1, xh.y(), 0));
                        acc += (sclo * xb[jlo].d) * static_cast<float>(i0) + (schi * xb[jhi].d) * static_cast<float>(i1);
                    };
                    dot_tok(0, a0); dot_tok(1, a1); dot_tok(2, a2); dot_tok(3, a3);
                });
            }
            a0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
            a1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
            a2 = sycl::reduce_over_group(sg, a2, sycl::plus<float>());
            a3 = sycl::reduce_over_group(sg, a3, sycl::plus<float>());
            if (lid == 0) {
                y[row] = a0;
                y[static_cast<size_t>(n_out) + row] = a1;
                y[2 * static_cast<size_t>(n_out) + row] = a2;
                y[3 * static_cast<size_t>(n_out) + row] = a3;
            }
        });
}

// Decode a 32-weight sub-block `kb32` of row `row` from 4-plane Q6_K SoA layout.
template <typename OutT = sycl::half>
inline void decode_q6k_soa_sub32(
        const uint8_t * w_soa,
        int32_t n_in,
        int32_t n_out,
        int32_t row,
        int32_t kb32,
        OutT (&w)[32]) {
    const int32_t sb = kb32 >> 3;
    const int j  = kb32 & 7;
    const int nh = j >> 2;
    const int r  = j & 3;
    const size_t bi = static_cast<size_t>(row) * static_cast<size_t>(n_in / 256) + static_cast<size_t>(sb);
    const uint8_t * ql = w_soa + bi * 128u + nh * 64 + (r & 1) * 32;
    const uint8_t * qh = w_soa + qh_offset(n_in, n_out) + bi * 64u + nh * 32;
    const uint8_t * sc = w_soa + sc_offset(n_in, n_out) + bi * 16u + nh * 8;
    const float d = static_cast<float>(reinterpret_cast<const sycl::half *>(w_soa + d_offset(n_in, n_out))[bi]);
    const float sc0 = d * static_cast<float>(static_cast<int8_t>(sc[0 + 2 * r]));
    const float sc1 = d * static_cast<float>(static_cast<int8_t>(sc[1 + 2 * r]));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t lq = *reinterpret_cast<const uint32_t *>(ql + i * 4) >> (4 * (r >> 1));
        const uint32_t hq = *reinterpret_cast<const uint32_t *>(qh + i * 4) >> (2 * r);
        const float s = (i < 4) ? sc0 : sc1;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int v = static_cast<int>(((lq >> (8 * b)) & 0x0Fu) | (((hq >> (8 * b)) & 3u) << 4)) - 32;
            w[i * 4 + b] = static_cast<OutT>(s * static_cast<float>(v));
        }
    }
}

// 4-lane exact-FP32 dot product for one Q6_K SoA block (K=256), shared by NT=1 and NT=2 hc_up.
template <int NT>
inline void q6k_soa_row_dot_4lane_hc(
        const uint8_t * ql_p,
        const uint8_t * qh_p,
        const uint8_t * sc_p,
        const sycl::half * d_p,
        size_t row,
        int q_lane,
        const float * x0,
        const float * x1,
        float & out0,
        float & out1) {
    const uint8_t * qlb = ql_p + row * 128u + q_lane * 8;
    const sycl::uint2 ql01 = *reinterpret_cast<const sycl::uint2 *>(qlb + 0);
    const sycl::uint2 ql23 = *reinterpret_cast<const sycl::uint2 *>(qlb + 32);
    const sycl::uint2 ql45 = *reinterpret_cast<const sycl::uint2 *>(qlb + 64);
    const sycl::uint2 ql67 = *reinterpret_cast<const sycl::uint2 *>(qlb + 96);
    const uint32_t v_ql[8] = {ql01.x(), ql01.y(), ql23.x(), ql23.y(), ql45.x(), ql45.y(), ql67.x(), ql67.y()};

    const int qh_off_lane = 16 * (q_lane >> 1) + 8 * (q_lane & 1);
    const uint8_t * qhb = qh_p + row * 64u + qh_off_lane;
    const sycl::uint2 qh01 = *reinterpret_cast<const sycl::uint2 *>(qhb);
    const sycl::uint2 qh23 = *reinterpret_cast<const sycl::uint2 *>(qhb + 32);
    const uint32_t v_qh[4] = {qh01.x(), qh01.y(), qh23.x(), qh23.y()};

    const sycl::uint4 scv = *reinterpret_cast<const sycl::uint4 *>(sc_p + row * 16u);
    const uint32_t v_sc[4] = {scv.x(), scv.y(), scv.z(), scv.w()};
    const float d = static_cast<float>(d_p[row]);

    auto dot4 = [](int32_t qw, sycl::float4 xv) -> float {
        return sycl::fma(static_cast<float>(static_cast<int8_t>(qw & 0xff)), xv.x(),
               sycl::fma(static_cast<float>(static_cast<int8_t>((qw >> 8) & 0xff)), xv.y(),
               sycl::fma(static_cast<float>(static_cast<int8_t>((qw >> 16) & 0xff)), xv.z(),
                         static_cast<float>(static_cast<int8_t>((qw >> 24) & 0xff)) * xv.w())));
    };

    float a0 = 0.0f, a1 = 0.0f;
    fast::static_for<4>([&](auto ac) {
        constexpr int a = decltype(ac)::value;
        constexpr int h = a & 1;
        const uint32_t ql0 = v_ql[2 * a], ql1 = v_ql[2 * a + 1];
        const uint32_t qh0 = v_qh[2 * (a >> 1)], qh1 = v_qh[1 + 2 * (a >> 1)];
        const uint32_t mlo = h ? 0x0C0C0C0Cu : 0x03030303u;
        const int32_t vlo0 = fast::byte_sub_4((ql0 & 0x0F0F0F0Fu) | ((qh0 & mlo) << (h ? 2 : 4)), 0x20202020u);
        const int32_t vlo1 = fast::byte_sub_4((ql1 & 0x0F0F0F0Fu) | ((qh1 & mlo) << (h ? 2 : 4)), 0x20202020u);
        const int32_t vhi0 = fast::byte_sub_4(((ql0 >> 4) & 0x0F0F0F0Fu) | ((qh0 >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
        const int32_t vhi1 = fast::byte_sub_4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh1 >> (h ? 2 : 0)) & 0x30303030u), 0x20202020u);
        constexpr int jlo = 4 * (a >> 1) + h, jhi = jlo + 2;
        const int j = 2 * a + (q_lane >> 1);
        const int slo = (j & 4) ? j + 4 : j, shi = slo + 4;
        const float sclo = d * static_cast<float>(fast::sc_i8(v_sc[slo >> 2], slo & 3));
        const float schi = d * static_cast<float>(fast::sc_i8(v_sc[shi >> 2], shi & 3));
        const sycl::float4 u0a = *reinterpret_cast<const sycl::float4 *>(x0 + jlo * 32 + 8 * q_lane);
        const sycl::float4 u0b = *reinterpret_cast<const sycl::float4 *>(x0 + jlo * 32 + 8 * q_lane + 4);
        const sycl::float4 u0c = *reinterpret_cast<const sycl::float4 *>(x0 + jhi * 32 + 8 * q_lane);
        const sycl::float4 u0d = *reinterpret_cast<const sycl::float4 *>(x0 + jhi * 32 + 8 * q_lane + 4);
        const float t0l = dot4(vlo0, u0a) + dot4(vlo1, u0b);
        const float t0h = dot4(vhi0, u0c) + dot4(vhi1, u0d);
        a0 = sycl::fma(sclo, t0l, sycl::fma(schi, t0h, a0));
        if constexpr (NT == 2) {
            const sycl::float4 u1a = *reinterpret_cast<const sycl::float4 *>(x1 + jlo * 32 + 8 * q_lane);
            const sycl::float4 u1b = *reinterpret_cast<const sycl::float4 *>(x1 + jlo * 32 + 8 * q_lane + 4);
            const sycl::float4 u1c = *reinterpret_cast<const sycl::float4 *>(x1 + jhi * 32 + 8 * q_lane);
            const sycl::float4 u1d = *reinterpret_cast<const sycl::float4 *>(x1 + jhi * 32 + 8 * q_lane + 4);
            const float t1l = dot4(vlo0, u1a) + dot4(vlo1, u1b);
            const float t1h = dot4(vhi0, u1c) + dot4(vhi1, u1d);
            a1 = sycl::fma(sclo, t1l, sycl::fma(schi, t1h, a1));
        }
    });
    out0 = a0;
    out1 = a1;
}

// Exact-FP32 fused hc_up + stream mix + BlockQ8_1 quantize over 4-plane Q6_K SoA.
// Measured (80x, cold-L2, Arc A750): 1.505 ms AoS -> 1.134 ms SoA W512 SLM (+32.7%, max_diff=1.09e-6).
template <int NT, int WG = 512, bool USE_SLM = true>
inline void launch_hc_up_stream_mix_q6k_soa(
        sycl::queue & q,
        const uint8_t * w_soa,
        const float * lo_silu,
        const float * xn,
        float * mixed_out,
        BlockQ8_1 * mixed_q8) {
    static_assert((NT == 1 || NT == 2) && (WG == 256 || WG == 512));
    constexpr int K = HC_LOW_RANK; // 256
    constexpr int SG = 16;
    constexpr int OUT_PER_WG = 32; // exactly 1 BlockQ8_1 per token
    constexpr int RPT = (OUT_PER_WG * SG) / WG;
    static_assert(RPT == 1 || RPT == 2);

    const uint8_t * ql_p   = w_soa;
    const uint8_t * qh_p   = w_soa + qh_offset(K, HC_DIM);
    const uint8_t * sc_p   = w_soa + sc_offset(K, HC_DIM);
    const sycl::half * d_p = reinterpret_cast<const sycl::half *>(w_soa + d_offset(K, HC_DIM));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_x(sycl::range<1>(USE_SLM ? NT * K : 1), h);
        sycl::local_accessor<float, 1> slm_mix(sycl::range<1>(NT * 32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(D_MODEL / OUT_PER_WG) * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = item.get_sub_group();
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG;
                const int lid    = tid & 15;
                const int m      = lid >> 2;
                const int q_lane = lid & 3;
                const float * x0 = lo_silu;
                const float * x1 = lo_silu + K;
                if constexpr (USE_SLM) {
                    for (int i = tid; i < NT * K; i += WG) slm_x[i] = lo_silu[i];
                    sycl::group_barrier(item.get_group());
                    x0 = &slm_x[0];
                    if constexpr (NT == 2) x1 = &slm_x[K];
                }
                const int col0 = static_cast<int>(item.get_group(0)) * OUT_PER_WG + sg_id * RPT;
                fast::static_for<RPT>([&](auto rc) {
                    constexpr int r = decltype(rc)::value;
                    const int col = col0 + r;
                    const size_t row = static_cast<size_t>(m) * D_MODEL + col;
                    float a0 = 0.0f, a1 = 0.0f;
                    q6k_soa_row_dot_4lane_hc<NT>(ql_p, qh_p, sc_p, d_p, row, q_lane, x0, x1, a0, a1);
                    a0 += sycl::select_from_group(sg, a0, lid ^ 1);
                    a0 += sycl::select_from_group(sg, a0, lid ^ 2);
                    const float c0 = (q_lane == 0) ? xn[row] * sigmoid_dev(a0) : 0.0f;
                    const float m0 = sycl::reduce_over_group(sg, c0, sycl::plus<float>()) * 0.25f;
                    float m1 = 0.0f;
                    if constexpr (NT == 2) {
                        a1 += sycl::select_from_group(sg, a1, lid ^ 1);
                        a1 += sycl::select_from_group(sg, a1, lid ^ 2);
                        const float c1 = (q_lane == 0) ? xn[HC_DIM + row] * sigmoid_dev(a1) : 0.0f;
                        m1 = sycl::reduce_over_group(sg, c1, sycl::plus<float>()) * 0.25f;
                    }
                    if (lid == 0) {
                        mixed_out[col] = m0;
                        slm_mix[sg_id * RPT + r] = m0;
                        if constexpr (NT == 2) {
                            mixed_out[D_MODEL + col] = m1;
                            slm_mix[32 + sg_id * RPT + r] = m1;
                        }
                    }
                });
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    quantize_block_q8_1_sg16(sg, lid, slm_mix[lid * 2], slm_mix[lid * 2 + 1],
                                             mixed_q8 + item.get_group(0));
                }
                if constexpr (NT == 2) {
                    if (sg_id == 1) {
                        quantize_block_q8_1_sg16(sg, lid, slm_mix[32 + lid * 2], slm_mix[32 + lid * 2 + 1],
                                                 mixed_q8 + D_MODEL / 32 + item.get_group(0));
                    }
                }
            });
    });
}


// NT = 4 fused hc_up + stream mix + BlockQ8_1 quantize over 4-plane Q6_K SoA (1x weight load).
template <int WG = 512>
inline void launch_hc_up_stream_mix_q6k_soa_t4(
        sycl::queue & q,
        const uint8_t * w_soa,
        const float * lo_silu,
        const float * xn,
        float * mixed_out,
        BlockQ8_1 * mixed_q8) {
    static_assert(WG == 256 || WG == 512);
    constexpr int K = HC_LOW_RANK;
    constexpr int SG = 16;
    constexpr int OUT_PER_WG = 32;
    constexpr int RPT = (OUT_PER_WG * SG) / WG;
    const uint8_t * ql_p   = w_soa;
    const uint8_t * qh_p   = w_soa + qh_offset(K, HC_DIM);
    const uint8_t * sc_p   = w_soa + sc_offset(K, HC_DIM);
    const sycl::half * d_p = reinterpret_cast<const sycl::half *>(w_soa + d_offset(K, HC_DIM));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_x(sycl::range<1>(4 * K), h);
        sycl::local_accessor<float, 1> slm_mix(sycl::range<1>(4 * 32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(D_MODEL / OUT_PER_WG) * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = item.get_sub_group();
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG;
                const int lid    = tid & 15;
                const int m      = lid >> 2;
                const int q_lane = lid & 3;
                for (int i = tid; i < 4 * K; i += WG) slm_x[i] = lo_silu[i];
                sycl::group_barrier(item.get_group());
                const int col0 = static_cast<int>(item.get_group(0)) * OUT_PER_WG + sg_id * RPT;
                auto dot4 = [](int32_t qw, sycl::float4 xv) -> float {
                    return sycl::fma(static_cast<float>(static_cast<int8_t>(qw & 0xff)), xv.x(),
                           sycl::fma(static_cast<float>(static_cast<int8_t>((qw >> 8) & 0xff)), xv.y(),
                           sycl::fma(static_cast<float>(static_cast<int8_t>((qw >> 16) & 0xff)), xv.z(),
                                     static_cast<float>(static_cast<int8_t>((qw >> 24) & 0xff)) * xv.w())));
                };
                fast::static_for<RPT>([&](auto rc) {
                    constexpr int r = decltype(rc)::value;
                    const int col = col0 + r;
                    const size_t row = static_cast<size_t>(m) * D_MODEL + col;
                    const uint8_t * qlb = ql_p + row * 128u + q_lane * 8;
                    const sycl::uint2 ql01 = *reinterpret_cast<const sycl::uint2 *>(qlb + 0);
                    const sycl::uint2 ql23 = *reinterpret_cast<const sycl::uint2 *>(qlb + 32);
                    const sycl::uint2 ql45 = *reinterpret_cast<const sycl::uint2 *>(qlb + 64);
                    const sycl::uint2 ql67 = *reinterpret_cast<const sycl::uint2 *>(qlb + 96);
                    const uint32_t v_ql[8] = {ql01.x(), ql01.y(), ql23.x(), ql23.y(), ql45.x(), ql45.y(), ql67.x(), ql67.y()};
                    const uint8_t * qhb = qh_p + row * 64u + 16 * (q_lane >> 1) + 8 * (q_lane & 1);
                    const sycl::uint2 qh01 = *reinterpret_cast<const sycl::uint2 *>(qhb);
                    const sycl::uint2 qh23 = *reinterpret_cast<const sycl::uint2 *>(qhb + 32);
                    const uint32_t v_qh[4] = {qh01.x(), qh01.y(), qh23.x(), qh23.y()};
                    const sycl::uint4 scv = *reinterpret_cast<const sycl::uint4 *>(sc_p + row * 16u);
                    const uint32_t v_sc[4] = {scv.x(), scv.y(), scv.z(), scv.w()};
                    const float d = static_cast<float>(d_p[row]);
                    float a[4] = {0.f, 0.f, 0.f, 0.f};
                    fast::static_for<4>([&](auto ac) {
                        constexpr int a_i = decltype(ac)::value;
                        constexpr int hh = a_i & 1;
                        const uint32_t ql0 = v_ql[2 * a_i], ql1 = v_ql[2 * a_i + 1];
                        const uint32_t qh0 = v_qh[2 * (a_i >> 1)], qh1 = v_qh[1 + 2 * (a_i >> 1)];
                        const uint32_t mlo = hh ? 0x0C0C0C0Cu : 0x03030303u;
                        const int32_t vlo0 = fast::byte_sub_4((ql0 & 0x0F0F0F0Fu) | ((qh0 & mlo) << (hh ? 2 : 4)), 0x20202020u);
                        const int32_t vlo1 = fast::byte_sub_4((ql1 & 0x0F0F0F0Fu) | ((qh1 & mlo) << (hh ? 2 : 4)), 0x20202020u);
                        const int32_t vhi0 = fast::byte_sub_4(((ql0 >> 4) & 0x0F0F0F0Fu) | ((qh0 >> (hh ? 2 : 0)) & 0x30303030u), 0x20202020u);
                        const int32_t vhi1 = fast::byte_sub_4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh1 >> (hh ? 2 : 0)) & 0x30303030u), 0x20202020u);
                        constexpr int jlo = 4 * (a_i >> 1) + hh, jhi = jlo + 2;
                        const int j = 2 * a_i + (q_lane >> 1);
                        const int slo = (j & 4) ? j + 4 : j, shi = slo + 4;
                        const float sclo = d * static_cast<float>(fast::sc_i8(v_sc[slo >> 2], slo & 3));
                        const float schi = d * static_cast<float>(fast::sc_i8(v_sc[shi >> 2], shi & 3));
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const float * xt = &slm_x[t * K];
                            const sycl::float4 ua = *reinterpret_cast<const sycl::float4 *>(xt + jlo * 32 + 8 * q_lane);
                            const sycl::float4 ub = *reinterpret_cast<const sycl::float4 *>(xt + jlo * 32 + 8 * q_lane + 4);
                            const sycl::float4 uc = *reinterpret_cast<const sycl::float4 *>(xt + jhi * 32 + 8 * q_lane);
                            const sycl::float4 ud = *reinterpret_cast<const sycl::float4 *>(xt + jhi * 32 + 8 * q_lane + 4);
                            a[t] = sycl::fma(sclo, dot4(vlo0, ua) + dot4(vlo1, ub),
                                   sycl::fma(schi, dot4(vhi0, uc) + dot4(vhi1, ud), a[t]));
                        }
                    });
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        a[t] += sycl::select_from_group(sg, a[t], lid ^ 1);
                        a[t] += sycl::select_from_group(sg, a[t], lid ^ 2);
                        const float c = (q_lane == 0) ? xn[static_cast<size_t>(t) * HC_DIM + row] * sigmoid_dev(a[t]) : 0.0f;
                        const float mv = sycl::reduce_over_group(sg, c, sycl::plus<float>()) * 0.25f;
                        if (lid == 0) {
                            mixed_out[static_cast<size_t>(t) * D_MODEL + col] = mv;
                            slm_mix[t * 32 + sg_id * RPT + r] = mv;
                        }
                    }
                });
                sycl::group_barrier(item.get_group());
                if (sg_id < 4) {
                    quantize_block_q8_1_sg16(sg, lid, slm_mix[sg_id * 32 + lid * 2], slm_mix[sg_id * 32 + lid * 2 + 1],
                                             mixed_q8 + static_cast<size_t>(sg_id) * (D_MODEL / 32) + item.get_group(0));
                }
            });
    });
}
} // namespace qwen4::gpu::q6ksoa
