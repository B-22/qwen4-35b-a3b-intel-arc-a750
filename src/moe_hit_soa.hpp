// ============================================================================
// moe_hit_soa.hpp -- Zero-extra-VRAM Structure-of-Arrays (SoA) expert slot
// layout, host/GPU repack helpers, prefill VNNI decoders, and coalesced
// uint4 GPU-resident MoE decode kernels (NT=1 & NT=2) for Intel Arc A750.
//
// Expert slot layout (exact EXP_TOTAL_BYTES = 1,703,936 B, ZERO extra VRAM):
//   [0 .. 557,055]       Gate (IQ4_XS, 512x2048, NB=8):
//                          qs_plane  : [512][8][128 B] = 524,288 B (256B aligned)
//                          hdr_plane : [512][8][  8 B] =  32,768 B ( 64B aligned/row)
//   [557,056 .. 1,114,111] Up (IQ4_XS, 512x2048, NB=8):
//                          qs_plane  : [512][8][128 B] = 524,288 B (256B aligned)
//                          hdr_plane : [512][8][  8 B] =  32,768 B ( 64B aligned/row)
//   [1,114,112 .. 1,703,935] Down (Q4_K, 2048x512, NB=2):
//                          qs_plane  : [2048][2][128 B] = 524,288 B (256B aligned/row)
//                          meta_plane: [2048][2][ 16 B] =  65,536 B ( 32B aligned/row)
//
// DeviceHitPlan pointers (gate_ptrs, up_ptrs, down_ptrs) are 100% UNCHANGED.
// Gated by runtime env QWEN4_NO_MOE_HIT_SOA=1.
// ============================================================================
#pragma once

#include "gpu_kernels.hpp"
#include "moe_hit_fast.hpp"
#include "q8_soa.hpp"

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace qwen4::gpu::moesoa {

using qwen4::gpu::BlockQ8_1;
using qwen4::gpu::DeviceHitPlan;
using qwen4::gpu::SG_SIZE;
using qwen4::gpu::moehit::decode_iq4_xs_word;
using qwen4::gpu::moehit::dp4a;
using qwen4::gpu::moehit::f16u;
using qwen4::gpu::moehit::rd32;

// ---------------------------------------------------------------- layout ----
inline constexpr int32_t IQ4XS_NB           = D_MODEL / 256;                        // 8
inline constexpr size_t  EXP_IQ4XS_QS_BYTES = static_cast<size_t>(D_FF_EXP) * IQ4XS_NB * 128u; // 524,288
inline constexpr size_t  EXP_IQ4XS_HD_BYTES = static_cast<size_t>(D_FF_EXP) * IQ4XS_NB * 8u;   //  32,768
static_assert(EXP_IQ4XS_QS_BYTES + EXP_IQ4XS_HD_BYTES == EXP_GATE_BYTES, "IQ4_XS SoA size mismatch");
static_assert(EXP_IQ4XS_QS_BYTES + EXP_IQ4XS_HD_BYTES == EXP_UP_BYTES,   "IQ4_XS SoA size mismatch");

inline constexpr int32_t Q4K_DOWN_NB        = D_FF_EXP / 256;                       // 2
inline constexpr size_t  EXP_DOWN_QS_BYTES  = static_cast<size_t>(D_MODEL) * Q4K_DOWN_NB * 128u; // 524,288
inline constexpr size_t  EXP_DOWN_MT_BYTES  = static_cast<size_t>(D_MODEL) * Q4K_DOWN_NB * 16u;  //  65,536
static_assert(EXP_DOWN_QS_BYTES + EXP_DOWN_MT_BYTES == EXP_DOWN_BYTES, "Q4_K SoA size mismatch");

inline bool moe_hit_soa_disabled() {
    static const bool disabled = []() {
        const char * v = std::getenv("QWEN4_NO_MOE_HIT_SOA");
        return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
    }();
    return disabled;
}

// --------------------------------------------------------- host repacking ---
// Repack a single IQ4_XS matrix [D_FF_EXP=512, D_MODEL=2048] AoS -> SoA.
// Exact same byte size (557,056 B); zero extra allocation.
inline void repack_iq4xs_aos_to_soa_host(const uint8_t * aos, uint8_t * soa) {
    constexpr size_t N_BLKS = static_cast<size_t>(D_FF_EXP) * IQ4XS_NB; // 4096
    uint8_t * qs_dst = soa;
    uint8_t * hd_dst = soa + EXP_IQ4XS_QS_BYTES;
    for (size_t i = 0; i < N_BLKS; ++i) {
        const uint8_t * blk = aos + i * 136u;
        std::memcpy(hd_dst + i * 8u,   blk,      8u);
        std::memcpy(qs_dst + i * 128u, blk + 8u, 128u);
    }
}

// Repack a single Q4_K down matrix [D_MODEL=2048, D_FF_EXP=512] AoS -> SoA.
// Exact same byte size (589,824 B); no intra-block byte permutation needed.
inline void repack_q4k_down_aos_to_soa_host(const uint8_t * aos, uint8_t * soa) {
    constexpr size_t N_BLKS = static_cast<size_t>(D_MODEL) * Q4K_DOWN_NB; // 4096
    uint8_t * qs_dst = soa;
    uint8_t * mt_dst = soa + EXP_DOWN_QS_BYTES;
    for (size_t i = 0; i < N_BLKS; ++i) {
        const uint8_t * blk = aos + i * 144u;
        std::memcpy(mt_dst + i * 16u,  blk,       16u);
        std::memcpy(qs_dst + i * 128u, blk + 16u, 128u);
    }
}

// Drop-in replacement for pack_expert_bytes(lw, e, dst) when packing into
// h_promo_ring or h_prefill_exp: splits AoS gate/up/down directly into SoA
// planes during the existing host staging copy (zero extra DRAM pass).
inline void pack_expert_bytes_soa_host(const uint8_t * gate_aos,
                                       const uint8_t * up_aos,
                                       const uint8_t * down_aos,
                                       uint8_t * dst_slot) {
    repack_iq4xs_aos_to_soa_host(gate_aos, dst_slot);
    repack_iq4xs_aos_to_soa_host(up_aos,   dst_slot + EXP_GATE_BYTES);
    repack_q4k_down_aos_to_soa_host(down_aos, dst_slot + EXP_GATE_BYTES + EXP_UP_BYTES);
}

// Optional on-device AoS -> SoA repack (out-of-place, e.g. stage -> Pool 3 slot).
// 4096 blocks per matrix x 3 matrices = 12288 blocks; 8 threads/block (16 B/lane).
inline void launch_repack_expert_aos_to_soa_gpu(sycl::queue & q,
                                                const uint8_t * src_aos_slot,
                                                uint8_t * dst_soa_slot) {
    constexpr size_t N_BLKS = 4096; // identical for gate, up, and down!
    constexpr size_t WG = 256;
    constexpr size_t TOTAL_THREADS = 3 * N_BLKS * 8; // 98,304 threads
    q.parallel_for(sycl::nd_range<1>(TOTAL_THREADS, WG), [=](sycl::nd_item<1> item) {
        const size_t tid = item.get_global_id(0);
        const size_t blk_flat = tid >> 3;
        const size_t lane8    = tid & 7u;
        const size_t mat      = blk_flat / N_BLKS; // 0=gate, 1=up, 2=down
        const size_t bi       = blk_flat - mat * N_BLKS;

        if (mat < 2) {
            const size_t moff = mat * EXP_GATE_BYTES;
            const uint8_t * blk = src_aos_slot + moff + bi * 136u;
            uint8_t * dst_base  = dst_soa_slot + moff;
            const uint8_t * sp = blk + 8u + lane8 * 16u;
            uint8_t * dp       = dst_base + bi * 128u + lane8 * 16u;
            *reinterpret_cast<sycl::uint2 *>(dp)     = *reinterpret_cast<const sycl::uint2 *>(sp);
            *reinterpret_cast<sycl::uint2 *>(dp + 8) = *reinterpret_cast<const sycl::uint2 *>(sp + 8);
            if (lane8 == 0) {
                *reinterpret_cast<sycl::uint2 *>(dst_base + EXP_IQ4XS_QS_BYTES + bi * 8u) =
                    *reinterpret_cast<const sycl::uint2 *>(blk);
            }
        } else {
            const size_t moff = EXP_GATE_BYTES + EXP_UP_BYTES;
            const uint8_t * blk = src_aos_slot + moff + bi * 144u;
            uint8_t * dst_base  = dst_soa_slot + moff;
            *reinterpret_cast<sycl::uint4 *>(dst_base + bi * 128u + lane8 * 16u) =
                *reinterpret_cast<const sycl::uint4 *>(blk + 16u + lane8 * 16u);
            if (lane8 == 0) {
                *reinterpret_cast<sycl::uint4 *>(dst_base + EXP_DOWN_QS_BYTES + bi * 16u) =
                    *reinterpret_cast<const sycl::uint4 *>(blk);
            }
        }
    });
}

// ----------------------------------------- prefill SoA sub32 decoders -------
// Drop-in replacements for xmx_detail::decode_sub32 when Pool 3 slots are SoA
// (e.g. in moe_esimd_bf16.hpp launch_moe_unpack_gu_iq4xs_to_vnni2 / down).
template <typename OutT = sycl::half>
inline void decode_iq4xs_soa_sub32(const uint8_t * mat_soa, int32_t row, int32_t kb32, OutT out[32]) {
    const int32_t b  = kb32 >> 3;
    const int32_t ib = kb32 & 7;
    const size_t  bi = static_cast<size_t>(row) * IQ4XS_NB + static_cast<size_t>(b);
    const sycl::uint2 hdr = *reinterpret_cast<const sycl::uint2 *>(mat_soa + EXP_IQ4XS_QS_BYTES + bi * 8u);
    const int ls = static_cast<int>(((hdr.y() >> (4 * ib)) & 0x0Fu) |
                                    ((((hdr.x() >> 16) >> (2 * ib)) & 3u) << 4));
    const float dl = f16u(hdr.x(), 0) * static_cast<float>(ls - 32);
    const sycl::uint4 q = *reinterpret_cast<const sycl::uint4 *>(mat_soa + (bi * 8u + static_cast<size_t>(ib)) * 16u);
    const uint32_t qw[4] = {q.x(), q.y(), q.z(), q.w()};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const sycl::uint2 d = decode_iq4_xs_word(qw[i]);
        const auto lo = sycl::vec<uint32_t, 1>(d.x()).as<sycl::vec<int8_t, 4>>();
        const auto hi = sycl::vec<uint32_t, 1>(d.y()).as<sycl::vec<int8_t, 4>>();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[i * 4 + j]      = static_cast<OutT>(dl * static_cast<float>(lo[j]));
            out[16 + i * 4 + j] = static_cast<OutT>(dl * static_cast<float>(hi[j]));
        }
    }
}

template <typename OutT = sycl::half>
inline void decode_q4k_soa_sub32(const uint8_t * down_soa, int32_t row, int32_t kb32, OutT out[32]) {
    const int32_t b  = kb32 >> 3;
    const int32_t sb = kb32 & 7;
    const int32_t c  = sb >> 1;
    const int32_t hi = sb & 1;
    const size_t  bi = static_cast<size_t>(row) * Q4K_DOWN_NB + static_cast<size_t>(b);
    const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4 *>(down_soa + EXP_DOWN_QS_BYTES + bi * 16u);
    const float d    = f16u(hdr.x(), 0);
    const float dmin = f16u(hdr.x(), 16);
    float d1, min1, d2, min2;
    qwen4::gpu::unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);
    const float sc = hi ? d2   : d1;
    const float mn = hi ? min2 : min1;
    const uint8_t * qptr = down_soa + bi * 128u + static_cast<size_t>(c) * 32u;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const uint8_t qv = hi ? (qptr[i] >> 4) : (qptr[i] & 0x0Fu);
        out[i] = static_cast<OutT>(sc * static_cast<float>(qv) - mn);
    }
}

// -------------------------------------------------- IQ4_XS SoA dot helpers --
namespace detail {

inline int32_t iq4xs_sub32_dot(const sycl::uint4 & q, const int32_t xq[8]) {
    const sycl::uint2 d0 = decode_iq4_xs_word(q.x());
    const sycl::uint2 d1 = decode_iq4_xs_word(q.y());
    const sycl::uint2 d2 = decode_iq4_xs_word(q.z());
    const sycl::uint2 d3 = decode_iq4_xs_word(q.w());
    int32_t s = dp4a(static_cast<int32_t>(d0.x()), xq[0], 0);
    s = dp4a(static_cast<int32_t>(d0.y()), xq[4], s);
    s = dp4a(static_cast<int32_t>(d1.x()), xq[1], s);
    s = dp4a(static_cast<int32_t>(d1.y()), xq[5], s);
    s = dp4a(static_cast<int32_t>(d2.x()), xq[2], s);
    s = dp4a(static_cast<int32_t>(d2.y()), xq[6], s);
    s = dp4a(static_cast<int32_t>(d3.x()), xq[3], s);
    s = dp4a(static_cast<int32_t>(d3.y()), xq[7], s);
    return s;
}

inline void iq4xs_sub32_dot_t2(const sycl::uint4 & q,
                               const int32_t x0q[8], const int32_t x1q[8],
                               int32_t & s0, int32_t & s1) {
    const sycl::uint2 d0 = decode_iq4_xs_word(q.x());
    const sycl::uint2 d1 = decode_iq4_xs_word(q.y());
    const sycl::uint2 d2 = decode_iq4_xs_word(q.z());
    const sycl::uint2 d3 = decode_iq4_xs_word(q.w());

    const int32_t d0x = static_cast<int32_t>(d0.x()), d0y = static_cast<int32_t>(d0.y());
    const int32_t d1x = static_cast<int32_t>(d1.x()), d1y = static_cast<int32_t>(d1.y());
    const int32_t d2x = static_cast<int32_t>(d2.x()), d2y = static_cast<int32_t>(d2.y());
    const int32_t d3x = static_cast<int32_t>(d3.x()), d3y = static_cast<int32_t>(d3.y());

    int32_t a0 = dp4a(d0x, x0q[0], 0);
    a0 = dp4a(d0y, x0q[4], a0);
    a0 = dp4a(d1x, x0q[1], a0);
    a0 = dp4a(d1y, x0q[5], a0);
    a0 = dp4a(d2x, x0q[2], a0);
    a0 = dp4a(d2y, x0q[6], a0);
    a0 = dp4a(d3x, x0q[3], a0);
    a0 = dp4a(d3y, x0q[7], a0);

    int32_t a1 = dp4a(d0x, x1q[0], 0);
    a1 = dp4a(d0y, x1q[4], a1);
    a1 = dp4a(d1x, x1q[1], a1);
    a1 = dp4a(d1y, x1q[5], a1);
    a1 = dp4a(d2x, x1q[2], a1);
    a1 = dp4a(d2y, x1q[6], a1);
    a1 = dp4a(d3x, x1q[3], a1);
    a1 = dp4a(d3y, x1q[7], a1);

    s0 = a0;
    s1 = a1;
}

inline float iq4xs_scale(const sycl::uint2 & hdr, int ib) {
    const int ls = static_cast<int>(((hdr.y() >> (4 * ib)) & 0x0Fu) |
                                    ((((hdr.x() >> 16) >> (2 * ib)) & 3u) << 4));
    return f16u(hdr.x(), 0) * static_cast<float>(ls - 32);
}

inline void load_q8_block(const BlockQ8_1 & xb, int32_t xq[8], float & xd) {
    xd = xb.d;
    const sycl::int2 * p = reinterpret_cast<const sycl::int2 *>(xb.qs);
    const sycl::int2 v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
    xq[0] = v0.x(); xq[1] = v0.y();
    xq[2] = v1.x(); xq[3] = v1.y();
    xq[4] = v2.x(); xq[5] = v2.y();
    xq[6] = v3.x(); xq[7] = v3.y();
}

template <int ROWS_PER_SG, int SGS_PER_WG>
inline void rows_iq4xs_soa_t1(const uint8_t * gate_soa, const uint8_t * up_soa,
                              int32_t r_base, const BlockQ8_1 * x, int lid,
                              float g_acc[ROWS_PER_SG], float u_acc[ROWS_PER_SG]) {
    const sycl::uint4 * g_qs = reinterpret_cast<const sycl::uint4 *>(gate_soa);
    const sycl::uint2 * g_hd = reinterpret_cast<const sycl::uint2 *>(gate_soa + EXP_IQ4XS_QS_BYTES);
    const sycl::uint4 * u_qs = reinterpret_cast<const sycl::uint4 *>(up_soa);
    const sycl::uint2 * u_hd = reinterpret_cast<const sycl::uint2 *>(up_soa + EXP_IQ4XS_QS_BYTES);

    const int b_lo = lid >> 3; // 0..1
    const int ib   = lid & 7;  // 0..7
#pragma unroll
    for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
        g_acc[ri] = 0.0f;
        u_acc[ri] = 0.0f;
    }

    for (int b2 = 0; b2 < 4; ++b2) {
        const int b = b2 * 2 + b_lo;
        int32_t xq[8];
        float xd;
        load_q8_block(x[b * 8 + ib], xq, xd);

#pragma unroll
        for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
            const size_t r = static_cast<size_t>(r_base + ri * SGS_PER_WG);
            const size_t q_idx = r * 64u + static_cast<size_t>(b2) * 16u + static_cast<size_t>(lid);
            const size_t h_idx = r * 8u  + static_cast<size_t>(b);

            const sycl::uint4 gq = g_qs[q_idx];
            const sycl::uint2 gh = g_hd[h_idx];
            const sycl::uint4 uq = u_qs[q_idx];
            const sycl::uint2 uh = u_hd[h_idx];

            const float gdl = iq4xs_scale(gh, ib);
            const float udl = iq4xs_scale(uh, ib);
            const int32_t gs = iq4xs_sub32_dot(gq, xq);
            const int32_t us = iq4xs_sub32_dot(uq, xq);

            g_acc[ri] = sycl::fma(gdl * xd, static_cast<float>(gs), g_acc[ri]);
            u_acc[ri] = sycl::fma(udl * xd, static_cast<float>(us), u_acc[ri]);
        }
    }
}

template <int ROWS_PER_SG, int SGS_PER_WG>
inline void rows_iq4xs_soa_t2(const uint8_t * gate_soa, const uint8_t * up_soa,
                              int32_t r_base,
                              const BlockQ8_1 * x0, const BlockQ8_1 * x1, int lid,
                              float g0_acc[ROWS_PER_SG], float u0_acc[ROWS_PER_SG],
                              float g1_acc[ROWS_PER_SG], float u1_acc[ROWS_PER_SG]) {
    const sycl::uint4 * g_qs = reinterpret_cast<const sycl::uint4 *>(gate_soa);
    const sycl::uint2 * g_hd = reinterpret_cast<const sycl::uint2 *>(gate_soa + EXP_IQ4XS_QS_BYTES);
    const sycl::uint4 * u_qs = reinterpret_cast<const sycl::uint4 *>(up_soa);
    const sycl::uint2 * u_hd = reinterpret_cast<const sycl::uint2 *>(up_soa + EXP_IQ4XS_QS_BYTES);

    const int b_lo = lid >> 3;
    const int ib   = lid & 7;
#pragma unroll
    for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
        g0_acc[ri] = 0.0f; u0_acc[ri] = 0.0f;
        g1_acc[ri] = 0.0f; u1_acc[ri] = 0.0f;
    }

    for (int b2 = 0; b2 < 4; ++b2) {
        const int b = b2 * 2 + b_lo;
        int32_t x0q[8], x1q[8];
        float x0d, x1d;
        load_q8_block(x0[b * 8 + ib], x0q, x0d);
        load_q8_block(x1[b * 8 + ib], x1q, x1d);

#pragma unroll
        for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
            const size_t r = static_cast<size_t>(r_base + ri * SGS_PER_WG);
            const size_t q_idx = r * 64u + static_cast<size_t>(b2) * 16u + static_cast<size_t>(lid);
            const size_t h_idx = r * 8u  + static_cast<size_t>(b);

            const sycl::uint4 gq = g_qs[q_idx];
            const sycl::uint2 gh = g_hd[h_idx];
            const sycl::uint4 uq = u_qs[q_idx];
            const sycl::uint2 uh = u_hd[h_idx];

            const float gdl = iq4xs_scale(gh, ib);
            const float udl = iq4xs_scale(uh, ib);
            int32_t gs0, gs1, us0, us1;
            iq4xs_sub32_dot_t2(gq, x0q, x1q, gs0, gs1);
            iq4xs_sub32_dot_t2(uq, x0q, x1q, us0, us1);

            g0_acc[ri] = sycl::fma(gdl * x0d, static_cast<float>(gs0), g0_acc[ri]);
            g1_acc[ri] = sycl::fma(gdl * x1d, static_cast<float>(gs1), g1_acc[ri]);
            u0_acc[ri] = sycl::fma(udl * x0d, static_cast<float>(us0), u0_acc[ri]);
            u1_acc[ri] = sycl::fma(udl * x1d, static_cast<float>(us1), u1_acc[ri]);
        }
    }
}

template <int ROWS_PER_SG, int SGS_PER_WG>
inline void rows_q8_0_t2(const uint8_t * gate_w, const uint8_t * up_w,
                         int32_t r_base,
                         const BlockQ8_1 * x0, const BlockQ8_1 * x1, int lid,
                         float g0_acc[ROWS_PER_SG], float u0_acc[ROWS_PER_SG],
                         float g1_acc[ROWS_PER_SG], float u1_acc[ROWS_PER_SG]) {
    constexpr int NB4 = (D_MODEL / 32) >> 2; // 16
    constexpr size_t Q8_ROW_BYTES = (D_MODEL / 32) * 36u;
    const int blk_in_sg = lid >> 2;
    const int q_pair    = lid & 3;
#pragma unroll
    for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
        g0_acc[ri] = 0.0f; u0_acc[ri] = 0.0f;
        g1_acc[ri] = 0.0f; u1_acc[ri] = 0.0f;
    }
    for (int b4 = 0; b4 < NB4; ++b4) {
        const int b = b4 * 4 + blk_in_sg;
        const BlockQ8_1 & xb0 = x0[b];
        const BlockQ8_1 & xb1 = x1[b];
        const int32_t x0q0 = xb0.qs[q_pair * 2 + 0], x0q1 = xb0.qs[q_pair * 2 + 1];
        const int32_t x1q0 = xb1.qs[q_pair * 2 + 0], x1q1 = xb1.qs[q_pair * 2 + 1];
        const float   x0d  = xb0.d, x1d = xb1.d;
#pragma unroll
        for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
            const size_t off = static_cast<size_t>(r_base + ri * SGS_PER_WG) * Q8_ROW_BYTES
                             + static_cast<size_t>(b) * 36u;
            const uint8_t * pg = gate_w + off;
            const float   wgd  = f16u(rd32(pg), 0);
            const int32_t wg0  = static_cast<int32_t>(rd32(pg + 4 + q_pair * 8));
            const int32_t wg1  = static_cast<int32_t>(rd32(pg + 8 + q_pair * 8));
            g0_acc[ri] = sycl::fma(wgd * x0d, static_cast<float>(dp4a(wg1, x0q1, dp4a(wg0, x0q0, 0))), g0_acc[ri]);
            g1_acc[ri] = sycl::fma(wgd * x1d, static_cast<float>(dp4a(wg1, x1q1, dp4a(wg0, x1q0, 0))), g1_acc[ri]);

            const uint8_t * pu = up_w + off;
            const float   wud  = f16u(rd32(pu), 0);
            const int32_t wu0  = static_cast<int32_t>(rd32(pu + 4 + q_pair * 8));
            const int32_t wu1  = static_cast<int32_t>(rd32(pu + 8 + q_pair * 8));
            u0_acc[ri] = sycl::fma(wud * x0d, static_cast<float>(dp4a(wu1, x0q1, dp4a(wu0, x0q0, 0))), u0_acc[ri]);
            u1_acc[ri] = sycl::fma(wud * x1d, static_cast<float>(dp4a(wu1, x1q1, dp4a(wu0, x1q0, 0))), u1_acc[ri]);
        }
    }
}

template <int ROWS_PER_SG, int SGS_PER_WG>
inline void rows_q8_0_t1(const uint8_t * gate_w, const uint8_t * up_w,
                         int32_t r_base, const BlockQ8_1 * x0, int lid,
                         float g0_acc[ROWS_PER_SG], float u0_acc[ROWS_PER_SG]) {
    constexpr int NB4 = (D_MODEL / 32) >> 2;
    constexpr size_t Q8_ROW_BYTES = (D_MODEL / 32) * 36u;
    const int blk_in_sg = lid >> 2;
    const int q_pair    = lid & 3;
#pragma unroll
    for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
        g0_acc[ri] = 0.0f; u0_acc[ri] = 0.0f;
    }
    for (int b4 = 0; b4 < NB4; ++b4) {
        const int b = b4 * 4 + blk_in_sg;
        const BlockQ8_1 & xb0 = x0[b];
        const int32_t x0q0 = xb0.qs[q_pair * 2 + 0], x0q1 = xb0.qs[q_pair * 2 + 1];
        const float   x0d  = xb0.d;
#pragma unroll
        for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
            const size_t off = static_cast<size_t>(r_base + ri * SGS_PER_WG) * Q8_ROW_BYTES
                             + static_cast<size_t>(b) * 36u;
            const uint8_t * pg = gate_w + off;
            const float   wgd  = f16u(rd32(pg), 0);
            const int32_t wg0  = static_cast<int32_t>(rd32(pg + 4 + q_pair * 8));
            const int32_t wg1  = static_cast<int32_t>(rd32(pg + 8 + q_pair * 8));
            g0_acc[ri] = sycl::fma(wgd * x0d, static_cast<float>(dp4a(wg1, x0q1, dp4a(wg0, x0q0, 0))), g0_acc[ri]);

            const uint8_t * pu = up_w + off;
            const float   wud  = f16u(rd32(pu), 0);
            const int32_t wu0  = static_cast<int32_t>(rd32(pu + 4 + q_pair * 8));
            const int32_t wu1  = static_cast<int32_t>(rd32(pu + 8 + q_pair * 8));
            u0_acc[ri] = sycl::fma(wud * x0d, static_cast<float>(dp4a(wu1, x0q1, dp4a(wu0, x0q0, 0))), u0_acc[ri]);
        }
    }
}

// -------------------------------------------------- Q4_K SoA down helpers ---
inline float q4k_soa_eval_one(const sycl::uint4 & q, const sycl::uint4 & hdr,
                              const int32_t xl[4], const int32_t xh[4],
                              float xld, float xls, float xhd, float xhs, int c) {
    const float d    = f16u(hdr.x(), 0);
    const float dmin = f16u(hdr.x(), 16);
    float d1, min1, d2, min2;
    qwen4::gpu::unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);

    const int32_t ql0 = static_cast<int32_t>(q.x() & 0x0F0F0F0Fu);
    const int32_t ql1 = static_cast<int32_t>(q.y() & 0x0F0F0F0Fu);
    const int32_t ql2 = static_cast<int32_t>(q.z() & 0x0F0F0F0Fu);
    const int32_t ql3 = static_cast<int32_t>(q.w() & 0x0F0F0F0Fu);
    const int32_t qh0 = static_cast<int32_t>((q.x() >> 4) & 0x0F0F0F0Fu);
    const int32_t qh1 = static_cast<int32_t>((q.y() >> 4) & 0x0F0F0F0Fu);
    const int32_t qh2 = static_cast<int32_t>((q.z() >> 4) & 0x0F0F0F0Fu);
    const int32_t qh3 = static_cast<int32_t>((q.w() >> 4) & 0x0F0F0F0Fu);

    int32_t sl = dp4a(ql0, xl[0], 0);
    sl = dp4a(ql1, xl[1], sl);
    sl = dp4a(ql2, xl[2], sl);
    sl = dp4a(ql3, xl[3], sl);

    int32_t sh = dp4a(qh0, xh[0], 0);
    sh = dp4a(qh1, xh[1], sh);
    sh = dp4a(qh2, xh[2], sh);
    sh = dp4a(qh3, xh[3], sh);

    return sycl::fma(-0.5f, sycl::fma(min1, xls, min2 * xhs),
                     sycl::fma(d1 * xld, static_cast<float>(sl),
                               sycl::fma(d2 * xhd, static_cast<float>(sh), 0.0f)));
}

inline void q4k_soa_eval_two(const sycl::uint4 & q, const sycl::uint4 & hdr,
                             const int32_t x0l[4], const int32_t x0h[4],
                             float x0ld, float x0ls, float x0hd, float x0hs,
                             const int32_t x1l[4], const int32_t x1h[4],
                             float x1ld, float x1ls, float x1hd, float x1hs,
                             int c, float & ea0, float & ea1) {
    const float d    = f16u(hdr.x(), 0);
    const float dmin = f16u(hdr.x(), 16);
    float d1, min1, d2, min2;
    qwen4::gpu::unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);

    const int32_t ql0 = static_cast<int32_t>(q.x() & 0x0F0F0F0Fu);
    const int32_t ql1 = static_cast<int32_t>(q.y() & 0x0F0F0F0Fu);
    const int32_t ql2 = static_cast<int32_t>(q.z() & 0x0F0F0F0Fu);
    const int32_t ql3 = static_cast<int32_t>(q.w() & 0x0F0F0F0Fu);
    const int32_t qh0 = static_cast<int32_t>((q.x() >> 4) & 0x0F0F0F0Fu);
    const int32_t qh1 = static_cast<int32_t>((q.y() >> 4) & 0x0F0F0F0Fu);
    const int32_t qh2 = static_cast<int32_t>((q.z() >> 4) & 0x0F0F0F0Fu);
    const int32_t qh3 = static_cast<int32_t>((q.w() >> 4) & 0x0F0F0F0Fu);

    int32_t sl0 = dp4a(ql0, x0l[0], 0);
    sl0 = dp4a(ql1, x0l[1], sl0);
    sl0 = dp4a(ql2, x0l[2], sl0);
    sl0 = dp4a(ql3, x0l[3], sl0);
    int32_t sh0 = dp4a(qh0, x0h[0], 0);
    sh0 = dp4a(qh1, x0h[1], sh0);
    sh0 = dp4a(qh2, x0h[2], sh0);
    sh0 = dp4a(qh3, x0h[3], sh0);
    ea0 = sycl::fma(-0.5f, sycl::fma(min1, x0ls, min2 * x0hs),
                    sycl::fma(d1 * x0ld, static_cast<float>(sl0),
                              sycl::fma(d2 * x0hd, static_cast<float>(sh0), 0.0f)));

    int32_t sl1 = dp4a(ql0, x1l[0], 0);
    sl1 = dp4a(ql1, x1l[1], sl1);
    sl1 = dp4a(ql2, x1l[2], sl1);
    sl1 = dp4a(ql3, x1l[3], sl1);
    int32_t sh1 = dp4a(qh0, x1h[0], 0);
    sh1 = dp4a(qh1, x1h[1], sh1);
    sh1 = dp4a(qh2, x1h[2], sh1);
    sh1 = dp4a(qh3, x1h[3], sh1);
    ea1 = sycl::fma(-0.5f, sycl::fma(min1, x1ls, min2 * x1hs),
                    sycl::fma(d1 * x1ld, static_cast<float>(sl1),
                              sycl::fma(d2 * x1hd, static_cast<float>(sh1), 0.0f)));
}


inline float q4k_soa_eval_one_lr(const sycl::uint4 & q, const sycl::uint4 & hdr,
                                 const BlockQ8_1 * xk0, int c, int h) {
    const float d    = f16u(hdr.x(), 0);
    const float dmin = f16u(hdr.x(), 16);
    float d1, min1, d2, min2;
    qwen4::gpu::unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);
    const uint32_t qw[4] = {q.x(), q.y(), q.z(), q.w()};
    const BlockQ8_1 & xbl = xk0[c * 2 + 0];
    const BlockQ8_1 & xbh = xk0[c * 2 + 1];
    int32_t sl = 0, sh = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sl = dp4a(static_cast<int32_t>(qw[i] & 0x0F0F0F0Fu), xbl.qs[h * 4 + i], sl);
        sh = dp4a(static_cast<int32_t>((qw[i] >> 4) & 0x0F0F0F0Fu), xbh.qs[h * 4 + i], sh);
    }
    return sycl::fma(-0.5f, sycl::fma(min1, xbl.s, min2 * xbh.s),
                     sycl::fma(d1 * xbl.d, static_cast<float>(sl), d2 * xbh.d * static_cast<float>(sh)));
}

inline void q4k_soa_eval_two_lr(const sycl::uint4 & q, const sycl::uint4 & hdr,
                                const BlockQ8_1 * xk0, const BlockQ8_1 * xk1,
                                int c, int h, float & ea0, float & ea1) {
    const float d    = f16u(hdr.x(), 0);
    const float dmin = f16u(hdr.x(), 16);
    float d1, min1, d2, min2;
    qwen4::gpu::unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);
    const uint32_t qw[4] = {q.x(), q.y(), q.z(), q.w()};
    const BlockQ8_1 & x0l = xk0[c * 2 + 0], & x0h = xk0[c * 2 + 1];
    const BlockQ8_1 & x1l = xk1[c * 2 + 0], & x1h = xk1[c * 2 + 1];
    int32_t sl0 = 0, sh0 = 0, sl1 = 0, sh1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t wl = static_cast<int32_t>(qw[i] & 0x0F0F0F0Fu);
        sl0 = dp4a(wl, x0l.qs[h * 4 + i], sl0);
        sl1 = dp4a(wl, x1l.qs[h * 4 + i], sl1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t wh = static_cast<int32_t>((qw[i] >> 4) & 0x0F0F0F0Fu);
        sh0 = dp4a(wh, x0h.qs[h * 4 + i], sh0);
        sh1 = dp4a(wh, x1h.qs[h * 4 + i], sh1);
    }
    ea0 = sycl::fma(-0.5f, sycl::fma(min1, x0l.s, min2 * x0h.s),
                    sycl::fma(d1 * x0l.d, static_cast<float>(sl0), d2 * x0h.d * static_cast<float>(sh0)));
    ea1 = sycl::fma(-0.5f, sycl::fma(min1, x1l.s, min2 * x1h.s),
                    sycl::fma(d1 * x1l.d, static_cast<float>(sl1), d2 * x1h.d * static_cast<float>(sh1)));
}

inline void load_q8_half(const BlockQ8_1 & xb, int h, int32_t out[4], float & d, float & s) {
    d = xb.d;
    s = xb.s;
    const sycl::int2 * p = reinterpret_cast<const sycl::int2 *>(xb.qs + h * 4);
    const sycl::int2 v0 = p[0], v1 = p[1];
    out[0] = v0.x(); out[1] = v0.y();
    out[2] = v1.x(); out[3] = v1.y();
}

} // namespace detail

// ============================================================================
// 1. Coalesced SoA MoE Hit Gate+Up (verify2, NT=2, weight-sharing)
//    WG=256 (16 SGs, 2 rows/SG -> 32 rows/WG = 1 BlockQ8_1) by default.
//    Supported WG values: 128, 256, 512.
// ============================================================================
template <int WG = 256, int USE_SLM_X = 0>
inline void launch_moe_hit_gate_up_soa_t2(
        sycl::queue & q,
        const uint8_t * shexp_gate_w,
        const uint8_t * shexp_up_w,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * shexp_hid_q8_out,
        BlockQ8_1 * hit_hid_q8_out) {
    static_assert(WG == 128 || WG == 256 || WG == 512, "WG must be 128, 256, or 512");
    constexpr int SGS_PER_WG  = WG / SG_SIZE;         // 8, 16, or 32
    constexpr int ROWS_PER_SG = 32 / SGS_PER_WG;      // 4, 2, or 1
    constexpr int WGS_PER_EXP = D_FF_EXP / 32;        // 16
    constexpr int N_GROUPS    = 1 + 2 * N_EXPERTS_USED; // 17
    constexpr int X_BLKS      = D_MODEL / 32;         // 64

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_x(sycl::range<1>(USE_SLM_X ? (2 * X_BLKS) : 1), h);
        sycl::local_accessor<float, 1>     slm_hid(sycl::range<1>(64), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N_GROUPS * WGS_PER_EXP) * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int group  = static_cast<int>(item.get_group(0));
                const int wg_grp = group / WGS_PER_EXP;
                const int wg_blk = group % WGS_PER_EXP;
                const DeviceHitPlan & h0 = plan[0];
                const DeviceHitPlan & h1 = plan[1];

                int mode = 0; // 0=shexp(both), 1=routed(both), 2=tok0-only, 3=tok1-only
                int k0 = -1, k1 = -1;
                if (wg_grp == 0) {
                    mode = 0;
                } else if (wg_grp <= N_EXPERTS_USED) {
                    k0 = wg_grp - 1;
                    if (k0 >= h0.hit_count) return;
                    const uint8_t * gp = h0.gate_ptrs[k0];
                    for (int j = 0; j < h1.hit_count; ++j) {
                        if (h1.gate_ptrs[j] == gp) { k1 = j; break; }
                    }
                    mode = (k1 >= 0) ? 1 : 2;
                } else {
                    k1 = wg_grp - 1 - N_EXPERTS_USED;
                    if (k1 >= h1.hit_count) return;
                    const uint8_t * gp = h1.gate_ptrs[k1];
                    for (int j = 0; j < h0.hit_count; ++j) {
                        if (h0.gate_ptrs[j] == gp) return; // handled by tok0 group
                    }
                    mode = 3;
                }

                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = static_cast<int>(sg.get_local_id()[0]);

                const BlockQ8_1 * x0_ptr = x_q8;
                const BlockQ8_1 * x1_ptr = x_q8 + X_BLKS;
                if constexpr (USE_SLM_X != 0) {
                    BlockQ8_1 * sx = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                    if (mode <= 1) {
                        if (tid < 2 * X_BLKS) sx[tid] = x_q8[tid];
                    } else if (mode == 2) {
                        if (tid < X_BLKS) sx[tid] = x_q8[tid];
                    } else {
                        if (tid < X_BLKS) sx[tid] = x_q8[X_BLKS + tid];
                    }
                    sycl::group_barrier(item.get_group());
                    x0_ptr = sx;
                    x1_ptr = (mode <= 1) ? (sx + X_BLKS) : sx;
                } else {
                    if (mode == 3) x0_ptr = x_q8 + X_BLKS;
                }

                const int32_t r_base = wg_blk * 32 + sg_id;
                if (mode <= 1) {
                    float g0[ROWS_PER_SG], u0[ROWS_PER_SG];
                    float g1[ROWS_PER_SG], u1[ROWS_PER_SG];
                    if (mode == 0) {
                        detail::rows_q8_0_t2<ROWS_PER_SG, SGS_PER_WG>(
                            shexp_gate_w, shexp_up_w, r_base, x0_ptr, x1_ptr, lid, g0, u0, g1, u1);
                    } else {
                        detail::rows_iq4xs_soa_t2<ROWS_PER_SG, SGS_PER_WG>(
                            h0.gate_ptrs[k0], h0.up_ptrs[k0], r_base, x0_ptr, x1_ptr, lid, g0, u0, g1, u1);
                    }
#pragma unroll
                    for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
                        const float rg0 = sycl::reduce_over_group(sg, g0[ri], sycl::plus<float>());
                        const float ru0 = sycl::reduce_over_group(sg, u0[ri], sycl::plus<float>());
                        const float rg1 = sycl::reduce_over_group(sg, g1[ri], sycl::plus<float>());
                        const float ru1 = sycl::reduce_over_group(sg, u1[ri], sycl::plus<float>());
                        if (lid == 0) {
                            const int idx = ri * SGS_PER_WG + sg_id;
                            slm_hid[idx]      = qwen4::gpu::silu_dev(rg0) * ru0;
                            slm_hid[32 + idx] = qwen4::gpu::silu_dev(rg1) * ru1;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                    if (sg_id == 0) {
                        BlockQ8_1 * dst0 = (mode == 0)
                            ? (shexp_hid_q8_out + 0 * WGS_PER_EXP + wg_blk)
                            : (hit_hid_q8_out + (0 * N_EXPERTS_USED + k0) * WGS_PER_EXP + wg_blk);
                        qwen4::gpu::quantize_block_q8_1_sg16(
                            sg, lid, slm_hid[lid * 2], slm_hid[lid * 2 + 1], dst0);
                    } else if (sg_id == 1) {
                        BlockQ8_1 * dst1 = (mode == 0)
                            ? (shexp_hid_q8_out + 1 * WGS_PER_EXP + wg_blk)
                            : (hit_hid_q8_out + (1 * N_EXPERTS_USED + k1) * WGS_PER_EXP + wg_blk);
                        qwen4::gpu::quantize_block_q8_1_sg16(
                            sg, lid, slm_hid[32 + lid * 2], slm_hid[32 + lid * 2 + 1], dst1);
                    }
                } else {
                    float g[ROWS_PER_SG], u[ROWS_PER_SG];
                    const uint8_t * gp = (mode == 2) ? h0.gate_ptrs[k0] : h1.gate_ptrs[k1];
                    const uint8_t * up = (mode == 2) ? h0.up_ptrs[k0]   : h1.up_ptrs[k1];
                    detail::rows_iq4xs_soa_t1<ROWS_PER_SG, SGS_PER_WG>(
                        gp, up, r_base, x0_ptr, lid, g, u);
#pragma unroll
                    for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
                        const float rg = sycl::reduce_over_group(sg, g[ri], sycl::plus<float>());
                        const float ru = sycl::reduce_over_group(sg, u[ri], sycl::plus<float>());
                        if (lid == 0) {
                            slm_hid[ri * SGS_PER_WG + sg_id] = qwen4::gpu::silu_dev(rg) * ru;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                    if (sg_id == 0) {
                        BlockQ8_1 * dst = (mode == 2)
                            ? (hit_hid_q8_out + (0 * N_EXPERTS_USED + k0) * WGS_PER_EXP + wg_blk)
                            : (hit_hid_q8_out + (1 * N_EXPERTS_USED + k1) * WGS_PER_EXP + wg_blk);
                        qwen4::gpu::quantize_block_q8_1_sg16(
                            sg, lid, slm_hid[lid * 2], slm_hid[lid * 2 + 1], dst);
                    }
                }
            });
    });
}

// ============================================================================
// 2. Coalesced SoA MoE Hit Down (verify2, NT=2, weight-sharing)
//    No SPLIT_K, no SLM, no group_barrier!
//    1 SG = GS rows (each lane loads 1x uint4 -> 256 B contiguous burst/row).
// ============================================================================
template <int WG = 256, int GS = 1, bool SHEXP_SOA = false, bool LOWREG = false>
inline void launch_moe_hit_down_soa_t2(
        sycl::queue & q,
        const uint8_t * shexp_down_w,
        const BlockQ8_1 * shexp_hid_q8,
        const float * gate_logit_ptr,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * hit_hid_q8,
        float * block_out) {
    static_assert(WG % SG_SIZE == 0 && GS >= 1 && (D_MODEL % ((WG / SG_SIZE) * GS) == 0));
    constexpr int RWG = WG / SG_SIZE;
    constexpr int N_WG = D_MODEL / (RWG * GS);
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32;   // 16
    constexpr int SHEXP_BLKS   = D_FF_SHEXP / 32; // 16
    constexpr size_t SHEXP_DOWN_ROW_BYTES = SHEXP_BLKS * 36u;
    const size_t sd_off = SHEXP_SOA ? qwen4::gpu::q8soa::soa_d_offset(D_FF_SHEXP, D_MODEL) : 0;

    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(N_WG) * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
            const int lid      = static_cast<int>(sg.get_local_id()[0]);
            const int32_t r0   = (static_cast<int32_t>(item.get_group(0)) * RWG + sg_in_wg) * GS;

            const DeviceHitPlan & h0 = plan[0];
            const DeviceHitPlan & h1 = plan[1];

            // 1. Shared expert (Q8_0 SoA uint4 coalesced or legacy AoS 36B/blk)
            float sa0[GS]{}, sa1[GS]{};
            if constexpr (SHEXP_SOA) {
                const sycl::half * d_p = reinterpret_cast<const sycl::half *>(shexp_down_w + sd_off);
                const BlockQ8_1 * sx0 = shexp_hid_q8;
                const BlockQ8_1 * sx1 = shexp_hid_q8 + SHEXP_BLKS;
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int v = s * 16 + lid, b = v >> 1, hb = v & 1;
                    const sycl::int4 xv0 = *reinterpret_cast<const sycl::int4 *>(sx0[b].qs + hb * 4);
                    const sycl::int4 xv1 = *reinterpret_cast<const sycl::int4 *>(sx1[b].qs + hb * 4);
                    const float x0d = sx0[b].d, x1d = sx1[b].d;
#pragma unroll
                    for (int g = 0; g < GS; ++g) {
                        const size_t r = static_cast<size_t>(r0 + g);
                        const sycl::uint4 qv = reinterpret_cast<const sycl::uint4 *>(shexp_down_w + r * D_FF_SHEXP)[v];
                        const float wd = static_cast<float>(d_p[r * SHEXP_BLKS + b]);
                        int32_t d0 = dp4a(static_cast<int32_t>(qv.x()), xv0.x(), 0);
                        d0 = dp4a(static_cast<int32_t>(qv.y()), xv0.y(), d0);
                        d0 = dp4a(static_cast<int32_t>(qv.z()), xv0.z(), d0);
                        d0 = dp4a(static_cast<int32_t>(qv.w()), xv0.w(), d0);
                        int32_t d1 = dp4a(static_cast<int32_t>(qv.x()), xv1.x(), 0);
                        d1 = dp4a(static_cast<int32_t>(qv.y()), xv1.y(), d1);
                        d1 = dp4a(static_cast<int32_t>(qv.z()), xv1.z(), d1);
                        d1 = dp4a(static_cast<int32_t>(qv.w()), xv1.w(), d1);
                        sa0[g] = sycl::fma(wd * x0d, static_cast<float>(d0), sa0[g]);
                        sa1[g] = sycl::fma(wd * x1d, static_cast<float>(d1), sa1[g]);
                    }
                }
            } else {
                const int blk_in_sg = lid >> 2;
                const int q_pair    = lid & 3;
                const BlockQ8_1 * sx0 = shexp_hid_q8;
                const BlockQ8_1 * sx1 = shexp_hid_q8 + SHEXP_BLKS;
                for (int b4 = 0; b4 < (SHEXP_BLKS >> 2); ++b4) {
                    const int b = b4 * 4 + blk_in_sg;
                    const BlockQ8_1 & xb0 = sx0[b];
                    const BlockQ8_1 & xb1 = sx1[b];
                    const int32_t x0q0 = xb0.qs[q_pair * 2 + 0], x0q1 = xb0.qs[q_pair * 2 + 1];
                    const int32_t x1q0 = xb1.qs[q_pair * 2 + 0], x1q1 = xb1.qs[q_pair * 2 + 1];
                    const float   x0d  = xb0.d, x1d = xb1.d;
#pragma unroll
                    for (int g = 0; g < GS; ++g) {
                        const uint8_t * p = shexp_down_w + static_cast<size_t>(r0 + g) * SHEXP_DOWN_ROW_BYTES
                                          + static_cast<size_t>(b) * 36u;
                        const float   wd  = f16u(rd32(p), 0);
                        const int32_t wq0 = static_cast<int32_t>(rd32(p + 4 + q_pair * 8));
                        const int32_t wq1 = static_cast<int32_t>(rd32(p + 8 + q_pair * 8));
                        sa0[g] = sycl::fma(wd * x0d, static_cast<float>(dp4a(wq1, x0q1, dp4a(wq0, x0q0, 0))), sa0[g]);
                        sa1[g] = sycl::fma(wd * x1d, static_cast<float>(dp4a(wq1, x1q1, dp4a(wq0, x1q0, 0))), sa1[g]);
                    }
                }
            }
            const float sh_sc0 = qwen4::gpu::sigmoid_dev(gate_logit_ptr[0]);
            const float sh_sc1 = qwen4::gpu::sigmoid_dev(gate_logit_ptr[N_EXPERTS + 1]);
            float tot0[GS], tot1[GS];
#pragma unroll
            for (int g = 0; g < GS; ++g) {
                tot0[g] = sh_sc0 * sa0[g];
                tot1[g] = sh_sc1 * sa1[g];
            }

            // 2. Routed experts (Q4_K SoA): deduplicate between h0 and h1
            const int b  = lid >> 3; // 0..1
            const int qi = lid & 7;  // 0..7
            const int c  = qi >> 1;  // 0..3
            const int h  = qi & 1;   // 0..1
            uint32_t done1_mask = 0u;

            for (int k0 = 0; k0 < h0.hit_count; ++k0) {
                const uint8_t * dp = h0.down_ptrs[k0];
                int k1 = -1;
                for (int j = 0; j < h1.hit_count; ++j) {
                    if (h1.down_ptrs[j] == dp) { k1 = j; break; }
                }
                const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(dp);
                const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(dp + EXP_DOWN_QS_BYTES);
                const BlockQ8_1 * xk0 = hit_hid_q8 + (0 * N_EXPERTS_USED + k0) * BLKS_PER_EXP + b * 8;
                const float w0 = h0.weights[k0];

                if (k1 >= 0) {
                    done1_mask |= (1u << k1);
                    const BlockQ8_1 * xk1 = hit_hid_q8 + (1 * N_EXPERTS_USED + k1) * BLKS_PER_EXP + b * 8;
                    const float w1 = h1.weights[k1];
                    if constexpr (LOWREG) {
#pragma unroll
                        for (int g = 0; g < GS; ++g) {
                            const size_t r = static_cast<size_t>(r0 + g);
                            float ea0, ea1;
                            detail::q4k_soa_eval_two_lr(qs_p[r * 16u + lid], mt_p[r * 2u + b], xk0, xk1, c, h, ea0, ea1);
                            tot0[g] = sycl::fma(w0, ea0, tot0[g]);
                            tot1[g] = sycl::fma(w1, ea1, tot1[g]);
                        }
                    } else {
                        int32_t x0l[4], x0h[4], x1l[4], x1h[4];
                        float x0ld, x0ls, x0hd, x0hs, x1ld, x1ls, x1hd, x1hs;
                        detail::load_q8_half(xk0[c * 2 + 0], h, x0l, x0ld, x0ls);
                        detail::load_q8_half(xk0[c * 2 + 1], h, x0h, x0hd, x0hs);
                        detail::load_q8_half(xk1[c * 2 + 0], h, x1l, x1ld, x1ls);
                        detail::load_q8_half(xk1[c * 2 + 1], h, x1h, x1hd, x1hs);
#pragma unroll
                        for (int g = 0; g < GS; ++g) {
                            const size_t r = static_cast<size_t>(r0 + g);
                            float ea0, ea1;
                            detail::q4k_soa_eval_two(qs_p[r * 16u + lid], mt_p[r * 2u + b],
                                                     x0l, x0h, x0ld, x0ls, x0hd, x0hs,
                                                     x1l, x1h, x1ld, x1ls, x1hd, x1hs,
                                                     c, ea0, ea1);
                            tot0[g] = sycl::fma(w0, ea0, tot0[g]);
                            tot1[g] = sycl::fma(w1, ea1, tot1[g]);
                        }
                    }
                } else {
                    if constexpr (LOWREG) {
#pragma unroll
                        for (int g = 0; g < GS; ++g) {
                            const size_t r = static_cast<size_t>(r0 + g);
                            tot0[g] = sycl::fma(w0, detail::q4k_soa_eval_one_lr(qs_p[r * 16u + lid], mt_p[r * 2u + b], xk0, c, h), tot0[g]);
                        }
                    } else {
                        int32_t x0l[4], x0h[4];
                        float x0ld, x0ls, x0hd, x0hs;
                        detail::load_q8_half(xk0[c * 2 + 0], h, x0l, x0ld, x0ls);
                        detail::load_q8_half(xk0[c * 2 + 1], h, x0h, x0hd, x0hs);
#pragma unroll
                        for (int g = 0; g < GS; ++g) {
                            const size_t r = static_cast<size_t>(r0 + g);
                            tot0[g] = sycl::fma(w0, detail::q4k_soa_eval_one(qs_p[r * 16u + lid], mt_p[r * 2u + b], x0l, x0h, x0ld, x0ls, x0hd, x0hs, c), tot0[g]);
                        }
                    }
                }
            }

            for (int k1 = 0; k1 < h1.hit_count; ++k1) {
                if (done1_mask & (1u << k1)) continue;
                const uint8_t * dp = h1.down_ptrs[k1];
                const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(dp);
                const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(dp + EXP_DOWN_QS_BYTES);
                const BlockQ8_1 * xk1 = hit_hid_q8 + (1 * N_EXPERTS_USED + k1) * BLKS_PER_EXP + b * 8;
                const float w1 = h1.weights[k1];
                if constexpr (LOWREG) {
#pragma unroll
                    for (int g = 0; g < GS; ++g) {
                        const size_t r = static_cast<size_t>(r0 + g);
                        tot1[g] = sycl::fma(w1, detail::q4k_soa_eval_one_lr(qs_p[r * 16u + lid], mt_p[r * 2u + b], xk1, c, h), tot1[g]);
                    }
                } else {
                    int32_t x1l[4], x1h[4];
                    float x1ld, x1ls, x1hd, x1hs;
                    detail::load_q8_half(xk1[c * 2 + 0], h, x1l, x1ld, x1ls);
                    detail::load_q8_half(xk1[c * 2 + 1], h, x1h, x1hd, x1hs);
#pragma unroll
                    for (int g = 0; g < GS; ++g) {
                        const size_t r = static_cast<size_t>(r0 + g);
                        tot1[g] = sycl::fma(w1, detail::q4k_soa_eval_one(qs_p[r * 16u + lid], mt_p[r * 2u + b], x1l, x1h, x1ld, x1ls, x1hd, x1hs, c), tot1[g]);
                    }
                }
            }

#pragma unroll
            for (int g = 0; g < GS; ++g) {
                const float s0 = sycl::reduce_over_group(sg, tot0[g], sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, tot1[g], sycl::plus<float>());
                if (lid == 0) {
                    block_out[0 * D_MODEL + r0 + g] = s0;
                    block_out[1 * D_MODEL + r0 + g] = s1;
                }
            }
        });
}

// ============================================================================
// 3. Single-token (NT=1) SoA MoE Hit Gate+Up & Down (for non-MTP / fallback)
// ============================================================================
template <int WG = 256>
inline void launch_moe_hit_gate_up_soa_t1(
        sycl::queue & q,
        const uint8_t * shexp_gate_w,
        const uint8_t * shexp_up_w,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * shexp_hid_q8_out,
        BlockQ8_1 * hit_hid_q8_out) {
    static_assert(WG == 128 || WG == 256 || WG == 512, "WG must be 128, 256, or 512");
    constexpr int SGS_PER_WG  = WG / SG_SIZE;
    constexpr int ROWS_PER_SG = 32 / SGS_PER_WG;
    constexpr int WGS_PER_EXP = D_FF_EXP / 32;
    constexpr int N_GROUPS    = 1 + N_EXPERTS_USED; // 9

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_hid(sycl::range<1>(32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N_GROUPS * WGS_PER_EXP) * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int group  = static_cast<int>(item.get_group(0));
                const int wg_grp = group / WGS_PER_EXP;
                const int wg_blk = group % WGS_PER_EXP;
                const DeviceHitPlan & h0 = plan[0];
                const int k0 = wg_grp - 1;
                if (k0 >= 0 && k0 >= h0.hit_count) return;

                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = static_cast<int>(sg.get_local_id()[0]);
                const int32_t r_base = wg_blk * 32 + sg_id;

                float g[ROWS_PER_SG], u[ROWS_PER_SG];
                if (wg_grp == 0) {
                    detail::rows_q8_0_t1<ROWS_PER_SG, SGS_PER_WG>(
                        shexp_gate_w, shexp_up_w, r_base, x_q8, lid, g, u);
                } else {
                    detail::rows_iq4xs_soa_t1<ROWS_PER_SG, SGS_PER_WG>(
                        h0.gate_ptrs[k0], h0.up_ptrs[k0], r_base, x_q8, lid, g, u);
                }
#pragma unroll
                for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
                    const float rg = sycl::reduce_over_group(sg, g[ri], sycl::plus<float>());
                    const float ru = sycl::reduce_over_group(sg, u[ri], sycl::plus<float>());
                    if (lid == 0) {
                        slm_hid[ri * SGS_PER_WG + sg_id] = qwen4::gpu::silu_dev(rg) * ru;
                    }
                }
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    BlockQ8_1 * dst = (wg_grp == 0)
                        ? (shexp_hid_q8_out + wg_blk)
                        : (hit_hid_q8_out + k0 * WGS_PER_EXP + wg_blk);
                    qwen4::gpu::quantize_block_q8_1_sg16(
                        sg, lid, slm_hid[lid * 2], slm_hid[lid * 2 + 1], dst);
                }
            });
    });
}

template <int WG = 256, int GS = 1, bool SHEXP_SOA = false, bool LOWREG = false>
inline void launch_moe_hit_down_soa_t1(
        sycl::queue & q,
        const uint8_t * shexp_down_w,
        const BlockQ8_1 * shexp_hid_q8,
        const float * gate_logit_ptr,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * hit_hid_q8,
        float * block_out) {
    static_assert(WG % SG_SIZE == 0 && GS >= 1 && (D_MODEL % ((WG / SG_SIZE) * GS) == 0));
    constexpr int RWG = WG / SG_SIZE;
    constexpr int N_WG = D_MODEL / (RWG * GS);
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32;
    constexpr int SHEXP_BLKS   = D_FF_SHEXP / 32;
    constexpr size_t SHEXP_DOWN_ROW_BYTES = SHEXP_BLKS * 36u;

    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(N_WG) * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
            const int lid      = static_cast<int>(sg.get_local_id()[0]);
            const int32_t r0   = (static_cast<int32_t>(item.get_group(0)) * RWG + sg_in_wg) * GS;
            const DeviceHitPlan & h0 = plan[0];

            float sa0[GS]{};
            if constexpr (SHEXP_SOA) {
                const size_t sd_off = qwen4::gpu::q8soa::soa_d_offset(D_FF_SHEXP, D_MODEL);
                const sycl::half * d_p = reinterpret_cast<const sycl::half *>(shexp_down_w + sd_off);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int v = s * 16 + lid, b = v >> 1, hb = v & 1;
                    const sycl::int4 xv0 = *reinterpret_cast<const sycl::int4 *>(shexp_hid_q8[b].qs + hb * 4);
                    const float x0d = shexp_hid_q8[b].d;
#pragma unroll
                    for (int g = 0; g < GS; ++g) {
                        const size_t r = static_cast<size_t>(r0 + g);
                        const sycl::uint4 qv = reinterpret_cast<const sycl::uint4 *>(shexp_down_w + r * D_FF_SHEXP)[v];
                        const float wd = static_cast<float>(d_p[r * SHEXP_BLKS + b]);
                        int32_t d0 = dp4a(static_cast<int32_t>(qv.x()), xv0.x(), 0);
                        d0 = dp4a(static_cast<int32_t>(qv.y()), xv0.y(), d0);
                        d0 = dp4a(static_cast<int32_t>(qv.z()), xv0.z(), d0);
                        d0 = dp4a(static_cast<int32_t>(qv.w()), xv0.w(), d0);
                        sa0[g] = sycl::fma(wd * x0d, static_cast<float>(d0), sa0[g]);
                    }
                }
            } else {
                const int blk_in_sg = lid >> 2;
                const int q_pair    = lid & 3;
                for (int b4 = 0; b4 < (SHEXP_BLKS >> 2); ++b4) {
                    const int b = b4 * 4 + blk_in_sg;
                    const BlockQ8_1 & xb0 = shexp_hid_q8[b];
                    const int32_t x0q0 = xb0.qs[q_pair * 2 + 0], x0q1 = xb0.qs[q_pair * 2 + 1];
                    const float   x0d  = xb0.d;
#pragma unroll
                    for (int g = 0; g < GS; ++g) {
                        const uint8_t * p = shexp_down_w + static_cast<size_t>(r0 + g) * SHEXP_DOWN_ROW_BYTES
                                          + static_cast<size_t>(b) * 36u;
                        const float   wd  = f16u(rd32(p), 0);
                        const int32_t wq0 = static_cast<int32_t>(rd32(p + 4 + q_pair * 8));
                        const int32_t wq1 = static_cast<int32_t>(rd32(p + 8 + q_pair * 8));
                        sa0[g] = sycl::fma(wd * x0d, static_cast<float>(dp4a(wq1, x0q1, dp4a(wq0, x0q0, 0))), sa0[g]);
                    }
                }
            }
            const float sh_sc0 = qwen4::gpu::sigmoid_dev(gate_logit_ptr[0]);
            float tot0[GS];
#pragma unroll
            for (int g = 0; g < GS; ++g) tot0[g] = sh_sc0 * sa0[g];

            const int b  = lid >> 3;
            const int qi = lid & 7;
            const int c  = qi >> 1;
            const int h  = qi & 1;

            for (int k0 = 0; k0 < h0.hit_count; ++k0) {
                const uint8_t * dp = h0.down_ptrs[k0];
                const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(dp);
                const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(dp + EXP_DOWN_QS_BYTES);
                const BlockQ8_1 * xk0 = hit_hid_q8 + k0 * BLKS_PER_EXP + b * 8;
                int32_t x0l[4], x0h[4];
                float x0ld, x0ls, x0hd, x0hs;
                detail::load_q8_half(xk0[c * 2 + 0], h, x0l, x0ld, x0ls);
                detail::load_q8_half(xk0[c * 2 + 1], h, x0h, x0hd, x0hs);
                const float w0 = h0.weights[k0];
#pragma unroll
                for (int g = 0; g < GS; ++g) {
                    const size_t r = static_cast<size_t>(r0 + g);
                    const sycl::uint4 q   = qs_p[r * 16u + static_cast<size_t>(lid)];
                    const sycl::uint4 hdr = mt_p[r * 2u  + static_cast<size_t>(b)];
                    const float ea0 = detail::q4k_soa_eval_one(
                        q, hdr, x0l, x0h, x0ld, x0ls, x0hd, x0hs, c);
                    tot0[g] = sycl::fma(w0, ea0, tot0[g]);
                }
            }

#pragma unroll
            for (int g = 0; g < GS; ++g) {
                const float s0 = sycl::reduce_over_group(sg, tot0[g], sycl::plus<float>());
                if (lid == 0) block_out[r0 + g] = s0;
            }
        });
}

// ============================================================================
// 5. Coalesced SoA MoE Hit Gate/Up (verify4, NT=4, SIMD decode_iq4_xs_word, gate-then-up)
// ============================================================================
template <int WG = 256>
inline void launch_moe_hit_gate_up_soa_t4(
        sycl::queue & q,
        const uint8_t * shexp_gate_w,
        const uint8_t * shexp_up_w,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * shexp_hid_q8_out,
        BlockQ8_1 * hit_hid_q8_out) {
    static_assert(WG == 256 || WG == 512);
    constexpr int SGS_PER_WG  = WG / SG_SIZE;
    constexpr int ROWS_PER_SG = 32 / SGS_PER_WG;
    constexpr int WGS_PER_EXP = D_FF_EXP / 32;            // 16
    constexpr int N_GROUPS    = 1 + 4 * N_EXPERTS_USED;   // 33
    constexpr int X_BLKS      = D_MODEL / 32;             // 64

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_hid(sycl::range<1>(4 * 32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N_GROUPS * WGS_PER_EXP) * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int group  = static_cast<int>(item.get_group(0));
                const int wg_grp = group / WGS_PER_EXP;
                const int wg_blk = group % WGS_PER_EXP;
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG_SIZE;
                const int lid    = static_cast<int>(sg.get_local_id()[0]);
                const int32_t r_base = wg_blk * 32 + sg_id;

                int k_of[4] = {-1, -1, -1, -1};
                const bool is_shexp = (wg_grp == 0);
                const uint8_t * gp_sel = nullptr;
                const uint8_t * up_sel = nullptr;
                if (is_shexp) {
                    k_of[0] = k_of[1] = k_of[2] = k_of[3] = 0;
                } else {
                    const int t_own = (wg_grp - 1) / N_EXPERTS_USED;
                    const int k_own = (wg_grp - 1) % N_EXPERTS_USED;
                    if (k_own >= plan[t_own].hit_count) return;
                    gp_sel = plan[t_own].gate_ptrs[k_own];
                    up_sel = plan[t_own].up_ptrs[k_own];
                    for (int tp = 0; tp < t_own; ++tp) {
                        for (int j = 0; j < plan[tp].hit_count; ++j) {
                            if (plan[tp].gate_ptrs[j] == gp_sel) return;
                        }
                    }
                    k_of[t_own] = k_own;
                    for (int tn = t_own + 1; tn < 4; ++tn) {
                        for (int j = 0; j < plan[tn].hit_count; ++j) {
                            if (plan[tn].gate_ptrs[j] == gp_sel) { k_of[tn] = j; break; }
                        }
                    }
                }

                float g_acc[4][ROWS_PER_SG]{}, u_acc[4][ROWS_PER_SG]{};
                if (is_shexp) {
                    constexpr int NB4 = (D_MODEL / 32) >> 2;
                    constexpr size_t Q8_ROW_BYTES = (D_MODEL / 32) * 36u;
                    const int blk_in_sg = lid >> 2, q_pair = lid & 3;
                    for (int b4 = 0; b4 < NB4; ++b4) {
                        const int b = b4 * 4 + blk_in_sg;
#pragma unroll
                        for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
                            const int32_t row = r_base + ri * SGS_PER_WG;
                            const uint8_t * gb = shexp_gate_w + static_cast<size_t>(row) * Q8_ROW_BYTES + static_cast<size_t>(b) * 36u;
                            const uint8_t * ub = shexp_up_w   + static_cast<size_t>(row) * Q8_ROW_BYTES + static_cast<size_t>(b) * 36u;
                            const float gd = f16u(rd32(gb), 0);
                            const float ud = f16u(rd32(ub), 0);
                            const int32_t gq0 = static_cast<int32_t>(rd32(gb + 4 + q_pair * 8));
                            const int32_t gq1 = static_cast<int32_t>(rd32(gb + 8 + q_pair * 8));
                            const int32_t uq0 = static_cast<int32_t>(rd32(ub + 4 + q_pair * 8));
                            const int32_t uq1 = static_cast<int32_t>(rd32(ub + 8 + q_pair * 8));
#pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                const BlockQ8_1 & xb = x_q8[t * X_BLKS + b];
                                const int32_t xq0 = xb.qs[q_pair * 2 + 0], xq1 = xb.qs[q_pair * 2 + 1];
                                g_acc[t][ri] = sycl::fma(gd * xb.d, static_cast<float>(dp4a(gq0, xq0, dp4a(gq1, xq1, 0))), g_acc[t][ri]);
                                u_acc[t][ri] = sycl::fma(ud * xb.d, static_cast<float>(dp4a(uq0, xq0, dp4a(uq1, xq1, 0))), u_acc[t][ri]);
                            }
                        }
                    }
                } else {
                    const sycl::uint4 * g_qs = reinterpret_cast<const sycl::uint4 *>(gp_sel);
                    const sycl::uint2 * g_hd = reinterpret_cast<const sycl::uint2 *>(gp_sel + EXP_IQ4XS_QS_BYTES);
                    const sycl::uint4 * u_qs = reinterpret_cast<const sycl::uint4 *>(up_sel);
                    const sycl::uint2 * u_hd = reinterpret_cast<const sycl::uint2 *>(up_sel + EXP_IQ4XS_QS_BYTES);
                    const int b_lo = lid >> 3, ib = lid & 7;
                    auto dot_decoded = [](const sycl::uint4 & q, const BlockQ8_1 & xb) -> int32_t {
                        const sycl::uint2 d0 = decode_iq4_xs_word(q.x());
                        const sycl::uint2 d1 = decode_iq4_xs_word(q.y());
                        const sycl::uint2 d2 = decode_iq4_xs_word(q.z());
                        const sycl::uint2 d3 = decode_iq4_xs_word(q.w());
                        const int32_t * xq = xb.qs;
                        int32_t s = dp4a(static_cast<int32_t>(d0.x()), xq[0], 0);
                        s = dp4a(static_cast<int32_t>(d0.y()), xq[4], s);
                        s = dp4a(static_cast<int32_t>(d1.x()), xq[1], s);
                        s = dp4a(static_cast<int32_t>(d1.y()), xq[5], s);
                        s = dp4a(static_cast<int32_t>(d2.x()), xq[2], s);
                        s = dp4a(static_cast<int32_t>(d2.y()), xq[6], s);
                        s = dp4a(static_cast<int32_t>(d3.x()), xq[3], s);
                        return dp4a(static_cast<int32_t>(d3.y()), xq[7], s);
                    };
                    // Decode gate then up separately so decoded weight words never coexist
                    for (int b2 = 0; b2 < 4; ++b2) {
                        const int b = b2 * 2 + b_lo;
                        const int x_off = b * 8 + ib;
#pragma unroll
                        for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
                            const size_t r = static_cast<size_t>(r_base + ri * SGS_PER_WG);
                            const size_t q_idx = r * 64u + static_cast<size_t>(b2) * 16u + static_cast<size_t>(lid);
                            const size_t h_idx = r * 8u + static_cast<size_t>(b);
                            const sycl::uint4 gq = g_qs[q_idx];
                            const float gdl = detail::iq4xs_scale(g_hd[h_idx], ib);
                            const sycl::uint2 d0 = decode_iq4_xs_word(gq.x());
                            const sycl::uint2 d1 = decode_iq4_xs_word(gq.y());
                            const sycl::uint2 d2 = decode_iq4_xs_word(gq.z());
                            const sycl::uint2 d3 = decode_iq4_xs_word(gq.w());
                            for (int t = 0; t < 4; ++t) {
                                if (k_of[t] < 0) continue;
                                const BlockQ8_1 & xb = x_q8[t * X_BLKS + x_off];
                                const int32_t * xq = xb.qs;
                                int32_t s = dp4a(static_cast<int32_t>(d0.x()), xq[0], 0);
                                s = dp4a(static_cast<int32_t>(d0.y()), xq[4], s);
                                s = dp4a(static_cast<int32_t>(d1.x()), xq[1], s);
                                s = dp4a(static_cast<int32_t>(d1.y()), xq[5], s);
                                s = dp4a(static_cast<int32_t>(d2.x()), xq[2], s);
                                s = dp4a(static_cast<int32_t>(d2.y()), xq[6], s);
                                s = dp4a(static_cast<int32_t>(d3.x()), xq[3], s);
                                s = dp4a(static_cast<int32_t>(d3.y()), xq[7], s);
                                g_acc[t][ri] = sycl::fma(gdl * xb.d, static_cast<float>(s), g_acc[t][ri]);
                            }
                        }
                    }
                    for (int b2 = 0; b2 < 4; ++b2) {
                        const int b = b2 * 2 + b_lo;
                        const int x_off = b * 8 + ib;
#pragma unroll
                        for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
                            const size_t r = static_cast<size_t>(r_base + ri * SGS_PER_WG);
                            const size_t q_idx = r * 64u + static_cast<size_t>(b2) * 16u + static_cast<size_t>(lid);
                            const size_t h_idx = r * 8u + static_cast<size_t>(b);
                            const sycl::uint4 uq = u_qs[q_idx];
                            const float udl = detail::iq4xs_scale(u_hd[h_idx], ib);
                            const sycl::uint2 d0 = decode_iq4_xs_word(uq.x());
                            const sycl::uint2 d1 = decode_iq4_xs_word(uq.y());
                            const sycl::uint2 d2 = decode_iq4_xs_word(uq.z());
                            const sycl::uint2 d3 = decode_iq4_xs_word(uq.w());
                            for (int t = 0; t < 4; ++t) {
                                if (k_of[t] < 0) continue;
                                const BlockQ8_1 & xb = x_q8[t * X_BLKS + x_off];
                                const int32_t * xq = xb.qs;
                                int32_t s = dp4a(static_cast<int32_t>(d0.x()), xq[0], 0);
                                s = dp4a(static_cast<int32_t>(d0.y()), xq[4], s);
                                s = dp4a(static_cast<int32_t>(d1.x()), xq[1], s);
                                s = dp4a(static_cast<int32_t>(d1.y()), xq[5], s);
                                s = dp4a(static_cast<int32_t>(d2.x()), xq[2], s);
                                s = dp4a(static_cast<int32_t>(d2.y()), xq[6], s);
                                s = dp4a(static_cast<int32_t>(d3.x()), xq[3], s);
                                s = dp4a(static_cast<int32_t>(d3.y()), xq[7], s);
                                u_acc[t][ri] = sycl::fma(udl * xb.d, static_cast<float>(s), u_acc[t][ri]);
                            }
                        }
                    }
                    (void)dot_decoded;
                }

                for (int t = 0; t < 4; ++t) {
                    if (k_of[t] < 0) continue;
#pragma unroll
                    for (int ri = 0; ri < ROWS_PER_SG; ++ri) {
                        const float rg = sycl::reduce_over_group(sg, g_acc[t][ri], sycl::plus<float>());
                        const float ru = sycl::reduce_over_group(sg, u_acc[t][ri], sycl::plus<float>());
                        if (lid == 0) {
                            slm_hid[t * 32 + ri * SGS_PER_WG + sg_id] = qwen4::gpu::silu_dev(rg) * ru;
                        }
                    }
                }
                sycl::group_barrier(item.get_group());
                if (sg_id < 4 && k_of[sg_id] >= 0) {
                    BlockQ8_1 * dst = is_shexp
                        ? (shexp_hid_q8_out + sg_id * WGS_PER_EXP + wg_blk)
                        : (hit_hid_q8_out + (sg_id * N_EXPERTS_USED + k_of[sg_id]) * WGS_PER_EXP + wg_blk);
                    qwen4::gpu::quantize_block_q8_1_sg16(
                        sg, lid, slm_hid[sg_id * 32 + lid * 2], slm_hid[sg_id * 32 + lid * 2 + 1], dst);
                }
            });
    });
}

// ============================================================================
// 6. Coalesced SoA MoE Hit Down (verify4, NT=4, SLM-deduped, GS=2)
// ============================================================================
template <int WG = 256, bool SHEXP_SOA = true, int GS = 2>
inline void launch_moe_hit_down_soa_t4(
        sycl::queue & q,
        const uint8_t * shexp_down_w,
        const BlockQ8_1 * shexp_hid_q8,
        const float * gate_logit_ptr,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * hit_hid_q8,
        float * block_out) {
    static_assert(WG % SG_SIZE == 0 && (D_MODEL % ((WG / SG_SIZE) * GS) == 0));
    constexpr int RWG = WG / SG_SIZE;
    constexpr int N_WG = D_MODEL / (RWG * GS);
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32;
    constexpr int SHEXP_BLKS   = D_FF_SHEXP / 32;
    constexpr size_t SHEXP_DOWN_ROW_BYTES = SHEXP_BLKS * 36u;
    constexpr int MAX_UNIQ = 4 * N_EXPERTS_USED;
    const size_t sd_off = SHEXP_SOA ? qwen4::gpu::q8soa::soa_d_offset(D_FF_SHEXP, D_MODEL) : 0;

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<uintptr_t, 1> slm_dp(sycl::range<1>(MAX_UNIQ), h);
        sycl::local_accessor<int32_t, 1>   slm_k(sycl::range<1>(MAX_UNIQ * 4), h);
        sycl::local_accessor<float, 1>     slm_w(sycl::range<1>(MAX_UNIQ * 4), h);
        sycl::local_accessor<int32_t, 1>   slm_n(sycl::range<1>(1), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N_WG) * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int tid      = static_cast<int>(item.get_local_id(0));
                const int sg_in_wg = tid / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int32_t r0   = (static_cast<int32_t>(item.get_group(0)) * RWG + sg_in_wg) * GS;

                if (tid == 0) {
                    int32_t nu = 0;
                    for (int t = 0; t < 4; ++t) {
                        const int hc = plan[t].hit_count;
                        for (int k = 0; k < hc; ++k) {
                            const uintptr_t ptr = reinterpret_cast<uintptr_t>(plan[t].down_ptrs[k]);
                            int found = -1;
                            for (int u = 0; u < nu; ++u) {
                                if (slm_dp[u] == ptr) { found = u; break; }
                            }
                            if (found < 0) {
                                found = nu++;
                                slm_dp[found] = ptr;
                                slm_k[found * 4 + 0] = -1; slm_k[found * 4 + 1] = -1;
                                slm_k[found * 4 + 2] = -1; slm_k[found * 4 + 3] = -1;
                                slm_w[found * 4 + 0] = 0.f; slm_w[found * 4 + 1] = 0.f;
                                slm_w[found * 4 + 2] = 0.f; slm_w[found * 4 + 3] = 0.f;
                            }
                            slm_k[found * 4 + t] = k;
                            slm_w[found * 4 + t] = plan[t].weights[k];
                        }
                    }
                    slm_n[0] = nu;
                }
                sycl::group_barrier(item.get_group());

                float tot[GS][4]{};
                // 1. Shared expert (1x weight load per row for all 4 tokens)
                if constexpr (SHEXP_SOA) {
                    const sycl::half * d_p = reinterpret_cast<const sycl::half *>(shexp_down_w + sd_off);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int v = s * 16 + lid, b = v >> 1, hb = v & 1;
                        sycl::int4 xv[4];
                        float xd[4];
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const BlockQ8_1 & xb = shexp_hid_q8[t * SHEXP_BLKS + b];
                            xv[t] = *reinterpret_cast<const sycl::int4 *>(xb.qs + hb * 4);
                            xd[t] = xb.d;
                        }
#pragma unroll
                        for (int g = 0; g < GS; ++g) {
                            const int32_t r = r0 + g;
                            const sycl::uint4 qv = reinterpret_cast<const sycl::uint4 *>(shexp_down_w + static_cast<size_t>(r) * D_FF_SHEXP)[v];
                            const float wd = static_cast<float>(d_p[static_cast<size_t>(r) * SHEXP_BLKS + b]);
#pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                int32_t dt = dp4a(static_cast<int32_t>(qv.x()), xv[t].x(), 0);
                                dt = dp4a(static_cast<int32_t>(qv.y()), xv[t].y(), dt);
                                dt = dp4a(static_cast<int32_t>(qv.z()), xv[t].z(), dt);
                                dt = dp4a(static_cast<int32_t>(qv.w()), xv[t].w(), dt);
                                tot[g][t] = sycl::fma(wd * xd[t], static_cast<float>(dt), tot[g][t]);
                            }
                        }
                    }
                } else {
                    const int blk_in_sg = lid >> 2, q_pair = lid & 3;
                    for (int b4 = 0; b4 < (SHEXP_BLKS >> 2); ++b4) {
                        const int b = b4 * 4 + blk_in_sg;
#pragma unroll
                        for (int g = 0; g < GS; ++g) {
                            const uint8_t * blk = shexp_down_w + static_cast<size_t>(r0 + g) * SHEXP_DOWN_ROW_BYTES + b * 36u;
                            const float wd = f16u(rd32(blk), 0);
                            const int32_t q0 = static_cast<int32_t>(rd32(blk + 4 + q_pair * 8));
                            const int32_t q1 = static_cast<int32_t>(rd32(blk + 8 + q_pair * 8));
#pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                const BlockQ8_1 & xb = shexp_hid_q8[t * SHEXP_BLKS + b];
                                tot[g][t] = sycl::fma(wd * xb.d, static_cast<float>(dp4a(q0, xb.qs[q_pair * 2 + 0], dp4a(q1, xb.qs[q_pair * 2 + 1], 0))), tot[g][t]);
                            }
                        }
                    }
                }
                float sh_sc[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) sh_sc[t] = qwen4::gpu::sigmoid_dev(gate_logit_ptr[t * (N_EXPERTS + 1)]);
#pragma unroll
                for (int g = 0; g < GS; ++g) {
#pragma unroll
                    for (int t = 0; t < 4; ++t) tot[g][t] *= sh_sc[t];
                }

                // 2. Routed hit experts (single flat pass over SLM-deduped unique experts, GS rows per SG)
                const int b = lid >> 3, c = (lid >> 1) & 3, h_half = lid & 1;
                const int32_t nu = slm_n[0];
                for (int u = 0; u < nu; ++u) {
                    const uint8_t * dp = reinterpret_cast<const uint8_t *>(slm_dp[u]);
                    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(dp);
                    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(dp + EXP_DOWN_QS_BYTES);
                    const int k0 = slm_k[u * 4 + 0], k1 = slm_k[u * 4 + 1], k2 = slm_k[u * 4 + 2], k3 = slm_k[u * 4 + 3];
                    const float w0 = slm_w[u * 4 + 0], w1 = slm_w[u * 4 + 1], w2 = slm_w[u * 4 + 2], w3 = slm_w[u * 4 + 3];
#pragma unroll
                    for (int g = 0; g < GS; ++g) {
                        const size_t r = static_cast<size_t>(r0 + g);
                        const sycl::uint4 q   = qs_p[r * 16u + lid];
                        const sycl::uint4 hdr = mt_p[r * 2u + b];
                        if (k0 >= 0) tot[g][0] = sycl::fma(w0, detail::q4k_soa_eval_one_lr(q, hdr, hit_hid_q8 + (0 * N_EXPERTS_USED + k0) * BLKS_PER_EXP + b * 8, c, h_half), tot[g][0]);
                        if (k1 >= 0) tot[g][1] = sycl::fma(w1, detail::q4k_soa_eval_one_lr(q, hdr, hit_hid_q8 + (1 * N_EXPERTS_USED + k1) * BLKS_PER_EXP + b * 8, c, h_half), tot[g][1]);
                        if (k2 >= 0) tot[g][2] = sycl::fma(w2, detail::q4k_soa_eval_one_lr(q, hdr, hit_hid_q8 + (2 * N_EXPERTS_USED + k2) * BLKS_PER_EXP + b * 8, c, h_half), tot[g][2]);
                        if (k3 >= 0) tot[g][3] = sycl::fma(w3, detail::q4k_soa_eval_one_lr(q, hdr, hit_hid_q8 + (3 * N_EXPERTS_USED + k3) * BLKS_PER_EXP + b * 8, c, h_half), tot[g][3]);
                    }
                }

#pragma unroll
                for (int g = 0; g < GS; ++g) {
                    const int32_t r = r0 + g;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float sum = sycl::reduce_over_group(sg, tot[g][t], sycl::plus<float>());
                        if (lid == 0) block_out[t * D_MODEL + r] = sum;
                    }
                }
            });
    });
}

} // namespace qwen4::gpu::moesoa
