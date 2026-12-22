// ============================================================================
// hc_dec_fast.hpp -- High-bandwidth HC decode kernels (Q8_0 SoA hc_down +
// fused combine_rmsnorm_q8) and zero-stall PLE wait-copy kernel for A750.
//
// Targets:
//   1. launch_hc_combine_rmsnorm_q8_batch<NT, HC_WG>:
//      Drop-in upgrade for hcfast::launch_hc_combine_rmsnorm_f32_batch<NT>
//      with HC_WG=512 (default) that ALSO emits BlockQ8_1 xn_q8_out via
//      zero-SLM, zero-barrier 8-lane subgroup butterfly quantization.
//   2. launch_hc_down_q8_soa_t2<WG, TPR> & launch_hc_down_q8_soa_t1<WG, TPR>:
//      Coalesced sycl::uint4 + dp4a_ss Q8_0 SoA hc_down + silu + inject for
//      NT=2 / NT=1 (replaces legacy WG=256 AoS scalar-FMA launch_hc_down_f32_t2).
//      Saves 10.8 MB VRAM across 81 HC down matrices and raises effective
//      bandwidth from ~175 GB/s to ~340+ GB/s (-0.45 to -0.60 ms/step).
//   3. launch_hc_down_f32_t2_wg512:
//      AoS FP32 fallback (for QWEN4_NO_Q8_SOA=1) using WG=512 (GS=2) instead
//      of legacy WG=256 (GS=4).
//   4. launch_ple_wait_copy_t2:
//      Single-WG (256-thread) host-flag wait + float4 copy (16 KB) placed at
//      il == PLE_LAYER (Layer 1) to overlap Token 1 PLE O_DIRECT io_uring I/O
//      with Layer 0 GPU execution without multi-queue SYCL Graph barriers
//      (immune to NEG-010).
//
// Respects NEG-009: does NOT modify hc_up's 128-WG L2-cached path.
// ============================================================================
#pragma once
#include "hcfast.hpp"
#include "q8_soa.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstring>

namespace qwen4 { namespace gpu { namespace hcdec {

using fast::rd32;
using fast::static_for;
using fast::dp4a_ss;

// Helper: repack device-padded Q8_0 AoS (36 B/blk: [2B f16 d][2B pad][32B qs])
// into q8soa layout ([n_out * n_in B qs] + 64B-aligned [n_out * (n_in/32) f16 d]).
// For direct GGUF file upload (34 B/blk), use q8soa::repack_rows_aos_to_soa().
inline void repack_dev_q8_0_to_soa(const uint8_t * dev_aos, int32_t n_in, int32_t n_out,
                                   uint8_t * dst_soa) {
    const int32_t nb = n_in / 32;
    uint8_t * qs_dst = dst_soa;
    sycl::half * d_dst = reinterpret_cast<sycl::half *>(dst_soa + q8soa::soa_d_offset(n_in, n_out));
    for (int32_t r = 0; r < n_out; ++r) {
        const uint8_t * r_in = dev_aos + static_cast<size_t>(r) * static_cast<size_t>(nb) * 36;
        uint8_t * r_qs       = qs_dst + static_cast<size_t>(r) * static_cast<size_t>(n_in);
        sycl::half * r_d     = d_dst + static_cast<size_t>(r) * static_cast<size_t>(nb);
        for (int32_t b = 0; b < nb; ++b) {
            const uint8_t * bp = r_in + static_cast<size_t>(b) * 36;
            sycl::half d;
            std::memcpy(&d, bp, 2);
            r_d[b] = d;
            std::memcpy(r_qs + static_cast<size_t>(b) * 32, bp + 4, 32);
        }
    }
}

// ============================================================================
// 1. Fused combine + rmsnorm + optional host wait + Q8_1 quantization of xn
// ============================================================================
template <int NT = 2, int HC_WG = 512>
inline void launch_hc_combine_rmsnorm_q8_batch(
        sycl::queue & q,
        float * res_hc,
        const float * block_out,
        const float * extra_add,
        const float * inject,
        const float * norm_w,
        float * xn_out,
        BlockQ8_1 * xn_q8_out,
        const uint32_t * wait_flag = nullptr,
        uint32_t wait_bound = 0,
        uint32_t * spins_out = nullptr,
        uint32_t * tmo_out = nullptr,
        const DeviceHitPlan * plan = nullptr) {
    static_assert(HC_WG == 512 || HC_WG == 256, "HC_WG must be 256 or 512");
    constexpr int VECS = D_MODEL / (4 * HC_WG);
    constexpr int NSG  = HC_WG / SG_SIZE;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(NSG), h);
        sycl::local_accessor<uint32_t, 1> slm_flag(sycl::range<1>(1), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(NT * HC_MULT) * HC_WG, HC_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int g     = static_cast<int>(item.get_group(0));
                const int tok   = (NT == 1) ? 0 : (g / HC_MULT);
                const int s     = (NT == 1) ? g : (g % HC_MULT);
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;

                const bool needs_rows = !plan || plan[tok].miss_count > 0;
                const bool wait_for_rows = wait_flag && needs_rows;
                if (wait_for_rows) {
                    if (tid == 0) {
                        uint32_t i = 0;
                        uint32_t fv = 0u;
                        for (; i < wait_bound; ++i) {
                            fv = host_flag_load(wait_flag);
                            if (fv != 0u) break;
                        }
                        slm_flag[0] = fv;
                        if (s == 0 && (tok == 0 || (plan && plan[0].miss_count == 0))) {
                            if (spins_out) host_flag_store(spins_out, i + 1);
                            if (tmo_out)   host_flag_store(tmo_out, (i == wait_bound) ? 1u : 0u);
                        }
                    }
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                    sycl::group_barrier(item.get_group());
                }

                const size_t h_off = static_cast<size_t>(tok) * HC_DIM;
                const size_t m_off = static_cast<size_t>(tok) * D_MODEL;
                const size_t i_off = static_cast<size_t>(tok) * HC_MULT;
                float * __restrict__ rs       = res_hc + h_off + static_cast<size_t>(s) * D_MODEL;
                const float * __restrict__ nw = norm_w + static_cast<size_t>(s) * D_MODEL;
                float * __restrict__ xns      = xn_out + h_off + static_cast<size_t>(s) * D_MODEL;
                const float * bo              = block_out ? (block_out + m_off) : nullptr;
                const uint32_t fv             = wait_for_rows ? slm_flag[0] : 1u;
                const bool has_ea             = needs_rows && (bo != nullptr) && (extra_add != nullptr) &&
                                                ((fv == 1u) || ((fv & (2u << tok)) != 0u));
                const float * ea              = has_ea ? (extra_add + m_off) : nullptr;
                const float * inj             = inject ? (inject + i_off) : nullptr;
                const int32_t off             = 4 * VECS * tid;

                sycl::float4 r[VECS], w[VECS], b[VECS], eav[VECS];
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    r[e] = *reinterpret_cast<const sycl::float4 *>(rs + off + 4 * e);
                    w[e] = *reinterpret_cast<const sycl::float4 *>(nw + off + 4 * e);
                    if (bo) b[e] = *reinterpret_cast<const sycl::float4 *>(bo + off + 4 * e);
                    if (ea) eav[e] = *reinterpret_cast<const sycl::float4 *>(ea + off + 4 * e);
                });
                const float w_inj = (bo && inj) ? 2.0f * sigmoid_dev(inj[s]) : 0.0f;
                float sq = 0.0f;
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    static_for<4>([&](auto cc) {
                        constexpr int c = decltype(cc)::value;
                        float rv = r[e][c];
                        if (bo) {
                            float bv = b[e][c];
                            if (ea) bv += eav[e][c];
                            rv = sycl::fma(w_inj, bv, rv);
                            r[e][c] = rv;
                        }
                        sq = sycl::fma(rv, rv, sq);
                    });
                });
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                if (lid == 0) slm[sg_id] = sq;
                sycl::group_barrier(item.get_group());
                float tot = 0.0f;
                static_for<NSG>([&](auto ic) { tot += slm[decltype(ic)::value]; });
                const float inv = sycl::rsqrt(tot * (1.0f / static_cast<float>(D_MODEL)) + RMS_EPS);

                sycl::float4 xnv[VECS];
                static_for<VECS>([&](auto ec) {
                    constexpr int e = decltype(ec)::value;
                    if (bo) *reinterpret_cast<sycl::float4 *>(rs + off + 4 * e) = r[e];
                    static_for<4>([&](auto cc) {
                        constexpr int c = decltype(cc)::value;
                        xnv[e][c] = (r[e][c] * inv) * w[e][c];
                    });
                    *reinterpret_cast<sycl::float4 *>(xns + off + 4 * e) = xnv[e];
                });

                if (xn_q8_out) {
                    BlockQ8_1 * q8s = xn_q8_out + (h_off + static_cast<size_t>(s) * D_MODEL) / 32;
                    auto pack4 = [](sycl::float4 v, float inv_d, int32_t & qsum) -> int32_t {
                        int32_t q0 = static_cast<int32_t>(sycl::rint(v.x() * inv_d));
                        int32_t q1 = static_cast<int32_t>(sycl::rint(v.y() * inv_d));
                        int32_t q2 = static_cast<int32_t>(sycl::rint(v.z() * inv_d));
                        int32_t q3 = static_cast<int32_t>(sycl::rint(v.w() * inv_d));
                        q0 = sycl::clamp(q0, -127, 127);
                        q1 = sycl::clamp(q1, -127, 127);
                        q2 = sycl::clamp(q2, -127, 127);
                        q3 = sycl::clamp(q3, -127, 127);
                        qsum += q0 + q1 + q2 + q3;
                        const uint32_t u = (static_cast<uint32_t>(q0) & 0xFFu)
                                         | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
                                         | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
                                         | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
                        return static_cast<int32_t>(u);
                    };

                    if constexpr (HC_WG == 512) {
                        float amax = sycl::fmax(sycl::fmax(sycl::fabs(xnv[0].x()), sycl::fabs(xnv[0].y())),
                                                sycl::fmax(sycl::fabs(xnv[0].z()), sycl::fabs(xnv[0].w())));
                        amax = sycl::fmax(amax, sycl::select_from_group(sg, amax, lid ^ 1));
                        amax = sycl::fmax(amax, sycl::select_from_group(sg, amax, lid ^ 2));
                        amax = sycl::fmax(amax, sycl::select_from_group(sg, amax, lid ^ 4));
                        const float d = amax * (1.0f / 127.0f);
                        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                        int32_t qsum = 0;
                        const int32_t p = pack4(xnv[0], inv_d, qsum);
                        qsum += sycl::select_from_group(sg, qsum, lid ^ 1);
                        qsum += sycl::select_from_group(sg, qsum, lid ^ 2);
                        qsum += sycl::select_from_group(sg, qsum, lid ^ 4);
                        const int blk_idx = sg_id * 2 + (lid >> 3);
                        const int q_idx   = lid & 7;
                        BlockQ8_1 * dst = q8s + blk_idx;
                        dst->qs[q_idx] = p;
                        if (q_idx == 0) {
                            dst->d = d;
                            dst->s = d * static_cast<float>(qsum);
                        }
                    } else {
                        float amax0 = sycl::fmax(sycl::fmax(sycl::fabs(xnv[0].x()), sycl::fabs(xnv[0].y())),
                                                 sycl::fmax(sycl::fabs(xnv[0].z()), sycl::fabs(xnv[0].w())));
                        float amax1 = sycl::fmax(sycl::fmax(sycl::fabs(xnv[1].x()), sycl::fabs(xnv[1].y())),
                                                 sycl::fmax(sycl::fabs(xnv[1].z()), sycl::fabs(xnv[1].w())));
                        float amax = sycl::fmax(amax0, amax1);
                        amax = sycl::fmax(amax, sycl::select_from_group(sg, amax, lid ^ 1));
                        amax = sycl::fmax(amax, sycl::select_from_group(sg, amax, lid ^ 2));
                        const float d = amax * (1.0f / 127.0f);
                        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                        int32_t qsum = 0;
                        const int32_t p0 = pack4(xnv[0], inv_d, qsum);
                        const int32_t p1 = pack4(xnv[1], inv_d, qsum);
                        qsum += sycl::select_from_group(sg, qsum, lid ^ 1);
                        qsum += sycl::select_from_group(sg, qsum, lid ^ 2);
                        const int blk_idx = sg_id * 4 + (lid >> 2);
                        const int q_idx   = (lid & 3) * 2;
                        BlockQ8_1 * dst = q8s + blk_idx;
                        dst->qs[q_idx]     = p0;
                        dst->qs[q_idx + 1] = p1;
                        if (q_idx == 0) {
                            dst->d = d;
                            dst->s = d * static_cast<float>(qsum);
                        }
                    }
                }
            });
    });
}

// ============================================================================
// 2. Q8_0 SoA + dp4a_ss hc_down (NT = 2 and NT = 1)
// ============================================================================
template <int WG = 256, int TPR = 8>
inline void launch_hc_down_q8_soa_t2(
        sycl::queue & q,
        const uint8_t * w_down_soa,
        int32_t down_rows,
        bool has_inject,
        const BlockQ8_1 * xn_q8_0,
        const BlockQ8_1 * xn_q8_1,
        float * lo_silu0,
        float * lo_silu1,
        float * inject_out0,
        float * inject_out1) {
    constexpr int SG    = 16;
    constexpr int K     = HC_DIM;                    // 8192
    constexpr int NB    = K / 32;                    // 256
    constexpr int RWG   = WG / (TPR * SG);
    constexpr int STEPS = (K / 16) / (TPR * SG);     // 32 / TPR
    static_assert((K / 16) % (TPR * SG) == 0 && WG % (TPR * SG) == 0 && RWG >= 1);

    const size_t n_wg = (static_cast<size_t>(down_rows) + RWG - 1) / RWG;
    const uint8_t * qs_plane   = w_down_soa;
    const sycl::half * d_plane = reinterpret_cast<const sycl::half *>(w_down_soa + q8soa::soa_d_offset(K, down_rows));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(RWG * TPR * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wg * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = item.get_sub_group();
                const int lz       = static_cast<int>(item.get_local_id(0));
                const int lid      = lz & 15;
                const int sg_in_wg = lz >> 4;
                const int local_r  = sg_in_wg / TPR;
                const int tpr      = sg_in_wg % TPR;
                const int row      = static_cast<int>(item.get_group(0)) * RWG + local_r;

                float a0 = 0.0f, a1 = 0.0f;
                if (row < down_rows) {
                    const sycl::uint4 * row_qs = reinterpret_cast<const sycl::uint4 *>(
                        qs_plane + static_cast<size_t>(row) * K);
                    const sycl::half * row_d = d_plane + static_cast<size_t>(row) * NB;

                    sycl::uint4 qw[STEPS];
                    float sc[STEPS];
                    static_for<STEPS>([&](auto sc_i) {
                        constexpr int s = decltype(sc_i)::value;
                        const int v_idx = (tpr * STEPS + s) * SG + lid;
                        qw[s] = row_qs[v_idx];
                        sc[s] = static_cast<float>(row_d[v_idx >> 1]);
                    });
                    static_for<STEPS>([&](auto sc_i) {
                        constexpr int s = decltype(sc_i)::value;
                        const int v_idx  = (tpr * STEPS + s) * SG + lid;
                        const int blk    = v_idx >> 1;
                        const int half_b = v_idx & 1;
                        const sycl::int4 xv0 = *reinterpret_cast<const sycl::int4 *>(xn_q8_0[blk].qs + half_b * 4);
                        const sycl::int4 xv1 = *reinterpret_cast<const sycl::int4 *>(xn_q8_1[blk].qs + half_b * 4);
                        int32_t d0 = dp4a_ss(static_cast<int32_t>(qw[s].x()), xv0.x(), 0);
                        d0 = dp4a_ss(static_cast<int32_t>(qw[s].y()), xv0.y(), d0);
                        d0 = dp4a_ss(static_cast<int32_t>(qw[s].z()), xv0.z(), d0);
                        d0 = dp4a_ss(static_cast<int32_t>(qw[s].w()), xv0.w(), d0);
                        int32_t d1 = dp4a_ss(static_cast<int32_t>(qw[s].x()), xv1.x(), 0);
                        d1 = dp4a_ss(static_cast<int32_t>(qw[s].y()), xv1.y(), d1);
                        d1 = dp4a_ss(static_cast<int32_t>(qw[s].z()), xv1.z(), d1);
                        d1 = dp4a_ss(static_cast<int32_t>(qw[s].w()), xv1.w(), d1);
                        a0 = sycl::fma(sc[s] * xn_q8_0[blk].d, static_cast<float>(d0), a0);
                        a1 = sycl::fma(sc[s] * xn_q8_1[blk].d, static_cast<float>(d1), a1);
                    });
                    a0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                    a1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                }
                if (lid == 0) {
                    slm[(local_r * TPR + tpr) * 2 + 0] = a0;
                    slm[(local_r * TPR + tpr) * 2 + 1] = a1;
                }
                sycl::group_barrier(item.get_group());
                if (tpr == 0 && lid == 0 && row < down_rows) {
                    float s0 = 0.0f, s1 = 0.0f;
                    static_for<TPR>([&](auto tc) {
                        constexpr int t = decltype(tc)::value;
                        s0 += slm[(local_r * TPR + t) * 2 + 0];
                        s1 += slm[(local_r * TPR + t) * 2 + 1];
                    });
                    const float v0 = s0 * (1.0f / static_cast<float>(HC_MULT));
                    const float v1 = s1 * (1.0f / static_cast<float>(HC_MULT));
                    if (row < HC_LOW_RANK) {
                        lo_silu0[row] = silu_dev(v0);
                        lo_silu1[row] = silu_dev(v1);
                    } else if (has_inject && inject_out0 && inject_out1) {
                        inject_out0[row - HC_LOW_RANK] = v0;
                        inject_out1[row - HC_LOW_RANK] = v1;
                    }
                }
            });
    });
}

// NT = 4 Q8_0 SoA + dp4a_ss hc_down (1x weight load for verify4)
template <int WG = 256, int TPR = 8>
inline void launch_hc_down_q8_soa_t4(
        sycl::queue & q,
        const uint8_t * w_down_soa,
        int32_t down_rows,
        bool has_inject,
        const BlockQ8_1 * xn_q8_base,
        float * lo_silu_base,
        float * inject_out_base) {
    constexpr int SG    = 16;
    constexpr int K     = HC_DIM;                    // 8192
    constexpr int NB    = K / 32;                    // 256
    constexpr int RWG   = WG / (TPR * SG);
    constexpr int STEPS = (K / 16) / (TPR * SG);     // 32 / TPR
    static_assert((K / 16) % (TPR * SG) == 0 && WG % (TPR * SG) == 0 && RWG >= 1);

    const size_t n_wg = (static_cast<size_t>(down_rows) + RWG - 1) / RWG;
    const uint8_t * qs_plane   = w_down_soa;
    const sycl::half * d_plane = reinterpret_cast<const sycl::half *>(w_down_soa + q8soa::soa_d_offset(K, down_rows));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(RWG * TPR * 4), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wg * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = item.get_sub_group();
                const int lz       = static_cast<int>(item.get_local_id(0));
                const int lid      = lz & 15;
                const int sg_in_wg = lz >> 4;
                const int local_r  = sg_in_wg / TPR;
                const int tpr      = sg_in_wg % TPR;
                const int row      = static_cast<int>(item.get_group(0)) * RWG + local_r;

                float a[4] = {0.f, 0.f, 0.f, 0.f};
                if (row < down_rows) {
                    const sycl::uint4 * row_qs = reinterpret_cast<const sycl::uint4 *>(
                        qs_plane + static_cast<size_t>(row) * K);
                    const sycl::half * row_d = d_plane + static_cast<size_t>(row) * NB;
                    static_for<STEPS>([&](auto sc_i) {
                        constexpr int s = decltype(sc_i)::value;
                        const int v_idx  = (tpr * STEPS + s) * SG + lid;
                        const int blk    = v_idx >> 1;
                        const int half_b = v_idx & 1;
                        const sycl::uint4 qw = row_qs[v_idx];
                        const float sc = static_cast<float>(row_d[blk]);
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const BlockQ8_1 & xb = xn_q8_base[t * NB + blk];
                            const sycl::int4 xv = *reinterpret_cast<const sycl::int4 *>(xb.qs + half_b * 4);
                            int32_t d = dp4a_ss(static_cast<int32_t>(qw.x()), xv.x(), 0);
                            d = dp4a_ss(static_cast<int32_t>(qw.y()), xv.y(), d);
                            d = dp4a_ss(static_cast<int32_t>(qw.z()), xv.z(), d);
                            d = dp4a_ss(static_cast<int32_t>(qw.w()), xv.w(), d);
                            a[t] = sycl::fma(sc * xb.d, static_cast<float>(d), a[t]);
                        }
                    });
#pragma unroll
                    for (int t = 0; t < 4; ++t) a[t] = sycl::reduce_over_group(sg, a[t], sycl::plus<float>());
                }
                if (lid == 0) {
#pragma unroll
                    for (int t = 0; t < 4; ++t) slm[(local_r * TPR + tpr) * 4 + t] = a[t];
                }
                sycl::group_barrier(item.get_group());
                if (tpr == 0 && lid == 0 && row < down_rows) {
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        float sum = 0.0f;
                        static_for<TPR>([&](auto tc) {
                            sum += slm[(local_r * TPR + decltype(tc)::value) * 4 + t];
                        });
                        const float v = sum * (1.0f / static_cast<float>(HC_MULT));
                        if (row < HC_LOW_RANK) lo_silu_base[t * HC_LOW_RANK + row] = silu_dev(v);
                        else if (has_inject && inject_out_base) inject_out_base[t * HC_MULT + (row - HC_LOW_RANK)] = v;
                    }
                }
            });
    });
}

template <int WG = 256, int TPR = 8>
inline void launch_hc_down_q8_soa_t1(
        sycl::queue & q,
        const uint8_t * w_down_soa,
        int32_t down_rows,
        bool has_inject,
        const BlockQ8_1 * xn_q8,
        float * lo_silu,
        float * inject_out) {
    constexpr int SG    = 16;
    constexpr int K     = HC_DIM;
    constexpr int NB    = K / 32;
    constexpr int RWG   = WG / (TPR * SG);
    constexpr int STEPS = (K / 16) / (TPR * SG);
    static_assert((K / 16) % (TPR * SG) == 0 && WG % (TPR * SG) == 0 && RWG >= 1);

    const size_t n_wg = (static_cast<size_t>(down_rows) + RWG - 1) / RWG;
    const uint8_t * qs_plane   = w_down_soa;
    const sycl::half * d_plane = reinterpret_cast<const sycl::half *>(w_down_soa + q8soa::soa_d_offset(K, down_rows));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(RWG * TPR), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wg * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = item.get_sub_group();
                const int lz       = static_cast<int>(item.get_local_id(0));
                const int lid      = lz & 15;
                const int sg_in_wg = lz >> 4;
                const int local_r  = sg_in_wg / TPR;
                const int tpr      = sg_in_wg % TPR;
                const int row      = static_cast<int>(item.get_group(0)) * RWG + local_r;

                float a0 = 0.0f;
                if (row < down_rows) {
                    const sycl::uint4 * row_qs = reinterpret_cast<const sycl::uint4 *>(
                        qs_plane + static_cast<size_t>(row) * K);
                    const sycl::half * row_d = d_plane + static_cast<size_t>(row) * NB;

                    sycl::uint4 qw[STEPS];
                    float sc[STEPS];
                    static_for<STEPS>([&](auto sc_i) {
                        constexpr int s = decltype(sc_i)::value;
                        const int v_idx = (tpr * STEPS + s) * SG + lid;
                        qw[s] = row_qs[v_idx];
                        sc[s] = static_cast<float>(row_d[v_idx >> 1]);
                    });
                    static_for<STEPS>([&](auto sc_i) {
                        constexpr int s = decltype(sc_i)::value;
                        const int v_idx  = (tpr * STEPS + s) * SG + lid;
                        const int blk    = v_idx >> 1;
                        const int half_b = v_idx & 1;
                        const sycl::int4 xv = *reinterpret_cast<const sycl::int4 *>(xn_q8[blk].qs + half_b * 4);
                        int32_t d0 = dp4a_ss(static_cast<int32_t>(qw[s].x()), xv.x(), 0);
                        d0 = dp4a_ss(static_cast<int32_t>(qw[s].y()), xv.y(), d0);
                        d0 = dp4a_ss(static_cast<int32_t>(qw[s].z()), xv.z(), d0);
                        d0 = dp4a_ss(static_cast<int32_t>(qw[s].w()), xv.w(), d0);
                        a0 = sycl::fma(sc[s] * xn_q8[blk].d, static_cast<float>(d0), a0);
                    });
                    a0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                }
                if (lid == 0) slm[local_r * TPR + tpr] = a0;
                sycl::group_barrier(item.get_group());
                if (tpr == 0 && lid == 0 && row < down_rows) {
                    float s0 = 0.0f;
                    static_for<TPR>([&](auto tc) { s0 += slm[local_r * TPR + decltype(tc)::value]; });
                    const float v0 = s0 * (1.0f / static_cast<float>(HC_MULT));
                    if (row < HC_LOW_RANK) {
                        lo_silu[row] = silu_dev(v0);
                    } else if (has_inject && inject_out) {
                        inject_out[row - HC_LOW_RANK] = v0;
                    }
                }
            });
    });
}

// ============================================================================
// 3. AoS FP32 fallback with HC_WG = 512 (GS = 2) for QWEN4_NO_Q8_SOA=1
// ============================================================================
inline void launch_hc_down_f32_t2_wg512(
        sycl::queue & q,
        const uint8_t * w_down_inject,
        int32_t down_rows,
        bool has_inject,
        const float * xn0,
        const float * xn1,
        float * lo_silu0,
        float * lo_silu1,
        float * inject_out0,
        float * inject_out1) {
    constexpr int HC_WG = 512;
    constexpr int TPR   = HC_WG / SG_SIZE;           // 32
    constexpr int GS    = HC_DIM / 32 / (4 * TPR);   // 2
    constexpr size_t Q8_ROW_BYTES = (HC_DIM / 32) * 36;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm0(sycl::range<1>(TPR), h);
        sycl::local_accessor<float, 1> slm1(sycl::range<1>(TPR), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(down_rows) * HC_WG, HC_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t row = static_cast<int32_t>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int tpr   = tid / SG_SIZE;
                const int lid   = tid % SG_SIZE;
                const int m     = lid >> 2;
                const int qq    = lid & 3;
                const uint8_t * base = w_down_inject + static_cast<size_t>(row) * Q8_ROW_BYTES;

                uint32_t v[GS][3];
                static_for<GS>([&](auto sc) {
                    constexpr int s = decltype(sc)::value;
                    const int32_t blk = 4 * s + m;
                    const uint8_t * bp = base + static_cast<size_t>(tpr * 4 * GS + blk) * 36;
                    v[s][0] = rd32(bp + 4 + 8 * qq);
                    v[s][1] = rd32(bp + 8 + 8 * qq);
                    v[s][2] = rd32(bp);
                });

                float acc0 = 0.0f, acc1 = 0.0f;
                static_for<GS>([&](auto sc) {
                    constexpr int s = decltype(sc)::value;
                    const int32_t blk = 4 * s + m;
                    const int32_t xoff = (tpr * 4 * GS + blk) * 32 + 8 * qq;
                    const auto * x0 = reinterpret_cast<const sycl::float4 *>(xn0 + xoff);
                    const auto * x1 = reinterpret_cast<const sycl::float4 *>(xn1 + xoff);
                    const sycl::float4 lo0 = x0[0], hi0 = x0[1];
                    const sycl::float4 lo1 = x1[0], hi1 = x1[1];
                    float t0 = 0.0f, t1 = 0.0f;
                    static_for<4>([&](auto ic) {
                        constexpr int i = decltype(ic)::value;
                        const float w0 = static_cast<int8_t>(v[s][0] >> (8 * i));
                        const float w1 = static_cast<int8_t>(v[s][1] >> (8 * i));
                        t0 = sycl::fma(w0, lo0[i], t0);
                        t1 = sycl::fma(w0, lo1[i], t1);
                        t0 = sycl::fma(w1, hi0[i], t0);
                        t1 = sycl::fma(w1, hi1[i], t1);
                    });
                    const float scale = load_f16_from_u32(v[s][2], 0);
                    acc0 = sycl::fma(scale, t0, acc0);
                    acc1 = sycl::fma(scale, t1, acc1);
                });

                auto reduce_row = [&](float acc) {
                    float a = acc + sycl::select_from_group(sg, acc, lid ^ 1);
                    a += sycl::select_from_group(sg, a, lid ^ 2);
                    return sycl::reduce_over_group(sg, (qq == 0) ? a : 0.0f, sycl::plus<float>());
                };
                const float tot0 = reduce_row(acc0);
                if (lid == 0) slm0[tpr] = tot0;
                const float tot1 = reduce_row(acc1);
                if (lid == 0) slm1[tpr] = tot1;
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    float sum0 = 0.0f, sum1 = 0.0f;
                    static_for<TPR>([&](auto ic) {
                        sum0 += slm0[decltype(ic)::value];
                        sum1 += slm1[decltype(ic)::value];
                    });
                    const float val0 = sum0 * (1.0f / static_cast<float>(HC_MULT));
                    const float val1 = sum1 * (1.0f / static_cast<float>(HC_MULT));
                    if (row < HC_LOW_RANK) {
                        lo_silu0[row] = silu_dev(val0);
                        lo_silu1[row] = silu_dev(val1);
                    } else if (has_inject && inject_out0 && inject_out1) {
                        inject_out0[row - HC_LOW_RANK] = val0;
                        inject_out1[row - HC_LOW_RANK] = val1;
                    }
                }
            });
    });
}

// ============================================================================
// 4. Zero-stall PLE wait + copy kernel (placed at il == PLE_LAYER = 1)
// ============================================================================
inline void launch_ple_wait_copy_t2(
        sycl::queue & q,
        float * d_ple_emb,
        const float * h_v_ple_pin,
        const uint32_t * h_v_ple_flag,
        uint32_t wait_bound,
        uint32_t * spins_out = nullptr,
        uint32_t * tmo_out = nullptr) {
    constexpr int WG = 256;
    constexpr int TOTAL_F4 = (2 * PLE_EMB_DIM) / 4; // 1024 float4
    constexpr int F4_PER_T = TOTAL_F4 / WG;         // 4
    static_assert(TOTAL_F4 % WG == 0);
    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int tid = static_cast<int>(item.get_local_id(0));
                if (tid == 0 && h_v_ple_flag) {
                    uint32_t i = 0;
                    for (; i < wait_bound; ++i) {
                        if (host_flag_load(h_v_ple_flag) != 0u) break;
                    }
                    if (spins_out) host_flag_store(spins_out, i + 1);
                    if (tmo_out)   host_flag_store(tmo_out, (i == wait_bound) ? 1u : 0u);
                }
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                sycl::group_barrier(item.get_group());
                const auto * src = reinterpret_cast<const sycl::float4 *>(h_v_ple_pin);
                auto * dst       = reinterpret_cast<sycl::float4 *>(d_ple_emb);
                static_for<F4_PER_T>([&](auto kc) {
                    constexpr int k = decltype(kc)::value;
                    dst[k * WG + tid] = src[k * WG + tid];
                });
            });
    });
}

inline void launch_ple_wait_copy_t4(
        sycl::queue & q,
        float * d_ple_emb,
        const float * h_v_ple_pin,
        const uint32_t * h_v_ple_flag,
        uint32_t wait_bound) {
    constexpr int WG = 256;
    constexpr int TOTAL_F4 = (4 * PLE_EMB_DIM) / 4; // 2048 float4
    constexpr int F4_PER_T = TOTAL_F4 / WG;         // 8
    static_assert(TOTAL_F4 % WG == 0);
    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int tid = static_cast<int>(item.get_local_id(0));
                if (tid == 0 && h_v_ple_flag) {
                    for (uint32_t i = 0; i < wait_bound; ++i) {
                        if (host_flag_load(h_v_ple_flag) != 0u) break;
                    }
                }
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                sycl::group_barrier(item.get_group());
                const auto * src = reinterpret_cast<const sycl::float4 *>(h_v_ple_pin);
                auto * dst       = reinterpret_cast<sycl::float4 *>(d_ple_emb);
                static_for<F4_PER_T>([&](auto kc) {
                    constexpr int k = decltype(kc)::value;
                    dst[k * WG + tid] = src[k * WG + tid];
                });
            });
    });
}

} } } // namespace qwen4::gpu::hcdec
