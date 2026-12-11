// ============================================================================
// q5k_soa_fused.hpp -- Single-launch fused Q5_K SoA (attn_qkv_gate) + Q8_0
// (ssm_beta_alpha) NT=2 GEMV kernel for GDN layers on Intel Arc A750.
//
// Eliminates the extra kernel launch & barrier overhead observed in NEG-009
// when splitting launch_gdn_qkvz_ba_q8_t2_fast into two separate graph nodes:
//   - Workgroups [0, QKV_WGS): attn_qkv_gate (12,288 rows, Q5_K SoA, WG=256, GS=1 -> 768 WGs)
//   - Workgroups [QKV_WGS, QKV_WGS + BA_WGS): ssm_beta_alpha (64 rows, Q8_0, 16 rows/WG -> 4 WGs)
// Both branches share the same BlockQ8_1 activation buffer x_q8 (2 tokens),
// use zero SLM, and branch uniformly at workgroup granularity.
// ============================================================================
#pragma once

#include "q45k_soa.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace qwen4::gpu::q45ksoa {

template <int K = D_MODEL, int WG = 256, int GS = 1>
inline void launch_gdn_qkvz_ba_q5k_soa_t2(
    sycl::queue & q,
    const uint8_t * qkvz_soa,
    const uint8_t * ba_w,
    const BlockQ8_1 * x_q8,
    float * qkvz_out /* 2 x qkvz_rows (default 12288) */,
    float * ba_out   /* 2 x ba_rows   (default 64)    */,
    int32_t qkvz_rows = SSM_QKV_GATE_ROWS,
    int32_t ba_rows   = 2 * SSM_DT_RANK) {
    static_assert(K % 256 == 0 && (K / 256) % 4 == 0 && WG % 16 == 0 && GS >= 1,
                  "K must be a multiple of 1024, WG a multiple of 16, and GS >= 1");
    constexpr int SG     = 16;
    constexpr int NB_Q5K = K / 256;
    constexpr int NB_Q8  = K / fast::Dec2Q8_0::KBLK; // K / 32
    constexpr int XNB    = K / 32;
    constexpr int RWG    = WG / SG; // 16 subgroups (rows for GS=1 / BA) per WG

    const int qkv_wgs      = (qkvz_rows + RWG * GS - 1) / (RWG * GS);
    const int ba_wgs       = (ba_rows + RWG - 1) / RWG;
    const size_t total_wgs = static_cast<size_t>(qkv_wgs + ba_wgs);

    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(qkvz_soa);
    const sycl::uint2 * qh_p = reinterpret_cast<const sycl::uint2 *>(qkvz_soa + q5k_soa_qh_off(K, qkvz_rows));
    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(qkvz_soa + q5k_soa_meta_off(K, qkvz_rows));

    const BlockQ8_1 * x0 = x_q8;
    const BlockQ8_1 * x1 = x_q8 + XNB;

    q.parallel_for(sycl::nd_range<1>(total_wgs * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int wg       = static_cast<int>(item.get_group(0));
            const int lid      = static_cast<int>(sg.get_local_id()[0]);
            const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG;
            const int bi0      = lid >> 2;
            const int qi       = lid & 3;

            if (wg < qkv_wgs) {
                // ---- Branch 1: attn_qkv_gate (Q5_K SoA, coalesced uint4/uint2) ----
                const int r0 = (wg * RWG + sg_in_wg) * GS;
                float s0[GS]{}, s1[GS]{};
                for (int b0 = 0; b0 < NB_Q5K; b0 += 4) {
                    const int b = b0 + bi0;
                    const BlockQ8_1 * bx0 = x0 + b * 8;
                    const BlockQ8_1 * bx1 = x1 + b * 8;
#pragma unroll
                    for (int g = 0; g < GS; ++g) {
                        const int r = r0 + g;
                        if (r < qkvz_rows) {
                            const size_t rb = static_cast<size_t>(r) * NB_Q5K + b;
                            const sycl::uint4 q0 = qs_p[rb * 8 + qi * 2 + 0];
                            const sycl::uint4 q1 = qs_p[rb * 8 + qi * 2 + 1];
                            const sycl::uint2 h  = qh_p[rb * 4 + qi];
                            const sycl::uint4 mt = mt_p[rb];
                            uint32_t v[14] = {
                                q0.x(), q0.y(), q0.z(), q0.w(),
                                q1.x(), q1.y(), q1.z(), q1.w(),
                                h.x(),  h.y(),
                                mt.x(), mt.y(), mt.z(), mt.w()
                            };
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
                    if (lid == 0 && r < qkvz_rows) {
                        qkvz_out[r] = a0;
                        qkvz_out[static_cast<size_t>(qkvz_rows) + r] = a1;
                    }
                }
            } else {
                // ---- Branch 2: ssm_beta_alpha (Q8_0, 1 row per subgroup -> 16 rows/WG) ----
                const int r = (wg - qkv_wgs) * RWG + sg_in_wg;
                float s0 = 0.0f, s1 = 0.0f;
                if (r < ba_rows) {
                    const uint8_t * row_w = ba_w + static_cast<size_t>(r) * NB_Q8 * fast::Dec2Q8_0::BLK_BYTES;
                    for (int b0 = 0; b0 < NB_Q8; b0 += 4) {
                        const int b = b0 + bi0;
                        const uint8_t * blk = row_w + static_cast<size_t>(b) * fast::Dec2Q8_0::BLK_BYTES;
                        uint32_t v[fast::Dec2Q8_0::NLOAD];
                        fast::Dec2Q8_0::load(blk, qi, v);
                        float o[2];
                        fast::Dec2Q8_0::compute2(v, blk, qi, x0 + b, x1 + b, o);
                        s0 += o[0];
                        s1 += o[1];
                    }
                }
                const float a0 = sycl::reduce_over_group(sg, s0, sycl::plus<float>());
                const float a1 = sycl::reduce_over_group(sg, s1, sycl::plus<float>());
                if (lid == 0 && r < ba_rows) {
                    ba_out[r] = a0;
                    ba_out[static_cast<size_t>(ba_rows) + r] = a1;
                }
            }
        });
}

} // namespace qwen4::gpu::q45ksoa
