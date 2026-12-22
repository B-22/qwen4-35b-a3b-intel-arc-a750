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

// NT = 4 fused Q5_K SoA attn_qkv_gate + Q8_0 ssm_beta_alpha (1x weight load for verify4).
template <int K, int WG = 256>
inline void launch_gdn_qkvz_ba_q5k_soa_t4(
    sycl::queue & q,
    const uint8_t * qkvz_soa,
    const uint8_t * ba_w,
    const BlockQ8_1 * x_q8,
    float * qkvz_out,
    float * ba_out,
    int32_t qkvz_rows = SSM_QKV_GATE_ROWS,
    int32_t ba_rows   = 2 * SSM_DT_RANK) {
    static_assert(K % 256 == 0 && (K / 256) % 4 == 0 && WG % 16 == 0);
    constexpr int SG     = 16;
    constexpr int NB_Q5K = K / 256;
    constexpr int NB_Q8  = K / fast::Dec2Q8_0::KBLK;
    constexpr int XNB    = K / 32;
    constexpr int RWG    = WG / SG;
    const int qkv_wgs      = (qkvz_rows + RWG - 1) / RWG;
    const int ba_wgs       = (ba_rows + RWG - 1) / RWG;
    const size_t total_wgs = static_cast<size_t>(qkv_wgs + ba_wgs);
    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(qkvz_soa);
    const sycl::uint2 * qh_p = reinterpret_cast<const sycl::uint2 *>(qkvz_soa + q5k_soa_qh_off(K, qkvz_rows));
    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(qkvz_soa + q5k_soa_meta_off(K, qkvz_rows));

    q.parallel_for(sycl::nd_range<1>(total_wgs * WG, WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int wg       = static_cast<int>(item.get_group(0));
            const int lid      = static_cast<int>(sg.get_local_id()[0]);
            const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG;
            const int bi0      = lid >> 2;
            const int qi       = lid & 3;
            if (wg < qkv_wgs) {
                const int r = wg * RWG + sg_in_wg;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;
                if (r < qkvz_rows) {
                    for (int b0 = 0; b0 < NB_Q5K; b0 += 4) {
                        const int b = b0 + bi0;
                        const size_t rb = static_cast<size_t>(r) * NB_Q5K + b;
                        const sycl::uint2 h  = qh_p[rb * 4 + qi];
                        const sycl::uint4 mt = mt_p[rb];
                        const float d = fast::load_f16(mt.x(), 0), dmin = fast::load_f16(mt.x(), 16);
                        const uint32_t ms0 = mt.y(), ms1 = mt.z(), ms2 = mt.w();
                        float lm0 = 0.0f, lm1 = 0.0f, lm2 = 0.0f, lm3 = 0.0f;
                        fast::static_for<4>([&](auto ac) {
                            constexpr int a = decltype(ac)::value;
                            constexpr int jl = 2 * a, jh = jl + 1;
                            int scl, mnl, sch, mnh;
                            fast::k4_scale_min<jl>(ms0, ms1, ms2, scl, mnl);
                            fast::k4_scale_min<jh>(ms0, ms1, ms2, sch, mnh);
                            const sycl::uint4 qv = qs_p[rb * 8 + qi * 2 + (a >> 1)];
                            const uint32_t qs0 = (a & 1) ? qv.z() : qv.x();
                            const uint32_t qs1 = (a & 1) ? qv.w() : qv.y();
                            const uint32_t hb0 = (h.x() >> (2 * a)) & 0x01010101u;
                            const uint32_t hb1 = (h.x() >> (2 * a + 1)) & 0x01010101u;
                            const uint32_t hc0 = (h.y() >> (2 * a)) & 0x01010101u;
                            const uint32_t hc1 = (h.y() >> (2 * a + 1)) & 0x01010101u;
                            const int32_t qlo0 = static_cast<int32_t>((qs0 & 0x0F0F0F0Fu) | (hb0 << 4));
                            const int32_t qlo1 = static_cast<int32_t>((qs1 & 0x0F0F0F0Fu) | (hc0 << 4));
                            const int32_t qhi0 = static_cast<int32_t>(((qs0 >> 4) & 0x0F0F0F0Fu) | (hb1 << 4));
                            const int32_t qhi1 = static_cast<int32_t>(((qs1 >> 4) & 0x0F0F0F0Fu) | (hc1 << 4));
                            const float cl = d * static_cast<float>(scl), ch = d * static_cast<float>(sch);
                            auto acc_tok = [&](int tok, float & st, float & mnt) {
                                const BlockQ8_1 * xt = x_q8 + tok * XNB + b * 8;
                                const sycl::uint2 xl = *reinterpret_cast<const sycl::uint2 *>(&xt[jl].qs[2 * qi]);
                                const sycl::uint2 xh = *reinterpret_cast<const sycl::uint2 *>(&xt[jh].qs[2 * qi]);
                                const int32_t il = fast::dp4a_ss(qlo0, xl.x(), fast::dp4a_ss(qlo1, xl.y(), 0));
                                const int32_t ih = fast::dp4a_ss(qhi0, xh.x(), fast::dp4a_ss(qhi1, xh.y(), 0));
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
                if (lid == 0 && r < qkvz_rows) {
                    qkvz_out[r] = a0;
                    qkvz_out[static_cast<size_t>(qkvz_rows) + r] = a1;
                    qkvz_out[2 * static_cast<size_t>(qkvz_rows) + r] = a2;
                    qkvz_out[3 * static_cast<size_t>(qkvz_rows) + r] = a3;
                }
            } else {
                const int r = (wg - qkv_wgs) * RWG + sg_in_wg;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                if (r < ba_rows) {
                    const uint8_t * row_w = ba_w + static_cast<size_t>(r) * NB_Q8 * fast::Dec2Q8_0::BLK_BYTES;
                    for (int b0 = 0; b0 < NB_Q8; b0 += 4) {
                        const int b = b0 + bi0;
                        const uint8_t * blk = row_w + static_cast<size_t>(b) * fast::Dec2Q8_0::BLK_BYTES;
                        uint32_t v[fast::Dec2Q8_0::NLOAD];
                        fast::Dec2Q8_0::load(blk, qi, v);
                        float o01[2], o23[2];
                        fast::Dec2Q8_0::compute2(v, blk, qi, x_q8 + b, x_q8 + XNB + b, o01);
                        fast::Dec2Q8_0::compute2(v, blk, qi, x_q8 + 2 * XNB + b, x_q8 + 3 * XNB + b, o23);
                        s0 += o01[0]; s1 += o01[1]; s2 += o23[0]; s3 += o23[1];
                    }
                }
                const float a0 = sycl::reduce_over_group(sg, s0, sycl::plus<float>());
                const float a1 = sycl::reduce_over_group(sg, s1, sycl::plus<float>());
                const float a2 = sycl::reduce_over_group(sg, s2, sycl::plus<float>());
                const float a3 = sycl::reduce_over_group(sg, s3, sycl::plus<float>());
                if (lid == 0 && r < ba_rows) {
                    ba_out[r] = a0;
                    ba_out[static_cast<size_t>(ba_rows) + r] = a1;
                    ba_out[2 * static_cast<size_t>(ba_rows) + r] = a2;
                    ba_out[3 * static_cast<size_t>(ba_rows) + r] = a3;
                }
            }
        });
}

} // namespace qwen4::gpu::q45ksoa
