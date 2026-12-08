// plefast.hpp - fast drop-ins for the four PLE-layer kernels of the decode graph (NT = 1).
//
// Why the engine kernels are slow: launch_grouped_rmsnorm / launch_ple_gate are called with
// n_groups_total = NT * HC_MULT = 4 and group_dim = D_MODEL = 2048.  That is ONE work-group of
// 128 threads with 4 active sub-groups, and each sub-group walks the 2048 elements with a
// scalar strided loop that is not unrolled, so every lane issues 128 dependent 4-byte loads
// and then 128 dependent 4-byte stores.  Measured 116-121 us of GPU time per call for ~96 KB
// of traffic (an empty kernel costs 4.4 us on this card).
//
// The replacements keep the *identical* reduction: one sub-group per group/stream, lane lid
// folding elements lid, lid+16, lid+32, ... in the same order, same reduce_over_group, same
// epilogue.  Only two things change: (a) one work-group per group instead of one for all four,
// (b) the strided loop is unrolled by 16 with the loads issued independently, which leaves the
// fma chain (and therefore the result) bit-identical.  Verified bit-exact on the GPU.
#pragma once
#include "gpu_kernels.hpp"

namespace plefast {

using namespace qwen4;
using namespace qwen4::gpu;

inline constexpr int PLE_UNROLL = 16;
inline constexpr int PLE_WG = 128;   // one active sub-group per work-group, like the engine

// drop-in for launch_grouped_rmsnorm(..., dst_q8 == nullptr) with group_dim == D_MODEL
inline void launch_grouped_rmsnorm_fast(
        sycl::queue & q,
        const float * x,
        const float * w,
        float * dst,
        int32_t n_groups_total,
        int32_t n_streams_mod,
        int32_t group_dim) {
    if (group_dim != D_MODEL || n_groups_total > 256) {   // fall back to the engine kernel
        launch_grouped_rmsnorm(q, x, w, dst, n_groups_total, n_streams_mod, group_dim, nullptr);
        return;
    }
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(n_groups_total) * PLE_WG, PLE_WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t g = static_cast<int32_t>(item.get_group(0));
            if (item.get_local_id(0) >= SG_SIZE) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            // x and dst are the same buffer in the in-place PLE call: no restrict on those two.
            const float * xg = x + static_cast<size_t>(g) * D_MODEL;
            const float * __restrict__ wg = w + static_cast<size_t>(g % n_streams_mod) * D_MODEL;
            float * dg       = dst + static_cast<size_t>(g) * D_MODEL;

            float sum_sq = 0.0f;
            for (int32_t i = lid; i < D_MODEL; i += PLE_UNROLL * SG_SIZE) {
                float v[PLE_UNROLL];
#pragma unroll
                for (int k = 0; k < PLE_UNROLL; ++k) v[k] = xg[i + k * SG_SIZE];
#pragma unroll
                for (int k = 0; k < PLE_UNROLL; ++k) sum_sq = sycl::fma(v[k], v[k], sum_sq);
            }
            // (identical element order to the engine loop: lid, lid+16, lid+32, ...)
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            const float inv = sycl::rsqrt(sum_sq / static_cast<float>(D_MODEL) + RMS_EPS);
            for (int32_t i = lid; i < D_MODEL; i += PLE_UNROLL * SG_SIZE) {
                float xv[PLE_UNROLL], wv[PLE_UNROLL];
#pragma unroll
                for (int k = 0; k < PLE_UNROLL; ++k) xv[k] = xg[i + k * SG_SIZE];
#pragma unroll
                for (int k = 0; k < PLE_UNROLL; ++k) wv[k] = wg[i + k * SG_SIZE];
#pragma unroll
                for (int k = 0; k < PLE_UNROLL; ++k) dg[i + k * SG_SIZE] = (xv[k] * inv) * wv[k];
            }
        });
}

// drop-in for launch_ple_gate (DOUBLE_DOT: see the engine kernel)
template <bool DOUBLE_DOT = false>
inline void launch_ple_gate_fast(
        sycl::queue & q,
        const float * key,
        const float * query,
        const float * val,
        float * gated,
        int32_t n_tokens) {
    const int32_t n_streams = n_tokens * HC_MULT;
    const float inv_sqrt_d = 1.0f / sycl::sqrt(static_cast<float>(D_MODEL));
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(n_streams) * PLE_WG, PLE_WG),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t gs = static_cast<int32_t>(item.get_group(0));
            if (item.get_local_id(0) >= SG_SIZE) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int32_t t = gs / HC_MULT;
            const float * __restrict__ kt = key + static_cast<size_t>(gs) * D_MODEL;
            const float * __restrict__ qt = query + static_cast<size_t>(gs) * D_MODEL;
            const float * __restrict__ vt = val + static_cast<size_t>(t) * D_MODEL;
            float * __restrict__ gt       = gated + static_cast<size_t>(gs) * D_MODEL;

            float dot;
            if constexpr (DOUBLE_DOT) {
                ExactAccum sum;
                for (int32_t d = lid; d < D_MODEL; d += PLE_UNROLL * SG_SIZE) {
                    float kv[PLE_UNROLL], qv[PLE_UNROLL];
#pragma unroll
                    for (int k = 0; k < PLE_UNROLL; ++k) kv[k] = kt[d + k * SG_SIZE];
#pragma unroll
                    for (int k = 0; k < PLE_UNROLL; ++k) qv[k] = qt[d + k * SG_SIZE];
#pragma unroll
                    for (int k = 0; k < PLE_UNROLL; ++k) sum.add(kv[k], qv[k]);
                }
                dot = reduce_exact(sg, sum) * inv_sqrt_d;
            } else {
                float sum = 0.0f;
                for (int32_t d = lid; d < D_MODEL; d += PLE_UNROLL * SG_SIZE) {
                    float kv[PLE_UNROLL], qv[PLE_UNROLL];
#pragma unroll
                    for (int k = 0; k < PLE_UNROLL; ++k) kv[k] = kt[d + k * SG_SIZE];
#pragma unroll
                    for (int k = 0; k < PLE_UNROLL; ++k) qv[k] = qt[d + k * SG_SIZE];
#pragma unroll
                    for (int k = 0; k < PLE_UNROLL; ++k) sum = sycl::fma(kv[k], qv[k], sum);
                }
                dot = sycl::reduce_over_group(sg, sum, sycl::plus<float>()) * inv_sqrt_d;
            }
            const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
            const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f));
            const float g = sigmoid_dev(sgn * mag);
            for (int32_t d = lid; d < D_MODEL; d += PLE_UNROLL * SG_SIZE) {
                float vv[PLE_UNROLL];
#pragma unroll
                for (int k = 0; k < PLE_UNROLL; ++k) vv[k] = vt[d + k * SG_SIZE];
#pragma unroll
                for (int k = 0; k < PLE_UNROLL; ++k) gt[d + k * SG_SIZE] = vv[k] * g;
            }
        });
}

} // namespace plefast
