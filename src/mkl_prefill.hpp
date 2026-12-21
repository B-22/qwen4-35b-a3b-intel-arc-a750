#pragma once

#include "dense_prefill_xmx.hpp"

#include <oneapi/mkl/blas.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

namespace qwen4::gpu {

using mkl_bf16 = oneapi::mkl::bfloat16;
using sycl_bf16 = sycl::ext::oneapi::bfloat16;

// Dequantize BlockQ8_1 [n_tokens, n_in/32] -> BF16 [n_tokens, n_in]
inline void launch_dequant_q8_1_to_bf16(
        sycl::queue & q,
        const BlockQ8_1 * x_q8,
        uint16_t * dst_bf16,
        int32_t n_in,
        int32_t n_tokens) {
    const int32_t nb32 = n_in / 32;
    const size_t total_words = static_cast<size_t>(n_tokens) * nb32 * 8;
    constexpr size_t WG = 256;
    const size_t global = ((total_words + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total_words) return;
        const size_t blk = idx >> 3;
        const int w = static_cast<int>(idx & 7);
        const BlockQ8_1 * xb = x_q8 + blk;
        const float d = xb->d;
        const int32_t qv = xb->qs[w];
        sycl::ushort4 out;
        out.x() = sycl::bit_cast<uint16_t>(sycl_bf16(d * static_cast<float>(static_cast<int8_t>(qv & 0xFF))));
        out.y() = sycl::bit_cast<uint16_t>(sycl_bf16(d * static_cast<float>(static_cast<int8_t>((qv >> 8) & 0xFF))));
        out.z() = sycl::bit_cast<uint16_t>(sycl_bf16(d * static_cast<float>(static_cast<int8_t>((qv >> 16) & 0xFF))));
        out.w() = sycl::bit_cast<uint16_t>(sycl_bf16(d * static_cast<float>(static_cast<int8_t>((qv >> 24) & 0xFF))));
        reinterpret_cast<sycl::ushort4 *>(dst_bf16)[idx] = out;
    });
}

// Dequantize BlockQ8_1 [n_tokens, n_in/32] -> FP16 [n_tokens, n_in]
inline void launch_dequant_q8_1_to_f16(
        sycl::queue & q,
        const BlockQ8_1 * x_q8,
        sycl::half * dst_f16,
        int32_t n_in,
        int32_t n_tokens) {
    const int32_t nb32 = n_in / 32;
    const size_t total_words = static_cast<size_t>(n_tokens) * nb32 * 8;
    constexpr size_t WG = 256;
    const size_t global = ((total_words + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total_words) return;
        const size_t blk = idx >> 3;
        const int w = static_cast<int>(idx & 7);
        const BlockQ8_1 * xb = x_q8 + blk;
        const float d = xb->d;
        const int32_t qv = xb->qs[w];
        sycl::vec<sycl::half, 4> out(
            static_cast<sycl::half>(d * static_cast<float>(static_cast<int8_t>(qv & 0xFF))),
            static_cast<sycl::half>(d * static_cast<float>(static_cast<int8_t>((qv >> 8) & 0xFF))),
            static_cast<sycl::half>(d * static_cast<float>(static_cast<int8_t>((qv >> 16) & 0xFF))),
            static_cast<sycl::half>(d * static_cast<float>(static_cast<int8_t>((qv >> 24) & 0xFF))));
        reinterpret_cast<sycl::vec<sycl::half, 4> *>(dst_f16)[idx] = out;
    });
}

// Unpack quantized dense weight matrix [n_out, n_in] -> BF16 [n_out, n_in] (row-major)
template <GGMLType WType, bool IS_SOA = false>
inline void launch_dequant_w_to_bf16(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        uint16_t * dst_bf16) {
    const int32_t nb32 = n_in / 32;
    const size_t total_blks = static_cast<size_t>(n_out) * nb32;
    constexpr size_t WG = 256;
    const size_t global = ((total_blks + WG - 1) / WG) * WG;
    const size_t d_off = (static_cast<size_t>(n_out) * static_cast<size_t>(n_in) + 63u) & ~size_t(63u);

    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total_blks) return;
        const int32_t row  = static_cast<int32_t>(idx / nb32);
        const int32_t kb32 = static_cast<int32_t>(idx % nb32);
        uint16_t * dst = dst_bf16 + idx * 32;

        if constexpr (WType == GGMLType::Q8_0 && IS_SOA) {
            const uint8_t * qs_ptr = w_data + static_cast<size_t>(row) * static_cast<size_t>(n_in) + static_cast<size_t>(kb32) * 32;
            const sycl::half * d_row = reinterpret_cast<const sycl::half *>(w_data + d_off) + static_cast<size_t>(row) * nb32;
            const float d = static_cast<float>(d_row[kb32]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t qv = *reinterpret_cast<const uint32_t *>(qs_ptr + i * 4);
                sycl::ushort4 out;
                out.x() = sycl::bit_cast<uint16_t>(sycl_bf16(d * static_cast<float>(static_cast<int8_t>(qv & 0xFFu))));
                out.y() = sycl::bit_cast<uint16_t>(sycl_bf16(d * static_cast<float>(static_cast<int8_t>((qv >> 8) & 0xFFu))));
                out.z() = sycl::bit_cast<uint16_t>(sycl_bf16(d * static_cast<float>(static_cast<int8_t>((qv >> 16) & 0xFFu))));
                out.w() = sycl::bit_cast<uint16_t>(sycl_bf16(d * static_cast<float>(static_cast<int8_t>((qv >> 24) & 0xFFu))));
                reinterpret_cast<sycl::ushort4 *>(dst)[i] = out;
            }
        } else {
            sycl::half w[32];
            xmx_detail::decode_sub32<WType>(w_data + static_cast<size_t>(row) * row_bytes, kb32, w);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sycl::ushort4 out;
                out.x() = sycl::bit_cast<uint16_t>(sycl_bf16(static_cast<float>(w[i * 4 + 0])));
                out.y() = sycl::bit_cast<uint16_t>(sycl_bf16(static_cast<float>(w[i * 4 + 1])));
                out.z() = sycl::bit_cast<uint16_t>(sycl_bf16(static_cast<float>(w[i * 4 + 2])));
                out.w() = sycl::bit_cast<uint16_t>(sycl_bf16(static_cast<float>(w[i * 4 + 3])));
                reinterpret_cast<sycl::ushort4 *>(dst)[i] = out;
            }
        }
    });
}

// Unpack quantized dense weight matrix [n_out, n_in] -> FP16 [n_out, n_in] (row-major)
template <GGMLType WType, bool IS_SOA = false>
inline void launch_dequant_w_to_f16(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        sycl::half * dst_f16) {
    const int32_t nb32 = n_in / 32;
    const size_t total_blks = static_cast<size_t>(n_out) * nb32;
    constexpr size_t WG = 256;
    const size_t global = ((total_blks + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t idx = item.get_global_id(0);
        if (idx >= total_blks) return;
        const int32_t row  = static_cast<int32_t>(idx / nb32);
        const int32_t kb32 = static_cast<int32_t>(idx % nb32);
        sycl::half w[32];
        if constexpr (IS_SOA && WType == GGMLType::Q8_0) {
            const size_t d_off = (static_cast<size_t>(n_out) * static_cast<size_t>(n_in) + 63u) & ~size_t(63u);
            const int8_t * qs = reinterpret_cast<const int8_t *>(w_data + static_cast<size_t>(row) * static_cast<size_t>(n_in) + static_cast<size_t>(kb32) * 32);
            const sycl::half * d_row = reinterpret_cast<const sycl::half *>(w_data + d_off) + static_cast<size_t>(row) * nb32;
            const float df = static_cast<float>(d_row[kb32]);
            #pragma unroll
            for (int i = 0; i < 32; ++i) w[i] = static_cast<sycl::half>(df * static_cast<float>(qs[i]));
        } else if constexpr (IS_SOA && WType == GGMLType::Q6_K) {
            xmx_detail::decode_q6k_soa_sub32_xmx(w_data, n_in, n_out, row, kb32, w);
        } else {
            xmx_detail::decode_sub32<WType>(w_data + static_cast<size_t>(row) * row_bytes, kb32, w);
        }
        sycl::half * dst = dst_f16 + idx * 32;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            reinterpret_cast<sycl::vec<sycl::half, 4> *>(dst)[i] =
                sycl::vec<sycl::half, 4>(w[i * 4 + 0], w[i * 4 + 1], w[i * 4 + 2], w[i * 4 + 3]);
        }
    });
}

// oneMKL BF16 x BF16 -> FP32 GEMM: Y[n_tokens, y_stride] = X[n_tokens, n_in] * W[n_out, n_in]^T
template <GGMLType WType, bool IS_SOA = false>
inline void launch_mkl_matmul_q8_1_bf16(
        sycl::queue & q,
        const uint8_t * w_data,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        float * y,
        int32_t y_stride,
        int32_t n_tokens,
        uint16_t * w_bf16_buf,
        uint16_t * a_bf16_buf) {
    const size_t rb = IS_SOA ? 0 : gpu_dense_row_bytes(WType, n_in);
    launch_dequant_w_to_bf16<WType, IS_SOA>(q, w_data, rb, n_in, n_out, w_bf16_buf);
    launch_dequant_q8_1_to_bf16(q, x_q8, a_bf16_buf, n_in, n_tokens);
    const float alpha = 1.0f, beta = 0.0f;
    oneapi::mkl::blas::column_major::gemm(
        q,
        oneapi::mkl::transpose::trans,
        oneapi::mkl::transpose::nontrans,
        static_cast<int64_t>(n_out),
        static_cast<int64_t>(n_tokens),
        static_cast<int64_t>(n_in),
        alpha,
        reinterpret_cast<const mkl_bf16 *>(w_bf16_buf), static_cast<int64_t>(n_in),
        reinterpret_cast<const mkl_bf16 *>(a_bf16_buf), static_cast<int64_t>(n_in),
        beta,
        y, static_cast<int64_t>(y_stride));
}

// oneMKL FP16 x FP16 -> FP16 GEMM (used for HC w_up -> gate_f16)
template <GGMLType WType, bool IS_SOA = false>
inline void launch_mkl_matmul_q8_1_f16(
        sycl::queue & q,
        const uint8_t * w_data,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        sycl::half * y_f16,
        int32_t y_stride,
        int32_t n_tokens,
        sycl::half * w_f16_buf,
        sycl::half * a_f16_buf) {
    const size_t rb = IS_SOA ? 0 : gpu_dense_row_bytes(WType, n_in);
    launch_dequant_w_to_f16<WType, IS_SOA>(q, w_data, rb, n_in, n_out, w_f16_buf);
    launch_dequant_q8_1_to_f16(q, x_q8, a_f16_buf, n_in, n_tokens);
    const sycl::half alpha(1.0f), beta(0.0f);
    oneapi::mkl::blas::column_major::gemm(
        q,
        oneapi::mkl::transpose::trans,
        oneapi::mkl::transpose::nontrans,
        static_cast<int64_t>(n_out),
        static_cast<int64_t>(n_tokens),
        static_cast<int64_t>(n_in),
        alpha,
        w_f16_buf, static_cast<int64_t>(n_in),
        a_f16_buf, static_cast<int64_t>(n_in),
        beta,
        y_f16, static_cast<int64_t>(y_stride));
}

// oneMKL FP16 x FP16 -> FP32 GEMM directly from xn_f16 (skips xn_q8 + dequant_q8_1_to_bf16!)
template <GGMLType WType, bool IS_SOA = false>
inline void launch_mkl_matmul_f16_in_f32_out(
        sycl::queue & q,
        const uint8_t * w_data,
        int32_t n_in,
        int32_t n_out,
        const sycl::half * a_f16,
        float * y,
        int32_t y_stride,
        int32_t n_tokens,
        sycl::half * w_f16_buf) {
    const size_t rb = IS_SOA ? 0 : gpu_dense_row_bytes(WType, n_in);
    launch_dequant_w_to_f16<WType, IS_SOA>(q, w_data, rb, n_in, n_out, w_f16_buf);
    const float alpha = 1.0f, beta = 0.0f;
    oneapi::mkl::blas::column_major::gemm(
        q,
        oneapi::mkl::transpose::trans,
        oneapi::mkl::transpose::nontrans,
        static_cast<int64_t>(n_out),
        static_cast<int64_t>(n_tokens),
        static_cast<int64_t>(n_in),
        alpha,
        w_f16_buf, static_cast<int64_t>(n_in),
        a_f16, static_cast<int64_t>(n_in),
        beta,
        y, static_cast<int64_t>(y_stride));
}

} // namespace qwen4::gpu
