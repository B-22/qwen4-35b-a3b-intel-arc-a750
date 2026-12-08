#pragma once

#include "gguf_loader.hpp"

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <immintrin.h>

namespace qwen4 {

// Exact GGML block structures matching ggml-common.h
#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size");

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size");

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K size");

struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K size");

struct BlockIQ4_NL {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18, "BlockIQ4_NL size");

struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS size");

struct BlockQ8_K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(BlockQ8_K) == 292, "BlockQ8_K size");
#pragma pack(pop)

inline float fp16_to_fp32(uint16_t h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float res;
    std::memcpy(&res, &out, sizeof(res));
    return res;
#endif
}

uint16_t fp32_to_fp16(float f);

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t fp32_to_bf16_round(float s) {
    uint32_t u;
    std::memcpy(&u, &s, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 64u);
    }
    return static_cast<uint16_t>((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

// Activation quantization / BF16 conversion matching ggml-cpu matmul behavior.
void quantize_row_q8_0(const float * x, BlockQ8_0 * y, int64_t k);
void quantize_row_q8_K(const float * x, BlockQ8_K * y, int64_t k);
void quantize_row_bf16(const float * x, uint16_t * y, int64_t n);

// GGML-exact integer/BF16 vec_dot kernels (weight row x quantized/BF16 activation row).
float vec_dot_q8_0_q8_0(const void * vx, const void * vy, int64_t n);
float vec_dot_q4_K_q8_K(const void * vx, const void * vy, int64_t n);
float vec_dot_q5_K_q8_K(const void * vx, const void * vy, int64_t n);
float vec_dot_q6_K_q8_K(const void * vx, const void * vy, int64_t n);
float vec_dot_iq4_xs_q8_K(const void * vx, const void * vy, int64_t n);
float vec_dot_bf16(const void * vx, const void * vy, int64_t n);
void vec_dot_iq4_xs_q8_K_multi(const void * vx, const BlockQ8_K * const * vy_ptrs, int nt, int64_t n, float * out);
void vec_dot_q4_K_q8_K_multi(const void * vx, const BlockQ8_K * const * vy_ptrs, int nt, int64_t n, float * out);

// Dequantize one row of `n_cols` elements from `src` of type `t` into float `dst`.
void dequantize_row(GGMLType t, const void * src, float * dst, int64_t n_cols);

// Dot product of one quantized/float row of length `n_cols` with float vector `x`.
float vec_dot_f32(GGMLType t, const void * row_ptr, const float * x, int64_t n_cols);

// Matrix-vector / Matrix-matrix multiplication:
// W is [n_in, n_out] in row-major (each output row has n_in elements of type `t`).
// X is [n_tokens, n_in] float row-major (token stride = x_stride, usually n_in).
// Y is [n_tokens, n_out] float row-major (token stride = y_stride, usually n_out).
void matmul_f32(
    const void * w_data,
    GGMLType w_type,
    int64_t n_in,
    int64_t n_out,
    const float * x,
    int64_t x_stride,
    float * y,
    int64_t y_stride,
    int64_t n_tokens);

inline void matmul_f32(const TensorRef & w, const float * x, float * y, int64_t n_tokens) {
    matmul_f32(w.data, w.type, static_cast<int64_t>(w.ne[0]), static_cast<int64_t>(w.ne[1]),
               x, static_cast<int64_t>(w.ne[0]), y, static_cast<int64_t>(w.ne[1]), n_tokens);
}

// Multiply-accumulate for MoE down projection (y += scale * W * x) or direct slice matmul.
void matvec_accum_f32(
    const void * w_data,
    GGMLType w_type,
    int64_t n_in,
    int64_t n_out,
    const float * x,
    float scale,
    float * y_accum);

} // namespace qwen4
