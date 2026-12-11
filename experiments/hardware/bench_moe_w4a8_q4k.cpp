// Standalone accuracy + speed microbenchmark:
//   Baseline: launch_moe_unpack_down_q4k_to_vnni2 + launch_esimd_bf16_grouped_gemm<2048, 512>
//   Candidate: 128-GRF 64x64 SLM Native W4A8 (u4 x s8) DPAS Q4_K Grouped GEMM
//              (zero global weight pre-unpack, delayed scale/min FP32 FMA, 4 KB SLM)
//
// Compile on a750 (AOT acm-g10):
//   source /opt/intel/oneapi/setvars.sh --force
//   icpx -O3 -std=c++20 -fsycl -fsycl-targets=spir64_gen -Xs "-device acm-g10" \
//        -Isrc experiments/hardware/bench_moe_w4a8_q4k.cpp -o /tmp/bench_moe_w4a8_q4k

#include "moe_esimd_bf16.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace qwen4;
using namespace qwen4::gpu;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx   = sycl::ext::intel::esimd::xmx;

namespace {

// Quantize FP32 activations [n_pairs, K_DIM] -> SoA Q8_1:
//   A_q  [n_pairs, K_DIM]       int8_t  (32-byte aligned per sub-block)
//   A_ds [n_pairs, K_DIM / 32]  float2  ({scale d, sum S_x = d * sum(q)})
template <int K_DIM>
inline void launch_quant_f32_to_q8_soa(
        sycl::queue & q,
        const float * x_f32,
        int8_t * dst_q,
        sycl::float2 * dst_ds,
        int32_t n_pairs) {
    if (n_pairs <= 0) return;
    constexpr int NB32 = K_DIM / 32;
    const size_t total_blks = static_cast<size_t>(n_pairs) * NB32;
    constexpr size_t WG = 256;
    const size_t global = ((total_blks + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> item) {
        const size_t blk = item.get_global_id(0);
        if (blk >= total_blks) return;
        const float * src = x_f32 + blk * 32;
        float amax = 0.0f;
        float vals[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            vals[i] = src[i];
            amax = sycl::fmax(amax, sycl::fabs(vals[i]));
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int8_t * out_q = dst_q + blk * 32;
        int32_t sum_q = 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int32_t qi = sycl::clamp(static_cast<int32_t>(sycl::rint(vals[i] * inv_d)), -127, 127);
            out_q[i] = static_cast<int8_t>(qi);
            sum_q += qi;
        }
        dst_ds[blk] = sycl::float2(d, d * static_cast<float>(sum_q));
    });
}

// 128-GRF 64x64 SLM-shared Native W4A8 (u4 x s8) DPAS Q4_K Grouped GEMM
// - Zero global weight pre-unpack: reads raw Q4_K directly from exp_ptrs[exp_idx] + EXP_GATE_BYTES + EXP_UP_BYTES
// - SLM = 4 KB:
//     SLM_A   (2048 B): [64][32] int8_t
//     SLM_B   (1024 B): [8 n_blks][8 depths][8 lanes] uint16_t (4 u4 nibbles/word)
//     SLM_A_D ( 256 B): [64] float (s_x)
//     SLM_A_S ( 256 B): [64] float (S_x)
//     SLM_B_D ( 256 B): [64] float (d_w)
//     SLM_B_M ( 256 B): [64] float (m_w)
// - 16 ESIMD threads/WG (4x4), each thread computes 16x16 (2x2 DPAS 8x8x32)
// - Peak GRF ~76-84 < 128 -> 0 spills in 128-GRF mode, 8 HW threads/XVE
template <int N_DIM, int K_DIM>
inline void launch_esimd_w4a8_q4k_grouped_gemm(
        sycl::queue & q,
        const EsimdMoeTile * tiles,
        int32_t n_tiles,
        const int8_t * A_q,
        const sycl::float2 * A_ds,
        uint8_t * const * exp_ptrs,
        float * C_f32) {
    if (n_tiles <= 0) return;
    constexpr int BN = 64, WG = 16;
    constexpr int GN = N_DIM / BN;
    constexpr int NB32 = K_DIM / 32;
    constexpr size_t ROW_BYTES = (K_DIM / 256) * 144;
    const size_t n_wgs = static_cast<size_t>(n_tiles) * GN;

    q.parallel_for(sycl::nd_range<1>(n_wgs * WG, WG), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<4096>();
        constexpr uint32_t SLM_A   = 0;    // 2048 B
        constexpr uint32_t SLM_B   = 2048; // 1024 B
        constexpr uint32_t SLM_A_D = 3072; //  256 B
        constexpr uint32_t SLM_A_S = 3328; //  256 B
        constexpr uint32_t SLM_B_D = 3584; //  256 B
        constexpr uint32_t SLM_B_M = 3840; //  256 B

        const size_t wg  = item.get_group(0);
        const int lid    = static_cast<int>(item.get_local_id(0));
        const int tm     = lid >> 2;      // 0..3 (row tile of 16)
        const int tn     = lid & 3;       // 0..3 (col tile of 16)
        const int n_blk  = lid >> 1;      // 0..7 (8-col DPAS block for cooperative B load)
        const int half_o = (lid & 1) * 8; // 0 or 8 bytes within 16-byte depth row

        const int32_t t_idx = static_cast<int32_t>(wg / GN);
        const int32_t bn    = static_cast<int32_t>(wg % GN);
        const int32_t n0    = bn * BN;

        const EsimdMoeTile tile = tiles[t_idx];
        const int32_t tok_off = tile.tok_off;
        const int32_t tok_cnt = tile.tok_cnt;

        const int8_t * aq_base = A_q + static_cast<size_t>(tok_off) * K_DIM;
        const sycl::float2 * ads_base = A_ds + static_cast<size_t>(tok_off) * NB32;
        const uint8_t * w_down_base = exp_ptrs[tile.exp_idx] + EXP_GATE_BYTES + EXP_UP_BYTES;
        const uint8_t * w_thr_base  = w_down_base + static_cast<size_t>(n0 + lid * 4) * ROW_BYTES;

        esimd::simd<float, 64> acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

        auto accum_tile = [](esimd::simd<float, 64> & acc,
                             const esimd::simd<int32_t, 64> & p,
                             const esimd::simd<float, 8> & ad,
                             const esimd::simd<float, 8> & as,
                             const esimd::simd<float, 8> & bd,
                             const esimd::simd<float, 8> & bm) SYCL_ESIMD_FUNCTION {
            esimd::simd<float, 64> pf = esimd::convert<float>(p);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float s_x = ad[r];
                const float S_x = as[r];
                auto row = acc.template select<8, 1>(r * 8);
                auto pr  = pf.template select<8, 1>(r * 8);
                row = row + pr * (bd * s_x) - bm * S_x;
            }
        };

        #pragma unroll 1
        for (int kb = 0; kb < NB32; ++kb) {
            // 1. Cooperative load A_q [64][32] int8 + A_ds [64] {s_x, S_x}
            esimd::simd<float, 4> ad_v, as_v;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = lid * 4 + r;
                const int r_c = (row < tok_cnt) ? row : (tok_cnt - 1);
                esimd::simd<int8_t, 32> av =
                    esimd::block_load<int8_t, 32>(aq_base + static_cast<size_t>(r_c) * K_DIM + kb * 32);
                esimd::slm_block_store<int8_t, 32>(SLM_A + row * 32, av);
                const float * dsp = reinterpret_cast<const float *>(ads_base + static_cast<size_t>(r_c) * NB32 + kb);
                ad_v[r] = dsp[0];
                as_v[r] = dsp[1];
            }
            esimd::slm_block_store<float, 4>(SLM_A_D + lid * 16, ad_v);
            esimd::slm_block_store<float, 4>(SLM_A_S + lid * 16, as_v);

            // 2. Cooperative load + in-register nibble-pack B (Q4_K -> u4 VNNI-4)
            const int sb = kb >> 3;
            const int j  = kb & 7;
            const int c  = j >> 1;
            const int hi = j & 1;
            const uint32_t sh_nib = static_cast<uint32_t>(hi * 4);

            esimd::simd<float, 4> bd_v, bm_v;
            const uint32_t b_col_base = SLM_B + static_cast<uint32_t>(n_blk * 128 + (lid & 1) * 16);

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t * blk = w_thr_base + static_cast<size_t>(r) * ROW_BYTES + static_cast<size_t>(sb) * 144;
                esimd::simd<uint32_t, 4> hdr = esimd::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t *>(blk));
                const uint32_t dd = hdr[0];
                const uint32_t s0 = hdr[1];
                const uint32_t s1 = hdr[2];
                const uint32_t s2 = hdr[3];
                const float d    = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(dd & 0xFFFFu)));
                const float dmin = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(dd >> 16)));
                uint32_t sc, mn;
                if (c < 2) {
                    const int sh = c * 16 + hi * 8;
                    sc = (s0 >> sh) & 63u;
                    mn = (s1 >> sh) & 63u;
                } else {
                    const int sh = (c & 1) * 16 + hi * 8;
                    sc = ((s2 >> sh) & 0x0Fu)       | (((s0 >> (sh + 6)) & 3u) << 4);
                    mn = ((s2 >> (sh + 4)) & 0x0Fu) | (((s1 >> (sh + 6)) & 3u) << 4);
                }
                bd_v[r] = d * static_cast<float>(sc);
                bm_v[r] = dmin * static_cast<float>(mn);

                esimd::simd<uint32_t, 8> raw =
                    esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(blk + 16 + c * 32));
                esimd::simd<uint32_t, 8> t = (raw >> sh_nib) & 0x0F0F0F0Fu;
                esimd::simd<uint32_t, 8> p16 = (t & 0x0Fu)
                                             | ((t >> 4) & 0xF0u)
                                             | ((t >> 8) & 0xF00u)
                                             | ((t >> 12) & 0xF000u);
                // Hardware u4 x s8 DPAS src1 layout: [4 depth-pairs of 8 nibbles][8 cols] uint32_t (stride 32 B)
                esimd::simd<uint32_t, 4> pk32 = p16.template select<4, 2>(0)
                                              | (p16.template select<4, 2>(1) << 16);
                esimd::simd<uint32_t, 4> off(b_col_base + static_cast<uint32_t>(r * 4), 32u);
                esimd::slm_scatter<uint32_t, 4>(off, pk32);
            }
            esimd::slm_block_store<float, 4>(SLM_B_D + lid * 16, bd_v);
            esimd::slm_block_store<float, 4>(SLM_B_M + lid * 16, bm_v);

            esimd::barrier();

            // 3. Load A/B/meta from SLM and run 2x2 native u4 x s8 DPAS + delayed FP32 FMA
            esimd::simd<int8_t, 256> a0 = esimd::slm_block_load<int8_t, 256>(SLM_A + (tm * 16 + 0) * 32);
            esimd::simd<int8_t, 256> a1 = esimd::slm_block_load<int8_t, 256>(SLM_A + (tm * 16 + 8) * 32);
            esimd::simd<uint8_t, 128> b0 = esimd::slm_block_load<uint8_t, 128>(SLM_B + (tn * 2 + 0) * 128);
            esimd::simd<uint8_t, 128> b1 = esimd::slm_block_load<uint8_t, 128>(SLM_B + (tn * 2 + 1) * 128);

            esimd::simd<float, 8> ad0 = esimd::slm_block_load<float, 8>(SLM_A_D + (tm * 16 + 0) * 4);
            esimd::simd<float, 8> ad1 = esimd::slm_block_load<float, 8>(SLM_A_D + (tm * 16 + 8) * 4);
            esimd::simd<float, 8> as0 = esimd::slm_block_load<float, 8>(SLM_A_S + (tm * 16 + 0) * 4);
            esimd::simd<float, 8> as1 = esimd::slm_block_load<float, 8>(SLM_A_S + (tm * 16 + 8) * 4);
            esimd::simd<float, 8> bd0 = esimd::slm_block_load<float, 8>(SLM_B_D + (tn * 16 + 0) * 4);
            esimd::simd<float, 8> bd1 = esimd::slm_block_load<float, 8>(SLM_B_D + (tn * 16 + 8) * 4);
            esimd::simd<float, 8> bm0 = esimd::slm_block_load<float, 8>(SLM_B_M + (tn * 16 + 0) * 4);
            esimd::simd<float, 8> bm1 = esimd::slm_block_load<float, 8>(SLM_B_M + (tn * 16 + 8) * 4);

            {
                esimd::simd<int32_t, 64> p = xmx::dpas<8, 8, int32_t, uint8_t, int8_t,
                    xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(b0, a0);
                accum_tile(acc00, p, ad0, as0, bd0, bm0);
            }
            {
                esimd::simd<int32_t, 64> p = xmx::dpas<8, 8, int32_t, uint8_t, int8_t,
                    xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(b1, a0);
                accum_tile(acc01, p, ad0, as0, bd1, bm1);
            }
            {
                esimd::simd<int32_t, 64> p = xmx::dpas<8, 8, int32_t, uint8_t, int8_t,
                    xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(b0, a1);
                accum_tile(acc10, p, ad1, as1, bd0, bm0);
            }
            {
                esimd::simd<int32_t, 64> p = xmx::dpas<8, 8, int32_t, uint8_t, int8_t,
                    xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(b1, a1);
                accum_tile(acc11, p, ad1, as1, bd1, bm1);
            }

            esimd::barrier();
        }

        float * c_base = C_f32 + static_cast<size_t>(tok_off) * N_DIM;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int r0 = tm * 16 + r;
            if (r0 < tok_cnt) {
                esimd::block_store<float, 8>(c_base + static_cast<size_t>(r0) * N_DIM + n0 + tn * 16 + 0, acc00.template select<8, 1>(r * 8));
                esimd::block_store<float, 8>(c_base + static_cast<size_t>(r0) * N_DIM + n0 + tn * 16 + 8, acc01.template select<8, 1>(r * 8));
            }
            const int r1 = r0 + 8;
            if (r1 < tok_cnt) {
                esimd::block_store<float, 8>(c_base + static_cast<size_t>(r1) * N_DIM + n0 + tn * 16 + 0, acc10.template select<8, 1>(r * 8));
                esimd::block_store<float, 8>(c_base + static_cast<size_t>(r1) * N_DIM + n0 + tn * 16 + 8, acc11.template select<8, 1>(r * 8));
            }
        }
    });
}

static void fill_random_q4k_down(uint8_t * exp_down, size_t n_rows, size_t k_dim, std::mt19937 & rng) {
    const size_t n_sb = k_dim / 256;
    std::uniform_real_distribution<float> dist_d(0.002f, 0.015f);
    std::uniform_int_distribution<uint32_t> dist_b(0, 255);
    for (size_t r = 0; r < n_rows; ++r) {
        for (size_t sb = 0; sb < n_sb; ++sb) {
            uint8_t * blk = exp_down + (r * n_sb + sb) * 144;
            uint16_t d16    = sycl::bit_cast<uint16_t>(sycl::half(dist_d(rng)));
            uint16_t dmin16 = sycl::bit_cast<uint16_t>(sycl::half(dist_d(rng)));
            blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
            blk[1] = static_cast<uint8_t>(d16 >> 8);
            blk[2] = static_cast<uint8_t>(dmin16 & 0xFFu);
            blk[3] = static_cast<uint8_t>(dmin16 >> 8);
            for (int i = 4; i < 144; ++i) {
                blk[i] = static_cast<uint8_t>(dist_b(rng));
            }
        }
    }
}

static void cpu_dequant_q4k_row(const uint8_t * row_ptr, int K, float * out) {
    const int n_sb = K / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t * blk = row_ptr + static_cast<size_t>(sb) * 144;
        uint32_t dd, s0, s1, s2;
        std::memcpy(&dd, blk + 0, 4);
        std::memcpy(&s0, blk + 4, 4);
        std::memcpy(&s1, blk + 8, 4);
        std::memcpy(&s2, blk + 12, 4);
        const float d    = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(dd & 0xFFFFu)));
        const float dmin = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(dd >> 16)));
        for (int j = 0; j < 8; ++j) {
            const int c = j >> 1;
            const int hi = j & 1;
            uint32_t sc, mn;
            if (c < 2) {
                const int sh = c * 16 + hi * 8;
                sc = (s0 >> sh) & 63u;
                mn = (s1 >> sh) & 63u;
            } else {
                const int sh = (c & 1) * 16 + hi * 8;
                sc = ((s2 >> sh) & 0x0Fu)       | (((s0 >> (sh + 6)) & 3u) << 4);
                mn = ((s2 >> (sh + 4)) & 0x0Fu) | (((s1 >> (sh + 6)) & 3u) << 4);
            }
            const float dl = d * static_cast<float>(sc);
            const float ml = dmin * static_cast<float>(mn);
            for (int l = 0; l < 32; ++l) {
                const uint8_t qb = blk[16 + c * 32 + l];
                const uint32_t q = (qb >> (4 * hi)) & 0x0Fu;
                out[sb * 256 + j * 32 + l] = dl * static_cast<float>(q) - ml;
            }
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
};

static ErrStats compute_err(const std::vector<float> & got, const std::vector<float> & ref) {
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        max_abs = std::max(max_abs, std::fabs(d));
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return {max_abs, (den > 0.0) ? std::sqrt(num / den) : 0.0};
}

} // namespace

int main() {
    sycl::queue q(sycl::gpu_selector_v);
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    constexpr int N = D_MODEL;                    // 2048
    constexpr int K = D_FF_EXP;                   // 512
    constexpr int NB32 = K / 32;                  // 16
    constexpr size_t ROW_BYTES = (K / 256) * 144; // 288

    // =========================================================================
    // 1. Exact numerical accuracy check (2 experts, including partial tile M=53)
    // =========================================================================
    {
        constexpr int ACC_EXP = 2;
        const int exp_m[ACC_EXP] = {64, 53};
        const int total_pairs = exp_m[0] + exp_m[1];

        std::mt19937 rng(42);
        std::normal_distribution<float> dist_x(0.0f, 0.5f);

        std::vector<uint8_t> h_raw(ACC_EXP * EXP_TOTAL_BYTES, 0);
        for (int e = 0; e < ACC_EXP; ++e) {
            fill_random_q4k_down(h_raw.data() + e * EXP_TOTAL_BYTES + EXP_GATE_BYTES + EXP_UP_BYTES, N, K, rng);
        }
        std::vector<float> h_x(static_cast<size_t>(total_pairs) * K);
        for (float & v : h_x) v = dist_x(rng);

        // CPU Q8_1-dequantized activations to isolate kernel math from Q8_1 activation quant
        std::vector<float> h_x_q8deq(h_x.size());
        for (int p = 0; p < total_pairs; ++p) {
            for (int kb = 0; kb < NB32; ++kb) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(h_x[p * K + kb * 32 + i]));
                const float d = amax / 127.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int qi = std::clamp(static_cast<int>(std::rint(h_x[p * K + kb * 32 + i] * inv_d)), -127, 127);
                    h_x_q8deq[p * K + kb * 32 + i] = d * static_cast<float>(qi);
                }
            }
        }

        std::vector<float> ref_f32(static_cast<size_t>(total_pairs) * N, 0.0f);
        std::vector<float> ref_q8(static_cast<size_t>(total_pairs) * N, 0.0f);
        std::vector<float> w_row(K);
        for (int e = 0, off = 0; e < ACC_EXP; off += exp_m[e], ++e) {
            const uint8_t * down_base = h_raw.data() + e * EXP_TOTAL_BYTES + EXP_GATE_BYTES + EXP_UP_BYTES;
            for (int n = 0; n < N; ++n) {
                cpu_dequant_q4k_row(down_base + static_cast<size_t>(n) * ROW_BYTES, K, w_row.data());
                for (int m = 0; m < exp_m[e]; ++m) {
                    double s_f32 = 0.0, s_q8 = 0.0;
                    const float * xp  = h_x.data() + static_cast<size_t>(off + m) * K;
                    const float * xqp = h_x_q8deq.data() + static_cast<size_t>(off + m) * K;
                    for (int k = 0; k < K; ++k) {
                        s_f32 += static_cast<double>(xp[k])  * static_cast<double>(w_row[k]);
                        s_q8  += static_cast<double>(xqp[k]) * static_cast<double>(w_row[k]);
                    }
                    ref_f32[static_cast<size_t>(off + m) * N + n] = static_cast<float>(s_f32);
                    ref_q8[static_cast<size_t>(off + m) * N + n]  = static_cast<float>(s_q8);
                }
            }
        }

        uint8_t * d_raw = sycl::malloc_device<uint8_t>(h_raw.size(), q);
        uint8_t ** d_ptrs = sycl::malloc_device<uint8_t *>(ACC_EXP, q);
        std::vector<uint8_t *> h_ptrs(ACC_EXP);
        for (int e = 0; e < ACC_EXP; ++e) h_ptrs[e] = d_raw + e * EXP_TOTAL_BYTES;
        q.memcpy(d_raw, h_raw.data(), h_raw.size());
        q.memcpy(d_ptrs, h_ptrs.data(), ACC_EXP * sizeof(uint8_t *));

        std::vector<EsimdMoeTile> h_tiles = {
            {0, 0, exp_m[0]},
            {1, exp_m[0], exp_m[1]},
        };
        EsimdMoeTile * d_tiles = sycl::malloc_device<EsimdMoeTile>(h_tiles.size(), q);
        q.memcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(EsimdMoeTile));

        float * d_x = sycl::malloc_device<float>(h_x.size(), q);
        uint16_t * d_a_bf16 = sycl::malloc_device<uint16_t>(h_x.size(), q);
        int8_t * d_a_q = sycl::malloc_device<int8_t>(h_x.size(), q);
        sycl::float2 * d_a_ds = sycl::malloc_device<sycl::float2>(static_cast<size_t>(total_pairs) * NB32, q);
        uint16_t * d_b_vnni = sycl::malloc_device<uint16_t>(static_cast<size_t>(ACC_EXP) * N * K, q);
        float * d_c_base = sycl::malloc_device<float>(static_cast<size_t>(total_pairs) * N, q);
        float * d_c_w4a8 = sycl::malloc_device<float>(static_cast<size_t>(total_pairs) * N, q);
        q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(float)).wait();

        // Run Baseline
        launch_f32_to_bf16_vec(q, d_x, d_a_bf16, h_x.size());
        launch_moe_unpack_down_q4k_to_vnni2(q, d_ptrs, ACC_EXP, d_b_vnni);
        launch_esimd_bf16_grouped_gemm<N, K>(q, d_tiles, static_cast<int32_t>(h_tiles.size()), d_a_bf16, d_b_vnni, d_c_base);

        // Run Native W4A8 Q4_K
        launch_quant_f32_to_q8_soa<K>(q, d_x, d_a_q, d_a_ds, total_pairs);
        launch_esimd_w4a8_q4k_grouped_gemm<N, K>(q, d_tiles, static_cast<int32_t>(h_tiles.size()), d_a_q, d_a_ds, d_ptrs, d_c_w4a8);
        q.wait();

        std::vector<float> h_c_base(ref_f32.size()), h_c_w4a8(ref_f32.size());
        q.memcpy(h_c_base.data(), d_c_base, h_c_base.size() * sizeof(float));
        q.memcpy(h_c_w4a8.data(), d_c_w4a8, h_c_w4a8.size() * sizeof(float));
        q.wait();

        auto e_base    = compute_err(h_c_base, ref_f32);
        auto e_w4a8    = compute_err(h_c_w4a8, ref_f32);
        auto e_w4a8_q8 = compute_err(h_c_w4a8, ref_q8);
        std::printf("\n=== Accuracy (2 experts, M={64,53}, N=%d, K=%d) ===\n", N, K);
        std::printf("  Baseline BF16 vs CPU FP32       : max_abs=%.6f  rel_l2=%.6f\n", e_base.max_abs, e_base.rel_l2);
        std::printf("  W4A8 Q4_K     vs CPU FP32       : max_abs=%.6f  rel_l2=%.6f\n", e_w4a8.max_abs, e_w4a8.rel_l2);
        std::printf("  W4A8 Q4_K     vs CPU Q8_1xQ4_K  : max_abs=%.6f  rel_l2=%.6f (exact kernel check)\n",
                    e_w4a8_q8.max_abs, e_w4a8_q8.rel_l2);

        sycl::free(d_raw, q); sycl::free(d_ptrs, q); sycl::free(d_tiles, q);
        sycl::free(d_x, q); sycl::free(d_a_bf16, q); sycl::free(d_a_q, q); sycl::free(d_a_ds, q);
        sycl::free(d_b_vnni, q); sycl::free(d_c_base, q); sycl::free(d_c_w4a8, q);
    }

    // =========================================================================
    // 2. Speed benchmark: 64 experts x M=512 (1/4 layer -> x4 = 256 exp, x160 = 40L 16K eq)
    // =========================================================================
    {
        constexpr int NB = 64;
        constexpr int M_PER_EXP = 512;
        constexpr int TILES_PER_EXP = M_PER_EXP / 64;
        constexpr int TOTAL_PAIRS = NB * M_PER_EXP;     // 32,768
        constexpr int TOTAL_TILES = NB * TILES_PER_EXP; // 512
        constexpr int REPS = 10;

        uint8_t * d_raw = sycl::malloc_device<uint8_t>(static_cast<size_t>(NB) * EXP_TOTAL_BYTES, q);
        uint8_t ** d_ptrs = sycl::malloc_device<uint8_t *>(NB, q);
        std::vector<uint8_t *> h_ptrs(NB);
        for (int e = 0; e < NB; ++e) h_ptrs[e] = d_raw + static_cast<size_t>(e) * EXP_TOTAL_BYTES;
        q.memset(d_raw, 0x35, static_cast<size_t>(NB) * EXP_TOTAL_BYTES);
        q.memcpy(d_ptrs, h_ptrs.data(), NB * sizeof(uint8_t *));

        std::vector<EsimdMoeTile> h_tiles;
        h_tiles.reserve(TOTAL_TILES);
        for (int e = 0; e < NB; ++e) {
            for (int t = 0; t < TILES_PER_EXP; ++t) {
                h_tiles.push_back({e, e * M_PER_EXP + t * 64, 64});
            }
        }
        EsimdMoeTile * d_tiles = sycl::malloc_device<EsimdMoeTile>(TOTAL_TILES, q);
        q.memcpy(d_tiles, h_tiles.data(), TOTAL_TILES * sizeof(EsimdMoeTile));

        float * d_x_f32 = sycl::malloc_device<float>(static_cast<size_t>(TOTAL_PAIRS) * K, q);
        uint16_t * d_a_bf16 = sycl::malloc_device<uint16_t>(static_cast<size_t>(TOTAL_PAIRS) * K, q);
        int8_t * d_a_q = sycl::malloc_device<int8_t>(static_cast<size_t>(TOTAL_PAIRS) * K, q);
        sycl::float2 * d_a_ds = sycl::malloc_device<sycl::float2>(static_cast<size_t>(TOTAL_PAIRS) * NB32, q);
        uint16_t * d_b_vnni = sycl::malloc_device<uint16_t>(static_cast<size_t>(NB) * N * K, q);
        float * d_c = sycl::malloc_device<float>(static_cast<size_t>(TOTAL_PAIRS) * N, q);
        q.fill(d_x_f32, 0.25f, static_cast<size_t>(TOTAL_PAIRS) * K);
        q.memset(d_a_bf16, 0x3c, static_cast<size_t>(TOTAL_PAIRS) * K * sizeof(uint16_t));
        q.memset(d_a_q, 1, static_cast<size_t>(TOTAL_PAIRS) * K);
        q.fill(d_a_ds, sycl::float2(0.01f, 0.05f), static_cast<size_t>(TOTAL_PAIRS) * NB32);
        q.memset(d_c, 0, static_cast<size_t>(TOTAL_PAIRS) * N * sizeof(float));
        q.wait();

        auto time_ms = [&](auto && fn) {
            fn();
            q.wait();
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < REPS; ++r) fn();
            q.wait();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / REPS;
        };

        const double ms_unpack = time_ms([&]() {
            launch_moe_unpack_down_q4k_to_vnni2(q, d_ptrs, NB, d_b_vnni);
        });
        const double ms_bf16 = time_ms([&]() {
            launch_esimd_bf16_grouped_gemm<N, K>(q, d_tiles, TOTAL_TILES, d_a_bf16, d_b_vnni, d_c);
        });
        const double ms_base_tot = ms_unpack + ms_bf16;

        const double ms_q8_act = time_ms([&]() {
            launch_quant_f32_to_q8_soa<K>(q, d_x_f32, d_a_q, d_a_ds, TOTAL_PAIRS);
        });
        const double ms_w4a8 = time_ms([&]() {
            launch_esimd_w4a8_q4k_grouped_gemm<N, K>(q, d_tiles, TOTAL_TILES, d_a_q, d_a_ds, d_ptrs, d_c);
        });

        constexpr double SCALE_40L = 4.0 * 40.0; // 64 exp -> 256 exp/layer x 40 layers
        const double ops = 2.0 * NB * M_PER_EXP * N * K;

        std::printf("\n=== Speed (64 exp x M=512 x N=%d x K=%d; 40L 16K eq = x160) ===\n", N, K);
        std::printf("  [Baseline] unpack_down_q4k_to_vnni2 : %6.3f ms  | 40L eq: %6.1f ms\n",
                    ms_unpack, ms_unpack * SCALE_40L);
        std::printf("  [Baseline] bf16_grouped_gemm        : %6.3f ms  | 40L eq: %6.1f ms  (%5.2f TFLOPS)\n",
                    ms_bf16, ms_bf16 * SCALE_40L, ops / (ms_bf16 * 1e-3) / 1e12);
        std::printf("  [Baseline] TOTAL (unpack + gemm)    : %6.3f ms  | 40L eq: %6.1f ms  (%5.2f eff TFLOPS)\n",
                    ms_base_tot, ms_base_tot * SCALE_40L, ops / (ms_base_tot * 1e-3) / 1e12);
        std::printf("  [W4A8]     w4a8_q4k_grouped_gemm    : %6.3f ms  | 40L eq: %6.1f ms  (%5.2f eff TOPS)  [%.2fx vs Baseline TOTAL]\n",
                    ms_w4a8, ms_w4a8 * SCALE_40L, ops / (ms_w4a8 * 1e-3) / 1e12, ms_base_tot / ms_w4a8);
        std::printf("  [W4A8]     + separate f32->q8_soa   : %6.3f ms  | 40L eq: %6.1f ms  (quant alone: %.3f ms; fusable into SwiGLU)\n",
                    ms_w4a8 + ms_q8_act, (ms_w4a8 + ms_q8_act) * SCALE_40L, ms_q8_act);

        sycl::free(d_raw, q); sycl::free(d_ptrs, q); sycl::free(d_tiles, q);
        sycl::free(d_x_f32, q); sycl::free(d_a_bf16, q); sycl::free(d_a_q, q);
        sycl::free(d_a_ds, q); sycl::free(d_b_vnni, q); sycl::free(d_c, q);
    }

    return 0;
}
