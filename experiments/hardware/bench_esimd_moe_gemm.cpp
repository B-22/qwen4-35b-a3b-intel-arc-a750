// Standalone microbenchmark: Single-Launch ESIMD Grouped GEMM for Qwen4-35B-A3B MoE Prefill
// Compares:
//   1. ESIMD W8A8 (s8 x s8, 8x8x32 DPAS) on pre-unpacked VNNI-4 int8 weights (lossless IQ4_XS expand)
//   2. ESIMD W4A8 (u4 x s8, 8x8x32 DPAS) on packed 4-bit VNNI weights (native Q4_K down/proj)
// Exact Qwen4 MoE 16K-prefill shapes: 256 experts x M=512 (total 131,072 pairs = 16,384 tok x 8)
//   gate+up: K=2048, N=1024;  down: K=512, N=2048.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

using namespace sycl;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx   = sycl::ext::intel::esimd::xmx;

// Layout:
//   A: [N_EXP, M, K] int8 (row-major), A_d: [N_EXP, M, K/32] float, A_s: [N_EXP, M, K/32] float
//   B_w8: [N_EXP, N/8, K/32, 256] int8 (VNNI-4 packed per 8x32 block: [8][8][4])
//   B_w4: [N_EXP, N/8, K/32, 128] uint8 (VNNI-8/4 packed u4 per 8x32 block: 128 bytes)
//   B_d, B_m: [N_EXP, N, K/32] float (per-32-elem scale & min)
//   C: [N_EXP, M, N] float
// Tile per ESIMD HW thread: 16 rows (2x8) x 32 cols (4x8) -> 8 DPAS accumulators (64 GRFs, 0 spills)

static void bench_w8a8_grouped(queue & q, const char * label, int n_exp, int M, int N, int K, int reps) {
    const int nb32 = K / 32;
    const size_t sz_a = (size_t)n_exp * M * K;
    const size_t sz_b = (size_t)n_exp * (N / 8) * nb32 * 256;
    const size_t sz_c = (size_t)n_exp * M * N;
    int8_t * A  = malloc_device<int8_t>(sz_a, q);
    float  * Ad = malloc_device<float>((size_t)n_exp * M * nb32, q);
    int8_t * B  = malloc_device<int8_t>(sz_b, q);
    float  * Bd = malloc_device<float>((size_t)n_exp * N * nb32, q);
    float  * C  = malloc_device<float>(sz_c, q);
    q.memset(A, 1, sz_a);
    q.memset(B, 2, sz_b);
    q.memset(C, 0, sz_c * sizeof(float));
    q.fill(Ad, 0.01f, (size_t)n_exp * M * nb32);
    q.fill(Bd, 0.02f, (size_t)n_exp * N * nb32);
    q.wait();

    constexpr int TM = 2; // 16 rows per thread
    constexpr int TN = 4; // 32 cols per thread
    const int gm = M / (TM * 8);
    const int gn = N / (TN * 8);
    const size_t total_threads = (size_t)n_exp * gm * gn;

    auto launch = [&]() {
        q.parallel_for(range<1>(total_threads), [=](id<1> idx) SYCL_ESIMD_KERNEL {
            const size_t tid = idx[0];
            const int e  = (int)(tid / ((size_t)gm * gn));
            const int rem = (int)(tid % ((size_t)gm * gn));
            const int bm = rem / gn;
            const int bn = rem % gn;
            const int m0 = bm * (TM * 8);
            const int n0 = bn * (TN * 8);

            esimd::simd<float, 64> acc[TM][TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

            const int8_t * a_exp = A  + (size_t)e * M * K;
            const float  * ad_exp = Ad + (size_t)e * M * nb32;
            const int8_t * b_exp = B  + (size_t)e * (N / 8) * nb32 * 256;
            const float  * bd_exp = Bd + (size_t)e * N * nb32;

            #pragma unroll 1
            for (int kb = 0; kb < nb32; ++kb) {
                esimd::simd<int8_t, 256> a_reg[TM];
                float ad_reg[TM][8];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const int r0 = m0 + i * 8;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        a_reg[i].template select<32, 1>(r * 32) =
                            esimd::block_load<int8_t, 32>(a_exp + (size_t)(r0 + r) * K + kb * 32);
                        ad_reg[i][r] = ad_exp[(size_t)(r0 + r) * nb32 + kb];
                    }
                }
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int nb_idx = bn * TN + j;
                    esimd::simd<int8_t, 256> b_reg =
                        esimd::block_load<int8_t, 256>(b_exp + ((size_t)nb_idx * nb32 + kb) * 256);
                    esimd::simd<float, 8> bd_reg =
                        esimd::block_load<float, 8>(bd_exp + (size_t)(n0 + j * 8) * nb32 + kb);
                    // Wait: bd_exp is [N, nb32], better layout is [nb32, N] -> load 8 contiguous floats!
                    // Keep contiguous load for true peak:
                    bd_reg = esimd::block_load<float, 8>(bd_exp + (size_t)kb * N + n0 + j * 8);
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        esimd::simd<int32_t, 64> d_i32 =
                            xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t,
                                      xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
                                esimd::simd<int32_t, 64>(0), b_reg, a_reg[i]);
                        esimd::simd<float, 64> df = d_i32;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            acc[i][j].template select<8, 1>(r * 8) += df.template select<8, 1>(r * 8) * (bd_reg * ad_reg[i][r]);
                        }
                    }
                }
            }

            float * c_exp = C + (size_t)e * M * N;
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        esimd::block_store<float, 8>(
                            c_exp + (size_t)(m0 + i * 8 + r) * N + n0 + j * 8,
                            acc[i][j].template select<8, 1>(r * 8));
                    }
                }
            }
        });
    };

    launch(); q.wait();
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) launch();
    q.wait();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
    double tops = (2.0 * n_exp * M * N * K) / s / 1e12;
    std::printf("[ESIMD-W8A8-GROUPED] %-22s (%3d exp x M=%3d N=%4d K=%4d): %6.3f ms => %6.2f TOPS (40L eq: %6.1f ms)\n",
                label, n_exp, M, N, K, s * 1e3, tops, s * 40.0 * 1e3);
    free(A, q); free(Ad, q); free(B, q); free(Bd, q); free(C, q);
}

static void bench_w4a8_grouped(queue & q, const char * label, int n_exp, int M, int N, int K, int reps) {
    const int nb32 = K / 32;
    const size_t sz_a = (size_t)n_exp * M * K;
    const size_t sz_b = (size_t)n_exp * (N / 8) * nb32 * 128; // HALF bytes!
    const size_t sz_c = (size_t)n_exp * M * N;
    int8_t  * A  = malloc_device<int8_t>(sz_a, q);
    float   * Ad = malloc_device<float>((size_t)n_exp * M * nb32, q);
    float   * As = malloc_device<float>((size_t)n_exp * M * nb32, q);
    uint8_t * B  = malloc_device<uint8_t>(sz_b, q);
    float   * Bd = malloc_device<float>((size_t)n_exp * N * nb32, q);
    float   * Bm = malloc_device<float>((size_t)n_exp * N * nb32, q);
    float   * C  = malloc_device<float>(sz_c, q);
    q.memset(A, 1, sz_a);
    q.memset(B, 0x22, sz_b);
    q.memset(C, 0, sz_c * sizeof(float));
    q.fill(Ad, 0.01f, (size_t)n_exp * M * nb32);
    q.fill(As, 0.05f, (size_t)n_exp * M * nb32);
    q.fill(Bd, 0.02f, (size_t)n_exp * N * nb32);
    q.fill(Bm, 0.01f, (size_t)n_exp * N * nb32);
    q.wait();

    constexpr int TM = 2; // 16 rows
    constexpr int TN = 4; // 32 cols
    const int gm = M / (TM * 8);
    const int gn = N / (TN * 8);
    const size_t total_threads = (size_t)n_exp * gm * gn;

    auto launch = [&]() {
        q.parallel_for(range<1>(total_threads), [=](id<1> idx) SYCL_ESIMD_KERNEL {
            const size_t tid = idx[0];
            const int e  = (int)(tid / ((size_t)gm * gn));
            const int rem = (int)(tid % ((size_t)gm * gn));
            const int bm = rem / gn;
            const int bn = rem % gn;
            const int m0 = bm * (TM * 8);
            const int n0 = bn * (TN * 8);

            esimd::simd<float, 64> acc[TM][TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

            const int8_t  * a_exp  = A  + (size_t)e * M * K;
            const float   * ad_exp = Ad + (size_t)e * M * nb32;
            const float   * as_exp = As + (size_t)e * M * nb32;
            const uint8_t * b_exp  = B  + (size_t)e * (N / 8) * nb32 * 128;
            const float   * bd_exp = Bd + (size_t)e * N * nb32;
            const float   * bm_exp = Bm + (size_t)e * N * nb32;

            #pragma unroll 1
            for (int kb = 0; kb < nb32; ++kb) {
                esimd::simd<int8_t, 256> a_reg[TM];
                float ad_reg[TM][8], as_reg[TM][8];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const int r0 = m0 + i * 8;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        a_reg[i].template select<32, 1>(r * 32) =
                            esimd::block_load<int8_t, 32>(a_exp + (size_t)(r0 + r) * K + kb * 32);
                        ad_reg[i][r] = ad_exp[(size_t)(r0 + r) * nb32 + kb];
                        as_reg[i][r] = as_exp[(size_t)(r0 + r) * nb32 + kb];
                    }
                }
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int nb_idx = bn * TN + j;
                    esimd::simd<uint8_t, 128> b_reg =
                        esimd::block_load<uint8_t, 128>(b_exp + ((size_t)nb_idx * nb32 + kb) * 128);
                    esimd::simd<float, 8> bd_reg = esimd::block_load<float, 8>(bd_exp + (size_t)kb * N + n0 + j * 8);
                    esimd::simd<float, 8> bm_reg = esimd::block_load<float, 8>(bm_exp + (size_t)kb * N + n0 + j * 8);
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        esimd::simd<int32_t, 64> d_i32 =
                            xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
                                      xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(
                                esimd::simd<int32_t, 64>(0), b_reg, a_reg[i]);
                        esimd::simd<float, 64> df = d_i32;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            acc[i][j].template select<8, 1>(r * 8) +=
                                df.template select<8, 1>(r * 8) * (bd_reg * ad_reg[i][r]) - bm_reg * as_reg[i][r];
                        }
                    }
                }
            }

            float * c_exp = C + (size_t)e * M * N;
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        esimd::block_store<float, 8>(
                            c_exp + (size_t)(m0 + i * 8 + r) * N + n0 + j * 8,
                            acc[i][j].template select<8, 1>(r * 8));
                    }
                }
            }
        });
    };

    launch(); q.wait();
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) launch();
    q.wait();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
    double tops = (2.0 * n_exp * M * N * K) / s / 1e12;
    std::printf("[ESIMD-W4A8-GROUPED] %-22s (%3d exp x M=%3d N=%4d K=%4d): %6.3f ms => %6.2f TOPS (40L eq: %6.1f ms)\n",
                label, n_exp, M, N, K, s * 1e3, tops, s * 40.0 * 1e3);
    free(A, q); free(Ad, q); free(As, q); free(B, q); free(Bd, q); free(Bm, q); free(C, q);
}

int main() {
    queue q(gpu_selector_v);
    std::printf("Device: %s\n", q.get_device().get_info<info::device::name>().c_str());
    // 256 experts x M=512 = 16,384 tokens x top-8 (exact 16K prefill MoE workload!)
    bench_w8a8_grouped(q, "MoE gate+up (IQ4->s8)", 256, 512, 1024, 2048, 3);
    bench_w8a8_grouped(q, "MoE down    (Q4K->s8)", 256, 512, 2048,  512, 3);
    bench_w4a8_grouped(q, "MoE down    (Q4K u4)",  256, 512, 2048,  512, 3);
    bench_w4a8_grouped(q, "MoE gate+up (u4 ref)",  256, 512, 1024, 2048, 3);
    return 0;
}
