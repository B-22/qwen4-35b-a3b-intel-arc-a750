#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <oneapi/mkl.hpp>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace sycl;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx   = sycl::ext::intel::esimd::xmx;

int main() {
    queue q(gpu_selector_v);
    std::printf("Device: %s\n", q.get_device().get_info<info::device::name>().c_str());

    // 1. Pure register-resident ESIMD DPAS throughput: W8A8 (s8xs8) vs W4A8 (u4xs8) vs FP16
    auto bench_dpas = [&]() {
        constexpr int N_THREADS = 28 * 16 * 8; // 3584 HW threads (saturate 28 Xe-cores)
        constexpr int ITERS = 4096;
        int32_t * out = malloc_device<int32_t>(N_THREADS * 64, q);

        // 1a. W8A8 (s8 x s8): 8x8x32 = 4096 ops per dpas
        auto run_w8a8 = [&]() {
            q.parallel_for(range<1>(N_THREADS), [=](id<1> idx) SYCL_ESIMD_KERNEL {
                esimd::simd<int32_t, 64> c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                esimd::simd<int8_t, 256> a = 1;
                esimd::simd<int8_t, 256> b0 = 2, b1 = 3;
                #pragma unroll 1
                for (int i = 0; i < ITERS; ++i) {
                    c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(c0, b0, a);
                    c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(c1, b1, a);
                    c2 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(c2, b0, a);
                    c3 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(c3, b1, a);
                }
                esimd::block_store(out + idx[0] * 64, c0 + c1 + c2 + c3);
            }).wait();
        };
        run_w8a8(); // warmup
        auto t0 = std::chrono::steady_clock::now();
        run_w8a8();
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double tops = (double)N_THREADS * ITERS * 4.0 * (2.0 * 8 * 8 * 32) / s / 1e12;
        std::printf("[ESIMD-REG] W8A8 (s8xs8, 8x8x32): %.2f ms  =>  %.2f TOPS\n", s * 1e3, tops);

        // 1b. W4A8 (u4 x s8): 8x8x32 = 4096 ops per dpas (B is 128 bytes = 32 int32!)
        auto run_w4a8 = [&]() {
            q.parallel_for(range<1>(N_THREADS), [=](id<1> idx) SYCL_ESIMD_KERNEL {
                esimd::simd<int32_t, 64> c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                esimd::simd<int8_t, 256> a = 1;
                esimd::simd<uint8_t, 128> b0 = 0x22, b1 = 0x33;
                #pragma unroll 1
                for (int i = 0; i < ITERS; ++i) {
                    c0 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(c0, b0, a);
                    c1 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(c1, b1, a);
                    c2 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(c2, b0, a);
                    c3 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(c3, b1, a);
                }
                esimd::block_store(out + idx[0] * 64, c0 + c1 + c2 + c3);
            }).wait();
        };
        run_w4a8(); // warmup
        t0 = std::chrono::steady_clock::now();
        run_w4a8();
        s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        tops = (double)N_THREADS * ITERS * 4.0 * (2.0 * 8 * 8 * 32) / s / 1e12;
        std::printf("[ESIMD-REG] W4A8 (u4xs8, 8x8x32): %.2f ms  =>  %.2f TOPS\n", s * 1e3, tops);

        // 1c. W4A4 (u4 x s4): 8x8x64 = 8192 ops per dpas
        auto run_w4a4 = [&]() {
            q.parallel_for(range<1>(N_THREADS), [=](id<1> idx) SYCL_ESIMD_KERNEL {
                esimd::simd<int32_t, 64> c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                esimd::simd<uint8_t, 256> a = 0x11;
                esimd::simd<uint8_t, 256> b0 = 0x22, b1 = 0x33;
                #pragma unroll 1
                for (int i = 0; i < ITERS; ++i) {
                    c0 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s4>(c0, b0, a);
                    c1 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s4>(c1, b1, a);
                    c2 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s4>(c2, b0, a);
                    c3 = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s4>(c3, b1, a);
                }
                esimd::block_store(out + idx[0] * 64, c0 + c1 + c2 + c3);
            }).wait();
        };
        run_w4a4();
        t0 = std::chrono::steady_clock::now();
        run_w4a4();
        s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        tops = (double)N_THREADS * ITERS * 4.0 * (2.0 * 8 * 8 * 64) / s / 1e12;
        std::printf("[ESIMD-REG] W4A4 (u4xs4, 8x8x64): %.2f ms  =>  %.2f TOPS\n", s * 1e3, tops);

        free(out, q);
    };
    bench_dpas();

    // 2. oneMKL FP16 GEMM on exact Qwen4 shapes!
    auto bench_mkl_f16 = [&](const char * label, int64_t M, int64_t N, int64_t K, int reps) {
        sycl::half * A = malloc_device<sycl::half>(M * K, q);
        sycl::half * B = malloc_device<sycl::half>(K * N, q);
        sycl::half * C = malloc_device<sycl::half>(M * N, q);
        q.memset(A, 0, M * K * sizeof(sycl::half));
        q.memset(B, 0, K * N * sizeof(sycl::half));
        q.memset(C, 0, M * N * sizeof(sycl::half)).wait();
        // Row-major C[M,N] = A[M,K] * B[N,K]^T  <=>  Col-major C^T[N,M] = B[K,N]^T * A[K,M]
        sycl::half alpha(1.0f), beta(0.0f);
        oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                                              N, M, K, alpha, B, K, A, K, beta, C, N).wait();
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            oneapi::mkl::blas::column_major::gemm(q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                                                  N, M, K, alpha, B, K, A, K, beta, C, N);
        }
        q.wait();
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
        double tflops = (2.0 * M * N * K) / s / 1e12;
        std::printf("[oneMKL-FP16] %-24s M=%5ld N=%5ld K=%4ld : %6.3f ms  =>  %6.2f TFLOPS\n",
                    label, M, N, K, s * 1e3, tflops);
        free(A, q); free(B, q); free(C, q);
    };

    bench_mkl_f16("GDN attn_qkv_gate", 4096, 12288, 2048, 20);
    bench_mkl_f16("GDN ssm_out",       4096,  2048, 4096, 20);
    bench_mkl_f16("HC w_down_inject",  4096,   260, 8192, 20);
    bench_mkl_f16("HC w_up",           4096,  8192,  256, 20);
    bench_mkl_f16("MoE gate+up (M=128)", 128, 1024, 2048, 50);
    bench_mkl_f16("MoE gate+up (M=512)", 512, 1024, 2048, 50);
    bench_mkl_f16("MoE down    (M=512)", 512, 2048,  512, 50);

    // 3. oneMKL FP16 gemm_batch (64 experts x M=512, N=1024, K=2048 -> 1/4 of a layer!)
    {
        constexpr int64_t NG = 64, M = 512, N = 1024, K = 2048;
        sycl::half * A = malloc_device<sycl::half>(NG * M * K, q);
        sycl::half * B = malloc_device<sycl::half>(NG * K * N, q);
        sycl::half * C = malloc_device<sycl::half>(NG * M * N, q);
        q.memset(A, 0, NG * M * K * sizeof(sycl::half));
        q.memset(B, 0, NG * K * N * sizeof(sycl::half));
        q.memset(C, 0, NG * M * N * sizeof(sycl::half)).wait();
        sycl::half alpha(1.0f), beta(0.0f);
        oneapi::mkl::blas::column_major::gemm_batch(
            q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
            N, M, K, alpha, B, K, K * N, A, K, M * K, beta, C, N, M * N, NG).wait();
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 5; ++r) {
            oneapi::mkl::blas::column_major::gemm_batch(
                q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                N, M, K, alpha, B, K, K * N, A, K, M * K, beta, C, N, M * N, NG);
        }
        q.wait();
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 5.0;
        double tflops = (2.0 * NG * M * N * K) / s / 1e12;
        std::printf("[oneMKL-FP16-BATCH] 64 experts gate+up (M=512): %6.3f ms  =>  %6.2f TFLOPS (40-layer eq: %.0f ms)\n",
                    s * 1e3, tflops, s * 4.0 * 40.0 * 1e3);
        free(A, q); free(B, q); free(C, q);
    }
    return 0;
}
