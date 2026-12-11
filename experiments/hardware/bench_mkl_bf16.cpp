#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#include <chrono>
#include <cstdio>

using namespace sycl;
using bf16 = oneapi::mkl::bfloat16;

int main() {
    queue q(gpu_selector_v);

    auto bench_bf16_f32 = [&](const char * label, int64_t M, int64_t N, int64_t K, int reps) {
        bf16  * A = malloc_device<bf16>(M * K, q);
        bf16  * B = malloc_device<bf16>(K * N, q);
        float * C = malloc_device<float>(M * N, q);
        q.memset(A, 0, M * K * sizeof(bf16));
        q.memset(B, 0, K * N * sizeof(bf16));
        q.memset(C, 0, M * N * sizeof(float)).wait();
        float alpha = 1.0f, beta = 0.0f;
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
        std::printf("[oneMKL-BF16->F32] %-22s M=%5ld N=%5ld K=%4ld : %6.3f ms => %6.2f TFLOPS\n",
                    label, M, N, K, s * 1e3, tflops);
        free(A, q); free(B, q); free(C, q);
    };

    bench_bf16_f32("GDN attn_qkv_gate", 4096, 12288, 2048, 20);
    bench_bf16_f32("GDN ssm_out",       4096,  2048, 4096, 20);
    bench_bf16_f32("HC w_down_inject",  4096,   260, 8192, 20);
    bench_bf16_f32("HC w_up",           4096,  8192,  256, 20);
    bench_bf16_f32("QSA qkv_proj",      4096,  9216, 2048, 20);
    bench_bf16_f32("MoE shexp gate/up", 4096,   512, 2048, 20);

    // Also test variable-M group gemm_batch (BF16 -> F32) for 64 experts (M ~ 512)
    {
        constexpr int64_t NG = 64, M = 512, N = 1024, K = 2048;
        bf16  * A = malloc_device<bf16>(NG * M * K, q);
        bf16  * B = malloc_device<bf16>(NG * K * N, q);
        float * C = malloc_device<float>(NG * M * N, q);
        q.memset(A, 0, NG * M * K * sizeof(bf16));
        q.memset(B, 0, NG * K * N * sizeof(bf16));
        q.memset(C, 0, NG * M * N * sizeof(float)).wait();
        float alpha = 1.0f, beta = 0.0f;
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
        std::printf("[oneMKL-BF16-BATCH] 64 exp gate+up (M=512): %6.3f ms => %6.2f TFLOPS (40L eq: %.0f ms)\n",
                    s * 1e3, tflops, s * 4.0 * 40.0 * 1e3);
        free(A, q); free(B, q); free(C, q);
    }

    // Measure pure unpack bandwidth: write 48 MB BF16 (equivalent to GDN attn_qkv_gate [12288, 2048])
    {
        constexpr size_t N_ELEMS = 12288ull * 2048ull;
        uint8_t * src = malloc_device<uint8_t>(N_ELEMS / 256 * 176, q);
        uint16_t * dst = malloc_device<uint16_t>(N_ELEMS, q);
        q.memset(src, 0, N_ELEMS / 256 * 176).wait();
        auto run_copy = [&]() {
            q.parallel_for(range<1>(N_ELEMS / 8), [=](id<1> idx) {
                reinterpret_cast<sycl::ushort8 *>(dst)[idx[0]] = sycl::ushort8(0x3f80);
            });
        };
        run_copy(); q.wait();
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 50; ++r) run_copy();
        q.wait();
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 50.0;
        std::printf("[UNPACK-WRITE] 48 MB BF16 write: %.3f ms => %.1f GB/s (30L eq: %.1f ms)\n",
                    s * 1e3, (N_ELEMS * 2.0) / s / 1e9, s * 30.0 * 1e3);
        free(src, q); free(dst, q);
    }
    return 0;
}
