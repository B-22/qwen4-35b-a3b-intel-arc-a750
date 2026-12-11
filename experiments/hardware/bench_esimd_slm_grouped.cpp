#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <chrono>
#include <cstdio>
#include <cstdint>

using namespace sycl;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx   = sycl::ext::intel::esimd::xmx;

// Single-launch ESIMD BF16->FP32 Grouped GEMM with 4x4 Work-Group SLM sharing!
// WG = 16 ESIMD HW threads (4x4): each thread owns 16x16 output -> WG owns 64x64 output!
// Per K_STEP = 32 (2 DPAS steps of 16):
//   SLM A: 64 * 32 * 2 = 4 KB
//   SLM B: 32 * 64 * 2 = 4 KB (VNNI-2 packed)
//   Total SLM = 8 KB -> 8 WGs per Xe-core = 100% occupancy + 0 spills in 128-GRF mode!
static void bench_bf16_slm(queue & q, const char * label, int n_exp, int M, int N, int K, int reps) {
    const int nb32 = K / 32;
    const size_t sz_a = (size_t)n_exp * M * K;
    const size_t sz_b = (size_t)n_exp * (N / 8) * (K / 16) * 128; // VNNI-2 [N/8][K/16][128]
    const size_t sz_c = (size_t)n_exp * M * N;
    uint16_t * A = malloc_device<uint16_t>(sz_a, q);
    uint16_t * B = malloc_device<uint16_t>(sz_b, q);
    float    * C = malloc_device<float>(sz_c, q);
    q.memset(A, 0x3c, sz_a * 2);
    q.memset(B, 0x3c, sz_b * 2);
    q.memset(C, 0, sz_c * sizeof(float)).wait();

    constexpr int BM = 64, BN = 64, WG = 16;
    const int gm = M / BM;
    const int gn = N / BN;
    const size_t n_wgs = (size_t)n_exp * gm * gn;

    auto launch = [&]() {
        q.parallel_for(nd_range<1>(n_wgs * WG, WG), [=](nd_item<1> item) SYCL_ESIMD_KERNEL {
            esimd::slm_init<8192 + 8192>(); // 4KB A + 4KB B (16KB aligned)
            constexpr uint32_t SLM_A = 0;
            constexpr uint32_t SLM_B = 4096;

            const size_t wg  = item.get_group(0);
            const int lid    = (int)item.get_local_id(0); // 0..15
            const int tm     = lid >> 2; // 0..3 (16 rows each)
            const int tn     = lid & 3;  // 0..3 (16 cols each)

            const int e   = (int)(wg / ((size_t)gm * gn));
            const int rem = (int)(wg % ((size_t)gm * gn));
            const int m0  = (rem / gn) * BM;
            const int n0  = (rem % gn) * BN;

            esimd::simd<float, 64> acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

            const uint16_t * a_exp = A + (size_t)e * M * K;
            const uint16_t * b_exp = B + (size_t)e * (N / 8) * (K / 16) * 128;

            #pragma unroll 1
            for (int kb = 0; kb < nb32; ++kb) {
                // 16 threads cooperatively load A[64, 32] (4 rows per thread) into SLM_A
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int row = lid * 4 + r;
                    esimd::simd<uint16_t, 32> av = esimd::block_load<uint16_t, 32>(a_exp + (size_t)(m0 + row) * K + kb * 32);
                    // Store as two 16-elem halves so DPAS A loads are contiguous [2][64][16]
                    esimd::slm_block_store<uint16_t, 16>(SLM_A + (0 * 64 + row) * 32, av.template select<16, 1>(0));
                    esimd::slm_block_store<uint16_t, 16>(SLM_A + (1 * 64 + row) * 32, av.template select<16, 1>(16));
                }
                // 16 threads cooperatively load B[8 N-blocks x 2 K-blocks = 16 blocks of 128 bf16] into SLM_B
                {
                    const int nb_l = lid >> 1; // 0..7 (8 N-blocks = 64 cols)
                    const int ks   = lid & 1;  // 0..1 (2 K-blocks of 16)
                    const int nb_g = (n0 / 8) + nb_l;
                    esimd::simd<uint16_t, 128> bv =
                        esimd::block_load<uint16_t, 128>(b_exp + ((size_t)nb_g * (K / 16) + kb * 2 + ks) * 128);
                    esimd::slm_block_store<uint16_t, 128>(SLM_B + ((ks * 8 + nb_l) * 128) * 2, bv);
                }
                esimd::barrier();

                // 2 K-steps of 16: each thread loads 2 A (16x16) and 2 B (16x16) from SLM -> 4 DPAS!
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    esimd::simd<uint16_t, 128> a0 = esimd::slm_block_load<uint16_t, 128>(SLM_A + (ks * 64 + tm * 16 + 0) * 32);
                    esimd::simd<uint16_t, 128> a1 = esimd::slm_block_load<uint16_t, 128>(SLM_A + (ks * 64 + tm * 16 + 8) * 32);
                    esimd::simd<uint16_t, 128> b0 = esimd::slm_block_load<uint16_t, 128>(SLM_B + ((ks * 8 + tn * 2 + 0) * 128) * 2);
                    esimd::simd<uint16_t, 128> b1 = esimd::slm_block_load<uint16_t, 128>(SLM_B + ((ks * 8 + tn * 2 + 1) * 128) * 2);
                    acc00 = xmx::dpas<8, 8, float, float, uint16_t, uint16_t, xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc00, b0, a0);
                    acc01 = xmx::dpas<8, 8, float, float, uint16_t, uint16_t, xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc01, b1, a0);
                    acc10 = xmx::dpas<8, 8, float, float, uint16_t, uint16_t, xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc10, b0, a1);
                    acc11 = xmx::dpas<8, 8, float, float, uint16_t, uint16_t, xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc11, b1, a1);
                }
                esimd::barrier();
            }

            float * c_exp = C + (size_t)e * M * N;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                esimd::block_store<float, 8>(c_exp + (size_t)(m0 + tm * 16 + r) * N + n0 + tn * 16 + 0, acc00.template select<8, 1>(r * 8));
                esimd::block_store<float, 8>(c_exp + (size_t)(m0 + tm * 16 + r) * N + n0 + tn * 16 + 8, acc01.template select<8, 1>(r * 8));
                esimd::block_store<float, 8>(c_exp + (size_t)(m0 + tm * 16 + 8 + r) * N + n0 + tn * 16 + 0, acc10.template select<8, 1>(r * 8));
                esimd::block_store<float, 8>(c_exp + (size_t)(m0 + tm * 16 + 8 + r) * N + n0 + tn * 16 + 8, acc11.template select<8, 1>(r * 8));
            }
        });
    };

    launch(); q.wait();
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) launch();
    q.wait();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
    double tflops = (2.0 * n_exp * M * N * K) / s / 1e12;
    std::printf("[ESIMD-BF16-SLM 64x64] %-18s (%3d exp x M=%3d N=%4d K=%4d): %6.3f ms => %6.2f TFLOPS (40L eq: %5.1f ms)\n",
                label, n_exp, M, N, K, s * 1e3, tflops, s * 40.0 * 1e3);
    free(A, q); free(B, q); free(C, q);
}

int main() {
    queue q(gpu_selector_v);
    bench_bf16_slm(q, "MoE gate+up", 256, 512, 1024, 2048, 3);
    bench_bf16_slm(q, "MoE down",    256, 512, 2048,  512, 3);
    return 0;
}
