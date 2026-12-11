#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace sycl;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx   = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

int main() {
    queue q(gpu_selector_v);
    constexpr int M = 64, N = 64, K = 64;
    std::vector<uint16_t> hA(M * K), hB_row(N * K), hB_vnni((N / 8) * (K / 16) * 128);
    for (int i = 0; i < M * K; ++i) hA[i] = sycl::bit_cast<uint16_t>(bf16(((i * 17) % 23 - 11) * 0.1f));
    for (int i = 0; i < N * K; ++i) hB_row[i] = sycl::bit_cast<uint16_t>(bf16(((i * 13) % 19 - 9) * 0.1f));

    // Pack B[N, K] row-major -> VNNI-2 [N/8][K/16][k_pair=0..7][n_lane=0..7][2]
    for (int nb = 0; nb < N / 8; ++nb) {
        for (int kb = 0; kb < K / 16; ++kb) {
            uint16_t * dst = hB_vnni.data() + ((nb * (K / 16) + kb) * 128);
            for (int kp = 0; kp < 8; ++kp) {
                for (int nl = 0; nl < 8; ++nl) {
                    dst[(kp * 8 + nl) * 2 + 0] = hB_row[(nb * 8 + nl) * K + kb * 16 + kp * 2 + 0];
                    dst[(kp * 8 + nl) * 2 + 1] = hB_row[(nb * 8 + nl) * K + kb * 16 + kp * 2 + 1];
                }
            }
        }
    }

    uint16_t * dA = malloc_device<uint16_t>(M * K, q);
    uint16_t * dB = malloc_device<uint16_t>(hB_vnni.size(), q);
    float    * dC = malloc_device<float>(M * N, q);
    q.memcpy(dA, hA.data(), M * K * 2);
    q.memcpy(dB, hB_vnni.data(), hB_vnni.size() * 2);
    q.memset(dC, 0, M * N * 4).wait();

    q.parallel_for(nd_range<1>(16, 16), [=](nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<8192>();
        constexpr uint32_t SLM_A = 0, SLM_B = 4096;
        const int lid = (int)item.get_local_id(0);
        const int tm = lid >> 2, tn = lid & 3;
        esimd::simd<float, 64> acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
        for (int kb = 0; kb < K / 32; ++kb) {
            for (int r = 0; r < 4; ++r) {
                const int row = lid * 4 + r;
                esimd::simd<uint16_t, 32> av = esimd::block_load<uint16_t, 32>(dA + row * K + kb * 32);
                esimd::slm_block_store<uint16_t, 16>(SLM_A + (0 * 64 + row) * 32, av.template select<16, 1>(0));
                esimd::slm_block_store<uint16_t, 16>(SLM_A + (1 * 64 + row) * 32, av.template select<16, 1>(16));
            }
            {
                const int nb_l = lid >> 1, ks = lid & 1;
                esimd::simd<uint16_t, 128> bv = esimd::block_load<uint16_t, 128>(dB + (nb_l * (K / 16) + kb * 2 + ks) * 128);
                esimd::slm_block_store<uint16_t, 128>(SLM_B + ((ks * 8 + nb_l) * 128) * 2, bv);
            }
            esimd::barrier();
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
        for (int r = 0; r < 8; ++r) {
            esimd::block_store<float, 8>(dC + (tm * 16 + r) * N + tn * 16 + 0, acc00.template select<8, 1>(r * 8));
            esimd::block_store<float, 8>(dC + (tm * 16 + r) * N + tn * 16 + 8, acc01.template select<8, 1>(r * 8));
            esimd::block_store<float, 8>(dC + (tm * 16 + 8 + r) * N + tn * 16 + 0, acc10.template select<8, 1>(r * 8));
            esimd::block_store<float, 8>(dC + (tm * 16 + 8 + r) * N + tn * 16 + 8, acc11.template select<8, 1>(r * 8));
        }
    }).wait();

    std::vector<float> hC(M * N);
    q.memcpy(hC.data(), dC, M * N * 4).wait();
    float max_diff = 0.0f;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) {
                ref += float(sycl::bit_cast<bf16>(hA[m * K + k])) * float(sycl::bit_cast<bf16>(hB_row[n * K + k]));
            }
            max_diff = std::max(max_diff, std::fabs(hC[m * N + n] - ref));
        }
    }
    std::printf("ESIMD BF16 VNNI-2 vs CPU exact ref: max_abs_diff = %.8f\n", max_diff);
    free(dA, q); free(dB, q); free(dC, q);
    return max_diff < 1e-4f ? 0 : 1;
}
