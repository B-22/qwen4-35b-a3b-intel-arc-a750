#include "gdn_wy_esimd.hpp"
#include "gpu_kernels.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    using namespace qwen4;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    const int32_t N = 2048;
    const int32_t n_chunks = (N + 31) / 32;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.3f);

    std::vector<float> h_conv(static_cast<size_t>(N) * SSM_CONV_DIM);
    std::vector<float> h_ba(static_cast<size_t>(N) * 2 * SSM_DT_RANK);
    std::vector<float> h_dt_bias(SSM_DT_RANK);
    std::vector<float> h_ssm_a(SSM_DT_RANK);
    for (auto & x : h_conv) x = dist(rng);
    for (auto & x : h_ba) x = dist(rng);
    for (int i = 0; i < SSM_DT_RANK; ++i) {
        h_dt_bias[i] = -1.0f + 0.05f * i;
        h_ssm_a[i]   = -0.5f - 0.02f * i;
    }

    float * d_conv    = sycl::malloc_device<float>(h_conv.size(), q);
    float * d_ba      = sycl::malloc_device<float>(h_ba.size(), q);
    float * d_dt_bias = sycl::malloc_device<float>(SSM_DT_RANK, q);
    float * d_ssm_a   = sycl::malloc_device<float>(SSM_DT_RANK, q);
    const size_t s_cnt = static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE;
    sycl::half * d_s_ref = sycl::malloc_device<sycl::half>(s_cnt, q);
    sycl::half * d_s_wy  = sycl::malloc_device<sycl::half>(s_cnt, q);
    float * d_o_ref   = sycl::malloc_device<float>(static_cast<size_t>(N) * SSM_VAL_DIM, q);
    float * d_o_wy    = sycl::malloc_device<float>(static_cast<size_t>(N) * SSM_VAL_DIM, q);
    auto * d_recs     = sycl::malloc_device<gpu::GdnWyChunkRec>(static_cast<size_t>(SSM_DT_RANK) * n_chunks, q);
    auto * d_qk       = sycl::malloc_device<gpu::GdnWyQKChunk>(static_cast<size_t>(SSM_N_GROUP) * n_chunks, q);

    q.memcpy(d_conv, h_conv.data(), h_conv.size() * sizeof(float));
    q.memcpy(d_ba, h_ba.data(), h_ba.size() * sizeof(float));
    q.memcpy(d_dt_bias, h_dt_bias.data(), SSM_DT_RANK * sizeof(float));
    q.memcpy(d_ssm_a, h_ssm_a.data(), SSM_DT_RANK * sizeof(float));
    q.memset(d_s_ref, 0, s_cnt * sizeof(sycl::half));
    q.memset(d_s_wy,  0, s_cnt * sizeof(sycl::half));
    gpu::launch_deltanet_l2_norm_qk(q, d_conv, N);
    q.wait_and_throw();

    // Reference
    gpu::launch_deltanet_recurrent_prefill_raw<false, sycl::half>(
        q, d_conv, d_ba, d_dt_bias, d_ssm_a, d_s_ref, d_o_ref, N, nullptr);
    q.wait_and_throw();

    // WY V3 ESIMD
    gpu::launch_gdn_wy_prep_v3_esimd(q, d_conv, d_ba, d_dt_bias, d_ssm_a, d_recs, d_qk, N);
    gpu::launch_gdn_wy_scan_v3_esimd<sycl::half>(q, d_conv, d_recs, d_qk, d_s_wy, d_o_wy, N);
    q.wait_and_throw();

    std::vector<float> o_ref(static_cast<size_t>(N) * SSM_VAL_DIM), o_wy(o_ref.size());
    std::vector<sycl::half> s_ref(s_cnt), s_wy(s_cnt);
    q.memcpy(o_ref.data(), d_o_ref, o_ref.size() * sizeof(float));
    q.memcpy(o_wy.data(),  d_o_wy,  o_wy.size() * sizeof(float));
    q.memcpy(s_ref.data(), d_s_ref, s_cnt * sizeof(sycl::half));
    q.memcpy(s_wy.data(),  d_s_wy,  s_cnt * sizeof(sycl::half));
    q.wait_and_throw();

    double max_o = 0.0, max_s = 0.0;
    for (size_t i = 0; i < o_ref.size(); ++i) max_o = std::max<double>(max_o, std::fabs(o_ref[i] - o_wy[i]));
    for (size_t i = 0; i < s_cnt; ++i) max_s = std::max<double>(max_s, std::fabs(float(s_ref[i]) - float(s_wy[i])));
    std::printf("Accuracy (N=%d): max_abs_out=%.6f, max_abs_state=%.6f\n", N, max_o, max_s);

    // Benchmark 30 layers x 32 chunks = 16,384 tokens (32 calls of N=512 per layer? 30 layers * 32 = 960 calls)
    const int ITERS = 30;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ITERS; ++i) {
        gpu::launch_deltanet_recurrent_prefill_raw<false, sycl::half>(
            q, d_conv, d_ba, d_dt_bias, d_ssm_a, d_s_ref, d_o_ref, N, nullptr);
    }
    q.wait_and_throw();
    double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    auto tp1 = std::chrono::steady_clock::now();
    for (int i = 0; i < ITERS; ++i) gpu::launch_gdn_wy_prep_v3_esimd(q, d_conv, d_ba, d_dt_bias, d_ssm_a, d_recs, d_qk, N);
    q.wait_and_throw();
    double p1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp1).count();

    auto tp2 = std::chrono::steady_clock::now();
    for (int i = 0; i < ITERS; ++i) gpu::launch_gdn_wy_scan_v3_esimd<sycl::half>(q, d_conv, d_recs, d_qk, d_s_wy, d_o_wy, N);
    q.wait_and_throw();
    double p2_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp2).count();

    double wy_ms = p1_ms + p2_ms;
    std::printf("Bench 30L x %d tok: ref=%.2f ms (16K=%.1f ms) | WY=%.2f ms (P1=%.2f + P2=%.2f, 16K=%.1f ms) | speedup=%.2fx\n",
                N, ref_ms, ref_ms * 8.0, wy_ms, p1_ms, p2_ms, wy_ms * 8.0, ref_ms / wy_ms);
    return 0;
}

