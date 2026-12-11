#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../../src/gemv_t2.hpp"

using namespace qwen4;
using namespace qwen4::gpu;
using namespace qwen4::gpu::fast;

// Q4_K SoA layout (144 B/blk, 100% lossless, 0 extra VRAM):
//   qs_plane  : [n_out][nb][4 (q=0..3)][32 B = 8 u32 for a=0..7] -> 2x uint4 coalesced per lane!
//   meta_plane: [n_out][nb][16 B = d, dmin, scales[12]]          -> 1x uint4 coalesced per lane!
inline size_t q4k_soa_meta_off(int32_t K, int32_t N) {
    return ((static_cast<size_t>(N) * (K / 2)) + 127u) & ~size_t(127u);
}
inline size_t q4k_soa_total(int32_t K, int32_t N) {
    return q4k_soa_meta_off(K, N) + static_cast<size_t>(N) * (K / 256) * 16;
}
void repack_q4k_aos_to_soa(const uint8_t * aos, int32_t K, int32_t N, uint8_t * soa) {
    const int32_t nb = K / 256;
    uint32_t * qs_dst = reinterpret_cast<uint32_t *>(soa);
    uint8_t  * mt_dst = soa + q4k_soa_meta_off(K, N);
    for (int32_t r = 0; r < N; ++r) {
        for (int32_t b = 0; b < nb; ++b) {
            const uint8_t * blk = aos + (static_cast<size_t>(r) * nb + b) * 144;
            std::memcpy(mt_dst + (static_cast<size_t>(r) * nb + b) * 16, blk, 16);
            uint32_t * dst_b = qs_dst + (static_cast<size_t>(r) * nb + b) * 32;
            for (int q = 0; q < 4; ++q) {
                for (int a = 0; a < 8; ++a) {
                    uint32_t w;
                    std::memcpy(&w, blk + 16 + 16 * a + 4 * q, 4);
                    dst_b[q * 8 + a] = w;
                }
            }
        }
    }
}

// Q5_K SoA layout (176 B/blk, 100% lossless, 0 extra VRAM):
//   qs_plane  : [n_out][nb][4 (q=0..3)][32 B = 8 u32 for a=0..3] -> 2x uint4 coalesced per lane!
//   qh_plane  : [n_out][nb][32 B]                                -> 1x uint2 coalesced per lane!
//   meta_plane: [n_out][nb][16 B = d, dmin, scales[12]]          -> 1x uint4 coalesced per lane!
inline size_t q5k_soa_qh_off(int32_t K, int32_t N) {
    return ((static_cast<size_t>(N) * (K / 2)) + 127u) & ~size_t(127u);
}
inline size_t q5k_soa_meta_off(int32_t K, int32_t N) {
    return ((q5k_soa_qh_off(K, N) + static_cast<size_t>(N) * (K / 8)) + 127u) & ~size_t(127u);
}
inline size_t q5k_soa_total(int32_t K, int32_t N) {
    return q5k_soa_meta_off(K, N) + static_cast<size_t>(N) * (K / 256) * 16;
}
void repack_q5k_aos_to_soa(const uint8_t * aos, int32_t K, int32_t N, uint8_t * soa) {
    const int32_t nb = K / 256;
    uint32_t * qs_dst = reinterpret_cast<uint32_t *>(soa);
    uint8_t  * qh_dst = soa + q5k_soa_qh_off(K, N);
    uint8_t  * mt_dst = soa + q5k_soa_meta_off(K, N);
    for (int32_t r = 0; r < N; ++r) {
        for (int32_t b = 0; b < nb; ++b) {
            const uint8_t * blk = aos + (static_cast<size_t>(r) * nb + b) * 176;
            std::memcpy(mt_dst + (static_cast<size_t>(r) * nb + b) * 16, blk, 16);
            std::memcpy(qh_dst + (static_cast<size_t>(r) * nb + b) * 32, blk + 16, 32);
            uint32_t * dst_b = qs_dst + (static_cast<size_t>(r) * nb + b) * 32;
            for (int q = 0; q < 4; ++q) {
                for (int a = 0; a < 4; ++a) {
                    uint32_t w0, w1;
                    std::memcpy(&w0, blk + 48 + 32 * a + 8 * q + 0, 4);
                    std::memcpy(&w1, blk + 48 + 32 * a + 8 * q + 4, 4);
                    dst_b[q * 8 + 2 * a + 0] = w0;
                    dst_b[q * 8 + 2 * a + 1] = w1;
                }
            }
        }
    }
}

template <int K, int WG, int GS>
void launch_q4k_soa_t2(sycl::queue & q, const uint8_t * soa, int32_t N, const BlockQ8_1 * xq, float * y) {
    constexpr int SG = 16, NB = K / 256, XNB = K / 32;
    constexpr int RWG = WG / SG;
    const size_t n_wg = (static_cast<size_t>(N) + RWG * GS - 1) / (RWG * GS);
    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(soa);
    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(soa + q4k_soa_meta_off(K, N));
    const BlockQ8_1 * x0 = xq, * x1 = xq + XNB;

    q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = item.get_sub_group();
        const int lid = static_cast<int>(sg.get_local_id()[0]);
        const int r0 = (static_cast<int>(item.get_group(0)) * RWG + static_cast<int>(item.get_local_id(0)) / SG) * GS;
        const int bi0 = lid >> 2; // 0..3
        const int qi  = lid & 3;  // 0..3
        float s0[GS]{}, s1[GS]{};
        for (int b0 = 0; b0 < NB; b0 += 4) {
            const int b = b0 + bi0;
            const BlockQ8_1 * bx0 = x0 + b * 8;
            const BlockQ8_1 * bx1 = x1 + b * 8;
            #pragma unroll
            for (int g = 0; g < GS; ++g) {
                const int r = r0 + g;
                if (r < N) {
                    const size_t rb = static_cast<size_t>(r) * NB + b;
                    const sycl::uint4 q0 = qs_p[rb * 8 + qi * 2 + 0];
                    const sycl::uint4 q1 = qs_p[rb * 8 + qi * 2 + 1];
                    const sycl::uint4 mt = mt_p[rb];
                    uint32_t v[12] = {q0.x(), q0.y(), q0.z(), q0.w(), q1.x(), q1.y(), q1.z(), q1.w(),
                                      mt.x(), mt.y(), mt.z(), mt.w()};
                    float o[2];
                    Dec2Q4_K::compute2(v, nullptr, qi, bx0, bx1, o);
                    s0[g] += o[0]; s1[g] += o[1];
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < GS; ++g) {
            const float a0 = sycl::reduce_over_group(sg, s0[g], sycl::plus<float>());
            const float a1 = sycl::reduce_over_group(sg, s1[g], sycl::plus<float>());
            const int r = r0 + g;
            if (lid == 0 && r < N) { y[r] = a0; y[N + r] = a1; }
        }
    });
}

template <int K, int WG, int GS>
void launch_q5k_soa_t2(sycl::queue & q, const uint8_t * soa, int32_t N, const BlockQ8_1 * xq, float * y) {
    constexpr int SG = 16, NB = K / 256, XNB = K / 32;
    constexpr int RWG = WG / SG;
    const size_t n_wg = (static_cast<size_t>(N) + RWG * GS - 1) / (RWG * GS);
    const sycl::uint4 * qs_p = reinterpret_cast<const sycl::uint4 *>(soa);
    const sycl::uint2 * qh_p = reinterpret_cast<const sycl::uint2 *>(soa + q5k_soa_qh_off(K, N));
    const sycl::uint4 * mt_p = reinterpret_cast<const sycl::uint4 *>(soa + q5k_soa_meta_off(K, N));
    const BlockQ8_1 * x0 = xq, * x1 = xq + XNB;

    q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = item.get_sub_group();
        const int lid = static_cast<int>(sg.get_local_id()[0]);
        const int r0 = (static_cast<int>(item.get_group(0)) * RWG + static_cast<int>(item.get_local_id(0)) / SG) * GS;
        const int bi0 = lid >> 2;
        const int qi  = lid & 3;
        float s0[GS]{}, s1[GS]{};
        for (int b0 = 0; b0 < NB; b0 += 4) {
            const int b = b0 + bi0;
            const BlockQ8_1 * bx0 = x0 + b * 8;
            const BlockQ8_1 * bx1 = x1 + b * 8;
            #pragma unroll
            for (int g = 0; g < GS; ++g) {
                const int r = r0 + g;
                if (r < N) {
                    const size_t rb = static_cast<size_t>(r) * NB + b;
                    const sycl::uint4 q0 = qs_p[rb * 8 + qi * 2 + 0];
                    const sycl::uint4 q1 = qs_p[rb * 8 + qi * 2 + 1];
                    const sycl::uint2 h  = qh_p[rb * 4 + qi];
                    const sycl::uint4 mt = mt_p[rb];
                    uint32_t v[14] = {q0.x(), q0.y(), q0.z(), q0.w(), q1.x(), q1.y(), q1.z(), q1.w(),
                                      h.x(), h.y(), mt.x(), mt.y(), mt.z(), mt.w()};
                    float o[2];
                    Dec2Q5_K::compute2(v, nullptr, qi, bx0, bx1, o);
                    s0[g] += o[0]; s1[g] += o[1];
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < GS; ++g) {
            const float a0 = sycl::reduce_over_group(sg, s0[g], sycl::plus<float>());
            const float a1 = sycl::reduce_over_group(sg, s1[g], sycl::plus<float>());
            const int r = r0 + g;
            if (lid == 0 && r < N) { y[r] = a0; y[N + r] = a1; }
        }
    });
}

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    constexpr int K = 2048;

    // 1. Q5_K attn_qkv_gate (12288 x 2048, x30 layers eq)
    {
        constexpr int N = 12288;
        const size_t aos_bytes = static_cast<size_t>(N) * (K / 256) * 176;
        const size_t soa_bytes = q5k_soa_total(K, N);
        std::vector<uint8_t> h_aos(aos_bytes), h_soa(soa_bytes);
        for (size_t i = 0; i < aos_bytes; ++i) h_aos[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
        // sanitize f16 d/dmin to small finite values
        for (int r = 0; r < N; ++r)
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = 0x2C00; // 0.0625
                std::memcpy(h_aos.data() + (static_cast<size_t>(r) * (K / 256) + b) * 176, &d, 2);
                std::memcpy(h_aos.data() + (static_cast<size_t>(r) * (K / 256) + b) * 176 + 2, &d, 2);
            }
        repack_q5k_aos_to_soa(h_aos.data(), K, N, h_soa.data());
        std::vector<BlockQ8_1> h_x(2 * (K / 32));
        for (auto & bx : h_x) { bx.d = 0.05f; bx.s = 1.0f; for (int i = 0; i < 8; ++i) bx.qs[i] = 0x01020304; }

        uint8_t * d_aos = sycl::malloc_device<uint8_t>(aos_bytes, q);
        uint8_t * d_soa = sycl::malloc_device<uint8_t>(soa_bytes, q);
        BlockQ8_1 * d_x = sycl::malloc_device<BlockQ8_1>(h_x.size(), q);
        float * d_y0 = sycl::malloc_device<float>(2 * N, q);
        float * d_y1 = sycl::malloc_device<float>(2 * N, q);
        q.memcpy(d_aos, h_aos.data(), aos_bytes);
        q.memcpy(d_soa, h_soa.data(), soa_bytes);
        q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(BlockQ8_1)).wait();

        launch_matmul_q8_1_t2_fast<GGMLType::Q5_K>(q, d_aos, K, N, d_x, d_y0);
        launch_q5k_soa_t2<K, 256, 1>(q, d_soa, N, d_x, d_y1);
        q.wait();
        std::vector<float> y0(2 * N), y1(2 * N);
        q.memcpy(y0.data(), d_y0, 2 * N * 4); q.memcpy(y1.data(), d_y1, 2 * N * 4).wait();
        float maxd = 0.0f;
        for (size_t i = 0; i < y0.size(); ++i) maxd = std::max(maxd, std::fabs(y0[i] - y1[i]));

        auto bench = [&](const char * name, auto fn) {
            for (int i = 0; i < 20; ++i) fn();
            q.wait();
            auto t0 = std::chrono::steady_clock::now();
            constexpr int IT = 100;
            for (int i = 0; i < IT; ++i) fn();
            q.wait();
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / IT;
            double gbps = (aos_bytes / 1e9) / (us * 1e-6);
            std::printf("Q5_K (12288x2048) %-14s: %6.2f us | %6.1f GB/s | 30L = %.3f ms\n", name, us, gbps, us * 30e-3);
        };
        std::printf("Q5_K max_abs_diff = %.3e\n", maxd);
        bench("AoS stock", [&]{ launch_matmul_q8_1_t2_fast<GGMLType::Q5_K>(q, d_aos, K, N, d_x, d_y0); });
        bench("SoA GS=1",  [&]{ launch_q5k_soa_t2<K, 256, 1>(q, d_soa, N, d_x, d_y1); });
        bench("SoA GS=2",  [&]{ launch_q5k_soa_t2<K, 256, 2>(q, d_soa, N, d_x, d_y1); });
        sycl::free(d_aos, q); sycl::free(d_soa, q); sycl::free(d_x, q); sycl::free(d_y0, q); sycl::free(d_y1, q);
    }

    // 2. Q4_K lm_head (248320 x 2048)
    {
        constexpr int N = 248320;
        const size_t aos_bytes = static_cast<size_t>(N) * (K / 256) * 144;
        const size_t soa_bytes = q4k_soa_total(K, N);
        std::vector<uint8_t> h_aos(aos_bytes), h_soa(soa_bytes);
        for (size_t i = 0; i < aos_bytes; ++i) h_aos[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFF);
        for (int r = 0; r < N; ++r)
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = 0x2C00;
                std::memcpy(h_aos.data() + (static_cast<size_t>(r) * (K / 256) + b) * 144, &d, 2);
                std::memcpy(h_aos.data() + (static_cast<size_t>(r) * (K / 256) + b) * 144 + 2, &d, 2);
            }
        repack_q4k_aos_to_soa(h_aos.data(), K, N, h_soa.data());
        std::vector<BlockQ8_1> h_x(2 * (K / 32));
        for (auto & bx : h_x) { bx.d = 0.05f; bx.s = 1.0f; for (int i = 0; i < 8; ++i) bx.qs[i] = 0x01020304; }

        uint8_t * d_aos = sycl::malloc_device<uint8_t>(aos_bytes, q);
        uint8_t * d_soa = sycl::malloc_device<uint8_t>(soa_bytes, q);
        BlockQ8_1 * d_x = sycl::malloc_device<BlockQ8_1>(h_x.size(), q);
        float * d_y0 = sycl::malloc_device<float>(2 * N, q);
        float * d_y1 = sycl::malloc_device<float>(2 * N, q);
        q.memcpy(d_aos, h_aos.data(), aos_bytes);
        q.memcpy(d_soa, h_soa.data(), soa_bytes);
        q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(BlockQ8_1)).wait();

        launch_matmul_q8_1_t2_fast<GGMLType::Q4_K>(q, d_aos, K, N, d_x, d_y0);
        launch_q4k_soa_t2<K, 256, 2>(q, d_soa, N, d_x, d_y1);
        q.wait();
        std::vector<float> y0(2 * N), y1(2 * N);
        q.memcpy(y0.data(), d_y0, 2 * N * 4); q.memcpy(y1.data(), d_y1, 2 * N * 4).wait();
        float maxd = 0.0f;
        for (size_t i = 0; i < y0.size(); ++i) maxd = std::max(maxd, std::fabs(y0[i] - y1[i]));

        auto bench = [&](const char * name, auto fn) {
            for (int i = 0; i < 10; ++i) fn();
            q.wait();
            auto t0 = std::chrono::steady_clock::now();
            constexpr int IT = 40;
            for (int i = 0; i < IT; ++i) fn();
            q.wait();
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / IT;
            double gbps = (aos_bytes / 1e9) / (us * 1e-6);
            std::printf("Q4_K (248320x2048) %-13s: %7.2f us | %6.1f GB/s\n", name, us, gbps);
        };
        std::printf("Q4_K max_abs_diff = %.3e\n", maxd);
        bench("AoS stock", [&]{ launch_matmul_q8_1_t2_fast<GGMLType::Q4_K>(q, d_aos, K, N, d_x, d_y0); });
        bench("SoA GS=1",  [&]{ launch_q4k_soa_t2<K, 256, 1>(q, d_soa, N, d_x, d_y1); });
        bench("SoA GS=2",  [&]{ launch_q4k_soa_t2<K, 256, 2>(q, d_soa, N, d_x, d_y1); });
        sycl::free(d_aos, q); sycl::free(d_soa, q); sycl::free(d_x, q); sycl::free(d_y0, q); sycl::free(d_y1, q);
    }
    return 0;
}
