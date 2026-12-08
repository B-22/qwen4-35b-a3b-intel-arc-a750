#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

template <int SG_SIZE>
void run_gemv_probe(
        sycl::queue & q,
        const uint8_t * d_w_u8,
        const float * d_x,
        float * d_y,
        int n_experts,
        int n_rows,
        int row_bytes,
        int k_dim,
        const char * label) {
    // 1 sub-group per (expert, row). Since row_bytes (2176 for Q8_0, 1088 for IQ4_XS) is a multiple of 16 bytes,
    // adjacent lanes read adjacent 16-byte chunks (uint4) cleanly coalesced along K, matching GGUF layout!
    constexpr int WG_SIZE = 128;
    const int total_rows = n_experts * n_rows;
    const int row_vec4 = row_bytes / 16;
    const size_t global_threads = static_cast<size_t>(total_rows) * SG_SIZE;
    const size_t total_bytes = static_cast<size_t>(total_rows) * row_bytes;

    auto launch = [&]() {
        return q.submit([&](sycl::handler & h) {
            h.parallel_for(
                sycl::nd_range<1>(global_threads, WG_SIZE),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                    auto sg = item.get_sub_group();
                    const int gid_row = static_cast<int>(item.get_global_id(0)) / SG_SIZE;
                    if (gid_row >= total_rows) return;
                    const int lid = static_cast<int>(sg.get_local_id()[0]);

                    const sycl::uint4 * row_v4 = reinterpret_cast<const sycl::uint4 *>(
                        d_w_u8 + static_cast<size_t>(gid_row) * row_bytes);

                    float acc = 0.0f;
                    for (int idx = lid; idx < row_vec4; idx += SG_SIZE) {
                        const sycl::uint4 v = row_v4[idx];
                        // Lightweight ALU proxy matching int8/nibble dot accumulation
                        const uint32_t s0 = (v.x() ^ v.y()) + (v.z() ^ v.w());
                        const int k_idx = (idx * 16) % k_dim;
                        acc += static_cast<float>(static_cast<int32_t>(s0 & 0xffu) - 128) * d_x[k_idx];
                    }
                    const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lid == 0) {
                        d_y[gid_row] = sum;
                    }
                });
        });
    };

    for (int i = 0; i < 10; ++i) launch().wait();

    constexpr int iters = 100;
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) launch();
    q.wait_and_throw();
    auto t1 = Clock::now();

    const double avg_s = elapsed_sec(t0, t1) / iters;
    const double gbps = (static_cast<double>(total_bytes) / 1e9) / avg_s;
    std::printf("  %-26s sg=%2d : %8.2f us/call   eff_bw=%7.2f GB/s\n",
                label, SG_SIZE, avg_s * 1e6, gbps);
}

} // namespace

int main() {
    auto t_prog0 = Clock::now();

    sycl::device dev;
    try {
        dev = sycl::device(sycl::gpu_selector_v);
    } catch (const sycl::exception & e) {
        std::fprintf(stderr, "Failed to find GPU device: %s\n", e.what());
        return 1;
    }

    sycl::context ctx(dev);
    sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
    auto t_ctx = Clock::now();

    std::printf("=== 1. Device Properties (ctx init %.3f s) ===\n", elapsed_sec(t_prog0, t_ctx));
    std::printf("  Name               : %s\n", dev.get_info<sycl::info::device::name>().c_str());
    std::printf("  Vendor             : %s\n", dev.get_info<sycl::info::device::vendor>().c_str());
    std::printf("  Driver version     : %s\n", dev.get_info<sycl::info::device::driver_version>().c_str());
    std::printf("  Max compute units  : %u\n", dev.get_info<sycl::info::device::max_compute_units>());
    std::printf("  Max work group sz  : %zu\n", dev.get_info<sycl::info::device::max_work_group_size>());
    auto sg_sizes = dev.get_info<sycl::info::device::sub_group_sizes>();
    std::printf("  Sub-group sizes    :");
    for (auto s : sg_sizes) std::printf(" %zu", s);
    std::printf("\n");
    const size_t global_mem = dev.get_info<sycl::info::device::global_mem_size>();
    const size_t max_alloc  = dev.get_info<sycl::info::device::max_mem_alloc_size>();
    const size_t local_mem  = dev.get_info<sycl::info::device::local_mem_size>();
    const bool has_fp16     = dev.has(sycl::aspect::fp16);
    const bool has_atomic64 = dev.has(sycl::aspect::atomic64);
    std::printf("  Global mem size    : %.2f MiB (%.3f GiB)\n", global_mem / (1024.0 * 1024.0), global_mem / (1024.0 * 1024.0 * 1024.0));
    std::printf("  Max mem alloc size : %.2f MiB (%.3f GiB)\n", max_alloc / (1024.0 * 1024.0), max_alloc / (1024.0 * 1024.0 * 1024.0));
    std::printf("  Local mem (SLM)    : %.2f KiB\n", local_mem / 1024.0);
    std::printf("  Aspect fp16        : %s\n", has_fp16 ? "yes" : "no");
    std::printf("  Aspect atomic64    : %s\n\n", has_atomic64 ? "yes" : "no");

    // 2. Multi-chunk VRAM allocation test (2048 + 3 x 1600 = 6848 MiB = 6.69 GiB) + single 4800 MiB probe
    std::printf("=== 2. Multi-Chunk VRAM Allocation Test (no malloc_shared) ===\n");
    {
        void * p_dense = nullptr;
        std::vector<void *> chunks(3, nullptr);
        uint64_t * d_chk = nullptr;
        uint8_t * h_src = nullptr;
        uint8_t * h_dst = nullptr;
        auto cleanup_sec2 = [&]() {
            if (h_dst) sycl::free(h_dst, q);
            if (h_src) sycl::free(h_src, q);
            if (d_chk) sycl::free(d_chk, q);
            for (void * p : chunks) {
                if (p) sycl::free(p, q);
            }
            if (p_dense) sycl::free(p_dense, q);
        };
        try {
            constexpr size_t dense_bytes = size_t(2048) << 20;
            constexpr size_t chunk_bytes = size_t(1600) << 20;
            p_dense = sycl::malloc_device(dense_bytes, q);
            if (!p_dense) throw std::runtime_error("malloc_device failed (nullptr) for dense_buf (2048 MiB)");
            for (int c = 0; c < 3; ++c) {
                chunks[c] = sycl::malloc_device(chunk_bytes, q);
                if (!chunks[c]) {
                    throw std::runtime_error("malloc_device failed (nullptr) for cache_chunk[" + std::to_string(c) + "] (1600 MiB)");
                }
            }
            d_chk = sycl::malloc_device<uint64_t>(1, q);
            if (!d_chk) throw std::runtime_error("malloc_device failed (nullptr) for d_chk");

            auto touch_and_verify = [&](void * ptr, size_t nbytes, uint32_t seed, const char * label) {
                constexpr size_t page_stride = 4096;
                const size_t n_pts = nbytes / page_stride;
                uint32_t * u32p = static_cast<uint32_t *>(ptr);
                constexpr size_t u32_stride = page_stride / sizeof(uint32_t);
                q.memset(d_chk, 0, sizeof(uint64_t));
                q.parallel_for(sycl::range<1>(n_pts), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const uint32_t val = static_cast<uint32_t>(i * 2654435761u) ^ seed;
                    u32p[i * u32_stride] = val;
                });
                q.parallel_for(sycl::range<1>(n_pts), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> sum(*d_chk);
                    sum.fetch_add(u32p[i * u32_stride]);
                });
                uint64_t got = 0;
                q.memcpy(&got, d_chk, sizeof(uint64_t)).wait_and_throw();
                uint64_t expected = 0;
                for (size_t i = 0; i < n_pts; ++i) {
                    expected += static_cast<uint32_t>(i * 2654435761u) ^ seed;
                }
                std::printf("  %-18s: %6.1f MiB touched (%zu pages) checksum=%s\n",
                            label, nbytes / (1024.0 * 1024.0), n_pts,
                            (got == expected) ? "OK" : "MISMATCH");
                if (got != expected) {
                    throw std::runtime_error("VRAM checksum mismatch");
                }
            };

            touch_and_verify(p_dense, dense_bytes, 0x1111u, "dense_buf");
            touch_and_verify(chunks[0], chunk_bytes, 0x2222u, "cache_chunk[0]");
            touch_and_verify(chunks[1], chunk_bytes, 0x3333u, "cache_chunk[1]");
            touch_and_verify(chunks[2], chunk_bytes, 0x4444u, "cache_chunk[2]");

            // High-VRAM Small-BAR DMA round-trip test at tail of 6.69 GiB pool
            constexpr size_t dma_bytes = 1703936; // 1.625 MiB (1 MoE expert)
            h_src = sycl::malloc_host<uint8_t>(dma_bytes, q);
            h_dst = sycl::malloc_host<uint8_t>(dma_bytes, q);
            if (!h_src || !h_dst) {
                throw std::runtime_error("malloc_host failed (nullptr) for High-VRAM DMA test");
            }
            for (size_t i = 0; i < dma_bytes; ++i) {
                const uint8_t v = static_cast<uint8_t>(((i * 1315423911u) >> 16) ^ 0xA5u);
                h_src[i] = v ? v : 0x5Au;
            }
            std::memset(h_dst, 0, dma_bytes);

            uint8_t * d_tail = static_cast<uint8_t *>(chunks[2]) + (chunk_bytes - dma_bytes);
            q.memcpy(d_tail, h_src, dma_bytes);
            q.memcpy(h_dst, d_tail, dma_bytes);
            q.wait_and_throw();

            const bool dma_ok = (std::memcmp(h_src, h_dst, dma_bytes) == 0);
            std::printf("  High-VRAM DMA round-trip (6.69 GiB tail): %s\n", dma_ok ? "OK" : "MISMATCH");
            if (!dma_ok) {
                throw std::runtime_error("High-VRAM DMA round-trip MISMATCH");
            }

            cleanup_sec2();
            std::printf("  Total 4-chunk allocation: 6848.0 MiB (6.69 GiB) PASSED\n");
        } catch (const std::exception & e) {
            cleanup_sec2();
            std::printf("  Multi-chunk 6848 MiB FAILED: %s\n", e.what());
        }
    }

    try {
        void * big = sycl::malloc_device(size_t(4800) << 20, q);
        if (!big) {
            std::printf("  Single 4800 MiB probe   : FAILED (malloc_device returned nullptr)\n\n");
        } else {
            q.memset(big, 0x5A, 4096).wait_and_throw();
            sycl::free(big, q);
            std::printf("  Single 4800 MiB probe   : SUCCEEDED\n\n");
        }
    } catch (const sycl::exception & e) {
        std::printf("  Single 4800 MiB probe   : FAILED (%s)\n\n", e.what());
    }

    // 3. Peak GDDR6 Device-to-Device streaming bandwidth (256 MiB float4 copy)
    std::printf("=== 3. GDDR6 Device-to-Device Streaming Bandwidth (256 MiB float4) ===\n");
    {
        constexpr size_t bytes = size_t(256) << 20;
        constexpr size_t count = bytes / sizeof(sycl::float4);
        sycl::float4 * d_src = sycl::malloc_device<sycl::float4>(count, q);
        sycl::float4 * d_dst = sycl::malloc_device<sycl::float4>(count, q);
        if (!d_src || !d_dst) {
            if (d_src) sycl::free(d_src, q);
            if (d_dst) sycl::free(d_dst, q);
            std::fprintf(stderr, "Section 3: malloc_device returned nullptr\n");
            return 1;
        }
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            const float f = static_cast<float>(idx[0] & 1023);
            d_src[idx] = sycl::float4(f, f + 1.0f, f + 2.0f, f + 3.0f);
        }).wait();

        auto run_copy = [&]() {
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
                d_dst[idx] = d_src[idx];
            });
        };
        for (int i = 0; i < 5; ++i) run_copy();
        q.wait_and_throw();

        constexpr int iters = 20;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) run_copy();
        q.wait_and_throw();
        auto t1 = Clock::now();

        sycl::float4 check{};
        q.memcpy(&check, d_dst + 42, sizeof(check)).wait();
        const double avg_s = elapsed_sec(t0, t1) / iters;
        const double gbps = (2.0 * static_cast<double>(bytes) / 1e9) / avg_s;
        std::printf("  256 MiB D2D copy: %.3f ms/iter   eff_bw=%.2f GB/s (verify=%.1f)\n\n",
                    avg_s * 1e3, gbps, check.x());
        sycl::free(d_src, q);
        sycl::free(d_dst, q);
    }

    // 4. PCIe 3.0 x16 Host <-> Device DMA Bandwidth under 256 MB BAR2
    std::printf("=== 4. PCIe Host <-> Device DMA Bandwidth (Pinned malloc_host vs Pageable) ===\n");
    {
        constexpr size_t sz_exp = 1703936; // exact 1 Qwen4-35B-A3B MoE expert (1.625 MiB)
        constexpr size_t sz_16  = size_t(16) << 20;
        constexpr size_t sz_128 = size_t(128) << 20;

        uint8_t * h_pin = sycl::malloc_host<uint8_t>(sz_128, q);
        uint8_t * d_buf = sycl::malloc_device<uint8_t>(sz_128, q);
        if (!h_pin || !d_buf) {
            if (h_pin) sycl::free(h_pin, q);
            if (d_buf) sycl::free(d_buf, q);
            std::fprintf(stderr, "Section 4: malloc returned nullptr\n");
            return 1;
        }
        for (size_t i = 0; i < sz_128; i += 4096) h_pin[i] = static_cast<uint8_t>(i);
        q.memset(d_buf, 0x33, sz_128).wait();

        auto bench_xfer = [&](const char * name, size_t nbytes, bool h2d, bool pinned, int iters) {
            std::vector<uint8_t> h_page;
            if (!pinned) h_page.assign(nbytes, 0x77);
            uint8_t * h_ptr = pinned ? h_pin : h_page.data();
            for (int i = 0; i < 5; ++i) {
                if (h2d) q.memcpy(d_buf, h_ptr, nbytes).wait();
                else     q.memcpy(h_ptr, d_buf, nbytes).wait();
            }
            auto t0 = Clock::now();
            for (int i = 0; i < iters; ++i) {
                if (h2d) q.memcpy(d_buf, h_ptr, nbytes);
                else     q.memcpy(h_ptr, d_buf, nbytes);
            }
            q.wait_and_throw();
            auto t1 = Clock::now();
            const double avg_s = elapsed_sec(t0, t1) / iters;
            const double gbps = (static_cast<double>(nbytes) / 1e9) / avg_s;
            std::printf("  %-32s: %8.2f us/xfer   bw=%6.2f GB/s\n", name, avg_s * 1e6, gbps);
        };

        bench_xfer("Pinned H2D  1.625 MiB (1 expert)", sz_exp, true,  true, 30);
        bench_xfer("Pinned D2H  1.625 MiB (1 expert)", sz_exp, false, true, 30);
        bench_xfer("Pageable H2D 1.625 MiB",           sz_exp, true,  false, 30);
        bench_xfer("Pinned H2D   16 MiB",              sz_16,  true,  true, 30);
        bench_xfer("Pinned D2H   16 MiB",              sz_16,  false, true, 30);
        bench_xfer("Pinned H2D  128 MiB",              sz_128, true,  true, 10);
        bench_xfer("Pinned D2H  128 MiB",              sz_128, false, true, 10);

        // Dual-queue DMA + Compute Overlap test
        std::printf("\n=== 5. Dual-Queue DMA + Compute Overlap ===\n");
        sycl::queue q_compute(ctx, dev, sycl::property::queue::in_order{});
        sycl::queue q_dma(ctx, dev, sycl::property::queue::in_order{});

        constexpr size_t fcount = (size_t(64) << 20) / sizeof(float); // 64M floats = 256 MiB
        float * d_comp = sycl::malloc_device<float>(fcount, q_compute);
        if (!d_comp) {
            sycl::free(h_pin, q);
            sycl::free(d_buf, q);
            std::fprintf(stderr, "Section 5: malloc_device returned nullptr\n");
            return 1;
        }
        q_compute.memset(d_comp, 0, fcount * sizeof(float)).wait();

        auto launch_compute = [&]() {
            return q_compute.parallel_for(sycl::range<1>(fcount), [=](sycl::id<1> idx) {
                float x = static_cast<float>(idx[0] & 255) * 0.01f;
                for (int r = 0; r < 16; ++r) {
                    x = sycl::fma(x, 1.0001f, 0.0003f);
                }
                d_comp[idx] = x;
            });
        };
        auto launch_dma = [&]() {
            return q_dma.memcpy(d_buf, h_pin, sz_16);
        };

        for (int i = 0; i < 3; ++i) { launch_compute().wait(); launch_dma().wait(); }

        constexpr int o_iters = 15;
        auto tc0 = Clock::now();
        for (int i = 0; i < o_iters; ++i) launch_compute();
        q_compute.wait_and_throw();
        auto tc1 = Clock::now();

        auto td0 = Clock::now();
        for (int i = 0; i < o_iters; ++i) launch_dma();
        q_dma.wait_and_throw();
        auto td1 = Clock::now();

        auto tb0 = Clock::now();
        for (int i = 0; i < o_iters; ++i) {
            launch_compute();
            launch_dma();
        }
        q_compute.wait_and_throw();
        q_dma.wait_and_throw();
        auto tb1 = Clock::now();

        const double ms_c = elapsed_sec(tc0, tc1) * 1e3 / o_iters;
        const double ms_d = elapsed_sec(td0, td1) * 1e3 / o_iters;
        const double ms_b = elapsed_sec(tb0, tb1) * 1e3 / o_iters;
        const double savings_pct = ((ms_c + ms_d) - ms_b) / std::min(ms_c, ms_d) * 100.0;
        std::printf("  Compute solo (64M*16 FMA): %.3f ms | DMA solo (16 MiB): %.3f ms\n", ms_c, ms_d);
        std::printf("  Concurrent dual-queue    : %.3f ms (seq=%.3f ms, hidden=%.1f%% of min)\n\n",
                    ms_b, ms_c + ms_d, savings_pct);

        sycl::free(d_comp, q_compute);
        sycl::free(h_pin, q);
        sycl::free(d_buf, q);
    }

    // 6. Sub-group GEMV Bandwidth Probe (sg=16 vs sg=32) on Q8_0 (2048->2048) & IQ4_XS (8 experts x 2048->512)
    std::printf("=== 6. Sub-Group Coalesced GEMV Bandwidth Probe ===\n");
    {
        constexpr int q8_row_bytes = (2048 / 32) * 34;     // 2176 B
        constexpr int iq_row_bytes = (2048 / 256) * 136;   // 1088 B
        constexpr size_t max_w_bytes = size_t(8) * 512 * iq_row_bytes; // 4,456,448 B (same as 2048 * 2176)
        uint8_t * d_w = sycl::malloc_device<uint8_t>(max_w_bytes, q);
        float * d_x = sycl::malloc_device<float>(2048, q);
        float * d_y = sycl::malloc_device<float>(4096, q);
        if (!d_w || !d_x || !d_y) {
            if (d_w) sycl::free(d_w, q);
            if (d_x) sycl::free(d_x, q);
            if (d_y) sycl::free(d_y, q);
            std::fprintf(stderr, "Section 6: malloc_device returned nullptr\n");
            return 1;
        }
        q.memset(d_w, 0x5A, max_w_bytes).wait();
        q.parallel_for(sycl::range<1>(2048), [=](sycl::id<1> idx) { d_x[idx] = 0.01f; }).wait();

        bool has_16 = false, has_32 = false;
        for (auto s : sg_sizes) {
            if (s == 16) has_16 = true;
            if (s == 32) has_32 = true;
        }
        if (has_16) {
            run_gemv_probe<16>(q, d_w, d_x, d_y, 1, 2048, q8_row_bytes, 2048, "Q8_0 (2048->2048)");
            run_gemv_probe<16>(q, d_w, d_x, d_y, 8,  512, iq_row_bytes, 2048, "IQ4_XS (8x2048->512)");
        }
        if (has_32) {
            run_gemv_probe<32>(q, d_w, d_x, d_y, 1, 2048, q8_row_bytes, 2048, "Q8_0 (2048->2048)");
            run_gemv_probe<32>(q, d_w, d_x, d_y, 8,  512, iq_row_bytes, 2048, "IQ4_XS (8x2048->512)");
        }

        sycl::free(d_w, q);
        sycl::free(d_x, q);
        sycl::free(d_y, q);
    }

    return 0;
}
