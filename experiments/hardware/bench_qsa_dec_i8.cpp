// Standalone accuracy + speed microbenchmark for Direct-INT8/V4 QSA Sparse Decode Attention
// (src/qsa_dec_i8.hpp) vs stock launch_qsa_attn_sel_v3<2, 64, 8> + launch_qsa_attn_merge_v2<2, 64>.
//
// Compile on a750:
//   source /opt/intel/oneapi/setvars.sh --force
//   icpx -O3 -std=c++20 -fsycl -fsycl-targets=spir64_gen -Xs "-device acm-g10" \
//        -Isrc experiments/hardware/bench_qsa_dec_i8.cpp -o /tmp/bench_qsa_dec_i8

#include "qsa_dec_i8.hpp"

#include <sycl/sycl.hpp>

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

namespace {

inline uint16_t f32_to_f16_bits(float x) {
    return sycl::bit_cast<uint16_t>(sycl::half(x));
}

inline float f16_bits_to_f32(uint16_t h) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
}

inline float sigmoid_host(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// Quantize 256 floats into QSA INT8 head format: 256 int8 + 8 fp16 scales = 272 bytes.
static void quantize_head_i8(const float * src, uint8_t * dst) {
    int8_t * q = reinterpret_cast<int8_t *>(dst);
    uint16_t * sc = reinterpret_cast<uint16_t *>(dst + HEAD_DIM);
    for (int blk = 0; blk < HEAD_DIM / 32; ++blk) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[blk * 32 + i]));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const uint16_t sc_h = f32_to_f16_bits(scale);
        sc[blk] = sc_h;
        const float sc_f = f16_bits_to_f32(sc_h);
        const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(std::lrintf(src[blk * 32 + i] * inv));
            v = std::clamp(v, -127, 127);
            q[blk * 32 + i] = static_cast<int8_t>(v);
        }
    }
}

// Quantize 256 floats into QSA V4 head format: 128 packed nibbles (q+8) + 8 fp16 scales = 144 bytes.
static void quantize_head_v4(const float * src, uint8_t * dst) {
    uint8_t * q = dst;
    uint16_t * sc = reinterpret_cast<uint16_t *>(dst + HEAD_DIM / 2);
    for (int blk = 0; blk < HEAD_DIM / 32; ++blk) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[blk * 32 + i]));
        const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        const uint16_t sc_h = f32_to_f16_bits(scale);
        sc[blk] = sc_h;
        const float sc_f = f16_bits_to_f32(sc_h);
        const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        for (int i = 0; i < 16; ++i) {
            int a = std::clamp(static_cast<int>(std::lrintf(src[blk * 32 + 2 * i + 0] * inv)), -8, 7);
            int b = std::clamp(static_cast<int>(std::lrintf(src[blk * 32 + 2 * i + 1] * inv)), -8, 7);
            q[blk * 16 + i] = static_cast<uint8_t>(((a + 8) & 0x0F) | (((b + 8) & 0x0F) << 4));
        }
    }
}

struct HostKvFixture {
    int32_t ctx_len = 32768;
    int32_t stage_rows = 4096;
    int32_t num_pages = 8; // 8 * 4096 = 32768
    int32_t cur_pos[2] = {32766, 32767};
    bool i8_pages = true;
    bool v4_pages = true;

    std::vector<uint16_t> k_stage;
    std::vector<uint16_t> v_stage;
    std::vector<uint16_t> cur_k0, cur_v0, cur_k1, cur_v1;
    std::vector<std::vector<uint8_t>> k_pages;
    std::vector<std::vector<uint8_t>> v_pages;

    void decode_kv_fp32(int32_t p, int32_t kvh, float * k_out, float * v_out) const {
        auto read_f16 = [](const uint16_t * src, float * dst) {
            for (int d = 0; d < HEAD_DIM; ++d) dst[d] = f16_bits_to_f32(src[d]);
        };
        if (p == cur_pos[0]) {
            read_f16(cur_k0.data() + kvh * HEAD_DIM, k_out);
            read_f16(cur_v0.data() + kvh * HEAD_DIM, v_out);
            return;
        }
        if (p == cur_pos[1]) {
            read_f16(cur_k1.data() + kvh * HEAD_DIM, k_out);
            read_f16(cur_v1.data() + kvh * HEAD_DIM, v_out);
            return;
        }
        if (p < stage_rows) {
            const size_t off = (static_cast<size_t>(p) * N_KV_HEADS + kvh) * HEAD_DIM;
            read_f16(k_stage.data() + off, k_out);
            read_f16(v_stage.data() + off, v_out);
            return;
        }
        const int32_t pg = p / KV_PAGE_TOKENS;
        const size_t r = static_cast<size_t>(p % KV_PAGE_TOKENS);
        if (!i8_pages) {
            const size_t off = (r * N_KV_HEADS + kvh) * HEAD_DIM;
            read_f16(reinterpret_cast<const uint16_t *>(k_pages[pg].data()) + off, k_out);
            read_f16(reinterpret_cast<const uint16_t *>(v_pages[pg].data()) + off, v_out);
            return;
        }
        const uint8_t * kp = k_pages[pg].data() + r * QSA_I8_ROW_BYTES + kvh * QSA_I8_HEAD_BYTES;
        const int8_t * kq = reinterpret_cast<const int8_t *>(kp);
        const uint16_t * ksc = reinterpret_cast<const uint16_t *>(kp + HEAD_DIM);
        for (int d = 0; d < HEAD_DIM; ++d) {
            k_out[d] = static_cast<float>(kq[d]) * f16_bits_to_f32(ksc[d / 32]);
        }
        if (v4_pages) {
            const uint8_t * vp = v_pages[pg].data() + r * QSA_V4_ROW_BYTES + kvh * QSA_V4_HEAD_BYTES;
            const uint16_t * vsc = reinterpret_cast<const uint16_t *>(vp + HEAD_DIM / 2);
            for (int d = 0; d < HEAD_DIM; d += 2) {
                const uint8_t b = vp[d / 2];
                const float sc = f16_bits_to_f32(vsc[d / 32]);
                v_out[d + 0] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
                v_out[d + 1] = static_cast<float>(static_cast<int>(b >> 4) - 8) * sc;
            }
        } else {
            const uint8_t * vp = v_pages[pg].data() + r * QSA_I8_ROW_BYTES + kvh * QSA_I8_HEAD_BYTES;
            const int8_t * vq = reinterpret_cast<const int8_t *>(vp);
            const uint16_t * vsc = reinterpret_cast<const uint16_t *>(vp + HEAD_DIM);
            for (int d = 0; d < HEAD_DIM; ++d) {
                v_out[d] = static_cast<float>(vq[d]) * f16_bits_to_f32(vsc[d / 32]);
            }
        }
    }
};

static std::vector<float> compute_cpu_ref(
        const HostKvFixture & fix,
        const std::vector<float> & q0,
        const std::vector<float> & q1,
        const std::vector<float> & g0,
        const std::vector<float> & g1,
        const std::vector<int32_t> & sel_pos,
        const int32_t n_sel[2]) {
    constexpr int NT = 2;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    std::vector<float> out(NT * N_Q_HEADS * HEAD_DIM, 0.0f);
    std::vector<float> k_buf(HEAD_DIM), v_buf(HEAD_DIM);

    for (int t = 0; t < NT; ++t) {
        const float * q_tok = (t == 0) ? q0.data() : q1.data();
        const float * g_tok = (t == 0) ? g0.data() : g1.data();
        const int32_t * sp = sel_pos.data() + static_cast<size_t>(t) * QSA_SEL_MAX;
        const int32_t ns = n_sel[t];

        for (int qh = 0; qh < N_Q_HEADS; ++qh) {
            const int kvh = qh / GQA_GROUP;
            const float * qh_ptr = q_tok + qh * HEAD_DIM;
            const float * gh_ptr = g_tok + qh * HEAD_DIM;

            std::vector<float> scores(ns);
            float m = -1e30f;
            for (int j = 0; j < ns; ++j) {
                fix.decode_kv_fp32(sp[j], kvh, k_buf.data(), v_buf.data());
                double dot = 0.0;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    dot += static_cast<double>(qh_ptr[d] * kq_scale) * static_cast<double>(k_buf[d]);
                }
                scores[j] = static_cast<float>(dot);
                m = std::max(m, scores[j]);
            }
            double l = 0.0;
            std::vector<double> acc(HEAD_DIM, 0.0);
            for (int j = 0; j < ns; ++j) {
                fix.decode_kv_fp32(sp[j], kvh, k_buf.data(), v_buf.data());
                const double w = std::exp(static_cast<double>(scores[j] - m));
                l += w;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    acc[d] += w * static_cast<double>(v_buf[d]);
                }
            }
            float * dst = out.data() + (t * N_Q_HEADS + qh) * HEAD_DIM;
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            for (int d = 0; d < HEAD_DIM; ++d) {
                dst[d] = static_cast<float>(acc[d] * inv_l) * sigmoid_host(gh_ptr[d]);
            }
        }
    }
    return out;
}

static void check_diff(const char * label, const std::vector<float> & a, const std::vector<float> & b) {
    float max_abs = 0.0f;
    double sum_sq = 0.0;
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++bad;
            continue;
        }
        const float d = std::fabs(a[i] - b[i]);
        max_abs = std::max(max_abs, d);
        sum_sq += static_cast<double>(d) * static_cast<double>(d);
    }
    const double rmse = std::sqrt(sum_sq / static_cast<double>(a.size()));
    std::printf("    %-28s max_abs=%.6f  rmse=%.6f  nan/inf=%d\n", label, max_abs, rmse, bad);
}

static void run_case(sycl::queue & q, const char * name, bool i8_pages, bool v4_pages) {
    std::printf("\n====================================================================\n");
    std::printf("CASE: %s (i8_pages=%d, v4_pages=%d, ctx=32768, stage=4096, NT=2)\n",
                name, i8_pages ? 1 : 0, v4_pages ? 1 : 0);
    std::printf("====================================================================\n");

    std::mt19937 rng(20261211u + (i8_pages ? 10 : 0) + (v4_pages ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.5f);

    HostKvFixture fix;
    fix.i8_pages = i8_pages;
    fix.v4_pages = v4_pages;

    // 1. Queries & gates
    std::vector<float> h_q0(N_Q_HEADS * HEAD_DIM), h_q1(N_Q_HEADS * HEAD_DIM);
    std::vector<float> h_g0(N_Q_HEADS * HEAD_DIM), h_g1(N_Q_HEADS * HEAD_DIM);
    for (auto & x : h_q0) x = nd(rng);
    for (auto & x : h_q1) x = nd(rng);
    for (auto & x : h_g0) x = nd(rng);
    for (auto & x : h_g1) x = nd(rng);

    // 2. Realistic selection list: n_sel = 2051 (512 blocks * 4 + 3 tail)
    //    Includes FP16 stage rows (< 4096, e.g., sinks 0..15 + scattered stage blocks),
    //    mostly paged rows (4096..32765), and cur_pos[0]=32766, cur_pos[1]=32767.
    constexpr int NT = 2;
    const int32_t h_n_sel[NT] = {2050, 2051};
    std::vector<int32_t> h_sel_pos(NT * QSA_SEL_MAX, 0);
    {
        std::vector<int32_t> blocks0, blocks1;
        // Attention sinks in FP16 stage + boundary mix (block 1023 = 4092..4095, block 1024 = 4096..4099)
        for (int32_t b = 0; b < 8; ++b) { blocks0.push_back(b); blocks1.push_back(b); }
        blocks0.push_back(1023); blocks1.push_back(1023);
        blocks0.push_back(1024); blocks1.push_back(1024);
        // 502 more blocks across 1025..8190 (~70% shared between tok0 and tok1)
        std::vector<int32_t> pool;
        for (int32_t b = 1025; b < 8191; ++b) pool.push_back(b);
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int i = 0; i < 350; ++i) { blocks0.push_back(pool[i]); blocks1.push_back(pool[i]); }
        for (int i = 350; i < 502; ++i) blocks0.push_back(pool[i]);
        for (int i = 502; i < 654; ++i) blocks1.push_back(pool[i]);
        std::sort(blocks0.begin(), blocks0.end());
        std::sort(blocks1.begin(), blocks1.end());

        auto fill_pos = [](const std::vector<int32_t> & blks, int32_t * dst, int32_t tail_cnt) {
            int idx = 0;
            for (int32_t b : blks) {
                dst[idx++] = b * 4 + 0;
                dst[idx++] = b * 4 + 1;
                dst[idx++] = b * 4 + 2;
                dst[idx++] = b * 4 + 3;
            }
            for (int t = 0; t < tail_cnt; ++t) dst[idx++] = 32765 + t;
        };
        fill_pos(blocks0, h_sel_pos.data() + 0 * QSA_SEL_MAX, 2); // 32765, 32766 (cur0)
        fill_pos(blocks1, h_sel_pos.data() + 1 * QSA_SEL_MAX, 3); // 32765, 32766 (cur0), 32767 (cur1)
    }

    // 3. Populate FP16 stage + cur rows + paged KV
    fix.k_stage.resize(static_cast<size_t>(fix.stage_rows) * N_KV_HEADS * HEAD_DIM);
    fix.v_stage.resize(static_cast<size_t>(fix.stage_rows) * N_KV_HEADS * HEAD_DIM);
    for (auto & x : fix.k_stage) x = f32_to_f16_bits(nd(rng));
    for (auto & x : fix.v_stage) x = f32_to_f16_bits(nd(rng));

    fix.cur_k0.resize(N_KV_HEADS * HEAD_DIM);
    fix.cur_v0.resize(N_KV_HEADS * HEAD_DIM);
    fix.cur_k1.resize(N_KV_HEADS * HEAD_DIM);
    fix.cur_v1.resize(N_KV_HEADS * HEAD_DIM);
    for (auto & x : fix.cur_k0) x = f32_to_f16_bits(nd(rng));
    for (auto & x : fix.cur_v0) x = f32_to_f16_bits(nd(rng));
    for (auto & x : fix.cur_k1) x = f32_to_f16_bits(nd(rng));
    for (auto & x : fix.cur_v1) x = f32_to_f16_bits(nd(rng));

    const size_t k_row_b = i8_pages ? QSA_I8_ROW_BYTES : (N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
    const size_t v_row_b = !i8_pages ? (N_KV_HEADS * HEAD_DIM * sizeof(uint16_t))
                                     : (v4_pages ? QSA_V4_ROW_BYTES : QSA_I8_ROW_BYTES);
    fix.k_pages.resize(fix.num_pages);
    fix.v_pages.resize(fix.num_pages);
    std::vector<float> tmp_f(HEAD_DIM);
    for (int pg = 0; pg < fix.num_pages; ++pg) {
        fix.k_pages[pg].resize(static_cast<size_t>(KV_PAGE_TOKENS) * k_row_b, 0);
        fix.v_pages[pg].resize(static_cast<size_t>(KV_PAGE_TOKENS) * v_row_b, 0);
        if (pg == 0) continue; // page 0 covered by stage_rows
        for (int r = 0; r < KV_PAGE_TOKENS; ++r) {
            for (int kvh = 0; kvh < N_KV_HEADS; ++kvh) {
                for (int d = 0; d < HEAD_DIM; ++d) tmp_f[d] = nd(rng);
                if (!i8_pages) {
                    uint16_t * dst = reinterpret_cast<uint16_t *>(fix.k_pages[pg].data()) +
                                     (static_cast<size_t>(r) * N_KV_HEADS + kvh) * HEAD_DIM;
                    for (int d = 0; d < HEAD_DIM; ++d) dst[d] = f32_to_f16_bits(tmp_f[d]);
                } else {
                    quantize_head_i8(tmp_f.data(),
                                     fix.k_pages[pg].data() + static_cast<size_t>(r) * QSA_I8_ROW_BYTES + kvh * QSA_I8_HEAD_BYTES);
                }
                for (int d = 0; d < HEAD_DIM; ++d) tmp_f[d] = nd(rng);
                if (!i8_pages) {
                    uint16_t * dst = reinterpret_cast<uint16_t *>(fix.v_pages[pg].data()) +
                                     (static_cast<size_t>(r) * N_KV_HEADS + kvh) * HEAD_DIM;
                    for (int d = 0; d < HEAD_DIM; ++d) dst[d] = f32_to_f16_bits(tmp_f[d]);
                } else if (v4_pages) {
                    quantize_head_v4(tmp_f.data(),
                                     fix.v_pages[pg].data() + static_cast<size_t>(r) * QSA_V4_ROW_BYTES + kvh * QSA_V4_HEAD_BYTES);
                } else {
                    quantize_head_i8(tmp_f.data(),
                                     fix.v_pages[pg].data() + static_cast<size_t>(r) * QSA_I8_ROW_BYTES + kvh * QSA_I8_HEAD_BYTES);
                }
            }
        }
    }

    // 4. Upload to device VRAM
    auto d_q0 = sycl::malloc_device<float>(h_q0.size(), q);
    auto d_q1 = sycl::malloc_device<float>(h_q1.size(), q);
    auto d_g0 = sycl::malloc_device<float>(h_g0.size(), q);
    auto d_g1 = sycl::malloc_device<float>(h_g1.size(), q);
    auto d_sel_pos = sycl::malloc_device<int32_t>(h_sel_pos.size(), q);
    auto d_n_sel   = sycl::malloc_device<int32_t>(NT, q);
    auto d_cur_pos = sycl::malloc_device<int32_t>(2, q);
    auto d_vr      = sycl::malloc_device<int32_t>(1, q);

    auto d_k_stage = sycl::malloc_device<uint16_t>(fix.k_stage.size(), q);
    auto d_v_stage = sycl::malloc_device<uint16_t>(fix.v_stage.size(), q);
    auto d_cur_k0  = sycl::malloc_device<uint16_t>(fix.cur_k0.size(), q);
    auto d_cur_v0  = sycl::malloc_device<uint16_t>(fix.cur_v0.size(), q);
    auto d_cur_k1  = sycl::malloc_device<uint16_t>(fix.cur_k1.size(), q);
    auto d_cur_v1  = sycl::malloc_device<uint16_t>(fix.cur_v1.size(), q);

    std::vector<uint16_t *> d_k_pg_ptrs(fix.num_pages, nullptr);
    std::vector<uint16_t *> d_v_pg_ptrs(fix.num_pages, nullptr);
    for (int pg = 0; pg < fix.num_pages; ++pg) {
        d_k_pg_ptrs[pg] = reinterpret_cast<uint16_t *>(sycl::malloc_device<uint8_t>(fix.k_pages[pg].size(), q));
        d_v_pg_ptrs[pg] = reinterpret_cast<uint16_t *>(sycl::malloc_device<uint8_t>(fix.v_pages[pg].size(), q));
        q.memcpy(d_k_pg_ptrs[pg], fix.k_pages[pg].data(), fix.k_pages[pg].size());
        q.memcpy(d_v_pg_ptrs[pg], fix.v_pages[pg].data(), fix.v_pages[pg].size());
    }
    auto d_k_pages_tbl = sycl::malloc_device<const uint16_t *>(fix.num_pages, q);
    auto d_v_pages_tbl = sycl::malloc_device<const uint16_t *>(fix.num_pages, q);
    q.memcpy(d_k_pages_tbl, d_k_pg_ptrs.data(), fix.num_pages * sizeof(const uint16_t *));
    q.memcpy(d_v_pages_tbl, d_v_pg_ptrs.data(), fix.num_pages * sizeof(const uint16_t *));

    q.memcpy(d_q0, h_q0.data(), h_q0.size() * sizeof(float));
    q.memcpy(d_q1, h_q1.data(), h_q1.size() * sizeof(float));
    q.memcpy(d_g0, h_g0.data(), h_g0.size() * sizeof(float));
    q.memcpy(d_g1, h_g1.data(), h_g1.size() * sizeof(float));
    q.memcpy(d_sel_pos, h_sel_pos.data(), h_sel_pos.size() * sizeof(int32_t));
    q.memcpy(d_n_sel, h_n_sel, NT * sizeof(int32_t));
    q.memcpy(d_cur_pos, fix.cur_pos, 2 * sizeof(int32_t));
    q.memcpy(d_vr, &fix.ctx_len, sizeof(int32_t));
    q.memcpy(d_k_stage, fix.k_stage.data(), fix.k_stage.size() * sizeof(uint16_t));
    q.memcpy(d_v_stage, fix.v_stage.data(), fix.v_stage.size() * sizeof(uint16_t));
    q.memcpy(d_cur_k0, fix.cur_k0.data(), fix.cur_k0.size() * sizeof(uint16_t));
    q.memcpy(d_cur_v0, fix.cur_v0.data(), fix.cur_v0.size() * sizeof(uint16_t));
    q.memcpy(d_cur_k1, fix.cur_k1.data(), fix.cur_k1.size() * sizeof(uint16_t));
    q.memcpy(d_cur_v1, fix.cur_v1.data(), fix.cur_v1.size() * sizeof(uint16_t));

    // Partial & output buffers (sized for max SPLITS=64)
    constexpr int MAX_SP = 64;
    const size_t part_rows = static_cast<size_t>(NT) * N_KV_HEADS * MAX_SP * GQA_GROUP;
    auto d_part_o  = sycl::malloc_device<float>(part_rows * HEAD_DIM, q);
    auto d_part_ml = sycl::malloc_device<float>(part_rows * 2, q);
    auto d_kqv_out = sycl::malloc_device<float>(NT * N_Q_HEADS * HEAD_DIM, q);
    auto d_kqv_q8  = sycl::malloc_device<BlockQ8_1>(NT * N_Q_HEADS * (HEAD_DIM / 32), q);
    q.wait();

    QsaKvSource kv{};
    kv.k_stage       = d_k_stage;
    kv.v_stage       = d_v_stage;
    kv.stage_rows    = fix.stage_rows;
    kv.k_pages       = d_k_pages_tbl;
    kv.v_pages       = d_v_pages_tbl;
    kv.cur_n         = 2;
    kv.cur_pos_dev   = d_cur_pos;
    kv.cur_k0        = d_cur_k0;
    kv.cur_v0        = d_cur_v0;
    kv.cur_k1        = d_cur_k1;
    kv.cur_v1        = d_cur_v1;
    kv.cache_blocks  = 0;
    kv.i8_pages      = i8_pages;
    kv.v4_pages      = v4_pages;
    kv.vram_rows_dev = d_vr;

    // 5. Accuracy verification
    std::vector<float> out_stock(NT * N_Q_HEADS * HEAD_DIM);
    std::vector<float> out_dec32(NT * N_Q_HEADS * HEAD_DIM);
    std::vector<float> out_dec64(NT * N_Q_HEADS * HEAD_DIM);

    launch_qsa_attn_sel_v3<2, 64, 8>(q, d_q0, d_q1, kv, d_sel_pos, d_n_sel, d_part_o, d_part_ml);
    launch_qsa_attn_merge_v2<2, 64>(q, d_part_o, d_part_ml, d_g0, d_g1, d_kqv_out, d_kqv_q8);
    q.memcpy(out_stock.data(), d_kqv_out, out_stock.size() * sizeof(float)).wait();

    launch_qsa_attn_sel_dec_i8<2, 32, 8>(q, d_q0, d_q1, kv, d_sel_pos, d_n_sel, d_part_o, d_part_ml);
    launch_qsa_attn_merge_v2<2, 32>(q, d_part_o, d_part_ml, d_g0, d_g1, d_kqv_out, d_kqv_q8);
    q.memcpy(out_dec32.data(), d_kqv_out, out_dec32.size() * sizeof(float)).wait();

    launch_qsa_attn_sel_dec_i8<2, 64, 8>(q, d_q0, d_q1, kv, d_sel_pos, d_n_sel, d_part_o, d_part_ml);
    launch_qsa_attn_merge_v2<2, 64>(q, d_part_o, d_part_ml, d_g0, d_g1, d_kqv_out, d_kqv_q8);
    q.memcpy(out_dec64.data(), d_kqv_out, out_dec64.size() * sizeof(float)).wait();

    const std::vector<float> out_ref = compute_cpu_ref(fix, h_q0, h_q1, h_g0, h_g1, h_sel_pos, h_n_sel);

    std::printf("  [Accuracy]\n");
    check_diff("dec_i8(32) vs stock(64)", out_dec32, out_stock);
    check_diff("dec_i8(64) vs stock(64)", out_dec64, out_stock);
    check_diff("dec_i8(32) vs dec_i8(64)", out_dec32, out_dec64);
    check_diff("dec_i8(32) vs fp32_ref", out_dec32, out_ref);
    check_diff("stock(64)  vs fp32_ref", out_stock, out_ref);

    // 6. Speed microbenchmark (20 warmup + 200 timed iterations)
    constexpr int WARMUP = 20;
    constexpr int ITERS  = 200;

    auto bench_us = [&](auto && fn) -> double {
        for (int i = 0; i < WARMUP; ++i) fn();
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITERS; ++i) fn();
        q.wait();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;
    };

    const double us_stock_sel = bench_us([&]() {
        launch_qsa_attn_sel_v3<2, 64, 8>(q, d_q0, d_q1, kv, d_sel_pos, d_n_sel, d_part_o, d_part_ml);
    });
    const double us_stock_tot = bench_us([&]() {
        launch_qsa_attn_sel_v3<2, 64, 8>(q, d_q0, d_q1, kv, d_sel_pos, d_n_sel, d_part_o, d_part_ml);
        launch_qsa_attn_merge_v2<2, 64>(q, d_part_o, d_part_ml, d_g0, d_g1, d_kqv_out, d_kqv_q8);
    });

    const double us_dec32_sel = bench_us([&]() {
        launch_qsa_attn_sel_dec_i8<2, 32, 8>(q, d_q0, d_q1, kv, d_sel_pos, d_n_sel, d_part_o, d_part_ml);
    });
    const double us_dec32_tot = bench_us([&]() {
        launch_qsa_attn_sel_dec_i8<2, 32, 8>(q, d_q0, d_q1, kv, d_sel_pos, d_n_sel, d_part_o, d_part_ml);
        launch_qsa_attn_merge_v2<2, 32>(q, d_part_o, d_part_ml, d_g0, d_g1, d_kqv_out, d_kqv_q8);
    });

    const double us_dec64_sel = bench_us([&]() {
        launch_qsa_attn_sel_dec_i8<2, 64, 8>(q, d_q0, d_q1, kv, d_sel_pos, d_n_sel, d_part_o, d_part_ml);
    });
    const double us_dec64_tot = bench_us([&]() {
        launch_qsa_attn_sel_dec_i8<2, 64, 8>(q, d_q0, d_q1, kv, d_sel_pos, d_n_sel, d_part_o, d_part_ml);
        launch_qsa_attn_merge_v2<2, 64>(q, d_part_o, d_part_ml, d_g0, d_g1, d_kqv_out, d_kqv_q8);
    });

    constexpr double LAYERS = 10.0;
    std::printf("  [Speed (us/layer, 10-layer ms/step)]\n");
    std::printf("    stock  v3<2,64,8> + merge<2,64>:  sel=%6.1f us  tot=%6.1f us  (10L = %.3f ms/step)\n",
                us_stock_sel, us_stock_tot, us_stock_tot * LAYERS / 1000.0);
    std::printf("    dec_i8 <2,32,8>   + merge<2,32>:  sel=%6.1f us  tot=%6.1f us  (10L = %.3f ms/step, saved=%+.3f ms/step, %.2fx)\n",
                us_dec32_sel, us_dec32_tot, us_dec32_tot * LAYERS / 1000.0,
                (us_stock_tot - us_dec32_tot) * LAYERS / 1000.0, us_stock_tot / us_dec32_tot);
    std::printf("    dec_i8 <2,64,8>   + merge<2,64>:  sel=%6.1f us  tot=%6.1f us  (10L = %.3f ms/step, saved=%+.3f ms/step, %.2fx)\n",
                us_dec64_sel, us_dec64_tot, us_dec64_tot * LAYERS / 1000.0,
                (us_stock_tot - us_dec64_tot) * LAYERS / 1000.0, us_stock_tot / us_dec64_tot);

    // Cleanup
    for (int pg = 0; pg < fix.num_pages; ++pg) {
        sycl::free(d_k_pg_ptrs[pg], q);
        sycl::free(d_v_pg_ptrs[pg], q);
    }
    sycl::free(d_k_pages_tbl, q);
    sycl::free(d_v_pages_tbl, q);
    sycl::free(d_q0, q); sycl::free(d_q1, q);
    sycl::free(d_g0, q); sycl::free(d_g1, q);
    sycl::free(d_sel_pos, q); sycl::free(d_n_sel, q);
    sycl::free(d_cur_pos, q); sycl::free(d_vr, q);
    sycl::free(d_k_stage, q); sycl::free(d_v_stage, q);
    sycl::free(d_cur_k0, q); sycl::free(d_cur_v0, q);
    sycl::free(d_cur_k1, q); sycl::free(d_cur_v1, q);
    sycl::free(d_part_o, q); sycl::free(d_part_ml, q);
    sycl::free(d_kqv_out, q); sycl::free(d_kqv_q8, q);
}

} // namespace

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    run_case(q, "32K Paged K=INT8 + V=V4 (+ mixed FP16 stage & cur rows)", true,  true);
    run_case(q, "32K Paged K=INT8 + V=INT8 (+ mixed FP16 stage & cur rows)", true,  false);
    run_case(q, "32K Paged Pure FP16 fallback sanity check",                 false, false);

    return 0;
}
