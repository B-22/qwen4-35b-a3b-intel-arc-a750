// Standalone microbenchmark + exact numerical accuracy check for Single-Query (R=1)
// ESIMD FP16 XMX QSA attention (src/qsa_esimd_xmx.hpp) vs stock launch_qsa_attn_sel_v3.
//
// Compile on a750:
//   source /opt/intel/oneapi/setvars.sh --force
//   icpx -O3 -std=c++20 -fsycl -fsycl-targets=spir64_gen -Xs "-device acm-g10" \
//        -Isrc experiments/hardware/bench_esimd_xmx_qsa.cpp -o /tmp/bench_esimd_xmx_qsa

#include "qsa_esimd_xmx.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace qwen4;
using namespace qwen4::gpu;

namespace {

static uint16_t f32_to_f16_bits(float x) {
    return sycl::bit_cast<uint16_t>(sycl::half(x));
}

static float f16_bits_to_f32(uint16_t h) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
}

// Host merge of split partials [n_tok][N_KV_HEADS * SPLITS * GQA_GROUP][HEAD_DIM]
// matching launch_qsa_attn_merge_v2.
static void merge_splits_host(
        const std::vector<float> & part_o,
        const std::vector<float> & part_ml,
        int32_t n_tok,
        int32_t splits,
        std::vector<float> & out) {
    const int32_t rows = N_KV_HEADS * splits * GQA_GROUP;
    out.assign(static_cast<size_t>(n_tok) * N_Q_HEADS * HEAD_DIM, 0.0f);
    for (int32_t t = 0; t < n_tok; ++t) {
        for (int32_t qh = 0; qh < N_Q_HEADS; ++qh) {
            const int32_t kvh = qh / GQA_GROUP;
            const int32_t gh  = qh % GQA_GROUP;
            const int32_t row_base = t * rows + kvh * splits * GQA_GROUP + gh;

            float gmax = -1e30f;
            for (int32_t sp = 0; sp < splits; ++sp) {
                const int32_t r = row_base + sp * GQA_GROUP;
                gmax = std::max(gmax, part_ml[static_cast<size_t>(r) * 2 + 0]);
            }
            float lsum = 0.0f;
            std::vector<float> acc(HEAD_DIM, 0.0f);
            for (int32_t sp = 0; sp < splits; ++sp) {
                const int32_t r = row_base + sp * GQA_GROUP;
                const float m = part_ml[static_cast<size_t>(r) * 2 + 0];
                const float l = part_ml[static_cast<size_t>(r) * 2 + 1];
                if (l <= 0.0f) continue;
                const float w = std::exp(m - gmax);
                lsum += l * w;
                const float * po = part_o.data() + static_cast<size_t>(r) * HEAD_DIM;
                for (int32_t d = 0; d < HEAD_DIM; ++d) acc[d] += po[d] * w;
            }
            const float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
            float * dst = out.data() + (static_cast<size_t>(t) * N_Q_HEADS + qh) * HEAD_DIM;
            for (int32_t d = 0; d < HEAD_DIM; ++d) dst[d] = acc[d] * inv;
        }
    }
}

// Exact FP32 CPU reference attention over FP16 K/V stage.
static void cpu_ref_qsa_fp16(
        const std::vector<float> & h_q,
        const std::vector<uint16_t> & h_k,
        const std::vector<uint16_t> & h_v,
        const std::vector<int32_t> & h_sel_pos,
        const std::vector<int32_t> & h_n_sel,
        int32_t n_tok,
        std::vector<float> & out) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    out.assign(static_cast<size_t>(n_tok) * N_Q_HEADS * HEAD_DIM, 0.0f);
    for (int32_t t = 0; t < n_tok; ++t) {
        const int32_t n_sel = h_n_sel[t];
        const int32_t * sp  = h_sel_pos.data() + static_cast<size_t>(t) * QSA_SEL_MAX;
        for (int32_t qh = 0; qh < N_Q_HEADS; ++qh) {
            const int32_t kvh = qh / GQA_GROUP;
            const float * qp  = h_q.data() + (static_cast<size_t>(t) * N_Q_HEADS + qh) * HEAD_DIM;
            std::vector<double> scores(n_sel);
            double smax = -1e30;
            for (int32_t j = 0; j < n_sel; ++j) {
                const int32_t p = sp[j];
                const uint16_t * kp = h_k.data() + (static_cast<size_t>(p) * N_KV_HEADS + kvh) * HEAD_DIM;
                double dot = 0.0;
                for (int32_t d = 0; d < HEAD_DIM; ++d) {
                    dot += static_cast<double>(qp[d]) * static_cast<double>(scale) *
                           static_cast<double>(f16_bits_to_f32(kp[d]));
                }
                scores[j] = dot;
                if (dot > smax) smax = dot;
            }
            double lsum = 0.0;
            std::vector<double> acc(HEAD_DIM, 0.0);
            for (int32_t j = 0; j < n_sel; ++j) {
                const double w = std::exp(scores[j] - smax);
                lsum += w;
                const int32_t p = sp[j];
                const uint16_t * vp = h_v.data() + (static_cast<size_t>(p) * N_KV_HEADS + kvh) * HEAD_DIM;
                for (int32_t d = 0; d < HEAD_DIM; ++d) {
                    acc[d] += w * static_cast<double>(f16_bits_to_f32(vp[d]));
                }
            }
            float * dst = out.data() + (static_cast<size_t>(t) * N_Q_HEADS + qh) * HEAD_DIM;
            for (int32_t d = 0; d < HEAD_DIM; ++d) dst[d] = static_cast<float>(acc[d] / lsum);
        }
    }
}

struct ErrStats {
    float max_abs = 0.0f;
    double rel_l2 = 0.0;
};

static ErrStats compare_vecs(const std::vector<float> & a, const std::vector<float> & b) {
    ErrStats e;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float diff = std::fabs(a[i] - b[i]);
        if (diff > e.max_abs) e.max_abs = diff;
        num += static_cast<double>(diff) * diff;
        den += static_cast<double>(b[i]) * b[i];
    }
    e.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : 0.0;
    return e;
}

static void quantize_row_i8(const std::vector<float> & src, uint8_t * dst_head) {
    int8_t * q = reinterpret_cast<int8_t *>(dst_head);
    uint16_t * sc = reinterpret_cast<uint16_t *>(dst_head + HEAD_DIM);
    for (int b = 0; b < HEAD_DIM / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sc[b] = f32_to_f16_bits(s);
        for (int i = 0; i < 32; ++i) {
            const int v = static_cast<int>(std::lround(src[b * 32 + i] * inv));
            q[b * 32 + i] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

static void quantize_row_v4(const std::vector<float> & src, uint8_t * dst_head) {
    uint8_t * q = dst_head;
    uint16_t * sc = reinterpret_cast<uint16_t *>(dst_head + HEAD_DIM / 2);
    for (int b = 0; b < HEAD_DIM / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float s = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        sc[b] = f32_to_f16_bits(s);
        for (int i = 0; i < 16; ++i) {
            const int a = std::clamp(static_cast<int>(std::lround(src[b * 32 + 2 * i + 0] * inv)), -8, 7) + 8;
            const int c = std::clamp(static_cast<int>(std::lround(src[b * 32 + 2 * i + 1] * inv)), -8, 7) + 8;
            q[b * 16 + i] = static_cast<uint8_t>((a & 0x0F) | ((c & 0x0F) << 4));
        }
    }
}

} // namespace

int main() {
    sycl::queue q(sycl::gpu_selector_v);
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    constexpr int SPLITS = 8;
    bool all_pass = true;

    // -------------------------------------------------------------------------
    // 1. Accuracy Check (FP16 stage, covering empty splits + partial tiles + 2048)
    // -------------------------------------------------------------------------
    {
        constexpr int N_TOK = 4;
        constexpr int CTX   = 4096;
        const std::vector<int32_t> h_n_sel = {1, 17, 255, 2048};

        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 0.8f);

        std::vector<float> h_q(static_cast<size_t>(N_TOK) * N_Q_HEADS * HEAD_DIM);
        for (auto & x : h_q) x = dist(rng);

        std::vector<uint16_t> h_k(static_cast<size_t>(CTX) * N_KV_HEADS * HEAD_DIM);
        std::vector<uint16_t> h_v(static_cast<size_t>(CTX) * N_KV_HEADS * HEAD_DIM);
        for (auto & x : h_k) x = f32_to_f16_bits(dist(rng));
        for (auto & x : h_v) x = f32_to_f16_bits(dist(rng));

        std::vector<int32_t> h_sel_pos(static_cast<size_t>(N_TOK) * QSA_SEL_MAX, 0);
        for (int t = 0; t < N_TOK; ++t) {
            std::vector<int32_t> blocks(CTX / IDX_KPOOL);
            for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = static_cast<int32_t>(i);
            std::shuffle(blocks.begin(), blocks.end(), rng);
            const int nb = (h_n_sel[t] + IDX_KPOOL - 1) / IDX_KPOOL;
            blocks.resize(nb);
            std::sort(blocks.begin(), blocks.end());
            int idx = 0;
            for (int bi = 0; bi < nb && idx < h_n_sel[t]; ++bi) {
                for (int o = 0; o < IDX_KPOOL && idx < h_n_sel[t]; ++o) {
                    h_sel_pos[static_cast<size_t>(t) * QSA_SEL_MAX + idx++] = blocks[bi] * IDX_KPOOL + o;
                }
            }
        }

        std::vector<float> ref_out;
        cpu_ref_qsa_fp16(h_q, h_k, h_v, h_sel_pos, h_n_sel, N_TOK, ref_out);

        const size_t part_rows = static_cast<size_t>(N_TOK) * N_KV_HEADS * SPLITS * GQA_GROUP;
        float    * d_q       = sycl::malloc_device<float>(h_q.size(), q);
        uint16_t * d_k       = sycl::malloc_device<uint16_t>(h_k.size(), q);
        uint16_t * d_v       = sycl::malloc_device<uint16_t>(h_v.size(), q);
        int32_t  * d_sel_pos = sycl::malloc_device<int32_t>(h_sel_pos.size(), q);
        int32_t  * d_n_sel   = sycl::malloc_device<int32_t>(h_n_sel.size(), q);
        float    * d_po      = sycl::malloc_device<float>(part_rows * HEAD_DIM, q);
        float    * d_pml     = sycl::malloc_device<float>(part_rows * 2, q);

        q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
        q.memcpy(d_k, h_k.data(), h_k.size() * sizeof(uint16_t));
        q.memcpy(d_v, h_v.data(), h_v.size() * sizeof(uint16_t));
        q.memcpy(d_sel_pos, h_sel_pos.data(), h_sel_pos.size() * sizeof(int32_t));
        q.memcpy(d_n_sel, h_n_sel.data(), h_n_sel.size() * sizeof(int32_t));
        q.wait();

        QsaKvSource kv{};
        kv.k_stage    = d_k;
        kv.v_stage    = d_v;
        kv.stage_rows = CTX;

        std::vector<float> po_v3(part_rows * HEAD_DIM), pml_v3(part_rows * 2);
        std::vector<float> po_xmx(part_rows * HEAD_DIM), pml_xmx(part_rows * 2);

        launch_qsa_attn_sel_v3<0, SPLITS, 16>(q, d_q, nullptr, kv, d_sel_pos, d_n_sel, d_po, d_pml, N_TOK);
        q.wait();
        q.memcpy(po_v3.data(), d_po, po_v3.size() * sizeof(float));
        q.memcpy(pml_v3.data(), d_pml, pml_v3.size() * sizeof(float));
        q.wait();

        launch_qsa_attn_sel_esimd_xmx<0, SPLITS, 16>(q, d_q, nullptr, kv, d_sel_pos, d_n_sel, d_po, d_pml, N_TOK);
        q.wait();
        q.memcpy(po_xmx.data(), d_po, po_xmx.size() * sizeof(float));
        q.memcpy(pml_xmx.data(), d_pml, pml_xmx.size() * sizeof(float));
        q.wait();

        std::vector<float> out_v3, out_xmx;
        merge_splits_host(po_v3, pml_v3, N_TOK, SPLITS, out_v3);
        merge_splits_host(po_xmx, pml_xmx, N_TOK, SPLITS, out_xmx);

        const ErrStats e_v3  = compare_vecs(out_v3, ref_out);
        const ErrStats e_xmx = compare_vecs(out_xmx, ref_out);
        const ErrStats e_vs  = compare_vecs(out_xmx, out_v3);
        const bool pass = (e_xmx.max_abs < 5e-3f && e_xmx.rel_l2 < 2e-3);
        all_pass = all_pass && pass;

        std::printf("\n[Accuracy FP16 Stage | n_sel={1,17,255,2048}]\n");
        std::printf("  stock v3  vs CPU FP32 ref : max_abs = %.6f  rel_l2 = %.6e\n", e_v3.max_abs, e_v3.rel_l2);
        std::printf("  esimd_xmx vs CPU FP32 ref : max_abs = %.6f  rel_l2 = %.6e  [%s]\n",
                    e_xmx.max_abs, e_xmx.rel_l2, pass ? "PASS" : "FAIL");
        std::printf("  esimd_xmx vs stock v3     : max_abs = %.6f  rel_l2 = %.6e\n", e_vs.max_abs, e_vs.rel_l2);

        sycl::free(d_q, q); sycl::free(d_k, q); sycl::free(d_v, q);
        sycl::free(d_sel_pos, q); sycl::free(d_n_sel, q);
        sycl::free(d_po, q); sycl::free(d_pml, q);
    }

    // -------------------------------------------------------------------------
    // 2. Accuracy Check (Paged INT8 + INT8/V4 vs stock v3)
    // -------------------------------------------------------------------------
    for (int v4_mode = 0; v4_mode <= 1; ++v4_mode) {
        constexpr int N_TOK = 2;
        constexpr int CTX   = KV_PAGE_TOKENS;
        const std::vector<int32_t> h_n_sel = {33, 512};

        std::mt19937 rng(123 + v4_mode);
        std::normal_distribution<float> dist(0.0f, 0.8f);

        std::vector<float> h_q(static_cast<size_t>(N_TOK) * N_Q_HEADS * HEAD_DIM);
        for (auto & x : h_q) x = dist(rng);

        const size_t k_page_bytes = static_cast<size_t>(CTX) * QSA_I8_ROW_BYTES;
        const size_t v_row_b      = v4_mode ? QSA_V4_ROW_BYTES  : QSA_I8_ROW_BYTES;
        const size_t v_head_b     = v4_mode ? QSA_V4_HEAD_BYTES : QSA_I8_HEAD_BYTES;
        const size_t v_page_bytes = static_cast<size_t>(CTX) * v_row_b;

        std::vector<uint8_t> h_kp(k_page_bytes, 0), h_vp(v_page_bytes, 0);
        std::vector<float> tmp(HEAD_DIM);
        for (int p = 0; p < CTX; ++p) {
            for (int kvh = 0; kvh < N_KV_HEADS; ++kvh) {
                for (int d = 0; d < HEAD_DIM; ++d) tmp[d] = dist(rng);
                quantize_row_i8(tmp, h_kp.data() + static_cast<size_t>(p) * QSA_I8_ROW_BYTES + kvh * QSA_I8_HEAD_BYTES);
                for (int d = 0; d < HEAD_DIM; ++d) tmp[d] = dist(rng);
                uint8_t * vdst = h_vp.data() + static_cast<size_t>(p) * v_row_b + kvh * v_head_b;
                if (v4_mode) quantize_row_v4(tmp, vdst);
                else         quantize_row_i8(tmp, vdst);
            }
        }

        std::vector<int32_t> h_sel_pos(static_cast<size_t>(N_TOK) * QSA_SEL_MAX, 0);
        for (int t = 0; t < N_TOK; ++t) {
            for (int j = 0; j < h_n_sel[t]; ++j) h_sel_pos[static_cast<size_t>(t) * QSA_SEL_MAX + j] = (j * 7) % CTX;
        }

        const size_t part_rows = static_cast<size_t>(N_TOK) * N_KV_HEADS * SPLITS * GQA_GROUP;
        float    * d_q       = sycl::malloc_device<float>(h_q.size(), q);
        uint8_t  * d_kp      = sycl::malloc_device<uint8_t>(k_page_bytes, q);
        uint8_t  * d_vp      = sycl::malloc_device<uint8_t>(v_page_bytes, q);
        const uint16_t ** d_k_pages = sycl::malloc_device<const uint16_t *>(1, q);
        const uint16_t ** d_v_pages = sycl::malloc_device<const uint16_t *>(1, q);
        int32_t  * d_sel_pos = sycl::malloc_device<int32_t>(h_sel_pos.size(), q);
        int32_t  * d_n_sel   = sycl::malloc_device<int32_t>(h_n_sel.size(), q);
        float    * d_po      = sycl::malloc_device<float>(part_rows * HEAD_DIM, q);
        float    * d_pml     = sycl::malloc_device<float>(part_rows * 2, q);

        const uint16_t * h_kp_ptr = reinterpret_cast<const uint16_t *>(d_kp);
        const uint16_t * h_vp_ptr = reinterpret_cast<const uint16_t *>(d_vp);
        q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
        q.memcpy(d_kp, h_kp.data(), k_page_bytes);
        q.memcpy(d_vp, h_vp.data(), v_page_bytes);
        q.memcpy(d_k_pages, &h_kp_ptr, sizeof(uint16_t *));
        q.memcpy(d_v_pages, &h_vp_ptr, sizeof(uint16_t *));
        q.memcpy(d_sel_pos, h_sel_pos.data(), h_sel_pos.size() * sizeof(int32_t));
        q.memcpy(d_n_sel, h_n_sel.data(), h_n_sel.size() * sizeof(int32_t));
        q.wait();

        QsaKvSource kv{};
        kv.stage_rows = 0;
        kv.k_pages    = d_k_pages;
        kv.v_pages    = d_v_pages;
        kv.i8_pages   = true;
        kv.v4_pages   = (v4_mode != 0);

        std::vector<float> po_v3(part_rows * HEAD_DIM), pml_v3(part_rows * 2);
        std::vector<float> po_xmx(part_rows * HEAD_DIM), pml_xmx(part_rows * 2);

        launch_qsa_attn_sel_v3<0, SPLITS, 16>(q, d_q, nullptr, kv, d_sel_pos, d_n_sel, d_po, d_pml, N_TOK);
        q.wait();
        q.memcpy(po_v3.data(), d_po, po_v3.size() * sizeof(float));
        q.memcpy(pml_v3.data(), d_pml, pml_v3.size() * sizeof(float));
        q.wait();

        launch_qsa_attn_sel_esimd_xmx<0, SPLITS, 16>(q, d_q, nullptr, kv, d_sel_pos, d_n_sel, d_po, d_pml, N_TOK);
        q.wait();
        q.memcpy(po_xmx.data(), d_po, po_xmx.size() * sizeof(float));
        q.memcpy(pml_xmx.data(), d_pml, pml_xmx.size() * sizeof(float));
        q.wait();

        std::vector<float> out_v3, out_xmx;
        merge_splits_host(po_v3, pml_v3, N_TOK, SPLITS, out_v3);
        merge_splits_host(po_xmx, pml_xmx, N_TOK, SPLITS, out_xmx);

        const ErrStats e_vs = compare_vecs(out_xmx, out_v3);
        const bool pass = (e_vs.max_abs < 5e-3f && e_vs.rel_l2 < 2e-3);
        all_pass = all_pass && pass;
        std::printf("[Accuracy Paged %s] esimd_xmx vs stock v3 : max_abs = %.6f  rel_l2 = %.6e  [%s]\n",
                    v4_mode ? "K=I8, V=V4" : "K=I8, V=I8", e_vs.max_abs, e_vs.rel_l2, pass ? "PASS" : "FAIL");

        sycl::free(d_q, q); sycl::free(d_kp, q); sycl::free(d_vp, q);
        sycl::free(d_k_pages, q); sycl::free(d_v_pages, q);
        sycl::free(d_sel_pos, q); sycl::free(d_n_sel, q);
        sycl::free(d_po, q); sycl::free(d_pml, q);
    }

    // -------------------------------------------------------------------------
    // 3. Realistic 16K Prefill Benchmark (n_tok=256, n_sel=2048, SPLITS=8)
    // -------------------------------------------------------------------------
    {
        constexpr int N_TOK   = 256;
        constexpr int N_SEL   = 2048;
        constexpr int CTX     = 16384;
        constexpr int WARMUP  = 3;
        constexpr int ITERS   = 20;

        std::mt19937 rng(777);
        std::normal_distribution<float> dist(0.0f, 0.8f);

        std::vector<float> h_q(static_cast<size_t>(N_TOK) * N_Q_HEADS * HEAD_DIM);
        for (auto & x : h_q) x = dist(rng);

        std::vector<uint16_t> h_k(static_cast<size_t>(CTX) * N_KV_HEADS * HEAD_DIM);
        std::vector<uint16_t> h_v(static_cast<size_t>(CTX) * N_KV_HEADS * HEAD_DIM);
        for (auto & x : h_k) x = f32_to_f16_bits(dist(rng));
        for (auto & x : h_v) x = f32_to_f16_bits(dist(rng));

        // Realistic block-sparse selection: 512 sorted 4-token blocks per token across [0, 16384)
        std::vector<int32_t> h_sel_pos(static_cast<size_t>(N_TOK) * QSA_SEL_MAX, 0);
        std::vector<int32_t> h_n_sel(N_TOK, N_SEL);
        std::vector<int32_t> all_blocks(CTX / IDX_KPOOL);
        for (size_t i = 0; i < all_blocks.size(); ++i) all_blocks[i] = static_cast<int32_t>(i);
        for (int t = 0; t < N_TOK; ++t) {
            std::shuffle(all_blocks.begin(), all_blocks.end(), rng);
            std::vector<int32_t> chosen(all_blocks.begin(), all_blocks.begin() + N_SEL / IDX_KPOOL);
            std::sort(chosen.begin(), chosen.end());
            int idx = 0;
            for (int b : chosen) {
                for (int o = 0; o < IDX_KPOOL; ++o) {
                    h_sel_pos[static_cast<size_t>(t) * QSA_SEL_MAX + idx++] = b * IDX_KPOOL + o;
                }
            }
        }

        const size_t part_rows = static_cast<size_t>(N_TOK) * N_KV_HEADS * SPLITS * GQA_GROUP;
        float    * d_q       = sycl::malloc_device<float>(h_q.size(), q);
        uint16_t * d_k       = sycl::malloc_device<uint16_t>(h_k.size(), q);
        uint16_t * d_v       = sycl::malloc_device<uint16_t>(h_v.size(), q);
        int32_t  * d_sel_pos = sycl::malloc_device<int32_t>(h_sel_pos.size(), q);
        int32_t  * d_n_sel   = sycl::malloc_device<int32_t>(h_n_sel.size(), q);
        float    * d_po      = sycl::malloc_device<float>(part_rows * HEAD_DIM, q);
        float    * d_pml     = sycl::malloc_device<float>(part_rows * 2, q);

        q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
        q.memcpy(d_k, h_k.data(), h_k.size() * sizeof(uint16_t));
        q.memcpy(d_v, h_v.data(), h_v.size() * sizeof(uint16_t));
        q.memcpy(d_sel_pos, h_sel_pos.data(), h_sel_pos.size() * sizeof(int32_t));
        q.memcpy(d_n_sel, h_n_sel.data(), h_n_sel.size() * sizeof(int32_t));
        q.wait();

        QsaKvSource kv{};
        kv.k_stage    = d_k;
        kv.v_stage    = d_v;
        kv.stage_rows = CTX;

        auto bench_fn = [&](const char * name, auto && fn) -> double {
            for (int i = 0; i < WARMUP; ++i) { fn(); q.wait(); }
            std::vector<double> times(ITERS);
            for (int i = 0; i < ITERS; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                fn();
                q.wait();
                times[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            std::sort(times.begin(), times.end());
            const double med = times[ITERS / 2];
            const double mn  = times[0];
            // Logical KV bytes per 256-tok chunk: 256 * 2048 * 2(kv_h) * 2(K+V) * 256 * 2B = 1.0737 GB
            const double kv_gb = static_cast<double>(N_TOK) * N_SEL * N_KV_HEADS * 2.0 * HEAD_DIM * 2.0 / 1e9;
            // 16K causal prefill across 10 QSA layers: 56 full-2048 chunks + 8 ramp chunks (~4 eq) = 600 eq chunks (640 peak)
            std::printf("  %-22s : med = %6.3f ms (min %6.3f ms) | eff BW = %6.1f GB/s | 10L-16K eq = %7.1f ms (peak 640x: %7.1f ms)\n",
                        name, med, mn, kv_gb / (med * 1e-3), med * 600.0, med * 640.0);
            return med;
        };

        std::printf("\n[16K Prefill Benchmark | n_tok=%d, n_sel=%d, N_KV_HEADS=%d, GQA_GROUP=%d, HEAD_DIM=%d, SPLITS=%d]\n",
                    N_TOK, N_SEL, N_KV_HEADS, GQA_GROUP, HEAD_DIM, SPLITS);
        const double t_v3 = bench_fn("stock attn_sel_v3", [&]() {
            launch_qsa_attn_sel_v3<0, SPLITS, 16>(q, d_q, nullptr, kv, d_sel_pos, d_n_sel, d_po, d_pml, N_TOK);
        });
        const double t_xmx = bench_fn("esimd_xmx_fp16 (R=1)", [&]() {
            launch_qsa_attn_sel_esimd_xmx<0, SPLITS, 16>(q, d_q, nullptr, kv, d_sel_pos, d_n_sel, d_po, d_pml, N_TOK);
        });
        std::printf("  => Speedup (v3 / esimd_xmx): %.2fx  (10L-16K saved: %.1f ms)\n",
                    t_v3 / t_xmx, (t_v3 - t_xmx) * 600.0);

        sycl::free(d_q, q); sycl::free(d_k, q); sycl::free(d_v, q);
        sycl::free(d_sel_pos, q); sycl::free(d_n_sel, q);
        sycl::free(d_po, q); sycl::free(d_pml, q);
    }

    return all_pass ? 0 : 1;
}
