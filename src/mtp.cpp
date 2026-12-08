#include "mtp.hpp"

#include "cpu_ops.hpp"
#include "quant.hpp"

#include <cassert>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cmath>

namespace qwen4 {

Qwen4MtpDraft::Qwen4MtpDraft(const Qwen4Weights & weights, int32_t max_ctx)
    : weights_(weights), mtp_(weights.mtp.value()) {
    qsa_.init(max_ctx);
    if (std::getenv("QWEN4_MTP_CPU_PROF")) {
        auto ty = [](const TensorRef & t) {
            return std::to_string(static_cast<int>(t.type)) + "[" + std::to_string(t.ne[0]) + "," +
                   std::to_string(t.ne[1]) + "," + std::to_string(t.ne[2]) + "]";
        };
        std::fprintf(stderr, "MTPTYPES eh_proj=%s enorm=%s hnorm=%s head_norm=%s head_down=%s head_up=%s\n",
                     ty(mtp_.eh_proj).c_str(), ty(mtp_.enorm).c_str(), ty(mtp_.hnorm).c_str(),
                     ty(mtp_.head_norm).c_str(), ty(mtp_.head_down).c_str(), ty(mtp_.head_up).c_str());
        const auto & lw = mtp_.layer;
        std::fprintf(stderr, "MTPTYPES layer: attn_q=%s attn_k=%s attn_v=%s attn_q_norm=%s attn_k_norm=%s attn_output=%s "
                             "idx_q=%s idx_k=%s idx_q_norm=%s idx_k_norm=%s hc_attn_norm=%s hc_attn_down=%s hc_attn_up=%s "
                             "hc_ffn_norm=%s hc_ffn_down=%s hc_ffn_up=%s gate_inp=%s gate_inp_sh=%s gate_sh=%s up_sh=%s down_sh=%s "
                             "gate_exps=%s up_exps=%s down_exps=%s  ne_gate=%d,%d,%d ne_eh=%d,%d\n",
                     ty(lw.attn_q).c_str(), ty(lw.attn_k).c_str(), ty(lw.attn_v).c_str(), ty(lw.attn_q_norm).c_str(),
                     ty(lw.attn_k_norm).c_str(), ty(lw.attn_output).c_str(), ty(lw.indexer_q_proj).c_str(),
                     ty(lw.indexer_k_proj).c_str(), ty(lw.indexer_q_norm).c_str(), ty(lw.indexer_k_norm).c_str(),
                     ty(lw.hc_attn_norm).c_str(), ty(lw.hc_attn_down_inject).c_str(), ty(lw.hc_attn_up).c_str(),
                     ty(lw.hc_ffn_norm).c_str(), ty(lw.hc_ffn_down_inject).c_str(), ty(lw.hc_ffn_up).c_str(),
                     ty(lw.ffn_gate_inp).c_str(), ty(lw.ffn_gate_inp_shexp).c_str(), ty(lw.ffn_gate_shexp).c_str(),
                     ty(lw.ffn_up_shexp).c_str(), ty(lw.ffn_down_shexp).c_str(),
                     ty(lw.ffn_gate_exps).c_str(), ty(lw.ffn_up_exps).c_str(), ty(lw.ffn_down_exps).c_str(),
                     static_cast<int>(lw.ffn_gate_exps.ne[0]), static_cast<int>(lw.ffn_gate_exps.ne[1]),
                     static_cast<int>(lw.ffn_gate_exps.ne[2]), static_cast<int>(mtp_.eh_proj.ne[0]),
                     static_cast<int>(mtp_.eh_proj.ne[1]));
    }
}

void Qwen4MtpDraft::forward_prefill(const float * res_hc, int32_t n_tokens) {
    assert(n_tokens > 0 && pos_ + n_tokens <= qsa_.max_ctx);
    scratch_.ensure(n_tokens, qsa_.max_ctx);
    auto & sc = scratch_;
    const auto & lw = mtp_.layer;
    std::memcpy(sc.res_hc.data(), res_hc, static_cast<size_t>(n_tokens) * HC_DIM * sizeof(float));
    hc_mix_f32(sc.res_hc.data(), lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
               true, sc.hc_mixed.data(), sc.hc_inject.data(), sc, n_tokens);
    qsa_layer(lw, qsa_, pos_, sc.hc_mixed.data(), nullptr, sc, n_tokens);
    pos_ += n_tokens;
}

void Qwen4MtpDraft::forward(
        const int32_t * tokens, const float * previous_residuals,
        int32_t n_tokens, float * mixed_out, float * res_out) {
    static const bool prof = std::getenv("QWEN4_MTP_CPU_PROF") != nullptr;
    static double acc[8] = {0,0,0,0,0,0,0,0};
    static int32_t calls = 0;
    auto now = [] { return std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t0 = prof ? now() : 0.0;
    auto lap = [&](int i) { if (prof) { const double t = now(); acc[i] += t - t0; t0 = t; } };
    assert(n_tokens > 0 && pos_ + n_tokens <= qsa_.max_ctx);
    constexpr size_t emb_bytes = D_MODEL * sizeof(float);
    constexpr int32_t eh_dim = 2 * D_MODEL;
    constexpr size_t row_bytes = (D_MODEL / 256) * sizeof(BlockQ5_K);
    scratch_.ensure(n_tokens, qsa_.max_ctx);
    eh_input_.resize(static_cast<size_t>(n_tokens) * HC_MULT * eh_dim);

    #pragma omp parallel for schedule(static) if(n_tokens > 1)
    for (int32_t t = 0; t < n_tokens; ++t) {
        float emb[D_MODEL];
        const uint8_t * row = weights_.token_embd.data + static_cast<size_t>(tokens[t]) * row_bytes;
        dequantize_row(GGMLType::Q5_K, row, emb, D_MODEL);
        rmsnorm_f32(emb, mtp_.enorm.as<float>(), emb, D_MODEL);

        for (int32_t stream = 0; stream < HC_MULT; ++stream) {
            const size_t group = static_cast<size_t>(t) * HC_MULT + stream;
            const size_t stream_off = static_cast<size_t>(stream) * D_MODEL;
            float * eh = eh_input_.data() + group * eh_dim;
            std::memcpy(eh, emb, emb_bytes);
            rmsnorm_f32(previous_residuals + group * D_MODEL, mtp_.hnorm.as<float>() + stream_off,
                        eh + D_MODEL, D_MODEL);
        }
    }

    lap(0);
    if (std::getenv("QWEN4_MTP_DUMP")) {
        auto d = [&](const char * nm, const float * p, int n) {
            double sum = 0; int nan = 0;
            for (int i = 0; i < n; ++i) { if (std::isnan(p[i])) ++nan; sum += p[i]; }
            std::fprintf(stderr, "CPUDRAFT %-12s n=%d sum=%.4f nan=%d first=[%.4f %.4f %.4f %.4f]\n",
                         nm, n, sum, nan, p[0], p[1], p[2], p[3]);
        };
        d("emb", scratch_.hc_mixed.data(), 0);
        d("eh_input", eh_input_.data(), 2 * D_MODEL);
        std::fprintf(stderr, "CPUDRAFT %-12s n=%d first=[%.5f %.5f %.5f %.5f]\n", "eh_hnorm", 0, eh_input_[D_MODEL], eh_input_[D_MODEL + 1], eh_input_[D_MODEL + 2], eh_input_[D_MODEL + 3]);
        std::fprintf(stderr, "CPUDRAFT %-12s n=%d first=[%.5f %.5f %.5f %.5f]\n", "eh_g1", 0, eh_input_[2 * D_MODEL], eh_input_[2 * D_MODEL + 1], eh_input_[2 * D_MODEL + 2], eh_input_[2 * D_MODEL + 3]);
        std::fprintf(stderr, "CPUDRAFT %-12s n=%d first=[%.5f %.5f | %.5f %.5f]\n", "prev_res", 0, previous_residuals[0], previous_residuals[1], previous_residuals[D_MODEL], previous_residuals[D_MODEL + 1]);
    }
    auto & sc = scratch_;
    const auto & lw = mtp_.layer;
    matmul_f32(mtp_.eh_proj, eh_input_.data(), sc.res_hc.data(), n_tokens * HC_MULT);
    lap(1);
    if (std::getenv("QWEN4_MTP_DUMP")) {
        auto d = [&](const char * nm, const float * p, int n) {
            double sum = 0; int nan = 0;
            for (int i = 0; i < n; ++i) { if (std::isnan(p[i])) ++nan; sum += p[i]; }
            std::fprintf(stderr, "CPUDRAFT %-12s n=%d sum=%.4f nan=%d first=[%.4f %.4f %.4f %.4f]\n",
                         nm, n, sum, nan, p[0], p[1], p[2], p[3]);
        };
        d("res_hc", sc.res_hc.data(), HC_DIM);
    }
    hc_mix_f32(sc.res_hc.data(), lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
               true, sc.hc_mixed.data(), sc.hc_inject.data(), sc, n_tokens);
    lap(2);
    if (std::getenv("QWEN4_MTP_DUMP")) {
        auto d = [&](const char * nm, const float * p, int n) {
            double sum = 0; int nan = 0;
            for (int i = 0; i < n; ++i) { if (std::isnan(p[i])) ++nan; sum += p[i]; }
            std::fprintf(stderr, "CPUDRAFT %-12s n=%d sum=%.4f nan=%d first=[%.4f %.4f %.4f %.4f]\n",
                         nm, n, sum, nan, p[0], p[1], p[2], p[3]);
        };
        d("mixed_attn", sc.hc_mixed.data(), D_MODEL);
    }
    const int32_t n_prefix = mixed_out ? n_tokens - 1 : n_tokens;
    if (n_prefix > 0) {
        qsa_layer(lw, qsa_, pos_, sc.hc_mixed.data(), nullptr, sc, n_prefix);
    }
    lap(3);

    if (mixed_out) {
        float * last_res = sc.res_hc.data() + static_cast<size_t>(n_prefix) * HC_DIM;
        const float * last_mix = sc.hc_mixed.data() + static_cast<size_t>(n_prefix) * D_MODEL;
        const float * last_inject = sc.hc_inject.data() + n_prefix * HC_MULT;
        qsa_layer(lw, qsa_, pos_ + n_prefix, last_mix, sc.block_out.data(), sc, 1);
        lap(4);
        if (std::getenv("QWEN4_MTP_DUMP")) {
            auto d = [&](const char * nm, const float * p, int n) {
                double sum = 0; int nan = 0;
                for (int i = 0; i < n; ++i) { if (std::isnan(p[i])) ++nan; sum += p[i]; }
                std::fprintf(stderr, "CPUDRAFT %-12s n=%d sum=%.4f nan=%d first=[%.4f %.4f %.4f %.4f]\n",
                             nm, n, sum, nan, p[0], p[1], p[2], p[3]);
            };
            d("kqv", sc.qsa_kqv_out.data(), N_Q_HEADS * HEAD_DIM);
            d("block_attn", sc.block_out.data(), D_MODEL);
        }
        hc_combine_f32(last_res, sc.block_out.data(), last_inject, 1);
        hc_mix_f32(last_res, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                   true, sc.hc_mixed.data(), sc.hc_inject.data(), sc, 1);
        lap(5);
        if (std::getenv("QWEN4_MTP_ROUTE_DUMP")) {
            static FILE * rf = std::fopen(std::getenv("QWEN4_MTP_ROUTE_DUMP"), "w");
            std::vector<float> rl(N_EXPERTS);
            matmul_f32(lw.ffn_gate_inp.data, lw.ffn_gate_inp.type, D_MODEL, N_EXPERTS,
                       sc.hc_mixed.data(), D_MODEL, rl.data(), N_EXPERTS, 1);
            std::vector<int32_t> idx(N_EXPERTS);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + N_EXPERTS_USED, idx.end(),
                              [&](int32_t a, int32_t b) { return rl[a] > rl[b]; });
            if (rf) { for (int k = 0; k < N_EXPERTS_USED; ++k) std::fprintf(rf, "%d ", idx[k]); std::fprintf(rf, "\n"); }
        }
        moe_layer(lw, sc.hc_mixed.data(), sc.block_out.data(), sc, 1);
        lap(6);
        hc_combine_f32(last_res, sc.block_out.data(), sc.hc_inject.data(), 1);
        if (res_out) {
            std::memcpy(res_out, last_res, static_cast<size_t>(HC_DIM) * sizeof(float));
        }
        hc_mix_f32(last_res, mtp_.head_norm, mtp_.head_down, mtp_.head_up,
                   false, mixed_out, nullptr, sc, 1);
    }
    lap(7);
    pos_ += n_tokens;
    if (prof && ++calls % 64 == 0) {
        static const char * nm[8] = {"emb+norms","eh_proj","hc_mix","qsa_prefix","qsa_last","hc_ffn","moe","head"};
        double tot = 0; for (double v : acc) tot += v;
        std::fprintf(stderr, "CPUDRAFT n=%d total=%.1f us:", calls, tot / calls);
        for (int i = 0; i < 8; ++i) std::fprintf(stderr, " %s=%.1f", nm[i], acc[i] / calls);
        std::fprintf(stderr, "\n");
    }
}

} // namespace qwen4
