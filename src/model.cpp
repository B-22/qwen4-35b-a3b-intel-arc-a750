#include "model.hpp"
#include "cpu_ops.hpp"
#include "quant.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

namespace qwen4 {

static void dump_f32_tensor(const DebugDumpOpts * dbg, const char * name, const float * data, int32_t ne0, int32_t ne1, int32_t ne2) {
    if (!dbg || dbg->dir.empty()) return;
    fs::create_directories(dbg->dir);
    std::string path = dbg->dir + "/step" + std::to_string(dbg->step) + "_" + name + ".bin";
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    int32_t nb = static_cast<int32_t>(static_cast<size_t>(ne0) * ne1 * ne2 * sizeof(float));
    int32_t hdr[6] = {0 /* F32 */, ne0, ne1, ne2, 1, nb};
    std::fwrite(hdr, sizeof(int32_t), 6, f);
    std::fwrite(data, 1, static_cast<size_t>(nb), f);
    std::fclose(f);
}

bool Qwen4Model::load(const std::string & shard1_path, std::string & err, bool load_mtp) {
    return load_qwen4_gguf(shard1_path, weights_, err, load_mtp);
}

void Qwen4Model::forward(
        Qwen4State & state,
        const int32_t * tokens,
        int32_t n_tokens,
        float * out_logits,
        const DebugDumpOpts * dbg,
        ForwardCapture capture) const {
    if (n_tokens <= 0) return;
    Qwen4FirstTokenState * first = nullptr;
    if (capture.first_logits) {
        assert(n_tokens == 2);
        if (!state.first_token) {
            state.first_token = std::make_unique<Qwen4FirstTokenState>();
            state.first_token->ple.init(state.ple_eos_id);
            for (auto & layer : state.first_token->recr) layer.init();
        }
        first = state.first_token.get();
        first->ple.prev_tokens = {state.ple.prev_tokens.back(), tokens[0]};
    }
    state.scratch.ensure(n_tokens, state.max_ctx);
    auto & sc = state.scratch;

    // 1. Token embedding lookup (Q5_K, [2048, 248320]) -> repeat 4x into res_hc [T, 8192]
    float * res_hc = sc.res_hc.data();
    const size_t emb_row_bytes = (static_cast<size_t>(D_MODEL) / 256) * sizeof(BlockQ5_K);
    std::vector<float> inp_emb_dbg;
    if (dbg && !dbg->dir.empty()) inp_emb_dbg.resize(static_cast<size_t>(n_tokens) * D_MODEL);

    for (int32_t t = 0; t < n_tokens; ++t) {
        const int32_t tid = tokens[t];
        float emb_row[D_MODEL];
        dequantize_row(GGMLType::Q5_K,
                       weights_.token_embd.data + static_cast<size_t>(tid) * emb_row_bytes,
                       emb_row, D_MODEL);
        if (!inp_emb_dbg.empty()) {
            std::memcpy(inp_emb_dbg.data() + t * D_MODEL, emb_row, D_MODEL * sizeof(float));
        }
        float * dst_t = res_hc + static_cast<size_t>(t) * HC_DIM;
        for (int32_t s = 0; s < HC_MULT; ++s) {
            std::memcpy(dst_t + s * D_MODEL, emb_row, D_MODEL * sizeof(float));
        }
    }
    if (!inp_emb_dbg.empty()) {
        dump_f32_tensor(dbg, "model.input_embed", inp_emb_dbg.data(), D_MODEL, n_tokens, 1);
        dump_f32_tensor(dbg, "hc_init", res_hc, D_MODEL, HC_MULT, n_tokens);
    }

    // 2. PLE n-gram hash & IQ4_NL gather from Shard 2 mmap
    ple_hash_and_gather(weights_, state.ple, tokens, n_tokens, sc.ple_emb.data());
    if (dbg && !dbg->dir.empty()) {
        dump_f32_tensor(dbg, "ple_embd", sc.ple_emb.data(), PLE_EMB_DIM, n_tokens, 1);
    }

    // 3. 40 trunk layers
    for (int32_t il = 0; il < N_LAYERS; ++il) {
        const auto & lw = weights_.layers[il];

        if (il == PLE_LAYER) {
            ple_apply_layer1(lw, state.ple, sc.ple_emb.data(), res_hc, sc, n_tokens,
                             first ? first->ple.conv_hist.data() : nullptr);
            if (dbg && !dbg->dir.empty()) {
                dump_f32_tensor(dbg, "ple_conv_out-1", sc.ple_conv_out.data(), D_MODEL, HC_MULT, n_tokens);
            }
        }

        // Pre-attention / Pre-DeltaNet HC mix
        hc_mix_f32(res_hc, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                   true, sc.hc_mixed.data(), sc.hc_inject.data(), sc, n_tokens);
        if (dbg && !dbg->dir.empty() && il == 0) {
            dump_f32_tensor(dbg, "hc_norm-0", sc.hc_xn.data(), D_MODEL, HC_MULT, n_tokens);
            dump_f32_tensor(dbg, "hc_gate-0", sc.hc_gate.data(), D_MODEL, HC_MULT, n_tokens);
            dump_f32_tensor(dbg, "hc_mixed-0", sc.hc_mixed.data(), D_MODEL, n_tokens, 1);
        }

        if (is_recr_layer(il)) {
            const int32_t ri = recr_layer_index(il);
            deltanet_layer(lw, state.recr[ri],
                           sc.hc_mixed.data(), sc.block_out.data(), sc, n_tokens,
                           first ? &first->recr[ri] : nullptr);
            if (dbg && !dbg->dir.empty() && il == 0) {
                dump_f32_tensor(dbg, "linear_attn_out-0", sc.block_out.data(), D_MODEL, n_tokens, 1);
            }
        } else {
            qsa_layer(lw, state.qsa[qsa_layer_index(il)], state.n_pos,
                      sc.hc_mixed.data(), sc.block_out.data(), sc, n_tokens);
            if (dbg && !dbg->dir.empty() && il == 3) {
                dump_f32_tensor(dbg, "attn_output-3", sc.block_out.data(), D_MODEL, n_tokens, 1);
            }
        }

        hc_combine_f32(res_hc, sc.block_out.data(), sc.hc_inject.data(), n_tokens);

        // Pre-FFN HC mix
        hc_mix_f32(res_hc, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                   true, sc.hc_mixed.data(), sc.hc_inject.data(), sc, n_tokens);

        moe_layer(lw, sc.hc_mixed.data(), sc.block_out.data(), sc, n_tokens);
        if (dbg && !dbg->dir.empty() && il == 0) {
            dump_f32_tensor(dbg, "ffn_out-0", sc.block_out.data(), D_MODEL, n_tokens, 1);
        }

        hc_combine_f32(res_hc, sc.block_out.data(), sc.hc_inject.data(), n_tokens);

        if (dbg && !dbg->dir.empty() && (il == 0 || il == 1 || il == 2 || il == 3 || il == 39)) {
            std::string lname = "l_last-" + std::to_string(il);
            dump_f32_tensor(dbg, lname.c_str(), res_hc, D_MODEL, HC_MULT, n_tokens);
        }
    }

    if (capture.residuals) {
        std::memcpy(capture.residuals, res_hc, static_cast<size_t>(n_tokens) * HC_DIM * sizeof(float));
    }
    if (first) {
        hc_mix_f32(res_hc, weights_.output_hc_norm, weights_.output_hc_down, weights_.output_hc_up,
                   false, sc.hc_mixed.data(), nullptr, sc, 1);
        matmul_f32(weights_.output, sc.hc_mixed.data(), capture.first_logits, 1);
    }

    // 4. Final output HC mixer + lm_head
    if (out_logits) {
        const float * last_res_hc = res_hc + static_cast<size_t>(n_tokens - 1) * HC_DIM;
        hc_mix_f32(last_res_hc, weights_.output_hc_norm, weights_.output_hc_down, weights_.output_hc_up,
                   false, sc.hc_mixed.data(), nullptr, sc, 1);
        if (dbg && !dbg->dir.empty()) {
            dump_f32_tensor(dbg, "result_norm", sc.hc_mixed.data(), D_MODEL, 1, 1);
        }
        matmul_f32(weights_.output, sc.hc_mixed.data(), out_logits, 1);
        if (dbg && !dbg->dir.empty()) {
            dump_f32_tensor(dbg, "result_output", out_logits, VOCAB_SIZE, 1, 1);
        }
    }

    state.n_pos += n_tokens;
}

} // namespace qwen4
