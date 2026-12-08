#pragma once

#include "gguf_loader.hpp"
#include "state.hpp"

namespace qwen4 {

class Qwen4MtpDraft {
public:
    Qwen4MtpDraft(const Qwen4Weights & weights, int32_t max_ctx);

    struct Checkpoint {
        int32_t pos = 0;
        std::array<float, (IDX_KPOOL - 1) * IDX_DIM> tail_k_raw{};
    };

    // Input row t pairs tokens[t] with the target residual for the preceding position.
    // The first position uses a zero residual. Only the last row produces an output when mixed_out is set.
    // If res_out is also set (requires mixed_out != nullptr), copies the post-MoE HC residual [HC_DIM] of the last row.
    void forward(const int32_t * tokens, const float * previous_residuals,
                 int32_t n_tokens, float * mixed_out = nullptr, float * res_out = nullptr);

    // Prompt rows whose eh_proj output (res_hc, [n_tokens, HC_DIM]) the GPU already computed:
    // the rest of forward() without an output (hc_mix and the attention history).
    void forward_prefill(const float * res_hc, int32_t n_tokens);

    Checkpoint checkpoint() const { return {pos_, qsa_.tail_k_raw}; }
    void restore(const Checkpoint & ckpt) { pos_ = ckpt.pos; qsa_.tail_k_raw = ckpt.tail_k_raw; }

    // State after the last forward: the next position and the draft layer's own attention
    // history (K/V cache, pooled indexer keys, raw keys of the incomplete block).  The GPU
    // draft takes its starting state from here.
    int32_t position() const { return pos_; }
    const QsaLayerState & qsa_state() const { return qsa_; }
    // Debug snapshots restore the draft history without running the prompt.
    QsaLayerState & mutable_qsa_state() { return qsa_; }
    void set_position(int32_t pos) { pos_ = pos; }

private:
    const Qwen4Weights & weights_;
    const Qwen4MtpWeights & mtp_;
    int32_t pos_ = 0;
    QsaLayerState qsa_;
    Qwen4Scratch scratch_;
    std::vector<float> eh_input_;
};

} // namespace qwen4
