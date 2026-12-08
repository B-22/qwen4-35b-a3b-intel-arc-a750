#pragma once

#include "qwen4_config.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace qwen4 {

struct PleState {
    std::array<int32_t, PLE_NGRAM - 1> prev_tokens;
    std::vector<float> conv_hist; // [PLE_CONV_HIST][HC_DIM] = 9 * 8192

    void init(int32_t eos_id);
    void reset(int32_t eos_id);
};

struct DeltaNetLayerState {
    std::vector<float> conv_hist; // [SSM_CONV_HIST][SSM_CONV_DIM] = 3 * 8192
    std::vector<float> ssm_state; // [SSM_DT_RANK][SSM_D_STATE][SSM_D_STATE] = 32 * 128 * 128

    void init();
    void reset();
};

struct QsaLayerState {
    int32_t max_ctx = 0;
    // Compact 4:1 pooled indexer keys (VRAM-resident in M2/M3):
    // [max_blocks][IDX_DIM] FP16
    std::vector<uint16_t> pooled_k;
    // Raw indexer keys for current incomplete 4-token block (up to 3 tokens):
    // [3][IDX_DIM] F32
    std::array<float, (IDX_KPOOL - 1) * IDX_DIM> tail_k_raw{};

    // Host-RAM Lazy-Paged FP16 KV Cache (QSA Offload):
    // Each page stores KV_PAGE_TOKENS * N_KV_HEADS * HEAD_DIM FP16 values = 4 MiB.
    std::vector<std::unique_ptr<uint16_t[]>> pages_k;
    std::vector<std::unique_ptr<uint16_t[]>> pages_v;

    void init(int32_t max_ctx_tokens);
    void reset();

    uint16_t * ensure_k_slot(int32_t pos);
    uint16_t * ensure_v_slot(int32_t pos);
    const uint16_t * k_slot(int32_t pos) const;
    const uint16_t * v_slot(int32_t pos) const;

    // Debug snapshots: the K/V rows [0, n_pos) page by page, K before V.
    bool write_kv(std::FILE * f, int32_t n_pos) const;
    bool read_kv(std::FILE * f, int32_t n_pos);
};

struct Qwen4Scratch {
    int32_t max_tokens = 0;

    // Sequence-level residual [T, HC_DIM]
    std::vector<float> res_hc;
    std::vector<float> hc_xn;
    std::vector<float> hc_lo_inject; // [T, 260]
    std::vector<float> hc_lo_silu;   // [T, 256]
    std::vector<float> hc_gate;      // [T, HC_DIM]
    std::vector<float> hc_mixed;     // [T, D_MODEL]
    std::vector<float> hc_inject;    // [T, HC_MULT]
    std::vector<float> block_out;    // [T, D_MODEL]

    // PLE buffers
    std::vector<float> ple_emb;      // [T, PLE_EMB_DIM]
    std::vector<float> ple_key;      // [T, HC_DIM]
    std::vector<float> ple_val;      // [T, D_MODEL]
    std::vector<float> ple_gated;    // [T, HC_DIM]
    std::vector<float> ple_normed;   // [T, HC_DIM]
    std::vector<float> ple_conv_out; // [T, HC_DIM]

    // DeltaNet buffers
    std::vector<float> gdn_qkvz;     // [T, SSM_QKV_GATE_ROWS]
    std::vector<float> gdn_ba;       // [T, 2 * SSM_DT_RANK]
    std::vector<float> gdn_conv_out; // [T, SSM_CONV_DIM]
    std::vector<float> gdn_attn_out; // [T, SSM_VAL_DIM]

    // QSA buffers
    std::vector<float> qsa_q_full;   // [T, N_Q_HEADS * HEAD_DIM * 2]
    std::vector<float> qsa_q;        // [T, N_Q_HEADS * HEAD_DIM]
    std::vector<float> qsa_gate;     // [T, N_Q_HEADS * HEAD_DIM]
    std::vector<float> qsa_k;        // [T, N_KV_HEADS * HEAD_DIM]
    std::vector<float> qsa_v;        // [T, N_KV_HEADS * HEAD_DIM]
    std::vector<float> qsa_kqv_out;  // [T, N_Q_HEADS * HEAD_DIM]
    std::vector<float> idx_q;        // [T, IDX_HEADS * IDX_DIM]
    std::vector<float> idx_k_raw;    // [T, IDX_DIM]
    std::vector<float> idx_scores;   // [max_blocks]
    std::vector<int32_t> idx_sel_pos;// [IDX_TOP_K + IDX_KPOOL]

    // MoE buffers
    std::vector<float> moe_logits;   // [T, N_EXPERTS]
    std::vector<float> moe_out;      // [T, D_MODEL]
    std::vector<float> shexp_gate;   // [T, D_FF_SHEXP]
    std::vector<float> shexp_up;     // [T, D_FF_SHEXP]
    std::vector<float> shexp_out;    // [T, D_MODEL]
    std::vector<float> exp_gate;     // [D_FF_EXP] (per-thread or per-token)
    std::vector<float> exp_up;       // [D_FF_EXP]
    std::vector<float> exp_down;     // [D_MODEL]

    void ensure(int32_t n_tokens, int32_t max_ctx);
};

struct Qwen4FirstTokenState {
    PleState ple;
    std::array<DeltaNetLayerState, N_RECR_LAYERS> recr;
};

// A checkpoint owns the recurrent state. The caller retains the matching append-only
// QSA KV and completed indexer blocks in the same live state.
struct Qwen4PrefixState {
    int32_t n_pos = 0;
    Qwen4FirstTokenState recurrent;
    std::array<std::array<float, (IDX_KPOOL - 1) * IDX_DIM>, N_QSA_LAYERS> qsa_tail{};
    std::array<int32_t, N_RECR_LAYERS> gpu_ring_pos{};
};

struct Qwen4State {
    int32_t max_ctx = DEFAULT_MAX_CTX;
    int32_t n_pos = 0; // total tokens processed so far
    int32_t ple_eos_id = PLE_EOS_ID;

    PleState ple;
    std::array<DeltaNetLayerState, N_RECR_LAYERS> recr;
    std::array<QsaLayerState, N_QSA_LAYERS> qsa;
    Qwen4Scratch scratch;
    std::unique_ptr<Qwen4FirstTokenState> first_token; // CPU verification checkpoint

    void init(int32_t max_ctx_tokens, int32_t eos_id = PLE_EOS_ID);
    void reset();
    void reject_second_token();
    Qwen4PrefixState save_prefix() const;
    void restore_prefix(const Qwen4PrefixState & prefix);
};

} // namespace qwen4
