#include "state.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>

namespace qwen4 {

void PleState::init(int32_t eos_id) {
    conv_hist.assign(static_cast<size_t>(PLE_CONV_HIST) * HC_DIM, 0.0f);
    prev_tokens.fill(eos_id);
}

void PleState::reset(int32_t eos_id) {
    std::fill(conv_hist.begin(), conv_hist.end(), 0.0f);
    prev_tokens.fill(eos_id);
}

void DeltaNetLayerState::init() {
    conv_hist.assign(static_cast<size_t>(SSM_CONV_HIST) * SSM_CONV_DIM, 0.0f);
    ssm_state.assign(static_cast<size_t>(SSM_DT_RANK) * SSM_D_STATE * SSM_D_STATE, 0.0f);
}

void DeltaNetLayerState::reset() {
    std::fill(conv_hist.begin(), conv_hist.end(), 0.0f);
    std::fill(ssm_state.begin(), ssm_state.end(), 0.0f);
}

void QsaLayerState::init(int32_t max_ctx_tokens) {
    max_ctx = max_ctx_tokens;
    const size_t max_blocks = static_cast<size_t>((max_ctx + IDX_KPOOL - 1) / IDX_KPOOL);
    pooled_k.assign(max_blocks * IDX_DIM, 0);
    tail_k_raw.fill(0.0f);
    const size_t n_pages = static_cast<size_t>((max_ctx + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS);
    pages_k.clear();
    pages_v.clear();
    pages_k.resize(n_pages);
    pages_v.resize(n_pages);
}

void QsaLayerState::reset() {
    std::fill(pooled_k.begin(), pooled_k.end(), 0);
    tail_k_raw.fill(0.0f);
    for (auto & p : pages_k) p.reset();
    for (auto & p : pages_v) p.reset();
}

static constexpr size_t PAGE_ELEMS = static_cast<size_t>(KV_PAGE_TOKENS) * N_KV_HEADS * HEAD_DIM;

uint16_t * QsaLayerState::ensure_k_slot(int32_t pos) {
    const size_t pg = static_cast<size_t>(pos / KV_PAGE_TOKENS);
    const size_t off = static_cast<size_t>(pos % KV_PAGE_TOKENS) * N_KV_HEADS * HEAD_DIM;
    if (!pages_k[pg]) {
        pages_k[pg] = std::make_unique<uint16_t[]>(PAGE_ELEMS);
    }
    return pages_k[pg].get() + off;
}

uint16_t * QsaLayerState::ensure_v_slot(int32_t pos) {
    const size_t pg = static_cast<size_t>(pos / KV_PAGE_TOKENS);
    const size_t off = static_cast<size_t>(pos % KV_PAGE_TOKENS) * N_KV_HEADS * HEAD_DIM;
    if (!pages_v[pg]) {
        pages_v[pg] = std::make_unique<uint16_t[]>(PAGE_ELEMS);
    }
    return pages_v[pg].get() + off;
}

const uint16_t * QsaLayerState::k_slot(int32_t pos) const {
    const size_t pg = static_cast<size_t>(pos / KV_PAGE_TOKENS);
    const size_t off = static_cast<size_t>(pos % KV_PAGE_TOKENS) * N_KV_HEADS * HEAD_DIM;
    return pages_k[pg].get() + off;
}

const uint16_t * QsaLayerState::v_slot(int32_t pos) const {
    const size_t pg = static_cast<size_t>(pos / KV_PAGE_TOKENS);
    const size_t off = static_cast<size_t>(pos % KV_PAGE_TOKENS) * N_KV_HEADS * HEAD_DIM;
    return pages_v[pg].get() + off;
}

void Qwen4Scratch::ensure(int32_t n_tokens, int32_t max_ctx) {
    const size_t max_blocks = static_cast<size_t>((max_ctx + IDX_KPOOL - 1) / IDX_KPOOL);
    if (idx_scores.size() < max_blocks) {
        idx_scores.resize(max_blocks);
    }
    if (idx_sel_pos.size() < static_cast<size_t>(IDX_TOP_K + IDX_KPOOL)) {
        idx_sel_pos.resize(static_cast<size_t>(IDX_TOP_K + IDX_KPOOL));
    }
    if (n_tokens <= max_tokens) return;
    max_tokens = n_tokens;
    const size_t T = static_cast<size_t>(n_tokens);

    res_hc.resize(T * HC_DIM);
    hc_xn.resize(T * HC_DIM);
    hc_lo_inject.resize(T * HC_DOWN_INJ_ROWS);
    hc_lo_silu.resize(T * HC_LOW_RANK);
    hc_gate.resize(T * HC_DIM);
    hc_mixed.resize(T * D_MODEL);
    hc_inject.resize(T * HC_MULT);
    block_out.resize(T * D_MODEL);

    ple_emb.resize(T * PLE_EMB_DIM);
    ple_key.resize(T * HC_DIM);
    ple_val.resize(T * D_MODEL);
    ple_gated.resize(T * HC_DIM);
    ple_normed.resize(T * HC_DIM);
    ple_conv_out.resize(T * HC_DIM);

    gdn_qkvz.resize(T * SSM_QKV_GATE_ROWS);
    gdn_ba.resize(T * 2 * SSM_DT_RANK);
    gdn_conv_out.resize(T * SSM_CONV_DIM);
    gdn_attn_out.resize(T * SSM_VAL_DIM);

    qsa_q_full.resize(T * N_Q_HEADS * HEAD_DIM * 2);
    qsa_q.resize(T * N_Q_HEADS * HEAD_DIM);
    qsa_gate.resize(T * N_Q_HEADS * HEAD_DIM);
    qsa_k.resize(T * N_KV_HEADS * HEAD_DIM);
    qsa_v.resize(T * N_KV_HEADS * HEAD_DIM);
    qsa_kqv_out.resize(T * N_Q_HEADS * HEAD_DIM);
    idx_q.resize(T * IDX_HEADS * IDX_DIM);
    idx_k_raw.resize(T * IDX_DIM);

    moe_logits.resize(T * N_EXPERTS);
    moe_out.resize(T * D_MODEL);
    shexp_gate.resize(T * D_FF_SHEXP);
    shexp_up.resize(T * D_FF_SHEXP);
    shexp_out.resize(T * D_MODEL);
    exp_gate.resize(D_FF_EXP);
    exp_up.resize(D_FF_EXP);
    exp_down.resize(D_MODEL);
}

void Qwen4State::init(int32_t max_ctx_tokens, int32_t eos_id) {
    max_ctx = max_ctx_tokens;
    n_pos = 0;
    ple_eos_id = eos_id;
    ple.init(eos_id);
    for (auto & r : recr) r.init();
    for (auto & q : qsa) q.init(max_ctx_tokens);
    scratch.ensure(1, max_ctx_tokens);
}

void Qwen4State::reset() {
    n_pos = 0;
    ple.reset(ple_eos_id);
    for (auto & r : recr) r.reset();
    for (auto & q : qsa) q.reset();
}

void Qwen4State::reject_second_token() {
    assert(first_token && n_pos >= 2);
    std::swap(ple, first_token->ple);
    recr.swap(first_token->recr);
    // QSA entries are append-only. Attention reads only the committed prefix.
    --n_pos;
}

Qwen4PrefixState Qwen4State::save_prefix() const {
    Qwen4PrefixState prefix;
    prefix.n_pos = n_pos;
    prefix.recurrent.ple = ple;
    prefix.recurrent.recr = recr;
    for (size_t qi = 0; qi < qsa.size(); ++qi) {
        prefix.qsa_tail[qi] = qsa[qi].tail_k_raw;
    }
    return prefix;
}

void Qwen4State::restore_prefix(const Qwen4PrefixState & prefix) {
    if (prefix.n_pos < 0 || prefix.n_pos > n_pos) {
        throw std::out_of_range("the retained KV does not cover the prefix checkpoint");
    }
    ple = prefix.recurrent.ple;
    recr = prefix.recurrent.recr;
    for (size_t qi = 0; qi < qsa.size(); ++qi) {
        qsa[qi].tail_k_raw = prefix.qsa_tail[qi];
    }
    n_pos = prefix.n_pos;
}

bool QsaLayerState::write_kv(std::FILE * f, int32_t n_pos) const {
    constexpr size_t ROW = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM;
    for (int pass = 0; pass < 2; ++pass) {
        for (int32_t pos = 0; pos < n_pos;) {
            const int32_t count = std::min(n_pos - pos, KV_PAGE_TOKENS - pos % KV_PAGE_TOKENS);
            const uint16_t * src = pass == 0 ? k_slot(pos) : v_slot(pos);
            if (std::fwrite(src, sizeof(uint16_t) * ROW, count, f) != static_cast<size_t>(count)) return false;
            pos += count;
        }
    }
    return true;
}

bool QsaLayerState::read_kv(std::FILE * f, int32_t n_pos) {
    constexpr size_t ROW = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM;
    for (int pass = 0; pass < 2; ++pass) {
        for (int32_t pos = 0; pos < n_pos;) {
            const int32_t count = std::min(n_pos - pos, KV_PAGE_TOKENS - pos % KV_PAGE_TOKENS);
            uint16_t * dst = pass == 0 ? ensure_k_slot(pos) : ensure_v_slot(pos);
            if (std::fread(dst, sizeof(uint16_t) * ROW, count, f) != static_cast<size_t>(count)) return false;
            pos += count;
        }
    }
    return true;
}

} // namespace qwen4
