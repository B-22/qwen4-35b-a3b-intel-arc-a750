#pragma once

#include "qwen4_config.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
};

const char * ggml_type_name(GGMLType t);
size_t ggml_type_block_size(GGMLType t);
size_t ggml_type_byte_size(GGMLType t);
size_t tensor_nbytes(GGMLType t, const uint64_t ne[4]);

struct TensorRef {
    const uint8_t * data = nullptr;
    GGMLType type = GGMLType::F32;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint64_t nbytes = 0;
    std::string name;

    bool valid() const { return data != nullptr; }

    template <typename T>
    const T * as() const {
        return reinterpret_cast<const T *>(data);
    }

    const uint8_t * expert_ptr(int32_t exp_idx, size_t exp_bytes) const {
        return data + static_cast<size_t>(exp_idx) * exp_bytes;
    }
};

struct Qwen4LayerWeights {
    // Hyper-Connection pre/post around token mixer and FFN
    TensorRef hc_attn_norm;
    TensorRef hc_attn_down_inject;
    TensorRef hc_attn_up;
    TensorRef hc_ffn_norm;
    TensorRef hc_ffn_down_inject;
    TensorRef hc_ffn_up;

    // Recurrent (DeltaNet) weights (valid when !is_qsa)
    TensorRef attn_qkv_gate;
    TensorRef ssm_beta_alpha;
    TensorRef ssm_conv1d;
    TensorRef ssm_dt_bias;
    TensorRef ssm_a;
    TensorRef ssm_norm;
    TensorRef ssm_out;

    // Full attention (QSA) weights (valid when is_qsa)
    TensorRef attn_q;
    TensorRef attn_k;
    TensorRef attn_v;
    TensorRef attn_q_norm;
    TensorRef attn_k_norm;
    TensorRef attn_output;
    TensorRef indexer_q_proj;
    TensorRef indexer_k_proj;
    TensorRef indexer_q_norm;
    TensorRef indexer_k_norm;

    // PLE weights (valid when layer == 1)
    TensorRef ple_key;
    TensorRef ple_value;
    TensorRef ple_norm_key;
    TensorRef ple_norm_query;
    TensorRef ple_norm_conv;
    TensorRef ple_conv1d;

    // MoE weights
    TensorRef ffn_gate_inp;
    TensorRef ffn_gate_exps;
    TensorRef ffn_up_exps;
    TensorRef ffn_down_exps;
    TensorRef ffn_gate_inp_shexp;
    TensorRef ffn_gate_shexp;
    TensorRef ffn_up_shexp;
    TensorRef ffn_down_shexp;
};

struct Qwen4MtpWeights {
    Qwen4LayerWeights layer;
    TensorRef eh_proj;
    TensorRef enorm;
    TensorRef hnorm;
    TensorRef head_norm;
    TensorRef head_down;
    TensorRef head_up;
};

struct PleMeta {
    std::array<uint64_t, PLE_NGRAM> multipliers{};
    std::array<uint32_t, PLE_N_HEADS> head_offsets{};
    std::array<uint32_t, PLE_N_HEADS> head_vocab_sizes{};
    int32_t eos_token_id = PLE_EOS_ID;
    int32_t image_token_id = PLE_IMG_ID;
};

struct TokenizerData {
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    std::vector<std::string> merges;
    int32_t eos_token_id = 248046;
    int32_t padding_token_id = 248044;
    bool add_bos = false;
    bool add_eos = false;
};

struct MmapShard {
    int fd = -1;
    uint8_t * addr = nullptr;
    size_t size = 0;
};

struct Qwen4Weights {
    std::vector<MmapShard> shards;
    std::unordered_map<std::string, TensorRef> by_name;

    PleMeta ple_meta;
    TokenizerData tokenizer;

    TensorRef token_embd;
    TensorRef per_layer_token_embd;
    TensorRef output_hc_norm;
    TensorRef output_hc_down;
    TensorRef output_hc_up;
    TensorRef output;

    std::array<Qwen4LayerWeights, N_LAYERS> layers;
    std::optional<Qwen4MtpWeights> mtp;

    // Optional O_DIRECT handle for large external PLE tables (e.g., 41 GB BF16 engram table)
    // to prevent OS page cache from evicting Shard 1 CPU MoE weights on 31 GiB RAM hosts.
    int ple_direct_fd = -1;
    uint64_t ple_file_offset = 0;
    uint64_t ple_file_size = 0;
    std::string ple_source_path;

    ~Qwen4Weights();
    Qwen4Weights() = default;
    Qwen4Weights(const Qwen4Weights &) = delete;
    Qwen4Weights & operator=(const Qwen4Weights &) = delete;
};

// Loads shard1 and auto-discovers shard2 (e.g., *-00001-of-00002.gguf -> *-00002-of-00002.gguf).
bool load_qwen4_gguf(const std::string & shard1_path, Qwen4Weights & out, std::string & err, bool load_mtp = false);

} // namespace qwen4
