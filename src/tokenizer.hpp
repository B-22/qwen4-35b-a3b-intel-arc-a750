#pragma once

#include "gguf_loader.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

class Tokenizer {
public:
    void init(const TokenizerData & data);

    std::vector<int32_t> encode(const std::string & text, bool parse_special = true) const;
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t> & ids) const;

    int32_t eos_id() const { return eos_id_; }
    bool is_eog(int32_t id) const;

private:
    std::vector<std::string> id_to_token_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::string> special_list_desc_;
    std::unordered_map<std::string, int32_t> bpe_ranks_; // "a b" -> rank
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
    int32_t eos_id_ = 248046;

    std::vector<int32_t> encode_plain(const std::string & text) const;
};

} // namespace qwen4
