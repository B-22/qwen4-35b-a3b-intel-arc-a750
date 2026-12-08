#include "tokenizer.hpp"
#include "unicode.h"

#include <algorithm>
#include <queue>
#include <tuple>
#include <utility>

namespace qwen4 {

static size_t next_utf8(const std::string & s, size_t pos, uint32_t & cp) {
    uint8_t c = static_cast<uint8_t>(s[pos]);
    if (c < 0x80) {
        cp = c;
        return 1;
    } else if ((c >> 5) == 0x6 && pos + 1 < s.size()) {
        cp = ((c & 0x1F) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
        return 2;
    } else if ((c >> 4) == 0xE && pos + 2 < s.size()) {
        cp = ((c & 0x0F) << 12) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6) | (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
        return 3;
    } else if ((c >> 3) == 0x1E && pos + 3 < s.size()) {
        cp = ((c & 0x07) << 18) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12) |
             ((static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6) | (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
        return 4;
    }
    cp = c;
    return 1;
}

void Tokenizer::init(const TokenizerData & data) {
    id_to_token_ = data.tokens;
    token_types_ = data.token_types;
    eos_id_ = data.eos_token_id;

    token_to_id_.clear();
    special_to_id_.clear();
    special_list_desc_.clear();
    token_to_id_.reserve(id_to_token_.size());

    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        const auto & tok = id_to_token_[i];
        token_to_id_[tok] = static_cast<int32_t>(i);
        if (i < token_types_.size() && (token_types_[i] == 3 || token_types_[i] == 4)) {
            special_to_id_[tok] = static_cast<int32_t>(i);
            special_list_desc_.push_back(tok);
        }
    }
    std::sort(special_list_desc_.begin(), special_list_desc_.end(),
              [](const std::string & a, const std::string & b) { return a.size() > b.size(); });

    bpe_ranks_.clear();
    bpe_ranks_.reserve(data.merges.size());
    for (size_t i = 0; i < data.merges.size(); ++i) {
        bpe_ranks_.emplace(data.merges[i], static_cast<int32_t>(i));
    }

    // Standard GPT-2 byte <-> unicode codepoint table
    bool is_direct[256]{};
    for (int b = 33;  b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t extra = 256;
    cp_to_byte_.clear();
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : extra++;
        cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }
}

std::vector<int32_t> Tokenizer::encode_plain(const std::string & text) const {
    // Qwen4 uses the Qwen3.5 Unicode pre-tokenizer and a direct vocabulary lookup
    // before applying BPE, as specified by tokenizer.ggml.pre in the model.
    static const std::vector<std::string> patterns{
        R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)",
    };
    struct Symbol {
        size_t offset;
        size_t size;
        int previous;
        int next;
    };
    // Rank first, then the leftmost position, matching llama.cpp.
    using Merge = std::tuple<int32_t, int, int, size_t>;
    std::vector<int32_t> ids;
    const auto append_token = [&](const std::string & piece) {
        const auto token = token_to_id_.find(piece);
        if (token == token_to_id_.end() || special_to_id_.contains(piece)) return false;
        ids.push_back(token->second);
        return true;
    };
    for (const auto & word : unicode_regex_split(text, patterns)) {
        if (append_token(word)) continue;

        std::vector<Symbol> symbols;
        for (size_t offset = 0; offset < word.size();) {
            const size_t size = unicode_len_utf8(word[offset]);
            const int index = static_cast<int>(symbols.size());
            symbols.push_back({offset, size, index - 1, index + 1});
            offset += size;
        }
        if (symbols.empty()) continue;
        symbols.back().next = -1;

        std::priority_queue<Merge, std::vector<Merge>, std::greater<Merge>> pending;
        const auto queue_merge = [&](int left, int right) {
            if (left < 0 || right < 0) return;
            const auto & a = symbols[left];
            const auto & b = symbols[right];
            const auto rank = bpe_ranks_.find(word.substr(a.offset, a.size) + " " + word.substr(b.offset, b.size));
            if (rank != bpe_ranks_.end()) pending.emplace(rank->second, left, right, a.size + b.size);
        };
        for (int i = 0; i < static_cast<int>(symbols.size()) - 1; ++i) queue_merge(i, i + 1);
        while (!pending.empty()) {
            const auto [rank, left, right, size] = pending.top();
            pending.pop();
            auto & a = symbols[left];
            auto & b = symbols[right];
            if (!a.size || !b.size || a.size + b.size != size) continue;
            a.size += b.size;
            b.size = 0;
            a.next = b.next;
            if (a.next >= 0) symbols[a.next].previous = left;
            queue_merge(a.previous, left);
            queue_merge(left, a.next);
        }
        for (int i = 0; i >= 0; i = symbols[i].next) {
            const auto & sym = symbols[i];
            if (append_token(word.substr(sym.offset, sym.size))) continue;
            for (size_t offset = sym.offset; offset < sym.offset + sym.size;) {
                const size_t size = unicode_len_utf8(word[offset]);
                ids.push_back(token_to_id_.at(word.substr(offset, size)));
                offset += size;
            }
        }
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string & text, bool parse_special) const {
    if (!parse_special || special_list_desc_.empty()) {
        return encode_plain(text);
    }
    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        const std::string * best_sp = nullptr;
        for (const auto & sp : special_list_desc_) {
            if (sp.empty()) continue;
            size_t f = text.find(sp, pos);
            if (f != std::string::npos && (best_pos == std::string::npos || f < best_pos)) {
                best_pos = f;
                best_sp = &sp;
            }
        }
        if (!best_sp) {
            auto sub = encode_plain(text.substr(pos));
            out.insert(out.end(), sub.begin(), sub.end());
            break;
        }
        if (best_pos > pos) {
            auto sub = encode_plain(text.substr(pos, best_pos - pos));
            out.insert(out.end(), sub.begin(), sub.end());
        }
        out.push_back(special_to_id_.at(*best_sp));
        pos = best_pos + best_sp->size();
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
    if (static_cast<size_t>(id) < token_types_.size() && token_types_[id] == 3) {
        return id_to_token_[id];
    }
    const std::string & tok = id_to_token_[id];
    std::string out;
    size_t pos = 0;
    while (pos < tok.size()) {
        uint32_t cp = 0;
        size_t len = next_utf8(tok, pos, cp);
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(tok, pos, len);
        }
        pos += len;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> & ids) const {
    std::string s;
    for (int32_t id : ids) s += decode_token(id);
    return s;
}

bool Tokenizer::is_eog(int32_t id) const {
    return id == eos_id_ || id == 248044 || id == 248045 || id == 248046;
}

} // namespace qwen4
