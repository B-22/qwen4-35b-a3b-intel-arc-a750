#include "chat_tool_protocol.hpp"
#include "runtime_env.hpp"
#include "media_processor.hpp"
#include "request_store.hpp"
#include "resource_monitor.hpp"
#include "vision_encoder.hpp" 
#include "serve_session.hpp"
#include "qwen4_dashboard.hpp"

#include "cpp-httplib/httplib.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cctype>
#include <deque>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace {

using json = nlohmann::json;
using namespace qwen4;

struct HttpError : std::runtime_error {
    HttpError(int status, std::string message, const char * code, std::string param = {})
        : std::runtime_error(std::move(message)), status(status), code(code), param(std::move(param)) {}

    int status;
    const char * code;
    std::string param;
};

[[noreturn]] void invalid(std::string message, std::string param = {}) {
    throw HttpError(400, std::move(message), "invalid_request", std::move(param));
}

json error_body(const HttpError & error) {
    const char * type = error.status == 401 ? "authentication_error" :
                        error.status >= 500 ? "server_error" : "invalid_request_error";
    return {{"error", {
        {"message", error.what()}, {"type", type}, {"code", error.code},
        {"param", error.param.empty() ? json(nullptr) : json(error.param)}
    }}};
}

template <typename Json>
std::string serialize(const Json & value) {
    return value.dump(-1, ' ', false, json::error_handler_t::replace);
}

void reply(httplib::Response & res, const json & body, int status = 200) {
    res.status = status;
    res.set_content(serialize(body), "application/json");
}

const json * field(const json & object, const char * name) {
    const auto it = object.find(name);
    return it == object.end() || it->is_null() ? nullptr : &*it;
}

std::string string_field(const json & object, const char * name, std::string fallback = {}) {
    if (const auto * value = field(object, name)) {
        if (!value->is_string()) invalid(std::string(name) + " must be a string", name);
        return value->get<std::string>();
    }
    return fallback;
}

bool bool_field(const json & object, const char * name, bool fallback) {
    if (const auto * value = field(object, name)) {
        if (!value->is_boolean()) invalid(std::string(name) + " must be a boolean", name);
        return value->get<bool>();
    }
    return fallback;
}

uint64_t unsigned_int(const json & value, const char * name) {
    if (value.is_number_unsigned()) return value.get<uint64_t>();
    if (value.is_number_integer() && value.get<int64_t>() >= 0) return value.get<uint64_t>();
    invalid(std::string(name) + " must be a nonnegative integer", name);
}

std::string message_text(const json * content, const char * name) {
    if (!content) return {};
    if (content->is_string()) return content->get<std::string>();
    if (!content->is_array()) invalid(std::string(name) + " must be text or text parts", name);
    std::string text;
    for (const auto & part : *content) {
        if (!part.is_object() || string_field(part, "type") != "text" || !field(part, "text")) {
            invalid("only text message parts are supported", name);
        }
        text += string_field(part, "text");
    }
    return text;
}

std::string trim(std::string text) {
    const auto first = text.find_first_not_of(" \t\r\n\f\v");
    if (first == std::string::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n\f\v") - first + 1);
}

bool valid_tool_name(std::string_view name) {
    return !name.empty() && name.size() <= 64 &&
           name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") ==
               std::string_view::npos;
}

ChatTools read_tools(const json & data) {
    ChatTools result;
    result.parallel = bool_field(data, "parallel_tool_calls", true);
    if (const auto * tools = field(data, "tools")) {
        if (!tools->is_array()) invalid("tools must be an array", "tools");
        std::unordered_set<std::string> names;
        for (const auto & tool : *tools) {
            if (!tool.is_object() || string_field(tool, "type") != "function" ||
                !tool.contains("function") || !tool["function"].is_object()) {
                invalid("each tool must have type function and a function definition", "tools");
            }
            const auto & function = tool["function"];
            const auto name = string_field(function, "name");
            if (!valid_tool_name(name) || !names.insert(name).second) {
                invalid("tool names must be valid and unique", "tools");
            }
            if (const auto * parameters = field(function, "parameters"); parameters && !parameters->is_object()) {
                invalid("function parameters must be a JSON Schema object", "tools");
            }
            result.definitions.push_back(tool);
        }
    }

    if (const auto * choice = field(data, "tool_choice")) {
        if (*choice == "none") {
            result.definitions.clear();
        } else if (*choice == "required") {
            result.required = true;
        } else if (choice->is_object() && string_field(*choice, "type") == "function" &&
                   choice->contains("function") && (*choice)["function"].is_object()) {
            const auto name = string_field((*choice)["function"], "name");
            const auto selected = std::find_if(result.definitions.begin(), result.definitions.end(),
                [&](const auto & tool) { return tool["function"]["name"] == name; });
            if (selected == result.definitions.end()) invalid("tool_choice names an undeclared tool", "tool_choice");
            result.definitions = json::array({*selected});
            result.required = true;
        } else if (*choice != "auto") {
            invalid("tool_choice must be none, auto, required or a named function", "tool_choice");
        }
    }
    if (result.required && !result.enabled()) invalid("tool_choice requires a declared tool", "tool_choice");
    return result;
}

ChatToolCall history_call(const json & call) {
    if (!call.is_object() || string_field(call, "type", "function") != "function" ||
        !call.contains("function") || !call["function"].is_object()) {
        invalid("assistant tool_calls must contain functions", "messages");
    }
    const auto & function = call["function"];
    ChatToolCall result{string_field(function, "name"), nlohmann::ordered_json::object()};
    if (!valid_tool_name(result.name)) invalid("invalid function name in tool_calls", "messages");
    if (const auto * args = field(function, "arguments")) {
        result.arguments = args->is_string()
            ? nlohmann::ordered_json::parse(args->get_ref<const std::string &>(), nullptr, false)
            : nlohmann::ordered_json(*args);
    }
    if (!result.arguments.is_object()) invalid("tool call arguments must be a JSON object", "messages");
    return result;
}

// Qwen4's text template writes tool results in the order of the assistant's calls.
std::vector<const json *> order_messages(const json & messages) {
    std::vector<const json *> ordered;
    ordered.reserve(messages.size());
    std::unordered_map<std::string, size_t> last_calls;
    for (size_t i = 0; i < messages.size();) {
        const auto & message = messages[i];
        if (!message.is_object()) invalid("each message must be an object", "messages");
        const auto role = string_field(message, "role");
        if (role == "assistant") {
            last_calls.clear();
            if (const auto * calls = field(message, "tool_calls"); calls && calls->is_array()) {
                for (const auto & call : *calls) {
                    if (call.is_object()) last_calls.emplace(string_field(call, "id"), last_calls.size());
                }
            }
        }
        if (role != "tool") {
            ordered.push_back(&message);
            ++i;
            continue;
        }

        const size_t start = ordered.size();
        bool all_resolved = true;
        do {
            all_resolved = all_resolved && last_calls.contains(string_field(messages[i], "tool_call_id"));
            ordered.push_back(&messages[i++]);
        } while (i < messages.size() && messages[i].is_object() && string_field(messages[i], "role") == "tool");
        if (all_resolved && ordered.size() - start > 1) {
            std::stable_sort(ordered.begin() + start, ordered.end(), [&](const json * a, const json * b) {
                return last_calls.at(string_field(*a, "tool_call_id")) < last_calls.at(string_field(*b, "tool_call_id"));
            });
        }
    }
    return ordered;
}

struct ChatMarkers {
    explicit ChatMarkers(const Tokenizer & tok)
        : start(marker(tok, "<|im_start|>")), end(marker(tok, "<|im_end|>")),
          think(marker(tok, "<think>")), end_think(marker(tok, "</think>")),
          tool(marker(tok, "<tool_call>")), end_tool(marker(tok, "</tool_call>")) {}

    int32_t start;
    int32_t end;
    int32_t think;
    int32_t end_think;
    int32_t tool;
    int32_t end_tool;

private:
    static int32_t marker(const Tokenizer & tok, const char * text) {
        const auto ids = tok.encode(text);
        if (ids.size() != 1 || tok.decode_token(ids[0]) != text) {
            throw std::runtime_error(std::string("missing Qwen4 chat token ") + text);
        }
        return ids[0];
    }
};

struct MultimodalStats {
    bool enabled = false;
    int32_t images = 0;
    int32_t videos = 0;
    int32_t frames = 0;
    int32_t vision_tokens = 0;
    double video_decode_ms = 0.0;
    double sample_ms = 0.0;
    double preprocess_ms = 0.0;
    double vision_encode_ms = 0.0;
    double embed_transfer_ms = 0.0;
};

VisionEncoder g_vision_encoder;

// Thread-safe LRU cache for encoded image embeddings so multi-turn chats with image history
// skip repeated decode + resize + 27-layer ViT encoding (~70s -> <1ms).
class VisionEmbedCache {
public:
    struct CachedEntry {
        ProcessedMedia meta;       // lightweight metadata only (patches cleared)
        std::vector<float> emb;    // [vision_tokens * D_MODEL]
        size_t bytes = 0;
    };

    VisionEmbedCache() {
        size_t mb = 128;
        if (const char * env = std::getenv("QWEN4_VISION_CACHE_MB")) {
            char * endp = nullptr;
            long v = std::strtol(env, &endp, 10);
            if (endp != env && v >= 0) mb = static_cast<size_t>(v);
        }
        max_bytes_ = mb * 1024ull * 1024ull;
    }

    static std::string make_image_key(const std::string & uri,
                                      const MediaConfig & mcfg,
                                      const std::string & mmproj_path) {
        // Skip remote HTTP(S) URLs whose content could change externally.
        if (uri.rfind("http://", 0) == 0 || uri.rfind("https://", 0) == 0) {
            return {};
        }
        // Dual 64-bit independent hashes (FNV-1a + Murmur-style mix) -> 128-bit digest
        uint64_t h1 = 14695981039346656037ull;
        uint64_t h2 = 0x9e3779b97f4a7c15ull;
        auto feed = [&](const void * data, size_t len) {
            const auto * b = static_cast<const uint8_t *>(data);
            for (size_t i = 0; i < len; ++i) {
                h1 ^= b[i];
                h1 *= 1099511628211ull;
                h2 ^= static_cast<uint64_t>(b[i]) + 0x9e3779b97f4a7c15ull + (h2 << 6) + (h2 >> 2);
                h2 *= 0xbf58476d1ce4e5b9ull;
            }
        };
        auto feed_i64 = [&](int64_t v) { feed(&v, sizeof(v)); };

        feed(uri.data(), uri.size());
        feed_i64(static_cast<int64_t>(uri.size()));
        feed_i64(mcfg.image_max_pixels);
        feed_i64(mcfg.image_min_pixels);
        feed_i64(mcfg.patch_size);
        feed_i64(mcfg.spatial_merge_size);
        feed(mmproj_path.data(), mmproj_path.size());

        // For local file paths, mix file size & mtime so on-disk edits invalidate cache.
        if (uri.rfind("data:", 0) != 0) {
            std::string fpath = uri;
            if (fpath.rfind("file://", 0) == 0) fpath = fpath.substr(7);
            std::error_code ec;
            auto sz = std::filesystem::file_size(fpath, ec);
            if (ec) return {};
            auto mt = std::filesystem::last_write_time(fpath, ec);
            if (ec) return {};
            feed_i64(static_cast<int64_t>(sz));
            feed_i64(static_cast<int64_t>(mt.time_since_epoch().count()));
        }

        char buf[64];
        std::snprintf(buf, sizeof(buf), "%016llx%016llx:%zu",
                      static_cast<unsigned long long>(h1),
                      static_cast<unsigned long long>(h2),
                      uri.size());
        return std::string(buf);
    }

    bool get(const std::string & key, ProcessedMedia & out_meta, std::vector<float> & out_emb) {
        if (key.empty() || max_bytes_ == 0) return false;
        std::lock_guard lock(mu_);
        auto it = index_.find(key);
        if (it == index_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second);
        out_meta = it->second->second.meta;
        out_emb = it->second->second.emb;
        std::fprintf(stderr, "[vision-cache] hit tokens=%d (entries=%zu/%zu, %.1f/%.0f MiB)\n",
                     out_meta.total_vision_tokens(), lru_.size(), max_entries_,
                     static_cast<double>(cur_bytes_) / (1024.0 * 1024.0),
                     static_cast<double>(max_bytes_) / (1024.0 * 1024.0));
        return true;
    }

    void put(const std::string & key, const ProcessedMedia & pm, const std::vector<float> & emb) {
        if (key.empty() || max_bytes_ == 0) return;
        const size_t emb_bytes = emb.size() * sizeof(float);
        if (emb_bytes == 0 || emb_bytes > max_bytes_) return;

        CachedEntry entry;
        entry.meta = pm;
        entry.meta.patches.clear();
        entry.meta.patches.shrink_to_fit();
        entry.emb = emb;
        entry.bytes = emb_bytes;

        std::lock_guard lock(mu_);
        auto it = index_.find(key);
        if (it != index_.end()) {
            cur_bytes_ -= it->second->second.bytes;
            lru_.erase(it->second);
            index_.erase(it);
        }
        while (!lru_.empty() && (lru_.size() >= max_entries_ || cur_bytes_ + emb_bytes > max_bytes_)) {
            cur_bytes_ -= lru_.back().second.bytes;
            index_.erase(lru_.back().first);
            lru_.pop_back();
        }
        lru_.emplace_front(key, std::move(entry));
        index_[key] = lru_.begin();
        cur_bytes_ += emb_bytes;
    }

private:
    std::mutex mu_;
    std::list<std::pair<std::string, CachedEntry>> lru_;
    std::unordered_map<std::string, std::list<std::pair<std::string, CachedEntry>>::iterator> index_;
    size_t cur_bytes_ = 0;
    size_t max_bytes_ = 128ull * 1024 * 1024;
    size_t max_entries_ = 64;
};

VisionEmbedCache g_vision_embed_cache;

bool message_has_media(const json & messages) {
    if (!messages.is_array()) return false;
    for (const auto & msg : messages) {
        if (!msg.is_object()) continue;
        const auto * c = field(msg, "content");
        if (!c || !c->is_array()) continue;
        for (const auto & part : *c) {
            if (!part.is_object()) continue;
            const auto t = string_field(part, "type");
            if (t == "image_url" || t == "image" || t == "input_image" ||
                t == "video_url" || t == "video" || t == "input_video" || t == "video_frames") {
                return true;
            }
        }
    }
    return false;
}

ChatPrompt make_prompt(const json & messages, const std::string & effort, const ChatTools & tools,
                       const Tokenizer & tok, const ChatMarkers & marker, int32_t max_ctx,
                       ServeSession * session = nullptr,
                       const MediaConfig * base_media_cfg = nullptr,
                       MultimodalStats * mm_stats = nullptr,
                       std::shared_ptr<std::vector<std::vector<float>>> * mm_embeds_out = nullptr) {
    if (!messages.is_array() || messages.empty()) invalid("messages must be a nonempty array", "messages");
    ChatPrompt prompt;
    const bool has_media = message_has_media(messages);
    int32_t mrope_cur_pos = 0;
    auto mm_embeds = has_media ? std::make_shared<std::vector<std::vector<float>>>() : nullptr;
    if (has_media) {
        if (!g_vision_encoder.is_loaded()) {
            throw HttpError(400, "multimodal input requested but no mmproj vision weights are loaded (use --mmproj or QWEN4_MMPROJ)", "vision_unavailable", "messages");
        }
        if (!session) {
            throw HttpError(503, "active session unavailable for vision encoding", "session_unavailable");
        }
        prompt.has_vision = true;
        if (mm_stats) mm_stats->enabled = true;
    }

    auto push_text_tok = [&](int32_t id) {
        prompt.tokens.push_back(id);
        if (has_media) {
            prompt.emb_overrides.push_back(nullptr);
            prompt.mrope_pos_thw.push_back(mrope_cur_pos);
            prompt.mrope_pos_thw.push_back(mrope_cur_pos);
            prompt.mrope_pos_thw.push_back(mrope_cur_pos);
            ++mrope_cur_pos;
        }
    };
    auto add_text = [&](const std::string & text) {
        const auto ids = tok.encode(text, false);
        for (int32_t id : ids) push_text_tok(id);
    };
    auto start = [&](const std::string & role) {
        push_text_tok(marker.start);
        add_text(role + "\n");
    };
    auto end = [&] {
        push_text_tok(marker.end);
        add_text("\n");
        if (prompt.tokens.size() >= static_cast<size_t>(max_ctx)) {
            throw HttpError(400, "prompt leaves no room for generation", "context_length_exceeded", "messages");
        }
        return static_cast<int32_t>(prompt.tokens.size());
    };

    auto append_visual_media = [&](const ProcessedMedia & pm, const std::vector<float> & emb_vec) {
        const int32_t llm_h = pm.grid_h / 2;
        const int32_t llm_w = pm.grid_w / 2;
        const int32_t frame_seqlen = llm_h * llm_w;
        const int32_t pad_id = pm.is_video ? VIDEO_PAD_ID : IMAGE_PAD_ID;
        auto hash_slice = [&](const float * ptr, size_t n_floats, int32_t t_idx, uint64_t & out_h1, uint64_t & out_h2) {
            uint64_t h1 = 14695981039346656037ull;
            uint64_t h2 = 0x9e3779b97f4a7c15ull;
            auto feed64 = [&](uint64_t v) {
                h1 ^= v;
                h1 *= 1099511628211ull;
                h2 ^= v + 0x9e3779b97f4a7c15ull + (h2 << 6) + (h2 >> 2);
                h2 *= 0xbf58476d1ce4e5b9ull;
            };
            feed64(static_cast<uint64_t>(pm.is_video ? 1 : 0));
            feed64(static_cast<uint64_t>(pm.grid_t));
            feed64(static_cast<uint64_t>(pm.grid_h));
            feed64(static_cast<uint64_t>(pm.grid_w));
            feed64(static_cast<uint64_t>(t_idx));
            feed64(static_cast<uint64_t>(n_floats));
            // Hash every byte of the actual float embedding vector (strict-aliasing & alignment safe).
            const auto * raw = reinterpret_cast<const uint8_t *>(ptr);
            const size_t n_bytes = n_floats * sizeof(float);
            const size_t n_words = n_bytes / sizeof(uint64_t);
            for (size_t wi = 0; wi < n_words; ++wi) {
                uint64_t w = 0;
                std::memcpy(&w, raw + wi * sizeof(uint64_t), sizeof(w));
                feed64(w);
            }
            const size_t rem = n_bytes % sizeof(uint64_t);
            if (rem) {
                uint64_t tail = 0;
                std::memcpy(&tail, raw + n_words * sizeof(uint64_t), rem);
                feed64(tail);
            }
            out_h1 = h1;
            out_h2 = h2;
        };
        for (int32_t t = 0; t < pm.grid_t; ++t) {
            if (pm.is_video) {
                char ts_buf[64];
                const double ts = (t < static_cast<int32_t>(pm.timestamps_s.size())) ? pm.timestamps_s[t] : 0.0;
                std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", ts);
                add_text(ts_buf);
            }
            push_text_tok(VISION_START_ID);
            const int32_t span_start = static_cast<int32_t>(prompt.tokens.size());
            const int32_t block_base = mrope_cur_pos;
            for (int32_t r = 0; r < llm_h; ++r) {
                for (int32_t c = 0; c < llm_w; ++c) {
                    const size_t tok_idx = static_cast<size_t>(t) * frame_seqlen + static_cast<size_t>(r) * llm_w + c;
                    prompt.tokens.push_back(pad_id);
                    prompt.emb_overrides.push_back(emb_vec.data() + tok_idx * D_MODEL);
                    prompt.mrope_pos_thw.push_back(block_base);
                    prompt.mrope_pos_thw.push_back(block_base + r);
                    prompt.mrope_pos_thw.push_back(block_base + c);
                }
            }
            const int32_t span_end = static_cast<int32_t>(prompt.tokens.size());
            VisionSpan span;
            span.start = span_start;
            span.end = span_end;
            span.grid_t = pm.grid_t;
            span.grid_h = pm.grid_h;
            span.grid_w = pm.grid_w;
            span.is_video = pm.is_video;
            const size_t frame_floats = static_cast<size_t>(frame_seqlen) * D_MODEL;
            const size_t frame_offset = static_cast<size_t>(t) * frame_floats;
            if (frame_floats == 0 || frame_offset + frame_floats > emb_vec.size()) {
                throw HttpError(500, "vision embedding buffer size mismatch", "vision_encode_error");
            }
            hash_slice(emb_vec.data() + frame_offset, frame_floats, t, span.hash1, span.hash2);
            prompt.vision_spans.push_back(span);
            mrope_cur_pos = block_base + std::max(llm_h, llm_w);
            push_text_tok(VISION_END_ID);
        }
    };

    // Chat and function calls from tokenizer.chat_template in the Qwen4 GGUF. Encode
    // message body as ordinary text and insert the control tokens separately.
    push_text_tok(marker.start);
    add_text("system\nReasoning effort is set to " + effort + "." + tools.instructions());
    int32_t system_end = end();
    int32_t previous_message_end = 0;
    int32_t message_end = 0;
    int32_t first_long_tool_end = 0;
    std::array<int32_t, 2> recent_long_tool_ends{};
    bool leading_system = true;
    std::unordered_set<std::string> call_ids;
    for (const auto * entry : order_messages(messages)) {
        const size_t message_start = prompt.tokens.size();
        const auto & message = *entry;
        auto role = string_field(message, "role");
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            invalid("message role must be system, developer, user, assistant or tool", "messages");
        }
        const auto * calls = field(message, "tool_calls");
        if (calls && (!calls->is_array() || role != "assistant")) invalid("tool_calls belong to assistant messages", "messages");
        if (role == "tool" && !call_ids.contains(string_field(message, "tool_call_id"))) {
            invalid("tool_call_id must refer to an earlier assistant call", "messages");
        }
        const auto * content = field(message, "content");
        if (!content && role != "assistant") invalid("message content is required", "messages");
        if (role == "assistant") {
            start(role);
            push_text_tok(marker.think);
            const auto * reasoning = field(message, "reasoning_content");
            if (!reasoning) reasoning = field(message, "reasoning");
            add_text(trim(message_text(reasoning, "reasoning_content")));
            push_text_tok(marker.end_think);
            add_text(trim(message_text(content, "content")));
            if (calls) {
                for (const auto & call : *calls) {
                    const auto function = history_call(call);
                    const auto id = string_field(call, "id");
                    if (id.empty() || !call_ids.insert(id).second) {
                        invalid("assistant tool call ids must be nonempty and unique", "messages");
                    }
                    push_text_tok(marker.tool);
                    add_text(qwen_tool_body(function));
                    push_text_tok(marker.end_tool);
                }
            }
        } else {
            push_text_tok(marker.start);
            add_text(role + "\n");
            if (has_media && content && content->is_array()) {
                MediaConfig base_cfg = base_media_cfg ? *base_media_cfg : MediaConfig{};
                int64_t vram_max_frame_pixels = 0;
                if (session && g_vision_encoder.is_loaded()) {
                    const size_t scratch_b = session->vision_scratch_bytes();
                    const int32_t max_p = g_vision_encoder.max_frame_patches(scratch_b);
                    if (max_p > 0) {
                        const int64_t ps = g_vision_encoder.config().patch_size;
                        vram_max_frame_pixels = static_cast<int64_t>(max_p) * ps * ps;
                    }
                }
                for (const auto & part : *content) {
                    if (!part.is_object()) invalid("each content part must be an object", "content");
                    const auto ptype = string_field(part, "type");
                    if (ptype == "text" || ptype == "input_text") {
                        add_text(string_field(part, "text"));
                    } else if (ptype == "image_url" || ptype == "image" || ptype == "input_image") {
                        std::string uri;
                        MediaConfig mcfg = base_cfg;
                        if (const auto * iu = field(part, "image_url")) {
                            if (iu->is_string()) uri = iu->get<std::string>();
                            else if (iu->is_object()) {
                                uri = string_field(*iu, "url");
                                if (const auto * mp = field(*iu, "max_pixels"); mp && mp->is_number())
                                    mcfg.image_max_pixels = mp->get<int64_t>();
                            }
                        }
                        if (uri.empty()) uri = string_field(part, "image");
                        if (uri.empty()) uri = string_field(part, "url");
                        if (uri.empty()) uri = string_field(part, "path");
                        if (uri.empty()) invalid("image part missing url/path", "content");
                        if (const auto * mp = field(part, "max_pixels"); mp && mp->is_number())
                            mcfg.image_max_pixels = mp->get<int64_t>();
                        if (vram_max_frame_pixels > 0 && mcfg.image_max_pixels > vram_max_frame_pixels) {
                            mcfg.image_max_pixels = vram_max_frame_pixels;
                        }
                        ProcessedMedia pm;
                        std::vector<float> emb;
                        VisionEncodeStats vstats;
                        const std::string cache_key = VisionEmbedCache::make_image_key(
                            uri, mcfg, g_vision_encoder.path());
                        if (!g_vision_embed_cache.get(cache_key, pm, emb)) {
                            std::string merr;
                            if (!process_image_input(uri, mcfg, pm, merr)) {
                                throw HttpError(400, "image preprocessing failed: " + merr, "invalid_media", "content");
                            }
                            if (!session->encode_vision(g_vision_encoder, pm, emb, vstats, merr)) {
                                throw HttpError(500, "vision encoding failed: " + merr, "vision_encode_error");
                            }
                            g_vision_embed_cache.put(cache_key, pm, emb);
                        }
                        mm_embeds->push_back(std::move(emb));
                        append_visual_media(pm, mm_embeds->back());
                        if (mm_stats) {
                            mm_stats->images += 1;
                            mm_stats->frames += pm.sampled_frames;
                            mm_stats->vision_tokens += pm.total_vision_tokens();
                            mm_stats->video_decode_ms += pm.decode_ms;
                            mm_stats->preprocess_ms += pm.preprocess_ms;
                            mm_stats->vision_encode_ms += vstats.encode_ms;
                            mm_stats->embed_transfer_ms += vstats.h2d_ms + vstats.d2h_ms;
                        }
                    } else if (ptype == "video_url" || ptype == "video" || ptype == "input_video" || ptype == "video_frames") {
                        MediaConfig mcfg = base_cfg;
                        if (const auto * f = field(part, "fps"); f && f->is_number()) mcfg.video_fps = f->get<double>();
                        if (const auto * mf = field(part, "max_frames"); mf && mf->is_number()) mcfg.video_max_frames = mf->get<int32_t>();
                        if (const auto * mp = field(part, "max_pixels"); mp && mp->is_number()) mcfg.video_max_pixels = mp->get<int64_t>();
                        if (const auto * tp = field(part, "total_pixels"); tp && tp->is_number()) mcfg.video_total_pixels = tp->get<int64_t>();
                        if (const auto * vt = field(part, "max_vision_tokens"); vt && vt->is_number())
                            mcfg.video_total_pixels = vt->get<int64_t>() * 1024ll;

                        ProcessedMedia pm;
                        std::string merr;
                        bool ok = false;
                        const json * frames_arr = nullptr;
                        if (const auto * fa = field(part, "frames"); fa && fa->is_array()) frames_arr = fa;
                        else if (const auto * va = field(part, "video"); va && va->is_array()) frames_arr = va;
                        else if (const auto * vu = field(part, "video_url"); vu && vu->is_object()) {
                            if (const auto * f = field(*vu, "fps"); f && f->is_number()) mcfg.video_fps = f->get<double>();
                            if (const auto * mf = field(*vu, "max_frames"); mf && mf->is_number()) mcfg.video_max_frames = mf->get<int32_t>();
                            if (const auto * mp = field(*vu, "max_pixels"); mp && mp->is_number()) mcfg.video_max_pixels = mp->get<int64_t>();
                            if (const auto * tp = field(*vu, "total_pixels"); tp && tp->is_number()) mcfg.video_total_pixels = tp->get<int64_t>();
                            if (const auto * fa = field(*vu, "frames"); fa && fa->is_array()) frames_arr = fa;
                        }
                        if (vram_max_frame_pixels > 0 && mcfg.video_max_pixels > vram_max_frame_pixels) {
                            mcfg.video_max_pixels = vram_max_frame_pixels;
                        }
                        if (frames_arr) {
                            std::vector<std::string> uris;
                            for (const auto & item : *frames_arr) {
                                if (item.is_string()) uris.push_back(item.get<std::string>());
                                else if (item.is_object()) {
                                    std::string u = string_field(item, "url");
                                    if (u.empty()) u = string_field(item, "image");
                                    if (!u.empty()) uris.push_back(u);
                                }
                            }
                            ok = process_video_frames_input(uris, mcfg.video_fps, mcfg, pm, merr);
                        } else {
                            std::string uri;
                            if (const auto * vu = field(part, "video_url")) {
                                if (vu->is_string()) uri = vu->get<std::string>();
                                else if (vu->is_object()) uri = string_field(*vu, "url");
                            }
                            if (uri.empty()) uri = string_field(part, "video");
                            if (uri.empty()) uri = string_field(part, "url");
                            if (uri.empty()) uri = string_field(part, "path");
                            if (uri.empty()) invalid("video part missing url/path/frames", "content");
                            ok = process_video_input(uri, mcfg, pm, merr);
                        }
                        if (!ok) {
                            throw HttpError(400, "video preprocessing failed: " + merr, "invalid_media", "content");
                        }
                        std::vector<float> emb;
                        VisionEncodeStats vstats;
                        if (!session->encode_vision(g_vision_encoder, pm, emb, vstats, merr)) {
                            throw HttpError(500, "video vision encoding failed: " + merr, "vision_encode_error");
                        }
                        mm_embeds->push_back(std::move(emb));
                        append_visual_media(pm, mm_embeds->back());
                        if (mm_stats) {
                            mm_stats->videos += 1;
                            mm_stats->frames += pm.sampled_frames;
                            mm_stats->vision_tokens += pm.total_vision_tokens();
                            mm_stats->video_decode_ms += pm.decode_ms;
                            mm_stats->sample_ms += pm.sample_ms;
                            mm_stats->preprocess_ms += pm.preprocess_ms;
                            mm_stats->vision_encode_ms += vstats.encode_ms;
                            mm_stats->embed_transfer_ms += vstats.h2d_ms + vstats.d2h_ms;
                        }
                    } else {
                        invalid("unsupported content part type: " + ptype, "content");
                    }
                }
                if (role == "tool") add_text("\n");
            } else {
                add_text(message_text(content, "content") + (role == "tool" ? "\n" : ""));
            }
        }
        previous_message_end = message_end;
        message_end = end();
        if (role == "tool" && prompt.tokens.size() - message_start >= 4096) {
            if (!first_long_tool_end) first_long_tool_end = message_end;
            recent_long_tool_ends[0] = recent_long_tool_ends[1];
            recent_long_tool_ends[1] = message_end;
        }
        leading_system = leading_system && role == "system";
        if (leading_system) system_end = message_end;
    }
    start("assistant");
    push_text_tok(marker.think);
    if (effort == "off") {
        push_text_tok(marker.end_think);
        // Required tool calls in a non-thinking turn continue inside the native call tag.
        // if (tools.required) push_text_tok(marker.tool);
    }
    // Keep the first large tool result when an agent rewinds to its initial investigation,
    // plus the two most recent results. Each distinct checkpoint owns a recurrent state.
    prompt.checkpoints = {system_end, first_long_tool_end, recent_long_tool_ends[0], recent_long_tool_ends[1],
                          previous_message_end, message_end, static_cast<int32_t>(prompt.tokens.size())};
    std::erase(prompt.checkpoints, 0);
    std::sort(prompt.checkpoints.begin(), prompt.checkpoints.end());
    prompt.checkpoints.erase(std::unique(prompt.checkpoints.begin(), prompt.checkpoints.end()),
                             prompt.checkpoints.end());
    if (has_media) {
        prompt.mrope_delta = mrope_cur_pos - static_cast<int32_t>(prompt.tokens.size());
        if (mm_embeds_out) *mm_embeds_out = std::move(mm_embeds);
    }
    return prompt;
}



struct ChatRequest {
    ChatPrompt prompt;
    GenerateOptions generate;
    std::vector<std::string> stops;
    ChatTools tools;
    bool stream = false;
    bool include_usage = false;
    bool thinking = false;
    bool output_budget_is_default = false;  // true when the client omitted max_tokens/max_completion_tokens
    double parse_ms = 0.0;
    double tokenize_ms = 0.0;
    MultimodalStats mm_stats;
    std::shared_ptr<std::vector<std::vector<float>>> mm_embeds;
};

ChatRequest parse_chat_data(const json & data, const std::string & model_id, int32_t max_ctx,
                            const Tokenizer & tok, const ChatMarkers & marker,
                            ServeSession * session = nullptr) {
    const auto t_parse0 = std::chrono::steady_clock::now();
    if (!data.is_object()) invalid("request body must be a JSON object");
    if (string_field(data, "model", model_id) != model_id) {
        throw HttpError(404, "requested model is unavailable", "model_not_found", "model");
    }
    if (const auto * n = field(data, "n"); n && unsigned_int(*n, "n") != 1) {
        invalid("n must be 1", "n");
    }
    if (const auto * format = field(data, "response_format");
        format && (!format->is_object() || string_field(*format, "type") != "text")) {
        invalid("response_format must have type text", "response_format");
    }
    if (bool_field(data, "logprobs", false) || field(data, "top_logprobs")) {
        invalid("token log probabilities are unavailable", "logprobs");
    }
    const auto * messages = field(data, "messages");
    if (!messages) invalid("messages is required", "messages");

    std::string effort = string_field(data, "reasoning_effort");
    if (const auto * enabled = field(data, "enable_thinking")) {
        if (!enabled->is_boolean()) invalid("enable_thinking must be a boolean", "enable_thinking");
        const bool thinking = enabled->get<bool>();
        if (effort.empty()) effort = thinking ? "high" : "off";
        else if (thinking == (effort == "off")) invalid("thinking settings conflict", "reasoning_effort");
    }
    if (effort.empty()) effort = "off";
    if (effort != "off" && effort != "low" && effort != "high" && effort != "xhigh") {
        invalid("reasoning_effort must be off, low, high or xhigh", "reasoning_effort");
    }

    ChatRequest req;
    req.tools = read_tools(data);
    req.thinking = effort != "off";
    req.stream = bool_field(data, "stream", false);
    if (const auto * options = field(data, "stream_options")) {
        if (!options->is_object()) invalid("stream_options must be an object", "stream_options");
        req.include_usage = bool_field(*options, "include_usage", false);
    }
    req.generate.temperature = 0.0;
    if (const auto * v = field(data, "temperature")) {
        if (!v->is_number()) invalid("temperature must be a number", "temperature");
        const double t = v->get<double>();
        if (!std::isfinite(t) || t < 0.0 || t > 2.0) invalid("temperature must be between 0 and 2", "temperature");
        req.generate.temperature = t;
    }
    if (const auto * v = field(data, "top_p")) {
        if (!v->is_number()) invalid("top_p must be a number", "top_p");
        const double p = v->get<double>();
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0) invalid("top_p must be in (0, 1]", "top_p");
        req.generate.top_p = p;
    }
    if (const auto * v = field(data, "presence_penalty")) {
        if (!v->is_number()) invalid("presence_penalty must be a number", "presence_penalty");
        const double pp = v->get<double>();
        if (!std::isfinite(pp) || pp < -2.0 || pp > 2.0) invalid("presence_penalty must be between -2 and 2", "presence_penalty");
        req.generate.presence_penalty = pp;
    }
    if (const auto * v = field(data, "frequency_penalty")) {
        if (!v->is_number()) invalid("frequency_penalty must be a number", "frequency_penalty");
        const double fp = v->get<double>();
        if (!std::isfinite(fp) || fp < -2.0 || fp > 2.0) invalid("frequency_penalty must be between -2 and 2", "frequency_penalty");
        req.generate.frequency_penalty = fp;
    }
    if (const auto * v = field(data, "seed")) {
        if (!v->is_number_integer()) invalid("seed must be an integer", "seed");
        req.generate.seed = static_cast<uint64_t>(v->get<int64_t>());
    }
    req.generate.cache_prompt = bool_field(data, "cache_prompt", true);

    if (const auto * stop = field(data, "stop")) {
        if (stop->is_string()) {
            req.stops.push_back(stop->get<std::string>());
        } else if (stop->is_array() && stop->size() <= 4) {
            for (const auto & seq : *stop) {
                if (!seq.is_string()) invalid("each stop sequence must be a string", "stop");
                req.stops.push_back(seq.get<std::string>());
            }
        } else {
            invalid("stop must be a string or an array of up to four strings", "stop");
        }
        for (const auto & seq : req.stops) {
            if (seq.empty() || seq.size() > 4096) invalid("stop sequences must be 1 to 4096 bytes", "stop");
        }
    }

    MediaConfig mcfg;
    if (const auto * v = field(data, "mm_fps"); v && v->is_number()) mcfg.video_fps = v->get<double>();
    if (const auto * v = field(data, "video_fps"); v && v->is_number()) mcfg.video_fps = v->get<double>();
    if (const auto * v = field(data, "mm_max_frames"); v && v->is_number()) mcfg.video_max_frames = v->get<int32_t>();
    if (const auto * v = field(data, "max_frames"); v && v->is_number()) mcfg.video_max_frames = v->get<int32_t>();
    if (const auto * v = field(data, "mm_max_pixels"); v && v->is_number()) mcfg.image_max_pixels = mcfg.video_max_pixels = v->get<int64_t>();
    if (const auto * v = field(data, "mm_total_pixels"); v && v->is_number()) mcfg.video_total_pixels = v->get<int64_t>();
    if (const auto * v = field(data, "mm_max_vision_tokens"); v && v->is_number()) {
        const int64_t px = v->get<int64_t>() * 1024ll;
        mcfg.image_max_pixels = px;
        mcfg.video_total_pixels = px;
    }
    req.parse_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_parse0).count();
    const auto t_tok0 = std::chrono::steady_clock::now();
    req.prompt = make_prompt(*messages, effort, req.tools, tok, marker, max_ctx,
                             session, &mcfg, &req.mm_stats, &req.mm_embeds);
    req.tokenize_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok0).count()
                      - req.mm_stats.video_decode_ms - req.mm_stats.sample_ms
                      - req.mm_stats.preprocess_ms - req.mm_stats.vision_encode_ms;
    if (req.tokenize_ms < 0.0) req.tokenize_ms = 0.0;
    const int32_t available = max_ctx - static_cast<int32_t>(req.prompt.tokens.size());
    if (available < 1) {
        throw HttpError(400, "prompt leaves no room for generation", "context_length_exceeded", "messages");
    }
    const char * limit_name = field(data, "max_completion_tokens") ? "max_completion_tokens" : "max_tokens";
    const auto * limit = field(data, limit_name);
    // Clients that omit an output budget get a long default so long-form answers
    // are not cut off at 512 tokens. QWEN4_NO_LONG_DEFAULT=1 restores the legacy
    // 512 default. Context capping and the max_completion_tokens > max_tokens
    // field priority below stay unchanged.
    static const bool no_long_default = [] {
        const char * env = std::getenv("QWEN4_NO_LONG_DEFAULT");
        return env && std::string_view(env) == "1";
    }();
    const uint64_t default_budget = no_long_default ? 512 : 16384;
    const uint64_t count = limit ? unsigned_int(*limit, limit_name)
                                 : std::min<uint64_t>(default_budget, static_cast<uint64_t>(available));
    if (count < 1) invalid(std::string(limit_name) + " must be positive", limit_name);
    // Clients often send a fixed output budget (up to the whole context window) without
    // knowing the prompt's token count. Generate until the context is full instead of
    // rejecting the request; the completion then ends with finish_reason "length".
    if (count > static_cast<uint64_t>(available)) {
        std::fprintf(stderr, "request: %s=%llu exceeds the %d tokens left after a %zu-token prompt; capped\n",
                     limit_name, static_cast<unsigned long long>(count), available, req.prompt.tokens.size());
    }
    req.generate.max_tokens = static_cast<int32_t>(std::min<uint64_t>(count, static_cast<uint64_t>(available)));
    req.output_budget_is_default = (limit == nullptr);
    return req;
}

ChatRequest parse_request(const std::string & body, const std::string & model_id, int32_t max_ctx,
                          const Tokenizer & tok, const ChatMarkers & marker,
                          ServeSession * session = nullptr) {
    const auto data = json::parse(body, nullptr, false);
    if (!data.is_object()) invalid("request body must be a JSON object");
    return parse_chat_data(data, model_id, max_ctx, tok, marker, session);
}

// Repeated device-memory exhaustion leaves the engine wedged: every later request keeps
// failing until the process restarts. Exit once it happens twice in a row so systemd can
// bring up a clean instance instead of leaving the service permanently broken.
void watchdog_device_oom(std::string_view message) {
    if (message.find("OUT_OF_DEVICE_MEMORY") == std::string_view::npos) return;
    static std::atomic<int64_t> last_oom_ms{0};
    static std::atomic<int> streak{0};
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    if (now_ms - last_oom_ms.load() > 120000) streak = 0;
    last_oom_ms = now_ms;
    if (++streak < 2) return;
    std::fprintf(stderr, "[DEVICE-OOM] device memory exhausted twice in a row; restarting in 5 s for a clean state\n");
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        std::_Exit(75);
    }).detach();
}

// Keep an incomplete UTF-8 character buffered until the next token.
size_t complete_utf8_prefix(const std::string & bytes, size_t count) {    if (count == 0) return 0;
    size_t lead = count - 1;
    while (lead > 0 && (static_cast<unsigned char>(bytes[lead]) & 0xC0u) == 0x80u) --lead;
    const auto byte = static_cast<unsigned char>(bytes[lead]);
    size_t width = 1;
    if (byte >= 0xC2 && byte < 0xE0) width = 2;
    else if (byte >= 0xE0 && byte < 0xF0) width = 3;
    else if (byte >= 0xF0 && byte <= 0xF4) width = 4;
    return count - lead < width ? lead : count;
}

class ChatOutput {
public:
    using Send = std::function<bool(const std::string &, bool)>;
    using SendCall = std::function<bool(const json &, size_t)>;

    ChatOutput(const Tokenizer & tok, const ChatMarkers & marker, const ChatRequest & req,
               std::string id, Send send = {}, SendCall send_call = {})
        : tok_(tok), marker_(marker), stops_(req.stops), tools_(req.tools), id_(std::move(id)),
          send_(std::move(send)), send_call_(std::move(send_call)), thinking_(req.thinking),
          in_tool_(false) {}

    bool token(int32_t id) {
        if (id == marker_.start || id == marker_.end) return false;
        if (in_tool_) {
            if (id == marker_.end_tool) {
                in_tool_ = false;
                add_tool_call();
                return connected && tools_.parallel;
            }
            tool_body_ += tok_.decode_token(id);
            return connected;
        }
        if (id == marker_.think || id == marker_.end_think) {
            flush(pending_.size());
            thinking_ = id == marker_.think;
            return connected;
        }
        if (!thinking_ && tools_.enabled() && id == marker_.tool) {
            flush(pending_.size());
            in_tool_ = true;
            return connected;
        }
        pending_ += tok_.decode_token(id);
        size_t stop_at = std::string::npos;
        size_t retain = 0;
        for (const auto & stop : stops_) {
            stop_at = std::min(stop_at, pending_.find(stop));
            const std::string_view view(pending_);
            const std::string_view sequence(stop);
            for (size_t len = std::min(view.size(), sequence.size() - 1); len > retain; --len) {
                if (view.ends_with(sequence.substr(0, len))) {
                    retain = len;
                    break;
                }
            }
        }
        if (stop_at != std::string::npos) {
            flush(stop_at);
            pending_.clear();
            return false;
        }
        flush(complete_utf8_prefix(pending_, pending_.size() - retain));
        return connected;
    }

    bool finish(FinishReason reason) {
        // Qwen4 occasionally stops right after the tool body at EOS without emitting
        // </tool_call>, and older turns could still be open here. Close whatever we have
        // instead of failing the whole request.
        if (in_tool_ && reason != FinishReason::cancelled) {
            in_tool_ = false;
            const auto body = trim(tool_body_);
            if (!body.empty()) {
                bool ok = try_add_tool_call(body);
                if (!ok) ok = try_add_tool_call(body + "\n</function>\n</tool_call>");
                if (!ok) {
                    if (const char * dbg = std::getenv("QWEN4_DEBUG_TOOL"); dbg && *dbg != '0') {
                        std::fprintf(stderr, "[TOOL-DEBUG] unparsable tool body (%zu bytes): %.400s\n", body.size(), body.c_str());
                    }
                    if (tools_.required) throw std::runtime_error("the model produced a malformed tool call");
                    // Auto mode: keep the raw body as visible text instead of a hard failure.
                    content += body;
                    if (send_) connected = send_(body, false);
                }
                tool_body_.clear();
            }
        }
        flush(pending_.size());
        size_t removed_start = std::string::npos;
        if (reason != FinishReason::cancelled && tools_.enabled() && tool_calls.empty()) {
            salvage_text_tool_call(&removed_start);
        }
        if (reason == FinishReason::stop && tools_.required && tool_calls.empty()) {
            throw std::runtime_error("the model ended without the expected tool call");
        }
        if (!tool_calls.empty() && !content.empty()) {
            // Drop a visible copy of the arguments the model also printed as text.
            const auto strip_ws = [](std::string_view s) {
                std::string out;
                for (char c : s) if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
                return out;
            };
            const auto visible = strip_ws(trim(content));
            for (const auto & call : tool_calls) {
                if (visible == strip_ws(call["function"]["arguments"].get<std::string>())) {
                    content.clear();
                    if (removed_start == std::string::npos) removed_start = 0;
                    break;
                }
            }
        }
        // Release text we held back while it might still turn out to be a tool call.
        if (!held_.empty()) {
            const bool already_dropped = removed_start != std::string::npos && removed_start >= hold_offset_ &&
                                         hold_offset_ != std::string::npos;
            if (!already_dropped && send_ && connected) connected = send_(held_, false);
            held_.clear();
        }
        holding_ = false;
        hold_offset_ = std::string::npos;
        if (const char * dbg = std::getenv("QWEN4_DEBUG_TOOL");
            dbg && *dbg != '0' && tools_.enabled() && !tools_.required && tool_calls.empty()) {
            std::fprintf(stderr, "[TOOL-DEBUG] finished without a tool call (content %zu bytes): %.200s\n",
                         content.size(), content.c_str());
        }
        return connected;
    }

    std::string content;
    std::string reasoning;
    json tool_calls = json::array();
    bool connected = true;

private:
    const Tokenizer & tok_;
    const ChatMarkers & marker_;
    const std::vector<std::string> & stops_;
    const ChatTools & tools_;
    std::string id_;
    Send send_;
    SendCall send_call_;
    std::string pending_;
    std::string tool_body_;
    std::string held_;                       // streamed text that may still be a tool call
    size_t hold_offset_ = std::string::npos; // content offset where holding started
    bool holding_ = false;
    bool thinking_;
    bool in_tool_ = false;

    void add_tool_call() {
        if (!try_add_tool_call(tool_body_)) throw std::runtime_error("the model produced a malformed tool call");
        tool_body_.clear();
    }

    bool try_add_tool_call(std::string_view body) {
        const auto call = tools_.parse(body);
        if (!call) return false;
        const size_t index = tool_calls.size();
        tool_calls.push_back({
            {"id", "call_" + id_ + "_" + std::to_string(index)}, {"type", "function"},
            {"function", {{"name", call->name}, {"arguments", serialize(call->arguments)}}}
        });
        if (send_call_) connected = send_call_(tool_calls.back(), index);
        return true;
    }

    // The model sometimes prints the call as plain text (bare JSON or a ```json fence)
    // instead of wrapping it in <tool_call>. Recover those turns so agents still see a
    // tool call, and drop the duplicated JSON from the visible answer when possible.
    bool salvage_text_tool_call(size_t * removed_start = nullptr) {
        if (content.empty()) return false;
        const auto npos = std::string::npos;
        const size_t fence = content.find("```");
        if (fence != npos) {
            size_t body = content.find('\n', fence);
            if (body != npos) {
                ++body;
                while (body < content.size() && (content[body] == ' ' || content[body] == '\t')) ++body;
                const size_t close = content.find("```", body);
                if (close != npos) {
                    std::string cand = content.substr(body, close - body);
                    if (try_parse_text_call(cand)) {
                        if (removed_start) *removed_start = fence;
                        content.erase(fence, close + 3 - fence);
                        content = trim(content);
                        return true;
                    }
                }
            }
        }
        // Last-resort scan: try brace-delimited objects from the end of the text.
        int attempts = 0;
        for (size_t start = content.rfind('{'); start != npos && attempts < 24;
             start = start == 0 ? npos : content.rfind('{', start - 1)) {
            for (size_t end = content.rfind('}'); end != npos && end > start && attempts < 24;
                 end = end == 0 ? npos : content.rfind('}', end - 1)) {
                ++attempts;
                std::string cand = content.substr(start, end - start + 1);
                if (try_parse_text_call(cand)) {
                    if (removed_start) *removed_start = start;
                    content.erase(start, end - start + 1);
                    content = trim(content);
                    return true;
                }
            }
            if (start == 0) break;
        }
        return false;
    }

    bool try_parse_text_call(std::string_view text) {
        if (try_add_tool_call(text)) return true;
        // A single declared function may be given as bare arguments.
        if (tools_.definitions.size() != 1) return false;
        const auto args = json::parse(trim(std::string(text)), nullptr, false);
        if (!args.is_object()) return false;
        const auto & fn = tools_.definitions[0]["function"];
        if (!fn.is_object() || !fn.contains("name")) return false;
        if (fn.contains("parameters") && fn["parameters"].is_object()) {
            const auto & p = fn["parameters"];
            if (p.contains("properties") && p["properties"].is_object()) {
                for (auto it = args.begin(); it != args.end(); ++it) {
                    if (!p["properties"].contains(it.key())) return false;
                }
            }
        }
        const size_t index = tool_calls.size();
        tool_calls.push_back({
            {"id", "call_" + id_ + "_" + std::to_string(index)}, {"type", "function"},
            {"function", {{"name", fn["name"]}, {"arguments", serialize(args)}}}
        });
        if (send_call_) connected = send_call_(tool_calls.back(), index);
        return true;
    }

    void flush(size_t size) {
        if (size == 0 || !connected) return;
        const auto part = pending_.substr(0, size);
        if (thinking_) reasoning += part;
        else content += part;
        if (send_) {
            if (!thinking_ && tools_.enabled() && !holding_ &&
                (part.front() == '{' || part.starts_with("```"))) {
                // Could be a tool call printed as text; hold it until finish decides.
                holding_ = true;
                hold_offset_ = content.size() - part.size();
            }
            if (holding_ && !thinking_) held_ += part;
            else connected = send_(part, thinking_);
        }
        pending_.erase(0, size);
    }
};

json usage(const GenerateResult & result) {
    return {
        {"prompt_tokens", result.prompt_tokens}, {"completion_tokens", result.completion_tokens},
        {"total_tokens", result.prompt_tokens + result.completion_tokens},
        {"prompt_tokens_details", {{"cached_tokens", result.cached_tokens}}}
    };
}

const char * finish_reason(const GenerateResult & result, const ChatOutput & output) {
    if (!output.tool_calls.empty()) return "tool_calls";
    return result.finish == FinishReason::length ? "length" : "stop";
}

// Best-effort per-request usage log: one JSON line per completed request, written to
// $HOME/logs/qwen4-usage-YYYYMM.jsonl. Never records prompt or completion text.
// All failures are swallowed so logging can never break an inference request.
std::mutex usage_log_mutex;
std::deque<json> recent_requests;

void log_usage(const std::string & model, bool streamed, bool thinking,
               const GenerateResult & result, const std::string & finish,
               double elapsed_ms, const InferenceSpeed & speed) {
    try {
        const char * home = std::getenv("HOME");
        if (!home || !*home) return;
        std::time_t now = std::time(nullptr);
        std::tm utc{};
        gmtime_r(&now, &utc);
        char ts[32], month[16];
        std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%SZ", &utc);
        std::strftime(month, sizeof(month), "%Y%m", &utc);
        const std::string path = std::string(home) + "/logs/qwen4-usage-" + month + ".jsonl";
        const auto & last = speed.averages.front();
        json entry = {
            {"ts", ts},
            {"model", model},
            {"stream", streamed},
            {"thinking", thinking},
            {"finish", finish},
            {"prompt_tokens", result.prompt_tokens},
            {"cached_tokens", result.cached_tokens},
            {"completion_tokens", result.completion_tokens},
            {"elapsed_ms", elapsed_ms},
            {"prefill_tps", last.prefill ? json(*last.prefill) : json(nullptr)},
            {"decode_tps", last.decode ? json(*last.decode) : json(nullptr)}
        };
        std::lock_guard<std::mutex> lock(usage_log_mutex);
        recent_requests.push_front(entry);
        if (recent_requests.size() > 10) recent_requests.pop_back();
        std::ofstream out(path, std::ios::app);
        if (out) out << entry.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
    } catch (...) {
    }
}

json recent_requests_snapshot() {
    std::lock_guard<std::mutex> lock(usage_log_mutex);
    json arr = json::array();
    for (const auto & item : recent_requests) arr.push_back(item);
    return arr;
}

constexpr size_t MAX_REQUEST_TRACES = 30;

std::unique_ptr<RequestStore> g_request_store;
ResourceMonitor * g_resources_ptr = nullptr;
constexpr size_t MAX_TRACE_TEXT_BYTES = 262144; // 256 KiB cap per pane

struct RequestTrace {
    std::string id;
    std::string path;
    std::string state = "generating"; // queued, generating, completed, cancelled, error
    std::string model_name;
    std::string response_format = "text";
    std::string finish;
    bool stream = false;
    bool thinking = false;
    int64_t started_at = 0;
    double started_mono_s = 0.0;
    std::optional<double> wallclock_s;
    std::optional<double> queue_s;
    std::optional<double> first_token_s;
    std::optional<double> elapsed_ms;
    std::optional<double> prefill_tps;
    std::optional<double> decode_tps;
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t completion_tokens = 0;
    std::string input;
    bool input_truncated = false;
    std::string output;
    bool output_truncated = false;
    std::string reasoning;
    bool reasoning_truncated = false;
    std::string response;
    bool response_truncated = false;
    std::string error_message;
    std::string input_preview;
    bool has_vision = false;
    int32_t vision_tokens = 0;
    json telemetry;
};

std::mutex trace_mutex;
std::deque<RequestTrace> request_traces;

double mono_now_s() {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

void append_capped(std::string & dst, bool & truncated, std::string_view chunk) {
    if (truncated || chunk.empty()) return;
    if (dst.size() >= MAX_TRACE_TEXT_BYTES) {
        truncated = true;
        return;
    }
    const size_t avail = MAX_TRACE_TEXT_BYTES - dst.size();
    if (chunk.size() > avail) {
        dst.append(chunk.data(), avail);
        truncated = true;
    } else {
        dst.append(chunk);
    }
}

void set_capped(std::string & dst, bool & truncated, std::string_view text) {
    dst.clear();
    truncated = false;
    append_capped(dst, truncated, text);
}

void trace_create(RequestTrace trace) {
    std::lock_guard<std::mutex> lk(trace_mutex);
    request_traces.push_front(std::move(trace));
    if (request_traces.size() > MAX_REQUEST_TRACES) request_traces.pop_back();
}

template <class Fn>
void trace_update(const std::string & id, Fn && fn) {
    std::lock_guard<std::mutex> lk(trace_mutex);
    for (auto & t : request_traces) {
        if (t.id == id) {
            fn(t);
            return;
        }
    }
}

json trace_summary_json(const RequestTrace & t) {
    const bool is_active = (t.state == "queued" || t.state == "generating");
    const std::optional<double> wall = t.wallclock_s.has_value()
        ? t.wallclock_s
        : (is_active ? std::optional<double>(std::max(0.0, mono_now_s() - t.started_mono_s)) : std::nullopt);
    return {
        {"id", t.id},
        {"path", t.path},
        {"state", t.state},
        {"model_name", t.model_name},
        {"stream", t.stream},
        {"thinking", t.thinking},
        {"response_format", t.response_format},
        {"finish", t.finish},
        {"started_at", t.started_at},
        {"wallclock_s", wall ? json(*wall) : json(nullptr)},
        {"queue_s", t.queue_s ? json(*t.queue_s) : json(nullptr)},
        {"first_token_s", t.first_token_s ? json(*t.first_token_s) : json(nullptr)},
        {"elapsed_ms", t.elapsed_ms ? json(*t.elapsed_ms) : json(nullptr)},
        {"prefill_tps", t.prefill_tps ? json(*t.prefill_tps) : json(nullptr)},
        {"decode_tps", t.decode_tps ? json(*t.decode_tps) : json(nullptr)},
        {"prompt_tokens", t.prompt_tokens},
        {"cached_tokens", t.cached_tokens},
        {"completion_tokens", t.completion_tokens},
        {"has_error", !t.error_message.empty()},
        {"has_vision", t.has_vision},
        {"vision_tokens", t.vision_tokens},
        {"input_preview", t.input_preview}
    };
}

json trace_detail_json(const RequestTrace & t) {
    json j = trace_summary_json(t);
    j["input"] = t.input;
    j["input_truncated"] = t.input_truncated;
    j["output"] = t.output;
    j["output_truncated"] = t.output_truncated;
    j["reasoning"] = t.reasoning;
    j["reasoning_truncated"] = t.reasoning_truncated;
    j["response"] = t.response;
    j["response_truncated"] = t.response_truncated;
    j["error"] = t.error_message.empty() ? json(nullptr) : json({{"message", t.error_message}});
    j["telemetry"] = t.telemetry.is_object() ? t.telemetry : json(nullptr);
    return j;
}

json build_request_telemetry(const GenerateResult & result,
                             const ChatRequest & chat,
                             double queue_s,
                             std::optional<double> first_token_s,
                             double wallclock_s,
                             const ServeSession * session,
                             const json & hw_snap,
                             const json & timeseries) {
    const auto & et = result.telemetry;
    const int32_t new_tokens = std::max(0, result.prompt_tokens - result.cached_tokens);
    const double pure_pf_ms = std::max(0.0, et.prefill_ms - et.save_prefix_ms);
    const double ttft_ms = first_token_s ? (*first_token_s * 1000.0) : (et.prefill_ms + queue_s * 1000.0);

    auto opt_rate = [](double num, double ms) -> json {
        return (num > 0.0 && ms > 0.01) ? json(num / (ms / 1000.0)) : json(nullptr);
    };
    auto opt_gbps = [](uint64_t bytes, double ms) -> json {
        return (bytes > 0 && ms > 0.01) ? json((static_cast<double>(bytes) / 1e9) / (ms / 1000.0)) : json(nullptr);
    };
    auto opt_ratio = [](uint64_t a, uint64_t b) -> json {
        return b > 0 ? json(static_cast<double>(a) / static_cast<double>(b)) : json(nullptr);
    };

    json gpu_vram = json::object();
    if (session && session->gpu_memory_bytes() > 0) {
        gpu_vram["allocated_bytes"] = session->vram_mib() * uint64_t(1048576);
        gpu_vram["total_bytes"] = session->gpu_memory_bytes();
    } else {
        gpu_vram["allocated_bytes"] = nullptr;
        gpu_vram["total_bytes"] = nullptr;
    }

    const uint64_t pf_tot_exp = et.prefill_gpu_experts + et.prefill_cpu_experts;
    const double overlap_denom = std::max(et.pf_stream_ms, et.pf_cpu_moe_ms);
    json overlap_val = (overlap_denom > 0.01 && et.pf_stream_ms > 0.0 && et.pf_cpu_moe_ms > 0.0)
        ? json(std::min(et.pf_stream_ms, et.pf_cpu_moe_ms) / overlap_denom)
        : json(nullptr);

    return {
        {"telemetry_level", telemetry_level()},
        {"hw_measured", {
            {"gpu", hw_snap.contains("gpu_hw") ? hw_snap["gpu_hw"] : json(nullptr)},
            {"gpu_engines", hw_snap.contains("gpu_engines") ? hw_snap["gpu_engines"] : json(nullptr)},
            {"gpu_vram", gpu_vram},
            {"cpu", hw_snap.contains("cpu") ? hw_snap["cpu"] : json(nullptr)},
            {"memory", hw_snap.contains("memory") ? hw_snap["memory"] : json(nullptr)},
            {"pcie", hw_snap.contains("pcie") ? hw_snap["pcie"] : json(nullptr)},
        }},
        {"engine_internal", {
            {"prompt_tokens", result.prompt_tokens},
            {"cached_tokens", result.cached_tokens},
            {"new_prompt_tokens", new_tokens},
            {"completion_tokens", result.completion_tokens},
            {"output_budget_tokens", chat.generate.max_tokens},
            {"output_budget_is_default", chat.output_budget_is_default},
            {"effective_n_batch", et.effective_n_batch},
            {"effective_n_ubatch", et.effective_n_ubatch > 0 ? json(et.effective_n_ubatch) : json(nullptr)},
            {"moe_hits", et.moe_hits},
            {"moe_lookups", et.moe_lookups},
            {"moe_hit_rate", opt_ratio(et.moe_hits, et.moe_lookups)},
            {"prefill_gpu_experts", et.prefill_gpu_experts},
            {"prefill_cpu_experts", et.prefill_cpu_experts},
            {"pf_stream_experts", et.pf_stream_experts},
            {"pf_stream_bytes", et.pf_stream_bytes},
            {"pf_stream_ms", et.pf_stream_ms},
            {"pf_cpu_moe_ms", et.pf_cpu_moe_ms},
            {"head_alias_restore_ms", et.head_alias_restore_ms},
            {"kv_grow_pages", et.used_gpu ? json(et.kv_grow_pages) : json(nullptr)},
            {"kv_grow_max_pages", et.used_gpu ? json(et.kv_grow_max_pages) : json(nullptr)},
            {"kv_host_pages", et.used_gpu ? json(et.kv_host_pages) : json(nullptr)},
            {"pinned_host_bytes", et.used_gpu ? json(et.pinned_host_bytes) : json(nullptr)},
            {"h2d_bytes", et.h2d_bytes},
            {"d2h_bytes", et.d2h_bytes},
            {"h2d_ms", et.h2d_ms},
            {"d2h_ms", et.d2h_ms},
            {"mtp_drafted", et.mtp_drafted},
            {"mtp_accepted", et.mtp_accepted},
            {"mtp_accept_rate", opt_ratio(et.mtp_accepted, et.mtp_drafted)},
        }},
        {"multimodal", {
            {"enabled", chat.mm_stats.enabled},
            {"images", chat.mm_stats.images},
            {"videos", chat.mm_stats.videos},
            {"frames", chat.mm_stats.frames},
            {"vision_tokens", chat.mm_stats.vision_tokens},
            {"video_decode_ms", chat.mm_stats.enabled ? json(chat.mm_stats.video_decode_ms) : json(nullptr)},
            {"sample_ms", chat.mm_stats.enabled ? json(chat.mm_stats.sample_ms) : json(nullptr)},
            {"preprocess_ms", chat.mm_stats.enabled ? json(chat.mm_stats.preprocess_ms) : json(nullptr)},
            {"vision_encode_ms", chat.mm_stats.enabled ? json(chat.mm_stats.vision_encode_ms) : json(nullptr)},
            {"embed_transfer_ms", chat.mm_stats.enabled ? json(chat.mm_stats.embed_transfer_ms) : json(nullptr)},
            {"llm_prefill_ms", chat.mm_stats.enabled ? json(et.prefill_ms) : json(nullptr)},
        }},
        {"lifecycle_ms", {
            {"queue_ms", queue_s * 1000.0},
            {"lock_wait_ms", et.lock_wait_ms},
            {"parse_ms", chat.parse_ms},
            {"tokenize_ms", chat.tokenize_ms},
            {"cache_match_ms", et.cache_match_ms},
            {"prefill_ms", et.prefill_ms},
            {"save_prefix_ms", et.save_prefix_ms},
            {"ttft_ms", ttft_ms},
            {"decode_ms", et.decode_ms},
            {"wallclock_ms", wallclock_s * 1000.0},
        }},
        {"derived", {
            {"pure_compute_prefill_tps", opt_rate(new_tokens, pure_pf_ms)},
            {"effective_new_prefill_tps", opt_rate(new_tokens, et.prefill_ms)},
            {"e2e_prefill_tps", opt_rate(new_tokens, ttft_ms)},
            {"effective_h2d_gbps", opt_gbps(et.h2d_bytes, et.h2d_ms + et.pf_stream_ms)},
            {"effective_d2h_gbps", opt_gbps(et.d2h_bytes, et.d2h_ms)},
            {"gpu_expert_ratio", opt_ratio(et.prefill_gpu_experts, pf_tot_exp)},
            {"moe_stream_cpu_overlap", overlap_val},
        }},
        {"timeseries", timeseries.is_array() ? timeseries : json::array()},
    };
}

// Models whose display name contains any comma-separated token from
// QWEN4_NO_PERSIST_MODELS opt out of request persistence. Checked at persist
// time so it follows hot-switched models, not only the startup model.
bool model_persistence_opted_out(const std::string & model_name) {
    const char * env = std::getenv("QWEN4_NO_PERSIST_MODELS");
    if (!env || !*env) return false;
    const std::string list(env);
    size_t start = 0;
    while (start <= list.size()) {
        size_t comma = list.find(',', start);
        if (comma == std::string::npos) comma = list.size();
        const std::string token = list.substr(start, comma - start);
        const size_t b = token.find_first_not_of(" \t\r\n");
        const size_t e = token.find_last_not_of(" \t\r\n");
        if (b != std::string::npos && e != std::string::npos && e >= b) {
            if (model_name.find(token.substr(b, e - b + 1)) != std::string::npos) return true;
        }
        if (comma == list.size()) break;
        start = comma + 1;
    }
    return false;
}

void persist_trace_by_id(const std::string & id) {
    if (!g_request_store || !g_request_store->is_enabled()) return;
    json sum, det;
    {
        std::lock_guard<std::mutex> lk(trace_mutex);
        for (const auto & t : request_traces) {
            if (t.id == id) {
                if (model_persistence_opted_out(t.model_name)) return;
                sum = trace_summary_json(t);
                det = trace_detail_json(t);
                break;
            }
        }
    }
    if (sum.is_object()) g_request_store->enqueue(std::move(sum), std::move(det));
}

struct ModelCandidate {
    std::string path;
    std::string name;
    uint64_t size_bytes = 0;
};

bool contains_icase(std::string_view hay, std::string_view needle) {
    if (needle.empty()) return true;
    auto it = std::search(hay.begin(), hay.end(), needle.begin(), needle.end(),
                          [](char a, char b) {
                              return std::tolower(static_cast<unsigned char>(a)) ==
                                     std::tolower(static_cast<unsigned char>(b));
                          });
    return it != hay.end();
}

std::string canonical_path_str(const std::filesystem::path & path) {
    std::error_code ec;
    auto c = std::filesystem::weakly_canonical(path, ec);
    return ec ? path.lexically_normal().string() : c.string();
}

std::string model_display_name(const std::filesystem::path & model_file,
                               const std::filesystem::path & models_dir) {
    std::error_code ec;
    auto rel = std::filesystem::relative(model_file, models_dir, ec);
    if (!ec && !rel.empty()) {
        auto first = *rel.begin();
        if (first != "." && first != ".." && rel.has_parent_path() && model_file.parent_path() != models_dir) {
            return first.string();
        }
    }
    return model_file.stem().string();
}

uint64_t model_total_size_bytes(const std::filesystem::path & model_file) {
    std::error_code ec;
    const auto name = model_file.filename().string();
    const auto pos = name.find("-00001-of-");
    if (pos == std::string::npos) {
        const auto sz = std::filesystem::file_size(model_file, ec);
        return ec ? 0 : sz;
    }
    const std::string prefix = name.substr(0, pos + 1);
    const std::string suffix = name.substr(pos + 10);
    uint64_t total = 0;
    for (const auto & entry : std::filesystem::directory_iterator(model_file.parent_path(), ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const auto fn = entry.path().filename().string();
        if (fn.rfind(prefix, 0) == 0 && fn.size() >= prefix.size() + 9 + suffix.size() &&
            fn.find("-of-" + suffix) != std::string::npos) {
            const auto sz = std::filesystem::file_size(entry.path(), ec);
            if (!ec) total += sz;
        }
    }
    if (total == 0) {
        const auto sz = std::filesystem::file_size(model_file, ec);
        return ec ? 0 : sz;
    }
    return total;
}

bool is_compatible_model_gguf(const std::filesystem::path & file_path) {
    const auto ext = file_path.extension().string();
    if (!contains_icase(ext, ".gguf") || ext.size() != 5) return false;
    const auto fn = file_path.filename().string();
    if (contains_icase(fn, "mmproj") || fn.rfind("mtp-", 0) == 0) return false;
    const auto of_pos = fn.find("-of-");
    if (of_pos != std::string::npos && fn.find("-00001-of-") == std::string::npos) return false;
    return contains_icase(fn, "UD-IQ4_XS") || contains_icase(file_path.parent_path().filename().string(), "UD-IQ4_XS");
}

std::vector<ModelCandidate> discover_models(const std::string & models_dir_str,
                                            const std::string & current_model_path) {
    namespace fs = std::filesystem;
    std::vector<ModelCandidate> out;
    std::unordered_set<std::string> seen;
    const fs::path models_dir(models_dir_str);
    std::error_code ec;

    auto add_file = [&](const fs::path & fp) {
        const std::string canon = canonical_path_str(fp);
        if (seen.count(canon)) return;
        seen.insert(canon);
        out.push_back({canon, model_display_name(fp, models_dir), model_total_size_bytes(fp)});
    };

    if (fs::exists(models_dir, ec) && fs::is_directory(models_dir, ec)) {
        for (const auto & entry : fs::directory_iterator(models_dir, ec)) {
            if (entry.is_regular_file(ec)) {
                if (is_compatible_model_gguf(entry.path())) add_file(entry.path());
            } else if (entry.is_directory(ec)) {
                std::error_code sub_ec;
                for (const auto & sub : fs::directory_iterator(entry.path(), sub_ec)) {
                    if (sub.is_regular_file(sub_ec) && is_compatible_model_gguf(sub.path())) {
                        add_file(sub.path());
                    }
                }
            }
        }
    }

    if (!current_model_path.empty()) {
        const std::string cur_canon = canonical_path_str(current_model_path);
        if (!seen.count(cur_canon) && fs::exists(cur_canon, ec)) {
            add_file(cur_canon);
        }
    }

    std::sort(out.begin(), out.end(), [](const ModelCandidate & a, const ModelCandidate & b) {
        return a.name < b.name;
    });
    return out;
}

std::string read_active_model_override(const char * state_file) {
    if (!state_file || !*state_file) return {};
    std::ifstream in(state_file);
    if (!in) return {};
    std::string line;
    std::getline(in, line);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
        line.pop_back();
    }
    if (line.empty()) return {};
    std::error_code ec;
    if (!std::filesystem::is_regular_file(line, ec)) return {};
    return line;
}

void write_active_model_override(const char * state_file, const std::string & model_path) {
    if (!state_file || !*state_file) return;
    std::error_code ec;
    const std::filesystem::path target(state_file);
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path(), ec);
    }
    const std::filesystem::path tmp = target.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return;
        out << model_path << '\n';
    }
    std::filesystem::rename(tmp, target, ec);
}

bool is_local_direct_request(const httplib::Request & req) {
    if (req.has_header("X-Forwarded-For") || req.has_header("X-Real-IP") || req.has_header("CF-Connecting-IP")) {
        return false;
    }
    std::string ip = req.remote_addr;
    if (ip.rfind("::ffff:", 0) == 0) ip = ip.substr(7);
    if (ip == "::1" || ip == "localhost" || ip.rfind("127.", 0) == 0 ||
        ip.rfind("10.", 0) == 0 || ip.rfind("192.168.", 0) == 0) {
        return true;
    }
    if (ip.rfind("172.", 0) == 0) {
        const auto dot = ip.find('.', 4);
        if (dot != std::string::npos) {
            const int b = std::atoi(ip.substr(4, dot - 4).c_str());
            if (b >= 16 && b <= 31) return true;
        }
    }
    if (ip.rfind("100.", 0) == 0) {
        const auto dot = ip.find('.', 4);
        if (dot != std::string::npos) {
            const int b = std::atoi(ip.substr(4, dot - 4).c_str());
            if (b >= 64 && b <= 127) return true; // Tailscale CGNAT 100.64.0.0/10
        }
    }
    return false;
}

bool send_event(httplib::DataSink & sink, const std::string & data) {
    const std::string frame = "data: " + data + "\n\n";
    return sink.write(frame.data(), frame.size());
}

void stream_chat(std::shared_ptr<ServeSession> session, std::shared_ptr<const ChatMarkers> marker,
                 std::shared_ptr<std::shared_lock<std::shared_mutex>> session_lock,
                 ChatRequest req, json base, std::string trace_id, double req_start_mono,
                 httplib::Response & res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    base["object"] = "chat.completion.chunk";
    res.set_chunked_content_provider("text/event-stream", [
            session = std::move(session), marker = std::move(marker), session_lock = std::move(session_lock),
            req = std::move(req), base = std::move(base), trace_id = std::move(trace_id), req_start_mono
        ](size_t, httplib::DataSink & sink) {
        using Clock = std::chrono::steady_clock;
        auto last_event = Clock::now();
        std::string acc_content;
        bool acc_content_trunc = false;
        std::string acc_reasoning;
        bool acc_reasoning_trunc = false;
        json acc_tool_calls = json::array();
        bool first_tok_seen = false;
        std::optional<double> first_tok_s;

        auto chunk = [&](json delta, json finish = nullptr) {
            auto event = base;
            event["choices"] = json::array({{
                {"index", 0}, {"delta", std::move(delta)}, {"finish_reason", std::move(finish)}
            }});
            if (req.include_usage) event["usage"] = nullptr;
            last_event = Clock::now();
            return send_event(sink, serialize(event));
        };
        try {
            if (!chunk({{"role", "assistant"}, {"content", ""}})) return false;
            ChatOutput output(session->tokenizer(), *marker, req, base["id"].get<std::string>(),
                [&](const std::string & text, bool thinking) {
                    if (!first_tok_seen && !text.empty()) {
                        first_tok_seen = true;
                        first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                    }
                    if (thinking) append_capped(acc_reasoning, acc_reasoning_trunc, text);
                    else append_capped(acc_content, acc_content_trunc, text);
                    return chunk({{thinking ? "reasoning_content" : "content", text}});
                },
                [&](json call, size_t index) {
                    if (!first_tok_seen) {
                        first_tok_seen = true;
                        first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                    }
                    call["index"] = index;
                    if (acc_tool_calls.size() < 64) acc_tool_calls.push_back(call);
                    return chunk({{"tool_calls", json::array({std::move(call)})}});
                });
            const auto gen_start = Clock::now();
            const double queue_s = std::max(0.0, mono_now_s() - req_start_mono);
            if (g_resources_ptr) g_resources_ptr->begin_request_trace(req_start_mono);
            trace_update(trace_id, [&](RequestTrace & t) {
                t.state = "generating";
                t.queue_s = queue_s;
            });
            const auto result = session->generate(
                req.prompt, req.generate, [&](int32_t id) {
                    if (!first_tok_seen) {
                        first_tok_seen = true;
                        first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                        trace_update(trace_id, [&](RequestTrace & t) { t.first_token_s = first_tok_s; });
                    }
                    return output.token(id);
                },
                [&] {
                    if (!output.connected || !sink.is_writable()) return false;
                    if (Clock::now() - last_event >= std::chrono::seconds(15)) {
                        constexpr std::string_view keepalive = ": keep-alive\n\n";
                        last_event = Clock::now();
                        output.connected = sink.write(keepalive.data(), keepalive.size());
                    }
                    return output.connected;
                });
            const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - gen_start).count();
            const auto speed = session->inference_speed();
            const auto fin = result.finish == FinishReason::cancelled
                ? std::string("cancelled")
                : std::string(finish_reason(result, output));
            log_usage(base.value("model", std::string()), true, req.thinking, result, fin, elapsed_ms, speed);

            json resp_summary = {
                {"id", base.value("id", std::string())},
                {"object", "chat.completion"},
                {"created", base.value("created", 0)},
                {"model", base.value("model", std::string())},
                {"choices", json::array({{
                    {"index", 0},
                    {"message", {
                        {"role", "assistant"},
                        {"content", acc_content.empty() && !acc_tool_calls.empty() ? json(nullptr) : json(acc_content)}
                    }},
                    {"finish_reason", fin}
                }})},
                {"usage", usage(result)}
            };
            if (!acc_reasoning.empty()) resp_summary["choices"][0]["message"]["reasoning_content"] = acc_reasoning;
            if (!acc_tool_calls.empty()) resp_summary["choices"][0]["message"]["tool_calls"] = acc_tool_calls;

            const auto & last = speed.averages.front();
            trace_update(trace_id, [&](RequestTrace & t) {
                t.state = result.finish == FinishReason::cancelled ? "cancelled" : "completed";
                t.finish = fin;
                t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                t.first_token_s = first_tok_s;
                t.elapsed_ms = elapsed_ms;
                t.prefill_tps = last.prefill;
                t.decode_tps = last.decode;
                t.prompt_tokens = result.prompt_tokens;
                t.cached_tokens = result.cached_tokens;
                t.completion_tokens = result.completion_tokens;
                t.output = acc_content;
                t.output_truncated = acc_content_trunc;
                t.reasoning = acc_reasoning;
                t.reasoning_truncated = acc_reasoning_trunc;
                set_capped(t.response, t.response_truncated, resp_summary.dump(2, ' ', false, json::error_handler_t::replace));
                const json ts = g_resources_ptr ? g_resources_ptr->finish_request_trace() : json::array();
                const json hw = g_resources_ptr ? g_resources_ptr->snapshot() : json::object();
                t.telemetry = build_request_telemetry(result, req, queue_s, first_tok_s,
                                                      t.wallclock_s.value_or(0.0), session.get(), hw, ts);
            });
            persist_trace_by_id(trace_id);

            if (result.finish == FinishReason::cancelled || !output.finish(result.finish)) return false;
            if (!chunk(json::object(), finish_reason(result, output))) return false;
            if (req.include_usage) {
                auto event = base;
                event["choices"] = json::array();
                event["usage"] = usage(result);
                if (!send_event(sink, serialize(event))) return false;
            }
        } catch (const std::exception & e) {
            std::fprintf(stderr, "Streaming inference failed: %s\n", e.what());
            watchdog_device_oom(e.what());
            if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
            trace_update(trace_id, [&](RequestTrace & t) {
                t.state = "error";
                t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                t.error_message = e.what();
            });
            persist_trace_by_id(trace_id);
            if (!send_event(sink, serialize(error_body(HttpError(500, "inference failed", "inference_error"))))) {
                return false;
            }
        }
        if (!send_event(sink, "[DONE]")) return false;
        sink.done();
        return true;
    });
}


// ============================================================================
// OpenAI Responses API (/v1/responses, previous_response_id, and WebSocket)
// ============================================================================

struct ResponseRecord {
    std::string id;
    int64_t created_at = 0;
    std::string model;
    std::string instructions;
    json tools = json::array();
    json tool_choice = nullptr;
    std::string reasoning_effort = "off";
    bool parallel_tool_calls = true;
    json messages = json::array();       // full Chat conversation history including this response
    json response_json = json::object(); // canonical Response object returned by GET /v1/responses/<id>
    size_t approx_bytes = 0;
};

class ResponseStore {
public:
    explicit ResponseStore(size_t max_entries = 256, size_t max_bytes = 128ull * 1024 * 1024)
        : max_entries_(max_entries), max_bytes_(max_bytes) {
        if (const char * env = std::getenv("QWEN4_RESPONSE_CACHE_MB")) {
            char * endp = nullptr;
            const long mb = std::strtol(env, &endp, 10);
            if (endp != env && mb >= 0) max_bytes_ = static_cast<size_t>(mb) * 1024ull * 1024ull;
        }
    }

    void put(ResponseRecord rec) {
        if (max_entries_ == 0 || max_bytes_ == 0) return;
        rec.approx_bytes = serialize(rec.messages).size() + serialize(rec.response_json).size() +
                           serialize(rec.tools).size() + rec.instructions.size() + 256;
        if (rec.approx_bytes > max_bytes_) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(rec.id);
        if (it != index_.end()) {
            cur_bytes_ = cur_bytes_ > it->second->approx_bytes ? cur_bytes_ - it->second->approx_bytes : 0;
            order_.erase(it->second);
            index_.erase(it);
        }
        cur_bytes_ += rec.approx_bytes;
        order_.push_front(std::move(rec));
        index_[order_.front().id] = order_.begin();
        while (order_.size() > max_entries_ || cur_bytes_ > max_bytes_) {
            cur_bytes_ = cur_bytes_ > order_.back().approx_bytes ? cur_bytes_ - order_.back().approx_bytes : 0;
            index_.erase(order_.back().id);
            order_.pop_back();
        }
    }

    std::optional<ResponseRecord> get(const std::string & id) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(id);
        if (it == index_.end()) return std::nullopt;
        return *(it->second);
    }

    bool erase(const std::string & id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(id);
        if (it == index_.end()) return false;
        cur_bytes_ = cur_bytes_ > it->second->approx_bytes ? cur_bytes_ - it->second->approx_bytes : 0;
        order_.erase(it->second);
        index_.erase(it);
        return true;
    }

private:
    size_t max_entries_;
    size_t max_bytes_;
    size_t cur_bytes_ = 0;
    mutable std::mutex mu_;
    std::list<ResponseRecord> order_;
    std::unordered_map<std::string, std::list<ResponseRecord>::iterator> index_;
};

std::string map_responses_reasoning_effort(const std::string & e) {
    if (e.empty() || e == "none" || e == "off") return "off";
    if (e == "minimal" || e == "low") return "low";
    if (e == "medium" || e == "high") return "high";
    if (e == "xhigh" || e == "max") return "xhigh";
    invalid("reasoning.effort must be none, minimal, low, medium, high or xhigh", "reasoning.effort");
}

json normalize_responses_tools(const json & tools_in) {
    if (!tools_in.is_array()) invalid("tools must be an array", "tools");
    json out = json::array();
    for (const auto & tool : tools_in) {
        if (!tool.is_object()) invalid("each tool must be an object", "tools");
        const auto t = string_field(tool, "type");
        if (t != "function") invalid("only function tools are supported", "tools");
        if (tool.contains("function") && tool["function"].is_object()) {
            out.push_back(tool);
        } else {
            json fn = {{"name", string_field(tool, "name")}};
            if (const auto * d = field(tool, "description"); d && d->is_string()) fn["description"] = *d;
            if (const auto * p = field(tool, "parameters"); p && p->is_object()) fn["parameters"] = *p;
            else fn["parameters"] = {{"type", "object"}, {"properties", json::object()}};
            if (const auto * st = field(tool, "strict"); st && st->is_boolean()) fn["strict"] = *st;
            out.push_back({{"type", "function"}, {"function", std::move(fn)}});
        }
    }
    return out;
}

json normalize_responses_tool_choice(const json & choice) {
    if (choice.is_string()) return choice;
    if (choice.is_object() && string_field(choice, "type") == "function") {
        if (choice.contains("function") && choice["function"].is_object()) return choice;
        const auto name = string_field(choice, "name");
        if (!name.empty()) {
            return {{"type", "function"}, {"function", {{"name", name}}}};
        }
    }
    return choice;
}

json normalize_responses_content(const json & content, const std::string & role) {
    if (content.is_string()) return content;
    if (!content.is_array()) return json("");
    json parts = json::array();
    bool has_media = false;
    std::string plain_text;
    for (const auto & part : content) {
        if (part.is_string()) {
            const auto & t = part.get_ref<const std::string &>();
            plain_text += t;
            parts.push_back({{"type", "text"}, {"text", t}});
            continue;
        }
        if (!part.is_object()) invalid("content parts must be objects", "input");
        const auto pt = string_field(part, "type");
        if (pt == "input_text" || pt == "output_text" || pt == "text") {
            const auto t = string_field(part, "text");
            plain_text += t;
            parts.push_back({{"type", "text"}, {"text", t}});
        } else if (pt == "input_image" || pt == "image_url" || pt == "image") {
            has_media = true;
            json img_part = {{"type", "image_url"}};
            if (const auto * iu = field(part, "image_url")) {
                if (iu->is_string()) img_part["image_url"] = {{"url", *iu}};
                else if (iu->is_object()) img_part["image_url"] = *iu;
            } else {
                std::string u = string_field(part, "url");
                if (u.empty()) u = string_field(part, "image");
                if (u.empty()) u = string_field(part, "path");
                if (u.empty()) invalid("input_image missing image_url", "input");
                img_part["image_url"] = {{"url", u}};
            }
            if (const auto * mp = field(part, "max_pixels")) img_part["max_pixels"] = *mp;
            parts.push_back(std::move(img_part));
        } else if (pt == "input_video" || pt == "video_url" || pt == "video" || pt == "video_frames") {
            has_media = true;
            parts.push_back(part);
        } else if (pt == "summary_text" || pt == "reasoning_text") {
            const auto t = string_field(part, "text");
            plain_text += t;
            parts.push_back({{"type", "text"}, {"text", t}});
        } else {
            invalid("unsupported input content part type: " + pt, "input");
        }
    }
    if (!has_media && role == "assistant") return json(plain_text);
    return has_media ? parts : json(plain_text);
}

struct PreparedResponsesRequest {
    json chat_json = json::object();
    json base_messages = json::array(); // history + new input (without generated assistant turn)
    std::string instructions;
    json tools = json::array();
    json tool_choice = nullptr;
    std::string reasoning_effort = "off";
    bool parallel_tool_calls = true;
    std::string previous_response_id;
    bool stream = false;
    bool store = true;
    json metadata = json::object();
};

PreparedResponsesRequest prepare_responses_request(const json & req_data,
                                                   const std::string & model_id,
                                                   const ResponseStore & store) {
    if (!req_data.is_object()) invalid("request body must be a JSON object");
    if (string_field(req_data, "model", model_id) != model_id) {
        throw HttpError(404, "requested model is unavailable", "model_not_found", "model");
    }

    PreparedResponsesRequest out;
    out.stream = bool_field(req_data, "stream", false);
    out.store = bool_field(req_data, "store", true);
    if (const auto * md = field(req_data, "metadata"); md && md->is_object()) out.metadata = *md;

    json messages = json::array();
    if (const auto * prev_ptr = field(req_data, "previous_response_id"); prev_ptr && !prev_ptr->is_null()) {
        if (!prev_ptr->is_string()) invalid("previous_response_id must be a string", "previous_response_id");
        out.previous_response_id = prev_ptr->get<std::string>();
        if (!out.previous_response_id.empty()) {
            const auto prev = store.get(out.previous_response_id);
            if (!prev) {
                throw HttpError(404, "previous_response_id not found", "response_not_found", "previous_response_id");
            }
            messages = prev->messages;
            out.instructions = prev->instructions;
            out.tools = prev->tools;
            out.tool_choice = prev->tool_choice;
            out.reasoning_effort = prev->reasoning_effort;
            out.parallel_tool_calls = prev->parallel_tool_calls;
        }
    }

    if (const auto * ins = field(req_data, "instructions")) {
        if (ins->is_null()) {
            // Inherit previous_response_id instructions when explicitly null.
        } else if (ins->is_string()) {
            out.instructions = ins->get<std::string>();
            // Replace or prepend leading system message to keep cache prefix deterministic.
            if (!messages.empty() && messages[0].is_object() && string_field(messages[0], "role") == "system") {
                if (out.instructions.empty()) messages.erase(messages.begin());
                else messages[0]["content"] = out.instructions;
            } else if (!out.instructions.empty()) {
                messages.insert(messages.begin(), json{{"role", "system"}, {"content", out.instructions}});
            }
        } else {
            invalid("instructions must be a string", "instructions");
        }
    }

    if (const auto * tools = field(req_data, "tools")) {
        out.tools = normalize_responses_tools(*tools);
    }
    if (const auto * tc = field(req_data, "tool_choice")) {
        out.tool_choice = tc->is_null() ? json(nullptr) : normalize_responses_tool_choice(*tc);
    }
    if (const auto * ptc = field(req_data, "parallel_tool_calls"); ptc && ptc->is_boolean()) {
        out.parallel_tool_calls = ptc->get<bool>();
    }
    if (const auto * reas = field(req_data, "reasoning")) {
        if (!reas->is_object()) invalid("reasoning must be an object", "reasoning");
        if (const auto * eff = field(*reas, "effort"); eff && eff->is_string()) {
            out.reasoning_effort = map_responses_reasoning_effort(eff->get<std::string>());
        }
    } else if (const auto * eff = field(req_data, "reasoning_effort"); eff && eff->is_string()) {
        out.reasoning_effort = map_responses_reasoning_effort(eff->get<std::string>());
    }

    // Track pending assistant tool_calls so adjacent function_call items merge into one assistant message.
    auto append_function_call = [&](const std::string & call_id, const std::string & name, const json & args_val) {
        std::string args_str = args_val.is_string() ? args_val.get<std::string>() : serialize(args_val);
        json tc = {
            {"id", call_id},
            {"type", "function"},
            {"function", {{"name", name}, {"arguments", args_str}}}
        };
        if (!messages.empty() && messages.back().is_object() &&
            string_field(messages.back(), "role") == "assistant") {
            if (!messages.back().contains("tool_calls") || !messages.back()["tool_calls"].is_array()) {
                messages.back()["tool_calls"] = json::array();
            }
            messages.back()["tool_calls"].push_back(std::move(tc));
        } else {
            messages.push_back({{"role", "assistant"}, {"content", nullptr}, {"tool_calls", json::array({std::move(tc)})}});
        }
    };

    if (const auto * input = field(req_data, "input")) {
        if (input->is_string()) {
            messages.push_back({{"role", "user"}, {"content", *input}});
        } else if (input->is_array()) {
            for (const auto & item : *input) {
                if (item.is_string()) {
                    messages.push_back({{"role", "user"}, {"content", item}});
                    continue;
                }
                if (!item.is_object()) invalid("input items must be strings or objects", "input");
                const auto type = string_field(item, "type");
                if (type == "function_call") {
                    const auto cid = string_field(item, "call_id", string_field(item, "id"));
                    const auto name = string_field(item, "name");
                    if (cid.empty() || name.empty()) invalid("function_call requires call_id and name", "input");
                    const auto * args = field(item, "arguments");
                    append_function_call(cid, name, args ? *args : json("{}"));
                } else if (type == "function_call_output") {
                    const auto cid = string_field(item, "call_id");
                    if (cid.empty()) invalid("function_call_output requires call_id", "input");
                    std::string out_str;
                    if (const auto * ov = field(item, "output")) {
                        out_str = ov->is_string() ? ov->get<std::string>() : serialize(*ov);
                    }
                    messages.push_back({{"role", "tool"}, {"tool_call_id", cid}, {"content", out_str}});
                } else if (type == "reasoning") {
                    // Preserve reasoning text on the preceding/next assistant message if present.
                    std::string rt;
                    if (const auto * content = field(item, "content"); content && content->is_array()) {
                        for (const auto & cp : *content) {
                            if (cp.is_object()) rt += string_field(cp, "text");
                        }
                    } else if (const auto * sum = field(item, "summary"); sum && sum->is_array()) {
                        for (const auto & cp : *sum) {
                            if (cp.is_object()) rt += string_field(cp, "text");
                        }
                    }
                    if (!rt.empty()) {
                        messages.push_back({{"role", "assistant"}, {"reasoning_content", rt}, {"content", ""}});
                    }
                } else if (type == "message" || type.empty()) {
                    const auto role = string_field(item, "role", "user");
                    const auto * content = field(item, "content");
                    if (!content) invalid("message item requires content", "input");
                    messages.push_back({{"role", role}, {"content", normalize_responses_content(*content, role)}});
                } else {
                    invalid("unsupported input item type: " + type, "input");
                }
            }
        } else if (!input->is_null()) {
            invalid("input must be a string or an array", "input");
        }
    }

    if (messages.empty()) invalid("input (or previous_response_id with history) is required", "input");
    out.base_messages = messages;

    json chat = {
        {"model", model_id},
        {"messages", messages},
        {"reasoning_effort", out.reasoning_effort},
        {"parallel_tool_calls", out.parallel_tool_calls},
        {"stream", false}
    };
    if (!out.tools.empty()) chat["tools"] = out.tools;
    if (!out.tool_choice.is_null()) chat["tool_choice"] = out.tool_choice;

    if (const auto * v = field(req_data, "max_output_tokens"); v && !v->is_null()) chat["max_tokens"] = *v;
    else if (const auto * v2 = field(req_data, "max_tokens"); v2 && !v2->is_null()) chat["max_tokens"] = *v2;

    for (const char * k : {"temperature", "top_p", "frequency_penalty", "presence_penalty", "seed", "stop",
                           "cache_prompt", "mm_fps", "video_fps", "mm_max_frames", "max_frames",
                           "mm_max_pixels", "mm_total_pixels", "mm_max_vision_tokens"}) {
        if (const auto * v = field(req_data, k); v && !v->is_null()) chat[k] = *v;
    }
    out.chat_json = std::move(chat);
    return out;
}

json responses_usage_json(const GenerateResult & result) {
    return {
        {"input_tokens", result.prompt_tokens},
        {"input_tokens_details", {{"cached_tokens", result.cached_tokens}}},
        {"output_tokens", result.completion_tokens},
        {"output_tokens_details", {{"reasoning_tokens", 0}}},
        {"total_tokens", result.prompt_tokens + result.completion_tokens}
    };
}

json build_response_object(const std::string & id,
                           int64_t created_at,
                           const std::string & model_id,
                           const PreparedResponsesRequest & prep,
                           const std::string & status,
                           const json & output_items,
                           const json & usage_obj,
                           const json & incomplete_details = nullptr) {
    json obj = {
        {"id", id},
        {"object", "response"},
        {"created_at", created_at},
        {"status", status},
        {"model", model_id},
        {"previous_response_id", prep.previous_response_id.empty() ? json(nullptr) : json(prep.previous_response_id)},
        {"instructions", prep.instructions.empty() ? json(nullptr) : json(prep.instructions)},
        {"output", output_items},
        {"parallel_tool_calls", prep.parallel_tool_calls},
        {"tools", prep.tools},
        {"tool_choice", prep.tool_choice.is_null() ? json("auto") : prep.tool_choice},
        {"reasoning", {{"effort", prep.reasoning_effort == "off" ? "none" : prep.reasoning_effort}}},
        {"usage", usage_obj},
        {"metadata", prep.metadata},
        {"store", prep.store},
        {"incomplete_details", incomplete_details},
        {"error", nullptr}
    };
    return obj;
}

json append_assistant_to_messages(json base_messages,
                                  const std::string & content,
                                  const std::string & reasoning,
                                  const json & tool_calls) {
    json msg = {{"role", "assistant"}};
    if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
    if (!tool_calls.empty()) {
        msg["content"] = content.empty() ? json(nullptr) : json(content);
        msg["tool_calls"] = tool_calls;
    } else {
        msg["content"] = content;
    }
    base_messages.push_back(std::move(msg));
    return base_messages;
}

struct ResponsesRunOutcome {
    int http_status = 200;
    json response_obj = json::object();
    bool cancelled = false;
};

ResponsesRunOutcome execute_responses_request(
        std::shared_ptr<ServeSession> session,
        std::shared_ptr<const ChatMarkers> marker,
        std::shared_ptr<std::shared_lock<std::shared_mutex>> session_lock,
        ResponseStore & resp_store,
        const std::string & model_id,
        const std::string & cur_model_name,
        const std::string & resp_id,
        int64_t created_at,
        double req_start_mono,
        int32_t max_ctx,
        PreparedResponsesRequest prep,
        bool emit_events,
        const std::function<bool(const json &)> & send_event_fn,
        const std::function<bool()> & alive_fn) {
    using Clock = std::chrono::steady_clock;
    ResponsesRunOutcome outcome;
    int64_t seq = 0;
    auto emit = [&](json ev) -> bool {
        if (!emit_events || !send_event_fn) return true;
        ev["sequence_number"] = seq++;
        return send_event_fn(ev);
    };

    ChatRequest chat = parse_chat_data(prep.chat_json, model_id, max_ctx, session->tokenizer(), *marker, session.get());
    trace_update(resp_id, [&](RequestTrace & t) {
        t.model_name = cur_model_name;
        t.stream = prep.stream;
        t.thinking = chat.thinking;
        t.prompt_tokens = static_cast<int32_t>(chat.prompt.tokens.size());
        t.has_vision = chat.prompt.has_vision;
        t.vision_tokens = chat.mm_stats.vision_tokens;
    });

    const json base_resp = build_response_object(
        resp_id, created_at, model_id, prep, "in_progress", json::array(), nullptr);
    if (!emit({{"type", "response.created"}, {"response", base_resp}})) {
        outcome.cancelled = true;
        outcome.http_status = 499;
        return outcome;
    }
    if (!emit({{"type", "response.in_progress"}, {"response", base_resp}})) {
        outcome.cancelled = true;
        outcome.http_status = 499;
        return outcome;
    }

    const std::string rs_id = "rs_" + resp_id;
    const std::string msg_id = "msg_" + resp_id;
    bool rs_opened = false;
    bool msg_opened = false;
    int32_t next_output_index = 0;
    int32_t rs_output_index = -1;
    int32_t msg_output_index = -1;
    std::string acc_reasoning;
    std::string acc_content;
    bool acc_reasoning_trunc = false;
    bool acc_content_trunc = false;
    json acc_tool_calls = json::array();
    json final_output_items = json::array();
    bool first_tok_seen = false;
    std::optional<double> first_tok_s;

    auto close_rs = [&]() -> bool {
        if (!rs_opened) return true;
        rs_opened = false;
        json item = {
            {"id", rs_id}, {"type", "reasoning"}, {"status", "completed"},
            {"summary", json::array()},
            {"content", json::array({{{"type", "reasoning_text"}, {"text", acc_reasoning}}})}
        };
        if (!emit({{"type", "response.reasoning_text.done"}, {"item_id", rs_id},
                   {"output_index", rs_output_index}, {"content_index", 0}, {"text", acc_reasoning}})) return false;
        if (!emit({{"type", "response.output_item.done"}, {"output_index", rs_output_index}, {"item", item}})) return false;
        final_output_items.push_back(std::move(item));
        return true;
    };

    auto close_msg = [&]() -> bool {
        if (!msg_opened) return true;
        msg_opened = false;
        json part = {{"type", "output_text"}, {"text", acc_content}, {"annotations", json::array()}};
        json item = {
            {"id", msg_id}, {"type", "message"}, {"status", "completed"},
            {"role", "assistant"}, {"content", json::array({part})}
        };
        if (!emit({{"type", "response.output_text.done"}, {"item_id", msg_id},
                   {"output_index", msg_output_index}, {"content_index", 0}, {"text", acc_content}})) return false;
        if (!emit({{"type", "response.content_part.done"}, {"item_id", msg_id},
                   {"output_index", msg_output_index}, {"content_index", 0}, {"part", part}})) return false;
        if (!emit({{"type", "response.output_item.done"}, {"output_index", msg_output_index}, {"item", item}})) return false;
        final_output_items.push_back(std::move(item));
        return true;
    };

    ChatOutput output(
        session->tokenizer(), *marker, chat, resp_id,
        [&](const std::string & text, bool thinking) -> bool {
            if (text.empty()) return true;
            if (!first_tok_seen) {
                first_tok_seen = true;
                first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                trace_update(resp_id, [&](RequestTrace & t) { t.first_token_s = first_tok_s; });
            }
            if (thinking) {
                if (!rs_opened) {
                    rs_opened = true;
                    rs_output_index = next_output_index++;
                    json item = {{"id", rs_id}, {"type", "reasoning"}, {"status", "in_progress"},
                                 {"summary", json::array()}, {"content", json::array()}};
                    if (!emit({{"type", "response.output_item.added"},
                               {"output_index", rs_output_index}, {"item", item}})) return false;
                }
                append_capped(acc_reasoning, acc_reasoning_trunc, text);
                return emit({{"type", "response.reasoning_text.delta"}, {"item_id", rs_id},
                             {"output_index", rs_output_index}, {"content_index", 0}, {"delta", text}});
            } else {
                if (!close_rs()) return false;
                if (!msg_opened) {
                    msg_opened = true;
                    msg_output_index = next_output_index++;
                    json item = {{"id", msg_id}, {"type", "message"}, {"status", "in_progress"},
                                 {"role", "assistant"}, {"content", json::array()}};
                    if (!emit({{"type", "response.output_item.added"},
                               {"output_index", msg_output_index}, {"item", item}})) return false;
                    json part = {{"type", "output_text"}, {"text", ""}, {"annotations", json::array()}};
                    if (!emit({{"type", "response.content_part.added"}, {"item_id", msg_id},
                               {"output_index", msg_output_index}, {"content_index", 0}, {"part", part}})) return false;
                }
                append_capped(acc_content, acc_content_trunc, text);
                return emit({{"type", "response.output_text.delta"}, {"item_id", msg_id},
                             {"output_index", msg_output_index}, {"content_index", 0}, {"delta", text}});
            }
        },
        [&](json call, size_t index) -> bool {
            if (!first_tok_seen) {
                first_tok_seen = true;
                first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                trace_update(resp_id, [&](RequestTrace & t) { t.first_token_s = first_tok_s; });
            }
            if (!close_rs() || !close_msg()) return false;
            call["index"] = index;
            if (acc_tool_calls.size() < 64) acc_tool_calls.push_back(call);
            const std::string cid = string_field(call, "id", "call_" + resp_id + "_" + std::to_string(index));
            const auto & fn = call["function"];
            const std::string name = string_field(fn, "name");
            const std::string args = string_field(fn, "arguments", "{}");
            const int32_t out_idx = next_output_index++;
            const std::string fc_item_id = "fc_" + cid;
            json start_item = {
                {"id", fc_item_id}, {"type", "function_call"}, {"status", "in_progress"},
                {"call_id", cid}, {"name", name}, {"arguments", ""}
            };
            if (!emit({{"type", "response.output_item.added"}, {"output_index", out_idx}, {"item", start_item}})) return false;
            if (!emit({{"type", "response.function_call_arguments.delta"}, {"item_id", fc_item_id},
                       {"output_index", out_idx}, {"delta", args}})) return false;
            if (!emit({{"type", "response.function_call_arguments.done"}, {"item_id", fc_item_id},
                       {"output_index", out_idx}, {"arguments", args}})) return false;
            json done_item = {
                {"id", fc_item_id}, {"type", "function_call"}, {"status", "completed"},
                {"call_id", cid}, {"name", name}, {"arguments", args}
            };
            if (!emit({{"type", "response.output_item.done"}, {"output_index", out_idx}, {"item", done_item}})) return false;
            final_output_items.push_back(std::move(done_item));
            return true;
        });

    const auto gen_start = Clock::now();
    const double queue_s = std::max(0.0, mono_now_s() - req_start_mono);
    if (g_resources_ptr) g_resources_ptr->begin_request_trace(req_start_mono);
    trace_update(resp_id, [&](RequestTrace & t) {
        t.state = "generating";
        t.queue_s = queue_s;
    });

    const auto result = session->generate(
        chat.prompt, chat.generate,
        [&](int32_t tok_id) {
            if (!first_tok_seen) {
                first_tok_seen = true;
                first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                trace_update(resp_id, [&](RequestTrace & t) { t.first_token_s = first_tok_s; });
            }
            return output.token(tok_id);
        },
        [&] {
            return output.connected && (!alive_fn || alive_fn());
        });

    const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - gen_start).count();
    const auto speed = session->inference_speed();
    const auto fin = result.finish == FinishReason::cancelled
        ? std::string("cancelled")
        : std::string(finish_reason(result, output));
    log_usage(model_id, prep.stream, chat.thinking, result, fin, elapsed_ms, speed);

    if (result.finish == FinishReason::cancelled || !output.connected) {
        outcome.cancelled = true;
        outcome.http_status = 499;
        const auto & last = speed.averages.front();
        trace_update(resp_id, [&](RequestTrace & t) {
            t.state = "cancelled";
            t.finish = "cancelled";
            t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
            t.elapsed_ms = elapsed_ms;
            t.prefill_tps = last.prefill;
            t.decode_tps = last.decode;
            t.prompt_tokens = result.prompt_tokens;
            t.cached_tokens = result.cached_tokens;
            t.completion_tokens = result.completion_tokens;
            const json ts = g_resources_ptr ? g_resources_ptr->finish_request_trace() : json::array();
            const json hw = g_resources_ptr ? g_resources_ptr->snapshot() : json::object();
            t.telemetry = build_request_telemetry(result, chat, queue_s, first_tok_s,
                                                  t.wallclock_s.value_or(0.0), session.get(), hw, ts);
        });
        persist_trace_by_id(resp_id);
        return outcome;
    }

    output.finish(result.finish);
    close_rs();
    close_msg();

    // Also include empty message item if nothing was emitted and no tool calls were produced.
    if (final_output_items.empty()) {
        final_output_items.push_back({
            {"id", msg_id}, {"type", "message"}, {"status", "completed"},
            {"role", "assistant"},
            {"content", json::array({{{"type", "output_text"}, {"text", ""}, {"annotations", json::array()}}})}
        });
    }

    const bool is_incomplete = (result.finish == FinishReason::length);
    const std::string status = is_incomplete ? "incomplete" : "completed";
    const json incomplete_details = is_incomplete ? json{{"reason", "max_output_tokens"}} : json(nullptr);
    const json resp_usage = responses_usage_json(result);
    json final_resp = build_response_object(
        resp_id, created_at, model_id, prep, status, final_output_items, resp_usage, incomplete_details);
    final_resp["output_text"] = acc_content;
    const std::string resp_str = serialize(final_resp);

    if (prep.store) {
        ResponseRecord rec;
        rec.id = resp_id;
        rec.created_at = created_at;
        rec.model = model_id;
        rec.instructions = prep.instructions;
        rec.tools = prep.tools;
        rec.tool_choice = prep.tool_choice;
        rec.reasoning_effort = prep.reasoning_effort;
        rec.parallel_tool_calls = prep.parallel_tool_calls;
        rec.messages = append_assistant_to_messages(prep.base_messages, acc_content, acc_reasoning, acc_tool_calls);
        rec.response_json = final_resp;
        resp_store.put(std::move(rec));
    }

    const auto & last = speed.averages.front();
    trace_update(resp_id, [&](RequestTrace & t) {
        t.state = "completed";
        t.finish = fin;
        t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
        t.first_token_s = first_tok_s;
        t.elapsed_ms = elapsed_ms;
        t.prefill_tps = last.prefill;
        t.decode_tps = last.decode;
        t.prompt_tokens = result.prompt_tokens;
        t.cached_tokens = result.cached_tokens;
        t.completion_tokens = result.completion_tokens;
        t.output = acc_content;
        t.output_truncated = acc_content_trunc;
        t.reasoning = acc_reasoning;
        t.reasoning_truncated = acc_reasoning_trunc;
        set_capped(t.response, t.response_truncated, resp_str);
        const json ts = g_resources_ptr ? g_resources_ptr->finish_request_trace() : json::array();
        const json hw = g_resources_ptr ? g_resources_ptr->snapshot() : json::object();
        t.telemetry = build_request_telemetry(result, chat, queue_s, first_tok_s,
                                              t.wallclock_s.value_or(0.0), session.get(), hw, ts);
    });
    persist_trace_by_id(resp_id);

    emit({{"type", is_incomplete ? "response.incomplete" : "response.completed"}, {"response", final_resp}});
    outcome.response_obj = std::move(final_resp);
    outcome.http_status = 200;
    return outcome;
}

struct ServerOptions {
    ServeOptions inference;
    std::string host = "127.0.0.1";
    std::string model_id = "qwen4-35b-a3b";
    std::string mmproj_path;
    std::string request_log_dir;
    int port = 8000;
};

void usage(const char * executable) {
    std::printf(
        "Usage: %s [--model path] [--model-id id] [--host address] [--port N]\n"
        "       [--device auto|gpu|cpu] [--max-ctx N] [--n-batch N] [--threads N]\n"
        "       [--qsa-ctx N] [--vram-cache-mb N]\n"
        "       Chat uses greedy decoding with MTP enabled.\n",
        executable);
}

int32_t parse_int(std::string_view value, std::string_view option, int32_t min, int32_t max) {
    int32_t n = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (error != std::errc{} || end != value.data() + value.size() || n < min || n > max) {
        throw std::runtime_error(std::string(option) + " must be between " +
                                 std::to_string(min) + " and " + std::to_string(max));
    }
    return n;
}

ServerOptions parse_options(int argc, char ** argv) {
    ServerOptions opts;
    opts.inference.model_path = model_path_from_env();
    opts.inference.mtp = true;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (option == "--mtp") {
            continue;
        }
        if (option == "--help" || option == "-h") {
            usage(argv[0]);
            std::exit(0);
        }
        if (i + 1 == argc) throw std::runtime_error("missing value for " + std::string(option));
        const std::string_view value(argv[++i]);
        if (option == "--model") opts.inference.model_path = value;
        else if (option == "--model-id") opts.model_id = value;
        else if (option == "--host") opts.host = value;
        else if (option == "--port") opts.port = parse_int(value, option, 1, 65535);
        else if (option == "--device") opts.inference.device = value;
        else if (option == "--max-ctx") opts.inference.max_ctx = parse_int(value, option, 1, DEFAULT_MAX_CTX);
        else if (option == "--n-batch") opts.inference.batch = parse_int(value, option, 1, DEFAULT_MAX_CTX);
        else if (option == "--threads") opts.inference.threads = parse_int(value, option, 1, INT32_MAX);
        else if (option == "--qsa-ctx") opts.inference.qsa_ctx = parse_int(value, option, 1, DEFAULT_MAX_CTX);
        else if (option == "--vram-cache-mb") opts.inference.vram_cache_mb = parse_int(value, option, 0, INT32_MAX);
        else if (option == "--cache-slots") opts.inference.cache_slots = static_cast<size_t>(parse_int(value, option, 1, 16));
        else if (option == "--mmproj") opts.mmproj_path = value;
        else if (option == "--ple") ::setenv("QWEN4_PLE_PATH", std::string(value).c_str(), 1);
        else if (option == "--ple-io") ::setenv("QWEN4_PLE_IO", std::string(value).c_str(), 1);
        else if (option == "--request-log-dir") opts.request_log_dir = value;
        else throw std::runtime_error("unknown option " + std::string(option));
    }
    const auto & device = opts.inference.device;
    if (device != "auto" && device != "gpu" && device != "cpu") {
        throw std::runtime_error("--device must be auto, gpu or cpu");
    }
    if (opts.model_id.empty()) throw std::runtime_error("--model-id must not be empty");
    if (opts.inference.model_path.empty()) {
        throw std::runtime_error("Specify a GGUF model with --model or QWEN4_MODEL_PATH");
    }
    opts.inference.batch = std::min(opts.inference.batch, opts.inference.max_ctx);
    return opts;
}

} // namespace

int main(int argc, char ** argv) {
    configure_runtime_env();
    try {
        auto opts = parse_options(argc, argv);
        const char * state_file = std::getenv("QWEN4_ACTIVE_MODEL_FILE");
        if (const auto saved_model = read_active_model_override(state_file); !saved_model.empty()) {
            opts.inference.model_path = saved_model;
        }
        const char * models_dir_env = std::getenv("QWEN4_MODELS_DIR");
        const std::string models_dir = (models_dir_env && *models_dir_env)
            ? std::string(models_dir_env)
            : std::filesystem::path(opts.inference.model_path).parent_path().parent_path().string();

        std::shared_mutex session_rw_mutex;
        std::mutex state_mutex;
        auto active_session = std::make_shared<ServeSession>(opts.inference);
        auto active_markers = std::make_shared<const ChatMarkers>(active_session->tokenizer());
        std::string active_model_path = canonical_path_str(opts.inference.model_path);
        std::string active_model_name = model_display_name(active_model_path, models_dir);
        std::string switch_target_name;
        std::string switch_error;
        std::atomic<bool> switching{false};
        std::thread switch_thread;
        struct ThreadJoinGuard {
            std::thread & t;
            ~ThreadJoinGuard() { if (t.joinable()) t.join(); }
        } switch_join_guard{switch_thread};

        ResourceMonitor resources(active_session->gpu_pci_address(), active_session->gpu_memory_bytes() != 0);
        g_resources_ptr = &resources;

        {
            RequestStoreOptions rs_opts;
            if (!opts.request_log_dir.empty()) rs_opts.dir = opts.request_log_dir;
            else if (const char * env = std::getenv("QWEN4_REQUEST_LOG_DIR"); env && *env) rs_opts.dir = env;
            else rs_opts.dir = "/mnt/models/linux/cache/qwen4/requests";
            if (const char * env = std::getenv("QWEN4_REQUEST_LOG_MAX_COUNT"); env && *env)
                rs_opts.max_count = static_cast<size_t>(std::max(10, std::atoi(env)));
            if (const char * env = std::getenv("QWEN4_REQUEST_LOG_MAX_MB"); env && *env)
                rs_opts.max_bytes = static_cast<size_t>(std::max(16, std::atoi(env))) * 1024ull * 1024ull;
            if (const char * env = std::getenv("QWEN4_NO_REQUEST_PERSIST"); env && *env)
                rs_opts.enabled = false;
            g_request_store = std::make_unique<RequestStore>(rs_opts);
        }

        {
            std::string mm_path = opts.mmproj_path;
            if (mm_path.empty()) {
                const char * mdir = std::getenv("QWEN4_MODELS_DIR");
                mm_path = discover_mmproj_path(opts.inference.model_path, mdir ? mdir : "");
            }
            if (!mm_path.empty()) {
                std::string verr;
                if (!g_vision_encoder.load(mm_path, verr)) {
                    std::fprintf(stderr, "[vision] WARN: failed to load %s: %s\n", mm_path.c_str(), verr.c_str());
                }
            }
        }
        const std::string initial_backend = active_session->backend();
        const int64_t started = std::time(nullptr);
        std::atomic<uint64_t> request_id{0};
        httplib::Server server;
        server.new_task_queue = [] { return new httplib::ThreadPool(8, 8, 32); };
        server.set_tcp_nodelay(true);
        server.set_payload_max_length(8u << 20);
        const char * key = std::getenv("QWEN4_API_KEY");
        const bool auth_enabled = (key && *key);
        const bool auth_exempt_local = auth_enabled && std::getenv("QWEN4_API_KEY_EXEMPT_LOCAL") != nullptr &&
                                       std::string_view(std::getenv("QWEN4_API_KEY_EXEMPT_LOCAL")) != "0";
        auto authorize = [&](const httplib::Request & req, httplib::Response & res) -> bool {
            if (!auth_enabled) return true;
            if (auth_exempt_local && is_local_direct_request(req)) return true;
            const auto auth = req.get_header_value("Authorization");
            const auto xkey = req.get_header_value("x-api-key");
            if (auth != std::string("Bearer ") + key && xkey != key) {
                res.set_header("WWW-Authenticate", "Bearer");
                reply(res, error_body(HttpError(401, "a valid API key is required", "invalid_api_key")), 401);
                return false;
            }
            return true;
        };
        if (auth_enabled) {
            server.set_pre_routing_handler(
                [&](const auto & req, auto & res) {
                    if (!req.path.starts_with("/v1/")) return httplib::Server::HandlerResponse::Unhandled;
                    return authorize(req, res) ? httplib::Server::HandlerResponse::Unhandled
                                               : httplib::Server::HandlerResponse::Handled;
                });
        }
        server.set_error_handler([](const auto &, auto & res) {
            if (res.body.empty()) {
                const int code = res.status;
                reply(res, error_body(HttpError(code, httplib::status_message(code), "http_error")), code);
            }
        });
        server.Get("/", [](const auto &, auto & res) {
            res.set_content(qwen4_dashboard, "text/html; charset=utf-8");
        });
        server.Get("/api/models", [&](const auto &, auto & res) {
            std::string cur_path;
            std::string cur_name;
            std::string tgt_name;
            std::string err;
            bool loaded = false;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                cur_path = active_model_path;
                cur_name = active_model_name;
                tgt_name = switch_target_name;
                err = switch_error;
                loaded = static_cast<bool>(active_session);
            }
            const auto candidates = discover_models(models_dir, cur_path);
            json list = json::array();
            for (const auto & item : candidates) {
                list.push_back({
                    {"path", item.path},
                    {"name", item.name},
                    {"size_bytes", item.size_bytes},
                    {"active", item.path == cur_path}
                });
            }
            res.set_header("Cache-Control", "no-store");
            reply(res, {
                {"models", std::move(list)},
                {"active_path", cur_path},
                {"active_name", cur_name},
                {"loaded", loaded},
                {"switching", switching.load()},
                {"target_name", tgt_name},
                {"error", err}
            });
        });
        auto start_model_task = [&](const std::string & target_path, const std::string & target_name, bool unload_only, httplib::Response & res) {
            bool expected = false;
            if (!switching.compare_exchange_strong(expected, true)) {
                reply(res, error_body(HttpError(409, "a model operation is already in progress", "switch_in_progress")), 409);
                return;
            }
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                switch_target_name = target_name;
                switch_error.clear();
            }
            if (switch_thread.joinable()) switch_thread.join();
            switch_thread = std::thread([&, target_path, target_name, unload_only]() {
                std::string old_path;
                bool had_session = false;
                try {
                    std::unique_lock<std::shared_mutex> wlock(session_rw_mutex);
                    std::shared_ptr<ServeSession> old_session;
                    {
                        std::lock_guard<std::mutex> lk(state_mutex);
                        old_path = active_model_path;
                        had_session = static_cast<bool>(active_session);
                        old_session = std::move(active_session);
                        active_markers.reset();
                    }
                    old_session.reset();

                    if (unload_only) {
                        std::lock_guard<std::mutex> lk(state_mutex);
                        switch_target_name.clear();
                        switch_error.clear();
                        std::fprintf(stderr, "Unloaded active model %s\n", old_path.c_str());
                    } else {
                        ServeOptions next_opts = opts.inference;
                        next_opts.model_path = target_path;
                        auto next_session = std::make_shared<ServeSession>(next_opts);
                        auto next_markers = std::make_shared<const ChatMarkers>(next_session->tokenizer());
                        {
                            std::lock_guard<std::mutex> lk(state_mutex);
                            active_session = std::move(next_session);
                            active_markers = std::move(next_markers);
                            active_model_path = target_path;
                            active_model_name = target_name;
                            switch_target_name.clear();
                            switch_error.clear();
                        }
                        write_active_model_override(state_file, target_path);
                        std::fprintf(stderr, "Loaded active model %s (%s)\n",
                                     target_name.c_str(), target_path.c_str());
                    }
                } catch (const std::exception & e) {
                    const std::string err_msg = e.what();
                    std::fprintf(stderr, "Model operation (%s) failed: %s\n", target_path.c_str(), err_msg.c_str());
                    std::shared_ptr<ServeSession> fallback_session;
                    std::shared_ptr<const ChatMarkers> fallback_markers;
                    if (had_session && !old_path.empty() && old_path != target_path) {
                        try {
                            ServeOptions fallback_opts = opts.inference;
                            fallback_opts.model_path = old_path;
                            fallback_session = std::make_shared<ServeSession>(fallback_opts);
                            fallback_markers = std::make_shared<const ChatMarkers>(fallback_session->tokenizer());
                        } catch (const std::exception & fe) {
                            std::fprintf(stderr, "Fallback reload of %s failed: %s\n", old_path.c_str(), fe.what());
                        }
                    }
                    std::lock_guard<std::mutex> lk(state_mutex);
                    if (fallback_session) {
                        active_session = std::move(fallback_session);
                        active_markers = std::move(fallback_markers);
                    }
                    switch_target_name.clear();
                    switch_error = err_msg;
                }
                switching.store(false);
            });
            reply(res, {{"status", unload_only ? "unloading" : "loading"},
                        {"target_path", target_path},
                        {"target_name", target_name}}, 202);
        };
        server.Post("/api/model/switch", [&](const auto & req, auto & res) {
            if (!authorize(req, res)) return;
            std::string target_path;
            try {
                const auto body = json::parse(req.body);
                if (!body.is_object() || !body.contains("path") || !body["path"].is_string()) {
                    reply(res, error_body(HttpError(400, "missing model path", "invalid_request", "path")), 400);
                    return;
                }
                const std::string raw_path = body["path"];
                target_path = canonical_path_str(raw_path);
            } catch (const std::exception &) {
                reply(res, error_body(HttpError(400, "invalid JSON body", "invalid_request")), 400);
                return;
            }
            std::string cur_path;
            bool loaded = false;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                cur_path = active_model_path;
                loaded = static_cast<bool>(active_session);
            }
            const auto candidates = discover_models(models_dir, cur_path);
            auto it = std::find_if(candidates.begin(), candidates.end(),
                                   [&](const ModelCandidate & c) { return c.path == target_path; });
            if (it == candidates.end()) {
                reply(res, error_body(HttpError(404, "requested model is not in allowed models list", "model_not_found", "path")), 404);
                return;
            }
            if (loaded && target_path == cur_path && !switching.load()) {
                reply(res, {{"status", "already_active"}, {"active_path", cur_path}, {"active_name", it->name}});
                return;
            }
            start_model_task(target_path, it->name, false, res);
        });
        server.Post("/api/model/unload", [&](const auto & req, auto & res) {
            if (!authorize(req, res)) return;
            bool loaded = false;
            std::string cur_path;
            std::string cur_name;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                loaded = static_cast<bool>(active_session);
                cur_path = active_model_path;
                cur_name = active_model_name;
            }
            if (!loaded && !switching.load()) {
                reply(res, {{"status", "already_unloaded"}});
                return;
            }
            start_model_task(cur_path, cur_name, true, res);
        });
        server.Post("/api/model/load", [&](const auto & req, auto & res) {
            if (!authorize(req, res)) return;
            std::string cur_path;
            std::string cur_name;
            bool loaded = false;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                cur_path = active_model_path;
                cur_name = active_model_name;
                loaded = static_cast<bool>(active_session);
            }
            if (loaded && !switching.load()) {
                reply(res, {{"status", "already_loaded"}, {"active_path", cur_path}, {"active_name", cur_name}});
                return;
            }
            start_model_task(cur_path, cur_name, false, res);
        });
        server.Get("/api/requests", [&](const auto & req, auto & res) {
            if (!authorize(req, res)) return;
            res.set_header("Cache-Control", "no-store");
            if (req.has_param("id")) {
                const auto id = req.get_param_value("id");
                {
                    std::lock_guard<std::mutex> lk(trace_mutex);
                    for (const auto & t : request_traces) {
                        if (t.id == id) {
                            reply(res, trace_detail_json(t));
                            return;
                        }
                    }
                }
                if (g_request_store && g_request_store->is_enabled()) {
                    if (auto det = g_request_store->get_detail(id)) {
                        reply(res, *det);
                        return;
                    }
                }
                reply(res, error_body(HttpError(404, "request record not found", "not_found", "id")), 404);
                return;
            }
            size_t offset = 0;
            size_t limit = 50;
            if (req.has_param("offset")) offset = static_cast<size_t>(std::max(0, std::atoi(req.get_param_value("offset").c_str())));
            if (req.has_param("limit")) limit = static_cast<size_t>(std::clamp(std::atoi(req.get_param_value("limit").c_str()), 1, 200));
            const std::string state_f = req.has_param("state") ? req.get_param_value("state") : "";
            const std::string search_q = req.has_param("q") ? req.get_param_value("q") : "";

            bool loaded = false;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                loaded = static_cast<bool>(active_session);
            }

            std::vector<json> active_items;
            std::unordered_set<std::string> active_ids;
            {
                std::lock_guard<std::mutex> lk(trace_mutex);
                for (const auto & t : request_traces) {
                    if (true) {
                        if (!state_f.empty() && state_f != "all" && t.state != state_f) continue;
                        if (!search_q.empty() && !contains_icase(t.id, search_q) && !contains_icase(t.model_name, search_q)) continue;
                        active_items.push_back(trace_summary_json(t));
                        active_ids.insert(t.id);
                    }
                }
            }

            json arr = json::array();
            size_t total = active_items.size();
            size_t storage_bytes = 0;
            if (g_request_store && g_request_store->is_enabled()) {
                const auto qr = g_request_store->query(0, offset + limit + active_items.size(), state_f, search_q);
                total = active_items.size() + qr.total;
                storage_bytes = qr.storage_bytes;
                std::vector<json> merged = std::move(active_items);
                for (const auto & item : qr.items) {
                    const std::string iid = item.value("id", std::string{});
                    if (active_ids.contains(iid)) { --total; continue; }
                    merged.push_back(item);
                }
                for (size_t i = offset; i < merged.size() && arr.size() < limit; ++i) {
                    arr.push_back(std::move(merged[i]));
                }
            } else {
                for (size_t i = offset; i < active_items.size() && arr.size() < limit; ++i) {
                    arr.push_back(std::move(active_items[i]));
                }
            }

            reply(res, {
                {"loaded", loaded},
                {"switching", switching.load()},
                {"total", total},
                {"offset", offset},
                {"limit", limit},
                {"persisted", g_request_store && g_request_store->is_enabled()},
                {"storage_bytes", storage_bytes},
                {"storage_dir", g_request_store ? g_request_store->dir() : std::string{}},
                {"telemetry_level", telemetry_level()},
                {"vision_loaded", g_vision_encoder.is_loaded()},
                {"requests", std::move(arr)}
            });
        });
        server.Get("/metrics", [&](const auto &, auto & res) {
            auto metrics = resources.snapshot();
            std::shared_ptr<ServeSession> session;
            std::string cur_path;
            std::string cur_name;
            std::string tgt_name;
            std::string sw_err;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                session = active_session;
                cur_path = active_model_path;
                cur_name = active_model_name;
                tgt_name = switch_target_name;
                sw_err = switch_error;
            }
            const bool loaded = static_cast<bool>(session);
            metrics["model"] = opts.model_id;
            metrics["loaded"] = loaded;
            metrics["model_switch"] = {
                {"switching", switching.load()},
                {"loaded", loaded},
                {"active_path", cur_path},
                {"active_name", cur_name},
                {"target_name", tgt_name},
                {"error", sw_err}
            };
            metrics["uptime_sec"] = std::max<int64_t>(0, std::time(nullptr) - started);
            metrics["auth"] = {{"enabled", auth_enabled}, {"exempt_local", auth_exempt_local}};
            metrics["recent_requests"] = recent_requests_snapshot();
            metrics["vision"] = {
                {"loaded", g_vision_encoder.is_loaded()},
                {"mmproj_path", g_vision_encoder.path()},
                {"vram_resident_bytes", 0}
            };
            metrics["request_store"] = {
                {"enabled", g_request_store && g_request_store->is_enabled()},
                {"dir", g_request_store ? g_request_store->dir() : std::string{}},
                {"persisted_count", g_request_store ? g_request_store->persisted_count() : 0},
                {"storage_bytes", g_request_store ? g_request_store->storage_bytes() : 0},
                {"avg_flush_ms", g_request_store ? g_request_store->avg_flush_ms() : 0.0}
            };

            if (session) {
                const auto vram = session->gpu_memory_bytes();
                metrics["gpu"] = {{"name", session->gpu_name()},
                                  {"total_bytes", vram ? json(vram) : json(nullptr)},
                                  {"allocated_bytes", vram ? json(session->vram_mib() * uint64_t(1048576)) : json(nullptr)}};
                metrics["backend"] = session->backend();
                const auto speed = session->inference_speed();
                const auto rates = [](const InferenceRates & sample) {
                    return json{{"prefill", sample.prefill ? json(*sample.prefill) : json(nullptr)},
                                {"decode", sample.decode ? json(*sample.decode) : json(nullptr)}};
                };
                json averages = json::object();
                for (size_t i = 0; i < speed.windows.size(); ++i) {
                    const auto window = speed.windows[i];
                    auto average = rates(speed.averages[i]);
                    average["requests"] = std::min(window, speed.completed_requests);
                    averages[std::to_string(window)] = std::move(average);
                }
                const char * phase = "idle";
                if (speed.phase == InferencePhase::prefill) phase = "prefill";
                if (speed.phase == InferencePhase::decode) phase = "decode";
                metrics["speed"] = {{"phase", phase}, {"live", rates(speed.live)},
                                    {"averages", std::move(averages)}};
                metrics["generating"] = speed.phase != InferencePhase::idle;
                metrics["waiting_requests"] = session->waiting_requests();
                const auto sm = session->session_metrics();
                json slots_json = json::array();
                for (const auto & sl : sm.slots) {
                    slots_json.push_back({{"id", sl.id}, {"tokens", sl.tokens},
                                          {"checkpoints", sl.checkpoints}, {"active", sl.active}});
                }
                metrics["session"] = {
                    {"max_ctx", sm.max_ctx},
                    {"batch", sm.batch},
                    {"mtp_enabled", sm.mtp_enabled},
                    {"cache_slots_total", sm.cache_slots_total},
                    {"cache_slots_used", sm.cache_slots_used},
                    {"active_slot", sm.active_slot},
                    {"active_context_tokens", sm.active_context_tokens},
                    {"active_checkpoints", sm.active_checkpoints},
                    {"vram_cache_slots", sm.vram_cache_slots},
                    {"moe_hits", sm.moe_hits},
                    {"moe_total", sm.moe_total},
                    {"total_requests", sm.total_requests},
                    {"total_prompt_tokens", sm.total_prompt_tokens},
                    {"total_cached_tokens", sm.total_cached_tokens},
                    {"total_completion_tokens", sm.total_completion_tokens},
                    {"slots", std::move(slots_json)}
                };
            } else {
                metrics["gpu"] = {{"name", nullptr}, {"total_bytes", nullptr}, {"allocated_bytes", nullptr}};
                metrics["backend"] = initial_backend;
                metrics["speed"] = nullptr;
                metrics["generating"] = false;
                metrics["waiting_requests"] = 0;
                metrics["session"] = json::object();
            }
            res.set_header("Cache-Control", "no-store");
            reply(res, metrics);
        });
        server.Get("/health", [](const auto &, auto & res) { reply(res, {{"status", "ok"}}); });
        auto model_info = [&]() -> json {
            return {{"id", opts.model_id}, {"object", "model"}, {"created", started}, {"owned_by", "local"}};
        };
        server.Get("/v1/models", [&](const auto &, auto & res) {
            reply(res, {{"object", "list"}, {"data", json::array({model_info()})}});
        });
        server.Get(R"(/v1/models/(.+))", [&](const auto & req, auto & res) {
            if (req.matches[1] == opts.model_id) reply(res, model_info());
            else reply(res, error_body(HttpError(404, "requested model is unavailable", "model_not_found")), 404);
        });
        ResponseStore response_store(256);

        server.Get(R"(/v1/responses/([^/]+))", [&](const auto & req, auto & res) {
            const std::string rid = req.matches[1];
            const auto rec = response_store.get(rid);
            if (!rec) {
                reply(res, error_body(HttpError(404, "response not found", "response_not_found")), 404);
                return;
            }
            reply(res, rec->response_json);
        });

        server.Delete(R"(/v1/responses/([^/]+))", [&](const auto & req, auto & res) {
            const std::string rid = req.matches[1];
            if (!response_store.erase(rid)) {
                reply(res, error_body(HttpError(404, "response not found", "response_not_found")), 404);
                return;
            }
            reply(res, {{"id", rid}, {"object", "response"}, {"deleted", true}});
        });

        server.Post("/v1/responses", [&](const auto & req, auto & res) {
            const auto now = std::time(nullptr);
            const double req_start_mono = mono_now_s();
            const auto id = "resp-" + std::to_string(started) + "-" + std::to_string(++request_id);
            RequestTrace initial_trace;
            initial_trace.id = id;
            initial_trace.path = req.path;
            initial_trace.state = "queued";
            initial_trace.started_at = now;
            initial_trace.started_mono_s = req_start_mono;
            set_capped(initial_trace.input, initial_trace.input_truncated, req.body);
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                initial_trace.model_name = active_model_name;
            }
            trace_create(std::move(initial_trace));

            try {
                if (switching.load()) {
                    throw HttpError(503, "model is currently switching or loading", "model_switching");
                }
                auto session_lock = std::make_shared<std::shared_lock<std::shared_mutex>>(session_rw_mutex);
                std::shared_ptr<ServeSession> session;
                std::shared_ptr<const ChatMarkers> marker;
                std::string cur_model_name;
                {
                    std::lock_guard<std::mutex> lk(state_mutex);
                    session = active_session;
                    marker = active_markers;
                    cur_model_name = active_model_name;
                }
                if (switching.load() || !session || !marker) {
                    throw HttpError(503, "model is currently unloaded or switching", "model_unavailable");
                }
                const auto req_json = json::parse(req.body, nullptr, false);
                if (!req_json.is_object()) invalid("request body must be a JSON object");
                auto prep = prepare_responses_request(req_json, opts.model_id, response_store);

                if (prep.stream) {
                    res.set_header("Cache-Control", "no-cache");
                    res.set_header("X-Accel-Buffering", "no");
                    res.set_chunked_content_provider("text/event-stream", [
                            session = std::move(session), marker = std::move(marker),
                            session_lock = std::move(session_lock), &response_store,
                            model_id = opts.model_id, cur_model_name, id, now, req_start_mono,
                            max_ctx = opts.inference.max_ctx, prep = std::move(prep)
                        ](size_t, httplib::DataSink & sink) mutable {
                        try {
                            auto last_event = std::chrono::steady_clock::now();
                            auto outcome = execute_responses_request(
                                session, marker, session_lock, response_store,
                                model_id, cur_model_name, id, static_cast<int64_t>(now),
                                req_start_mono, max_ctx, std::move(prep), true,
                                [&](const json & ev) {
                                    last_event = std::chrono::steady_clock::now();
                                    const std::string ev_type = string_field(ev, "type", "message");
                                    const std::string frame = "event: " + ev_type + "\ndata: " + serialize(ev) + "\n\n";
                                    return sink.write(frame.data(), frame.size());
                                },
                                [&]() {
                                    if (!sink.is_writable()) return false;
                                    if (std::chrono::steady_clock::now() - last_event >= std::chrono::seconds(15)) {
                                        constexpr std::string_view keepalive = ": keep-alive\n\n";
                                        last_event = std::chrono::steady_clock::now();
                                        return sink.write(keepalive.data(), keepalive.size());
                                    }
                                    return true;
                                });
                            if (!outcome.cancelled) {
                                send_event(sink, "[DONE]");
                            }
                        } catch (const HttpError & e) {
                            if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
                            trace_update(id, [&](RequestTrace & t) {
                                t.state = "error";
                                t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                                t.error_message = e.what();
                            });
                            persist_trace_by_id(id);
                            json ev = {{"type", "response.failed"}, {"error", error_body(e)["error"]}};
                            const std::string frame = "event: response.failed\ndata: " + serialize(ev) + "\n\n";
                            sink.write(frame.data(), frame.size());
                        } catch (const std::exception & e) {
                            std::fprintf(stderr, "Responses SSE failed: %s\n", e.what());
                            if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
                            trace_update(id, [&](RequestTrace & t) {
                                t.state = "error";
                                t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                                t.error_message = e.what();
                            });
                            persist_trace_by_id(id);
                            json ev = {{"type", "response.failed"}, {"error", {{"message", e.what()}, {"type", "server_error"}, {"code", "inference_error"}}}};
                            const std::string frame = "event: response.failed\ndata: " + serialize(ev) + "\n\n";
                            sink.write(frame.data(), frame.size());
                        }
                        sink.done();
                        return true;
                    });
                    return;
                }

                auto outcome = execute_responses_request(
                    std::move(session), std::move(marker), std::move(session_lock), response_store,
                    opts.model_id, cur_model_name, id, static_cast<int64_t>(now),
                    req_start_mono, opts.inference.max_ctx, std::move(prep), false,
                    {}, []() { return true; });
                if (outcome.cancelled) {
                    res.status = 499;
                    return;
                }
                res.set_content(serialize(outcome.response_obj), "application/json; charset=utf-8");
            } catch (const HttpError & e) {
                if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
                trace_update(id, [&](RequestTrace & t) {
                    t.state = "error";
                    t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                    t.error_message = e.what();
                });
                persist_trace_by_id(id);
                reply(res, error_body(e), e.status);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "Responses inference failed: %s\n", e.what());
                if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
                trace_update(id, [&](RequestTrace & t) {
                    t.state = "error";
                    t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                    t.error_message = e.what();
                });
                persist_trace_by_id(id);
                reply(res, error_body(HttpError(500, "inference failed", "inference_error")), 500);
            }
        });

        server.WebSocket("/v1/responses", [&](const httplib::Request & req, httplib::ws::WebSocket & ws) {
            std::mutex ws_send_mu;
            auto ws_send = [&](const json & ev) -> bool {
                std::lock_guard<std::mutex> lk(ws_send_mu);
                if (!ws.is_open()) return false;
                return ws.send(serialize(ev));
            };
            auto ws_error = [&](int status, const std::string & msg, const char * code) {
                ws_send({{"type", "error"}, {"status", status},
                         {"error", {{"message", msg}, {"type", status >= 500 ? "server_error" : "invalid_request_error"}, {"code", code}}}});
            };

            std::deque<std::string> pending_msgs;
            std::mutex pending_mu;
            ws.set_read_timeout(0, 100000); // 100ms timeout to allow clean cancellation and loop exit

            while (ws.is_open()) {
                std::string raw_msg;
                bool has_pending = false;
                {
                    std::lock_guard<std::mutex> lk(pending_mu);
                    if (!pending_msgs.empty()) {
                        raw_msg = std::move(pending_msgs.front());
                        pending_msgs.pop_front();
                        has_pending = true;
                    }
                }
                if (!has_pending) {
                    const auto rr = ws.read(raw_msg);
                    if (rr == httplib::ws::ReadResult::Fail) break;
                    if (rr == httplib::ws::ReadResult::Timeout) continue;
                    if (rr == httplib::ws::ReadResult::Binary) {
                        ws_error(400, "binary frames are not supported on /v1/responses", "invalid_frame");
                        continue;
                    }
                }

                const auto frame = json::parse(raw_msg, nullptr, false);
                if (!frame.is_object()) {
                    ws_error(400, "WebSocket message must be a JSON object", "invalid_json");
                    continue;
                }
                const std::string ev_type = string_field(frame, "type", "response.create");
                if (ev_type == "response.cancel") {
                    continue; // No active response right now
                }
                if (ev_type == "ping") {
                    ws_send({{"type", "pong"}});
                    continue;
                }
                if (ev_type != "response.create") {
                    ws_error(400, "unsupported event type: " + ev_type, "unsupported_event");
                    continue;
                }

                const auto now = std::time(nullptr);
                const double req_start_mono = mono_now_s();
                const auto id = "resp-" + std::to_string(started) + "-" + std::to_string(++request_id);
                RequestTrace initial_trace;
                initial_trace.id = id;
                initial_trace.path = req.path + " (ws)";
                initial_trace.state = "queued";
                initial_trace.started_at = now;
                initial_trace.started_mono_s = req_start_mono;
                set_capped(initial_trace.input, initial_trace.input_truncated, raw_msg);
                {
                    std::lock_guard<std::mutex> lk(state_mutex);
                    initial_trace.model_name = active_model_name;
                }
                trace_create(std::move(initial_trace));

                std::atomic<bool> cancel_flag{false};
                std::atomic<bool> stop_reader{false};
                std::thread reader_thread([&]() {
                    while (!stop_reader.load() && ws.is_open()) {
                        std::string next_msg;
                        const auto rr = ws.read(next_msg);
                        if (rr == httplib::ws::ReadResult::Fail) {
                            cancel_flag.store(true);
                            break;
                        }
                        if (rr == httplib::ws::ReadResult::Timeout) continue;
                        if (rr == httplib::ws::ReadResult::Text) {
                            const auto ctrl = json::parse(next_msg, nullptr, false);
                            if (ctrl.is_object() && string_field(ctrl, "type") == "response.cancel") {
                                cancel_flag.store(true);
                            } else if (ctrl.is_object() && string_field(ctrl, "type") == "ping") {
                                ws_send({{"type", "pong"}});
                            } else {
                                bool dropped = false;
                                {
                                    std::lock_guard<std::mutex> lk(pending_mu);
                                    if (pending_msgs.size() < 8) pending_msgs.push_back(std::move(next_msg));
                                    else dropped = true;
                                }
                                if (dropped) ws_error(429, "too many pending messages", "backpressure");
                            }
                        }
                    }
                });

                try {
                    if (switching.load()) {
                        throw HttpError(503, "model is currently switching or loading", "model_switching");
                    }
                    auto session_lock = std::make_shared<std::shared_lock<std::shared_mutex>>(session_rw_mutex);
                    std::shared_ptr<ServeSession> session;
                    std::shared_ptr<const ChatMarkers> marker;
                    std::string cur_model_name;
                    {
                        std::lock_guard<std::mutex> lk(state_mutex);
                        session = active_session;
                        marker = active_markers;
                        cur_model_name = active_model_name;
                    }
                    if (switching.load() || !session || !marker) {
                        throw HttpError(503, "model is currently unloaded or switching", "model_unavailable");
                    }
                    // Support both flat {"type":"response.create", "input":...} and nested {"response":{...}}
                    const json & payload = (frame.contains("response") && frame["response"].is_object())
                        ? frame["response"] : frame;
                    auto prep = prepare_responses_request(payload, opts.model_id, response_store);
                    prep.stream = true;
                    auto outcome = execute_responses_request(
                        std::move(session), std::move(marker), std::move(session_lock), response_store,
                        opts.model_id, cur_model_name, id, static_cast<int64_t>(now),
                        req_start_mono, opts.inference.max_ctx, std::move(prep), true,
                        ws_send, [&]() { return !cancel_flag.load() && ws.is_open(); });
                    if (outcome.cancelled && ws.is_open()) {
                        ws_send({{"type", "response.cancelled"}, {"response_id", id}});
                    }
                } catch (const HttpError & e) {
                    if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
                    trace_update(id, [&](RequestTrace & t) {
                        t.state = "error";
                        t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                        t.error_message = e.what();
                    });
                    persist_trace_by_id(id);
                    ws_error(e.status, e.what(), e.code);
                } catch (const std::exception & e) {
                    std::fprintf(stderr, "Responses WS inference failed: %s\n", e.what());
                    if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
                    trace_update(id, [&](RequestTrace & t) {
                        t.state = "error";
                        t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                        t.error_message = e.what();
                    });
                    persist_trace_by_id(id);
                    ws_error(500, e.what(), "inference_error");
                }
                stop_reader.store(true);
                if (reader_thread.joinable()) reader_thread.join();
            }
        });

        server.Post("/v1/chat/completions", [&](const auto & req, auto & res) {
            const auto now = std::time(nullptr);
            const double req_start_mono = mono_now_s();
            const auto id = "chatcmpl-" + std::to_string(started) + "-" + std::to_string(++request_id);
            RequestTrace initial_trace;
            initial_trace.id = id;
            initial_trace.path = req.path;
            initial_trace.state = "queued";
            initial_trace.started_at = now;
            initial_trace.started_mono_s = req_start_mono;
            set_capped(initial_trace.input, initial_trace.input_truncated, req.body);
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                initial_trace.model_name = active_model_name;
            }
            trace_create(std::move(initial_trace));

            try {
                if (switching.load()) {
                    throw HttpError(503, "model is currently switching or loading", "model_switching");
                }
                auto session_lock = std::make_shared<std::shared_lock<std::shared_mutex>>(session_rw_mutex);
                std::shared_ptr<ServeSession> session;
                std::shared_ptr<const ChatMarkers> marker;
                std::string cur_model_name;
                {
                    std::lock_guard<std::mutex> lk(state_mutex);
                    session = active_session;
                    marker = active_markers;
                    cur_model_name = active_model_name;
                }
                if (switching.load() || !session || !marker) {
                    throw HttpError(503, "model is currently unloaded or switching", "model_unavailable");
                }
                auto chat = parse_request(req.body, opts.model_id, opts.inference.max_ctx, session->tokenizer(), *marker, session.get());
                trace_update(id, [&](RequestTrace & t) {
                    t.model_name = cur_model_name;
                    t.stream = chat.stream;
                    t.thinking = chat.thinking;
                    t.prompt_tokens = static_cast<int32_t>(chat.prompt.tokens.size());
                    t.has_vision = chat.prompt.has_vision;
                    t.vision_tokens = chat.mm_stats.vision_tokens;
                });
                if (const char * dump = std::getenv("QWEN4_DUMP_PROMPT")) {
                    if (std::FILE * f = std::fopen(dump, "w")) {
                        for (size_t i = 0; i < chat.prompt.tokens.size(); ++i) {
                            std::fprintf(f, i ? ",%d" : "%d", chat.prompt.tokens[i]);
                        }
                        std::fclose(f);
                    }
                }
                json base = {{"id", id}, {"created", now}, {"model", opts.model_id}};
                if (chat.stream) {
                    stream_chat(std::move(session), std::move(marker), std::move(session_lock),
                                std::move(chat), std::move(base), id, req_start_mono, res);
                    return;
                }
                ChatOutput output(session->tokenizer(), *marker, chat, id);
                using Clock = std::chrono::steady_clock;
                const auto gen_start = Clock::now();
                const double ns_queue_s = std::max(0.0, mono_now_s() - req_start_mono);
                if (g_resources_ptr) g_resources_ptr->begin_request_trace(req_start_mono);
                trace_update(id, [&](RequestTrace & t) {
                    t.state = "generating";
                    t.queue_s = ns_queue_s;
                });
                bool first_tok_seen = false;
                std::optional<double> first_tok_s;
                const auto result = session->generate(
                    chat.prompt, chat.generate, [&](int32_t token) {
                        if (!first_tok_seen) {
                            first_tok_seen = true;
                            first_tok_s = std::max(0.0, mono_now_s() - req_start_mono);
                            trace_update(id, [&](RequestTrace & t) { t.first_token_s = first_tok_s; });
                        }
                        return output.token(token);
                    },
                    [&] { return !req.is_connection_closed(); });
                const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - gen_start).count();
                const auto speed = session->inference_speed();
                const auto fin = result.finish == FinishReason::cancelled
                    ? std::string("cancelled")
                    : std::string(finish_reason(result, output));
                log_usage(opts.model_id, false, chat.thinking, result, fin, elapsed_ms, speed);
                if (result.finish == FinishReason::cancelled) {
                    trace_update(id, [&](RequestTrace & t) {
                        t.state = "cancelled";
                        t.finish = "cancelled";
                        t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                        t.elapsed_ms = elapsed_ms;
                        t.prompt_tokens = result.prompt_tokens;
                        t.cached_tokens = result.cached_tokens;
                        t.completion_tokens = result.completion_tokens;
                        const json ts = g_resources_ptr ? g_resources_ptr->finish_request_trace() : json::array();
                        const json hw = g_resources_ptr ? g_resources_ptr->snapshot() : json::object();
                        t.telemetry = build_request_telemetry(result, chat, ns_queue_s, first_tok_s,
                                                              t.wallclock_s.value_or(0.0), session.get(), hw, ts);
                    });
                    persist_trace_by_id(id);
                    res.status = 499;
                    return;
                }
                output.finish(result.finish);
                json message = {{"role", "assistant"}, {"content", output.content}};
                if (!output.tool_calls.empty()) {
                    if (message["content"] == "") message["content"] = nullptr;
                    message["tool_calls"] = output.tool_calls;
                }
                if (!output.reasoning.empty()) message["reasoning_content"] = output.reasoning;
                base["object"] = "chat.completion";
                base["choices"] = json::array({{
                    {"index", 0}, {"message", std::move(message)}, {"finish_reason", fin}
                }});
                base["usage"] = usage(result);
                const std::string body_str = serialize(base);
                const auto & last = speed.averages.front();
                trace_update(id, [&](RequestTrace & t) {
                    t.state = "completed";
                    t.finish = fin;
                    t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                    t.first_token_s = first_tok_s;
                    t.elapsed_ms = elapsed_ms;
                    t.prefill_tps = last.prefill;
                    t.decode_tps = last.decode;
                    t.prompt_tokens = result.prompt_tokens;
                    t.cached_tokens = result.cached_tokens;
                    t.completion_tokens = result.completion_tokens;
                    set_capped(t.output, t.output_truncated, output.content);
                    set_capped(t.reasoning, t.reasoning_truncated, output.reasoning);
                    set_capped(t.response, t.response_truncated, body_str);
                    const json ts = g_resources_ptr ? g_resources_ptr->finish_request_trace() : json::array();
                    const json hw = g_resources_ptr ? g_resources_ptr->snapshot() : json::object();
                    t.telemetry = build_request_telemetry(result, chat, ns_queue_s, first_tok_s,
                                                          t.wallclock_s.value_or(0.0), session.get(), hw, ts);
                });
                persist_trace_by_id(id);
                res.set_content(body_str, "application/json; charset=utf-8");
            } catch (const HttpError & e) {
                if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
                trace_update(id, [&](RequestTrace & t) {
                    t.state = "error";
                    t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                    t.error_message = e.what();
                });
                persist_trace_by_id(id);
                reply(res, error_body(e), e.status);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "Inference failed: %s\n", e.what());
                watchdog_device_oom(e.what());
                if (g_resources_ptr) (void)g_resources_ptr->finish_request_trace();
                trace_update(id, [&](RequestTrace & t) {
                    t.state = "error";
                    t.wallclock_s = std::max(0.0, mono_now_s() - req_start_mono);
                    t.error_message = e.what();
                });
                persist_trace_by_id(id);
                reply(res, error_body(HttpError(500, "inference failed", "inference_error")), 500);
            }
        });
        if (!server.bind_to_port(opts.host, opts.port)) throw std::runtime_error("could not bind the HTTP port");
        std::fprintf(stderr, "Qwen4 server listening on %s:%d with model %s (%s, context %d)\n",
                     opts.host.c_str(), opts.port, opts.model_id.c_str(), initial_backend.c_str(),
                     opts.inference.max_ctx);
        return server.listen_after_bind() ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Server error: %s\n", e.what());
        return 1;
    }
}
