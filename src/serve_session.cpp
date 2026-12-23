#include "serve_session.hpp"

#include "quant.hpp"
#include "runtime_env.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cstring>
#include <omp.h>
#include <random>
#include <span>
#include <stdexcept>

namespace qwen4 {

namespace {

using Clock = std::chrono::steady_clock;

double tokens_per_second(int32_t tokens, Clock::time_point started) {
    const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
    return tokens / std::max(seconds, 1e-9);
}

class Sampler {
public:
    explicit Sampler(const GenerateOptions & options)
        : options_(options), rng_(options.seed ? *options.seed : std::random_device{}()) {
        if (options.frequency_penalty != 0.0 || options.presence_penalty != 0.0) {
            counts_.resize(VOCAB_SIZE);
        }
    }

    bool plain_greedy() const { return options_.temperature == 0.0 && counts_.empty(); }

    void accept(int32_t id) {
        if (!counts_.empty()) ++counts_[id];
    }

    int32_t sample(const std::vector<float> & logits) {
        int32_t best = -1;
        double maximum = -INFINITY;
        find_max(logits, best, maximum);
        if (best < 0) throw std::runtime_error("the model returned no finite token scores");
        if (options_.temperature == 0.0) return best;

        if (options_.top_p < 1.0) {
            double kept_total = 0.0;
            const auto tokens = select_top_p_exact(logits, maximum, kept_total);
            double choice = std::generate_canonical<double, 53>(rng_) * kept_total;
            for (const auto & token : tokens) {
                choice -= token.weight;
                if (choice < 0.0) return token.id;
            }
            return tokens.back().id;
        }

        // top_p >= 1.0: fast threshold pass + exact upper-bound certification on the drawn u.
        double total_kept = 0.0;
        size_t n_skipped = 0;
        gather_thresholded(logits, maximum, total_kept, n_skipped);
        const double tail_ub = static_cast<double>(n_skipped) * THRESH_W_UB;
        const double u = std::generate_canonical<double, 53>(rng_);
        const double target_lo = u * total_kept;
        const double target_hi = u * (total_kept + tail_ub);
        double prefix = 0.0;
        for (const auto & token : candidates_) {
            const double next_prefix = prefix + token.weight;
            if (target_lo < next_prefix) {
                // Certified identical to full-vocab iff both lo and hi land in this token's interval.
                if (target_hi < next_prefix) return token.id;
                break;
            }
            prefix = next_prefix;
        }
        // Fallback: exact full-vocab scan reusing the exact same random draw u.
        double full_total = 0.0;
        gather_full(logits, maximum, full_total);
        double choice = u * full_total;
        for (const auto & token : candidates_) {
            choice -= token.weight;
            if (choice < 0.0) return token.id;
        }
        return candidates_.back().id;
    }

    // Build normalized distribution under current temperature / top_p / penalties.
    // Only entries in support are written to probs; caller clears them via clear_support().
    void build_distribution(const std::vector<float> & logits,
                            std::vector<double> & probs,
                            std::vector<int32_t> & support) {
        support.clear();
        int32_t best = -1;
        double maximum = -INFINITY;
        find_max(logits, best, maximum);
        if (best < 0) throw std::runtime_error("the model returned no finite token scores");
        if (options_.temperature == 0.0) {
            probs[best] = 1.0;
            support.push_back(best);
            return;
        }
        double total = 0.0;
        std::span<WeightedToken> tokens;
        if (options_.top_p < 1.0) {
            tokens = select_top_p_exact(logits, maximum, total);
        } else {
            gather_full(logits, maximum, total);
            tokens = std::span<WeightedToken>(candidates_.data(), candidates_.size());
        }
        const double inv_total = total > 0.0 ? (1.0 / total) : 0.0;
        support.reserve(tokens.size());
        for (const auto & token : tokens) {
            probs[token.id] = token.weight * inv_total;
            support.push_back(token.id);
        }
    }

    static void clear_support(std::vector<double> & probs, std::vector<int32_t> & support) {
        for (int32_t id : support) probs[id] = 0.0;
        support.clear();
    }

    double uniform01() { return std::generate_canonical<double, 53>(rng_); }

    int32_t sample_from_support(const std::vector<double> & probs, const std::vector<int32_t> & support) {
        double choice = uniform01();
        for (int32_t id : support) {
            choice -= probs[id];
            if (choice < 0.0) return id;
        }
        return support.back();
    }

    // Lossless speculative rejection residual: norm(max(0, p - q)).
    int32_t sample_residual(const std::vector<double> & p, const std::vector<int32_t> & p_support,
                            const std::vector<double> & q) {
        double total = 0.0;
        for (int32_t id : p_support) {
            const double diff = p[id] - q[id];
            if (diff > 0.0) total += diff;
        }
        if (total <= 0.0) return sample_from_support(p, p_support);
        double choice = uniform01() * total;
        int32_t last_pos = p_support.back();
        for (int32_t id : p_support) {
            const double diff = p[id] - q[id];
            if (diff > 0.0) {
                last_pos = id;
                choice -= diff;
                if (choice < 0.0) return id;
            }
        }
        return last_pos;
    }

private:
    struct WeightedToken {
        double weight;
        int32_t id;
    };
    static constexpr double THRESH_LOGITS = 28.0;
    // Strict upper bound on exp(-28.0) (~6.9144e-13).
    static constexpr double THRESH_W_UB = 6.914400106940203e-13;

    double adjusted_logit(const std::vector<float> & logits, int32_t id) const {
        double value = logits[id];
        if (!counts_.empty() && counts_[id] > 0) {
            value -= options_.presence_penalty + options_.frequency_penalty * counts_[id];
        }
        return value;
    }

    void find_max(const std::vector<float> & logits, int32_t & best, double & maximum) const {
        best = -1;
        maximum = -INFINITY;
        if (counts_.empty()) {
            for (int32_t id = 0; id < VOCAB_SIZE; ++id) {
                const float v = logits[id];
                if (std::isfinite(v) && static_cast<double>(v) > maximum) {
                    best = id;
                    maximum = static_cast<double>(v);
                }
            }
        } else {
            for (int32_t id = 0; id < VOCAB_SIZE; ++id) {
                const double value = adjusted_logit(logits, id);
                if (std::isfinite(value) && value > maximum) {
                    best = id;
                    maximum = value;
                }
            }
        }
    }

    void gather_thresholded(const std::vector<float> & logits, double maximum,
                            double & total_kept, size_t & n_skipped) {
        const double inv_temp = 1.0 / options_.temperature;
        const double thresh = maximum - THRESH_LOGITS * options_.temperature;
        candidates_.clear();
        total_kept = 0.0;
        n_skipped = 0;
        if (counts_.empty()) {
            // Round thresh_f down so every token with double(v) >= thresh is strictly kept,
            // and every skipped finite token strictly has (double(v) - maximum) / temp < -28.0.
            const float thresh_f = std::nextafter(static_cast<float>(thresh), -INFINITY);
            for (int32_t id = 0; id < VOCAB_SIZE; ++id) {
                const float v = logits[id];
                if (!std::isfinite(v)) continue;
                if (v >= thresh_f) {
                    const double w = std::exp((static_cast<double>(v) - maximum) * inv_temp);
                    candidates_.push_back({w, id});
                    total_kept += w;
                } else {
                    ++n_skipped;
                }
            }
        } else {
            for (int32_t id = 0; id < VOCAB_SIZE; ++id) {
                const double value = adjusted_logit(logits, id);
                if (!std::isfinite(value)) continue;
                if (value >= thresh) {
                    const double w = std::exp((value - maximum) * inv_temp);
                    candidates_.push_back({w, id});
                    total_kept += w;
                } else {
                    ++n_skipped;
                }
            }
        }
    }

    void gather_full(const std::vector<float> & logits, double maximum, double & total) {
        const double inv_temp = 1.0 / options_.temperature;
        candidates_.clear();
        total = 0.0;
        if (counts_.empty()) {
            for (int32_t id = 0; id < VOCAB_SIZE; ++id) {
                const float v = logits[id];
                if (!std::isfinite(v)) continue;
                const double w = std::exp((static_cast<double>(v) - maximum) * inv_temp);
                candidates_.push_back({w, id});
                total += w;
            }
        } else {
            for (int32_t id = 0; id < VOCAB_SIZE; ++id) {
                const double value = adjusted_logit(logits, id);
                if (!std::isfinite(value)) continue;
                const double w = std::exp((value - maximum) * inv_temp);
                candidates_.push_back({w, id});
                total += w;
            }
        }
    }

    static size_t run_top_p_selection(std::span<WeightedToken> tokens, double cutoff, double & kept_sum) {
        const auto higher = [](const auto & a, const auto & b) {
            if (a.weight != b.weight) return a.weight > b.weight;
            return a.id < b.id;
        };
        kept_sum = 0.0;
        size_t keep = 0;
        constexpr size_t first_block = 64;
        size_t block = first_block;
        do {
            const size_t end = std::min(keep + block, tokens.size());
            auto first = tokens.begin() + keep;
            auto middle = tokens.begin() + end;
            if (block == first_block) {
                std::partial_sort(first, middle, tokens.end(), higher);
            } else {
                if (middle != tokens.end()) std::nth_element(first, middle, tokens.end(), higher);
                std::sort(first, middle, higher);
            }
            do {
                kept_sum += tokens[keep++].weight;
            } while (keep < end && kept_sum < cutoff);
            block *= 8;
        } while (keep < tokens.size() && kept_sum < cutoff);
        return keep;
    }

    // Mathematically exact top_p selection: fast thresholded path certified by tail mass upper bound,
    // with automatic fallback to exact full-vocab scan whenever the skipped tail could alter the cutoff.
    std::span<WeightedToken> select_top_p_exact(const std::vector<float> & logits,
                                                double maximum, double & kept_sum) {
        double total_kept = 0.0;
        size_t n_skipped = 0;
        gather_thresholded(logits, maximum, total_kept, n_skipped);
        const double tail_ub = static_cast<double>(n_skipped) * THRESH_W_UB;
        const double cutoff_lo = options_.top_p * total_kept;
        const double cutoff_hi = options_.top_p * (total_kept + tail_ub);
        std::span<WeightedToken> tokens(candidates_.data(), candidates_.size());
        const size_t keep = run_top_p_selection(tokens, cutoff_lo, kept_sum);
        // Certified identical to full-vocab top_p iff:
        //  (1) kept_sum >= cutoff_hi (so adding the skipped tail to Z cannot include token `keep`), AND
        //  (2) tokens[keep - 1].weight >= THRESH_W_UB (no skipped token can outrank any kept token).
        // Note: kept_sum - tokens[keep - 1].weight < cutoff_lo <= cutoff_exact is already guaranteed by the loop.
        if (keep > 0 && kept_sum >= cutoff_hi && tokens[keep - 1].weight >= THRESH_W_UB) {
            return tokens.first(keep);
        }
        double full_total = 0.0;
        gather_full(logits, maximum, full_total);
        std::span<WeightedToken> full_tokens(candidates_.data(), candidates_.size());
        const size_t full_keep = run_top_p_selection(full_tokens, options_.top_p * full_total, kept_sum);
        return full_tokens.first(full_keep);
    }


    const GenerateOptions & options_;
    std::mt19937_64 rng_;
    std::vector<int32_t> counts_;
    std::vector<WeightedToken> candidates_;
};

} // namespace

ServeSession::ServeSession(const ServeOptions & opts)
    : logits_(VOCAB_SIZE), max_ctx_(opts.max_ctx), batch_(opts.batch),
      threads_(opts.threads), mtp_enabled_(opts.mtp) {
    std::string error;
    if (!model_.load(opts.model_path, error, opts.mtp)) throw std::runtime_error(error);
    const int available_threads = std::max(1, omp_get_num_procs());
#ifdef QWEN4_ENABLE_SYCL
    if (opts.device != "cpu") {
        if (Qwen4GpuEngine::is_available()) {
            GpuOptions gpu_opts;
            gpu_opts.max_ctx = opts.max_ctx;
            gpu_opts.max_batch = opts.mtp ? std::max(opts.batch, 2) : opts.batch;
            gpu_opts.qsa_ctx = opts.qsa_ctx;
            gpu_opts.vram_cache_mb = opts.vram_cache_mb;
            gpu_opts.bridge = 0;
            const int gpu_threads = threads_ > 0 ? threads_ : default_gpu_threads(available_threads);
            use_gpu_ = gpu_.init(model_.weights(), gpu_opts, error);
            if (use_gpu_) {
                threads_ = gpu_threads;
                gpu_name_ = gpu_.device_name();
                gpu_pci_address_ = gpu_.pci_address();
                gpu_memory_bytes_ = gpu_.device_memory_bytes();
                vram_mib_.store(gpu_.stats().vram_total_mb);
            } else {
                if (opts.device == "gpu") throw std::runtime_error(error);
                std::fprintf(stderr, "GPU initialization failed. Using CPU inference (%s)\n", error.c_str());
            }
        } else if (opts.device == "gpu") {
            throw std::runtime_error("no Level Zero GPU device is available");
        }
    }
#else
    if (opts.device == "gpu") throw std::runtime_error("the server was built without QWEN4_ENABLE_SYCL");
#endif
    if (threads_ == 0) threads_ = available_threads;
    tokenizer_.init(model_.weights().tokenizer);
    if (opts.mtp) {
        if (!model_.weights().mtp) throw std::runtime_error("the model has no MTP weights");
        residuals_.resize((static_cast<size_t>(std::max(batch_, 2)) + 1) * HC_DIM);
        if (use_gpu_) draft_res_.resize(static_cast<size_t>(batch_) * HC_DIM);
        first_logits_.resize(VOCAB_SIZE);
    }

    const size_t n_slots = std::max<size_t>(1, opts.cache_slots);
    slots_.reserve(n_slots);
    for (size_t i = 0; i < n_slots; ++i) {
        auto s = std::make_unique<SessionSlot>();
        s->state.init(opts.max_ctx, model_.weights().ple_meta.eos_token_id);
        if (opts.mtp) s->draft.emplace(model_.weights(), opts.max_ctx);
        slots_.push_back(std::move(s));
    }

    metrics_snapshot_.max_ctx = max_ctx_;
    metrics_snapshot_.batch = batch_;
    metrics_snapshot_.mtp_enabled = mtp_enabled_;
    metrics_snapshot_.cache_slots_total = slots_.size();
    refresh_metrics_snapshot();
}

void ServeSession::refresh_metrics_snapshot(const GenerateResult * finished) {
    SessionMetrics snap;
    {
        std::lock_guard lock(speed_mutex_);
        snap = metrics_snapshot_;
    }
    snap.max_ctx = max_ctx_;
    snap.batch = batch_;
    snap.mtp_enabled = mtp_enabled_;
    snap.cache_slots_total = slots_.size();
    snap.active_slot = active_slot_;
    snap.active_context_tokens = slot().state.n_pos;
    snap.active_checkpoints = slot().checkpoints.size();
    snap.cache_slots_used = 0;
    snap.slots.clear();
    snap.slots.reserve(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        const auto & s = *slots_[i];
        if (!s.history.empty() || s.state.n_pos > 0) ++snap.cache_slots_used;
        snap.slots.push_back({i, s.state.n_pos, s.checkpoints.size(), i == active_slot_});
    }
#ifdef QWEN4_ENABLE_SYCL
    if (use_gpu_) {
        const auto & gs = gpu_.stats();
        snap.vram_cache_slots = gs.cache_slots;
        snap.moe_hits = gs.moe_hits;
        snap.moe_total = gs.moe_hits + gs.moe_misses;
        vram_mib_.store(gs.vram_total_mb);
    }
#endif
    if (finished) {
        ++snap.total_requests;
        snap.total_prompt_tokens += static_cast<uint64_t>(std::max(0, finished->prompt_tokens));
        snap.total_cached_tokens += static_cast<uint64_t>(std::max(0, finished->cached_tokens));
        snap.total_completion_tokens += static_cast<uint64_t>(std::max(0, finished->completion_tokens));
    }
    std::lock_guard lock(speed_mutex_);
    metrics_snapshot_ = std::move(snap);
}

SessionMetrics ServeSession::session_metrics() const {
    std::lock_guard lock(speed_mutex_);
    return metrics_snapshot_;
}

void ServeSession::forward(const int32_t * tokens, int32_t count, float * logits, ForwardCapture & capture) {
#ifdef QWEN4_ENABLE_SYCL
    if (use_gpu_) {
        gpu_.forward(slot().state, tokens, count, logits, nullptr, capture);
        return;
    }
#endif
    model_.forward(slot().state, tokens, count, logits, nullptr, capture);
}

InferenceSpeed ServeSession::inference_speed() const {
    std::lock_guard lock(speed_mutex_);
    InferenceSpeed speed{phase_, live_rates_, completed_requests_};
    for (size_t i = 0; i < speed.windows.size(); ++i) {
        const size_t count = std::min(speed.windows[i], completed_requests_);
        if (!count) continue;
        double prefill_sum = 0.0, decode_sum = 0.0;
        size_t decode_count = 0;
        for (size_t j = 0; j < count; ++j) {
            const auto & rates = recent_rates_[j];
            prefill_sum += rates.prefill.value();
            if (rates.decode) {
                decode_sum += *rates.decode;
                ++decode_count;
            }
        }
        speed.averages[i].prefill = prefill_sum / count;
        if (decode_count) speed.averages[i].decode = decode_sum / decode_count;
    }
    return speed;
}

int32_t ServeSession::common_prefix_len(const SessionSlot & s, const ChatPrompt & prompt) {
    if (s.history.empty() || prompt.tokens.empty()) return 0;
    const auto m = std::mismatch(s.history.begin(), s.history.end(),
                                 prompt.tokens.begin(), prompt.tokens.end());
    int32_t common = static_cast<int32_t>(m.first - s.history.begin());
    if (!s.has_vision && !prompt.has_vision) return common;
    if (s.has_vision && s.mrope_pos_thw.size() < s.history.size() * 3) return 0;
    if (prompt.has_vision && prompt.mrope_pos_thw.size() < prompt.tokens.size() * 3) return 0;

    // 1. Validate visual span boundaries, geometry, and 128-bit embedding hashes.
    // Never reuse a prefix that cuts through the middle of an image/video block or
    // disagrees on any preceding visual embedding.
    const size_t n_s = s.vision_spans.size();
    const size_t n_p = prompt.vision_spans.size();
    for (size_t i = 0; i < std::max(n_s, n_p); ++i) {
        const bool has_s = i < n_s && s.vision_spans[i].start < common;
        const bool has_p = i < n_p && prompt.vision_spans[i].start < common;
        if (!has_s && !has_p) break;
        if (!has_s) { common = std::min(common, prompt.vision_spans[i].start); break; }
        if (!has_p) { common = std::min(common, s.vision_spans[i].start); break; }
        const auto & a = s.vision_spans[i];
        const auto & b = prompt.vision_spans[i];
        if (!(a == b)) {
            common = std::min(common, std::min(a.start, b.start));
            break;
        }
        if (a.end > common) {
            common = a.start;
            break;
        }
    }

    // 2. Verify exact per-token 3D mRoPE (t, h, w) coordinates across [0, common).
    // Pure-text side uses implicit 1D positions (i, i, i).
    for (int32_t i = 0; i < common; ++i) {
        const size_t base = static_cast<size_t>(i) * 3;
        int32_t st = i, sh = i, sw = i;
        if (s.has_vision) {
            if (base + 2 >= s.mrope_pos_thw.size()) { common = i; break; }
            st = s.mrope_pos_thw[base];
            sh = s.mrope_pos_thw[base + 1];
            sw = s.mrope_pos_thw[base + 2];
        }
        int32_t pt = i, ph = i, pw = i;
        if (prompt.has_vision) {
            if (base + 2 >= prompt.mrope_pos_thw.size()) { common = i; break; }
            pt = prompt.mrope_pos_thw[base];
            ph = prompt.mrope_pos_thw[base + 1];
            pw = prompt.mrope_pos_thw[base + 2];
        }
        if (st != pt || sh != ph || sw != pw) {
            common = i;
            break;
        }
    }
    return common;
}

void ServeSession::forget_cache() {
    auto & s = slot();
    s.checkpoints.clear();
    s.history.clear();
    s.has_vision = false;
    s.vision_spans.clear();
    s.mrope_pos_thw.clear();
    s.mrope_delta = 0;
    s.last_prompt_size = 0;
    s.live_prefix_valid = true;
    s.swapped_prefix.reset();
    gpu_draft_prefix_ = 0;
}

void ServeSession::select_slot(const ChatPrompt & prompt, bool cache) {
    if (slots_.size() <= 1) {
        slot().last_used = ++slot_clock_;
        return;
    }
    size_t best_idx = active_slot_;
    int32_t best_common = -1;
    if (cache) {
        for (size_t i = 0; i < slots_.size(); ++i) {
            const auto & s = *slots_[i];
            if (s.history.empty()) continue;
            const int32_t common = common_prefix_len(s, prompt);
            // Count only tokens that can actually be reused from a checkpoint (or live state in non-MTP mode).
            int32_t reusable = (!s.draft && s.state.n_pos <= common) ? s.state.n_pos : 0;
            for (const auto & ckpt : s.checkpoints) {
                if (ckpt.trunk.n_pos <= common && ckpt.trunk.n_pos > reusable) {
                    reusable = ckpt.trunk.n_pos;
                }
            }
            if (reusable > best_common) {
                best_common = reusable;
                best_idx = i;
            }
        }
    }
    if (best_common < 32) {
        // Prefer an empty slot; otherwise evict the least-recently-used slot.
        bool found_empty = false;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i]->history.empty() && slots_[i]->state.n_pos == 0) {
                best_idx = i;
                found_empty = true;
                break;
            }
        }
        if (!found_empty) {
            best_idx = 0;
            for (size_t i = 1; i < slots_.size(); ++i) {
                if (slots_[i]->last_used < slots_[best_idx]->last_used) best_idx = i;
            }
        }
    }

    if (best_idx != active_slot_) {
        auto & prev = *slots_[active_slot_];
#ifdef QWEN4_ENABLE_SYCL
        if (use_gpu_ && prev.state.n_pos > 0) {
            gpu_.save_pooled_k(prev.state, prev.pooled_k);
            if (!prev.draft) prev.swapped_prefix = gpu_.save_prefix(prev.state);
        }
#endif
        active_slot_ = best_idx;
        gpu_draft_prefix_ = 0;
        auto & cur = *slots_[active_slot_];
#ifdef QWEN4_ENABLE_SYCL
        if (use_gpu_ && cur.state.n_pos > 0) {
            gpu_.restore_pooled_k(cur.state, cur.pooled_k);
        }
#endif
    }
    slot().last_used = ++slot_clock_;

    // Enforce host KV RAM budget across inactive slots so multi-slot 100K contexts never
    // evict Shard 1 MoE weights from the OS page cache or trigger swap/major page faults.
    auto slot_kv_bytes = [](const SessionSlot & sl) -> size_t {
        constexpr size_t PAGE_BYTES = static_cast<size_t>(KV_PAGE_TOKENS) * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t);
        size_t bytes = 0;
        for (const auto & q : sl.state.qsa) {
            for (const auto & pk : q.pages_k) if (pk) bytes += PAGE_BYTES;
            for (const auto & pv : q.pages_v) if (pv) bytes += PAGE_BYTES;
        }
        if (sl.draft) {
            const auto & dq = sl.draft->qsa_state();
            for (const auto & pk : dq.pages_k) if (pk) bytes += PAGE_BYTES;
            for (const auto & pv : dq.pages_v) if (pv) bytes += PAGE_BYTES;
        }
        return bytes;
    };
    static const size_t max_kv_bytes = []() -> size_t {
        const char * e = std::getenv("QWEN4_MAX_SLOT_KV_MB");
        const long mb = e ? std::strtol(e, nullptr, 10) : 2400L;
        return mb > 0 ? static_cast<size_t>(mb) * 1024ULL * 1024ULL : 0ULL;
    }();
    if (max_kv_bytes > 0 && slots_.size() > 1) {
        size_t total_kv = 0;
        for (const auto & sp : slots_) total_kv += slot_kv_bytes(*sp);
        while (total_kv > max_kv_bytes) {
            size_t victim = slots_.size();
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i == active_slot_) continue;
                if (slot_kv_bytes(*slots_[i]) == 0) continue;
                if (victim == slots_.size() || slots_[i]->last_used < slots_[victim]->last_used) {
                    victim = i;
                }
            }
            if (victim == slots_.size()) break;
            const size_t freed = slot_kv_bytes(*slots_[victim]);
            auto & v = *slots_[victim];
            v.state.reset();
            if (v.draft) v.draft.emplace(model_.weights(), max_ctx_);
            v.history.clear();
            v.has_vision = false;
            v.vision_spans.clear();
            v.mrope_pos_thw.clear();
            v.mrope_delta = 0;
            v.checkpoints.clear();
            v.prompt_logits.clear();
            v.swapped_prefix.reset();
            v.last_prompt_size = 0;
            total_kv = total_kv > freed ? total_kv - freed : 0;
        }
    }
}

size_t ServeSession::vision_scratch_bytes() const {
#ifdef QWEN4_ENABLE_SYCL
    if (use_gpu_) {
        return gpu_.vision_scratch_bytes();
    }
#endif
    return 0;
}

bool ServeSession::encode_vision(const VisionEncoder & enc,
                                 const ProcessedMedia & media,
                                 std::vector<float> & out_embeds,
                                 VisionEncodeStats & vstats,
                                 std::string & err) {
    std::lock_guard lock(mutex_);
#ifdef QWEN4_ENABLE_SYCL
    if (use_gpu_) {
        return gpu_.encode_vision(enc, media, out_embeds, vstats, err);
    }
#endif
    err = "vision encoder requires GPU backend";
    return false;
}

int32_t ServeSession::prefill(const ChatPrompt & prompt, bool cache, const std::function<bool()> & alive, RequestEngineTelemetry * tel) {
    const auto started = Clock::now();
    const bool effective_cache = cache;
    select_slot(prompt, effective_cache);
    auto & s = slot();
#ifdef QWEN4_ENABLE_SYCL
    if (use_gpu_) {
        if (prompt.has_vision && !prompt.mrope_pos_thw.empty()) {
            gpu_.set_mrope(prompt.mrope_pos_thw.data(),
                           static_cast<int32_t>(prompt.tokens.size()),
                           prompt.mrope_delta);
        } else {
            gpu_.clear_mrope();
        }
    }
#endif

    const int32_t size = static_cast<int32_t>(prompt.tokens.size());
    const int32_t common = effective_cache ? common_prefix_len(s, prompt) : 0;
    const bool full_match = common == size && s.last_prompt_size == size;
    const Checkpoint * saved = nullptr;
    int32_t reused = 0;
    bool need_restore_swapped = false;
    // Live state can be reused when the next prompt extends it, including after
    // GPU MTP decoding; the draft history is pulled back from the GPU below.
    if ((!s.draft || s.live_prefix_valid) &&
        s.state.n_pos <= common && (s.state.n_pos < size || full_match)) {
        reused = s.state.n_pos;
        if (reused > 0 && s.swapped_prefix.has_value()) need_restore_swapped = true;
    }
    for (const auto & checkpoint : s.checkpoints) {
        const int32_t pos = checkpoint.trunk.n_pos;
        if (pos > reused && pos <= common && (pos < size || full_match)) {
            reused = pos;
            saved = &checkpoint;
            need_restore_swapped = false;
        }
    }
    gpu_draft_prefix_ = std::min(gpu_draft_prefix_, reused);
    if (saved) {
#ifdef QWEN4_ENABLE_SYCL
        if (use_gpu_) gpu_.restore_prefix(s.state, saved->trunk);
        else
#endif
            s.state.restore_prefix(saved->trunk);
        if (s.draft) {
            s.draft->restore(saved->draft);
            std::copy(saved->last_residual.begin(), saved->last_residual.end(), residuals_.begin());
        }
    } else if (need_restore_swapped && s.swapped_prefix) {
#ifdef QWEN4_ENABLE_SYCL
        if (use_gpu_) gpu_.restore_prefix(s.state, *s.swapped_prefix);
        else
#endif
            s.state.restore_prefix(*s.swapped_prefix);
    } else if (reused == 0) {
#ifdef QWEN4_ENABLE_SYCL
        if (use_gpu_) gpu_.reset_state(s.state);
        else
#endif
            s.state.reset();
        if (s.draft) {
            s.draft->restore({});
            std::fill_n(residuals_.begin(), HC_DIM, 0.0f);
        }
#ifdef QWEN4_ENABLE_SYCL
    } else if (use_gpu_ && s.draft && s.draft->position() < reused) {
        auto & attention = s.draft->mutable_qsa_state();
        gpu_.mtp_draft_download(attention, s.draft->position(), reused, residuals_.data());
        s.draft->restore({reused, attention.tail_k_raw});
        gpu_draft_prefix_ = reused;
#endif
    }
    s.swapped_prefix.reset();

    std::erase_if(s.checkpoints, [&](const auto & checkpoint) {
        const int32_t pos = checkpoint.trunk.n_pos;
        // Checkpoints in the verified common prefix also remain valid when
        // a client appends messages and no longer requests the old boundary.
        static const bool keep_prefix = !std::getenv("QWEN4_NO_PREFIX_RETAIN");
        return !effective_cache || pos > reused ||
               (!keep_prefix && !std::binary_search(prompt.checkpoints.begin(), prompt.checkpoints.end(), pos));
    });

    if (reused == size) {
        logits_ = s.prompt_logits;
    }
    if (tel) {
        tel->cache_match_ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    }
    const auto pf_compute_start = Clock::now();
    int32_t last_ckpt_pos = reused;
    for (size_t ci = 0; ci < prompt.checkpoints.size(); ++ci) {
        const int32_t end = prompt.checkpoints[ci];
        if (end <= reused) continue;
        // Never split inside an image/video visual block (always allow the final end >= size boundary).
        const bool inside_vision = end < size && prompt.has_vision && std::any_of(
            prompt.vision_spans.begin(), prompt.vision_spans.end(),
            [end](const VisionSpan & sp) { return sp.start < end && end < sp.end; });
        if (inside_vision) continue;
        // Coalesce intermediate checkpoints closer than QWEN4_CKPT_MIN_GAP (default 4096; set 512 for old behavior)
        // so 2K-8K incremental prefills stay contiguous and hit Layer-Major (and ESIMD MoE > 4096).
        // Keep the trailing message_end/size pair (ci + 2 >= checkpoints.size()) for multi-turn reuse, plus the
        // cold leading system+tools boundary on long prompts.
        static const int32_t ckpt_min_gap = []() -> int32_t {
            const char * e = std::getenv("QWEN4_CKPT_MIN_GAP");
            if (!e || !*e) return 4096;
            errno = 0;
            char * endp = nullptr;
            const long v = std::strtol(e, &endp, 10);
            if (errno == ERANGE || endp == e || *endp != '\0' || v < 0 || v > INT32_MAX) return 4096;
            return static_cast<int32_t>(v);
        }();
        const bool is_system_ckpt = (ci == 0) && (reused == 0) && (end <= size) && (size - end >= 2048);
        const bool is_last_ckpt = (ci + 2 >= prompt.checkpoints.size()) || (end >= size);
        if (!is_last_ckpt && !is_system_ckpt && (end - last_ckpt_pos) < ckpt_min_gap) continue;
        while (s.state.n_pos < end) {
            if (!alive()) {
                forget_cache();
                return -1;
            }
            const int32_t count = std::min(batch_, end - s.state.n_pos);
            const auto * next = prompt.tokens.data() + s.state.n_pos;
            ForwardCapture capture;
            if (s.draft) {
                capture.residuals = residuals_.data() + HC_DIM;
                if (!draft_res_.empty()) {
                    capture.mtp_prev = residuals_.data();
                    capture.mtp_res = draft_res_.data();
                    capture.mtp_qsa = &s.draft->mutable_qsa_state();
                    capture.mtp_pos = s.draft->position();
                }
            }
            if (prompt.has_vision && prompt.emb_overrides.size() == prompt.tokens.size()) {
                capture.emb_overrides = prompt.emb_overrides.data() + s.state.n_pos;
            }
            if (tel && count > tel->effective_n_ubatch) tel->effective_n_ubatch = count;
            forward(next, count, s.state.n_pos + count == size ? logits_.data() : nullptr, capture);
            if (s.draft) {
                if (capture.mtp_qsa_filled) s.draft->set_position(s.draft->position() + count);
                else if (capture.mtp_res_filled) s.draft->forward_prefill(draft_res_.data(), count);
                else s.draft->forward(next, residuals_.data(), count);
                std::copy_n(residuals_.data() + static_cast<size_t>(count) * HC_DIM,
                            HC_DIM, residuals_.data());
            }
            {
                std::lock_guard lock(speed_mutex_);
                live_rates_.prefill = tokens_per_second(s.state.n_pos - reused, started);
                metrics_snapshot_.active_context_tokens = s.state.n_pos;
            }
        }
        if (effective_cache) {
            const auto ts0 = Clock::now();
            Checkpoint checkpoint;
#ifdef QWEN4_ENABLE_SYCL
            if (use_gpu_) checkpoint.trunk = gpu_.save_prefix(s.state);
            else
#endif
                checkpoint.trunk = s.state.save_prefix();
            if (s.draft) {
                checkpoint.draft = s.draft->checkpoint();
                std::copy_n(residuals_.begin(), HC_DIM, checkpoint.last_residual.begin());
            }
            s.checkpoints.push_back(std::move(checkpoint));
            static const size_t max_ckpts = []() -> size_t {
                const char * e = std::getenv("QWEN4_MAX_CHECKPOINTS");
                const long v = e ? std::strtol(e, nullptr, 10) : 4L;
                return v >= 2 ? static_cast<size_t>(v) : 4U;
            }();
            while (s.checkpoints.size() > max_ckpts) {
                // Keep checkpoints[0] (system prompt + tools) and drop the oldest middle checkpoint
                s.checkpoints.erase(s.checkpoints.begin() + 1);
            }
            last_ckpt_pos = end;
            if (tel) {
                tel->save_prefix_ms += std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
            }
        }
    }
    if (tel) {
        tel->prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - pf_compute_start).count();
    }
    if (effective_cache) {
        s.live_prefix_valid = true;
        s.last_prompt_size = size;
        s.history = prompt.tokens;
        s.has_vision = prompt.has_vision;
        s.vision_spans = prompt.vision_spans;
        s.mrope_pos_thw = prompt.mrope_pos_thw;
        s.mrope_delta = prompt.mrope_delta;
        s.prompt_logits = logits_;
    } else {
        forget_cache();
    }
    {
        std::lock_guard lock(speed_mutex_);
        live_rates_.prefill = tokens_per_second(size - reused, started);
    }
    refresh_metrics_snapshot();
    return reused;
}

int32_t ServeSession::propose_on_host(const int32_t * tokens, int32_t count, float * draft_logits_out) {
    std::array<float, D_MODEL> mixed;
    slot().draft->forward(tokens, residuals_.data(), count, mixed.data());
    float * dst = draft_logits_out ? draft_logits_out : first_logits_.data();
#ifdef QWEN4_ENABLE_SYCL
    if (use_gpu_) gpu_.mtp_logits(mixed.data(), dst);
    else
#endif
        matmul_f32(model_.weights().output, mixed.data(), dst, 1);
    return static_cast<int32_t>(std::max_element(dst, dst + VOCAB_SIZE) - dst);
}

GenerateResult ServeSession::generate(const ChatPrompt & prompt, const GenerateOptions & options,
                                      const std::function<bool(int32_t)> & emit,
                                      const std::function<bool()> & alive) {
    GenerateResult result;
    result.prompt_tokens = static_cast<int32_t>(prompt.tokens.size());
    std::unique_lock lock(mutex_, std::defer_lock);
    {
        const auto lock_start = Clock::now();
        ++waiting_requests_;
        struct LeaveQueue {
            std::atomic<int> & count;
            ~LeaveQueue() { --count; }
        } leave{waiting_requests_};
        while (alive() && !lock.try_lock_for(std::chrono::milliseconds(50))) {}
        result.telemetry.lock_wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - lock_start).count();
        if (!lock.owns_lock()) {
            result.finish = FinishReason::cancelled;
            return result;
        }
    }
    omp_set_num_threads(threads_);
    {
        std::lock_guard speed_lock(speed_mutex_);
        phase_ = InferencePhase::prefill;
        live_rates_ = {};
    }
    struct FinishInference {
        ServeSession & session;
        GenerateResult & res;
        bool completed = false;
        ~FinishInference() {
            {
                std::lock_guard speed_lock(session.speed_mutex_);
                if (completed && session.live_rates_.prefill) {
                    std::move_backward(session.recent_rates_.begin(), session.recent_rates_.end() - 1,
                                       session.recent_rates_.end());
                    session.recent_rates_.front() = session.live_rates_;
                    ++session.completed_requests_;
                }
                session.phase_ = InferencePhase::idle;
            }
            session.refresh_metrics_snapshot(&res);
        }
    } finish_inference{*this, result};

#ifdef QWEN4_ENABLE_SYCL
    const GpuStats g0 = use_gpu_ ? gpu_.stats() : GpuStats{};
#endif
    result.telemetry.effective_n_batch = batch_;
    result.telemetry.used_gpu = use_gpu_;
    struct ClearVisionGuard {
        ServeSession & sess;
        bool has_vision;
        ~ClearVisionGuard() {
#ifdef QWEN4_ENABLE_SYCL
            if (has_vision && sess.use_gpu_) sess.gpu_.clear_mrope();
#endif
        }
    } vision_guard{*this, prompt.has_vision};

    try {
        result.cached_tokens = prefill(prompt, options.cache_prompt, alive, &result.telemetry);
        if (result.cached_tokens < 0 || !alive()) {
            result.finish = FinishReason::cancelled;
            return result;
        }

        auto & s = slot();
        {
            std::lock_guard speed_lock(speed_mutex_);
            phase_ = InferencePhase::decode;
        }
        Sampler sampler(options);
        const bool spec_greedy = sampler.plain_greedy();
        const bool speculating = s.draft && options.max_tokens > 1 &&
                                 (spec_greedy || !std::getenv("QWEN4_NO_SPEC_SAMPLE"));
        std::vector<double> q_probs, p_probs;
        std::vector<int32_t> q_support, p_support;
        if (speculating && !spec_greedy) {
            draft_logits_.resize(VOCAB_SIZE);
            q_probs.assign(VOCAB_SIZE, 0.0);
            p_probs.assign(VOCAB_SIZE, 0.0);
        }
        bool gpu_draft = false;
#ifdef QWEN4_ENABLE_SYCL
        bool verified_on_gpu = false;
        const bool adaptive_verify = gpu_.adaptive_mtp();
#endif
        Qwen4MtpDraft::Checkpoint draft_prompt;
        if (speculating) {
            draft_prompt = s.draft->checkpoint();
#ifdef QWEN4_ENABLE_SYCL
            if (use_gpu_ && !std::getenv("QWEN4_NO_MTP_GPU")) {
                gpu_draft = gpu_.mtp_draft_sync(s.draft->qsa_state(), s.draft->position(), gpu_draft_prefix_);
                gpu_draft_prefix_ = gpu_draft ? s.draft->position() : 0;
                vram_mib_.store(gpu_.stats().vram_total_mb);
            }
#endif
        }

        Clock::time_point decode_started;
        static const bool loop_guard_on = (std::getenv("QWEN4_NO_LOOP_GUARD") == nullptr);
        std::vector<int32_t> recent_ids;
        recent_ids.reserve(128);
        auto is_sep_token = [&](int32_t tid) {
            const std::string piece = tokenizer_.decode_token(tid);
            if (piece.empty()) return true;
            for (unsigned char ch : piece) {
                if (!(ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' ||
                      ch == '-' || ch == '=' || ch == '*' || ch == '_' ||
                      ch == '#' || ch == '.' || ch == '|' || ch == '`')) {
                    return false;
                }
            }
            return true;
        };
        auto detect_loop = [&](int32_t & out_period) -> bool {
            const size_t n = recent_ids.size();
            if (n < 24) return false;
            // Period 1: single-token repetition (>=24 non-separator, >=64 any)
            {
                const int32_t last = recent_ids[n - 1];
                size_t run = 1;
                while (run < n && recent_ids[n - 1 - run] == last) ++run;
                if (run >= 64 || (run >= 24 && !is_sep_token(last))) {
                    out_period = 1;
                    return true;
                }
            }
            // Period 2..16: exact periodic short n-gram loop (>= max(48, period*6) consecutive tokens)
            if (n >= 48) {
                for (int32_t p = 2; p <= 16; ++p) {
                    const size_t need = std::max<size_t>(48, static_cast<size_t>(p) * 6);
                    if (n < need) continue;
                    if (recent_ids[n - 1] != recent_ids[n - 1 - p]) continue;
                    bool match = true;
                    for (size_t k = 0; k < need - static_cast<size_t>(p); ++k) {
                        if (recent_ids[n - 1 - k] != recent_ids[n - 1 - k - static_cast<size_t>(p)]) {
                            match = false;
                            break;
                        }
                    }
                    if (!match) continue;
                    bool all_sep = true;
                    for (int32_t j = 0; j < p; ++j) {
                        if (!is_sep_token(recent_ids[n - 1 - static_cast<size_t>(j)])) {
                            all_sep = false;
                            break;
                        }
                    }
                    if (!all_sep) {
                        out_period = p;
                        return true;
                    }
                }
            }
            return false;
        };
        auto publish = [&](int32_t id) {
            if (id < 0 || id >= VOCAB_SIZE) throw std::runtime_error("the model returned an invalid token");
            if (!alive()) {
                result.finish = FinishReason::cancelled;
                return false;
            }
            ++result.completion_tokens;
            if (result.completion_tokens == 1) {
                decode_started = Clock::now();
            } else {
                std::lock_guard speed_lock(speed_mutex_);
                live_rates_.decode = tokens_per_second(result.completion_tokens - 1, decode_started);
                metrics_snapshot_.active_context_tokens = s.state.n_pos;
            }
            sampler.accept(id);
            if (tokenizer_.is_eog(id) || !emit(id)) {
                result.finish = alive() ? FinishReason::stop : FinishReason::cancelled;
                return false;
            }
            if (result.completion_tokens >= options.max_tokens) {
                result.finish = FinishReason::length;
                return false;
            }
            if (loop_guard_on) {
                if (recent_ids.size() >= 128) recent_ids.erase(recent_ids.begin());
                recent_ids.push_back(id);
                int32_t period = 0;
                if (detect_loop(period)) {
                    const std::string piece = tokenizer_.decode_token(id);
                    std::fprintf(stderr,
                        "[LOOP-GUARD] degenerate repetition loop detected (period=%d token=%d piece=%s ct=%d pt=%zu); stopping cleanly\n",
                        period, id, piece.c_str(), result.completion_tokens, prompt.tokens.size());
                    result.finish = FinishReason::stop;
                    return false;
                }
            }
            return true;
        };

        auto has_finite_logits = [](const std::vector<float> & v) {
            for (float x : v) if (std::isfinite(x)) return true;
            return false;
        };
        bool recovery_no_mtp = false;
        if (!has_finite_logits(logits_)) {
            std::fprintf(stderr,
                "[NaN-GUARD] non-finite logits after prefill (pt=%zu reused=%d slot=%zu n_pos=%d); resetting and retrying with safe prefill\n",
                prompt.tokens.size(), result.cached_tokens, active_slot_, s.state.n_pos);
            forget_cache();
#ifdef QWEN4_ENABLE_SYCL
            if (use_gpu_) {
                gpu_.reset_state(s.state);
                gpu_.set_safe_prefill(true);
            } else
#endif
            {
                s.state.reset();
                if (s.draft) s.draft->restore({});
            }
            struct SafePrefillReset {
                ServeSession & self;
                ~SafePrefillReset() {
#ifdef QWEN4_ENABLE_SYCL
                    if (self.use_gpu_) self.gpu_.set_safe_prefill(false);
#endif
                }
            } safe_guard{*this};
            result.cached_tokens = prefill(prompt, false, alive, &result.telemetry);
            if (result.cached_tokens < 0) {
                result.finish = FinishReason::cancelled;
                return result;
            }
            if (!has_finite_logits(logits_)) {
                std::fprintf(stderr,
                    "[NaN-GUARD] safe prefill remained non-finite (pt=%zu slot=%zu); cold reset retry without MTP\n",
                    prompt.tokens.size(), active_slot_);
                // Drop every prefix and device-side KV/QSA page before the final retry.
                forget_cache();
#ifdef QWEN4_ENABLE_SYCL
                if (use_gpu_) {
                    gpu_.set_safe_prefill(false);
                    gpu_.reset_state(s.state);
                } else
#endif
                {
                    s.state.reset();
                }
                if (s.draft) s.draft->restore({});
                recovery_no_mtp = true;
                gpu_draft = false;
                result.cached_tokens = prefill(prompt, false, alive, &result.telemetry);
                if (result.cached_tokens < 0) {
                    result.finish = FinishReason::cancelled;
                    return result;
                }
                if (!has_finite_logits(logits_)) {
                    std::fprintf(stderr, "[NaN-GUARD] cold reset retry remained non-finite (pt=%zu slot=%zu)\n",
                                 prompt.tokens.size(), active_slot_);
                    throw std::runtime_error("model produced non-finite token scores after cold recovery");
                }
                std::fprintf(stderr, "[NaN-GUARD] cold reset retry recovered (pt=%zu slot=%zu)\n",
                             prompt.tokens.size(), active_slot_);
            }
            if (speculating) {
                draft_prompt = s.draft->checkpoint();
#ifdef QWEN4_ENABLE_SYCL
                // The failed prefill may have left the GPU draft caches in an
                // inconsistent state; recovery uses plain decode for this turn.
                recovery_no_mtp = true;
                gpu_draft = false;
                s.live_prefix_valid = false;
#endif
            }
        }
        auto record_history = [&](const int32_t * ids, int32_t count) {
            if (!options.cache_prompt) return;
            for (int32_t i = 0; i < count; ++i) {
                const int32_t tok_pos = static_cast<int32_t>(s.history.size());
                s.history.push_back(ids[i]);
                if (s.has_vision) {
                    const int32_t mp = tok_pos + s.mrope_delta;
                    s.mrope_pos_thw.push_back(mp);
                    s.mrope_pos_thw.push_back(mp);
                    s.mrope_pos_thw.push_back(mp);
                }
            }
        };
        int32_t next = sampler.sample(logits_);
        int32_t pending = -1;
        auto plain_decode_one = [&]() {
            ForwardCapture c;
            TopK5 t;
            if (sampler.plain_greedy()) c.topk = &t;
            forward(&next, 1, logits_.data(), c);
            record_history(&next, 1);
            next = c.topk_filled ? t.id[0] : sampler.sample(logits_);
        };
        // Adaptive MTP: empirical breakeven on A750 is a > T_MTP/T_normal - 1 (~36%).
        // Pause MTP for the remainder of the turn if EMA acceptance drops below 32% after >=20 steps.
        bool mtp_active = speculating && !recovery_no_mtp;
        const bool adaptive_mtp = speculating && !std::getenv("QWEN4_NO_ADAPTIVE_MTP");
        double mtp_ema = 0.65;
        int32_t mtp_steps_seen = 0;
        int64_t mtp_taken = 0, mtp_offered = 0;
        int32_t mtp_pairs = 0, mtp_wide = 0, mtp_full_wide = 0;
        int32_t last_kept = 0;
        bool mtp_out_of_sync = false;
        bool truncated_window = false;
        auto disable_mtp_and_plain = [&](const char * reason) {
            std::fprintf(stderr, "[MTP-GUARD] %s; continuing with plain decode\n", reason);
            mtp_active = false;
            gpu_draft = false;
            mtp_out_of_sync = true;
            s.live_prefix_valid = false;
            gpu_draft_prefix_ = 0;
            pending = -1;
            plain_decode_one();
        };
        while (publish(next)) {
            ForwardCapture capture;
            TopK5 first, second;
            if (sampler.plain_greedy()) capture.topk = &first;
            if (!mtp_active) {
                if (speculating) mtp_out_of_sync = true;
                plain_decode_one();
                continue;
            }
#ifdef QWEN4_ENABLE_SYCL
            // Adaptive 4-position verification (QWEN4_MTP_ADAPT_MARGIN, greedy only).
            // Wide windows require the MTP logit margin to clear the configured threshold and
            // room for three more positions; mtp_verify_window falls back to a pair otherwise
            // and rolls the device state back to the accepted prefix on mismatch.
            if (gpu_draft && spec_greedy && adaptive_verify && !std::getenv("QWEN4_NO_ADAPTIVE_WINDOW")) {
                const int32_t draft_input[] = {pending >= 0 ? pending : next, next};
                const int32_t draft_count = pending >= 0 ? 2 : 1;
                const float * residuals = verified_on_gpu ? nullptr : residuals_.data();
                const int32_t remaining = options.max_tokens - result.completion_tokens;
                Qwen4GpuEngine::MtpWindow win;
                try {
                    win = gpu_.mtp_verify_window(s.state, draft_input, draft_count, residuals,
                                                 remaining, &s.state.ple);
                } catch (const std::exception &e) {
                    const std::string msg = e.what();
                    if (msg.find("draft failed") == std::string::npos) throw;
                    disable_mtp_and_plain(msg.c_str());
                    continue;
                }
                verified_on_gpu = true;
                if (win.width == 4) {
                    ++mtp_wide;
                    if (win.kept == 4) ++mtp_full_wide;
                } else {
                    ++mtp_pairs;
                }
                result.telemetry.mtp_drafted += static_cast<uint64_t>(win.width - 1);
                result.telemetry.mtp_accepted += static_cast<uint64_t>(win.kept - 1);
                int32_t kept_emitted = 1;  // tokens[0] is `next`, published before the window
                bool emitted_all = true;
                for (int32_t k = 1; k < win.kept; ++k) {
                    const bool ok = publish(win.tokens[k]);
                    if (ok) {
                        ++kept_emitted;
                        continue;
                    }
                    if (result.finish == FinishReason::length) ++kept_emitted;
                    emitted_all = false;
                    break;
                }
                if (!emitted_all) {
                    if (kept_emitted < win.kept) {
                        gpu_.truncate_verified(s.state, win.kept, kept_emitted);
                        truncated_window = true;
                    }
                    last_kept = kept_emitted;
                    record_history(win.tokens.data(), kept_emitted);
                    if (result.finish != FinishReason::length || kept_emitted != win.kept) mtp_out_of_sync = true;
                    break;
                }
                record_history(win.tokens.data(), win.kept);
                last_kept = win.kept;
                next = win.next;
                pending = (win.kept >= 2) ? win.tokens[win.kept - 1] : -1;
                ++mtp_steps_seen;
                const double win_rate = win.width > 1
                    ? static_cast<double>(win.kept - 1) / static_cast<double>(win.width - 1) : 0.0;
                mtp_ema = 0.92 * mtp_ema + 0.08 * win_rate;
                mtp_taken += static_cast<int64_t>(win.kept - 1);
                mtp_offered += static_cast<int64_t>(win.width - 1);
                const double mtp_cum_win = mtp_offered > 0
                    ? static_cast<double>(mtp_taken) / static_cast<double>(mtp_offered) : 0.0;
                if (adaptive_mtp && mtp_steps_seen >= 32 && mtp_ema < 0.28 && mtp_cum_win < 0.32) {
                    mtp_active = false;
                    mtp_out_of_sync = true;
                    pending = -1;
                }
                continue;
            }
#endif

            const int32_t draft_input[] = {pending >= 0 ? pending : next, next};
            const int32_t draft_count = pending >= 0 ? 2 : 1;
            float * draft_logits_ptr = spec_greedy ? nullptr : draft_logits_.data();
            int32_t proposal;
#ifdef QWEN4_ENABLE_SYCL
            if (gpu_draft) {
                const float * residuals = verified_on_gpu ? nullptr : residuals_.data();
                proposal = gpu_.mtp_draft_step(draft_input, residuals, draft_count, draft_logits_ptr, &s.state.ple);
                if (proposal < 0) {
                    disable_mtp_and_plain("the GPU MTP draft failed");
                    continue;
                }
                verified_on_gpu = true;
            } else
#endif
            {
                proposal = propose_on_host(draft_input, draft_count, draft_logits_ptr);
            }
            if (!spec_greedy) {
                sampler.build_distribution(draft_logits_, q_probs, q_support);
                proposal = sampler.sample_from_support(q_probs, q_support);
            }
            const int32_t pair[] = {next, proposal};
            capture.first_logits = first_logits_.data();
            if (!gpu_draft) capture.residuals = residuals_.data() + HC_DIM;
            if (spec_greedy) capture.topk2 = &second;
            forward(pair, 2, logits_.data(), capture);
            ++result.telemetry.mtp_drafted;
            bool accepted = false;
            int32_t rejected_next = -1;
            if (spec_greedy) {
                const int32_t verified = capture.topk_filled ? first.id[0] : sampler.sample(first_logits_);
                accepted = (proposal == verified) && !std::getenv("QWEN4_MTP_FORCE_REJECT");
                rejected_next = verified;
            } else {
                sampler.build_distribution(first_logits_, p_probs, p_support);
                const double p_prop = p_probs[proposal];
                const double q_prop = q_probs[proposal];
                accepted = !std::getenv("QWEN4_MTP_FORCE_REJECT") &&
                           (p_prop >= q_prop || sampler.uniform01() * q_prop < p_prop);
                if (!accepted) {
                    rejected_next = sampler.sample_residual(p_probs, p_support, q_probs);
                }
                Sampler::clear_support(p_probs, p_support);
                Sampler::clear_support(q_probs, q_support);
            }
            if (accepted) {
                ++result.telemetry.mtp_accepted;
                last_kept = 2;
                record_history(pair, 2);
                if (!publish(proposal)) break;
                next = (spec_greedy && capture.topk_filled) ? second.id[0] : sampler.sample(logits_);
                pending = proposal;
                if (!gpu_draft) {
                    std::memmove(residuals_.data(), residuals_.data() + HC_DIM, 2 * HC_DIM * sizeof(float));
                }
            } else {
#ifdef QWEN4_ENABLE_SYCL
                if (use_gpu_) gpu_.reject_second_token(s.state);
                else
#endif
                    s.state.reject_second_token();
                last_kept = 1;
                record_history(pair, 1);
                next = rejected_next;
                pending = -1;
                if (!gpu_draft) std::copy_n(residuals_.data() + HC_DIM, HC_DIM, residuals_.data());
            }
            if (gpu_draft) ++mtp_pairs;
            ++mtp_steps_seen;
            mtp_ema = 0.92 * mtp_ema + 0.08 * (accepted ? 1.0 : 0.0);
            ++mtp_offered;
            if (accepted) ++mtp_taken;
            const double mtp_cum = mtp_offered > 0
                ? static_cast<double>(mtp_taken) / static_cast<double>(mtp_offered) : 0.0;
            // Require BOTH slow EMA < 0.28 and cumulative acceptance < 0.32 over >= 32 steps
            // so normal 55-85% turns never false-trigger on a brief burst of rejections.
            if (adaptive_mtp && mtp_steps_seen >= 32 && mtp_ema < 0.28 && mtp_cum < 0.32) {
                mtp_active = false;
                mtp_out_of_sync = true;
                pending = -1;
            }
        }
#ifdef QWEN4_ENABLE_SYCL
        if (speculating && gpu_draft && result.finish != FinishReason::cancelled) {
            if (!mtp_out_of_sync && !truncated_window && last_kept >= 2 &&
                s.state.n_pos == gpu_.mtp_draft_position() + 1) {
                gpu_.truncate_verified(s.state, last_kept, last_kept - 1);
            } else if (s.state.n_pos != gpu_.mtp_draft_position()) {
                s.live_prefix_valid = false;
            }
        }
#endif
        if (result.finish == FinishReason::cancelled) forget_cache();
        if (speculating) s.draft->restore(draft_prompt);
        if (speculating && std::getenv("QWEN4_MTP_REPORT")) {
            std::fprintf(stderr, "MTP input=%d pairs=%d wide=%d full_wide=%d\n",
                         result.prompt_tokens, mtp_pairs, mtp_wide, mtp_full_wide);
        }
        if (result.completion_tokens > 0) {
            result.telemetry.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - decode_started).count();
        }
#ifdef QWEN4_ENABLE_SYCL
        if (use_gpu_) {
            const GpuStats g1 = gpu_.stats();
            auto & t = result.telemetry;
            t.h2d_bytes = g1.h2d_bytes >= g0.h2d_bytes ? (g1.h2d_bytes - g0.h2d_bytes) : 0;
            t.d2h_bytes = g1.d2h_bytes >= g0.d2h_bytes ? (g1.d2h_bytes - g0.d2h_bytes) : 0;
            t.h2d_ms = std::max(0.0, g1.h2d_ms - g0.h2d_ms);
            t.d2h_ms = std::max(0.0, g1.d2h_ms - g0.d2h_ms);
            t.pf_stream_experts = g1.pf_stream_experts >= g0.pf_stream_experts ? (g1.pf_stream_experts - g0.pf_stream_experts) : 0;
            t.pf_stream_bytes = g1.pf_stream_bytes >= g0.pf_stream_bytes ? (g1.pf_stream_bytes - g0.pf_stream_bytes) : 0;
            t.pf_stream_ms = std::max(0.0, g1.pf_stream_ms - g0.pf_stream_ms);
            t.pf_cpu_moe_ms = std::max(0.0, g1.pf_cpu_moe_ms - g0.pf_cpu_moe_ms);
            t.head_alias_restore_ms = std::max(0.0, g1.head_alias_restore_ms - g0.head_alias_restore_ms);
            t.moe_hits = g1.moe_hits >= g0.moe_hits ? (g1.moe_hits - g0.moe_hits) : 0;
            t.moe_lookups = g1.moe_lookups >= g0.moe_lookups ? (g1.moe_lookups - g0.moe_lookups) : 0;
            t.prefill_gpu_experts = g1.prefill_gpu_experts >= g0.prefill_gpu_experts ? (g1.prefill_gpu_experts - g0.prefill_gpu_experts) : 0;
            t.prefill_cpu_experts = g1.prefill_cpu_experts >= g0.prefill_cpu_experts ? (g1.prefill_cpu_experts - g0.prefill_cpu_experts) : 0;
            t.kv_grow_pages = g1.kv_grow_pages;
            t.kv_grow_max_pages = g1.kv_grow_max_pages;
            t.kv_host_pages = g1.kv_host_pages;
            t.pinned_host_bytes = g1.pinned_host_bytes;
        }
#endif
        finish_inference.completed = result.finish != FinishReason::cancelled;
        return result;
    } catch (...) {
        forget_cache();
        throw;
    }
}

} // namespace qwen4
