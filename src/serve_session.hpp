#pragma once

#include "model.hpp"
#include "mtp.hpp"
#include "tokenizer.hpp"

#ifdef QWEN4_ENABLE_SYCL
#include "gpu_backend.hpp"
#endif

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace qwen4 {

struct ServeOptions {
    std::string model_path;
    std::string device = "auto";
    int32_t max_ctx = DEFAULT_MAX_CTX;
    // Prefill chunk. 2048 against 512: ~1.5x prefill speed for ~420 MB more scratch.
    int32_t batch = 2048;
    int32_t threads = 0;
    int32_t qsa_ctx = DEFAULT_QSA_CTX;
    size_t vram_cache_mb = 6144;
    size_t cache_slots = 3;
    bool mtp = false;
};

struct ChatPrompt {
    std::vector<int32_t> tokens;
    // Sorted prefix lengths at which to retain a checkpoint, including the full prompt.
    std::vector<int32_t> checkpoints;
};

struct GenerateOptions {
    int32_t max_tokens = 0;
    double temperature = 1.0;
    double top_p = 1.0;
    double frequency_penalty = 0.0;
    double presence_penalty = 0.0;
    std::optional<uint64_t> seed;
    bool cache_prompt = true;
};

enum class FinishReason { stop, length, cancelled };

struct GenerateResult {
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t completion_tokens = 0;
    FinishReason finish = FinishReason::stop;
};

struct InferenceRates {
    std::optional<double> prefill;
    std::optional<double> decode;
};

enum class InferencePhase { idle, prefill, decode };

struct InferenceSpeed {
    static constexpr std::array<size_t, 3> windows{1, 5, 15};
    InferencePhase phase;
    InferenceRates live;
    size_t completed_requests;
    std::array<InferenceRates, windows.size()> averages{};
};

struct SlotMetrics {
    size_t id = 0;
    int32_t tokens = 0;
    size_t checkpoints = 0;
    bool active = false;
};

struct SessionMetrics {
    int32_t max_ctx = 0;
    int32_t batch = 0;
    bool mtp_enabled = false;
    size_t cache_slots_total = 1;
    size_t cache_slots_used = 0;
    size_t active_slot = 0;
    int32_t active_context_tokens = 0;
    size_t active_checkpoints = 0;
    int32_t vram_cache_slots = 0;
    uint64_t moe_hits = 0;
    uint64_t moe_total = 0;
    uint64_t total_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_cached_tokens = 0;
    uint64_t total_completion_tokens = 0;
    std::vector<SlotMetrics> slots;
};

class ServeSession {
public:
    explicit ServeSession(const ServeOptions & opts);

    const Tokenizer & tokenizer() const { return tokenizer_; }
    const char * backend() const { return use_gpu_ ? "gpu" : "cpu"; }
    const std::string & gpu_name() const { return gpu_name_; }
    const std::string & gpu_pci_address() const { return gpu_pci_address_; }
    uint64_t gpu_memory_bytes() const { return gpu_memory_bytes_; }
    size_t vram_mib() const { return vram_mib_.load(); }
    int waiting_requests() const { return waiting_requests_.load(); }
    InferenceSpeed inference_speed() const;
    SessionMetrics session_metrics() const;

    // emit returns false when a stop sequence is found or the client disconnects.
    GenerateResult generate(const ChatPrompt & prompt, const GenerateOptions & options,
                            const std::function<bool(int32_t)> & emit,
                            const std::function<bool()> & alive);

private:
    struct Checkpoint {
        Qwen4PrefixState trunk;
        Qwen4MtpDraft::Checkpoint draft;
        std::array<float, HC_DIM> last_residual{};
    };

    struct SessionSlot {
        Qwen4State state;
        std::optional<Qwen4MtpDraft> draft;
        std::vector<int32_t> history;
        std::vector<Checkpoint> checkpoints;
        std::vector<float> prompt_logits;
        int32_t last_prompt_size = 0;
        std::array<std::vector<uint16_t>, N_QSA_LAYERS> pooled_k;
        std::optional<Qwen4PrefixState> swapped_prefix;
        uint64_t last_used = 0;
    };

    Qwen4Model model_;
#ifdef QWEN4_ENABLE_SYCL
    Qwen4GpuEngine gpu_;
#endif
    std::vector<std::unique_ptr<SessionSlot>> slots_;
    size_t active_slot_ = 0;
    uint64_t slot_clock_ = 0;
    Tokenizer tokenizer_;
    std::vector<float> logits_;
    std::vector<float> first_logits_;
    std::vector<float> residuals_;
    std::vector<float> draft_res_; // a prefill chunk's draft eh_proj rows from the GPU
    int32_t gpu_draft_prefix_ = 0;
    int32_t max_ctx_;
    int32_t batch_;
    int32_t threads_;
    bool mtp_enabled_ = false;
    bool use_gpu_ = false;
    std::string gpu_name_;
    std::string gpu_pci_address_;
    uint64_t gpu_memory_bytes_ = 0;
    std::atomic<size_t> vram_mib_{0};
    std::atomic<int> waiting_requests_{0};
    mutable std::mutex speed_mutex_;
    InferencePhase phase_ = InferencePhase::idle;
    InferenceRates live_rates_;
    std::array<InferenceRates, InferenceSpeed::windows.back()> recent_rates_{};
    size_t completed_requests_ = 0;
    // Live session stats (updated under speed_mutex_ so /metrics never blocks on inference mutex_)
    SessionMetrics metrics_snapshot_;
    std::timed_mutex mutex_;

    SessionSlot & slot() { return *slots_[active_slot_]; }
    const SessionSlot & slot() const { return *slots_[active_slot_]; }
    void select_slot(const ChatPrompt & prompt, bool cache);
    void refresh_metrics_snapshot(const GenerateResult * finished = nullptr);
    void forward(const int32_t * tokens, int32_t count, float * logits, ForwardCapture & capture);
    void forget_cache();
    int32_t prefill(const ChatPrompt & prompt, bool cache, const std::function<bool()> & alive);
    int32_t propose_on_host(const int32_t * tokens, int32_t count);
};

} // namespace qwen4
