#pragma once

#include "nlohmann/json.hpp"

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace qwen4 {

class ResourceMonitor {
public:
    explicit ResourceMonitor(const std::string & gpu_pci_address, bool use_gpu);
    ~ResourceMonitor();
    ResourceMonitor(const ResourceMonitor &) = delete;
    ResourceMonitor & operator=(const ResourceMonitor &) = delete;

    nlohmann::json snapshot();

private:
    using Clock = std::chrono::steady_clock;
    struct Engine {
        std::string name;
        int fd;
        std::optional<uint64_t> previous;
    };

    std::mutex mutex_;
    Clock::time_point sampled_at_{};
    std::optional<uint64_t> cpu_total_, cpu_idle_, process_cpu_;
    std::vector<Engine> engines_;
    nlohmann::json sample_;
};

} // namespace qwen4
