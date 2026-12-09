#pragma once

#include "nlohmann/json.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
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
    struct FdEnginePrev {
        uint64_t cycles = 0;
        uint64_t total = 0;
        bool valid = false;
    };

    std::mutex mutex_;
    Clock::time_point sampled_at_{};
    std::optional<uint64_t> cpu_total_, cpu_idle_, process_cpu_;
    std::vector<Engine> engines_;
    bool use_drm_fdinfo_ = false;
    std::map<std::string, FdEnginePrev> fd_engines_;
    std::filesystem::path gpu_dev_dir_;
    std::filesystem::path hwmon_dir_;
    std::filesystem::path freq_dir_;
    std::optional<uint64_t> prev_energy_uj_;
    nlohmann::json sample_;
};

} // namespace qwen4
