#include "resource_monitor.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <linux/perf_event.h>
#include <numeric>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace qwen4 {
namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

std::optional<uint64_t> cpu_time_us() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return std::nullopt;
    return (uint64_t(usage.ru_utime.tv_sec) + usage.ru_stime.tv_sec) * 1000000 +
           usage.ru_utime.tv_usec + usage.ru_stime.tv_usec;
}

json memory_sample() {
    std::ifstream mem("/proc/meminfo");
    uint64_t total = 0, available = 0;
    bool has_available = false;
    for (std::string key; mem >> key;) {
        if (key == "MemTotal:") mem >> total;
        if (key == "MemAvailable:") {
            has_available = bool(mem >> available);
            break;
        }
        std::string line;
        std::getline(mem, line);
    }

    std::ifstream statm("/proc/self/statm");
    uint64_t pages = 0, resident = 0;
    const long page_size = sysconf(_SC_PAGESIZE);
    const bool rss_ok = page_size > 0 && (statm >> pages >> resident);
    return {
        {"total_bytes", total ? json(total * 1024) : json(nullptr)},
        {"used_bytes", total && has_available && available <= total ? json((total - available) * 1024) : json(nullptr)},
        {"process_rss_bytes", rss_ok ? json(resident * page_size) : json(nullptr)}
    };
}

std::optional<uint64_t> read_counter(int fd) {
    uint64_t value = 0;
    if (read(fd, &value, sizeof(value)) != sizeof(value)) return std::nullopt;
    return value;
}

} // namespace

ResourceMonitor::ResourceMonitor(const std::string & pci_address, bool use_gpu) {
    if (!use_gpu) return;
    std::string pci_name = pci_address;
    std::replace(pci_name.begin(), pci_name.end(), ':', '_');
    std::vector<fs::path> devices;
    std::error_code error;
    for (fs::directory_iterator it("/sys/bus/event_source/devices", error), end;
         !error && it != end; it.increment(error)) {
        const auto name = it->path().filename().string();
        if (name == "i915" || name.starts_with("i915_")) devices.push_back(it->path());
    }
    // Older i915 exposes a single PMU without a PCI suffix.
    const auto selected = std::find_if(devices.begin(), devices.end(), [&](const auto & device) {
        return device.filename().string() == "i915_" + pci_name;
    });
    const bool single = devices.size() == 1 && (pci_name.empty() || devices.front().filename() == "i915");
    if (selected == devices.end() && !single) return;
    const auto device = selected == devices.end() ? devices.front() : *selected;
    uint32_t type = 0;
    if (!(std::ifstream(device / "type") >> type)) return;
    const auto events = device / "events";
    for (fs::directory_iterator it(events, error), end; !error && it != end; it.increment(error)) {
        auto name = it->path().filename().string();
        if (!name.ends_with("-busy")) continue;
        std::string config, unit;
        if (!(std::ifstream(it->path()) >> config) ||
            !(std::ifstream(events / (name + ".unit")) >> unit) ||
            !config.starts_with("config=") || unit != "ns") continue;
        char * end_ptr = nullptr;
        const char * value = config.c_str() + 7;
        const auto event = std::strtoull(value, &end_ptr, 0);
        if (end_ptr == value || *end_ptr != '\0') continue;
        perf_event_attr attr{};
        attr.size = sizeof(attr);
        attr.type = type;
        attr.config = event;
        const int fd = static_cast<int>(syscall(SYS_perf_event_open, &attr, -1, 0, -1, PERF_FLAG_FD_CLOEXEC));
        if (fd >= 0) {
            name.resize(name.size() - 5);
            engines_.push_back({std::move(name), fd, read_counter(fd)});
        }
    }
}

ResourceMonitor::~ResourceMonitor() {
    for (const auto & engine : engines_) close(engine.fd);
}

nlohmann::json ResourceMonitor::snapshot() {
    std::lock_guard lock(mutex_);
    const auto now = Clock::now();
    if (sampled_at_ != Clock::time_point{} && now - sampled_at_ < std::chrono::milliseconds(500)) {
        return sample_;
    }
    const auto elapsed_us = std::chrono::duration<double, std::micro>(now - sampled_at_).count();
    const bool has_previous = sampled_at_ != Clock::time_point{};
    json host_cpu = nullptr, process_cores = nullptr;
    std::ifstream stat("/proc/stat");
    std::string label;
    std::array<uint64_t, 8> ticks{};
    if (stat >> label && label == "cpu" &&
        std::all_of(ticks.begin(), ticks.end(), [&](auto & tick) { return bool(stat >> tick); })) {
        const auto total = std::accumulate(ticks.begin(), ticks.end(), uint64_t{0});
        const auto idle = ticks[3] + ticks[4];
        if (cpu_total_ && cpu_idle_ && total > *cpu_total_ && idle >= *cpu_idle_) {
            host_cpu = std::clamp(100.0 - 100.0 * (idle - *cpu_idle_) / (total - *cpu_total_), 0.0, 100.0);
        }
        cpu_total_ = total;
        cpu_idle_ = idle;
    }
    const auto process = cpu_time_us();
    if (has_previous && process_cpu_ && process && *process >= *process_cpu_) {
        process_cores = (*process - *process_cpu_) / elapsed_us;
    }
    process_cpu_ = process;

    json engines = json::object();
    for (auto & engine : engines_) {
        const auto busy = read_counter(engine.fd);
        json percent = nullptr;
        if (has_previous && engine.previous && busy && *busy >= *engine.previous) {
            percent = std::clamp(100.0 * (*busy - *engine.previous) / (elapsed_us * 1000), 0.0, 100.0);
        }
        engine.previous = busy;
        engines[engine.name] = percent;
    }
    sampled_at_ = now;
    sample_ = {{"cpu", {{"host_percent", host_cpu}, {"process_cores", process_cores}}},
               {"memory", memory_sample()}, {"gpu_engines", std::move(engines)}};
    return sample_;
}

} // namespace qwen4
