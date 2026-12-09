#include "resource_monitor.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <linux/perf_event.h>
#include <map>
#include <numeric>
#include <sstream>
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

std::optional<int64_t> read_i64_file(const fs::path & path) {
    if (path.empty()) return std::nullopt;
    std::ifstream in(path);
    int64_t v = 0;
    if (!(in >> v)) return std::nullopt;
    return v;
}

std::optional<uint64_t> read_u64_file(const fs::path & path) {
    if (path.empty()) return std::nullopt;
    std::ifstream in(path);
    uint64_t v = 0;
    if (!(in >> v)) return std::nullopt;
    return v;
}

std::string read_str_file(const fs::path & path) {
    if (path.empty()) return {};
    std::ifstream in(path);
    std::string s;
    std::getline(in, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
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

// Parse /proc/self/fdinfo/* for DRM xe/i915 engine cycle counters (works without root).
std::map<std::string, std::pair<uint64_t, uint64_t>> read_drm_fdinfo_cycles() {
    std::map<std::string, std::pair<uint64_t, uint64_t>> acc;
    std::error_code ec;
    for (fs::directory_iterator it("/proc/self/fdinfo", ec), end; !ec && it != end; it.increment(ec)) {
        std::ifstream in(it->path());
        if (!in) continue;
        std::map<std::string, uint64_t> cyc, tot;
        bool is_drm = false;
        std::string line;
        while (std::getline(in, line)) {
            if (line.rfind("drm-cycles-", 0) == 0) {
                const auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                const std::string eng = line.substr(11, colon - 11);
                uint64_t val = 0;
                std::istringstream ss(line.substr(colon + 1));
                if (ss >> val) {
                    cyc[eng] = val;
                    is_drm = true;
                }
            } else if (line.rfind("drm-total-cycles-", 0) == 0) {
                const auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                const std::string eng = line.substr(17, colon - 17);
                uint64_t val = 0;
                std::istringstream ss(line.substr(colon + 1));
                if (ss >> val) {
                    tot[eng] = val;
                    is_drm = true;
                }
            }
        }
        if (!is_drm) continue;
        for (const auto & [eng, c] : cyc) {
            auto tit = tot.find(eng);
            if (tit == tot.end()) continue;
            auto & dst = acc[eng];
            dst.first += c;
            dst.second = std::max(dst.second, tit->second);
        }
    }
    return acc;
}

fs::path find_gpu_sysfs_dir(const std::string & pci_address) {
    std::error_code ec;
    fs::path fallback;
    for (fs::directory_iterator it("/sys/class/drm", ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
        const fs::path dev = it->path() / "device";
        if (!fs::exists(dev, ec)) continue;
        const fs::path real_dev = fs::canonical(dev, ec);
        if (ec) continue;
        if (!pci_address.empty() && real_dev.filename().string() == pci_address) {
            return real_dev;
        }
        if (fallback.empty()) fallback = real_dev;
    }
    return fallback;
}

} // namespace

ResourceMonitor::ResourceMonitor(const std::string & pci_address, bool use_gpu) {
    if (!use_gpu) return;

    // Locate DRM sysfs device for hwmon & GT frequency telemetry (works for both xe and i915).
    gpu_dev_dir_ = find_gpu_sysfs_dir(pci_address);
    std::error_code ec;
    if (!gpu_dev_dir_.empty()) {
        const fs::path hwmon_root = gpu_dev_dir_ / "hwmon";
        if (fs::exists(hwmon_root, ec)) {
            for (fs::directory_iterator it(hwmon_root, ec), end; !ec && it != end; it.increment(ec)) {
                if (it->is_directory(ec)) {
                    hwmon_dir_ = it->path();
                    break;
                }
            }
        }
        const fs::path xe_freq = gpu_dev_dir_ / "tile0" / "gt0" / "freq0";
        if (fs::exists(xe_freq, ec)) {
            freq_dir_ = xe_freq;
        }
    }

    // Try i915 PMU first.
    std::string pci_name = pci_address;
    std::replace(pci_name.begin(), pci_name.end(), ':', '_');
    std::vector<fs::path> devices;
    for (fs::directory_iterator it("/sys/bus/event_source/devices", ec), end;
         !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (name == "i915" || name.starts_with("i915_")) devices.push_back(it->path());
    }
    const auto selected = std::find_if(devices.begin(), devices.end(), [&](const auto & device) {
        return device.filename().string() == "i915_" + pci_name;
    });
    const bool single = devices.size() == 1 && (pci_name.empty() || devices.front().filename() == "i915");
    if (selected != devices.end() || single) {
        const auto device = selected == devices.end() ? devices.front() : *selected;
        uint32_t type = 0;
        if (std::ifstream(device / "type") >> type) {
            const auto events = device / "events";
            for (fs::directory_iterator it(events, ec), end; !ec && it != end; it.increment(ec)) {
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
    }

    // On xe driver (or when i915 PMU is unavailable), fall back to DRM fdinfo cycle counters.
    if (engines_.empty()) {
        use_drm_fdinfo_ = true;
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
    if (!engines_.empty()) {
        for (auto & engine : engines_) {
            const auto busy = read_counter(engine.fd);
            json percent = nullptr;
            if (has_previous && engine.previous && busy && *busy >= *engine.previous) {
                percent = std::clamp(100.0 * (*busy - *engine.previous) / (elapsed_us * 1000), 0.0, 100.0);
            }
            engine.previous = busy;
            engines[engine.name] = percent;
        }
    } else if (use_drm_fdinfo_) {
        const auto cur = read_drm_fdinfo_cycles();
        for (const auto & [eng, pair] : cur) {
            auto & prev = fd_engines_[eng];
            json percent = nullptr;
            if (has_previous && prev.valid && pair.first >= prev.cycles && pair.second > prev.total) {
                percent = std::clamp(
                    100.0 * static_cast<double>(pair.first - prev.cycles) / static_cast<double>(pair.second - prev.total),
                    0.0, 100.0);
            }
            prev.cycles = pair.first;
            prev.total = pair.second;
            prev.valid = true;
            engines[eng] = percent;
        }
    }

    // GPU hardware sensors (temperature, wattage, clock, fan).
    json gpu_hw = json::object();
    if (!hwmon_dir_.empty()) {
        std::error_code ec;
        for (int idx = 1; idx <= 4; ++idx) {
            const auto lbl = read_str_file(hwmon_dir_ / ("temp" + std::to_string(idx) + "_label"));
            const auto val = read_i64_file(hwmon_dir_ / ("temp" + std::to_string(idx) + "_input"));
            if (val) {
                const double c = static_cast<double>(*val) / 1000.0;
                if (lbl == "pkg" || (lbl.empty() && !gpu_hw.contains("temp_pkg_c"))) gpu_hw["temp_pkg_c"] = c;
                else if (lbl == "vram") gpu_hw["temp_vram_c"] = c;
            }
        }
        if (const auto fan = read_i64_file(hwmon_dir_ / "fan1_input")) gpu_hw["fan_rpm"] = *fan;
        if (const auto pmax = read_u64_file(hwmon_dir_ / "power2_max")) gpu_hw["power_cap_w"] = static_cast<double>(*pmax) / 1e6;
        else if (const auto pmax1 = read_u64_file(hwmon_dir_ / "power1_max")) gpu_hw["power_cap_w"] = static_cast<double>(*pmax1) / 1e6;

        auto energy = read_u64_file(hwmon_dir_ / "energy2_input");
        if (!energy) energy = read_u64_file(hwmon_dir_ / "energy1_input");
        if (energy) {
            if (has_previous && prev_energy_uj_ && *energy >= *prev_energy_uj_ && elapsed_us > 0) {
                gpu_hw["power_w"] = static_cast<double>(*energy - *prev_energy_uj_) / elapsed_us;
            }
            prev_energy_uj_ = energy;
        }
    }
    if (!freq_dir_.empty()) {
        if (const auto act = read_i64_file(freq_dir_ / "act_freq")) gpu_hw["freq_mhz"] = *act;
        if (const auto mx = read_i64_file(freq_dir_ / "max_freq")) gpu_hw["freq_max_mhz"] = *mx;
    }

    sampled_at_ = now;
    sample_ = {{"cpu", {{"host_percent", host_cpu}, {"process_cores", process_cores}}},
               {"memory", memory_sample()},
               {"gpu_engines", std::move(engines)},
               {"gpu_hw", std::move(gpu_hw)}};
    return sample_;
}

} // namespace qwen4
