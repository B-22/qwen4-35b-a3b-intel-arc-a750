#pragma once

#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <vector>
#include <sched.h>

namespace qwen4 {

inline std::string model_path_from_env() {
    const char * path = std::getenv("QWEN4_MODEL_PATH");
    return path ? path : "";
}

inline std::vector<int> available_core_cpus(const cpu_set_t & allowed) {
    std::vector<int> cpus;
    std::set<std::string> seen_siblings;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        std::ifstream topology("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                               "/topology/thread_siblings_list");
        std::string siblings;
        if (!(topology >> siblings) || seen_siblings.insert(siblings).second) {
            cpus.push_back(cpu);
        }
    }
    return cpus;
}

inline int default_gpu_threads(int fallback) {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return fallback;
    const auto cpus = available_core_cpus(allowed);
    return cpus.empty() ? fallback : static_cast<int>(cpus.size());
}

inline void configure_runtime_env() {
    // Disable CPU-mapped copies before Level Zero initializes on small-BAR devices.
    setenv("NEOReadDebugKeys", "1", 0);
    setenv("ExperimentalH2DCpuCopyThreshold", "0", 0);
    setenv("ExperimentalD2HCpuCopyThreshold", "0", 0);
    setenv("ExperimentalCopyThroughLock", "0", 0);
    setenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "0", 0);
    setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu", 0);
    // Preserve the host thread affinity used by the MoE bridge.
    setenv("KMP_AFFINITY", "disabled", 0);
}

} // namespace qwen4
