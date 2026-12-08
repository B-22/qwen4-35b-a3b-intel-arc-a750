#pragma once

#include "qwen4_config.hpp"

#include <atomic>
#include <cstdint>
#include <cstddef>

namespace qwen4 {

// Decode-time MoE handoff between the GPU router kernel and the host worker pool.
//
// On the current Intel runtime a running kernel never observes host writes and
// its own writes only become visible when it completes, so the handoff is built
// around kernel launch boundaries:
//
//   GPU: [router kernel] -> writes payload, then `seq` into pinned MoeDoorbell
//   CPU: spins for `seq`, computes the cache-missing experts, writes y + `seq`
//   GPU: the next launched kernel reads `y` directly from pinned host memory
//
// One slot per layer: layer L's slot is never reused before layer L of the
// following decode step, which is separated by a full model pass.

inline constexpr int32_t BRIDGE_MAX_ROWS = 2; // 1 = decode, 2 = MTP verification
inline constexpr uint32_t BRIDGE_MAGIC = 0x4D4F4531u; // 'MOE1'

struct alignas(64) MoeDoorbell {
    // Payload (written first).
    float   x[BRIDGE_MAX_ROWS][D_MODEL];
    int32_t ids[BRIDGE_MAX_ROWS][N_EXPERTS_USED];
    float   w[BRIDGE_MAX_ROWS][N_EXPERTS_USED];
    int32_t miss_ids[BRIDGE_MAX_ROWS][N_EXPERTS_USED];
    float   miss_w[BRIDGE_MAX_ROWS][N_EXPERTS_USED];
    int32_t n_miss[BRIDGE_MAX_ROWS];
    int32_t n_hit[BRIDGE_MAX_ROWS];
    uint32_t magic;
    uint32_t checksum; // sum of ids and miss counts; guards against torn visibility

    // Publication flag on its own cache line (written last, release).
    alignas(64) uint32_t seq;
};
static_assert(offsetof(MoeDoorbell, seq) % 64 == 0, "seq must own its cache line");

struct alignas(64) MoeCpuOut {
    // Weighted sum of the CPU-computed expert outputs per row (all zero if there
    // were no misses). Read directly by the next layer's hyper-connection kernel.
    float y[BRIDGE_MAX_ROWS][D_MODEL];
    alignas(64) uint32_t seq; // == MoeDoorbell::seq once y is complete (release)
};
static_assert(offsetof(MoeCpuOut, seq) % 64 == 0, "seq must own its cache line");

inline uint32_t moe_doorbell_checksum(int32_t n_rows, const int32_t (*ids)[N_EXPERTS_USED],
                                      const int32_t * n_miss) {
    uint32_t sum = 0;
    for (int r = 0; r < n_rows; ++r) {
        for (int k = 0; k < N_EXPERTS_USED; ++k) {
            sum = sum * 31u + static_cast<uint32_t>(ids[r][k]) * 7u + static_cast<uint32_t>(k);
        }
        sum = sum * 1315423911u + static_cast<uint32_t>(n_miss[r]);
    }
    return sum;
}

// Returns true once the doorbell for `seq` is completely visible.
// `n_rows` selects how many row payloads the router kernel wrote.
inline bool moe_doorbell_ready(const MoeDoorbell * db, uint32_t seq, int32_t n_rows) {
    auto & seq_flag = *const_cast<uint32_t *>(&db->seq);
    if (std::atomic_ref<uint32_t>(seq_flag).load(std::memory_order_acquire) != seq) return false;
    if (db->magic != BRIDGE_MAGIC) return false;
    for (int r = 0; r < n_rows; ++r) {
        if (db->n_miss[r] < 0 || db->n_miss[r] > N_EXPERTS_USED) return false;
    }
    return db->checksum == moe_doorbell_checksum(n_rows, db->ids, db->n_miss);
}

inline bool moe_cpu_out_ready(const MoeCpuOut * out, uint32_t seq) {
    auto & seq_flag = *const_cast<uint32_t *>(&out->seq);
    return std::atomic_ref<uint32_t>(seq_flag).load(std::memory_order_acquire) == seq;
}

} // namespace qwen4
