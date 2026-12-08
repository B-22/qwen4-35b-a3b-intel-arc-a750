#pragma once

#include "gguf_loader.hpp"
#include "gpu_bridge.hpp"
#include "quant.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace qwen4 {

// Persistent host thread pool that computes the experts a decode step could not
// find in the VRAM cache. The main thread takes part in the arithmetic itself
// (it is blocked on the result anyway) and the workers are pinned to their own
// cores.
//
// Every layer is one flat batch of small tasks claimed from a single counter:
//
//   [0, n1)        gate/up rows of one expert, 8 rows per task, every token row
//                  of that expert; the task completing an expert's last chunk
//                  also applies SwiGLU + q8_K quant and raises `ready`
//   [n1, n1 + n3)  down projection of 64 output rows for every token row,
//                  accumulating that row's missing experts in routing order
//
// Down tasks only wait on the experts they need, so a single missing expert
// still spreads over all threads and there is no global barrier. The thread
// that finishes the last task publishes MoeCpuOut::seq.
//
// Between jobs the workers spin (default a few ms) and then sleep on a futex,
// so the cores are free for OpenMP regions (QSA attention, MTP draft) via
// suspend().
class MoeWorkerPool {
public:
    MoeWorkerPool() = default;
    ~MoeWorkerPool();
    MoeWorkerPool(const MoeWorkerPool &) = delete;
    MoeWorkerPool & operator=(const MoeWorkerPool &) = delete;

    // `worker_cpus` may be empty: then the main thread does everything alone.
    bool start(const Qwen4Weights & weights, const std::vector<int> & worker_cpus, std::string & err);
    void stop();

    // Blocks until out->seq == db->seq. `db` must already be visible to the host
    // (moe_doorbell_ready) and `n_rows` is the number of populated rows (1 or 2).
    // Returns false if a worker hit an internal error (caller must not use y).
    bool run(const Qwen4LayerWeights & lw, const MoeDoorbell * db, MoeCpuOut * out, int32_t n_rows);
    // 0 = ok, 1 = bad expert id, 2 = too many distinct experts, 3 = a worker
    // stalled on unfinished gate/up tasks, 4 = the batch did not complete, 5 = overflow.
    uint32_t last_error() const { return job_ ? job_->error.load(std::memory_order_acquire) : 0; }

    // Parks every worker in a sleeping state so OpenMP regions started by the
    // main thread get the whole machine. resume() makes them spin again.
    void suspend();
    void resume();
    bool suspended() const { return suspend_flag_.load(std::memory_order_acquire); }

    // How long idle workers spin before sleeping on a futex (0 = always sleep).
    void set_spin_us(uint32_t us) { spin_us_.store(us, std::memory_order_relaxed); }

    int32_t n_threads_total() const { return static_cast<int32_t>(workers_.size()) + 1; }
    static constexpr int max_workers() { return MAXG - 1; }
    uint64_t jobs_done() const { return jobs_done_.load(std::memory_order_relaxed); }
    uint64_t experts_done() const { return experts_done_.load(std::memory_order_relaxed); }
    uint64_t busy_ns() const { return busy_ns_.load(std::memory_order_relaxed); }

private:
    static constexpr int MAXG = BRIDGE_MAX_ROWS * N_EXPERTS_USED; // 16
    static constexpr int S1_ROWS = 8;                            // gate/up rows per task
    static constexpr int S1_CHUNKS = D_FF_EXP / S1_ROWS;          // 64
    static constexpr int S3_ROWS = 64;                           // output rows per task
    static constexpr int MAX_TASKS = MAXG * S1_CHUNKS + D_MODEL / S3_ROWS;

    struct alignas(64) Job {
        const Qwen4LayerWeights * lw = nullptr;
        const MoeDoorbell * db = nullptr;
        MoeCpuOut * out = nullptr;
        uint32_t seq = 0;
        int32_t n_rows = 1;
        int32_t n_groups = 0;
        // Read by a worker before it can validate the epoch (the epoch check happens in the
        // claim), so the counts must be atomic: the main thread may already be publishing the
        // next job while a late worker is still reading these.
        std::atomic<int32_t> n_tasks1{0};
        std::atomic<int32_t> n_tasks3{0};
        int32_t participants = 1;
        // Batch head = (epoch << 32) | next task. A thread of an older job can
        // never claim work of a newer one: the epoch check makes its claim fail.
        uint32_t epoch = 0;
        alignas(64) std::atomic<uint64_t> head{0};
        int32_t g_exp[MAXG]{};
        uint8_t g_rows[MAXG]{};
        float g_w[MAXG][BRIDGE_MAX_ROWS]{};
        int32_t row_ngrp[BRIDGE_MAX_ROWS]{};
        int32_t row_groups[BRIDGE_MAX_ROWS][N_EXPERTS_USED]{};

        alignas(64) std::atomic<uint32_t> tasks_done{0};
        alignas(64) std::atomic<uint32_t> chunks_done[MAXG][BRIDGE_MAX_ROWS]{};
        alignas(64) std::atomic<uint32_t> ready[MAXG][BRIDGE_MAX_ROWS]{};
        std::atomic<uint32_t> error{0};

        // Diagnostics (relaxed): per participating thread, 1 = idle, 2 = in the batch.
        alignas(64) std::atomic<uint32_t> thread_state[MAXG]{};
        alignas(64) std::atomic<uint32_t> thread_pending[MAXG]{};
        // Owner (slot + 1) of every claimed-but-unfinished task, 0 once it is done.
        alignas(64) std::atomic<uint32_t> task_owner[MAX_TASKS]{};
        // Diagnostics: host time (us) at which the main thread entered run().
        double t_run0 = 0.0;

        alignas(32) BlockQ8_K xq[BRIDGE_MAX_ROWS][D_MODEL / 256];
        alignas(32) float gu[MAXG][BRIDGE_MAX_ROWS][2][D_FF_EXP];
        alignas(32) BlockQ8_K hq[MAXG][BRIDGE_MAX_ROWS][D_FF_EXP / 256];
    };
    static_assert(offsetof(Job, head) % 64 == 0, "head must own its cache line");

    void worker_loop(int cpu, int slot);
    static int64_t claim_task(Job & job, uint32_t epoch, uint32_t n_tasks);
    void run_stages(Job & job, uint32_t epoch, int slot);
    void stage1_task(Job & job, uint32_t t);
    void stage3_task(Job & job, uint32_t j);
    bool stage3_ready(const Job & job, uint32_t j) const;
    void task_done(Job & job);
    void publish(Job & job);
    void wake_idle();

    alignas(64) std::atomic<uint32_t> job_seq_{0};
    alignas(64) std::atomic<uint32_t> suspend_flag_{0};
    alignas(64) std::atomic<uint32_t> parked_count_{0};
    alignas(64) std::atomic<uint32_t> stop_flag_{0};
    std::atomic<uint64_t> jobs_done_{0};
    std::atomic<uint64_t> experts_done_{0};
    std::atomic<uint64_t> busy_ns_{0};

    std::unique_ptr<Job> job_;
    std::vector<std::thread> workers_;
    std::vector<int> worker_cpus_;
    std::atomic<uint32_t> spin_us_{20000};
    bool started_ = false;
public:
    // Human-readable snapshot of a stuck batch (empty when everything is idle).
    std::string debug_dump() const;
};

} // namespace qwen4
