#include "moe_bridge.hpp"
#include "cpu_ops.hpp"

#include <sched.h>
#include <pthread.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>

namespace qwen4 {

namespace {

// Unconditional on purpose: the caller picked the CPUs from the affinity mask
// it had before pinning the main thread, and a thread created afterwards only
// inherits that narrower mask.
void pin_to_cpu(int cpu) {
    if (cpu < 0) return;
    cpu_set_t want;
    CPU_ZERO(&want);
    CPU_SET(cpu, &want);
    pthread_setaffinity_np(pthread_self(), sizeof(want), &want);
}

inline double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr size_t GATE_ROW_BYTES = (D_MODEL / 256) * sizeof(BlockIQ4_XS); // 1088
constexpr size_t DOWN_ROW_BYTES = (D_FF_EXP / 256) * sizeof(BlockQ4_K);  // 144
static_assert(EXP_GATE_BYTES == D_FF_EXP * GATE_ROW_BYTES, "expert layout mismatch");
static_assert(EXP_DOWN_BYTES == D_MODEL * DOWN_ROW_BYTES, "expert layout mismatch");

// A batch that has not completed after this long is stalled (a worker can be
// descheduled for a few milliseconds; anything in the seconds is a lost task).
constexpr double STALL_LIMIT_US = 2.0e6;

} // namespace

MoeWorkerPool::~MoeWorkerPool() {
    stop();
}

bool MoeWorkerPool::start(const Qwen4Weights & weights, const std::vector<int> & worker_cpus, std::string & err) {
    if (started_) return true;
    // Worker slots are 1..worker_cpus.size() and must fit the per-thread diagnostic arrays.
    if (worker_cpus.size() > static_cast<size_t>(max_workers())) {
        err = "too many MoE bridge workers (max " + std::to_string(max_workers()) + ")";
        return false;
    }
    for (int32_t il = 0; il < N_LAYERS; ++il) {
        if (weights.layers[il].ffn_gate_exps.type != GGMLType::IQ4_XS ||
            weights.layers[il].ffn_down_exps.type != GGMLType::Q4_K) {
            err = "MoeWorkerPool only supports IQ4_XS/Q4_K experts";
            return false;
        }
    }
    job_ = std::make_unique<Job>();
    worker_cpus_ = worker_cpus;
    started_ = true;
    stop_flag_.store(0);
    suspend_flag_.store(0);
    parked_count_.store(0);
    for (size_t i = 0; i < worker_cpus_.size(); ++i) {
        try {
            workers_.emplace_back([this, i]() { worker_loop(worker_cpus_[i], static_cast<int>(i) + 1); });
        } catch (const std::exception & e) {
            err = std::string("failed to start MoE worker thread: ") + e.what();
            stop();
            return false;
        }
    }
    return true;
}

// Publishes a value with the "solo job" bit clear: sleeping workers wake up,
// advance their `seen` marker and re-check the suspend / stop flags without
// touching the job state.
void MoeWorkerPool::wake_idle() {
    const uint32_t cur = job_seq_.load(std::memory_order_relaxed);
    job_seq_.store((cur & ~1u) + 2, std::memory_order_release);
    job_seq_.notify_all();
}

void MoeWorkerPool::stop() {
    if (!started_) return;
    stop_flag_.store(1, std::memory_order_release);
    suspend_flag_.store(0, std::memory_order_release);
    suspend_flag_.notify_all();
    wake_idle();
    for (auto & t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
    started_ = false;
}

void MoeWorkerPool::suspend() {
    if (!started_ || workers_.empty()) return;
    suspend_flag_.store(1, std::memory_order_release);
    wake_idle();
    const uint32_t n = static_cast<uint32_t>(workers_.size());
    while (parked_count_.load(std::memory_order_acquire) < n) {
        if (stop_flag_.load(std::memory_order_acquire)) return;
        _mm_pause();
    }
}

void MoeWorkerPool::resume() {
    if (!started_) return;
    suspend_flag_.store(0, std::memory_order_release);
    suspend_flag_.notify_all();
}

bool MoeWorkerPool::run(const Qwen4LayerWeights & lw, const MoeDoorbell * db, MoeCpuOut * out, int32_t n_rows) {
    Job & job = *job_;
    const double t0 = now_us();

    // Group the misses by expert: rows of a verification pair usually share them.
    // Everything is staged in locals: the shared job state is only written after
    // the batch head has moved to the new epoch, so a worker that wakes up late
    // for the previous job can never pair an old head with new fields.
    int32_t total = 0;
    int32_t n_groups = 0;
    int32_t g_exp[MAXG]{};
    uint8_t g_rows[MAXG]{};
    float g_w[MAXG][BRIDGE_MAX_ROWS]{};
    int32_t row_ngrp[BRIDGE_MAX_ROWS]{};
    int32_t row_groups[BRIDGE_MAX_ROWS][N_EXPERTS_USED]{};
    for (int r = 0; r < n_rows; ++r) {
        const int32_t nm = db->n_miss[r];
        for (int k = 0; k < nm; ++k) {
            const int32_t e = db->miss_ids[r][k];
            if (e < 0 || e >= N_EXPERTS) {
                job.error.store(1, std::memory_order_relaxed);
                return false;
            }
            int32_t g = -1;
            for (int32_t i = 0; i < n_groups; ++i) {
                if (g_exp[i] == e) {
                    g = i;
                    break;
                }
            }
            if (g < 0) {
                if (n_groups >= MAXG) {
                    job.error.store(2, std::memory_order_relaxed);
                    return false;
                }
                g = n_groups++;
                g_exp[g] = e;
            }
            g_rows[g] |= static_cast<uint8_t>(1u << r);
            g_w[g][r] = db->miss_w[r][k];
            row_groups[r][row_ngrp[r]++] = g;
            ++total;
        }
    }

    if (total == 0) {
        std::atomic_thread_fence(std::memory_order_release);
        std::atomic_ref<uint32_t>(out->seq).store(db->seq, std::memory_order_relaxed);
        return true;
    }

    const bool pool_job = !workers_.empty() && !suspend_flag_.load(std::memory_order_acquire);
    // The batch epoch is the job index; it is also what workers read from the
    // published job_seq_, so a worker that wakes late can only ever claim work
    // of the job it was woken for. Moving the head comes before any other write.
    const uint32_t epoch = (job_seq_.load(std::memory_order_relaxed) >> 1) + 1;
    job.head.store(static_cast<uint64_t>(epoch) << 32, std::memory_order_relaxed);

    job.lw = &lw;
    job.db = db;
    job.out = out;
    job.seq = db->seq;
    job.n_rows = n_rows;
    job.n_groups = n_groups;
    job.epoch = epoch;
    std::memcpy(job.g_exp, g_exp, sizeof(g_exp));
    std::memcpy(job.g_rows, g_rows, sizeof(g_rows));
    std::memcpy(job.g_w, g_w, sizeof(g_w));
    std::memcpy(job.row_ngrp, row_ngrp, sizeof(row_ngrp));
    std::memcpy(job.row_groups, row_groups, sizeof(row_groups));

    for (int r = 0; r < n_rows; ++r) {
        quantize_row_q8_K(db->x[r], job.xq[r], D_MODEL);
    }

    job.participants = pool_job ? static_cast<int32_t>(workers_.size()) + 1 : 1;
    job.tasks_done.store(0, std::memory_order_relaxed);
    job.error.store(0, std::memory_order_relaxed);
    for (int32_t g = 0; g < job.n_groups; ++g) {
        for (int r = 0; r < n_rows; ++r) {
            job.chunks_done[g][r].store(0, std::memory_order_relaxed);
            job.ready[g][r].store(0, std::memory_order_relaxed);
        }
    }
    job.n_tasks1.store(job.n_groups * S1_CHUNKS, std::memory_order_relaxed);
    job.n_tasks3.store(D_MODEL / S3_ROWS, std::memory_order_relaxed);
    const int32_t n_owner = job.n_tasks1.load(std::memory_order_relaxed) + job.n_tasks3.load(std::memory_order_relaxed);
    for (int32_t i = 0; i < n_owner; ++i) job.task_owner[i].store(0, std::memory_order_relaxed);
    job.t_run0 = t0;

    job_seq_.store((epoch << 1) | (pool_job ? 1u : 0u), std::memory_order_release);
    if (pool_job) job_seq_.notify_all();

    run_stages(job, epoch, 0);
    // Other threads may still own claimed tasks: the job is complete only when
    // every task has been accounted for.
    const uint32_t total_tasks = static_cast<uint32_t>(job.n_tasks1.load(std::memory_order_relaxed) +
                                                       job.n_tasks3.load(std::memory_order_relaxed));
    const double deadline = now_us() + STALL_LIMIT_US;
    while (job.tasks_done.load(std::memory_order_acquire) != total_tasks) {
        if (now_us() > deadline) {
            if (job.error.load(std::memory_order_acquire) == 0) job.error.store(4, std::memory_order_release);
            return false;
        }
        _mm_pause();
    }
    busy_ns_.fetch_add(static_cast<uint64_t>((now_us() - t0) * 1000.0), std::memory_order_relaxed);
    jobs_done_.fetch_add(1, std::memory_order_relaxed);
    experts_done_.fetch_add(static_cast<uint64_t>(total), std::memory_order_relaxed);
    return job.error.load(std::memory_order_acquire) == 0;
}

void MoeWorkerPool::publish(Job & job) {
    std::atomic_ref<uint32_t>(job.out->seq).store(job.seq, std::memory_order_release);
}

void MoeWorkerPool::task_done(Job & job) {
    // acq_rel: the last finisher acquires every other thread's y stores.
    if (job.tasks_done.fetch_add(1, std::memory_order_acq_rel) + 1 ==
        static_cast<uint32_t>(job.n_tasks1.load(std::memory_order_relaxed) + job.n_tasks3.load(std::memory_order_relaxed))) {
        publish(job);
    }
}

void MoeWorkerPool::stage1_task(Job & job, uint32_t t) {
    const int32_t g = static_cast<int32_t>(t / S1_CHUNKS);
    const int32_t c = static_cast<int32_t>(t % S1_CHUNKS);
    const int32_t e = job.g_exp[g];
    const Qwen4LayerWeights & lw = *job.lw;
    const uint8_t * gate_base = lw.ffn_gate_exps.expert_ptr(e, EXP_GATE_BYTES);
    const uint8_t * up_base   = lw.ffn_up_exps.expert_ptr(e, EXP_UP_BYTES);
    const int32_t r0 = c * S1_ROWS;

    int active_rows[BRIDGE_MAX_ROWS];
    const BlockQ8_K * x_ptrs[BRIDGE_MAX_ROWS];
    int cnt = 0;
    for (int row = 0; row < job.n_rows; ++row) {
        if (job.g_rows[g] & (1u << row)) {
            active_rows[cnt] = row;
            x_ptrs[cnt] = job.xq[row];
            ++cnt;
        }
    }
    if (cnt == 1) {
        const int row = active_rows[0];
        float * gd = job.gu[g][row][0] + r0;
        float * ud = job.gu[g][row][1] + r0;
        const BlockQ8_K * xq = x_ptrs[0];
        for (int32_t i = 0; i < S1_ROWS; ++i) {
            const size_t roff = static_cast<size_t>(r0 + i) * GATE_ROW_BYTES;
            _mm_prefetch(gate_base + roff + S1_ROWS * GATE_ROW_BYTES, _MM_HINT_T0);
            _mm_prefetch(up_base + roff + S1_ROWS * GATE_ROW_BYTES, _MM_HINT_T0);
            gd[i] = vec_dot_iq4_xs_q8_K(gate_base + roff, xq, D_MODEL);
            ud[i] = vec_dot_iq4_xs_q8_K(up_base + roff, xq, D_MODEL);
        }
    } else if (cnt >= 2) {
        float gd_tmp[BRIDGE_MAX_ROWS];
        float ud_tmp[BRIDGE_MAX_ROWS];
        for (int32_t i = 0; i < S1_ROWS; ++i) {
            const size_t roff = static_cast<size_t>(r0 + i) * GATE_ROW_BYTES;
            _mm_prefetch(gate_base + roff + 2 * GATE_ROW_BYTES, _MM_HINT_T0);
            _mm_prefetch(up_base + roff + 2 * GATE_ROW_BYTES, _MM_HINT_T0);
            vec_dot_iq4_xs_q8_K_multi(gate_base + roff, x_ptrs, cnt, D_MODEL, gd_tmp);
            vec_dot_iq4_xs_q8_K_multi(up_base + roff, x_ptrs, cnt, D_MODEL, ud_tmp);
            for (int p = 0; p < cnt; ++p) {
                const int row = active_rows[p];
                job.gu[g][row][0][r0 + i] = gd_tmp[p];
                job.gu[g][row][1][r0 + i] = ud_tmp[p];
            }
        }
    }
    for (int p = 0; p < cnt; ++p) {
        const int row = active_rows[p];
        if (job.chunks_done[g][row].fetch_add(1, std::memory_order_acq_rel) == S1_CHUNKS - 1) {
            float * gb = job.gu[g][row][0];
            float * ub = job.gu[g][row][1];
            swiglu_vec_f32(gb, gb, ub, D_FF_EXP);
            quantize_row_q8_K(gb, job.hq[g][row], D_FF_EXP);
            job.ready[g][row].store(1, std::memory_order_release);
        }
    }
}

bool MoeWorkerPool::stage3_ready(const Job & job, uint32_t /*j*/) const {
    for (int row = 0; row < job.n_rows; ++row) {
        for (int32_t k = 0; k < job.row_ngrp[row]; ++k) {
            if (job.ready[job.row_groups[row][k]][row].load(std::memory_order_acquire) == 0) return false;
        }
    }
    return true;
}

void MoeWorkerPool::stage3_task(Job & job, uint32_t j) {
    const Qwen4LayerWeights & lw = *job.lw;
    const int32_t r0 = static_cast<int32_t>(j) * S3_ROWS;
    for (int row = 0; row < job.n_rows; ++row) {
        std::memset(job.out->y[row] + r0, 0, S3_ROWS * sizeof(float));
    }
    int active_rows[BRIDGE_MAX_ROWS];
    const BlockQ8_K * h_ptrs[BRIDGE_MAX_ROWS];
    float w_vals[BRIDGE_MAX_ROWS];
    float dots[BRIDGE_MAX_ROWS];
    for (int32_t g = 0; g < job.n_groups; ++g) {
        int cnt = 0;
        for (int row = 0; row < job.n_rows; ++row) {
            if (job.g_rows[g] & (1u << row)) {
                active_rows[cnt] = row;
                h_ptrs[cnt] = job.hq[g][row];
                w_vals[cnt] = job.g_w[g][row];
                ++cnt;
            }
        }
        if (cnt == 0) continue;
        const uint8_t * down_base = lw.ffn_down_exps.expert_ptr(job.g_exp[g], EXP_DOWN_BYTES);
        if (cnt == 1) {
            float * y = job.out->y[active_rows[0]] + r0;
            const BlockQ8_K * h = h_ptrs[0];
            const float wk = w_vals[0];
            for (int32_t i = 0; i < S3_ROWS; ++i) {
                const float d = vec_dot_q4_K_q8_K(down_base + static_cast<size_t>(r0 + i) * DOWN_ROW_BYTES, h, D_FF_EXP);
                y[i] = std::fmaf(wk, d, y[i]);
            }
        } else {
            for (int32_t i = 0; i < S3_ROWS; ++i) {
                _mm_prefetch(down_base + static_cast<size_t>(r0 + i + 2) * DOWN_ROW_BYTES, _MM_HINT_T0);
                vec_dot_q4_K_q8_K_multi(down_base + static_cast<size_t>(r0 + i) * DOWN_ROW_BYTES, h_ptrs, cnt, D_FF_EXP, dots);
                for (int p = 0; p < cnt; ++p) {
                    float * y = job.out->y[active_rows[p]] + r0;
                    y[i] = std::fmaf(w_vals[p], dots[p], y[i]);
                }
            }
        }
    }
}

int64_t MoeWorkerPool::claim_task(Job & job, uint32_t epoch, uint32_t n_tasks) {
    uint64_t v = job.head.load(std::memory_order_acquire);
    for (;;) {
        if (static_cast<uint32_t>(v >> 32) != epoch) return -1; // a newer job owns the batch
        const uint32_t idx = static_cast<uint32_t>(v);
        if (idx >= n_tasks) return -1;
        if (job.head.compare_exchange_weak(v, v + 1, std::memory_order_relaxed, std::memory_order_acquire)) {
            return idx;
        }
    }
}

void MoeWorkerPool::run_stages(Job & job, uint32_t epoch, int slot) {
    job.thread_state[slot].store(2, std::memory_order_relaxed);
    const uint32_t n1 = static_cast<uint32_t>(job.n_tasks1.load(std::memory_order_relaxed));
    const uint32_t nt = static_cast<uint32_t>(job.n_tasks1.load(std::memory_order_relaxed) +
                                              job.n_tasks3.load(std::memory_order_relaxed));
    uint32_t pending[64];
    int np = 0;
    const double deadline = now_us() + STALL_LIMIT_US;

    for (;;) {
        if (np > 0) {
            for (int i = 0; i < np;) {
                if (stage3_ready(job, pending[i])) {
                    stage3_task(job, pending[i]);
                job.task_owner[n1 + pending[i]].store(0, std::memory_order_relaxed);
                    task_done(job);
                    pending[i] = pending[--np];
                } else {
                    ++i;
                }
            }
            if (np > 0) {
                if (now_us() > deadline) {
                    // A worker of an old epoch must not fail the job that replaced it: only
                    // report a stall while this epoch still owns the batch head.
                    if ((job.head.load(std::memory_order_acquire) >> 32) == epoch) {
                        uint32_t expected = 0;
                        job.error.compare_exchange_strong(expected, 3, std::memory_order_acq_rel,
                                                         std::memory_order_acquire);
                    }
                    job.thread_state[slot].store(1, std::memory_order_relaxed);
                    return;
                }
                _mm_pause();
                continue;
            }
        }
        const int64_t t = claim_task(job, epoch, nt);
        if (t < 0) break;
        job.thread_pending[slot].store(static_cast<uint32_t>(np), std::memory_order_relaxed);
        const uint32_t tu = static_cast<uint32_t>(t);
        job.task_owner[tu].store(static_cast<uint32_t>(slot) + 1, std::memory_order_relaxed);
        if (tu < n1) {
            stage1_task(job, tu);
            job.task_owner[tu].store(0, std::memory_order_relaxed);
            task_done(job);
        } else {
            const uint32_t j = tu - n1;
            if (stage3_ready(job, j)) {
                stage3_task(job, j);
                job.task_owner[tu].store(0, std::memory_order_relaxed);
                task_done(job);
            } else if (np < 64) {
                pending[np++] = j;
            } else {
                job.error.store(5, std::memory_order_relaxed);
                job.thread_state[slot].store(1, std::memory_order_relaxed);
                return;
            }
        }
    }
    job.thread_state[slot].store(1, std::memory_order_relaxed);
    job.thread_pending[slot].store(0, std::memory_order_relaxed);
}

std::string MoeWorkerPool::debug_dump() const {
    if (!job_) return {};
    const Job & job = *job_;
    char buf[2048];
    int n = std::snprintf(buf, sizeof(buf),
                          "epoch=%u head=%llx tasks_done=%u/%d+%d groups=%d rows=%d since_run0=%.0fus | threads:",
                          job.epoch, static_cast<unsigned long long>(job.head.load(std::memory_order_relaxed)),
                          job.tasks_done.load(std::memory_order_relaxed),
                          job.n_tasks1.load(std::memory_order_relaxed), job.n_tasks3.load(std::memory_order_relaxed),
                          job.n_groups, job.n_rows, now_us() - job.t_run0);
    std::string out(buf, n);
    const int nth = static_cast<int>(workers_.size()) + 1;
    for (int i = 0; i < nth && i < MAXG; ++i) {
        n = std::snprintf(buf, sizeof(buf), " %d:%s/%u", i,
                          job.thread_state[i].load(std::memory_order_relaxed) == 2 ? "busy" : "idle",
                          job.thread_pending[i].load(std::memory_order_relaxed));
        out += buf;
    }
    for (int32_t g = 0; g < job.n_groups; ++g) {
        n = std::snprintf(buf, sizeof(buf), " | g%d(e%d) rows=%u chunks=%u/%u ready=%u/%u", g, job.g_exp[g],
                          static_cast<unsigned>(job.g_rows[g]),
                          job.chunks_done[g][0].load(std::memory_order_relaxed),
                          job.chunks_done[g][1].load(std::memory_order_relaxed),
                          job.ready[g][0].load(std::memory_order_relaxed),
                          job.ready[g][1].load(std::memory_order_relaxed));
        out += buf;
    }
    // Unfinished tasks and the threads that own them.
    const int32_t nt = job.n_tasks1.load(std::memory_order_relaxed) + job.n_tasks3.load(std::memory_order_relaxed);
    for (int32_t t = 0; t < nt && t < MAX_TASKS; ++t) {
        const uint32_t owner = job.task_owner[t].load(std::memory_order_relaxed);
        if (owner == 0) continue;
        n = std::snprintf(buf, sizeof(buf), " | task%d(%s%d) owner=%u state=%u", t,
                          t < job.n_tasks1.load(std::memory_order_relaxed) ? "s1g" : "s3",
                          t < job.n_tasks1.load(std::memory_order_relaxed) ? t / S1_CHUNKS : t - job.n_tasks1.load(std::memory_order_relaxed),
                          owner, job.thread_state[owner - 1].load(std::memory_order_relaxed));
        out += buf;
    }
    return out;
}

void MoeWorkerPool::worker_loop(int cpu, int slot) {
    pin_to_cpu(cpu);
    uint32_t seen = job_seq_.load(std::memory_order_acquire);
    for (;;) {
        const double sleep_at = now_us() + spin_us_.load(std::memory_order_relaxed);
        for (;;) {
            if (stop_flag_.load(std::memory_order_acquire)) return;
            if (suspend_flag_.load(std::memory_order_acquire)) {
                parked_count_.fetch_add(1, std::memory_order_acq_rel);
                while (suspend_flag_.load(std::memory_order_acquire)) {
                    if (stop_flag_.load(std::memory_order_acquire)) return;
                    suspend_flag_.wait(1, std::memory_order_acquire);
                }
                parked_count_.fetch_sub(1, std::memory_order_acq_rel);
                // A job published while this thread was waking up must still be
                // run: only forget the "solo job" wake-ups.
                seen = job_seq_.load(std::memory_order_acquire) & ~1u;
                break;
            }
            const uint32_t cur = job_seq_.load(std::memory_order_acquire);
            if (cur != seen) {
                seen = cur;
                if (cur & 1u) run_stages(*job_, cur >> 1, slot);
                break;
            }
            if (spin_us_.load(std::memory_order_relaxed) == 0 || now_us() > sleep_at) {
                job_seq_.wait(cur, std::memory_order_acquire);
                break;
            }
            _mm_pause();
        }
    }
}

} // namespace qwen4
