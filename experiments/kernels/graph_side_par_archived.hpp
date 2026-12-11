// ============================================================================
// graph_side_par.hpp -- Zero-overhead SYCL Command Graph multi-queue fork/join
// helpers for Intel Arc A750 (oneAPI 2026.0 Level Zero backend).
//
// Motivation:
//   Recording `record_verify_graph` on a single `in_order` queue produces a
//   strictly serial 1D command chain (~659-699 nodes/step), forcing every tiny
//   kernel (`host_flag_set`, `kv_fanout_t2`, `indexer_k_proj`) and PCIe D2H
//   copy to drain the entire GPU pipeline.
//
//   Recording two `in_order` queues (`q_compute`, `q_side`) into the same
//   `command_graph<graph_state::modifiable>` and connecting them with
//   `ext_oneapi_submit_barrier` edges creates true parallel DAG branches inside
//   the finalized Level Zero command list with zero runtime host overhead
//   during graph replay (`q_compute.ext_oneapi_graph(exec)`).
//
// Disable at runtime via `QWEN4_NO_GRAPH_PAR=1` for instant A/B verification
// (falls back to single-queue `q_compute` recording with zero barrier nodes).
// ============================================================================
#pragma once

#include <sycl/sycl.hpp>
#include <cstdlib>
#include <vector>

namespace qwen4::gpu {

// Runtime A/B toggle: enabled by default; set QWEN4_NO_GRAPH_PAR=1 to disable.
inline bool graph_par_enabled() {
    static const bool disabled = []() {
        const char * v = std::getenv("QWEN4_NO_GRAPH_PAR");
        return (v != nullptr && v[0] != '\0' && v[0] != '0');
    }();
    return !disabled;
}

// Record a fork dependency edge from `q_main` to `q_side` inside an active
// multi-queue SYCL command_graph recording session.
// Both queues must be `in_order` and currently recording into the same graph.
inline sycl::event fork_to_side(sycl::queue & q_main, sycl::queue & q_side) {
    sycl::event ev_main = q_main.ext_oneapi_submit_barrier();
    return q_side.ext_oneapi_submit_barrier(std::vector<sycl::event>{ev_main});
}

// Record a join dependency edge from `q_side` back into `q_main` inside an
// active multi-queue SYCL command_graph recording session.
inline sycl::event join_from_side(sycl::queue & q_main, sycl::queue & q_side) {
    sycl::event ev_side = q_side.ext_oneapi_submit_barrier();
    return q_main.ext_oneapi_submit_barrier(std::vector<sycl::event>{ev_side});
}

// RAII scope managing single- or dual-queue SYCL command_graph recording.
//
// Usage:
//   namespace syclx = sycl::ext::oneapi::experimental;
//   syclx::command_graph<syclx::graph_state::modifiable> g(
//       q_compute.get_context(), q_compute.get_device());
//   gpu::SideGraphScope par(g, q_compute, q_side);
//   ...
//   par.fork_to_side();
//   par.side_queue().memcpy(...);
//   // concurrent work on q_compute
//   par.join_from_side();
//   ...
//   par.end(); // guarantees final join (B4) + g.end_recording()
//   auto exec = g.finalize();
class SideGraphScope {
public:
    using ModifiableGraph = sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::modifiable>;

    SideGraphScope(ModifiableGraph & g,
                   sycl::queue & q_main,
                   sycl::queue & q_side,
                   bool enabled = graph_par_enabled())
        : g_(g),
          q_main_(q_main),
          q_side_(q_side),
          enabled_(enabled && (&q_main != &q_side)) {
        if (enabled_) {
            g_.begin_recording(std::vector<sycl::queue>{q_main_, q_side_});
        } else {
            g_.begin_recording(q_main_);
        }
        recording_ = true;
    }

    ~SideGraphScope() {
        if (recording_) {
            try {
                g_.end_recording();
            } catch (...) {
                // Never throw from destructor during stack unwinding.
            }
            recording_ = false;
        }
    }

    SideGraphScope(const SideGraphScope &) = delete;
    SideGraphScope & operator=(const SideGraphScope &) = delete;
    SideGraphScope(SideGraphScope &&) = delete;
    SideGraphScope & operator=(SideGraphScope &&) = delete;

    bool enabled() const noexcept { return enabled_; }
    bool side_pending() const noexcept { return side_pending_; }

    sycl::queue & main_queue() noexcept { return q_main_; }
    sycl::queue & side_queue() noexcept { return enabled_ ? q_side_ : q_main_; }

    // Fork: make subsequent commands on `side_queue()` wait for all commands
    // recorded so far on `q_main_`. Pure no-op when disabled.
    void fork_to_side() {
        if (!enabled_) return;
        qwen4::gpu::fork_to_side(q_main_, q_side_);
        side_pending_ = true;
    }

    // Join: make subsequent commands on `q_main_` wait for all commands
    // recorded on `q_side_` since the last fork. Pure no-op when disabled or
    // when no side work is pending.
    void join_from_side() {
        if (!enabled_ || !side_pending_) return;
        qwen4::gpu::join_from_side(q_main_, q_side_);
        side_pending_ = false;
    }

    // B4 final join + end_recording(). Must be called before `g.finalize()`.
    void end() {
        if (!recording_) return;
        join_from_side();
        g_.end_recording();
        recording_ = false;
    }

private:
    ModifiableGraph & g_;
    sycl::queue & q_main_;
    sycl::queue & q_side_;
    bool enabled_ = false;
    bool recording_ = false;
    bool side_pending_ = false;
};

} // namespace qwen4::gpu
