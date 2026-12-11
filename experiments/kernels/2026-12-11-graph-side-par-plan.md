# SYCL Command Graph Multi-Queue Branch Parallelism (`src/graph_side_par.hpp`) — Line-by-Line Integration Guide

- **Date**: 2026-12-11
- **Helper Header**: `src/graph_side_par.hpp` (ready; zero-overhead RAII `qwen4::gpu::SideGraphScope` + `fork_to_side` / `join_from_side`)
- **Target File**: `src/gpu_backend.cpp` (Main Agent integrates)
- **Runtime Toggle**: Enabled by default; set **`QWEN4_NO_GRAPH_PAR=1`** to fall back to single-queue `q_compute` recording with zero barrier nodes.
- **Verified oneAPI 2026.0 API** (`/opt/intel/oneapi/compiler/2026.0/include/sycl/ext/oneapi/experimental/graph/modifiable_graph.hpp:131`, `queue.hpp:470-484`):
  - `g.begin_recording(std::vector<sycl::queue>{q_main, q_side})`
  - `g.end_recording()`
  - `sycl::event ev = q.ext_oneapi_submit_barrier();`
  - `q_other.ext_oneapi_submit_barrier(std::vector<sycl::event>{ev});`
- **Projected Speedup**:
  - Short 256-tok decode: **`-0.45 to -0.65 ms/step`** (`B1` + `B2` + `B4`, plus earlier CPU MoE wakeup)
  - 32K–128K sparse decode: **`-0.60 to -0.85 ms/step`** (`B1` + `B2` + `B3` + `B4`)

---

## 1. Prerequisites in `src/gpu_backend.cpp` (3 Minimal Edits)

### 1.1 Include header (top of `src/gpu_backend.cpp`)
```cpp
#include "graph_side_par.hpp"
```

### 1.2 Add `sycl::queue q_side;` to `Impl`
- **Line 340** (right after `sycl::queue q_compute;`):
  ```cpp
  sycl::queue q_compute;
  sycl::queue q_side;
  ```
- **Line 9833** (right after `impl_->q_mtp = ...;`):
  ```cpp
  impl_->q_side    = sycl::queue(impl_->ctx, impl_->dev, sycl::property::queue::in_order{});
  ```
  *(Dedicated `q_side` ensures zero interference with `q_dma` or `q_mtp`.)*

### 1.3 Queue-parameterized `bf16_t2_on` helper (Line 5663)
Currently `bf16_t2` hardcodes `q_compute` (`src/gpu_backend.cpp:5663-5666`). Add a 4-line overload so `B2` can dispatch `indexer_q_proj` / `indexer_k_proj` onto `par.side_queue()`:
```cpp
void bf16_t2_on(sycl::queue & q, const uint8_t * w, int32_t n_in, int32_t n_out, const float * x, float * y) {
    if (fast_disabled("t2")) gpu::launch_matmul(q, GGMLType::BF16, w, n_in, n_out, x, n_in, y, n_out, 2);
    else                     gpu::fast::launch_matmul_bf16_t2_fast(q, w, n_in, n_out, x, y);
}
void bf16_t2(const uint8_t * w, int32_t n_in, int32_t n_out, const float * x, float * y) {
    bf16_t2_on(q_compute, w, n_in, n_out, x, y);
}
```

---

## 2. Exact Line-by-Line Changes in `record_verify_graph` (`src/gpu_backend.cpp:1399-1681`)

### Step 0: Replace `g.begin_recording(q_compute)` with `gpu::SideGraphScope` (Line 1403)
**Before (`line 1402-1403`)**:
```cpp
syclx::command_graph<syclx::graph_state::modifiable> g(q_compute.get_context(), q_compute.get_device());
g.begin_recording(q_compute);
```
**After**:
```cpp
syclx::command_graph<syclx::graph_state::modifiable> g(q_compute.get_context(), q_compute.get_device());
gpu::SideGraphScope par(g, q_compute, q_side);
```
*(When `QWEN4_NO_GRAPH_PAR=1`, `par` calls `g.begin_recording(q_compute)` only, `par.side_queue()` returns `q_compute`, and all `fork_to_side()` / `join_from_side()` calls are no-ops.)*

---

### Branch B1 (40×/step, Highest Value): MoE PCIe D2H + `host_flag_set` ∥ `moe_hit_gate_up` + `moe_hit_down`
- **Target Lines**: `src/gpu_backend.cpp:1613-1634`
- **Data Dependency Proof**:
  - `launch_moe_router_top8_strata_t1<NT>` (`lines 1600-1612`) writes `d_hit_plan` and `d_moe_ctrl_pkg`.
  - **Side branch (`par.side_queue()`)**: reads `d_moe_ctrl_pkg` → `memcpy(h_v_pkg[il], d_moe_ctrl_pkg, NT * CTRL_BYTES)` (`16.7 KB`) → `launch_host_flag_set(..., h_v_ready[il])` (1 thread). Takes `~8–15 µs`.
  - **Main branch (`q_compute`)**: `moe_hit_gate_up<NT>` → `moe_hit_down<NT>` reads `d_hit_plan`, `d_hc_mixed_q8`, `d_moe_logits` and writes `d_block_out`. **Zero** dependency on `d_moe_ctrl_pkg`, `h_v_pkg[il]`, or `h_v_ready[il]`. Takes `~100–160 µs`.
  - **Join point (`line 1634`, right after `moe_hit_down`)**: `par.join_from_side()`. Because `q_side` finishes `~100 µs` before `moe_hit_down`, joining here adds **zero stall** while statically guaranteeing in the Level Zero graph that `d_moe_ctrl_pkg` (shared across layers) is completely read before layer `il+1`'s router overwrites it, AND guaranteeing `q_side` is idle before any QSA `B2`/`B3` branch!
  - **Bonus win**: `h_v_ready[il]` flips `~100–130 µs` earlier in every layer, giving the Ryzen 5 7500F CPU cold-MoE worker an earlier head start and shrinking exposed `gpu-wait moe`!

**Exact Replacement (`lines 1613-1634`)**:
```cpp
                par.fork_to_side();
                par.side_queue().memcpy(h_v_pkg[il], d_moe_ctrl_pkg, NT * CTRL_BYTES);
                gpu::launch_host_flag_set(par.side_queue(), h_v_ready[il]);
                if (!fast_disabled("moehit2")) {
                    moe_hit_gate_up<NT>(dl.ffn_gate_shexp, dl.ffn_up_shexp, d_hit_plan,
                                        d_hc_mixed_q8, d_shexp_hidden_q8, d_hit_hidden_q8);
                    moe_hit_down<NT>(dl.ffn_down_shexp, d_shexp_hidden_q8,
                                     d_moe_logits + N_EXPERTS, d_hit_plan, d_hit_hidden_q8, d_block_out);
                } else {
                    for (int32_t t = 0; t < NT; ++t) {
                        moe_hit_gate_up<1>(dl.ffn_gate_shexp, dl.ffn_up_shexp, d_hit_plan + t,
                                           d_hc_mixed_q8 + static_cast<size_t>(t) * (D_MODEL / 32),
                                           d_shexp_hidden_q8 + static_cast<size_t>(t) * HID_BLOCKS,
                                           d_hit_hidden_q8 + static_cast<size_t>(t) * N_EXPERTS_USED * HID_BLOCKS);
                        moe_hit_down<1>(dl.ffn_down_shexp, d_shexp_hidden_q8 + static_cast<size_t>(t) * HID_BLOCKS,
                                        d_moe_logits + static_cast<size_t>(t) * (N_EXPERTS + 1) + N_EXPERTS,
                                        d_hit_plan + t,
                                        d_hit_hidden_q8 + static_cast<size_t>(t) * N_EXPERTS_USED * HID_BLOCKS,
                                        d_block_out + static_cast<size_t>(t) * D_MODEL);
                    }
                }
                par.join_from_side();
```

---

### Branch B2 (10×/step): QSA `indexer_q_proj` + `indexer_k_proj` ∥ `attn_q` (QKV)
- **Target Lines**: `src/gpu_backend.cpp:1484-1490`
- **Data Dependency Proof**:
  - Both `d_hc_mixed` and `d_hc_mixed_q8` are produced by `hc_mix_fused_t1` (`line 1436`).
  - **Main branch (`q_compute`)**: `mm_q8_soa_t2(dl.attn_q, ...)` reads `d_hc_mixed_q8`, writes `d_qsa_qkv_raw` (`9216 × 2048`).
  - **Side branch (`par.side_queue()`)**: `bf16_t2_on(..., dl.indexer_q_proj, ..., d_idx_q)` (when `need_idx_q`) + `bf16_t2_on(..., dl.indexer_k_proj, ..., d_idx_k_raw)`. Both read `d_hc_mixed`, write disjoint buffers `d_idx_q` and `d_idx_k_raw`.
  - **Join point (`line 1490`)**: `par.join_from_side()` right before `launch_qsa_prep_pack_t2` (which consumes `d_qsa_qkv_raw`, `d_idx_q`, and `d_idx_k_raw`).

**Exact Replacement (`lines 1484-1490`)**:
```cpp
                    const bool need_idx_q = sparse || fast_disabled("skipidxq");
                    par.fork_to_side();
                    if (need_idx_q) {
                        bf16_t2_on(par.side_queue(), dl.indexer_q_proj, D_MODEL, IDX_HEADS * IDX_DIM, d_hc_mixed, d_idx_q);
                    }
                    bf16_t2_on(par.side_queue(), dl.indexer_k_proj, D_MODEL, IDX_DIM, d_hc_mixed, d_idx_k_raw);
                    mm_q8_soa_t2(dl.attn_q, D_MODEL, TOTAL_QKV_ROW, d_hc_mixed_q8, d_qsa_qkv_raw);
                    par.join_from_side();
```
*(Submitting the small `indexer_q/k` kernels onto `q_side` first lets them start immediately alongside `attn_q`'s 9216-row grid.)*

---

### Branch B3 (10×/step, Sparse Path Only): `kv_fanout_t2` (2 WGs) ∥ `indexer_score_t2` → `select_blocks_radix<2>`
- **Target Lines**: `src/gpu_backend.cpp:1533-1553`
- **Data Dependency Proof**:
  - `launch_qsa_prep_pack_t2` (`line 1491`) has written `d_v_qsa_pkg` (`cur_k0/v0/k1/v1`), `d_idx_q`, and `d_qsa_pooled_k[qi]`.
  - When `sparse == true`:
    - **Side branch (`par.side_queue()`)**: `launch_qsa_kv_fanout_t2` (only 2 WGs!) reads `cur_k0/v0/k1/v1` + `d_v_pos`, writes `d_qsa_k_stage[qi]`, `d_qsa_v_stage[qi]`, `d_k_step`, `d_qsa_k_pages[qi]`, `d_qsa_v_pages[qi]`.
    - **Main branch (`q_compute`)**: `launch_qsa_indexer_score_t2` → `launch_qsa_select_blocks_radix<2>` reads ONLY `d_idx_q`, `d_qsa_pooled_k[qi]`, `d_v_pos`, writes `d_qsa_sel_scores/blocks/pos/n`.
    - **Join point (`line 1553`)**: `par.join_from_side()` right before `launch_qsa_host_cache_fill<2>` (which reads `d_qsa_sel_blocks` and `kv` stage/pages).
  - When `sparse == false` (short dense): `launch_qsa_verify_attn_split_t2` immediately reads `d_qsa_k_stage[qi]`/`d_qsa_v_stage[qi]`, so `kv_fanout_t2` runs directly on `q_compute` (no fork).

**Exact Replacement (`lines 1533-1555`)**:
```cpp
                        if (sparse) {
                            par.fork_to_side();
                            gpu::launch_qsa_kv_fanout_t2(
                                par.side_queue(), cur_k0, cur_v0, cur_k1, cur_v1,
                                d_qsa_k_stage[qi], d_qsa_v_stage[qi],
                                d_k_step, d_k_step + N_KV_HEADS * HEAD_DIM, d_v_pos, qsa_stage_rows,
                                d_qsa_k_pages[qi], d_qsa_v_pages[qi], d_qsa_vram_rows, kv_i8_on, kv_v4_on);
                            gpu::launch_qsa_indexer_score_t2(
                                q_compute, d_idx_q, d_qsa_pooled_k[qi], d_qsa_sel_scores,
                                max_blocks, max_blocks, d_v_pos);
                            gpu::launch_qsa_select_blocks_radix<2>(
                                q_compute, d_qsa_sel_scores, max_blocks,
                                d_qsa_sel_blocks, d_qsa_sel_pos, d_qsa_sel_n, 0, d_v_pos);
                            par.join_from_side();
                            gpu::QsaKvSource kv{};
                            ...
                        } else {
                            gpu::launch_qsa_kv_fanout_t2(
                                q_compute, cur_k0, cur_v0, cur_k1, cur_v1,
                                d_qsa_k_stage[qi], d_qsa_v_stage[qi],
                                d_k_step, d_k_step + N_KV_HEADS * HEAD_DIM, d_v_pos, qsa_stage_rows,
                                d_qsa_k_pages[qi], d_qsa_v_pages[qi], d_qsa_vram_rows, kv_i8_on, kv_v4_on);
                            gpu::launch_qsa_verify_attn_split_t2(...);
                            ...
                        }
```

---

### Branch B4 (1×/step): Final Join Before `end_recording()` + Epilogue `h_v_qsa_kv_step` D2H & Preamble H2D Overlap
- **Mandatory (`line 1674`)**: Replace `g.end_recording();` with:
  ```cpp
  par.end();
  ```
  `par.end()` calls `join_from_side()` (guaranteeing all `q_side` work completes before the executable graph finishes) and then calls `g.end_recording()`.

- **Zero-risk Epilogue Overlap (`lines 1658-1666`)**:
  By `line 1658`, all 10 QSA layers (`qi = 0..9`) have already written `d_v_qsa_kv_step` (`40 KB`). Forking `h_v_qsa_kv_step` D2H onto `q_side` before `mm_lm_head_t2` completely hides the `40 KB` D2H behind the `~0.85 ms` `lm_head` + `topk5`, and `par.end()` joins it automatically at `line 1674`:
  ```cpp
            if (!qsa_gpu_off()) {
                par.fork_to_side();
                par.side_queue().memcpy(h_v_qsa_kv_step, d_v_qsa_kv_step,
                                        static_cast<size_t>(N_QSA_LAYERS) * NT * 2 * N_KV_HEADS * HEAD_DIM * sizeof(uint16_t));
            }
            mm_lm_head_t2(d_hc_mixed_q8, d_logits);
            gpu::launch_topk5_f32_t2(q_compute, d_logits, VOCAB_SIZE, d_v_topk, G_TOPK_CHUNKS);
            q_compute.memcpy(h_v_topk, d_v_topk, static_cast<size_t>(NT) * G_TOPK_CHUNKS * 5 * sizeof(gpu::TopKEntry));
            if (!qsa_gpu_off() && std::getenv("QWEN4_QSA_SELFCHECK")) {
                q_compute.memcpy(h_v_kqv_gpu, d_qsa_kqv_out, static_cast<size_t>(NT) * N_Q_HEADS * HEAD_DIM * sizeof(float));
                q_compute.memcpy(h_v_pos_dbg, d_v_pos, 2 * sizeof(int32_t));
            }
            par.end();
  ```

- **Optional Preamble Overlap (`lines 1417-1421`)**:
  ```cpp
            par.fork_to_side();
            par.side_queue().memcpy(d_ple_emb, h_v_ple_pin, static_cast<size_t>(2) * PLE_EMB_DIM * sizeof(float));
            par.side_queue().memcpy(d_v_pos, h_v_pos_p, 2 * sizeof(int32_t));
            par.side_queue().memcpy(d_v_ring, h_v_ring_p, 2 * sizeof(int32_t));
            q_compute.memcpy(d_emb, h_v_emb_pin, static_cast<size_t>(2) * D_MODEL * sizeof(float));
            gpu::launch_expand_emb_to_hc(q_compute, d_emb, d_res_hc, NT);
            par.join_from_side();
  ```
  *(Joined before `il == 0` so `d_v_ring`, `d_v_pos`, `d_ple_emb` are guaranteed resident before GDN/PLE reads them.)*

---

## 3. Verification Protocol for Main Agent

1. **Build & Bit-Exactness**:
   - Run `experiments/tools/quality_regression.py` (5/5 domains) with default (graph-par ON) vs `QWEN4_NO_GRAPH_PAR=1` (graph-par OFF). Output tokens must be **100% identical** (zero arithmetic changes).
2. **A/B Latency & Throughput**:
   - Short 256-tok decode (`C++ LRU cache`, exclusive GPU): compare `QWEN4_NO_GRAPH_PAR=1` vs default (`hostloop`, `gpu-wait moe`, `tail`, `decode_tok_s`).
   - 32K long-context decode (`long_32k_cpp_code`): compare `QWEN4_NO_GRAPH_PAR=1` vs default (`hostloop`, `decode_tok_s`).
3. **Zero-Debt Rule**:
   - Keep `QWEN4_NO_GRAPH_PAR=1` as the clean rollback toggle. If Level Zero graph finalization on oneAPI 2026.0 ever rejects multi-queue recording on any edge case, `record_verify_graph`'s `catch` block surfaces the exact SYCL exception string cleanly.
