# MTP Draft, Zero-Stall PLE Overlap & HC Decode Engineering Plan (A750)

> **Date**: 2026-12-11  
> **Branch**: `perf/strata-sycl-opt` (`d83fcf3`)  
> **Hardware**: Intel Arc A750 8 GB (28 Xe-cores, 16 MB L2, 422.9 GB/s GDDR6, **1 CCS**) + Ryzen 5 7500F  
> **Guardrails Respected**:
> - **NEG-009**: Do NOT halve `hc_up` WGs (128 → 64) or force `lo` into SLM (`w_up` 1.72 MB is already L2-cached across `NT=2`).
> - **NEG-010**: Do NOT add multi-queue `q_side` SYCL Graph barriers (A750 has 1 CCS; cross-queue barriers add ~27 µs/pair). All GPU work stays on single-queue `q_compute`.

---

## Executive Summary & Quantified Savings

| Track | Current Bottleneck | Concrete Optimization | Est. Savings / Step | VRAM Delta | Risk / Guardrail |
|---|---|---|---:|---:|---|
| **1. PLE Two-Phase `io_uring` Overlap** | `verify_pre_ple_ms = 0.440–0.465 ms/step` synchronous `O_DIRECT` before `verify2` graph (`src/gpu_backend.cpp:1753`) | **Phase 1**: Prefetch `tokens[0]` (`next_tok`) during `mtp_draft_step` (`g_mtp2` GPU run). **Phase 2**: Submit `tokens[1]` (`proposal`) `io_uring` SQEs (`~10 µs`), launch `verify2` graph immediately, harvest CQEs during Layer 0 GPU run (`~450–550 µs`), copy 16 KB at `il == PLE_LAYER` (Layer 1) via `launch_ple_wait_copy_t2` (0 spins, 0 `q_side`). | **`-0.40 to -0.44 ms`** | `0 MB` | Bit-exact (`ple_state.prev_tokens` & `first_ple_tokens` preserved). |
| **2. HC Decode (`hc_down` Q8_0 SoA + `combine_rmsnorm_q8`)** | `81×` calls/step: `launch_hc_down_f32_t2` uses legacy `WG=256`, uncoalesced `Q8_0` AoS (`36 B/blk`), FP32 `xn` (64 KB), scalar `i8→f32` FMAs (~`1.10 ms/step` @ ~175 GB/s) | Repack 81 `hc_*_down_inject` + `output_hc_down` via existing `place_q8_soa()`; emit `d_hc_xn_q8` inside `launch_hc_combine_rmsnorm_q8_batch<2, 512>` (0 SLM, 0 extra barriers); run `launch_hc_down_q8_soa_t2` (`uint4` + `dp4a_ss`, ~340 GB/s). Keep `hc_up` 128-WG L2 path (`NEG-009`). | **`-0.45 to -0.60 ms`** | **`-10.8 MB`** (+6 MoE slots) | Matches engine's own `Q8_1` reference path (`gpu_backend.cpp:5816`); verify with `bench_hc_decode`. |
| **3. MTP Draft `blk.40` (`g_mtp2`) Cleanup & SoA** | `draft = 1.77–2.34 ms/step` (`lm_head` is only `~0.75 ms`; `blk.40` is `~1.0–1.55 ms` for only ~44 MB weights!) | (A) Fuse `t=0/t=1` pre-attention (`hc_attn`, `kv`, `indexer_k`, `qsa_prep_pack_t2`, `kv_fanout_t2`) + fuse `rmsnorm+eh_input+quant` (-10 launches). (B) Repack MTP `Q5_K` (`eh_proj`, `attn_qkv`, `attn_output` = 31.7 MB) to `Q5_K` SoA (`307 GB/s`). (C) Replace legacy uncoalesced `q4k_block_q8`/`q5k_block_q8` in MTP MoE with `Dec2Q4_K` / `Dec2Q5_K`. (D) Convert MTP `hc_down/up` from scalar FP32 to `Q8_1` `dp4a_ss`. | **`-0.45 to -0.65 ms`** | `~0 MB` | `mtp_moe_device_only` stays `true` (all 256 experts preloaded). |
| **Total Combined** | — | — | **`-1.30 to -1.69 ms/step`** | **`-10.8 MB`** | Beats `-0.85 ms` (MTP+PLE) + `-0.35 ms` (HC) targets. |

---

## 1. Forensic Audit of Full MTP + `verify2` Cycle

### 1.1 End-to-End Step Anatomy (`main.cpp:533-645`, `serve_session.cpp:912-975`, `gpu_backend.cpp:1735-2060`)

Each speculative decode step executes sequentially:
1. **`mtp_draft_step` (`~1.77–2.34 ms/step`)** — `src/gpu_backend.cpp:9543-9653`:
   - **Is it graphed?** **YES** (`g_mtp1` / `g_mtp2`, `g_mtp1_sparse` / `g_mtp2_sparse` recorded at `gpu_backend.cpp:9361`).
   - **Does it read PLE?** **NO** (MTP `blk.40` has no PLE; PLE is only in trunk `verify2` Layer 1).
   - **Does it hit CPU MoE?** **NO in default config** (`mtp_moe_device_only = true` at `gpu_backend.cpp:8967` when all 256 MTP experts are preloaded in `Q4_K` via `mtp_preload_experts()`). So the **CPU sleeps completely idle** in `q_compute.ext_oneapi_graph(graph).wait_and_throw()` (`gpu_backend.cpp:9591`) for the entire `~1.77–2.34 ms`!
   - **Why does `draft` take `1.77–2.34 ms` when `lm_head` (`Q4_K` SoA, `t1`) is only `~0.75 ms` and `blk.40` GDDR6 floor is `~0.11 ms`?**
     Line-by-line audit of `submit_mtp_launches(n_tokens=2)` (`gpu_backend.cpp:9145-9357`, 94% common accepted case):
     - **34–38 serial launches inside `g_mtp2`** (`~0.18–0.22 ms` pure Level Zero dispatch/barrier overhead):
       - `rmsnorm_row` + `eh_input` + `quantize_rows_q8_1` = **3 separate launches** with 2 global roundtrips of `d_mtp_eh` (128 KB).
       - `t=0` (`!last`) and `t=1` (`last`) run in a **serial `for (int32_t t = 0; t < 2; ++t)` loop** (`gpu_backend.cpp:9181-9254`), duplicating:
         - `hc_combine_rmsnorm` (2×)
         - `hc_down_q5_k` (2× — reads `hc_attn_down_inject` twice!)
         - `hc_up_mix_q5_k` (2× — reads `hc_attn_up` twice!)
         - `attn_k` + `attn_v` (2× — read twice!)
         - `indexer_k_proj` (2×)
         - `qsa_prep_pack_t1` (2×) + `qsa_kv_fanout_t1` (2×)
     - **ZERO `Q5_K` SoA repacking in `setup_mtp_dense` (`gpu_backend.cpp:8731-8810`)**:
       - `eh_proj` (`4096×2048` = 5.77 MB), `attn_qkv` (`2048×10240` = 14.42 MB), `attn_output` (`8192×2048` = 11.53 MB) all run un-repacked `Q5_K` AoS (`mm_t1<Q5_K>` -> `launch_matmul_q8_1_t1_fast<Q5_K>`, ~140–170 GB/s vs `307 GB/s` proven by `PROD-011` `Q5_K` SoA).
     - **MTP `hc_down_q5_k` and `hc_up_mix_q5_k` (`src/gpu_mtp_draft.hpp:551-782`)**:
       - Both unpack `Q5_K` AoS into **scalar FP32 `fma` loops** (NO `Q8_1`, NO `dp4a_ss`!). Executed **4 times per step** (`hc_attn` ×2, `hc_ffn` ×1, `head` ×1 = ~10.8 MB weight reads at low compute-bound throughput).
     - **MTP MoE `launch_mtp_shexp_hit_gate_up_q4_k` & `_down_q4_k` (`src/gpu_mtp_draft.hpp:923-1055`)**:
       - Uses legacy `q4k_block_q8()` / `q5k_block_q8()` (16-lane uncoalesced strided block reads, ~90–120 GB/s) on `~16.3 MB` (`shexp` Q5_K + 8 routed experts Q4_K), costing `~0.16–0.20 ms` vs `~0.05 ms` with coalesced `Dec2Q4_K`/`Dec2Q5_K` (already in `src/moe_hit_fast.hpp`).
     - **Host CPU embedding dequant** (`gpu_backend.cpp:9574-9578`): `2 × Q5_K` dequantize_row (`~10 µs`) + `h_mtp_pos/emb` H2D inside graph (`~10 µs`).

2. **`verify2` `pre` (`~0.465 ms/step`)** — `src/gpu_backend.cpp:1745-1865`:
   - `verify_pre_ple_ms` = **`0.440–0.465 ms/step`** (`95%` of `pre`!): synchronous `ple_hash_and_gather(*weights, host_state.ple, tokens, 2, h_ple)` (`src/cpu_ops.cpp:376-710`) doing up to `32` random 4K `O_DIRECT` `io_uring` reads before `host_graphs.submit(graph)`.
   - Everything else in `pre` (2× Q5_K emb dequant, flag memset, `host_publish`, `qsa_kv_sync` no-op when synced) is only `~0.025 ms`.

3. **`verify2` `hostloop` (`~19.5–20.0 ms/step`)** — `src/gpu_backend.cpp:1866-1960`:
   - GPU executes `g2_exec` (40 layers × `NT=2`).
   - **Critical discovery for PLE overlap**: `PLE_LAYER = 1` (`src/qwen4_config.hpp:67`). In `record_verify_graph` (`gpu_backend.cpp:1420-1436`), `d_ple_emb` is copied at line 1420 (before Layer 0) **but is NOT read until `il == 1` (`PLE_LAYER`)**, AFTER the entire Layer 0 (`expand_emb_to_hc` + `hc_attn` + `gdn_qkvz_ba` + `deltanet_conv` + `ssm_out` + `hc_ffn` + `router` + `moe_hit_gate_up/down` + `wait_add2` + `hc_combine_add` = **`~450–550 µs`** of GPU work!).
   - Furthermore, right after `host_graphs.submit(graph)`, the CPU sits idle for **`~250–350 µs`** spinning on `host_wait_flag(h_v_ready[0])` waiting for Layer 0's router!

4. **`verify2` `tail` (`~1.425 ms/step`)** — `src/gpu_backend.cpp:1656-1680, 1961-2060`:
   - `output_hc` (`hc_mix_fused_t1`), `mm_lm_head_t2` (`Q4_K` SoA, ~`0.90 ms`), `launch_topk5_f32_t2`, `h_v_topk` D2H, host KV writeback (`h_v_qsa_kv_step` -> `host_state.qsa`), `merge_topk`.

---

## 2. Architecture: Two-Phase Zero-Stall PLE `io_uring` Overlap (`-0.42 ms/step`)

Because `tokens[0]` (`next_tok`) is known **before** `mtp_draft_step`, and `tokens[1]` (`proposal`) is only consumed by GPU at **`il == PLE_LAYER` (Layer 1)**, we completely hide **BOTH** tokens' `O_DIRECT` NVMe latency with **zero** extra GPU queues and **zero** cross-queue SYCL Graph barriers:

```
Time --->
GPU:  [===== g_mtp2 (~1.8 ms) =====][== Layer 0 (~0.50 ms) ==][wait_copy 2us][Layer 1 PLE...]
CPU:  [sub T0][NVMe T0 ~0.18ms][wait T0]  [sub T1 10us][submit g2][wait T1 ~0.18ms + flag=1][wait L0 MoE...]
                                           ^-- GPU already running Layer 0!
```

### Exact Patch Instructions (Zero-Debt)

1. **`src/cpu_ops.hpp` & `src/cpu_ops.cpp`** (around `ple_hash_and_gather`, lines 376–710):
   - Extract `struct PleAsyncReq` + `ple_async_begin_single(weights, prev0, prev1, token, dst_out)` and `ple_async_wait(PleAsyncReq & req)` reusing the existing `static PleUringPool s_uring` (`kQD = 512`, 4K-aligned buffers) and `g_ple_direct_cache`.
   - `ple_async_begin_single`: computes the 16 row IDs for 1 token, satisfies cache hits immediately into `dst_out`, coalesces cache misses into 4K/8K `PageRead`s, submits SQEs via `io_uring_submit(&s_uring.ring)` and returns immediately (`~8–12 µs`) **without** calling `io_uring_wait_cqe`. (Fallback: if `!s_uring.ok` or `ple_direct_fd < 0`, does synchronous gather in `ple_async_wait`.)
   - `ple_async_wait`: harvests CQEs for this request's slots (`io_uring_wait_cqe`), inserts into `g_ple_direct_cache`, dequantizes into `dst_out`.
   - Keep `ple_hash_and_gather()` calling `ple_async_begin` + `ple_async_wait` for prefill/single-token paths so there is zero duplicated logic.

2. **`src/gpu_backend.hpp` & `src/gpu_backend.cpp`**:
   - Add host-pinned handshake buffers alongside `h_v_flag`:
     `uint32_t * h_v_ple_flag`, `h_v_ple_spins`, `h_v_ple_tmo` (16 `uint32_t` each, allocated/freed in `setup_verify_buffers` / `free_verify_buffers`).
   - Add `void prefetch_verify_ple_tok0(const PleState & ple, int32_t tok0)`:
     Called right before (or inside `mtp_draft_step` right after launching `g_mtp2`, before `wait_and_throw()`!). Stores `(prev0, prev1, tok0)` tag + `PleAsyncReq req0` targeting `h_v_ple_pin`.
   - In **`record_verify_graph`** (`src/gpu_backend.cpp:1420-1427`):
     - **Remove** line 1420: `q_compute.memcpy(d_ple_emb, h_v_ple_pin, static_cast<size_t>(2) * PLE_EMB_DIM * sizeof(float));`
     - **Insert** at start of `if (il == PLE_LAYER)` (line 1426):
       ```cpp
       gpu::hcdec::launch_ple_wait_copy_t2(
           q_compute, d_ple_emb, h_v_ple_pin, h_v_ple_flag,
           G_SPIN_BOUND, h_v_ple_spins, h_v_ple_tmo);
       ```
   - In **`run_verify_step`** (`src/gpu_backend.cpp:1753-1870`):
     - If `req0` matches `(host_state.ple.prev_tokens[0], host_state.ple.prev_tokens[1], tokens[0])`, call `ple_async_wait(req0)` (already done -> `~5 µs`); else call `ple_async_begin_single` + `wait` for `tokens[0]` into `h_v_ple_pin`.
     - Submit `req1 = ple_async_begin_single(*weights, host_state.ple.prev_tokens[1], tokens[0], tokens[1], h_v_ple_pin + PLE_EMB_DIM)` (`~10 µs`, non-blocking!).
     - Reset `*h_v_ple_flag = 0; *h_v_ple_spins = 0; *h_v_ple_tmo = 0;` before `host_publish()`.
     - Update `host_state.ple.prev_tokens` identically (`first_ple_tokens` saved for `reject_second_token`!).
     - Submit `auto ev = host_graphs.submit(graph);`.
     - **Immediately after `submit(graph)`**, before the `for (il = 0..N_LAYERS-1)` loop:
       ```cpp
       ple_async_wait(req1);
       host_publish();
       host_flag_raise(h_v_ple_flag);
       ```
     - Check `*h_v_ple_tmo != 0` in the post-step timeout check (`gpu_backend.cpp:2025`).

3. **`src/main.cpp` (line 539) & `src/serve_session.cpp` (line 923)**:
   - Either pass `next_tok` + `state.ple` into a tiny wrapper or call `gpu_engine.prefetch_verify_ple_tok0(state.ple, next_tok)` right before `gpu_engine.mtp_draft_step(...)` (inside `mtp_draft_step`, submit `g_mtp2` first, then run `req0`, then wait on `g_mtp2` — or simply submit `req0` before `mtp_draft_step` so NVMe runs in parallel with `g_mtp2`!).

---

## 3. HC Decode Optimization (`81×` calls/step, `-0.45 to -0.60 ms/step`)

### 3.1 Why Current HC Decode Leaves ~0.5 ms on the Table
In `hc_mix_fused_t1` (`src/gpu_backend.cpp:5721-5800`) for `NT = 2`:
1. **`launch_hc_combine_rmsnorm_f32_batch<2>`** (`src/hcfast.hpp:29`): `8 WGs × 256 threads`, writes FP32 `d_hc_xn` (`64 KB`).
2. **`launch_hc_down_f32_t2`** (`src/hcfast.hpp:221`):
   - **Largest byte consumer of HC**: `260 × 8192` `Q8_0` AoS = `2.40 MB/call` × `81` = **`194.1 MB/step`** (55% of all HC bytes!).
   - Uses legacy `HC_WG = 256` (`GS = 4`), uncoalesced 36-byte AoS strided loads, FP32 `xn` (64 KB), and scalar `int8→float` + FP32 `fma`.
3. **`hcnext::launch_hc_up_stream_mix_f32<Q6_K, 2>`** (`src/hcnext.hpp:300`):
   - `128 WGs × 512 threads`, `w_up` (`1.72 MB`) L2-cached across `NT=2`. **DO NOT touch WG count or add SLM (`NEG-009`)**.

### 3.2 Concrete Solution: `src/hc_dec_fast.hpp`
Implemented and ready to benchmark in `src/hc_dec_fast.hpp`:
1. **`hcdec::launch_hc_combine_rmsnorm_q8_batch<2, 512>`**:
   - Upgrades `HC_WG = 256 → 512` (`VECS = 1` `float4`/thread, halves register footprint, 2× SGs/Xe-core).
   - Emits `d_hc_xn_q8` (`BlockQ8_1`, 18.4 KB — **already allocated** in `gpu_backend.cpp`!) in-place via zero-SLM, zero-barrier 8-lane subgroup butterfly (`lid ^ 1, ^ 2, ^ 4`), since lanes `0..7` and `8..15` of each 16-lane subgroup already own 2 contiguous 32-element blocks!
2. **`hcdec::launch_hc_down_q8_soa_t2<WG, TPR>`**:
   - Uses existing `q8_soa.hpp` lossless SoA layout (`[qs_plane][d_plane]`, 34 B/blk vs 36 B/blk -> **saves `10.8 MB` VRAM** across 81 matrices = +6 MoE cache slots!).
   - Coalesced `sycl::uint4` weight loads + `dp4a_ss` (`__spirv_SDot`) on `w_q8 × xn_q8`, reading `18.4 KB` `xn_q8` instead of `64 KB` `xn_f32`.
   - Targets **`~340–360 GB/s`** (`0.52–0.55 ms/step` vs `~1.10 ms/step` baseline → **`-0.45 to -0.60 ms/step`**).
3. **`hcdec::launch_hc_down_f32_t2_wg512`**:
   - Clean AoS fallback for `QWEN4_NO_Q8_SOA=1` (`WG=512, GS=2` instead of `WG=256, GS=4`).

### 3.3 Exact Integration Patch for `src/gpu_backend.cpp`
- **Line 25**: `#include "hc_dec_fast.hpp"`
- **Lines 4136, 4266, 4269** (weight placement):
  - `d_output_hc_down = q8_soa_on ? place_q8_soa(w.output_hc_down) : place(w.output_hc_down);`
  - `dl.hc_attn_down_inject = q8_soa_on ? place_q8_soa(lw.hc_attn_down_inject) : place(lw.hc_attn_down_inject);`
  - `dl.hc_ffn_down_inject  = q8_soa_on ? place_q8_soa(lw.hc_ffn_down_inject)  : place(lw.hc_ffn_down_inject);`
- **Line 5055** (`hc_mix_gpu` prefill path — zero tech debt!):
  - Pass `q8_soa_on` template branch to `launch_mkl_matmul_q8_1_bf16<GGMLType::Q8_0, true>` (already implemented!) and use `mm_q8_soa_batch` for `n_tokens < 256`.
- **Lines 5740–5775** (`hc_mix_fused_t1`):
  - When `q8_soa_on`: call `gpu::hcdec::launch_hc_combine_rmsnorm_q8_batch<NT, 512>(..., d_hc_xn, d_hc_xn_q8, ...)` followed by `gpu::hcdec::launch_hc_down_q8_soa_t2<BEST_WG, BEST_TPR>(..., d_hc_xn_q8, d_hc_xn_q8 + HC_DIM/32, ...)` (for `NT==2`) or `launch_hc_down_q8_soa_t1` (for `NT==1`).
  - Keep `hc_up` unchanged (`hcnext::launch_hc_up_stream_mix_f32<GGMLType::Q6_K, 2>`).

---

## 4. MTP Draft `blk.40` Optimization Plan (`-0.45 to -0.65 ms/step`)

In priority order (each step independently testable via `QWEN4_MTP_DEBUG=1` + `MTPSELFCHECK`):
1. **MTP `Q5_K` SoA Repacking (`-0.20 to -0.25 ms/step`)**:
   - In `setup_mtp_dense` (`gpu_backend.cpp:8731`), repack `eh_proj` (`4096×2048`), `attn_qkv` (`2048×10240`), and `attn_output` (`8192×2048`) (`31.7 MB` total) using existing `q45ksoa::repack_q5k_aos_to_soa` (`src/q45k_soa.hpp`).
   - Replace `mm_t1<Q5_K>` in `submit_mtp_launches` with `q45ksoa::launch_q5k_soa_t1<D_MODEL, 128, 1>` (`attn_qkv`) and `<8192, 128, 1>` (`attn_output`).
2. **MTP `t=0 / t=1` Launch Fusion in `g_mtp2` (`-0.12 to -0.18 ms/step`)**:
   - Fuse `launch_mtp_rmsnorm_row` + `launch_mtp_eh_input` + `launch_mtp_quantize_rows_q8_1` into 1 kernel (-2 launches, eliminates 128 KB `d_mtp_eh` global R/W).
   - For `n_tokens == 2`, replace the two serial `t=0` and `t=1` passes of `hc_attn`, `attn_k/v`, `indexer_k`, `qsa_prep_pack_t1`, and `qsa_kv_fanout_t1` with batched `t2` launches (`qsa_prep_pack_t2`, `qsa_kv_fanout_t2`, `bf16_t2` for `indexer_k`), cutting ~8–10 serial launches and eliminating duplicate reads of `hc_attn_down/up` and `attn_k/v`.
3. **MTP MoE Coalesced `Dec2Q4_K` / `Dec2Q5_K` (`-0.10 to -0.14 ms/step`)**:
   - Replace legacy `q4k_block_q8`/`q5k_block_q8` in `launch_mtp_shexp_hit_gate_up_q4_k` & `_down_q4_k` (`src/gpu_mtp_draft.hpp:923-1055`) with the coalesced `Dec2Q4_K`/`Dec2Q5_K` vector-load pattern from `src/moe_hit_fast.hpp`.
4. **MTP `hc_down_q5_k` / `hc_up_mix_q5_k` -> `Q8_1` `dp4a_ss` (`-0.06 to -0.10 ms/step`)**:
   - Replace scalar FP32 `fma` loops in `gpu_mtp_draft.hpp:551-782` with `dp4a_ss` on `Q8_1` activations.

---

## 5. Main Agent Build & Benchmark Commands

Run on A750 (`a750:/mnt/models/linux/llm/qwen4-35b-a3b-intel-arc-a750`):
```bash
icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device acm-g10" \
     experiments/hardware/bench_hc_decode.cpp -o /tmp/bench_hc_decode

ONEAPI_DEVICE_SELECTOR=level_zero:gpu /tmp/bench_hc_decode
```
Expected output:
- Accuracy gate: `combine_rmsnorm_q8` `max_abs <= 1e-6`, `hc_down_q8_soa_t2` vs CPU Q8 exact `max_abs <= 1e-5` (`rel_l2 == 0.000000`), vs FP32 baseline `cos >= 0.9999`, `ple_wait_copy_t2` `max_abs == 0.0`.
- Performance table: exact `us/call`, `81x ms/step`, `GB/s`, and `WG/TPR` winner for `launch_hc_down_q8_soa_t2`, plus `ple_wait_copy_t2` 0-spin latency (`~2–4 us`).
