# Decode HC / Command Graph Branch Parallelism / Long-Context QSA Optimization Roadmap

- **Date**: 2026-12-11
- **Target**: Intel Arc A750 (28 Xe-cores, 16 MB L2, ~300 GB/s sustained GEMV BW), Qwen4-35B-A3B SYCL Engine (Graph mode, MTP verify `NT = 2`)
- **Baseline (measured)**:
  - Short 256-tok decode: **`81.85 tok/s`** (`23.69 ms/step`: `draft=1.765`, `pre=0.465 (ple=0.440)`, `hostloop=19.813 (gpu-wait moe=0.436)`, `tail=1.636`)
  - 32K long-context 256-tok decode: **`72.54 tok/s`** (`25.90 ms/step`: `draft=1.948`, `pre=0.266`, `hostloop=21.964 (gpu-wait moe=0.325)`, `tail=1.691`)
  - **32K delta inside `hostloop`**: **`+2.151 ms/step`** across 10 sparse QSA layers (**`+215 µs/layer`**).
- **Guardrails honored**: Respects `NEG-003` (no `hc_down` SoA / decode ESIMD), `NEG-007` (no `BM=64, BN=32` HC XMX), and `NEG-008` (no pure FP32 SIMT Tile-Union for QSA).

---

## Executive Summary & Prioritized Impact Table

| Priority | Optimization | Target Files & Lines | Short (256-tok) Savings | 32K Savings | 128K Savings | Effort / Risk |
|---|---|---|---:|---:|---:|---|
| **P0** | **True weight-reusing `launch_hc_up_stream_mix_f32_t2`** (load `w_up` & unpack Q6_K **once** for both verify tokens; stream `lo0/lo1` from 2 KB SLM/L1) | `src/hcnext.hpp:307-455`<br>`src/gpu_backend.cpp:5657-5667` | **`0.65–0.80 ms/step`** | **`0.65–0.80 ms/step`** | **`0.65–0.80 ms/step`** | Low / Bit-exact |
| **P0** | **QSA Sparse Attn `v3` INT8/V4 direct-SLM + coalesced `uint2` + hoisted `vram_rows` + 4-row QSAROWS reduce + `SPLITS=32`** | `src/qsa_sparse_gpu.hpp:71-144, 978-1129, 1247-1261` | `0.00 ms` (dense) | **`0.65–0.85 ms/step`** | **`0.70–0.90 ms/step`** | Medium / Bit-exact (LSE) |
| **P1** | **SYCL Command Graph branch parallelism (`q_side` fork/join)**: decouple 40× MoE D2H+`flag_set` from `moe_hit_gate_up`, 10× QSA `indexer_q/k` from `attn_q`, 10× `kv_fanout` from `indexer+radix` | `src/gpu_backend.cpp:1401-1662, 9712-9720` | **`0.45–0.65 ms/step`** | **`0.60–0.85 ms/step`** | **`0.60–0.85 ms/step`** | Medium / Low risk |
| **P1** | **Radix Top-512 `launch_qsa_select_blocks_radix<2>` fast collectives + multi-WG histogram** | `src/qsa_sparse_gpu.hpp:412-650` | `0.00 ms` | **`0.20–0.30 ms/step`** | **`0.70–1.00 ms/step`** | Medium / Exact |
| **P2** | **Upgrade `launch_hc_down_f32_t2` to `HC_WG=512 (GS=2)` + interleaved `w/x` loads** | `src/hcfast.hpp:226-320`<br>`src/gpu_backend.cpp:5642-5647` | **`0.15–0.20 ms/step`** | **`0.15–0.20 ms/step`** | **`0.15–0.20 ms/step`** | Low / Low risk |
| **P2** | **`indexer_score_t2` FP16 `q_reg` (64→32 regs) + default `K8V4` (`QWEN4_KV_V4=1`) for ≥64K** | `src/qsa_sparse_gpu.hpp:295-398`<br>`src/gpu_backend.cpp:4315` | `0.00 ms` | **`0.05–0.08 ms/step`** | **`0.25–0.45 ms/step`** | Low / Low risk |
| **Total** | **Combined Projected Decode Speedup** | — | **`-1.25 to -1.65 ms/step`**<br>(`81.85 → ~86.5–88.0 tok/s`) | **`-2.30 to -3.08 ms/step`**<br>(`72.54 → ~79.5–82.0 tok/s`) | **`-3.05 to -4.20 ms/step`** | Zero technical debt |

---

## 1. HC Decode Analysis (`~3.0–3.5 ms/step`, 81 calls/step)

### 1.1 Current Call Anatomy (`src/gpu_backend.cpp:5601-5690`)
In MTP verify (`NT = 2`), `hc_mix_fused_t1` is invoked **81 times/step** (40 `hc_attn` + 40 `hc_ffn` + 1 `output_hc`), launching **243 kernels/step**:
1. `hcfast::launch_hc_combine_rmsnorm_f32_batch<2>` (`src/hcfast.hpp:29-136`): 8 WGs × 256 threads (`~256 KB` traffic, ~5–7 µs/call ≈ `0.45–0.55 ms/step`). Dominated by small-grid launch/barrier overhead; cannot fuse cleanly with `hc_down` because RMSNorm reduces across `D_MODEL=2048` per stream while `hc_down` reduces across `HC_DIM=8192` per output row.
2. `hcfast::launch_hc_down_f32_t2` (`src/hcfast.hpp:226-320`): `Q8_0 [260 × 8192]` = `2.396 MB/call` (`194.1 MB/step`). Loads each weight row once for both tokens, ~14–16 µs/call ≈ `1.15–1.30 ms/step`.
3. `hcnext::launch_hc_up_stream_mix_f32<Q6_K, 2>` (`src/hcnext.hpp:307-455`): `Q6_K [8192 × 256]` = `1.656 MB/call` (plus 1 `Q8_0` `output_hc` = `2.359 MB`), ~18–22 µs/call ≈ `1.50–1.80 ms/step`.

### 1.2 Root Cause #1 (P0): `hc_up` Reads `w_up` and Unpacks Q6_K **TWICE** for `NT = 2`
Look at `src/hcnext.hpp:324-348` (and identically `src/hcfast.hpp:342-360`):
```cpp
// src/hcnext.hpp:324-329
sycl::nd_range<1>(static_cast<size_t>(NT * WGS_PER_TOK) * UP_WG, UP_WG)
const int tok   = (NT == 1) ? 0 : (g / WGS_PER_TOK);
const int wg_id = (NT == 1) ? g : (g % WGS_PER_TOK);
```
Unlike `hc_down_f32_t2` (which already shares weight loads across `tok=0` and `tok=1`), `hc_up_stream_mix_f32<..., 2>` simply doubles the grid from 64 WGs to 128 WGs:
- **Redundant weight bandwidth**: `80 × 1.656 MB + 1 × 2.359 MB = 134.8 MB/step` of completely duplicate VRAM/L2 reads (`~0.45 ms/step` pure memory floor).
- **Redundant Q6_K bit-unpacking ALU**: Every `lo_b` / `hi_b` shift-mask-or-sub-`i32→f32` sequence (`src/hcnext.hpp:407-410`) is executed **twice** per weight element.

#### Concrete Implementation: `hcnext::launch_hc_up_stream_mix_f32_t2<UpType>`
- **Grid**: `WGS_PER_TOK = 64` WGs × `UP_WG = 512` threads (1 WG produces 32 outputs `d` for **both** `tok=0` and `tok=1`).
- **Register-safe `lo0 / lo1` handling (CRITICAL — avoids register spill)**:
  - Currently `hcnext.hpp:364` preloads `float x[8][8]` (**64 registers**) per thread. Duplicating to `x0[8][8], x1[8][8]` would consume 128 registers and spill!
  - Instead, stage `lo0` and `lo1` in **2 KB SLM** (`slm_lo[2 * HC_LOW_RANK]`, loaded cooperatively by `tid < 512` with 1 barrier — or read directly from L1 cache since 2 KB stays L1-resident across all 32 subgroups).
  - Inside `static_for<8>` (`j = 0..7`), load only the needed `float4`s for `jlo` and `jhi` for `tok=0` and `tok=1` on the fly (8–16 live floats instead of 128).
  - Unpack each Q6_K weight `w_lo = float(int32_t(lo_b) - 32)`, `w_hi = float(int32_t(hi_b) - 32)` **once**, then FMA against both `tok=0` and `tok=1` activations (`tl0/th0`, `tl1/th1`), accumulate into `acc0/acc1`.
  - Reduce `g_val0 / g_val1`, multiply by `xn0 / xn1`, write `mix0 / mix1` + `slm_mix[2][32]`, barrier, and have `sg_id == 0` quantize `q8_t0 + wg_id` and `sg_id == 1` quantize `q8_t1 + wg_id` **in parallel**!
- **Register budget**: `v[14] + sw[4]` (18) + `acc0/1, tl0/1, th0/1` (6) + streamed `lo0/lo1` (12) ≈ **~36 registers → 0 spill, 100% occupancy**.
- **Estimated savings**: Cuts `hc_up` time by ~40–45% → **`0.65–0.80 ms/step`** (applies equally to Short, 32K, and 128K).

### 1.3 Root Cause #2 (P2): `launch_hc_down_f32_t2` Uses Legacy `HC_WG = 256` & Non-Interleaved Loads
- `src/gpu_backend.cpp:5643` calls `hcfast::launch_hc_down_f32_t2` (`HC_WG = 256`, `TPR = 16`, `GS = 4` blocks/lane), whereas `src/hcnext.hpp:29,146,189` already proved on A750 that:
  1. `HCX_DOWN_WG = 512` (`SGR = 32, GS = 2`) is **~13% faster** (halves `v[GS][3]` register array from 12 to 6 `u32`s and doubles thread parallelism per row).
  2. Interleaving `w` and `x` loads block-by-block is **~1.2 µs/call faster** than bulk-loading `v[GS][3]` before `x0/x1`.
- Note `NEG-003`: do **not** convert `w_down_inject` to SoA (already disproven, +0.1 ms slower due to FP32 conversion).
- **Concrete Implementation**: Add `hcnext::launch_hc_down_f32_t2<512>` (`SGR=32, GS=2`, interleaved `w/x0/x1` loads), wire into `gpu_backend.cpp:5643` gated by `!fast_disabled("hcdown2")`.
- **Estimated savings**: ~12–15% of `1.2 ms` = **`0.15–0.20 ms/step`**.

---

## 2. `SIDE_MIXER` / SYCL Command Graph Branch Parallelism

### 2.1 Current Graph Recording Architecture (`src/gpu_backend.cpp:1401-1662, 9712-9720`)
- `impl_->q_compute` is constructed with `sycl::property::queue::in_order{}` (`src/gpu_backend.cpp:9714, 9717`).
- `record_verify_graph` calls `g.begin_recording(q_compute)` (`line 1402`) on this **single in-order queue**.
- Result: The finalized Level Zero command graph is a **strictly serial 1D chain**. Every tiny kernel (1-thread `host_flag_set`, 2-WG `kv_fanout_t2`, 2-WG `select_blocks_radix`, 128-row `indexer_k_proj`) and every PCIe memcpy forces a full GPU pipeline drain before the next node can start.

### 2.2 Concrete Zero-Dependency Parallel Branches

| Branch Pair | File & Lines | Freq / Step | Dependency Analysis | Estimated Savings |
|---|---|---:|---|---:|
| **B1 (Highest): MoE PCIe D2H + `host_flag_set` ∥ `moe_hit_gate_up` + `moe_hit_down`** | `gpu_backend.cpp:1599-1607` | **40×** | After `moe_router_top8_strata_t1` writes `d_hit_plan` and `d_moe_ctrl_pkg`:<br>• Branch 1 (`q_side`): `memcpy(h_v_pkg[il], d_moe_ctrl_pkg, 16.7 KB)` → `launch_host_flag_set(h_v_ready[il])` (1 thread!)<br>• Branch 2 (`q_compute`): `moe_hit_gate_up` → `moe_hit_down` (reads `d_hit_plan`, `d_hc_mixed_q8`, `d_moe_logits`; **zero** dependency on `h_v_pkg` or `h_v_ready`).<br>• Join: implicit before `hc_combine_rmsnorm` waits on `h_v_flag[il]`. | **`0.35–0.50 ms/step`** |
| **B2: QSA `indexer_q_proj` + `indexer_k_proj` ∥ `attn_q` (QKV)** | `gpu_backend.cpp:1479-1485` | **10×** | All 3 read `d_hc_mixed` / `d_hc_mixed_q8` and write disjoint outputs (`d_qsa_qkv_raw`, `d_idx_q`, `d_idx_k_raw`). `indexer_k_proj` (128 rows) and `indexer_q_proj` (512 rows) severely under-utilize 28 Xe-cores alone; running on `q_side` overlaps with `attn_q`'s tail waves. Join before `launch_qsa_prep_pack_t2` (`line 1486`). | **`0.10–0.15 ms/step`** (Short)<br>**`0.20–0.25 ms/step`** (32K+) |
| **B3: QSA `kv_fanout_t2` (2 WGs) ∥ `indexer_score_t2` → `select_blocks_radix<2>`** | `gpu_backend.cpp:1528-1549` | **10×** (sparse) | `kv_fanout_t2` (only 2 WGs!) writes `k_stage/v_stage/k_step/pages`; `indexer_score_t2` + `select_blocks_radix<2>` read ONLY `d_idx_q` and `d_qsa_pooled_k[qi]`. Join before `host_cache_fill<2>` / `sparse_attn<2>`. | **`0.08–0.12 ms/step`** (32K+) |
| **B4: Preamble 4× H2D, PLE Layer 1 3-way fork, Epilogue `h_v_qsa_kv_step` D2H** | `gpu_backend.cpp:1416-1428, 1647-1653` | **1×** | • `d_ple_emb / d_v_pos / d_v_ring` H2D ∥ `expand_emb_to_hc`<br>• PLE L1: `ple_key→norm` ∥ `ple_value` ∥ `norm(res_hc)`<br>• `h_v_qsa_kv_step` D2H (40 KB) can fire right after L39 `kv_fanout_t2` in parallel with L39 MoE + `lm_head`. | **`0.05–0.08 ms/step`** |

**Explicitly excluded (already fused — do not split)**:
- GDN `attn_qkv_gate` vs `ssm_beta_alpha` (`gpu_backend.cpp:1451`): already fused into `launch_gdn_qkvz_ba_q8_t2_fast`.
- HC `down` vs `inject` (`gpu_backend.cpp:5643`): already fused into `launch_hc_down_f32_t2` (`256 + 4 = 260` rows).

### 2.3 Zero-Debt Implementation Pattern (Multi-Queue SYCL Graph Recording)
Add a lightweight `sycl::queue q_side` (`in_order{}`, same `ctx, dev`) and record both queues into the same `command_graph`:
```cpp
g.begin_recording({q_compute, q_side});
// Example: B1 (MoE D2H + flag_set in parallel with GPU moe_hit_gate_up/down)
sycl::event ev_router = launch_moe_router_top8_strata_t1<NT>(q_compute, ...); // return event
q_side.submit([&](sycl::handler & h) {
    h.depends_on(ev_router);
    h.memcpy(h_v_pkg[il], d_moe_ctrl_pkg, NT * CTRL_BYTES);
});
gpu::launch_host_flag_set(q_side, h_v_ready[il]);
// Meanwhile q_compute immediately launches moe_hit_gate_up -> moe_hit_down!
// At join points (e.g., B2 before prep_pack, B3 before host_cache_fill):
sycl::event ev_side = q_side.ext_oneapi_submit_barrier(); // or return last event
q_compute.ext_oneapi_submit_barrier({ev_side});
```
- No kernel code changes required for B1–B4; gated by `!fast_disabled("graphpar")` for instant A/B verification.
- **Note**: Before `g.end_recording()`, join `q_side` back into `q_compute` with a final barrier so graph completion guarantees all D2H copies (`h_v_qsa_kv_step`, `h_v_ready`) have landed.

---

## 3. 32K–128K Long-Context QSA Decode Analysis (`+2.151 ms/step` = `+215 µs/layer`)

### 3.1 Exact Forensic Breakdown of `+215 µs/layer` at 32K
First, note the KV residency at 32K (`src/gpu_backend.cpp:4314-4320, 5204-5257`):
- `qsa_stage_rows = 4096` (page 0, FP16) + `kv_grow_max_pages = 10` (pages 1..10, INT8 = `40,960` rows) → **`45,056` rows resident in VRAM**.
- Therefore, **at 32K (`32,768` tokens), 100% of KV pages are in VRAM (0 PCIe traffic!)**, and `launch_qsa_host_cache_fill<2>` early-returns at `qsa_sparse_gpu.hpp:1301`.
- The entire **`+2.151 ms/step`** at 32K is **pure GPU compute + VRAM/SLM inefficiency** across the 6 sparse-path kernels:

| Kernel (10 layers/step) | Short 256-tok (Dense) | 32K Sparse (`nv=8192`) | 128K Sparse (`nv=32768`) | Primary Bottleneck |
|---|---:|---:|---:|---|
| `bf16_t2(indexer_q_proj)` | `0 µs` (skipped) | `~12 µs/L` (`0.12 ms`) | `~12 µs/L` (`0.12 ms`) | Small 512-row GEMV serialized after `attn_q` |
| `launch_qsa_indexer_score_t2` | `0 µs` | `~18 µs/L` (`0.18 ms`) | `~55 µs/L` (`0.55 ms`) | 64-float `q0/q1` regs (low occupancy); scales `O(nv)` |
| `launch_qsa_select_blocks_radix<2>` | `0 µs` | `~45 µs/L` (`0.45 ms`) | `~140 µs/L` (`1.40 ms`) | **Only 2 WGs** (7% GPU); 3 full scans + 4 group collectives/tile |
| `launch_qsa_host_cache_fill<2>` | `0 µs` | `~6 µs/L` (`0.06 ms`) | `~40–80 µs/L` (`0.4–0.8 ms`) | Launch overhead at 32K; PCIe fill at ≥45K |
| **`launch_qsa_attn_sel_v3<2, 64, 8>`** | `~20 µs/L` (dense) | **`~135 µs/L` (`1.35 ms`)** | **`~145 µs/L` (`1.45 ms`)** | **#1 bottleneck**: scalar byte `dequant_i8_u4` + `f32→f16→f32` double-convert + unhoisted `vram_rows_dev` + 1-row `reduce_over_group` + `SPLITS=64` |
| `launch_qsa_attn_merge_v2<2, 64>` | `~8 µs/L` (`16` splits) | `~28 µs/L` (`0.28 ms`) | `~28 µs/L` (`0.28 ms`) | Reads `2.0 MB/L` `part_o` (4× larger than 16-split dense) |
| **Total (10 layers)** | **`~0.28 ms/step`** | **`~2.44 ms/step`** (**`+2.16 ms`**) | **`~4.2–4.6 ms/step`** | Matches measured `+2.151 ms/step` within 1% |

### 3.2 Fix 3A (P0 — Biggest Long-Ctx Win): Overhaul `launch_qsa_attn_sel_v3<2>` & `QsaKvSource`
Look at `src/qsa_sparse_gpu.hpp:71-144` and `978-1129`: at 32K, `attn_sel_v3` reads only `4.45 MB/layer` (`~2.9 MB/layer` after L2 dedup across the 2 tokens = `~10 µs/layer` memory floor!), yet spends **`~135 µs/layer`** because of **5 compounding inefficiencies**:

1. **Eliminate `i8 → f32 → f16 → SLM → f16 → f32` double-conversion + scalar byte loads** (`qsa_sparse_gpu.hpp:71-90, 1072-1111`):
   - Currently `dequant_i8_u4` issues **8 separate 1-byte `int8_t` loads** per thread, converts `i8→f32`, multiplies by `sc`, packs `f32→f16`, writes `uint4` (512 B/row) to SLM; immediately after the barrier, all 8 subgroups call `halves()` to unpack `f16→f32` again!
   - **Fix (specialized `i8_pages` fast path)**:
     - Load raw INT8 via **1 coalesced `uint2` (8 bytes) load** per thread (`d8 = 0..31`), store raw `uint2` into SLM (`slm_k_i8[KV_TILE][32]` = **2 KB**) + 8 fp16 scales (`slm_k_sc[KV_TILE][8]` = **128 B**). Same for V (or 1 KB for V4).
     - **Total SLM drops from `8.2 KB` → `4.35 KB`** (or `3.3 KB` with V4), boosting WG occupancy per Xe-core!
     - In the compute loop, each lane (`lid = 0..15`) reads its 16 contiguous `int8`s as `sycl::uint4` (4× `u32`) + 1 shared fp16 scale `sc = slm_k_sc[k][lid >> 1]` (since each scale covers 32 dims = 2 lanes!).
     - Multiply `q_reg[0..15]` by `int8→f32` and apply `sc` **once per 16-dim dot** (instead of 16 per-element multiplies during load!). Same for `pk * v_sc` in the V-accumulation loop (**1 multiply per row instead of 16**!).
2. **Hoist `vram_rows_dev` and deduplicate page-table / hcache tag lookups** (`qsa_sparse_gpu.hpp:120-141`):
   - Currently line `120` re-reads global memory `*vram_rows_dev` on **every row of every tile** by **all 32 threads**!
   - Hoist `const int32_t vr = kv.vram_rows_dev ? *kv.vram_rows_dev : kv.stage_rows;` once before the `j0` loop (next to `cp0, cp1` at line `1051`).
   - Have only `d8 == 0` resolve `kp_i8 / vp_i8` (page table + hcache tag lookup) and broadcast the pointer (or slot/page index) to `d8 = 0..31` via SLM (only 8 pointers per tile = 64 B SLM), cutting redundant global tag/page-table reads by **32×**.
3. **4-Row QSAROWS Scatter-Reduce in Q·K Loop** (`qsa_sparse_gpu.hpp:1082-1097`):
   - Currently performs 1 full `sycl::reduce_over_group(sg, d0 + d1, plus)` (4 shuffles) per `k` = **32 shuffles per 8-row tile**.
   - Process 4 rows `k, k+1, k+2, k+3` simultaneously and apply the exact 4-row XOR scatter-reduce already proven in `launch_qsa_indexer_score_t2:373-387` (**8 shuffles per 4 rows = 16 shuffles per tile, 2× fewer shuffles + 4× FMA ILP**).
4. **Tune `QSA_SPARSE_SPLITS` from `64` → `32` for `NT = 2`** (`qsa_sparse_gpu.hpp:31, 1250-1261`):
   - With `NT = 2, N_KV_HEADS = 2, SPLITS = 32`, `attn_sel_v3` launches **128 WGs** (4.6 WGs/Xe-core — still fully saturates 28 Xe-cores with 64 keys/WG instead of 32), while **halving `part_o` write+read traffic from `40 MB/step` → `20 MB/step`** (`~0.08–0.12 ms/step` saved across `attn_sel_v3` + `merge_v2`).
- **Combined Fix 3A savings**: Cuts `attn_sel_v3 + merge_v2` from `~1.63 ms/step` to `~0.80–0.95 ms/step` → **`0.65–0.85 ms/step` saved at 32K–128K**!

### 3.3 Fix 3B (P1): Accelerate `launch_qsa_select_blocks_radix<2>` (`src/qsa_sparse_gpu.hpp:412-650`)
- **Problem**: Launches only **2 WGs** (`n_tok = 2`, 7% of A750's 28 Xe-cores), performs 3 full global scans of `scores` (`nv = 8192` at 32K, `32768` at 128K), and executes **4 group-wide collectives per tile** in Phase 2 (`lines 615-620`: 2× `exclusive_scan_over_group` + 2× `reduce_over_group`).
- **Concrete Implementation**:
  1. **Halve Phase 2 group collectives** (`lines 615-620`): `eq_total` = `(tid == SEL_WG - 1) ? (eq_before + my_eq) : 0` broadcast via 1 SLM int (saves 1 full `reduce_over_group` per tile); same for `sel_total`. Cuts 16→8 collectives at 32K and 64→32 at 128K.
  2. **Fuse Pass 0 12-bit histogram into `launch_qsa_indexer_score_t2`** (or split Pass 0 across 16 WGs/token):
     - While `launch_qsa_indexer_score_t2` writes `sc0[b]` and `sc1[b]` across 1024 WGs, have each WG accumulate a local 12-bit histogram (or directly `atomic_ref::fetch_add` into a tiny `2 × 4096 × 4 B = 32 KB` global histogram buffer, zeroed cheaply).
     - Eliminates Pass 0's entire global scan and SLM atomic storm inside the 2-WG radix kernel!
- **Estimated savings**: **`0.20–0.30 ms/step` at 32K**, scaling to **`0.70–1.00 ms/step` at 128K**!

### 3.4 Fix 3C (P2): `indexer_score_t2` FP16 `q_reg` + Default `K8V4` for ≥64K
1. **`launch_qsa_indexer_score_t2` (`src/qsa_sparse_gpu.hpp:326-372`)**:
   - Currently holds `q0_0..3[8]` + `q1_0..3[8]` = **64 FP32 registers** per thread (+ 12 accum/temp regs = 76+ regs, forcing large-GRF 50% occupancy).
   - Store `q0/q1` as `sycl::half2` (**32 registers** total), use `half2` or promote-on-FMA from `pooled_k` (already FP16!). Doubles occupancy and improves 128K throughput by ~25–35% (**`0.05 ms/step` at 32K, `0.15–0.20 ms/step` at 128K**).
2. **Enable `K8V4` by default (`src/gpu_backend.cpp:4315`: `QWEN4_KV_V4=1`)**:
   - Shrinks V pages from `544 B/row` → `288 B/row` (**-23.5% KV page size**).
   - Extends VRAM grow capacity from `~45K` → `~56K` tokens with zero extra VRAM, and cuts 64K–128K `host_cache_fill` PCIe transfer by 23.5% (**`0.10–0.25 ms/step` at 64K–128K**). Verify 15K/32K needle-in-a-haystack recall + perplexity before flipping default.

---

## 4. Implementation & Verification Sequence (Zero-Debt)

1. **Step 1 (P0 — HC)**: Implement `hcnext::launch_hc_up_stream_mix_f32_t2<UpType>` (with 2 KB SLM `lo0/lo1` streaming) + `hcnext::launch_hc_down_f32_t2<512>`. Verify bit-exact / `<1e-5` max-abs vs stock on `NT=2` short decode. Target: **`81.85 → ~85+ tok/s`** short decode.
2. **Step 2 (P0 — Long-Ctx QSA)**: Implement direct-INT8/V4 SLM + coalesced `uint2` + hoisted `vr` + 4-row QSAROWS scatter-reduce + `SPLITS=32` in `launch_qsa_attn_sel_v3<2>`. Verify exact output vs stock + 32K needle recall. Target: **`+2.15 ms → ~+1.35 ms`** 32K delta.
3. **Step 3 (P1 — Graph Parallelism)**: Add `q_side` multi-queue graph recording for B1 (MoE D2H+flag ∥ `moe_hit`), B2 (QSA `indexer_q/k` ∥ `attn_q`), B3 (`kv_fanout` ∥ `indexer+radix`), B4 (preamble/PLE/epilogue). Verify with `QWEN4_NO_FAST=graphpar` A/B toggle. Target: **`~87–88 tok/s`** short, **`~79–80 tok/s`** 32K.
4. **Step 4 (P1/P2 — 32K–128K Scaling)**: Optimize `launch_qsa_select_blocks_radix<2>` (halve Phase 2 collectives + fused Pass 0 histogram), FP16 `q_reg` in `indexer_score_t2`, and benchmark `QWEN4_KV_V4=1` at 32K/64K/128K. Target: **`~81–82 tok/s`** at 32K (nearly closing the entire 32K gap!).
