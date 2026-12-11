# Qwen4-35B-A3B Intel Arc A750 Decode Roofline Model (`verify2` + MTP)

> **Date**: 2026-12-11  
> **Target Engine**: `Qwen4-35B-A3B-UD-IQ4_XS` + `Q4_K` SoA `lm_head` + `Q8_0` SoA (`ssm_out`, `attn_qkv`, `attn_output`) + `K8V4` KV + `O_DIRECT` BF16 PLE  
> **Hardware**: Intel Arc A750 8 GB (`422.9 GB/s` measured GDDR6 stream read, `16 MB L2`, `28 Xe-cores / 448 XVE @ 2400 MHz`, `21–22 GB/s` PCIe 4.0 x16) + Ryzen 5 7500F (6C/12T AVX-512 VNNI, DDR5-6400 ~65–75 GB/s real)  
> **Current Measured Baselines** (`experiments/results/baselines.yaml` & `decode-hc-qsa-roadmap.md`):
> - **Short 256-tok (`MTP = 93.9%`, `1.939 tok/step`)**: **`82.38 tok/s`** (`23.54 ms/step`; `verify2_tail = 1.425 ms`)
> - **32K Long-Context (`MTP = 88.9%`, `1.889 tok/step`)**: **`68.20–73.5 tok/s`** (`25.69–27.70 ms/step`; `+2.15 ms/step` 32K QSA sparse delta pre-XMX/radix tuning)

---

## 1. Executive Verdict: Are 100 tok/s (Short) and 80 tok/s (32K–128K) Physically Achievable?

| Regime | Target | Target Step Budget | Pure GDDR6 Floor (`422.9 GB/s`) | Realistic A750 Physical Floor* | Current Measured | Gap to Close | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **Short (256 tok)** | **100 tok/s** (`MTP=93.9%`) | **`19.39 ms/step`** | `7.18 ms` (**`270.1 tok/s`**) | `~12.5 ms` (**`~155 tok/s`**) | `23.54 ms` (`82.38 tok/s`) | **`-4.15 ms/step`** | **YES — Physically Achievable** (`37%` of GDDR6 roofline) |
| **32K Sparse** | **80 tok/s** (`MTP=88.9%`) | **`23.61 ms/step`** | `7.37 ms` (**`256.5 tok/s`**) | `~13.5 ms` (**`~140 tok/s`**) | `25.69 ms` (`73.5 tok/s`)** | **`-2.08 ms/step`** | **YES — Physically Achievable** (`31%` of GDDR6 roofline) |
| **128K Sparse** | **80 tok/s** (`MTP=88.9%`) | **`23.61 ms/step`** | `7.51 ms` (**`251.4 tok/s`**) | `~14.8 ms` (**`~128 tok/s`**) | `~27.5 ms` (`~68.7 tok/s`) | **`-3.90 ms/step`** | **YES — Physically Achievable** (requires `K8V4` + Radix + Short-path stack) |

> \* **Realistic A750 Physical Floor** accounts for: (1) sustained quantized GEMV efficiency (`~340–360 GB/s`, i.e. 80–85% of GDDR6 roofline — already proven at `348 GB/s` for `Q8_0` SoA, `361 GB/s` for ESIMD XMX QSA, `385 GB/s` for `Q4_K` SoA), (2) Level Zero graph dispatch/barrier floor (`~2.0–2.5 ms` after branch parallelism & fusion), (3) `O_DIRECT` NVMe PLE (`~0.25 ms` if not overlapped), (4) exposed CPU cold-MoE tail jitter (`~0.20 ms`), and (5) host sampling/orchestration (`~0.30 ms`).  
> \*\* `25.69 ms/step` = roadmap's `25.90 ms/step` minus `PROD-010` `Q4_K` SoA `-0.21 ms/step`. From `baselines.yaml`'s `68.20 tok/s` (`27.70 ms/step`), the gap is `-4.09 ms/step`.

**Key Architectural Insight**:  
At `82.38 tok/s` (`23.54 ms/step`), the engine is only achieving **`~129 GB/s` effective end-to-end GDDR6 throughput** (`30.5%` of `422.9 GB/s`). The remaining **`~16.36 ms/step`** above the `7.18 ms` pure GDDR6 floor is split across:
1. **Unoptimized quantized GEMV layouts (`IQ4_XS` MoE hit, `Q5_K` GDN, `Q6_K`/`Q8_0` AoS HC, `Q5_K` MTP)**: `~6.5–7.5 ms` above `422.9 GB/s` floor.
2. **Serial 1D Command Graph pipeline drains (`~659–699` nodes/step, `~4–6 µs/node`)**: `~3.5–4.0 ms/step` (especially `40×` MoE `D2H+flag_set`, `81×` HC `combine_rmsnorm`, `40×` `router_top8`, `10×` `kv_fanout`, `10×` `indexer_k/q`).
3. **GDN `ssm_state` FP32 3× read/write (`188.7 MB/step`) + non-coalesced QSA/MoE kernels**: `~2.5–3.0 ms/step`.
4. **External / Non-GDDR6 latency** (`PLE O_DIRECT` `0.44 ms`, exposed `gpu-wait moe` `0.44 ms`, host/MTP sync & sampling `~0.8–1.0 ms`): `~1.8–2.0 ms/step`.

---

## 2. Exact Per-`verify2`-Step Byte Budget (Every Module)

Device block sizes verified from `src/qwen4_config.hpp`, `src/q8_soa.hpp`, `src/q45k_soa.hpp`, `src/moe_hit_fast.hpp`, and `src/gpu_mtp_draft.hpp`:
- `Q8_0` AoS (device-padded): **36 B / 32 vals** (`1.125 B/val`) — used by `hc_down`, `ssm_beta_alpha`, `shexp`, `output_hc`.
- `Q8_0` SoA: **34 B / 32 vals** (`1.0625 B/val`) — used by `ssm_out`, `attn_qkv`, `attn_output`.
- `Q6_K`: **210 B / 256 vals** (`0.8203 B/val`) — `hc_up` (and fallback `lm_head`).
- `Q5_K`: **176 B / 256 vals** (`0.6875 B/val`) — `attn_qkv_gate`, MTP `blk.40`.
- `Q4_K`: **144 B / 256 vals** (`0.5625 B/val`) — `lm_head` SoA, MoE `down`.
- `IQ4_XS`: **136 B / 256 vals** (`0.53125 B/val`) — MoE `gate`, MoE `up`.
- `BF16`: **2 B/val** (`ple_key`, `ple_value`, `indexer_q_proj`, `indexer_k_proj`, `pooled_k`). `F32`: **4 B/val** (`ffn_gate_inp`, `ssm_state`).

### 2.1 Trunk (`verify2`, `NT = 2` tokens verified together) + Tail + MTP Draft

| Module | Count / Step | Tensor Shapes & Quantization | Exact Bytes / Step | GDDR6 Floor (`422.9 GB/s`) | Notes / L2 / External Bottleneck |
|---|---:|---|---:|---:|---|
| **HC (Attn + FFN)** | `80×` | `down_inject`: `Q8_0` AoS `[260×8192]` (`2.396 MB`)<br>`up`: `Q6_K` `[8192×256]` (`1.720 MB`) | `329.32 MB` | `0.779 ms` | `hc_up` (`1.72 MB`) auto-caches in `16 MB L2` across `NT=2` (confirmed by `PROD-010`). |
| **Output HC + HC Activations** | `1×` + `81×` | `output_hc`: `Q8_0` AoS `[256×8192] + [8192×256]` (`4.72 MB`)<br>Activations (`res_hc`, `xn`, `lo`, ~`256 KB × 81`) | `25.95 MB` | `0.061 ms` | `81 × 3 = 243` kernels/step; small-grid `combine_rmsnorm` is launch/barrier-bound. |
| **GDN Dense Projections** | `30×` | `attn_qkv_gate`: `Q5_K` `[12288×2048]` (`17.302 MB`)<br>`ssm_beta_alpha`: `Q8_0` AoS `[64×2048]` (`0.147 MB`)<br>`ssm_out`: `Q8_0` SoA `[2048×4096]` (`8.913 MB`) | `790.86 MB` | `1.870 ms` | `attn_qkv_gate` (`519.1 MB`) is the #1 dense weight consumer; fused `Q5_K` SoA (`qkvz+ba`) unlocks `~380 GB/s`. |
| **GDN Recurrent State** | `30×` | `ssm_state` FP32 `[32×128×128]` (`2.097 MB/L`)<br>1× read + 1× write `first_ssm` + 1× write `ssm_state` (`3×`) | `188.74 MB` | `0.446 ms` | `6.29 MB/L`! Compressing `ssm_state` / `first_ssm` to FP16/BF16 halves this to `94.4 MB` (`-0.22 ms` floor, `~0.5–0.7 ms` real). |
| **QSA Dense Projections** | `10×` | `attn_qkv`: `Q8_0` SoA `[9216×2048]` (`20.054 MB`)<br>`attn_output`: `Q8_0` SoA `[2048×4096]` (`8.913 MB`)<br>`indexer_k`: `BF16` `[128×2048]` (`0.524 MB`)<br>`indexer_q` (sparse only): `BF16` `[512×2048]` (`2.097 MB`) | Short: `294.91 MB`<br>Sparse: `315.88 MB` | Short: `0.697 ms`<br>Sparse: `0.747 ms` | `indexer_q/k` under-utilize 28 Xe-cores alone → overlap with `attn_qkv` via `B2` (`q_side`). |
| **QSA KV + Indexer + Merge** | `10×` | • **Short (256 dense)**: FP16 stage `524 KB/L` (`5.24 MB`)<br>• **32K Sparse (`K8V4`, `SPLITS=32`)**: `pooled_k` `2.10 MB/L` + `~2560` uniq KV rows × `832 B` (`2.13 MB/L`) + `part_o` R+W (`2.10 MB/L`) = `6.32 MB/L`<br>• **128K Sparse (`K8V4`, `SPLITS=32`)**: `pooled_k` `8.39 MB/L` + `2.13 MB/L` KV + `2.10 MB/L` `part_o` = `12.62 MB/L` | Short: `5.24 MB`<br>32K: `63.24 MB`<br>128K: `126.16 MB` | Short: `0.012 ms`<br>32K: `0.150 ms`<br>128K: `0.298 ms` | Note: `K8V8` + `SPLITS=64` at 32K is `90.77 MB` (`0.215 ms`). At 128K, ~5–15% cold KV misses over PCIe (`21 GB/s`) add `~0.15–0.40 ms` PCIe/fill overhead. |
| **MoE Router** | `40×` | `ffn_gate_inp`: `F32` `[257×2048]` (`2.105 MB/L`) | `84.21 MB` | `0.199 ms` | `router_top8_strata` + `D2H 16.7 KB` + `flag_set` are latency-bound → decouple via `B1`. |
| **Shared Expert (`shexp`)** | `40×` | `gate/up/down`: `Q8_0` AoS (`1.180 + 1.180 + 1.180 = 3.539 MB/L`) | `141.56 MB` | `0.335 ms` | Fused with GPU hit routed experts in `moe_hit_gate_up` / `moe_hit_down`. |
| **Cached MoE Routed (GPU)** | `40×` | `1.7039 MB/exp` (`gate/up` `IQ4_XS` `557 KB` each, `down` `Q4_K` `590 KB`)<br>With `t2_reuse` (~`11.5` uniq exp/L × ~`65%` VRAM hit ≈ **`7.5 exp/L`**) | `511.18 MB`<br>(`409–613 MB` for `6–9/L`) | `1.209 ms`<br>(`0.97–1.45 ms`) | Dominant irregular-load kernel (`IQ4_XS` codebook + `Q4_K` AoS); prime target for SoA / coalesced `uint4` loads. |
| **CPU Cold MoE (R5 7500F)** | `40×` | ~`4.0–4.5` uniq cold exp/L × `1.704 MB` = **`273–307 MB/step`** DDR5 | `0 MB` GDDR6<br>(`~290 MB` DDR5) | Overlapped<br>(exp. wait: `0.33–0.44 ms`) | DDR5-6400 @ `~65 GB/s` = `~4.5 ms` floor (`~6–8 ms` real AVX-512), hidden behind GPU `hostloop`. `B1` wakes CPU ~`100 µs/L` earlier! |
| **PLE (Layer 1)** | `1×` | GPU: `ple_key` BF16 `[8192×2048]` (`33.55 MB`) + `ple_value` BF16 `[2048×2048]` (`8.39 MB`)<br>NVMe `O_DIRECT`: `32 × 4 KB` random reads (`128 KB`) | `41.94 MB` GDDR6<br>(`128 KB` NVMe) | `0.099 ms` GDDR6<br>(`~0.25–0.44 ms` NVMe) | NVMe `O_DIRECT` I/O (`0.44 ms`) is completely serial before graph launch today → overlap with MTP draft! |
| **`lm_head` (Verify2 Tail)** | `1×` | `Q4_K` SoA `[248320×2048]` (`286.06 MB`, read ONCE for `NT=2`)<br>*(vs `Q6_K`: `417.18 MB`, `0.986 ms` floor)* | `286.06 MB` | `0.676 ms` | Already hitting **`385.0 GB/s` (`91.0%` roofline)**! Measured `tail = 1.425 ms` (includes `output_hc`, `topk5`, D2H, host sampling). |
| **MTP Draft (`blk.40`, `NT=1`)** | `1×` | `eh_proj` (`5.77 MB`) + 2× `hc` (`6.04 MB`) + `qsa_proj` (`18.72 MB`) + `9× Q5_K` MoE (`19.46 MB`) + `lm_head` `Q4_K` SoA (`286.06 MB`) | `335.85 MB` | `0.794 ms` | Measured `draft = 1.765 ms` short (`1.948 ms` 32K) → **`~0.97 ms` gap** above floor (non-SoA `Q5_K` + graph/sync overhead). |

### 2.2 Total Byte Budget & Hardware Lower Bounds

| Configuration | Total GDDR6 Bytes / Step | Pure GDDR6 Floor (`422.9 GB/s`) | Max tok/s @ `MTP=93.9%` (`1.939`) | Max tok/s @ `MTP=88.9%` (`1.889`) |
|---|---:|---:|---:|---:|
| **Short (256 tok, dense)** | **`3,035.8 MB`** (`3.04 GB`) | **`7.18 ms/step`** | **`270.1 tok/s`** | `263.1 tok/s` |
| **32K Sparse (`K8V4`, `SPLITS=32`)** | **`3,114.8 MB`** (`3.11 GB`) | **`7.37 ms/step`** | `263.3 tok/s` | **`256.5 tok/s`** |
| **128K Sparse (`K8V4`, `SPLITS=32`)** | **`3,177.7 MB`** (`3.18 GB`) | **`7.51 ms/step`** | `258.1 tok/s` | **`251.4 tok/s`** |

*(Sensitivity to MoE VRAM cache hit rate: shifting GPU hit rate from `6.0` to `9.0` unique experts/layer changes GDDR6 volume by `±102.2 MB` = `±0.24 ms/step` at `422.9 GB/s`. Note also that on PCIe 4.0 x16 at `21 GB/s`, the `40×` MoE control D2H (`40 × 16.7 KB = 668 KB`) + `h_v_qsa_kv_step` (`40 KB`) + preamble H2Ds (`~50 KB`) total `< 0.8 MB/step` = `0.038 ms` bandwidth — 100% latency/barrier bound, NOT PCIe bandwidth bound!)*

---

## 3. Exact Millisecond Budget to Hit 100 tok/s (Short) & 80 tok/s (32K–128K)

### 3.1 Short Decode: `82.38 tok/s` (`23.54 ms`) → `100 tok/s` (`19.39 ms`, Need **`-4.15 ms/step`**)

| # | Optimization | Target Component | Conservative Savings | Optimistic Savings | Notes / Guardrails |
|---|---|---|---:|---:|---|
| 1 | **SYCL Graph Branch Parallelism (`B1–B4`, `q_side`)** | `record_verify_graph` | **`-0.50 ms`** | `-0.70 ms` | Zero kernel changes; hides `40×` MoE D2H+`flag_set` & `10×` `indexer_k` and wakes CPU MoE earlier! |
| 2 | **Fused `Q5_K` SoA GDN (`qkvz + ba` single kernel)** | `30×` GDN (`519 MB`) | **`-0.35 ms`** | `-0.50 ms` | Must fuse `qkvz+ba` in 1 kernel (avoids `PROD-010`'s +30-launch regression). |
| 3 | **MoE Hit `IQ4_XS` / `Q4_K` Coalesced / SoA Micro-Kernel** | `40×` MoE hit (`511 MB`) + `shexp` (`142 MB`) | **`-1.10 ms`** | `-1.50 ms` | Biggest single kernel gap in `hostloop` (currently ~`4.0–4.5 ms` vs `1.54 ms` floor). |
| 4 | **GDN `ssm_state` / `first_ssm` FP16/BF16 Compression** | `30×` GDN recurrent (`188.7 → 94.4 MB`) | **`-0.55 ms`** | `-0.80 ms` | Halves state traffic + improves L2 retention; verify numerical stability on 15K/32K needle. |
| 5 | **HC `hc_down` (`WG=512`) + Fused `combine_rmsnorm` Tuning** | `81×` HC (`355 MB`) | **`-0.35 ms`** | `-0.55 ms` | Respect `NEG-003` & `PROD-010` (keep `hc_up` 128-WG L2-cached path). |
| 6 | **MTP Draft `blk.40` Graph + `Q5_K` SoA + Overlap PLE `O_DIRECT`** | `draft` (`1.765 ms`) + `pre/ple` (`0.465 ms`) | **`-0.85 ms`** | `-1.10 ms` | Overlap PLE NVMe prefetch (`-0.35 ms`) with MTP draft + cut MTP `blk.40` overhead (`-0.50 ms`). |
| 7 | **Verify2 Tail Cleanup (`output_hc` + `topk5` + async `kv_step` D2H)** | `tail` (`1.425 ms`) | **`-0.25 ms`** | `-0.35 ms` | `B4` hides `h_v_qsa_kv_step` D2H under `lm_head`; tune `topk5` reduction. |
| 8 | **CPU Cold MoE Exposure Mitigation (AVX-512 + `B1` early wakeup)** | `gpu-wait moe` (`0.436 ms`) | **`-0.25 ms`** | `-0.35 ms` | `B1` wakes CPU ~`100 µs/L` earlier; extra VRAM slots from `K8V4` raise GPU hit rate. |
| | **Total Short Stack** | — | **`-4.20 ms`** (**`19.34 ms` = `100.3 tok/s`**) | **`-5.85 ms`** (**`17.69 ms` = `109.6 tok/s`**) | **Crosses 100 tok/s even on conservative estimates.** |

### 3.2 Long-Context 32K–128K Decode: `~73.5 tok/s` (`25.69 ms`) → `80 tok/s` (`23.61 ms`, Need **`-2.08 ms` @ 32K / `-3.90 ms` @ 128K**)

| # | Optimization | 32K Savings | 128K Savings | Notes |
|---|---|---:|---:|---|
| 1 | **ESIMD FP16 XMX QSA (`PROD-009`) + `SPLITS=32` (`part_o` 40→20 MB)** | **`-0.75 ms`** | **`-0.85 ms`** | Already proven at `361.4 GB/s` (85.5% GDDR6 roofline) in `bench_esimd_xmx_qsa.cpp`. |
| 2 | **SYCL Graph Branch Parallelism (`B1 + B2 + B3 + B4`)** | **`-0.65 ms`** | **`-0.65 ms`** | `B2` hides `indexer_q/k` under `attn_qkv`; `B3` hides `kv_fanout` under `indexer+radix`. |
| 3 | **Radix Top-512 (`select_blocks_radix<2>`) Halved Collectives + Fused Pass-0 Histogram** | **`-0.25 ms`** | **`-0.85 ms`** | Eliminates 2-WG Pass-0 global scan bottleneck at 128K (`nv=32768`). |
| 4 | **`indexer_score_t2` FP16 `q_reg` + Default `K8V4` (`QWEN4_KV_V4=1`)** | **`-0.08 ms`** | **`-0.45 ms`** | Extends VRAM residency from `45K → 56K` tokens and cuts 128K PCIe fill by `23.5%`. |
| 5 | **Shared Trunk Wins (from §3.1 items 2–8, partial or full)** | **`-0.50 to -3.50 ms`** | **`-1.20 to -3.50 ms`** | Even just `PLE overlap + MTP draft + fused Q5_K SoA` pushes 32K well past `85 tok/s` and 128K past `80 tok/s`! |
| | **Projected Result** | **`23.46 ms` → `80.5 tok/s`** (QSA+Par alone)<br>**`20.2 ms` → `93.5 tok/s`** (with full §3.1) | **`23.5 ms` → `80.4 tok/s`** (with §3.1 subset)<br>**`21.2 ms` → `89.1 tok/s`** (with full §3.1) | **Both 32K and 128K comfortably beat 80 tok/s.** |

---

## 4. Critical Risk & Bottleneck Watchlist

1. **CPU Cold MoE Floor as GPU Speeds Up**: When GPU `hostloop` drops below `~16 ms/step` (`<400 µs/layer`), CPU cold MoE on Ryzen 5 7500F (~`4–5` cold experts/layer) can re-emerge as the critical path. **`B1` (`q_side` MoE D2H+`flag_set`) is mandatory** to give the CPU an immediate `~100–130 µs/layer` head start, and keeping VRAM MoE cache hit rate high (`≥65–70%` via `K8V4` + `Q8_0` SoA + `Q4_K` `lm_head`) is essential.
2. **Do Not Split Already-Fused Kernels**: Confirmed by `PROD-010` — adding `+30` serial kernel launches in a Level Zero command graph costs `~0.25–0.30 ms`, wiping out standalone microbench wins. Always fuse before SoA-converting small companion projections (`ssm_beta_alpha`).
3. **16 MB L2 Automatic Reuse**: Weights `≤ 2 MB` (`hc_up` `1.72 MB`, `router` `2.1 MB`) are already L2-cached across `NT=2` on A750; do not sacrifice WG occupancy to force SLM weight reuse (`PROD-010` negative result).
