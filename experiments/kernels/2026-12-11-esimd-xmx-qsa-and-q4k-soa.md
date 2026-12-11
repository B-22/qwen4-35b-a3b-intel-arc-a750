# 单 Query 低 SLM ESIMD FP16 XMX QSA + `Q4_K` SoA 解码优化（`PROD-009` / `PROD-010`）

- **日期**：2026-12-11
- **分支**：`perf/strata-sycl-opt`
- **实现文件**：`src/qsa_esimd_xmx.hpp`、`src/q45k_soa.hpp`、`src/gpu_backend.cpp`
- **回退开关**：`QWEN4_NO_QSA_XMX=1`（预填）、`QWEN4_NO_QSA_XMX_DEC=1`（长文解码）、`QWEN4_NO_Q4K_SOA=1`（`lm_head`）

## 1. 单 Query 低 SLM ESIMD FP16 XMX QSA（`PROD-009`）

### 设计要点（同时规避 `NEG-004` 与 `NEG-008`）
- **映射**：单 Query（`R=1`，零并集膨胀）的 `GQA_GROUP = 8` 个 Q 头天然映射至 Xe-HPG `8×8×16` 原生 FP16 DPAS：
  - `S = Q × K^T` (`[8, 256] × [256, 16]`) -> 每线程 2 条 DPAS；
  - `O += P × V` (`[8, 16] × [16, 256]`) -> 每线程 2 条 DPAS + 精确 FP32 online softmax。
- **硬件预算**：16 ESIMD 线程/WG，**精确 16 KB SLM**（`SLM_BUF0` 8 KB `K->V` 复用，`SLM_BUF1` 8 KB `S->P+alpha` 复用）→ **4 WG/Xe-core = 64/64 HW 线程 100% 满占用**，128-GRF 模式 **0 寄存器溢出**（峰值 ~75 GRF）。
- **独立微基准**（`experiments/hardware/bench_esimd_xmx_qsa.cpp`）：
  - 精度：FP16 Stage 对比 CPU FP32 参考 `max_abs = 1.92e-4`；Paged `K=I8/V=I8` `1.23e-4`；Paged `K=I8/V=V4` `1.15e-4`（全部 PASS）；
  - 吞吐：`5.658 -> 2.971 ms`（**1.90×**，`361.4 GB/s` = A750 实测 GDDR6 Roofline 的 85.5%）。

## 2. `Q4_K` SoA (`lm_head`) 落地与 `Q5_K` SoA / `hc_up` 隔离实测（`PROD-010`）

- **`Q4_K` SoA (`lm_head` 248,320×2,048，零额外显存，100% 逐比特无损)**：
  - 微基准（`experiments/hardware/bench_q5k_q4k_soa.cpp`）：`max_abs_diff = 0.000e+00`，`941.31 -> 743.12 us`（**`303.9 -> 385.0 GB/s`，达 GDDR6 真实上限 91.0%**）；
  - 端到端 Graph 解码：`tail` 从 **`1.638 -> 1.426 ms/步`（`-0.212 ms/步`）**，短文解码由 `81.64 -> 82.32+ tok/s`。
- **同轮隔离排除的两项（遵循零技术债原则不默认启用）**：
  - 未融合 `Q5_K` SoA（拆分 `launch_gdn_qkvz_ba_q8_t2_fast` 为 2 个独立核）：虽微基准省 `0.242 ms`，但 Graph 新增 30 次启动与屏障抵消收益（`hostloop 19.871 -> 19.936 ms`），已设为 opt-in `QWEN4_Q5K_SOA=1`（待后续单核融合 `qkvz+ba` 时再启）；
  - `hc_up` 双 token SLM 权重复用（64 WG 替换 128 WG）：因 `1.65 MB` `w_up` 已被 A750 16 MB L2 自动缓存，减半 WG + SLM 读 `lo` 反慢 `+0.152 ms`（`19.871 -> 20.023 ms`），已干净回退 `src/hcnext.hpp`。
