# A750 Qwen4-35B-A3B 下一轮性能优化交接单
> 2026-12-12 现行版本见 INDEX.yaml 的 PROD-016 至 PROD-018。已完成 4096 分派、服务修复、CPU 预取、PLE 两阶段重叠、预填流水与 QSA 合并扫描。16K 固定输入生成 256 个 token，两轮预填均值 1781.75，解码 72.80 tok/s。128K 配置有 2939 槽。GDN 分块与 KV 暂存试验见 NEG-013/014。以下为历史计划，复测见 results/runs/20261212-a750-exact-ab.json。

> 生成时间：2026-12-11 17:44（供新会话 / 其他 AI 直接续接，无需重读整个代码库）
> 12 月 11 日生产基线：分支 `perf/strata-sycl-opt` @ `c5cba8b`（线上服务 `qwen4-a750.service` 运行中，5/5 质量回归全通过）
> 知识库与防重索引：`experiments/INDEX.yaml`（39 条，0 ERROR；动手前必查，禁止重复 `NEG-001`..`NEG-012`）

---

## 一、当前实测基线（`c5cba8b`，独占 GPU，统一口径）

| 场景 | 精确 Prompt Tok | 预填 (tok/s) | 解码 (tok/s) | MTP 接受率 | Draft (ms) | Verify (ms) | MoE 命中率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 短文 256-tok（热档 `expert-profile.bin`） | 30 | 141.28 | **81.60**（稳态 82.38） | 94.7% | 2.366 | 21.435 | 81.0% |
| `ctx_4k`（精确） | 4,096 | 508.36* | **74.79** | 85.5% | 1.790 | 23.000 | 82.9% |
| `ctx_16k`（精确） | 16,384 | **1,833.83**（超 3060 1,825） | **71.76** | 81.6% | 1.809 | 23.482 | 81.5% |
| `ctx_32k`（精确） | 32,768 | **1,822.84** | **68.72** | 80.3% | 1.838 | 24.387 | 76.6% |
| `ctx_64k`（精确） | 65,536 | **1,826.84**（64K 超 3060） | **68.51** | 83.5% | 1.885 | 24.791 | 76.3% |
| `ctx_125k`（精确） | 128,000 | **1,745.57** | **65.37** | 80.3% | 1.993 | 25.577 | 77.8% |
| `agent_multiturn`（多轮工具调用） | 4,790 | 1,331.91 | **71.67** | 79.6% | 1.782 | 23.183 | 81.3% |
| `replay_16k`（真实 Agent 日志） | 18,199 | **1,747.02** | **75.24** | 91.0% | 1.806 | 23.575 | 79.1% |
| `replay_64k`（真实 Agent 日志） | 70,274 | **1,727.50** | **66.36** | 84.8% | 1.891 | 25.848 | 70.5% |

- 完整数据文件：`experiments/results/runs/20261211-174031-d83fcf3-agent-ctx-all-prod013_015.{json,md}`
- 关键发现：**Pool 3 MoE Hit SoA (`PROD-015`)** 在微基准省 `-1.01 ~ -1.42 ms/step`，但端到端在 75–81% 命中率下被 `h_v_flag` 等待 CPU AVX-512 冷专家吸收；提升常驻 MoE 槽位与命中率 + 削减非重叠主干耗时是解码突破 **80 tok/s（长文）/ 90–100 tok/s（短文）** 的关键。

---

## 二、下一轮高确定性待办清单（按 ROI 排序，设计/微基准均已就绪）

### P0-1. PLE 两阶段零等待 `io_uring` 异步重叠（预计 `-0.40 ~ -0.44 ms/step`，纯宿主侧零 GPU 屏障）
- **详设文档**：`experiments/kernels/2026-12-11-mtp-ple-hc-decode-plan.md`（Section 1）
- **现成 GPU 核**：`src/hc_dec_fast.hpp` 中已写好并通过微基准验证 `hcdec::launch_ple_wait_copy_t2`（`max_abs = 0.0`, `8.99 µs/call`）。
- **核心改动**：
  1. Phase 1：`tokens[0]` 在 `mtp_draft_step` 前已知，而 `g_mtp2` 执行期间（`~1.8–2.3 ms`）CPU 100% 空闲 → 在提交 `g_mtp2` 后立即异步提交 `tokens[0]` 的 16 次 `O_DIRECT io_uring` PLE 读。
  2. Phase 2：`PLE_LAYER = 1`（`d_ple_emb` 直到 Layer 1 才读，Layer 0 GPU 计算约 `450–550 µs`）→ 提交 `tokens[1]` SQEs（~10 µs）后立刻提交 `verify2` 图，CPU 在 Layer 0 期间收割 CQE（~180 µs）并拉起 `h_v_ple_flag`，Layer 1 开头用单 WG `launch_ple_wait_copy_t2` 拷贝至 `d_ple_emb`（0 跨队列屏障，免疫 `NEG-010`）。
- **回退开关**：`QWEN4_NO_PLE_OVERLAP=1`。

### P0-2. GDN 递归状态 (`d_recr_ssm_state` + `d_first_ssm`) 改 `FP16` 存储 + `FP32` 累加（预计 `-0.157 ms/step` + 释放 **`60 MiB` 显存 ≈ +37 个 MoE 槽位**）
- **已验证证据**：`HW-GDN-FP16`（`experiments/hardware/bench_gdn_state_fp16.cpp`）：
  - 32,768 步连续递归零漂移发散（`OutCosSim = 0.999998`, `StRelL2 = 0.00176`, `0 NaN`，超慢衰减 `[0.995–0.9995]` 精度比 BF16 好 8×）。
  - 30 层 3× 流量 `0.856 → 0.698 ms/step`（`1.23×`）。
- **核心改动**：
  - 将 `d_recr_ssm_state` 与 `d_first_ssm` 从 `float` 改为 `sycl::half`（省 60 MiB → Pool 3 自动多出 ~37 个常驻 MoE 槽位，直接降低 CPU 冷专家等待！），更新 `launch_deltanet_conv_recurrent_t2` / `t1` 及预填/检查点读写，所有内部累加保持 FP32。
- **验收**：除 5/5 质量回归外，额外对比 32K 长文解码的 MTP 接受率与 `replay_16k/64k` 文本一致性。
- **回退开关**：`QWEN4_NO_GDN_FP16=1`。

### P0-3. MTP `blk.40` 草稿路径优化（预计 `-0.45 ~ -0.65 ms/step`）
- **详设文档**：`experiments/kernels/2026-12-11-mtp-ple-hc-decode-plan.md`（Section 3）
- **核心改动**：
  1. 将 MTP `blk.40` 的 `eh_proj` + `attn_qkv` + `attn_output`（`31.7 MB Q5_K`）做 `Q5_K` SoA 重排；
  2. 合并 `gpu_backend.cpp:9181–9254` 中重复的 `t=0 / t=1` 单 token 启动（`hc_attn`, `attn_k/v`, `indexer_k`, `qsa_prep_pack_t1`, `kv_fanout_t1`）；
  3. 向量化 `src/gpu_mtp_draft.hpp:551–782` 中的标量 `fma` 与 MTP MoE 访问。

### P1-1. 长上下文 QSA (32K–128K) 进一步优化（针对 64K–128K 掉速）
- **分析来源**：Subagent 3 源码审计：
  1. `launch_qsa_select_blocks_radix<2>`（`src/qsa_sparse_gpu.hpp:412`）：将 `(my_eq, my_take)` 打包进单个 `uint64_t` 做 1 次 `exclusive_scan_over_group`（128K 下减少 4× WG 规约）。
  2. `QsaKvSource` 与 `launch_qsa_host_cache_fill<2>`（`src/qsa_sparse_gpu.hpp` + `src/qsa_dec_i8.hpp`）：将 `b & set_mask` 统一改为 `(b ^ (b >> 8)) & set_mask`，消除代码/日志周期性步长引起的 8-way set-conflict PCIe 回退。
  3. `launch_qsa_indexer_score_t2`（`src/qsa_sparse_gpu.hpp:295`）：`q` 改用打包 `sycl::half2` 寄存器（减半 GRF 压力，提高 64K–128K EU 占用率）。

### P1-2. 修复 4K 预填阈值与 `moe_prefill_gpu` 小批退化
- `ctx_4k`（精确 `4096 tok`）刚好差 1 token 未进 Layer-Major，且 `moe_prefill_gpu.hpp` 内循环新增的 `if (use_soa)` 使 4096 tok 从 `647` 降至 `508 tok/s`（而 `4790 tok` 的 `agent_multiturn` 进 Layer-Major 达 `1,331.91 tok/s`）。
- 改动：将 `use_soa` 模板化消除内循环分支，并评估将 Layer-Major 触发阈值下调至 `>= 2048` 或 `>= 3072` tok（让 4K 预填从 `508` 飙升至 `1,300+ tok/s`）。

### P2. 下一阶段冲 2,000+ tok/s 预填大项
- **`gdn_core` WY 分块 XMX 化**（当前 `1,138.5 ms`，占 16K 预填 ~13%）：`launch_deltanet_recurrent_prefill_raw`（`src/gpu_kernels.hpp:2658`）仍为逐 token 串行循环，改为 `C=64` 分块 WY 表达 + oneMKL/XMX 可再省 **500–700 ms**（推动 16K 预填突破 **2,000+ tok/s**）。
- **Model Packer `.a750pack v1` 正式化**：将运行时 `place_q8_soa` / `place_q5k_soa` / `place_q4k_soa` 与 `pack_expert_bytes_soa_host` 离线化至 `tools/a750_pack.py`，加速启动与冷加载。

---

## 三、已证伪/勿重复清单（摘要，完整见 `experiments/INDEX.yaml`）
- `NEG-004` / `NEG-008`：44.5 KB 高 SLM QSA XMX、SIMT Tile-Union QSA（16 MB L2 已去重）。
- `NEG-009`：`hc_up` 64-WG SLM（`1.65 MB w_up` 已在 L2 命中）；未融合拆分 `Q5_K` SoA（已由 `PROD-011` 单核融合修复）。
- `NEG-010`：SYCL Command Graph `q_side` 双队列分支并行（A750 仅 1 个硬件 CCS，~102 跨队列屏障反慢 `+2.74 ms/step`）。
- `NEG-011`：`IQ4_XS` 1 KB SLM 字节对码本融合进 MoE `gate+up` GEMM K 循环（`M=512` 重复 8× 查表反慢 `0.86×`）。
- `NEG-012`：融合 `SwiGLU→Q8_1 + 原生 W4A8 Q4_K Down + scatter_bf16`（生产 `BF16 DPAS + scatter_bf16` 已达 `28.48 TFLOPS`，W4A8 在线解包+每 `K=32` 延迟修正反慢 `0.79×`）。

---

## 四、新会话标准编译与验收命令（A750 独占 GPU 串行执行）

```bash
# 1. 编译生产版（保留 ThinLTO + Host PGO）
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
cd /mnt/models/linux/llm/qwen4-35b-a3b-intel-arc-a750
cmake --build build/sycl -j6 --target qwen4_engine qwen4_server

# 2. 统一 4K-128K 精确梯度 + 真实 Agent 回放（自动停服务、加 GPU 锁、输出 JSON+MD）
python3 experiments/tools/agent_ctx_bench.py --suite all --tag <your_tag>

# 3. 5 域质量回归 + 自动重启服务
python3 experiments/tools/quality_regression.py --tag <your_tag> --restore-service

# 4. 校验实验索引（必须 0 ERROR）
python3 experiments/tools/validate_index.py
```
