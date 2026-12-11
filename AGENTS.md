# Qwen4-35B-A3B Arc A750 专用推理引擎 — Agent 研发与实验管理规范

> 适用范围：`/mnt/models/linux/llm/qwen4-35b-a3b-intel-arc-a750` 仓库内所有性能研发、算子实验、编译优化与回归测试。
> 生产分支：`perf/strata-sycl-opt`（当前稳定基线 `9ea9cba`，回滚标签 `backup/pre-strata-opt-2026-12-11` → `af9a786`）。
> 进行中实验分支：`exp/mkl-bf16-prefill`（`d7656cf`，Phase A 已实测 +19.1% / 1,523 tok/s，Phase B 待编译验收）；已归档分支：`exp/dflash2-b8`（`0658fb9`）。

## 1. 强制防重复研发流程（开工前必做）

任何新优化或假设在写代码前，**必须按顺序完成以下 3 步**：

1. **检索历史实验与上游源码参考库**：先读 `experiments/INDEX.yaml`、`experiments/results/baselines.yaml` 与 `references/INDEX.yaml`（优先复用成熟开源实现，而非从零造轮子），可用 `python3 experiments/tools/validate_index.py --check "<关键词>"` 快速检重，确认目标方向是否已有 `HW-*`、`PROD-*`、`WIP-*`、`EXP-*` 或 `NEG-*` 记录。
2. **核查新增技术变量**：
   - 若命中 `NEG-*`（已证伪/回退），**除非明确满足其 `retest_condition` 或引入了全新的硬件/算法/编译器变量**，否则禁止重复实现。
   - 若命中 `HW-*`（已验证硬件能力，如 `W4A8`/`W4A4` DPAS、Level Zero VMM、GDDR6 422.9 GB/s），直接复用结论，不要重复写探针验证硬件是否支持。
3. **先微基准、后集成**：涉及新指令（W4A8/ESIMD/nGEN）、新布局或新库调用时，先在 `experiments/hardware/` 下用独立微基准测清纯算力/带宽/寄存器溢出，再决定是否接入 `src/`。

## 2. 四级证据口径（严禁跨级外推）

所有实验记录与汇报必须显式标注证据层级（见 `experiments/README.md`）：
- `hardware_capability`：仅证明硬件/驱动/API 支持。
- `microbenchmark`：孤立算子或寄存器级吞吐。
- `kernel_ab`：接入引擎后的同条件开关 A/B（含 logits/token 精度校验）。
- `end_to_end`：16K/82K/100K 长文或真实 Agent HTTP 多轮验收。

## 3. A750 压测卫生与安全边界（极易踩坑）

- **独占 GPU 铁律**：运行 CLI 压测或微基准前，**必须先停止在线服务**（`systemctl --user stop qwen4-a750.service`），并用 `ps aux | grep qwen4_server` 确认退出；否则后台服务会占住 7.5 GB 显存导致 5–17 s 显存换页失真。
- **收尾必恢复**：任务结束前**必须重启** `qwen4-a750.service`，并实测 `GET /health` 与 `/v1/chat/completions` 确认在线正常。
- **质量与功能红线**：不得降低 `UD-IQ4_XS` 精度或降级 40.96 GB 无损 BF16 `O_DIRECT` PLE；保留多模态 ViT 0 MB 常驻显存与 128K 上下文；保留 `xe` 驱动 `ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED` 补丁。
- **可回退开关**：所有合入生产分支的优化必须提供环境变量回退开关（`QWEN4_NO_*=1`），并在同一二进制上做开/关同口径 A/B 对比。

## 4. 实验结束后的强制归档

无论实验成功、暂存（WIP）还是证伪回退，结束前必须：
1. 在 `experiments/INDEX.yaml` 登记或更新条目（含 `id`、`evidence_level`、`status`、`commit_or_branch`、`metrics`、`root_cause`、`retest_condition`）。
2. 将有复用价值的独立微基准源码归档至 `experiments/hardware/`（不要留在 `/tmp`），并清理 `/tmp` 临时测试日志与提示词文件。
3. 若更新了生产性能基线，同步更新 `experiments/results/baselines.yaml`（并在 `duola` 侧同步 `/root/docs/current/A750本地模型服务.md`）。

## 5. 目录约定

- `src/`：正式生产代码（含 `gpu_backend.cpp`、`dense_prefill_xmx.hpp`、`moe_prefill_gpu.hpp`、`qsa_sparse_gpu.hpp`、`gemv_t2.hpp` 等）
- `tests/`：单元、算子与服务回归测试（`test_gpu_kernels.cpp`、`test_moe_bridge.cpp`、`test_quant.cpp`、`test_server.py`）
- `tools/`：端到端基准与精度比对脚本（`bench_agent_decode.py`、`compare_logits.py`）
- `experiments/`：结构化实验知识库（`INDEX.yaml`、`hardware/`、`kernels/`、`compiler/`、`runtime/`、`results/`）
