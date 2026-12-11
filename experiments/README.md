# A750 Qwen4-35B-A3B 实验知识库 (`experiments/`)

本目录是 `qwen4-35b-a3b-intel-arc-a750` 仓库的结构化研发实验知识库，旨在让人类开发者与多轮 AI Agent 无需翻阅分散日志或重复踩坑，即可快速检索历史实测事实、已证伪路径与剩余优化空间。

## 目录结构

- `INDEX.yaml`：**唯一结构化实验总索引**（所有新实验必须先查后做、做完必登）
- `../references/INDEX.yaml`：**上游开源源码参考索引**（vLLM / FlashInfer / llama.cpp SYCL / Strata / oneDNN / FLUTE / Marlin / KTransformers / FLA 等）
- `hardware/`：硬件物理能力与独立微基准（源码 + 实测报告）
- `kernels/`：算子级 A/B 实测、已证伪/回退算子台账、WIP 算子分支记录
- `compiler/`：工具链（SYCL / IGC / LTO / PGO / BOLT / nGEN）现状与编译优化实验
- `runtime/`：显存池化、调度、PLE I/O、KV 策略、Level Zero/xe 驱动实验
- `results/baselines.yaml`：统一口径的标准性能基线（独占 GPU CLI 与在线 HTTP）

## 四级证据口径（严禁混用或跨级外推）

1. `hardware_capability`：仅证明硬件/驱动/API 是否支持某能力（如 `zeVirtualMemReserve` 返回成功、DG2 原生支持 `W4A8 DPAS`），**不代表端到端提速**。
2. `microbenchmark`：孤立算子或纯寄存器指令基准（如 `oneMKL BF16 GEMM 61.7 TFLOPS`、`W4A8 +20% vs W8A8`），用于定位理论上限与排除瓶颈假说。
3. `kernel_ab`：接入真实引擎后的同条件开关 A/B（如 `QWEN4_NO_MKL_DENSE=1`），含数值/logits 精度校验。
4. `end_to_end`：完整长文（16K/82K/100K）或真实 Agent HTTP 多轮验收（含 TTFT、预填、解码、MTP 接受率、RSS、召回率）。

## 历史外部归档引用（只读追溯，不再新增内容）

- 早期 llama.cpp SYCL 实验：`/mnt/models/linux/llm/qwen4-opt/RESULTS.md`（2026-12-05，已由本专用引擎替代）
- 主机运维与在线服务主文档（在 `duola` 主机）：`/root/docs/current/A750本地模型服务.md`
