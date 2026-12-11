# ESIMD BF16 分组矩阵 MoE 预填加速（`PROD-007`）

- **日期**：2026-12-11
- **分支 / 提交**：`perf/strata-sycl-opt`
- **证据层级**：`microbenchmark` -> `kernel_ab` -> `end_to_end`
- **实现文件**：`src/moe_esimd_bf16.hpp`、`src/gpu_backend.cpp`
- **回退开关**：`QWEN4_NO_ESIMD_MOE=1`

## 动机与架构设计

Phase A（`PROD-006`，`oneMKL BF16/FP16` 稠密预填）将 16K 预填从 `1,278` 推至 `1,523 tok/s`，但 `moe_cached`（`2,652.6 ms`）仍是第一大计算瓶颈。此前尝试：
- `NEG-005`（跨 sub-chunk 统一分桶 + 全局 FP32 `atomic_ref`）：因 2.64 亿次 L3 原子加反慢 `+284 ms`。
- `EXP-002`（`oneMKL gemm_batch`）：因内部调用 `sycl::malloc_device` 在 7.58 GB 显存下 OOM；退回每层 512 次独立 `gemm` 仅省 405 ms 且因 HC 注入漏乘 `2*sigmoid` 导致输出异常。

本方案设计**单次启动、零溢出、SLM 共享的 ESIMD BF16->FP32 分组矩阵核（Grouped GEMM）**：
1. **Pool 3 非均匀分块（`23% / 23% / 54%`）**：将尾部 `d_moe_chunks[2]` 扩大至 ~2.5 GiB 连续显存，容纳 `d_res_super`、`d_tokexp_super`（`n_tokens × 8 × 2048` BF16，非原子）及复用于 `p_union` 的批处理工作区。
2. **两阶段 Layer-Major 统一 MoE**：
   - Phase 1（按 `SUB_CHUNK=4096`）：保存 `d_hc_bf16_super` / `d_hc_inj_super`，运行 Router + Shared Expert（`oneMKL BF16`）并直接累加至 `d_res_super`。
   - Phase 2（跨全部 `n_tokens` 统一分桶）：CPU 一次性打包整层所有 `BEXP=16` / `MAX_PAIRS=12288` 批次并单次 H2D 拷贝，零主机同步地连续提交：
     `gather` -> `unpack_gu (IQ4_XS -> VNNI-2 BF16, nl=row&7 合并写)` -> `ESIMD 64×64 Grouped GEMM (gate+up, 8 KB SLM, 0 spill)` -> `SwiGLU BF16` -> `unpack_down (Q4_K -> VNNI-2 BF16)` -> `ESIMD 64×64 Grouped GEMM + 融合 BF16 scatter epilogue` -> `launch_moe_reduce_hc_add_bf16_esimd`（含 `2.0f * sigmoid(inj[s])`）。

## 微基准与数值校验

- **VNNI-2 布局与 DPAS 精度校验**（`experiments/hardware/verify_esimd_bf16_vnni.cpp`）：对比 CPU FP32 参考 `max_abs_diff = 2.4e-7`。
- **独立微基准**（`experiments/hardware/bench_esimd_slm_grouped.cpp`）：16 ESIMD 线程（4×4）、8 KB SLM、128-GRF 0 溢出，`MoE gate+up` 达 **28.70 TFLOPS**（40L 等效 `766.1 ms`），`MoE down` 达 **25.85 TFLOPS**（40L 等效 `425.4 ms`）；`128×64` 256-GRF 模式因 XVE 线程占用减半反降至 `19.47 TFLOPS`。

## 端到端实测收益（独占 GPU CLI）

| 测试项 | Phase A (`f3f9539`) | Phase B (ESIMD MoE) | 变化 |
|---|---:|---:|---:|
| 15.1K 大海捞针 (`15k_needle`) | `1,516.9 tok/s` (`9.949 s`) | **`1,610.45 tok/s`** (`9.371 s`) | **+6.2% (-578 ms)**，100% 召回 `ALPHA-7749-ZETA` |
| 16.1K 非重复 C++ 代码 (`16k_cpp`) | `1,523.36 tok/s` (`10.59 s`) | **`1,641.49 tok/s`** (`9.830 s`) | **+7.8% (-760 ms)**，`profile_tok_s = 1,688.86` |
| `moe_cached` 40 层总耗时 (`16k_cpp`) | `2,652.6 ms` | **`2,081.0 ms`** | **-571.6 ms (-21.5%)** |
| 5 域质量回归 (`quality_regression.py`) | — | **5/5 ALL PASS** | 数学 / 严格 JSON / 中文 / C++ / 15K 捞针全通过 |

## 关键演进记录（阶段拆解）

- 初始非合并解包写：`moe_cached = 2,506.9 ms`；
- 将 `nl = row & 7` 置为最内维实现 32B 合并写：`2,506.9 -> 2,216.5 ms`（`-290.4 ms`）；
- `QWEN4_ESIMD_PROF=1` 40L 细粒度剖析：`gather=99.5 / unpack_gu=148.8 / gemm_gu=995.3 / swiglu=74.0 / unpack_dn=91.4 / gemm_dn=528.5 / scatter=162.9 / reduce=144.7 ms`；
- 将 `scatter_bf16` 融合进 `gemm_dn` epilogue（消除 61 GB `down_f32` 写回并省 48 MiB 显存）：`2,216.5 -> 1,982.4 ms`（`-234.1 ms`）。
