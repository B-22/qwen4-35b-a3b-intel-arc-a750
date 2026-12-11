# 预解包 + oneMKL BF16/FP16 预填加速实验（分支 `exp/mkl-bf16-prefill`）

> 分支：`exp/mkl-bf16-prefill`（提交 `d7656cf`），尚未合并入 `perf/strata-sycl-opt`。
> 回退开关：`QWEN4_NO_MKL_DENSE=1`、`QWEN4_NO_MKL_MOE=1`。

## Phase A：稠密预填预解包 + oneMKL BF16/FP16（已完成 A/B 验证）

独占 GPU 16,132 token 非重复 C++ 代码预填实测（`--n-batch 24576 --profile --mtp`）：

| 模块 | `9ea9cba` 基线 (ms) | Phase A (ms) | 加速 / 节省 |
|---|---:|---:|---:|
| `gdn_proj` | 1,771.9 | **841.2** | **2.11× (-930.7 ms)** |
| `hc` | 1,945.4 | **1,473.9** | **1.32× (-471.5 ms)** |
| `qsa_proj` | 502.6 | **345.7** | **1.45× (-156.9 ms)** |
| `moe_r_sh` | 432.0 | **351.6** | **1.23× (-80.4 ms)** |
| `PROFILE SUM` | 11,814.1 (`1,365.5 tok/s`) | **10,225.4 (`1,577.6 tok/s`)** | **-1,588.7 ms (+15.5%)** |
| **端到端 Wall** | **12.616 s (`1,278.65 tok/s`)** | **10.590 s (`1,523.36 tok/s`)** | **-2.026 s (+19.1%)** |

注：最新 `d7656cf` 已将 Phase A 临时缓冲（48+64=112 MiB）复用到 `d_tok_exp`（128 MiB）内，零额外 Pool 3 槽位借用。

## Phase B：整层预解包 + oneMKL BF16→FP32 Variable-M `gemm_batch` MoE 预填（已编码，待编译验收）

- 机制：每批处理至多 `32` 个完整专家（覆盖全部 `n_tokens`），将 `IQ4_XS` `gate+up` 与 `Q4_K` `down` 一次性解包至 BF16，调用 `oneapi::mkl::blas::column_major::gemm_batch`（`bfloat16 × bfloat16 -> float`）执行变长 `M_e` 批矩阵乘，采用**非原子 BF16 `d_tok_exp_super` 散射 + 融合加权归约**（彻底避开 `NEG-005` 的 L3 原子加瓶颈）。
- 下一步：在 `exp/mkl-bf16-prefill` 上编译运行 16K/82K 精度与速度 A/B，核实是否突破 `1,800 tok/s`。
