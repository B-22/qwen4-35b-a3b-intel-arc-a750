# Tile-Union QSA 稀疏预填注意力实验与根因分析（`NEG-008`）

- **日期**：2026-12-11
- **分支 / 归档代码**：`experiments/kernels/qsa_union_gpu_archived.hpp`
- **证据层级**：`kernel_ab` -> `end_to_end`
- **参考来源**：`vllm-project/vllm#55394`、`flashinfer` `sparse_prefill_sm12x.py`、`vllm-xpu-kernels` `csrc/hisparse.cpp`

## 1. 真实 16.1K 非重复 C++ 代码相邻 Query 重合率实测

在 A750 上直接对 `d_pf_sel_blocks`（每 token `IDX_TOP_BLOCKS = 512` 块，每块 `IDX_KPOOL = 4` tokens，稀疏区 `start_pos >= 2052`）统计全 10 层 QSA 实测值：

| 合并 Query 数 `R` | 平均并集块数 `U` | 并集膨胀率 (`U / 512`) | 理论逻辑 KV 读缩减 (`R*512 / U`) |
|---:|---:|---:|---:|
| 相邻对 (`t, t+1`) | — | **Jaccard = `60.26%`**（非 87–94%） | — |
| `R = 2` | `647.3` | **`1.264×`** | `1.58×` |
| `R = 4` | `808.8` | **`1.580×`** | `2.53×` |
| `R = 8` | `997.3` | **`1.948×`** | `4.11×` |
| `R = 16` | `1,207.0` | **`2.357×`** | `6.79×` |

> 口径澄清：Qwen4-35B-A3B 每个稀疏 Query 选中 `512` 块 × `4` token/块 = `2,048` token（非 32 块）。

## 2. 同口径 A/B 端到端实测（独占 GPU CLI，0 寄存器溢出，8 KB SLM）

实现 GPU 端 SLM 开放寻址哈希并集构建（`launch_qsa_union_build<R>`）+ 8 KB SLM 共享 KV 加载核（`launch_qsa_attn_union_v1<R, 8>`，每 subgroup 负责 1 个 `(q_local, gqa_head)`，按 `uint8_t` bitmask 整 subgroup 跳过未选中块，零 SIMD 分歧，100% 精确因果尾与原始注意力范围）：

| 方案 | 16.1K C++ 预填 | `qsa_cpu` (10L) | 15.1K 大海捞针 | 召回率 |
|---|---:|---:|---:|---|
| **`v3_stock`（基线）** | **`1,635.06 tok/s`** (`9.868 s`) | **`2,511.3 ms`** | **`1,616.39 tok/s`** (`2,330.3 ms`) | 100% (`ALPHA-7749-ZETA`) |
| `union_R2` (`WG=256`) | `1,569.30 tok/s` (`10.282 s`) | `2,919.6 ms` (`+408 ms`) | `1,553.12 tok/s` (`2,695.8 ms`) | 100% (`ALPHA-7749-ZETA.`) |
| `union_R4` (`WG=512`) | `1,544.43 tok/s` (`10.447 s`) | `3,073.3 ms` (`+562 ms`) | `1,531.80 tok/s` (`2,832.3 ms`) | 100% (`ALPHA-7749-ZETA`) |

## 3. 根因结论与重测条件

1. **为什么减少 1.58× / 2.53× 逻辑 KV 读取反而变慢 16% / 22%？**
   - A750 拥有 **16 MB L2 缓存**，`v3_stock` 一次并发启动 256 个相邻 token，硬件 L2 已自动去重了大部分共享 KV 块；
   - 在真实非重复代码上 `adj_jaccard = 60.3%`（显著低于 vLLM #55394 8K 样本的 87–94%），导致 `R=2/4` 并集膨胀至 **`1.264× / 1.580×`**；
   - 在 **FP32 SIMT** 内核下，合并 Query **无法提高单线程算力**，反而让每 WG 多执行 `1.264× / 1.580×` 次 `group_barrier()`，且未选中某块的 subgroup 在 barrier 处空转等待，退化幅度（`+16% / +22%`）几乎正比于并集膨胀率。
   - 这与 vLLM #55394 自身结论一致：GB10 上 `R=2` 仅因 **Tensor Core MMA (`M=32` vs `M=16`)** 算力翻倍才获益，而 `R=4` 在长文并集膨胀至 `1.4×` 时同样负收益。
2. **明确的重测条件（`retest_condition`）**：
   - 仅当结合 **XMX DPAS 矩阵核**（例如 `R=2` 将 `M = GQA_GROUP × R = 16` 喂入 ESIMD BF16/FP16 DPAS，且 SLM ≤ 16 KB 保持 ≥4 WG/Xe-core 占用率）时，Tile-Union 才能将算力从 FP32 SIMT 切换至 XMX 并抵消 `1.264×` 并集膨胀。纯 FP32 SIMT 路径不再重复尝试 Tile-Union。

## 4. `qsa_cpu` 五阶段精确拆解（`QWEN4_QSA_PROF=1`，16.1K C++，全 10 层 QSA）

| 子阶段 | 10 层累计耗时 (ms) | 占比 | 结论 |
|---|---:|---:|---|
| `indexer` (`launch_qsa_indexer_score_xmx`) | `102.6 ms` | `4.2%` | 已高度优化 |
| `radix` (`launch_qsa_select_blocks_radix`) | `75.9 ms` | `3.1%` | 占比极低 |
| `hcache` (`launch_qsa_host_cache_fill_pf`) | `10.4 ms` | `0.4%` | 几乎零开销 |
| **`attn_v3` (`launch_qsa_attn_sel_v3`)** | **`2,172.0 ms`** | **`88.9%`** | **绝对主瓶颈**（`~500 GFLOPs` 跑在 `230 GFLOPS` FP32 SIMT） |
| `merge` (`launch_qsa_attn_merge_v2`) | `87.4 ms` | `3.6%` | 占比很低 |

**下一轮破局方向**：`attn_v3` 独占 `88.9%`（`2.17 s`），单 query `GQA_GROUP = 8` 天然匹配 ESIMD `8×8×16` FP16/BF16 XMX DPAS；设计 **8–16 KB 低 SLM、0 溢出的 ESIMD XMX QSA 预填核**（直接消除 `halves()` 标量解包与每块 32 次 `reduce_over_group` 洗牌），有望将 `attn_v3` 压至 `< 1.0 s` 并一举突破 **1,800–1,900+ tok/s**。
