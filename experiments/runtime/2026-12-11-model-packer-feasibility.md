# A750 专用 Model Packer 可行性评估与格式设计方案

- **日期**：2026-12-11
- **状态**：架构设计与定量评估完成（待立项实施）
- **核心参考**：Strata `.strata v1.0`（`tools/squant/strata_format.py`）、FLUTE、Marlin、BitBLAS、llama.cpp `ggml-sycl/fused-gemm-esimd.cpp`

## 1. Strata `.strata v1.0` 离线打包机制拆解

实查 `Niko1221/Strata` 源码 `tools/squant/strata_format.py`，其离线容器包含 6 个 4 KiB 对齐段：
1. **Section 0**：4 KiB 固定头 + ZSTD 压缩 JSON manifest（图参数、分词器、SHA-256 校验）；
2. **Section 1（GPU Trunk Arena）**：全部常驻稠密权重按顺序连续打包，启动一次 `mmap`/`memcpy` 上卡，零启动期重排；
3. **Section 2（Hot-Engram Seed Cache）**：64 MiB 预热热点 Engram 行缓存 + 排序索引；
4. **Section 3 & 4（Rank-Ordered Expert Directory + 4 KiB-Aligned Expert Body Arena）**：按热门度排序的专家连续体（`gate+up+down` 已预先拼好，消除运行期 3 段零散拷贝）；
5. **Section 5（Golden Self-Check Vectors）**：内置数值自检黄金向量。

## 2. 结合 A750 硬件约束的定量收益与代价评估

A750 关键约束：**8 GB 显存、31 GiB 主机内存（其中 19.57 GB 被 Shard 1 占用，余量 ~6–10 GB）、`/mnt/models` 磁盘空间充裕、PCIe 4.0 x16（21–22 GB/s）**。

| 离线预处理项 | 当前运行时开销 / 现状 | 离线打包后的真实收益 | 内存 / 磁盘代价 | 推荐度 |
|---|---|---|---|---|
| **1. 稠密层 SoA 预重排**（`Q8_0` 50 张量 + 新增 `Q5_K` 30 层 `attn_qkv_gate` + `Q4_K lm_head`） | 启动期在线重排约 `0.4–0.6 s`；`Q5_K` 尚未 SoA（当前 292.5 GB/s vs 422.9 GB/s Roofline） | 零启动期重排；`Q5_K` SoA 预计缩短解码 `verify2` **0.4–0.6 ms/步（+2–2.5%）** | **0 额外内存**（替代原张量），磁盘 `0` 膨胀 | **S（最优先）** |
| **2. MoE 专家连续体打包（`[gate\|up\|down]` 4 KiB 对齐）** | 运行期 `pack_expert_bytes` 每次用 3 线程从 3 个分散 tensor 拼 1.62 MB 到 pinned buffer | 消除预填流式打包 CPU 拷贝；支持单次 `memcpy` / `O_DIRECT` 顺序读；若配合热度排序可提升 OS 页缓存命中 | **0 额外内存**（替代原 3 个分散 tensor），磁盘持平（~19.5 GB） | **A（高性价比）** |
| **3. 专家 `IQ4_XS` / `Q4_K` 离线重排为 DPAS / FLUTE 硬件友好布局** | 预填 `unpack_gu + unpack_dn` 占 `240 ms`（仅 2.5%）；解码走 CPU/GPU 双路径 | 若仅针对 GPU 预填重排，可省 ~150 ms 并支持 `Q4_K` 原生 W4A8 DPAS（微基准 +20%）；**但 CPU AVX-512 解码与 GPU 共享同一份 RAM 专家体**，双份布局会令 RAM 从 19.5 GB 翻倍至 **39 GB > 31 GiB OOM！** | 若单份通用布局（GPU/CPU 共用）：0 额外 RAM；若双份独立布局：**31 GiB RAM 放不下（不可行）** | **B（必须单份共用布局）** |
| **4. 预填专用 BF16 权重副本** | 预填按层动态解包 64 MB 仅占 ~2.5% 总耗时 | 几乎无净收益（PCIe 传 BF16 反而比传 4-bit 慢 4×） | RAM 暴涨 4×（~78 GB），**严重不可行** | **拒绝** |
| **5. 40.96 GB BF16 PLE 热点行前置段** | 当前 `io_uring` QD=512 + 64 MiB 进程内缓存，16K 预填 `769 ms`（8%），解码 `0.457 ms/步` | 启动即预热前 64 MiB 高频行，冷启首轮解码 PLE 命中率即达稳态 | 磁盘 +64 MiB，RAM 0 增量 | **B（锦上添花）** |

## 3. 结论与推荐的分阶段 `.a750pack` 格式规范

**结论：可行且值得做，但必须坚持「单份共享 RAM 权重体」红线，严禁为预填/解码保存双份专家拷贝。**

### 推荐容器结构（`A750PACK v1`，4 KiB 对齐，兼容保留标准 GGUF 加载路径）

```
tools/a750_pack.py (GGUF -> .a750pack)
├── [Header 4 KiB]   Magic "A750PK\0\1", version, flags, section table + SHA-256
├── [Manifest]       JSON: model_dims, quant_layout_ids, tokenizer, golden_logits_hash
├── [Sec 1: Dense]   连续 GPU Trunk Arena（已离线完成 Q8_0 SoA + Q5_K SoA + Q4_K lm_head + MTP Q4_K）
├── [Sec 2: Experts] 40×256 专家按 [layer][expert] 连续打包（每专家 [gate|up|down] 4 KiB 对齐；
│                    默认保留 CPU/GPU 通用 4-bit 布局，预留 layout_id 字段供后续 W4A8/FLUTE 升级）
└── [Sec 3: PLEHot]  可选 64 MiB 高频 PLE 行预热段（外挂 40.96 GB BF16 表路径记录在 manifest）
```

### 实施优先级
1. **第一阶段**：先把运行时收益最大的 **Tile-Union QSA 预填**（本轮正在验收）与 **`Q5_K` SoA 解码重排** 落地验证；
2. **第二阶段**：基于验证后的最终布局编写 `tools/a750_pack.py`，将 `Q8_0/Q5_K SoA + Q4_K lm_head + 连续专家体` 固化为离线打包工具，引擎保留 GGUF 自动回退与黄金向量自检（`quality_regression.py`）。
