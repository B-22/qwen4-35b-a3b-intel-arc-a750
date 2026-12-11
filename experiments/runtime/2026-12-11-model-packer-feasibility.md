# A750 专用 Model Packer 可行性评估与格式设计方案

- **日期**：2026-12-11（架构修订版）
- **状态**：架构设计与定量评估完成；`src/q45k_soa.hpp` 与 `tools/a750_pack.py` 原型已落地
- **核心参考**：Strata `.strata v1.0`（`tools/squant/strata_format.py`）、FLUTE、Marlin、BitBLAS、llama.cpp `ggml-sycl/fused-gemm-esimd.cpp`

## 1. Strata `.strata v1.0` 离线打包机制拆解

实查 `Niko1221/Strata` 源码 `tools/squant/strata_format.py`，其离线容器包含 6 个 4 KiB 对齐段：
1. **Section 0**：4 KiB 固定头 + 压缩 JSON manifest（图参数、分词器、SHA-256 校验）；
2. **Section 1（GPU Trunk Arena）**：全部常驻稠密权重按顺序连续打包，启动一次 `mmap`/`memcpy` 上卡，零启动期重排；
3. **Section 2（Hot-Engram Seed Cache）**：64 MiB 预热热点 Engram 行缓存 + 排序索引；
4. **Section 3 & 4（Rank-Ordered Expert Directory + 4 KiB-Aligned Expert Body Arena）**：按热门度排序的专家连续体（`gate+up+down` 已预先拼好，消除运行期 3 段零散拷贝）；
5. **Section 5（Golden Self-Check Vectors）**：内置数值自检黄金向量。

## 2. 架构纠偏：NVMe 磁盘双布局 ≠ 31 GiB RAM 同时常驻

初版评估曾误将「盘上保存两套布局（Decode 专用布局 + Prefill 专用布局）」等同于「31 GiB 主机内存同时加载两份权重（39 GB OOM）」。这是需要明确纠正的架构误区：**NVMe 磁盘容量与主机 RAM 常驻集是两套独立约束**。

A750 真实硬件边界：
- **GPU 显存**：8 GB VRAM（常驻稠密 Trunk + KV + MoE Hot Cache）；
- **主机内存**：31 GiB RAM（Decode 常驻专家体占 ~19.57 GB，余量 ~6–10 GB）；
- **NVMe 存储**：`/mnt/models` 空间充裕，顺序读吞吐 3–7 GB/s；
- **总线**：PCIe 4.0 x16（有效 21–22 GB/s）。

### 分层按需加载（On-Demand `mmap` / Tiered Loading）策略
1. **Decode 常驻区（Resident in RAM / VRAM）**：
   - GPU Trunk 稠密层以 Decode 专用 SoA 布局常驻 8 GB VRAM；
   - MoE 专家以紧凑的 CPU/GPU 共享布局（或 Decode 专用布局）常驻 ~19.5 GB 主机 RAM，保障单 token 低延迟路由与 AVX-512 / GPU 混合执行。
2. **Prefill 专用流式区（NVMe-Only Streaming，0 常驻 RAM）**：
   - 若为长文本 Prefill 在盘上额外保存一套面向 GPU XMX / W4A8 DPAS 预重排的专家布局，**绝不常驻 RAM**；
   - 预填时按层通过 `pread` / `io_uring`（或 `mmap` 配合 `madvise(MADV_SEQUENTIAL)` 与层后 `madvise(MADV_DONTNEED)`）顺序流式读入 64–128 MiB 双缓冲 pinned staging buffer，与 GPU 矩阵计算流水线重叠，处理完该层立即回收页缓存；
   - 因此 **NVMe 占用可增加 ~19.5 GB（可选开关），但常驻 RAM 增量严格为 0**，彻底避免 31 GiB OOM。

## 3. 专项布局设计与定量收益评估

### 3.1 量化解码专用布局与联合打包设计
- **`Q4_K` / `Q5_K` Decode SoA 与 Scale/Min 分离**（已在 `src/q45k_soa.hpp` 实现并实测比特无损）：
  - `Q4_K`（144 B/blk）：拆分为 `qs_plane`（按 `q=0..3` 交错重排，单 lane 2× `uint4` 合并读）+ `meta_plane`（`d/dmin + scales[12]` 独立 16B `uint4` 平面）。A750 实测 `lm_head (248320×2048)` 达 **385.0 GB/s**，0 额外显存。
  - `Q5_K`（176 B/blk）：拆分为 `qs_plane`（2× `uint4`）+ `qh_plane`（1× `uint2`）+ `meta_plane`（1× `uint4`），消除 176B 跨缓存行分裂。A750 实测 `attn_qkv_gate (12288×2048)` 达 **271.9 GB/s**；同时提供 `launch_mkl_unpack_q5k_soa_bf16` 直接解包为行主序 BF16 供 `oneMKL` 预填复用，无需保留双份 `Q5_K` 显存。
- **`IQ4_XS` 专家解码专用布局与 Scale 分离**：
  - 将 136 B/blk 的 4-bit 码字体（128 B）与块头（`d + scales_h + scales_l`，8 B）分离为对齐平面，减少解码核函数中的非对齐标量读取与寄存器争用；在紧凑共享模式下保持 4 KiB 专家边界对齐，兼顾 CPU AVX-512 与 GPU 访存。
- **Gate / Up 联合打包（Joint Gate/Up Packing）**：
  - 每个专家的 `ffn_gate_exps`（557,056 B）与 `ffn_up_exps`（557,056 B）共享同一输入向量 `x[2048]` 且维度完全一致（`512×2048`、`IQ4_XS`）。
  - 离线按专家打包为 `[gate | up | down]` 4 KiB 对齐连续体（单专家 1,703,936 B = 1.625 MiB），其中 `[gate | up]` 紧邻排布（可选行对交错），使运行期 PCIe DMA 从 3 次零散拷贝缩减为 1 次连续拷贝，并为融合 `SwiGLU(gate(x), up(x))` 核函数复用 `x` 寄存器创造条件。
- **紧凑型 CPU/GPU 共享专家布局（默认）vs 盘上双布局（可选）**：
  - 默认 `.a750pack` 采用「单份紧凑共享专家体」（RAM 19.5 GB、磁盘增量 0），已能消除全部 3 段拼包开销；
  - 对吞吐极致敏感的长上下文预填场景，可启用可选的 `Sec 4: PrefillStream` 盘上流式段（NVMe +19.5 GB、常驻 RAM +0），预填读流式段、解码读常驻段，互不挤占内存。

### 3.2 定量收益与代价对照表

| 离线预处理项 | 当前运行时开销 / 现状 | 离线打包后的真实收益 | 常驻 RAM / VRAM / NVMe 代价 | 推荐度 |
|---|---|---|---|---|
| **1. 稠密层 SoA 预重排**（`Q8_0` 50 张量 + `Q5_K` 30 层 `attn_qkv_gate` + `Q4_K lm_head` + MTP `Q4_K`） | 启动期在线重排约 `0.4–0.6 s`；`Q5_K` 原 AoS 带宽受限 | 零启动期重排；实测 `Q4_K SoA 385.0 GB/s`、`Q5_K SoA 271.9 GB/s`；预填通过 `launch_mkl_unpack_q5k_soa_bf16` 直接复用 | VRAM **0 增量**（`Q8_0` 还省 29 MB），RAM 0，NVMe 持平 | **S（已实现原型）** |
| **2. MoE 专家 `[gate\|up\|down]` 4 KiB 连续体 + Gate/Up 联合打包** | 运行期 `pack_expert_bytes` 每次 3 线程从 3 个分散 tensor 拼 1.625 MiB 到 pinned buffer | 消除预填与缓存未命中时的 CPU 拼包拷贝；单次连续 `memcpy` / `O_DIRECT` 顺序读；支持融合 Gate/Up 访存 | RAM **0 增量**（替代原 3 个分散 tensor），NVMe 持平（~19.5 GB） | **A（高性价比）** |
| **3. 专家 `IQ4_XS` / `Q4_K` 盘上双布局（Decode 常驻 + Prefill 专用流式段）** | 预填 `unpack_gu + unpack_dn` 占 `240 ms`（2.5%）；若强行两份常驻 RAM 会 39 GB OOM | 盘上分置后，Prefill 按层 `io_uring`/`mmap+MADV_DONTNEED` 流式读取 W4A8/DPAS 布局，省 ~150 ms 且支持原生 DPAS 提速 | 常驻 RAM **0 增量**（仅 64–128 MiB 临时双缓冲），NVMe **+19.5 GB（可选）** | **B（按需开启）** |
| **4. 预填专用 BF16 全量权重副本** | 预填按层在 GPU 端动态解包 64 MB 仅占 ~2.5% | 负收益：即使仅存盘流式读，BF16 体积膨胀 4×（~78 GB）导致 NVMe 与 PCIe 传输反慢 4× | NVMe +78 GB，PCIe 带宽倒退 | **拒绝** |
| **5. 40.96 GB BF16 PLE 热点行前置段** | 当前 `io_uring` QD=512 + 64 MiB 进程内缓存，冷启初期存在缓存预热抖动 | 启动即预热前 64 MiB 高频行，冷启首轮解码 PLE 命中率即达稳态 | 常驻 RAM **0 增量**，NVMe +64 MiB | **B（锦上添花）** |

## 4. `.a750pack v1` 容器规范与分阶段落地

### 容器结构（4 KiB 对齐，保留标准 GGUF 自动回退）

```
tools/a750_pack.py (GGUF[单文件/多分片] -> .a750pack)
├── [Sec 0: Header 4 KiB]  Magic "A750PK\0\1", version=1, flags, section table + SHA-256
├── [Sec 1: Manifest]      4 KiB 对齐 JSON: model_dims, quant_layout_ids, tensor_index,
│                          expert_layout, ple_external_path, sha256_manifest
├── [Sec 2: Dense Trunk]   连续 GPU Trunk SoA Arena（离线完成 Q8_0 SoA + Q5_K SoA +
│                          Q4_K lm_head SoA + MTP Q4_K，启动一次 mmap/memcpy 上卡）
├── [Sec 3: Experts]       40×256 专家按 [layer][expert] 连续打包（每专家 [gate|up|down]
│                          4 KiB 对齐，默认紧凑 CPU/GPU 共享布局，预留 layout_id 字段）
├── [Sec 4: Hot-PLE Seed]  可选 64 MiB 高频 PLE 行预热段（外挂 40.96 GB BF16 表路径记在 manifest）
└── [Sec 5: PrefillStream] 可选 NVMe-Only 预填专用流式专家段（按层流式 pread/mmap+MADV_DONTNEED，
                           常驻 RAM 增量 = 0）
```

### 实施路线
1. **第一阶段（当前）**：
   - 落地 `src/q45k_soa.hpp`（`Q4_K` / `Q5_K` SoA 重排、`NT=1/NT=2` GEMV、以及 `Q5_K` SoA 直解 BF16 供 `oneMKL` 预填）；
   - 落地 `tools/a750_pack.py` 原型，支持解析单文件及多分片 GGUF、`--inspect` 盘点、`--pack --dry-run` 精确字节预算规划与 SHA-256 校验。
2. **第二阶段（后续集成）**：
   - 在 `src/gguf_loader.cpp` / `src/gpu_backend.cpp` 中接入 `.a750pack v1` 读取路径（保留标准 GGUF 回退），并通过 `quality_regression.py` 黄金向量验收；
   - 视长文本预填实测收益，按需启用 `Sec 5: PrefillStream`（NVMe 流式预填段）与 `IQ4_XS` 专家级 scale 分离布局。
