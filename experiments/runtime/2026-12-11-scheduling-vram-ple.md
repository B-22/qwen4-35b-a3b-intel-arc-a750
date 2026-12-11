# 运行时调度、显存池化与 PLE I/O 演进摘要

## 现役生产配置（`perf/strata-sycl-opt` @ `9ea9cba`）

- **显存架构（7,588 MB）**：Pool 1 稠密权重 1,953 MB + Pool 2 状态 951 MB + Pool 3 动态 MoE 缓存 4,684 MB（**2,931 常驻槽位**，启用 1 页弹性 KV 后 2,883 槽）。
- **预填调度**：`--n-batch 24576`，`n_tokens > 4096` 自动走双缓冲整层 Layer-Major Super-Chunk（`SUB_CHUNK=4096`，2×256 槽位由 `q_dma` BCS 后台预取，PCIe MoE 等待降至 `<1%` / 24–82 ms，CPU MoE 降至 0）。
- **PLE 无损 BF16 直读**：40.96 GB 公共表 + `O_DIRECT` + `io_uring` QD=512 + 4K 页合并（177.1 kIOPS，18K `emb_ple` 仅 767–930 ms，解码 `VERIFY-PRE: ple` 0.26–0.46 ms/步）+ 64 MiB 进程内热点行缓存。
- **KV 缓存**：`QWEN4_KV_V4=1`（K8V4，32.5 MiB/4K 页）+ `QWEN4_KV_GROW_MAX_PAGES=4` + `QWEN4_QSA_HCACHE_BLOCKS=2048` + `reset_device_state()` 自动归还借页。
- **MTP 解码**：Dec 7 官方 MTP 头 + `QWEN4_MTP_PRELOAD=1`（`Q4_K` 压缩）+ 认证无损阈值采样 + 自适应 MTP 启停（盈亏平衡点 `a > 36%`）。独占 GPU 256-tok 稳态实测 **`81.37 tok/s`**（`draft 1.76 ms + verify 22.06 ms`）。
