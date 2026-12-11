# 已证伪 / 回退算子与算法实验台账

> 原则：**无新增技术变量或新假设前，禁止重复实施下表已证伪方案**；若满足对应“重测条件”，须先做独立微基准再集成。

| ID | 方案 | 实测退化 | 根本原因 | 重测条件 |
|---|---|---|---|---|
| `NEG-001` | `verify3` (4-gram) / `verify4` (`NT=4, K=3`) | 解码反降 `3.6–13.3 tok/s` | 额外状态占 39–76 MoE 槽位，且唯一专家增量 > 接受率增量 | 显存 ≥16 GB 或单步开销增量 <1.2× |
| `NEG-002` | GDN Chunkwise WY XMX (`C=64`) | `gdn_core` 慢 **3×** | 64×64 三角求逆含 126 串行屏障与 32 GB 临时读写 | 无屏障小块 (`C<=16`) 或寄存器内 WY |
| `NEG-003` | 解码侧 ESIMD / `invoke_simd` / `hc_down` SoA | `ocloc` 报错 / `hc_down` 慢 0.1 ms | `GemvT2` 已达 292.5 GB/s；`hc_down` 受 FP32 转换限制 | ESIMD 仅用于预填大批量 Grouped GEMM / W4A8 |
| `NEG-004` | FP16 XMX QSA 稀疏预填 (`KV_TILE=32`, 44.5 KB SLM) | `qsa_cpu` 慢 **4.5×** | 44.5 KB SLM 压低占用率至 1 WG/Xe-core + V 散射写体冲突 | SLM ≤ 16 KB 且 KV gather 与矩阵乘分离 |
| `NEG-005` | 统一 MoE 分桶 + 全局 FP32 `atomic_ref::fetch_add` | `moe_cached` 慢 **+284 ms** | 2.64 亿次 L3 原子加 + 5 寄存器溢出 > ~150 ms 权重带宽节省 | 非原子散射 + 整层预解包（见 `WIP-001`） |
| `NEG-006` | `matmul_xmx_i8_impl<Q8_0>` 禁 `sub=0..1` 展开 | 预填全线慢 **+200 ms** | 消除 7–8 溢出但破坏 DPAS 双子块 ILP | 需经 IGC ShaderDump 定位变量且保留 ILP |
| `NEG-007` | FP16 XMX `HC_UPMIX` (`BM=64, BN=32`) | `hc` 慢 **+320 ms** | Tile 减半 + `Q6_K` 解码期仅 64/128 线程工作 | 保持 `BM=128, BN=64` 满线程解码 |
| `EXP-001` | DFlash 2 (`B=8`, NF4, 分支 `exp/dflash2-b8`) | 解码仅 `26.3–27.3 tok/s` | 8 GB 显存 8-token 验证触发 41.2 ms/步 CPU MoE | 显存 ≥16 GB 或全 GPU 批量验证 |
