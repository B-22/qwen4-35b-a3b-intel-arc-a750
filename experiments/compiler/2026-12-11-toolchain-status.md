# 编译工具链与底层优化现状（A750）

## 已核实的本机工具链能力（2026-12-11）

- **CPU 架构特性**：Ryzen 5 7500F（Zen 4），确认支持 `avx512_vnni` 与 `amd_lbr_v2`（硬件分支记录）。
- **已安装工具**：
  - `icpx`（oneAPI 2026.0.0），支持 Host `-flto=thin` / `-flto=full`、`-fprofile-instr-generate` / `-fprofile-instr-use`（注意 Intel 官方文档明确 `-flto` 仅作用于 Host，不影响 SYCL Device）。
  - `/usr/bin/llvm-profdata`（已安装，可直接开展 Host `ThinLTO + PGO`）。
- **尚未安装工具**：`perf`、`llvm-bolt`、`perf2bolt`、`pti-gpu`（`instcount`/`unitrace`）当前未安装；如需 BOLT/AutoFDO 或指令级剖析再按需安装。
- **IGC 汇编转储**：无需改编译器源码，可通过 `IGC_ShaderDumpEnable=1 IGC_ShaderDumpEnableRAMetadata=1 IGC_DumpToCustomDir=/tmp/igc-dumps` 导出 `*.visaasm` / `*.asm` 分析寄存器溢出与 SWSB 等待。

## 推荐编译优化优先级

1. **Host `ThinLTO + PGO`**（基于真实 Agent 请求日志训练，直接可用，零外部依赖；预计对 CPU 关键路径如桥接/采样/PLE 提速，按 Amdahl 定律整体解码收益约 1–3.5%）。
2. **IGC ShaderDump 诊断**：针对 `gdn_core`、`qsa_attn_sel_v3`、`Q5_K` 解码核定位真实停顿与溢出。
3. **nGEN / Level Zero 原生二进制**：仅在 `oneMKL` 与 ESIMD 仍无法触及理论上限的特定算子（如 `Q4_K` 原生 W4A8 DPAS）时立项。
