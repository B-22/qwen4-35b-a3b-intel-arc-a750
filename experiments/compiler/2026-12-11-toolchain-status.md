# 编译工具链与底层优化现状（A750）

## 已核实的本机工具链能力（2026-12-11）

- **CPU 架构特性**：Ryzen 5 7500F（Zen 4），确认支持 `avx512_vnni` 与 `amd_lbr_v2`（硬件分支记录）。
- **已安装工具**：
  - `icpx`（oneAPI 2026.0.0），支持 Host `-flto=thin` / `-flto=full`、`-fprofile-instr-generate` / `-fprofile-instr-use`（注意 Intel 官方文档明确 `-flto` 仅作用于 Host，不影响 SYCL Device）。
  - `/opt/intel/oneapi/compiler/2026.0/bin/compiler/llvm-profdata`（必须使用 oneAPI 自带版本以匹配 `icpx 2026.0` 输出的 raw profile v10；系统 `/usr/bin/llvm-profdata` 期望 v11 会报 version mismatch）。
  - `CMakeLists.txt` 已内置 `QWEN4_ENABLE_THINLTO` 与 `QWEN4_PGO_MODE=GENERATE|USE`（仅作用于 Host 目标 `qwen4_core`/`qwen4_engine`/`qwen4_server`，避免插桩污染 `qwen4_gpu` SYCL 设备核）。
- **尚未安装工具**：`perf`、`llvm-bolt`、`perf2bolt`、`pti-gpu`（`instcount`/`unitrace`）当前未安装；如需 BOLT/AutoFDO 或指令级剖析再按需安装。
- **IGC 汇编转储**：无需改编译器源码，可通过 `IGC_ShaderDumpEnable=1 IGC_ShaderDumpEnableRAMetadata=1 IGC_DumpToCustomDir=/tmp/igc-dumps` 导出 `*.visaasm` / `*.asm` 分析寄存器溢出与 SWSB 等待。

## 推荐编译优化优先级

1. **Host `ThinLTO + PGO`**（基于真实 Agent 请求日志训练，直接可用，零外部依赖；预计对 CPU 关键路径如桥接/采样/PLE 提速，按 Amdahl 定律整体解码收益约 1–3.5%）。
2. **IGC ShaderDump 诊断**：针对 `gdn_core`、`qsa_attn_sel_v3`、`Q5_K` 解码核定位真实停顿与溢出。
3. **nGEN / Level Zero 原生二进制**：仅在 `oneMKL` 与 ESIMD 仍无法触及理论上限的特定算子（如 `Q4_K` 原生 W4A8 DPAS）时立项。

## 已实测结果（2026-12-11，`PROD-008`）

- **Host-only `ThinLTO + PGO`**（仅对 `qwen4_core` / `qwen4_engine` / `qwen4_server` 启用 `-flto=thin` + `-fprofile-instr-use`，`qwen4_gpu` 保持纯净不插桩以避免 `ocloc` 设备核额外溢出）：
  - 训练集：`256_decode` + `15k_needle`，使用 `/opt/intel/oneapi/compiler/2026.0/bin/compiler/llvm-profdata` 合并至 `/home/a750/.cache/qwen4/qwen4.profdata`；
  - 3 轮独占 GPU A/B：`256_decode` 中位数 `81.05 -> 81.82 tok/s`（**+0.95%**，`[81.83, 81.53, 81.82]` 全部高于基线最高值 `81.63`）；GPU 算力主导的 `16k_cpp` 预填持平（`1,642.78 vs 1,642.19 tok/s`），符合 Amdahl 定律预期。
