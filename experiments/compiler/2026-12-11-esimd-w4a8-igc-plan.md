# Arc A750 (Xe-HPG / DG2) 底层 ESIMD、原生 W4A8 DPAS 与 IGC ShaderDump 优化方案

> 调研日期：2026-12-11
> 适用范围：Intel Arc A750 8 GB（`acm-g10`，28 Xe-cores / 448 XVE，DPAS 宽度 `NW=8`，无硬件 2D Block Load，128-GRF=8 线程/XVE，256-GRF=4 线程/XVE），oneAPI `icpx 2026.0.0` + `ocloc` AOT 编译。
> 证据边界：本报告基于源码逐行审查（`llama.cpp` `fused-gemm-esimd.cpp`、`vllm-xpu-kernels`、`src/moe_esimd_bf16.hpp`、`CMakeLists.txt`）与本机已实测微基准（`HW-003` `bench_xmx_dpas.cpp`、`2026-12-11-a750-hardware-roofline.md`）；端到端收益均标注为设计预估，待 A/B 实测验证。

---

## 1. 开源核移植评估：`llama.cpp` (`grouped_gemm_xehpg`) 与 `vllm-xpu-kernels`

### 1.1 `llama.cpp` `grouped_gemm_xehpg` vs 现有 `src/moe_esimd_bf16.hpp`

对比来源：`ggml-org/llama.cpp` `ggml/src/ggml-sycl/fused-gemm-esimd.cpp`（1,779 行）vs 本项目 `src/moe_esimd_bf16.hpp`（当前 40 层预填 MoE 路径 `2,081 ms`；微基准 `MoE gate+up` `28.70 TFLOPS`、`MoE down` `25.85 TFLOPS`）。

| 维度 | 现有 `src/moe_esimd_bf16.hpp` | `llama.cpp` `grouped_gemm_xehpg` | 关键差异与影响 |
|---|---|---|---|
| **硬件定位** | 专为 Xe-HPG（`NW=8`）手写 | `grouped_gemm_arch<xehpg, 16>`（`NW=8, MR=16, L2D=false`） | 两者均原生面向 Arc A，无 Xe2 2D load 依赖 |
| **权重路径** | 两阶段：先全局核解包 `IQ4_XS`/`Q4_K` 写回 VRAM VNNI-2 BF16（膨胀 **4×**），再由 ESIMD 核读入 SLM | **零全局预解包**：ESIMD 核直接用 LSC `gather<uint32_t, MR*W, W>()` 读量化块，**寄存器内实时反量化**送入 DPAS | `llama.cpp` 彻底消除权重 4× 显存写回与重读，并解除 `nb` 专家分批的显存上限 |
| **`IQ4_XS` 查表** | 在独立 SYCL 预解包核内逐块标量查表 | **1 KB SLM 字节对码本**（256 项 `uint32_t`，每项打包低/高 nibble 两个 `int16_t`），1 次 `slm_gather<uint32_t, 128>` 解出 256 个码值 | `llama.cpp` 实测寄存器间接 `iselect()` 占 `7.3/12.7 ms`，SLM 256 项对表仅 `0.4 ms`，可直接复用 |
| **`Q4_K` 解码** | 独立预解包核 `decode_sub32<Q4_K>` → BF16 VNNI-2 | `load_sb()` 每 256 元素加载一次 `scales[3]+dm`；每 `K=32` 步移位掩码 `(rows<8> >> (4*(j&1))) & 0x0F0F0F0F`，FP32 乘 `d` 减 `m` 转 `f16` | 若用于 `Q4_K`，原生 W4A8 DPAS（见 §2）比反量化到 FP16/BF16 更彻底 |
| **激活与 SLM** | 16 线程/WG（4×4），`64×64` tile，8 KB SLM 共享 A（4 KB）和 B（4 KB），每 `K=32` 步 2 次 `barrier()` | **1 线程/WG**（`nd_range(n_tiles*(M/16), 1)`），**无 barrier**；激活预打包为 VNNI-2 `[K/2][Npad][2]`，`block_load` 直接进寄存器 | `WG=1` 省去了同步，但每个 `MR=16` 输出行组都要重复从 L3 读激活 B（`N=1024` 时重复 64 次） |
| **GRF 与占用** | **128-GRF**，0 溢出，8 HW 线程/XVE | **256-GRF**（`grf_size<256>`），4 HW 线程/XVE | 我们已在 A750 实测 256-GRF 会让 SLM GEMM 从 `28.70` 跌至 `19.47 TFLOPS` |

#### 移植结论（核心判断）
1. **不要整套照搬 `WG=1 + 256-GRF` 结构**：在长预填（如 16k prompt，平均每专家 `tok_cnt ≈ 512`）下，`WG=1` 缺乏激活 SLM 共享且 256-GRF 使 XVE 占用减半，计算密度不如我们现有的 `64×64` 128-GRF SLM 分块核。
2. **应该精准移植其「寄存器内解包 + 1 KB SLM `IQ4_XS` 字节对码本」到我们现有的 `64×64` 128-GRF SLM 框架中**：
   - 将 `moe_esimd_bf16.hpp` 中 `launch_moe_unpack_gu_iq4xs_to_vnni2` 合并进 ESIMD GEMM 的 B-tile 加载阶段：WG 内 16 个线程各负责 `64/16 = 4` 行 `IQ4_XS` 权重，加载 `4 × 16 = 64 B` 原始量化字节 → 查 1 KB SLM 字节对表（总 SLM 仅需 `4 KB A + 4 KB B_vnni + 1 KB LUT = 9 KB`，仍远低于单 Xe-core 64 KB SLM 上限）→ 乘 `d*(sc-32)` 转 BF16 VNNI-2 写入 `SLM_B`。
   - **预期收益**：彻底删掉 `launch_moe_unpack_gu_iq4xs_to_vnni2` 的全局显存写回与重读（`gate+up` 权重总带宽降低 **4×**，且不再受 `nb` 专家 VNNI 缓冲显存限制，可单次启动覆盖更多专家）；同时完整保留 128-GRF（8 线程/XVE）与 `64×64` SLM 激活复用。
   - **短/中预填与多 token 投机校验（`tok_cnt ≤ 32`）的补充价值**：当 `tok_cnt` 很小时，激活复用收益极低，权重带宽成为绝对瓶颈，此时 `llama.cpp` 的 `WG=1` 融合核（不写 SLM、无 barrier）本身就是一个优秀的低批量分支候选。

### 1.2 `vllm-project/vllm-xpu-kernels` 架构兼容性与可移植性盘点

逐目录核查 `csrc/moe`、`csrc/attention`、`csrc/xpu/*` 后，结论非常明确：**其高性能矩阵/注意力核已全面转向 Xe2/Xe3 CUTLASS，对 Arc A750（Xe-HPG）不可直接移植；但外围纯 SYCL 算子可作直接参考**。

| 目录 / 文件 | 目标架构 | 对 A750 (Xe-HPG) 可移植性 | 说明 |
|---|---|---|---|
| `csrc/xpu/attn/xe_2/`, `xe_3/` (`fmha_xe2.h`, `paged_decode_xe2.h`) | **Xe2 / Xe3 专用** | **不可直接移植** | 硬依赖 `is_xe2_arch()`、CUTLASS `make_block_2d_copy_*` 与 `sub_group_size<16>` |
| `csrc/xpu/grouped_gemm/xe_2/`, `xe_3/` | **Xe2 / Xe3 专用** | **不可直接移植** | 仅面向 BMG / PVC / LNL / Xe3，依赖 Xe2 CUTLASS 2D block copy |
| `csrc/xpu/mhc/xe_2/` (`mhc_pre.cpp`, `mhc_post.cpp`, `hc_head_fused.cpp`) | **Xe2 专用** | **不可直接移植** | 虽然直接对应 Qwen4 的 mHC（Hyper-Connections），但内部同样使用 CUTLASS `make_block_2d_copy_A/B/D` + `sub_group_size<16>` |
| `csrc/xpu/gdn_attn/xe_2/` | **Xe2 专用** | **不可直接移植** | 分块 GDN 核依赖 Xe2 特性 |
| `csrc/xpu/gdn_attn/gated_delta_rule.hpp`, `causal_conv1d.hpp` | 通用 SYCL（`sg=32`） | **可移植（参考）** | 纯 `sycl::nd_item<3>` + `sub_group` 实现，可用于交叉核对我们的 `gdn_core` |
| `csrc/moe/` (`moe_align_sum_kernels.cpp`, `moe_gather.cpp`, `topk.cpp`, `grouped_topk.cpp`) | 通用 SYCL | **可直接移植** | 标准 `nd_item<1/2>` 核，适合参考 token→expert 对齐分桶（`moe_align_block_size`） |
| `csrc/attention/merge_attn_states.cpp` | 通用 SYCL | **可直接移植** | `nd_item<3>` split-KV 状态归约核，若后续为长上下文解码加 FlashDecoding split-K 可直接复用 |
| `csrc/xpu/qwen4_exp/qwen4_exp_ops.cpp` | 通用 SYCL（`WG=256`） | **可直接移植** | 包含 Qwen4 专属的 `PleNgramIdsKernel` 等纯 SYCL 核，若未来将 PLE/ngram 路由迁往 GPU 可直接借鉴 |

---

## 2. 原生 `W4A8` (`u4 × s8`) DPAS `Q4_K` 算子设计（`MoE down` & `lm_head`）

### 2.1 硬件实测依据（`HW-003`）
本机 `bench_xmx_dpas.cpp` 已实测确认 Arc A750（`acm-g10`）原生硬件支持 `u4 × s8` DPAS：
```cpp
// 形状：systolic_depth=8, repeat_count=8, K=32 (8×8×32 = 4096 ops/instr)
// A (s8): 8×32 = 256 B (8 GRFs); B (u4): 8×32/2 = 128 B (4 GRFs); C (i32): 8×8 = 256 B (8 GRFs)
c = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, int8_t,
              xmx::dpas_argument_type::u4, xmx::dpas_argument_type::s8>(c, b_u4, a_s8);
```
- 实测纯寄存器吞吐：**`67.93 TOPS`**（较 `W8A8` `56.65 TOPS` **+20.0%**，且单条指令覆盖 `K=32`——是 BF16 DPAS `K=16` 的 **2 倍**，权重操作数 B 体积仅为 BF16 的 **1/4**、INT8 的 **1/2**）。
- **适用边界**：`Q4_K` 是线性仿射量化（$w = d \cdot q - m,\; q \in [0, 15]$），与无符号 `u4` 完美契合；`IQ4_XS` 因使用非线性 16 项码本无法直接走 `u4 × s8` DPAS，应继续走 §1.1 的 SLM 字节对查表 → BF16 DPAS。

### 2.2 延迟 `scale` / `min` 修正数学推导（精确匹配 `K=32`）

GGUF `Q4_K` 每个 256 元素超块分为 8 个 **32 元素子块**（$j \in [0, 7]$）：
$$w_{n, k} = d_{n, j} \cdot q_{n, k} - m_{n, j}, \quad q_{n, k} \in \{0, \dots, 15\} \text{ (`u4`)}$$
其中 $d_{n, j} = d_{\text{all}, n} \cdot \text{sc}_{n, j}$，$m_{n, j} = d_{\text{min}, n} \cdot \text{mb}_{n, j}$。

对激活 $x_{m, k}$ 按 **每 32 元素**做对称 `s8` 量化（与现有 `Q8_1` 布局完全同构，仅存 `{scale, sum}` 两个标量）：
$$x_{m, k} \approx s^x_{m, j} \cdot a_{m, k}, \quad a_{m, k} \in [-127, 127] \text{ (`s8`)}, \quad S^x_{m, j} = \sum_{k=0}^{31} x_{m, k}$$

则任意输出块 $(8 \text{ rows } m \times 8 \text{ cols } n)$ 在子块 $j$（`K=32`）上的精确贡献为：
$$\Delta C_{m, n}^{(j)} = \left(s^x_{m, j} \cdot d_{n, j}\right) \cdot \underbrace{\left(\sum_{k=0}^{31} a_{m, k} \cdot q_{n, k}\right)}_{\text{单条 } 8\times 8\times 32\text{ `u4 × s8` DPAS } (p_{m,n} \in \mathbb{Z}_{32})} - \; S^x_{m, j} \cdot m_{n, j}$$

- **零溢出与精度保证**：$|p_{m,n}| \le 32 \times 15 \times 127 = 60,960 \ll 2^{31}$，整数点积完全精确，且规避了权重转 BF16 带来的 7-bit 尾数截断误差。
- **FP32 累加器延迟修正**：每完成 1 个 `K=32` 子块的 `u4 × s8` DPAS（输入零累加器得 `simd<int32_t, 64> p`），立即转 FP32 并做 2 次外积 FMA：
  ```cpp
  // s_x: [8] 广播到 8x8 行；d_w, m_w: [8] 广播到 8x8 列；S_x: [8] 广播到 8x8 行
  esimd::simd<float, 64> pf = esimd::convert<float>(p);
  acc_f32 = esimd::fma(pf * d_w_col, s_x_row, acc_f32);   // + (s_x * d_w) * p
  acc_f32 = esimd::fma(-S_x_row,     m_w_col, acc_f32);   // - S_x * m_w
  ```

### 2.3 `u4` 权重 VNNI-8 打包与寄存器预算（严守 128-GRF 0 溢出）

- **DPAS `B`（`u4`）内存排布**：`dpas<8, 8, ..., u4, s8>` 的 `B` 为 `[depth=8][N=8]` 个 `uint16_t`（每个 `uint16_t` 含沿 `K` 连续的 4 个 `u4` nibble，共 `8×8×2 = 128 B = 4 GRFs`）。
  - 对 `Q4_K` 原始 `qs` 字节：子块 `2g` 占低 nibble，子块 `2g+1` 占高 nibble。每 4 个连续 `qs` 字节 `b0, b1, b2, b3`（1 个 `uint32_t w`）打包成 1 个 `uint16_t`（4 个 nibble）仅需位移与按位或（5 条纯整数指令，无需查表）：
    ```cpp
    // 对子块 j (low: sh=0, high: sh=4)，从 1 个 dword (4 字节) 打包出 4 个 u4 到低 16 bit：
    uint32_t t = (w >> sh) & 0x0F0F0F0Fu;
    uint16_t packed4 = static_cast<uint16_t>(
        (t & 0x0Fu) | ((t >> 4) & 0xF0u) | ((t >> 8) & 0xF00u) | ((t >> 12) & 0xF000u));
    ```
  - **推荐布局策略**：
    - **`MoE down`（`Q4_K`，`N=2048, K=512`，每专家仅 16 个 `K=32` 步）**：不预先全局解包！在 `64×64` SLM 分组核内，WG 的 16 个线程各读 4 行 `Q4_K` 原始 `qs`（4 行 × 16 B = 64 B）与 `scales/dm`，在寄存器内完成上述 5 指令 nibble 打包并写入 `SLM_B`（**仅 `1 KB`**，比 BF16 `SLM_B` 小 **4×**！）+ `SLM_DM`（`64 × 2 × 4 B = 512 B`）。
    - **`lm_head`（`Q4_K`，`K=2048, N=vocab`）**：常驻显存，可在模型加载时一次性离线重排 `qs` 为 `VNNI-8 u4`（**零显存膨胀**，仍为 0.5 B/权），运行时零解包开销直接 `block_load<uint32_t, 32>` 喂入 DPAS！适用于预填末 token / 批量 logits / MTP 投机解码多 token 验证（`M=4..8` 填满一个 `RC=8` DPAS）。
- **激活 `A`（`s8`）**：`[64][32]` 连续 `int8_t` 仅占 **`2 KB` SLM**（比 BF16 `SLM_A` 小 **2×**），另加 `SLM_A_META`（`64 × 2 × 4 B = 512 B` 存 `{s_x, S_x}`）。
  - **总 SLM 占用**：`2 KB (A_s8) + 1 KB (B_u4) + 1 KB (A/B scales & mins) = 4 KB`（仅为现有 BF16 核的一半，且每 `K=32` 步只需 **1 次** 4-DPAS 块而非 2 次）。
- **128-GRF 寄存器预算校验**（单线程 `16×16` 输出块 = `2×2` DPAS）：
  - 4 个 FP32 累加器 `acc00..11`：`4 × 8 = 32 GRFs`
  - 1 个复用 `int32_t` 临时 DPAS 输出 `p`：`8 GRFs`
  - `a0, a1`（`2 × 256 B`）：`16 GRFs`
  - `b0, b1`（`2 × 128 B`）：`8 GRFs`
  - `s_x, S_x, d_w, m_w` 标量向量与循环索引：`~8–12 GRFs`
  - **合计约 `72–76 GRFs` < 128 GRFs** → 保证 128-GRF 模式下 **0 溢出 + 8 HW 线程/XVE 满占用**。
- **诚实风险提示**：因 `Q4_K` 每 `K=32` 换一次 `(d, m)`，每条 DPAS 后必须接 `itof + 2 FMA`（`1 DPAS : 3 SIMD-ALU`）。在 `2×2` 分块下 `d_w/m_w/s_x/S_x` 广播被复用 2 次，且 XMX 管线与 FPU 管线可重叠，但最终净提速取决于 IGC 是否能把 `p00` 的 `itof+fma` 与 `p01/p10/p11` 的 `dpas` 交错调度——建议先用单文件微基准对比 `Q4_K W4A8` vs 现有 `unpack + BF16 SLM` 的端到端耗时（含 unpack 开销）。

---

## 3. IGC ShaderDump 实用诊断命令（针对最热解码核）

### 3.1 关键前提：本项目是 AOT 编译，必须在 `ocloc` 链接阶段开启 Dump！

核查 `CMakeLists.txt` 第 89–91 行：
```cmake
set(QWEN4_SYCL_DEVICE "acm-g10" CACHE STRING "Intel GPU target passed to ocloc")
set(SYCL_AOT_COMP_FLAGS -fsycl -fsycl-targets=spir64_gen)
set(SYCL_AOT_LINK_FLAGS -fsycl -fsycl-targets=spir64_gen -Xs "-device ${QWEN4_SYCL_DEVICE}")
```
**避坑要点**：由于设备核在构建链接期由 `ocloc` 静态编译为 `acm-g10` 原生二进制，**运行时**给 `qwen4_engine` 加 `IGC_ShaderDumpEnable=1` 不会导出我们的 AOT 核（只会导出 oneMKL 等 JIT 核）。必须采用以下两种方式之一：

### 3.2 方式 A：对现有工程直接触发 AOT 链接期 Dump（最保真，零改代码）

> 在 `a750` 上执行（仅移除最终可执行文件强制重新链接 `qwen4_gpu` → `ocloc`，不改任何源码）：

```bash
# 1. 准备干净的导出目录（避免旧 dump 混杂）
mkdir -p /tmp/igc-dumps && rm -rf /tmp/igc-dumps/*

# 2. 强制触发 qwen4_engine 重新链接，让 ocloc 调用 IGC 并导出目标解码核
#    注意：IGC_ShaderDumpRegex 匹配的是 mangled 核函数名
#    目标核对应符号子串：
#      - Dec2Q5_K     -> GemvT2 / GemvT4 实例化中的 Dec2Q5_K
#      - hcfast       -> launch_hc_combine_rmsnorm_f32* / launch_hc_down_f32_t2 / launch_hc_up_stream_mix_f32
#      - moe_hit_fast -> launch_shexp_and_moe_hit_gate_up_q8_* / launch_shexp_and_moe_hit_down_q8_*
rm -f /mnt/models/linux/llm/qwen4-35b-a3b-intel-arc-a750/build/sycl/qwen4_engine

IGC_ShaderDumpEnable=1 \
IGC_ShaderDumpEnableRAMetadata=1 \
IGC_DumpToCustomDir=/tmp/igc-dumps \
IGC_ShaderDumpRegex='.*(Dec2Q5_K|hcfast|launch_hc_|launch_shexp_and_moe_hit).*' \
cmake --build /mnt/models/linux/llm/qwen4-35b-a3b-intel-arc-a750/build/sycl --target qwen4_engine -j1
```

> 若发现部分匿名 lambda 名未包含外层函数名导致 `IGC_ShaderDumpRegex` 漏抓，可去掉 `IGC_ShaderDumpRegex` 全量导出（约几百 MB 落 `/tmp`），再按 `*.asm` 文件头中的 kernel 名称反查。

### 3.3 方式 B：单核 JIT 快速迭代（调优单核时秒级编译）

```bash
# 编译单个测试/基准为 SPIR-V JIT（不加 -fsycl-targets=spir64_gen），运行时即时导出
icpx -fsycl -O3 -std=c++20 -Isrc experiments/hardware/bench_q5k_q4k_soa.cpp -o /tmp/bench_jit

IGC_ShaderDumpEnable=1 \
IGC_ShaderDumpEnableRAMetadata=1 \
IGC_DumpToCustomDir=/tmp/igc-dumps-jit \
/tmp/bench_jit
```

### 3.4 自动化诊断解析脚本（一键查 GRF / 溢出 / SWSB 停顿）

导出完成后，在 `/tmp/igc-dumps` 下直接跑下面两段只读统计，定位真实硬件瓶颈：

```bash
# 1) 汇总每个热点核的 SIMD 宽度、GRF 模式（128 vs 256）、溢出字节数与 scratch send 次数
python3 -c '
import glob, os, re
for asm in sorted(glob.glob("/tmp/igc-dumps/*_SIMD*.asm")):
    txt = open(asm, errors="ignore").read()
    name = os.path.basename(asm)
    spill_send = len(re.findall(r"\bsend\b.*scratch|\blsc_load.*ss|\blsc_store.*ss", txt, re.I))
    sync_all = len(re.findall(r"\bsync\.all(rd|wr)\b", txt))
    sync_nop = len(re.findall(r"\bsync\.nop\b", txt))
    dp4a = len(re.findall(r"\bdp4a\b", txt))
    dpas = len(re.findall(r"\bdpas\b", txt))
    print(f"{name:55s} | scratch_send={spill_send:3d} | sync.all={sync_all:3d} | sync.nop={sync_nop:3d} | dp4a={dp4a:3d} | dpas={dpas:3d}")
'

# 2) 查看 RA Metadata（精确给出每个核的 SpillMemUsed / NumGRF / MaxOccupancy）
grep -rnE "Kernel Name|NumGRF|SpillMemUsed|SIMD|ScratchSpace" /tmp/igc-dumps/*RAMetadata* /tmp/igc-dumps/*.asm 2>/dev/null | head -n 80
```

### 3.5 三个热点核的重点核查项

1. **`Dec2Q5_K`（`src/gemv_t2.hpp`）**：
   - 核查 `SpillMemUsed > 0` 或是否被 IGC 自动升档到 `256-GRF`（`uint32_t v[NLOAD]` 与 `Q8_1` 激活同时活跃时极易跨过 128-GRF 阈值）。
   - 核查主 K 循环内 `lsc_load` 是否成批发射后再统一等待 `$0.dst` token；若每条 load 后紧跟 `sync.nop` / token 等待，说明未隐藏 GDDR6 延迟，需要手动双缓冲或拆分 `load()` 与 `dot()` 阶段。
2. **`hcfast`（`src/hcfast.hpp`：`launch_hc_down_f32_t2` / `launch_hc_up_stream_mix_f32`）**：
   - 核查 `SIMD16` vs `SIMD32` 实际编译宽度及 `sync.allwr`（barrier/SLM 写屏障）占比；若 `Q6_K`/`Q8_0` 解码循环内出现大量 `mov` 或标量字节提取，说明未对齐 32-bit 向量化。
3. **`moe_hit_fast`（`src/moe_hit_fast.hpp`：`fast2` / `fast3` / `t2_reuse`）**：
   - 对比 `fast2` 与 `fast3` 的 `SpillMemUsed` 与 `NumGRF`（验证 `Q4KSlot` 在寄存器内是否引发 scratch 溢出）。
   - 确认内层 Q8_1 点积是否稳定生成硬件 **`dp4a`** 指令而非退化为标量 `mul+add`。

---

## 4. 优先级最高的两项可执行底层机会

1. **【预填最高杠杆】在现有 `moe_esimd_bf16.hpp` 的 128-GRF SLM `64×64` 框架内融合 `IQ4_XS`（1 KB SLM 字节对码本）与 `Q4_K` 原生 `W4A8 (u4×s8)` DPAS**：
   - 收益：彻底消除 `gate+up` 和 `down` 两个全局预解包核（权重显存流量降 **4×**、解除 `nb` 分批显存上限），且 `MoE down` (`Q4_K`) 享受 `HW-003` 已实测的 `+20%` W4A8 硬件吞吐与 1/2 SLM 体积，同时保住 128-GRF（8 线程/XVE）高占用。
2. **【解码最高确定性】跑通 AOT 链接期 `IGC_ShaderDumpEnable=1` 诊断 `Dec2Q5_K` / `hcfast` / `moe_hit_fast`**：
   - 收益：零风险、几分钟内拿到 `NumGRF`、`SpillMemUsed`、`dp4a` 发射率和 SWSB `sync` 分布，直接把解码核调优从“盲猜”变成“按汇编证据定向消溢出/消停顿”。
