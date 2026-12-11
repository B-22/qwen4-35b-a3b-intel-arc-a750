# A750 (DG2 acm-g10) 硬件能力与微基准实测汇总

> 证据层级：`hardware_capability` & `microbenchmark`（不可直接等同端到端推理收益）。
> 实测环境：Arc A750 8 GB（28 Xe-cores / 448 XVE，2400 MHz 满频），Ryzen 5 7500F（AVX-512 VNNI，`amd_lbr_v2`），31 GiB DDR5-6400，oneAPI 2026.0.0，oneMKL 2026.0，`xe` 驱动，`intel-compute-runtime 26.35`。

## 1. 显存、PCIe 与运行时底层能力

- **GDDR6 连续流读 Roofline**：`422.9 GB/s`（理论 512 GB/s 的 82.6%）。
- **PCIe 4.0 x16**：`21–22 GB/s`（128 MB 锁页内存 H2D/D2H）；注意 `lspci` 端点偶报 x1 Gen1 为 Intel 报告 bug，上游口 `0000:01:00.0` 为 `16.0 GT/s x16`。
- **Level Zero VMM**：`zeVirtualMemQueryPageSize`（2 MiB）、`zeVirtualMemReserve`、`zePhysicalMemCreate`、`zeVirtualMemMap/Unmap` 全部返回 `ZE_RESULT_SUCCESS`。
- **SYCL ↔ ESIMD Command Graph 切换开销**：`0.01 us`（无流水线冲刷）。
- **`xe` 驱动关键事实**：`sycl::malloc_host` 默认被 GPU L3 缓存，CPU↔GPU 共享桥接内存必须走 `zeMemAllocHost` + `ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED`。

## 2. Xe-HPG 原生低比特 ESIMD DPAS（`bench_xmx_dpas.cpp`）

首次实测确认 DG2 `acm-g10` 原生支持 `W4A8`（`u4 × s8`）与 `W4A4`（`u4 × s4`）DPAS：

| 指令组合 | 形状 | 实测吞吐 (3584 HW threads) | 相对 W8A8 |
|---|---|---:|---:|
| `W8A8` (`s8 × s8`) | `8×8×32` | `56.65 TOPS` | `1.00×` |
| `W4A8` (`u4 × s8`) | `8×8×32` | `67.93 TOPS` | **`1.20×`**（且 B 权重寄存器/带宽减半） |
| `W4A4` (`u4 × s4`) | `8×8×64` | `136.85 TOPS` | **`2.41×`** |

> 边界说明：以上为纯寄存器指令微基准。真实 `Q4_K` W4A8 算子（分组 scale/min 延迟修正）与 `IQ4_XS`（非线性 16 项码本）尚未实测端到端收益。

## 3. oneMKL BF16→FP32 / FP16 GEMM 与解包带宽（`bench_mkl_bf16.cpp`）

- **48 MB BF16 连续写回带宽**：`0.120 ms`（`419.3 GB/s`，30 层等效仅 `3.6 ms`）。
- **oneMKL BF16→FP32 实测吞吐**：
  - `GDN attn_qkv_gate (4096×12288×2048)`：`3.340 ms` / **`61.72 TFLOPS`**
  - `GDN ssm_out (4096×2048×4096)`：`1.427 ms` / **`48.14 TFLOPS`**
  - `QSA qkv_proj (4096×9216×2048)`：`2.645 ms` / **`58.47 TFLOPS`**
  - `HC w_down_inject (4096×260×8192)`：`0.511 ms` / **`34.12 TFLOPS`**
  - `HC w_up FP16 (4096×8192×256)`：`0.657 ms` / **`26.17 TFLOPS`**（BF16 为 `0.816 ms`）
  - `MoE 64 experts gate+up gemm_batch (M=512, N=1024, K=2048)`：`2.399 ms` / **`57.28 TFLOPS`**（40 层等效 `384 ms`）

## 4. ESIMD BF16→FP32 SLM 共享分组矩阵核（`bench_esimd_slm_grouped.cpp` / `verify_esimd_bf16_vnni.cpp`）

- **架构**：16 ESIMD 线程/WG（4×4）、8 KB SLM（`4 KB A + 4 KB B`）、`64×64` tile、128-GRF 模式 **0 寄存器溢出**。
- **精度校验**：VNNI-2 BF16 布局对比 CPU FP32 参考 `max_abs_diff = 2.4e-7`。
- **实测吞吐**（单次启动覆盖全部 256 专家）：
  - `MoE gate+up (256×512×1024×2048)`：`19.153 ms` / **`28.70 TFLOPS`**（40 层等效 `766.1 ms`）
  - `MoE down (256×512×2048×512)`：`10.635 ms` / **`25.85 TFLOPS`**（40 层等效 `425.4 ms`）
  - 对照：`128×64` 256-GRF 模式因 XVE 线程占用从 8 减半至 4，吞吐反降至 **`19.47 TFLOPS`**。
