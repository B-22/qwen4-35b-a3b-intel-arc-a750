# Qwen4-35B-A3B · Arc A750 8 GB 专用推理引擎

本项目专为 Intel Arc A750 8 GB 上运行 Qwen4-35B-A3B（UD-IQ4_XS GGUF）实现，
提供命令行引擎和 HTTP 服务。

## 本机实测

- CPU — AMD Ryzen 5 5500，6 核 12 线程
- 内存 — 双通道 DDR4 2666
- GPU — Intel Arc A750

主机内存最低 **32 GB**，推荐 **48 GB**。

冷 Prefill 使用 CLI 从空上下文处理完整提示。解码使用单流 HTTP greedy + MTP，
每档取 6 个热续轮的中位数，每轮生成 128 个 token，按首个到最后一个输出 token
的时间计算。Prefill 和解码来自独立测试，66K 冷 Prefill 使用较早的构建。

| 上下文 | 冷 Prefill（tok/s） | 解码吞吐（tok/s） |
| --- | ---: | ---: |
| 21K | 591.23 | 71.29 |
| 34K | 579.54 | 70.82 |
| 66K | 472.42 | 67.00 |

## 构建

在 Linux x86-64 上安装 CMake 3.20 或更新版本，加载 oneAPI 环境，并确保
`ocloc` 在 `PATH` 中。GPU 推理的 CPU 侧核函数需要 AVX2、FMA 和 F16C。

```sh
git submodule update --init --recursive
CC=icx CXX=icpx cmake -S . -B build/sycl -DCMAKE_BUILD_TYPE=Release \
    -DQWEN4_ENABLE_SYCL=ON
cmake --build build/sycl --parallel
```

### Docker 干净编译

从全新检出初始化 submodule 后，编译并链接引擎、HTTP 服务和 CMake 注册的
测试可执行文件。这个步骤无需 GPU、GGUF 权重或 systemd。

```sh
docker build --no-cache --target sycl .
```

机器资源有限时可加 `--build-arg BUILD_JOBS=2` 降低编译并行度。
这个参数只影响构建。

## 模型路径和 CPU 线程

本项目使用 Unsloth 发布的 `UD-IQ4_XS` 量化。下载 `UD-IQ4_XS/` 下的两个
GGUF 分片，并将它们放在同一目录。 [魔搭模型文件](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/files)

用 `--model /path/to/model.gguf` 或 `QWEN4_MODEL_PATH` 指定 GGUF 的第一个分片。
同时设置时，命令行参数优先。需要权重的测试也可以读取 `QWEN4_MODEL_PATH`。

GPU 推理的 CPU 侧线程数默认取进程可用的物理核数。读不到 Linux 拓扑时，
按可用的逻辑 CPU 数设定。

**少于 6 个物理核也可以先用默认设置。** 如果要给其他任务留 CPU，或者容器只设了
CPU quota、没有限制可用 CPU 集，显式设置 `--threads`。例如，4 核机器想留出
一个核的算力，可以从 `--threads 3` 开始。单核机器可用 `--threads 1`。

MoE bridge 启用时会为主线程留一个核，其余可用物理核各分配一个 worker，
直到达到线程池容量。标准 HTTP 服务没有启用该线程池，调整 `--bridge-workers`
对它无效。CPU 核数本身也无需联动调整 `--qsa-ctx` 或 `--vram-cache-mb`。

部署方法和历史实验记录见 [NOTES.md](NOTES.md)。
