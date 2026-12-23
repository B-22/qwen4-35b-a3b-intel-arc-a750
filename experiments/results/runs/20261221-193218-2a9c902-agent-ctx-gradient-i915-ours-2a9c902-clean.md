# Unified Multi-Context & Agent Benchmark (i915-ours-2a9c902-clean)

- Timestamp: `2026-12-21T19:32:18`
- Git SHA: `2a9c902`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1475.74 | 69.94 | 82.9% | 2.314 | 23.829 | 77.1% | 23562 | OK |
| ctx_16k | 16384 | 1912.07 | 70.97 | 81.4% | 2.314 | 23.071 | 80.8% | 23947 | OK |
| ctx_32k | 32768 | 1884.56 | 73.51 | 95.4% | 2.400 | 23.985 | 78.2% | 24382 | OK |
| ctx_64k | 65536 | 1886.14 | 70.96 | 86.8% | 2.412 | 23.721 | 80.9% | 24643 | OK |
| ctx_72939 | 72939 | 1895.26 | 73.85 | 92.4% | 2.470 | 23.409 | 79.7% | 25193 | OK |
