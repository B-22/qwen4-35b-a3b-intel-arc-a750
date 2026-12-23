# Unified Multi-Context & Agent Benchmark (m2a-ab-wy)

- Timestamp: `2026-12-14T11:54:02`
- Git SHA: `d691ed8`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 64`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_16k | 16384 | 1909.18 | 65.58 | 90.9% | 1.939 | 26.848 | 63.9% | 23935 | OK |
| ctx_32k | 32768 | 1876.21 | 64.40 | 90.9% | 1.970 | 27.333 | 63.6% | 24353 | OK |
