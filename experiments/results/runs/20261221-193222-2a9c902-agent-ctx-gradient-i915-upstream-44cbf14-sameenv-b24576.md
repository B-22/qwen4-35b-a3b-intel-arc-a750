# Unified Multi-Context & Agent Benchmark (i915-upstream-44cbf14-sameenv-b24576)

- Timestamp: `2026-12-21T19:32:22`
- Git SHA: `2a9c902`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 0 | 0.00 | 0.00 | 0.0% | 0.000 | 0.000 | 0.0% | 0 | ERR(1) |
| ctx_16k | 0 | 0.00 | 0.00 | 0.0% | 0.000 | 0.000 | 0.0% | 0 | ERR(1) |
| ctx_32k | 0 | 0.00 | 0.00 | 0.0% | 0.000 | 0.000 | 0.0% | 0 | ERR(1) |
| ctx_64k | 0 | 0.00 | 0.00 | 0.0% | 0.000 | 0.000 | 0.0% | 0 | ERR(1) |
| ctx_72939 | 0 | 0.00 | 0.00 | 0.0% | 0.000 | 0.000 | 0.0% | 0 | ERR(1) |
