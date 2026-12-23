# Unified Multi-Context & Agent Benchmark (prof-baseline-20261214)

- Timestamp: `2026-12-14T11:26:02`
- Git SHA: `24572e0`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 64`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_16k | 16384 | 1882.14 | 50.29 | 93.9% | 1.727 | 36.545 | 41.5% | 23923 | OK |
