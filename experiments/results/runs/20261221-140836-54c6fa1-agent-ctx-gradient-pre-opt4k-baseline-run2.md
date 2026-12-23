# Unified Multi-Context & Agent Benchmark (pre-opt4k-baseline-run2)

- Timestamp: `2026-12-21T14:08:36`
- Git SHA: `54c6fa1`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1506.91 | 75.88 | 87.5% | 1.779 | 22.831 | 79.7% | 23562 | OK |
