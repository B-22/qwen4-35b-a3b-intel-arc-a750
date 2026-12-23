# Unified Multi-Context & Agent Benchmark (m2a-prof-wy)

- Timestamp: `2026-12-14T11:54:13`
- Git SHA: `d691ed8`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 16`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_16k | 16384 | 1904.57 | 49.55 | 87.5% | 2.125 | 34.875 | 58.7% | 23929 | OK |
