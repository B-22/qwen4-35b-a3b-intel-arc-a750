# Unified Multi-Context & Agent Benchmark (m3a-moe-bridge-multi)

- Timestamp: `2026-12-14T12:00:35`
- Git SHA: `2628331`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1413.36 | 72.64 | 91.0% | 1.836 | 24.463 | 73.9% | 23563 | OK |
| ctx_16k | 16384 | 1911.32 | 71.56 | 91.0% | 1.866 | 24.821 | 71.9% | 23928 | OK |
| ctx_32k | 32768 | 1875.87 | 69.91 | 91.0% | 1.881 | 25.433 | 70.6% | 24350 | OK |
