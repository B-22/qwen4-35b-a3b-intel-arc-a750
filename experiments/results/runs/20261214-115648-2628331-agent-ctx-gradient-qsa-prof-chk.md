# Unified Multi-Context & Agent Benchmark (qsa-prof-chk)

- Timestamp: `2026-12-14T11:56:48`
- Git SHA: `2628331`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 8`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_16k | 16384 | 1897.21 | 58.32 | 100.0% | 2.750 | 31.500 | 56.4% | 23929 | OK |
