# Unified Multi-Context & Agent Benchmark (ab-esimd-both)

- Timestamp: `2026-12-21T14:11:19`
- Git SHA: `54c6fa1`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_ESIMD_MOE": "1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1398.61 | 49.59 | 81.6% | 1.560 | 34.773 | 41.2% | 23557 | OK |
| ctx_16k | 16384 | 1859.31 | 52.60 | 80.9% | 1.582 | 32.496 | 58.2% | 23928 | OK |
