# Unified Multi-Context & Agent Benchmark (final-verify2)

- Timestamp: `2026-12-22T12:54:51`
- Git SHA: `ae9da46`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_MTP_SHORTLIST": "2", "QWEN4_GDN_FP16": "1", "QWEN4_LM_HEAD_Q4": "1", "QWEN4_KV_V4": "1", "QWEN4_MTP_PRELOAD": "1", "QWEN4_VRAM_RESERVE_MB": "240"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1510.83 | 78.24 | 86.9% | 1.307 | 22.577 | 80.3% | 23577 | OK |
| ctx_16k | 16384 | 1949.81 | 78.25 | 80.9% | 1.312 | 21.702 | 86.1% | 23955 | OK |
| ctx_32k | 32768 | 1926.13 | 75.04 | 77.1% | 1.340 | 22.146 | 84.2% | 24371 | OK |
| ctx_64k | 65536 | 1930.30 | 76.80 | 84.2% | 1.396 | 22.576 | 83.4% | 25078 | OK |
| ctx_72939 | 72939 | 1936.07 | 79.48 | 93.9% | 1.432 | 22.962 | 79.9% | 25175 | OK |
