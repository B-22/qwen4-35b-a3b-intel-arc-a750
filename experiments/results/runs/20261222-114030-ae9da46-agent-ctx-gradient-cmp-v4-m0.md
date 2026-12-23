# Unified Multi-Context & Agent Benchmark (cmp-v4-m0)

- Timestamp: `2026-12-22T11:40:30`
- Git SHA: `ae9da46`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_MTP_SHORTLIST": "2", "QWEN4_GDN_FP16": "1", "QWEN4_LM_HEAD_Q4": "1", "QWEN4_KV_V4": "1", "QWEN4_QSA_CHUNK": "256", "QWEN4_KV_GROW_MAX_PAGES": "4", "QWEN4_QSA_HCACHE_BLOCKS": "2048", "QWEN4_MTP_PRELOAD": "1", "QWEN4_MTP_ADAPT_MARGIN": "0"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_32k | 32768 | 1924.84 | 68.87 | 69.4% | 1.387 | 13.601 | 82.5% | 24372 | OK |
| ctx_72939 | 72939 | 1938.28 | 69.29 | 72.0% | 1.436 | 13.765 | 80.8% | 25178 | OK |
