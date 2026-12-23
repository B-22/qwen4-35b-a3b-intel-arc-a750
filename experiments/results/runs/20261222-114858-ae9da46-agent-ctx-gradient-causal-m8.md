# Unified Multi-Context & Agent Benchmark (causal-m8)

- Timestamp: `2026-12-22T11:48:58`
- Git SHA: `ae9da46`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_MTP_SHORTLIST": "2", "QWEN4_GDN_FP16": "1", "QWEN4_LM_HEAD_Q4": "1", "QWEN4_KV_V4": "1", "QWEN4_QSA_CHUNK": "256", "QWEN4_KV_GROW_MAX_PAGES": "4", "QWEN4_QSA_HCACHE_BLOCKS": "2048", "QWEN4_MTP_PRELOAD": "1", "QWEN4_MTP_ADAPT_MARGIN": "8"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_32k | 32768 | 1927.47 | 78.34 | 83.2% | 1.272 | 17.462 | 81.6% | 24376 | OK |
| ctx_72939 | 72939 | 1942.53 | 77.35 | 79.9% | 1.272 | 18.314 | 82.8% | 25179 | OK |
