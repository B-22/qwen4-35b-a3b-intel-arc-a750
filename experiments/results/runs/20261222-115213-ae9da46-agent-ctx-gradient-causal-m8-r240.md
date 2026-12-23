# Unified Multi-Context & Agent Benchmark (causal-m8-r240)

- Timestamp: `2026-12-22T11:52:13`
- Git SHA: `ae9da46`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_MTP_SHORTLIST": "2", "QWEN4_GDN_FP16": "1", "QWEN4_LM_HEAD_Q4": "1", "QWEN4_KV_V4": "1", "QWEN4_QSA_CHUNK": "256", "QWEN4_KV_GROW_MAX_PAGES": "4", "QWEN4_QSA_HCACHE_BLOCKS": "2048", "QWEN4_MTP_PRELOAD": "1", "QWEN4_MTP_ADAPT_MARGIN": "8", "QWEN4_VRAM_RESERVE_MB": "240"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_32k | 32768 | 1932.67 | 74.83 | 75.1% | 1.276 | 17.442 | 84.2% | 24372 | OK |
| ctx_72939 | 72939 | 1943.84 | 80.92 | 87.0% | 1.273 | 18.161 | 83.4% | 25178 | OK |
