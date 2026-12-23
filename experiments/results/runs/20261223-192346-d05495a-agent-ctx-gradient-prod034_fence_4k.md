# Unified Multi-Context & Agent Benchmark (prod034_fence_4k)

- Timestamp: `2026-12-23T19:23:46`
- Git SHA: `d05495a`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0", "UR_L0_USE_COPY_ENGINE": "1", "UR_L0_BATCH_SIZE": "64", "QWEN4_LM_HEAD_Q4": "1", "QWEN4_KV_V4": "1", "QWEN4_QSA_CHUNK": "256", "QWEN4_KV_GROW_MAX_PAGES": "4", "QWEN4_QSA_HCACHE_BLOCKS": "2048", "QWEN4_PF_STREAM_THRESH": "0", "QWEN4_PF_PACK_THREADS": "3", "QWEN4_PLE_PATH": "/mnt/models/linux/models/engram/Qwen4-35B-A3B-engram-BF16.gguf_file", "QWEN4_PLE_IO": "direct", "QWEN4_MTP_PRELOAD": "0", "QWEN4_MTP_SHORTLIST": "2", "QWEN4_GDN_FP16": "1", "QWEN4_VRAM_RESERVE_MB": "240", "QWEN4_MTP_ADAPT_MARGIN": "8"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1460.70 | 82.82 | 90.7% | 1.523 | 16.453 | 81.4% | 23394 | OK |
