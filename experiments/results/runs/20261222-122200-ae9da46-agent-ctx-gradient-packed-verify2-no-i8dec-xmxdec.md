# Unified Multi-Context & Agent Benchmark (packed-verify2-no-i8dec-xmxdec)

- Timestamp: `2026-12-22T12:22:00`
- Git SHA: `ae9da46`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{"QWEN4_MTP_SHORTLIST": "2", "QWEN4_GDN_FP16": "1", "QWEN4_LM_HEAD_Q4": "1", "QWEN4_KV_V4": "1", "QWEN4_MTP_PRELOAD": "1", "QWEN4_VRAM_RESERVE_MB": "240", "QWEN4_NO_QSA_DEC_I8": "1", "QWEN4_NO_QSA_XMX_DEC": "1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_32k | 32768 | 1925.11 | 78.36 | 89.6% | 1.388 | 22.537 | 81.3% | 24375 | OK |
