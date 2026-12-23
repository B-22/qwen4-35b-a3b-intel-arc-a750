# Unified Multi-Context & Agent Benchmark (packed-verify2-r240)

- Timestamp: `2026-12-22T12:20:45`
- Git SHA: `ae9da46`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{"QWEN4_MTP_SHORTLIST": "2", "QWEN4_GDN_FP16": "1", "QWEN4_LM_HEAD_Q4": "1", "QWEN4_KV_V4": "1", "QWEN4_MTP_PRELOAD": "1", "QWEN4_VRAM_RESERVE_MB": "240"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_32k | 32768 | 1931.46 | 78.52 | 89.6% | 1.373 | 22.478 | 80.9% | 24374 | OK |
| ctx_72939 | 72939 | 1945.23 | 76.42 | 86.8% | 1.426 | 22.721 | 83.3% | 25177 | OK |
