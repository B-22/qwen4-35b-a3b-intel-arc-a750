# Unified Multi-Context & Agent Benchmark (final-verify4-m8)

- Timestamp: `2026-12-22T13:03:03`
- Git SHA: `ae9da46`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_MTP_SHORTLIST": "2", "QWEN4_GDN_FP16": "1", "QWEN4_LM_HEAD_Q4": "1", "QWEN4_KV_V4": "1", "QWEN4_MTP_PRELOAD": "1", "QWEN4_VRAM_RESERVE_MB": "240", "QWEN4_MTP_ADAPT_MARGIN": "8"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1512.54 | 78.46 | 86.7% | 1.277 | 17.399 | 77.2% | 23580 | OK |
| ctx_16k | 16384 | 1943.80 | 80.63 | 82.6% | 1.238 | 17.221 | 82.6% | 23954 | OK |
| ctx_32k | 32768 | 1931.64 | 80.96 | 84.5% | 1.293 | 16.177 | 82.3% | 24375 | OK |
| ctx_64k | 65536 | 1939.02 | 77.93 | 77.8% | 1.305 | 18.198 | 86.8% | 25087 | OK |
| ctx_72939 | 72939 | 1937.37 | 77.47 | 77.1% | 1.286 | 17.594 | 84.8% | 25180 | OK |
