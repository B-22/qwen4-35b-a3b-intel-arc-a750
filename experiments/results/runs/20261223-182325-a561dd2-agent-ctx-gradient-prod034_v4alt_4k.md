# Unified Multi-Context & Agent Benchmark (prod034_v4alt_4k)

- Timestamp: `2026-12-23T18:23:25`
- Git SHA: `a561dd2`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{"QWEN4_MTP_PRELOAD": "0", "QWEN4_MTP_SHORTLIST": "2", "QWEN4_GDN_FP16": "1", "QWEN4_VRAM_RESERVE_MB": "240", "QWEN4_MTP_ADAPT_MARGIN": "8"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1415.68 | 82.36 | 91.4% | 1.506 | 17.333 | 82.8% | 23397 | OK |
