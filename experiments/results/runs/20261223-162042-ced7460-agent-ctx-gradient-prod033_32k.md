# Unified Multi-Context & Agent Benchmark (prod033_32k)

- Timestamp: `2026-12-23T16:20:42`
- Git SHA: `ced7460`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{"QWEN4_VRAM_RESERVE_MB": "240", "QWEN4_MTP_SHORTLIST": "2", "QWEN4_GDN_FP16": "1", "QWEN4_MTP_ADAPT_MARGIN": "8"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_32k | 32768 | 1932.10 | 81.85 | 88.2% | 1.294 | 17.106 | 80.3% | 24368 | OK |
