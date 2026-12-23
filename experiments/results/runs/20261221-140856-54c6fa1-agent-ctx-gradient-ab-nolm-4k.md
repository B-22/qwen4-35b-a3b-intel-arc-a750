# Unified Multi-Context & Agent Benchmark (ab-nolm-4k)

- Timestamp: `2026-12-21T14:08:56`
- Git SHA: `54c6fa1`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_LM_MIN_TOKENS": "24576"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 518.21 | 74.41 | 81.6% | 1.766 | 22.624 | 82.5% | 21087 | OK |
