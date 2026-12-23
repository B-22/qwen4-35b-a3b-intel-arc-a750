# Unified Multi-Context & Agent Benchmark (ab-kvgrow0)

- Timestamp: `2026-12-14T10:47:12`
- Git SHA: `a4d4335`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{"QWEN4_KV_GROW_MAX_PAGES": "0"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_16k | 16384 | 1879.86 | 72.98 | 93.9% | 1.879 | 24.697 | 71.7% | 23923 | OK |
