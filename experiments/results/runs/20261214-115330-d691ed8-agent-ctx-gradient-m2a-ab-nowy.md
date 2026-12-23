# Unified Multi-Context & Agent Benchmark (m2a-ab-nowy)

- Timestamp: `2026-12-14T11:53:30`
- Git SHA: `d691ed8`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 64`
- Extra Env: `{"QWEN4_NO_GDN_WY": "1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_16k | 16384 | 1887.49 | 65.63 | 85.3% | 1.912 | 25.971 | 68.0% | 23930 | OK |
| ctx_32k | 32768 | 1852.72 | 63.09 | 85.3% | 1.941 | 27.176 | 63.9% | 24349 | OK |
