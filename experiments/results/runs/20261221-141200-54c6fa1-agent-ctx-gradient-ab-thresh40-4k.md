# Unified Multi-Context & Agent Benchmark (ab-thresh40-4k)

- Timestamp: `2026-12-21T14:12:00`
- Git SHA: `54c6fa1`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_ESIMD_MOE": "1", "QWEN4_PF_STREAM_THRESH": "40"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1408.67 | 49.97 | 84.2% | 1.547 | 35.029 | 39.4% | 23564 | OK |
