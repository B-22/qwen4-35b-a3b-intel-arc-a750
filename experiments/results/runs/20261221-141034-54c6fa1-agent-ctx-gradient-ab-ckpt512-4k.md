# Unified Multi-Context & Agent Benchmark (ab-ckpt512-4k)

- Timestamp: `2026-12-21T14:10:34`
- Git SHA: `54c6fa1`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_ESIMD_MOE": "1", "QWEN4_CKPT_MIN_GAP": "512"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1405.63 | 51.44 | 86.9% | 1.569 | 34.482 | 43.8% | 23565 | OK |
