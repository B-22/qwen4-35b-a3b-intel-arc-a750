# Unified Multi-Context & Agent Benchmark (ab-qsa-prof-4k2)

- Timestamp: `2026-12-21T14:13:04`
- Git SHA: `54c6fa1`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_ESIMD_MOE": "1", "QWEN4_QSA_PROF": "1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1399.05 | 52.63 | 87.5% | 1.566 | 33.713 | 47.4% | 23568 | OK |
