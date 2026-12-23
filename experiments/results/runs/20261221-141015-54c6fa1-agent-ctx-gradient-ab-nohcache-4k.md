# Unified Multi-Context & Agent Benchmark (ab-nohcache-4k)

- Timestamp: `2026-12-21T14:10:15`
- Git SHA: `54c6fa1`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{"QWEN4_ESIMD_MOE": "1", "QWEN4_NO_PF_HCACHE": "1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1407.34 | 51.78 | 88.2% | 1.559 | 34.507 | 42.9% | 23567 | OK |
