# Unified Multi-Context & Agent Benchmark (test-esimd-gdnfp16-20261220)

- Timestamp: `2026-12-20T18:21:02`
- Git SHA: `40090bd`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{"QWEN4_ESIMD_MOE": "1", "QWEN4_GDN_FP16": "1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1407.84 | 70.67 | 80.3% | 1.831 | 23.662 | 76.2% | 23566 | OK |
| ctx_16k | 16384 | 1906.91 | 68.55 | 78.9% | 1.873 | 24.028 | 77.3% | 23929 | OK |
| ctx_32k | 32768 | 1874.67 | 68.12 | 85.5% | 1.870 | 25.348 | 70.2% | 24349 | OK |
