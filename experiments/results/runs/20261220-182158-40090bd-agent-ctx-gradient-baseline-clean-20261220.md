# Unified Multi-Context & Agent Benchmark (baseline-clean-20261220)

- Timestamp: `2026-12-20T18:21:58`
- Git SHA: `40090bd`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1504.99 | 70.95 | 81.4% | 1.829 | 23.586 | 77.8% | 23566 | OK |
| ctx_16k | 16384 | 1780.70 | 69.59 | 84.1% | 1.884 | 24.406 | 74.9% | 23930 | OK |
| ctx_32k | 32768 | 1752.86 | 70.51 | 88.2% | 1.882 | 24.794 | 73.2% | 24347 | OK |
