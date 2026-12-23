# Unified Multi-Context & Agent Benchmark (xe-baseline-2a9c902)

- Timestamp: `2026-12-21T19:24:38`
- Git SHA: `2a9c902`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1320.03 | 74.68 | 77.8% | 1.792 | 22.000 | 78.9% | 23566 | OK |
| ctx_16k | 16384 | 1904.44 | 76.47 | 86.8% | 1.868 | 22.397 | 77.1% | 23953 | OK |
| ctx_32k | 32768 | 1905.04 | 79.48 | 88.2% | 1.868 | 21.809 | 81.2% | 24361 | OK |
| ctx_64k | 65536 | 1910.15 | 81.46 | 100.0% | 1.922 | 22.609 | 78.6% | 25082 | OK |
| ctx_72939 | 72939 | 1920.96 | 77.38 | 88.2% | 1.897 | 22.412 | 78.7% | 25172 | OK |
