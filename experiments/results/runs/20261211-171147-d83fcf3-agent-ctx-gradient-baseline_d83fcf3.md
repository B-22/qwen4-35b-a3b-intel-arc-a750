# Unified Multi-Context & Agent Benchmark (baseline_d83fcf3)

- Timestamp: `2026-12-11T17:11:47`
- Git SHA: `d83fcf3`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 647.10 | 73.40 | 84.2% | 1.784 | 23.295 | 81.2% | 22901 | OK |
| ctx_16k | 16384 | 1798.60 | 68.80 | 77.8% | 1.812 | 24.021 | 78.8% | 23927 | OK |
| ctx_32k | 32768 | 1788.88 | 68.47 | 79.6% | 1.838 | 24.296 | 78.9% | 24349 | OK |
| ctx_64k | 65536 | 1791.89 | 68.67 | 84.2% | 1.885 | 24.928 | 76.0% | 25066 | OK |
| ctx_125k | 128000 | 1675.47 | 66.46 | 81.6% | 1.972 | 25.340 | 78.4% | 25697 | OK |
