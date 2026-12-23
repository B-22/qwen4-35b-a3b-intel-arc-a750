# Unified Multi-Context & Agent Benchmark (i915-upstream-44cbf14-sameenv-b512)

- Timestamp: `2026-12-21T19:38:08`
- Git SHA: `2a9c902`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 512 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 407.04 | 62.02 | 47.1% | 1.770 | 21.943 | 75.5% | 19291 | OK |
| ctx_16k | 16384 | 623.19 | 71.37 | 70.7% | 1.800 | 22.107 | 69.5% | 19935 | OK |
| ctx_32k | 32768 | 634.12 | 88.05 | 88.2% | 1.838 | 19.529 | 82.1% | 20384 | OK |
| ctx_64k | 65536 | 605.03 | 65.36 | 69.3% | 1.907 | 23.853 | 66.3% | 21180 | OK |
| ctx_72939 | 72939 | 597.21 | 70.76 | 78.9% | 1.887 | 23.211 | 66.3% | 21289 | OK |
