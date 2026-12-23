# Unified Multi-Context & Agent Benchmark (opt2-qsa-xor-half2-20261220)

- Timestamp: `2026-12-20T18:44:02`
- Git SHA: `d0fdbec`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1507.96 | 74.81 | 91.0% | 1.821 | 23.701 | 75.5% | 23565 | OK |
| ctx_16k | 16384 | 1779.28 | 72.08 | 89.6% | 1.851 | 24.284 | 73.8% | 23931 | OK |
| ctx_32k | 32768 | 1751.18 | 71.15 | 85.5% | 1.855 | 24.203 | 73.9% | 24351 | OK |
| ctx_64k | 65536 | 1725.78 | 68.93 | 81.4% | 1.900 | 24.243 | 75.8% | 25061 | OK |
