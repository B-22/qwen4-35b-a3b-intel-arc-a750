# Unified Multi-Context & Agent Benchmark (opt1-mtp-eh-input-q8-20261220)

- Timestamp: `2026-12-20T18:38:46`
- Git SHA: `40090bd`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1504.25 | 72.18 | 85.5% | 1.797 | 23.899 | 75.2% | 23565 | OK |
| ctx_16k | 16384 | 1783.02 | 72.55 | 91.0% | 1.881 | 24.433 | 73.6% | 23931 | OK |
| ctx_32k | 32768 | 1751.95 | 71.02 | 88.2% | 1.868 | 24.632 | 73.0% | 24350 | OK |
