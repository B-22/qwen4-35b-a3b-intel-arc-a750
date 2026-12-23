# Unified Multi-Context & Agent Benchmark (i915-ours-no-uncached)

- Timestamp: `2026-12-21T23:15:06`
- Git SHA: `2a9c902`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 672.94 | 79.78 | 78.9% | 2.099 | 20.197 | 71.3% | 23562 | OK |
| ctx_16k | 16384 | 1910.37 | 80.32 | 75.3% | 2.110 | 19.699 | 75.2% | 23950 | OK |
| ctx_32k | 32768 | 1895.12 | 83.04 | 81.4% | 2.157 | 19.543 | 77.4% | 24385 | OK |
| ctx_64k | 65536 | 1906.80 | 80.77 | 84.1% | 2.232 | 20.420 | 74.7% | 25097 | OK |
| ctx_72939 | 72939 | 1909.48 | 32776.93 | 0.0% | 0.000 | 0.000 | 0.0% | 25184 | ERR(3) |
