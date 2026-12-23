# Unified Multi-Context & Agent Benchmark (i915-l1stage-dualarena)

- Timestamp: `2026-12-21T23:38:33`
- Git SHA: `2a9c902`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1376.97 | 69.98 | 84.1% | 2.391 | 23.754 | 77.4% | 23563 | OK |
| ctx_16k | 16384 | 1909.82 | 76.84 | 98.4% | 2.344 | 23.266 | 78.4% | 23951 | OK |
| ctx_32k | 32768 | 1890.94 | 73.50 | 89.6% | 2.373 | 23.254 | 80.3% | 24384 | OK |
| ctx_64k | 65536 | 1896.08 | 65.34 | 74.0% | 2.397 | 24.082 | 77.6% | 25092 | OK |
| ctx_72939 | 72939 | 1900.68 | 70.98 | 84.1% | 2.406 | 23.362 | 81.3% | 25196 | OK |
