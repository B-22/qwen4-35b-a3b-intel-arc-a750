# Unified Multi-Context & Agent Benchmark (xe-phaseA-u64uc-l1l3)

- Timestamp: `2026-12-22T00:15:52`
- Git SHA: `2a9c902`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 607.17 | 78.03 | 91.0% | 1.821 | 22.657 | 75.5% | 23557 | OK |
| ctx_16k | 16384 | 1939.08 | 80.71 | 95.4% | 1.831 | 22.154 | 76.9% | 23950 | OK |
| ctx_32k | 32768 | 1910.17 | 77.41 | 84.1% | 1.826 | 21.754 | 81.2% | 24373 | OK |
| ctx_64k | 65536 | 1912.37 | 79.68 | 93.9% | 1.894 | 22.439 | 77.9% | 25085 | OK |
| ctx_72939 | 72939 | 1923.29 | 77.32 | 82.9% | 1.886 | 21.757 | 82.7% | 25180 | OK |
