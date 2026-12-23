# Unified Multi-Context & Agent Benchmark (i915-upstream-44cbf14-split3072-sameenv)

- Timestamp: `2026-12-21T19:41:45`
- Git SHA: `2a9c902`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 3072 --n-predict 128`
- Extra Env: `{"QWEN4_SPLIT_PREFILL": "1", "QWEN4_QSA_CHUNK": "128", "QWEN4_MTP_SHORTLIST": "2", "QWEN4_PF_XMX_ROUTER": "1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 877.99 | 67.65 | 64.1% | 1.013 | 23.231 | 64.1% | 19466 | OK |
| ctx_16k | 16384 | 980.29 | 73.43 | 75.3% | 1.055 | 22.808 | 65.9% | 20158 | OK |
| ctx_32k | 32768 | 993.77 | 92.14 | 89.6% | 1.060 | 19.269 | 79.8% | 20608 | OK |
| ctx_64k | 65536 | 931.17 | 70.97 | 74.0% | 1.096 | 23.233 | 67.0% | 21415 | OK |
| ctx_72939 | 72939 | 923.16 | 90.75 | 89.6% | 1.045 | 19.597 | 80.2% | 21498 | OK |
