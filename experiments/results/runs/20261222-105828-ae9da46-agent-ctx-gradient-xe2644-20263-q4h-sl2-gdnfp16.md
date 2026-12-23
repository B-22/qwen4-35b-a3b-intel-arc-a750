# Unified Multi-Context & Agent Benchmark (xe2644-20263-q4h-sl2-gdnfp16)

- Timestamp: `2026-12-22T10:58:28`
- Git SHA: `ae9da46`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{"QWEN4_MTP_SHORTLIST": "2", "QWEN4_LM_HEAD_Q4": "1", "QWEN4_GDN_FP16": "1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1411.19 | 76.32 | 89.6% | 1.358 | 23.269 | 76.2% | 23576 | OK |
| ctx_16k | 16384 | 1949.50 | 78.01 | 92.4% | 1.379 | 23.030 | 78.8% | 23945 | OK |
| ctx_32k | 32768 | 1927.30 | 75.49 | 85.5% | 1.377 | 23.188 | 78.4% | 24362 | OK |
| ctx_64k | 65536 | 1937.94 | 74.62 | 88.2% | 1.456 | 23.765 | 79.1% | 25069 | OK |
| ctx_72939 | 72939 | 1942.94 | 75.91 | 85.5% | 1.420 | 23.014 | 81.0% | 25165 | OK |
