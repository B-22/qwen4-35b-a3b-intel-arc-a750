# Unified Multi-Context & Agent Benchmark (upstream-xe2644-20263-b3072)

- Timestamp: `2026-12-22T12:07:53`
- Git SHA: `ae9da46`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 3072 --n-predict 128`
- Extra Env: `{"QWEN4_SPLIT_PREFILL": "1", "QWEN4_QSA_CHUNK": "128", "QWEN4_MTP_SHORTLIST": "2", "QWEN4_PF_XMX_ROUTER": "1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_32k | 32768 | 915.64 | 80.59 | 69.3% | 0.933 | 19.880 | 73.7% | 20562 | OK |
| ctx_72939 | 72939 | 936.47 | 77.32 | 75.3% | 0.945 | 21.712 | 66.3% | 21435 | OK |
