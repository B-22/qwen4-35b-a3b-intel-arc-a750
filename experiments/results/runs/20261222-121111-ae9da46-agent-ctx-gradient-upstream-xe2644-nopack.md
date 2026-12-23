# Unified Multi-Context & Agent Benchmark (upstream-xe2644-nopack)

- Timestamp: `2026-12-22T12:11:11`
- Git SHA: `ae9da46`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 3072 --n-predict 64`
- Extra Env: `{"QWEN4_SPLIT_PREFILL": "1", "QWEN4_QSA_CHUNK": "128", "QWEN4_MTP_SHORTLIST": "2", "QWEN4_PF_XMX_ROUTER": "1", "QWEN4_NO_FAST": "gdnpack,outpack"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_32k | 32768 | 1004.03 | 63.87 | 56.1% | 0.976 | 23.439 | 56.6% | 20565 | OK |
