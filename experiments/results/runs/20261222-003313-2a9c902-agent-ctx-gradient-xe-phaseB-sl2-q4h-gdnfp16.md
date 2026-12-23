# Unified Multi-Context & Agent Benchmark (xe-phaseB-sl2-q4h-gdnfp16)

- Timestamp: `2026-12-22T00:33:13`
- Git SHA: `2a9c902`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{"QWEN4_MTP_SHORTLIST": "2,QWEN4_LM_HEAD_Q4=1,QWEN4_GDN_FP16=1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_32k | 32768 | 1905.53 | 79.13 | 84.1% | 1.348 | 21.710 | 81.6% | 24376 | OK |
| ctx_64k | 65536 | 1915.08 | 77.27 | 84.1% | 1.391 | 22.203 | 79.1% | 25085 | OK |
| ctx_72939 | 72939 | 1918.56 | 78.76 | 82.9% | 1.414 | 21.800 | 81.5% | 25178 | OK |
