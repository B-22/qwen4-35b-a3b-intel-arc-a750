# Unified Multi-Context & Agent Benchmark (xe-phaseB-real-q4h-sl2-gdnfp16)

- Timestamp: `2026-12-22T00:35:29`
- Git SHA: `2a9c902`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 128`
- Extra Env: `{"QWEN4_MTP_SHORTLIST": "2", "QWEN4_LM_HEAD_Q4": "1", "QWEN4_GDN_FP16": "1"}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ctx_4k | 4096 | 1511.18 | 77.63 | 86.8% | 1.309 | 22.544 | 74.5% | 23569 | OK |
| ctx_16k | 16384 | 1921.69 | 74.63 | 74.0% | 1.315 | 21.849 | 79.1% | 23951 | OK |
| ctx_32k | 32768 | 1907.72 | 81.86 | 91.0% | 1.358 | 21.970 | 79.0% | 24376 | OK |
| ctx_64k | 65536 | 1919.76 | 78.62 | 89.6% | 1.388 | 22.493 | 77.0% | 25082 | OK |
| ctx_72939 | 72939 | 1921.47 | 76.79 | 76.4% | 1.361 | 21.444 | 83.3% | 25184 | OK |
