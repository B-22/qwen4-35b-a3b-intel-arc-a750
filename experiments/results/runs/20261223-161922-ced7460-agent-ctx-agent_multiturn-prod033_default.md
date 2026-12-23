# Unified Multi-Context & Agent Benchmark (prod033_default)

- Timestamp: `2026-12-23T16:19:22`
- Git SHA: `ced7460`
- Model: `/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Flags: `--mtp=True --max-ctx 131072 --n-batch 24576 --n-predict 256`
- Extra Env: `{}`

| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| agent_multiturn | 4756 | 1390.13 | 74.17 | 81.6% | 1.766 | 22.702 | 78.9% | 23613 | OK |
