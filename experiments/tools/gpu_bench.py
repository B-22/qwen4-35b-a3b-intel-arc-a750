#!/usr/bin/env python3
"""Unified A750 GPU benchmark runner with exclusive flock lock and raw result archiving."""
import argparse, fcntl, json, os, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = Path("/tmp/a750-gpu.lock")
RUNS_DIR = ROOT / "experiments" / "results" / "runs"
MODEL = "/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

BASE_ENV = {
    "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu",
    "SYCL_CACHE_PERSISTENT": "1",
    "UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0",
    "UR_L0_USE_COPY_ENGINE": "1",
    "UR_L0_BATCH_SIZE": "64",
    "QWEN4_MTP_PRELOAD": "1",
    "QWEN4_LM_HEAD_Q4": "1",
    "QWEN4_KV_V4": "1",
    "QWEN4_QSA_CHUNK": "256",
    "QWEN4_KV_GROW_MAX_PAGES": "4",
    "QWEN4_QSA_HCACHE_BLOCKS": "2048",
    "QWEN4_PF_STREAM_THRESH": "0",
    "QWEN4_PF_PACK_THREADS": "3",
    "QWEN4_EXPERT_PROFILE": "/home/a750/.cache/qwen4/expert-profile.bin",
    "QWEN4_PLE_PATH": "/mnt/models/linux/models/engram/Qwen4-35B-A3B-engram-BF16.gguf_file",
    "QWEN4_PLE_IO": "direct",
    "LD_LIBRARY_PATH": "/opt/intel/oneapi/tcm/1.5/lib:/opt/intel/oneapi/umf/1.1/lib:/opt/intel/oneapi/tcm/1.5/env/../lib:/opt/intel/oneapi/tbb/2023.0/env/../lib/intel64/gcc4.8:/opt/intel/oneapi/mkl/2026.0/lib:/opt/intel/oneapi/debugger/2026.0/opt/debugger/lib:/opt/intel/oneapi/compiler/2026.0/lib:/opt/intel/oneapi/compiler/2026.0/lib",
}

def git_sha():
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()

def ensure_exclusive_gpu():
    subprocess.run(["systemctl", "--user", "stop", "qwen4-a750.service"], check=False)
    for _ in range(10):
        out = subprocess.run(["pgrep", "-f", "qwen4_server"], capture_output=True, text=True)
        if out.returncode != 0:
            return
        time.sleep(0.5)
    raise RuntimeError("qwen4_server still running after stop!")

def parse_stats(output: str):
    res = {}
    m = re.search(r"prefill=(\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)\s+decode=(\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)", output)
    if m:
        res.update({
            "prefill_tokens": int(m.group(1)), "prefill_s": float(m.group(2)), "prefill_tok_s": float(m.group(3)),
            "decode_tokens": int(m.group(4)), "decode_s": float(m.group(5)), "decode_tok_s": float(m.group(6)),
        })
    m2 = re.search(r"MTP: drafted=(\d+) accepted=(\d+) rejected=(\d+) acceptance=([\d.]+)% draft=([\d.]+)s verify=([\d.]+)s", output)
    if m2:
        res["mtp"] = {"drafted": int(m2.group(1)), "accepted": int(m2.group(2)), "acceptance_pct": float(m2.group(4)), "draft_s": float(m2.group(5)), "verify_s": float(m2.group(6))}
    m3 = re.search(r"PREFILL PROFILE .*?: (.+?) \| SUM=([\d.]+) ms \(([\d.]+) tok/s\)", output)
    if m3:
        res["profile_sum_ms"] = float(m3.group(2))
        res["profile_tok_s"] = float(m3.group(3))
        res["profile_breakdown_ms"] = {k: float(v) for k, v in re.findall(r"([a-z_]+)=([\d.]+)", m3.group(1))}
    m4 = re.search(r"GENERATED_TEXT:\s*(.*)", output)
    if m4:
        res["generated_text"] = m4.group(1)[:200]
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["256_decode", "15k_needle", "16k_cpp", "custom"], required=True)
    ap.add_argument("--extra-env", action="append", default=[], help="KEY=VAL")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--restore-service", action="store_true")
    args = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        ensure_exclusive_gpu()
        env = os.environ.copy()
        env.update(BASE_ENV)
        extra_dict = {}
        for kv in args.extra_env:
            k, v = kv.split("=", 1)
            env[k] = v
            extra_dict[k] = v

        cmd = [str(ROOT / "build/sycl/qwen4_engine"), "--device", "gpu", "--model", MODEL, "--mtp"]
        tmp_prompt = None
        if args.suite == "256_decode":
            cmd += ["--prompt", "Write a complete C++ implementation of an LRU cache with O(1) get and put operations, including detailed comments and a main() test.", "--n-predict", "256"]
        elif args.suite == "15k_needle":
            body = (ROOT / "src/gpu_backend.cpp").read_text()[:52000]
            tmp_prompt = Path("/tmp/gpu_bench_needle15k.txt")
            tmp_prompt.write_text(body[:26000] + "\n// SECRET_AUDIT_CODE: ALPHA-7749-ZETA\n" + body[26000:] + "\n\nQuestion: What is the exact SECRET_AUDIT_CODE mentioned in the comment above? Answer with only the code.\nAnswer:")
            cmd += ["--prompt-file", str(tmp_prompt), "--n-batch", "24576", "--n-predict", "20"]
        elif args.suite == "16k_cpp":
            body = (ROOT / "src/gpu_backend.cpp").read_text()[:56000]
            tmp_prompt = Path("/tmp/gpu_bench_16k.txt")
            tmp_prompt.write_text(body + "\n\nSummarize the architecture in 3 bullet points.\n")
            cmd += ["--prompt-file", str(tmp_prompt), "--n-batch", "24576", "--n-predict", "16"]
        if args.profile:
            cmd.append("--profile")

        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if tmp_prompt and tmp_prompt.exists():
            tmp_prompt.unlink()
        combined = p.stdout + "\n" + p.stderr
        parsed = parse_stats(combined)
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "git_sha": git_sha(),
            "suite": args.suite,
            "tag": args.tag,
            "extra_env": extra_dict,
            "returncode": p.returncode,
            "metrics": parsed,
        }
        out_file = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{record['git_sha']}-{args.suite}-{args.tag}.json"
        out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        print(json.dumps(record, indent=2, ensure_ascii=False))
        print(f"Saved -> {out_file}")
        if args.restore_service:
            subprocess.run(["systemctl", "--user", "start", "qwen4-a750.service"], check=False)
        sys.exit(p.returncode)

if __name__ == "__main__":
    main()
