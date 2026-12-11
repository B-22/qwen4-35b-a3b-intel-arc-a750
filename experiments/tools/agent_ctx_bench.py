#!/usr/bin/env python3
"""Unified multi-context (4K-128K) and real Agent workload benchmark runner for Qwen4-35B-A3B SYCL.

Features:
- Exclusive GPU flock (/tmp/a750-gpu.lock, shared with gpu_bench.py; override via --lock-path).
- Optional systemd service stop/restore (--no-service-control / --restore-service).
- Unified exact-token-count context gradient (4K, 16K, 32K, 64K, 128K) via one-shot cached
  seed tokenization with qwen4_engine, ensuring identical token counts across runs & branches.
- Realistic self-contained multi-turn tool-call Agent prompt (agent_multiturn).
- Real Agent request log replay from /mnt/models/linux/cache/qwen4/requests/details/
  (privacy-safe: never logs or persists prompt/response content).
- Parses exact prompt tokens, prefill tok/s, decode tok/s, MTP acceptance %, draft ms/step,
  verify ms/step, MoE hit %, VRAM breakdown, and RSS/HWM, saving JSON + Markdown table to
  experiments/results/runs/.
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_PATH = Path("/tmp/a750-gpu.lock")
RUNS_DIR = ROOT / "experiments" / "results" / "runs"
CACHE_DIR = ROOT / "experiments" / "results" / "cache"
REQUESTS_DETAILS_DIR = Path("/mnt/models/linux/cache/qwen4/requests/details")
DEFAULT_MODEL = "/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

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
    "LD_LIBRARY_PATH": (
        "/opt/intel/oneapi/tcm/1.5/lib:"
        "/opt/intel/oneapi/umf/1.1/lib:"
        "/opt/intel/oneapi/tcm/1.5/env/../lib:"
        "/opt/intel/oneapi/tbb/2023.0/env/../lib/intel64/gcc4.8:"
        "/opt/intel/oneapi/mkl/2026.0/lib:"
        "/opt/intel/oneapi/debugger/2026.0/opt/debugger/lib:"
        "/opt/intel/oneapi/compiler/2026.0/lib"
    ),
}

DEFAULT_GRADIENT_CTXS = [4096, 16384, 32768, 65536, 128000]
DEFAULT_REPLAY_BUCKETS = [4096, 16384, 32768, 65536]


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def stop_service_for_gpu():
    subprocess.run(["systemctl", "--user", "stop", "qwen4-a750.service"], check=False)
    for _ in range(15):
        out = subprocess.run(["pgrep", "-f", "qwen4_server"], capture_output=True, text=True, errors="replace")
        if out.returncode != 0:
            return
        time.sleep(0.5)
    raise RuntimeError("qwen4_server still running after systemctl stop!")


def start_service():
    subprocess.run(["systemctl", "--user", "start", "qwen4-a750.service"], check=False)


def parse_engine_output(output: str) -> dict:
    res: dict = {}
    m_in = re.search(r"INPUT_TOKENS \((\d+)\):", output)
    if m_in:
        res["input_tokens"] = int(m_in.group(1))

    m_stats = re.search(
        r"STATS: backend=(\w+)\s+load=([\d.]+)s\s+gpu_init=([\d.]+)s\s+"
        r"prefill=(\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)\s+"
        r"decode=(\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)\s+"
        r"RSS=(\d+) MB\s+HWM=(\d+) MB",
        output,
    )
    if m_stats:
        res.update(
            {
                "backend": m_stats.group(1),
                "load_s": float(m_stats.group(2)),
                "gpu_init_s": float(m_stats.group(3)),
                "prefill_tokens": int(m_stats.group(4)),
                "prefill_s": float(m_stats.group(5)),
                "prefill_tok_s": float(m_stats.group(6)),
                "decode_tokens": int(m_stats.group(7)),
                "decode_s": float(m_stats.group(8)),
                "decode_tok_s": float(m_stats.group(9)),
                "rss_mb": int(m_stats.group(10)),
                "hwm_mb": int(m_stats.group(11)),
            }
        )
    else:
        m_fb = re.search(
            r"prefill=(\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)\s+"
            r"decode=(\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)",
            output,
        )
        if m_fb:
            res.update(
                {
                    "prefill_tokens": int(m_fb.group(1)),
                    "prefill_s": float(m_fb.group(2)),
                    "prefill_tok_s": float(m_fb.group(3)),
                    "decode_tokens": int(m_fb.group(4)),
                    "decode_s": float(m_fb.group(5)),
                    "decode_tok_s": float(m_fb.group(6)),
                }
            )

    m_vram = re.search(
        r"VRAM=(\d+) MB \(dense=(\d+),state=(\d+),cache=(\d+),slots=(\d+)\)", output
    )
    if m_vram:
        res["vram"] = {
            "total_mb": int(m_vram.group(1)),
            "dense_mb": int(m_vram.group(2)),
            "state_mb": int(m_vram.group(3)),
            "cache_mb": int(m_vram.group(4)),
            "slots": int(m_vram.group(5)),
        }

    m_moe = re.search(
        r"MoE hits=(\d+)/(\d+) \(([\d.]+)%\)\s+promo=(\d+)\s+prefill_gpu=(\d+)\s+cpu=(\d+)",
        output,
    )
    if m_moe:
        res["moe"] = {
            "hits": int(m_moe.group(1)),
            "lookups": int(m_moe.group(2)),
            "hit_pct": float(m_moe.group(3)),
            "promo": int(m_moe.group(4)),
            "prefill_gpu": int(m_moe.group(5)),
            "cpu": int(m_moe.group(6)),
        }

    m_mtp = re.search(
        r"MTP: drafted=(\d+) accepted=(\d+) rejected=(\d+) acceptance=([\d.]+)% "
        r"draft=([\d.]+)s verify=([\d.]+)s",
        output,
    )
    if m_mtp:
        drafted = int(m_mtp.group(1))
        draft_s = float(m_mtp.group(5))
        verify_s = float(m_mtp.group(6))
        res["mtp"] = {
            "drafted": drafted,
            "accepted": int(m_mtp.group(2)),
            "rejected": int(m_mtp.group(3)),
            "acceptance_pct": float(m_mtp.group(4)),
            "draft_s": draft_s,
            "verify_s": verify_s,
            "draft_ms_step": round(draft_s * 1000.0 / drafted, 3) if drafted > 0 else 0.0,
            "verify_ms_step": round(verify_s * 1000.0 / drafted, 3) if drafted > 0 else 0.0,
        }

    m_pf = re.search(
        r"PREFILL PROFILE .*?: (.+?) \| SUM=([\d.]+) ms \(([\d.]+) tok/s\)", output
    )
    if m_pf:
        res["prefill_profile_sum_ms"] = float(m_pf.group(2))
        res["prefill_profile_tok_s"] = float(m_pf.group(3))
        res["prefill_profile_ms"] = {
            k: float(v) for k, v in re.findall(r"([a-z_]+)=([\d.]+)", m_pf.group(1))
        }

    return res


def extract_input_tokens(output: str) -> list[int]:
    m = re.search(r"INPUT_TOKENS \(\d+\):\s*([0-9,]+)", output)
    if not m:
        raise RuntimeError("Failed to parse INPUT_TOKENS from qwen4_engine output")
    return [int(x) for x in m.group(1).split(",") if x]


def build_agent_seed_parts() -> dict[str, str]:
    """Deterministic multi-turn coding Agent seed parts derived from repo source files."""
    def read_slice(rel: str, start: int, length: int) -> str:
        p = ROOT / rel
        if p.exists():
            txt = p.read_text(errors="replace")
            return txt[start : start + length]
        return f"// synthetic placeholder for {rel}\n" * 60

    header = (
        "<|im_start|>system\n"
        "You are an expert C++20/SYCL GPU performance engineer optimizing a 35B MoE + GDN + QSA "
        "inference engine on Intel Arc A750 (Xe-HPG, 28 Xe-cores, 8GB GDDR6). "
        "Available tools: read_file(path, start, end), grep_search(pattern, path), "
        "run_bench(cmd), edit_file(path, diff).\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Inspect the long-context QSA sparse decode attention, radix top-k selection, host KV cache "
        "fill, and GDN recurrent kernel. Identify the exact bottlenecks from 4K to 128K context and "
        "propose concrete SYCL kernel optimizations.\n"
        "<|im_end|>\n"
    )

    turn_a = (
        "<|im_start|>assistant\n"
        '<tool_call>{"name": "read_file", "arguments": {"path": "src/qsa_dec_i8.hpp", "start": 1, "end": 120}}</tool_call>\n'
        "<|im_end|>\n"
        "<|im_start|>tool\n"
        "<tool_response>\n"
        + read_slice("src/qsa_dec_i8.hpp", 0, 3200)
        + "\n</tool_response>\n<|im_end|>\n"
    )

    turn_b = (
        "<|im_start|>assistant\n"
        '<tool_call>{"name": "read_file", "arguments": {"path": "src/qsa_sparse_gpu.hpp", "start": 295, "end": 460}}</tool_call>\n'
        "<|im_end|>\n"
        "<|im_start|>tool\n"
        "<tool_response>\n"
        + read_slice("src/qsa_sparse_gpu.hpp", 12000, 3200)
        + "\n</tool_response>\n<|im_end|>\n"
    )

    turn_c = (
        "<|im_start|>assistant\n"
        '<tool_call>{"name": "read_file", "arguments": {"path": "src/qsa_sparse_gpu.hpp", "start": 1270, "end": 1395}}</tool_call>\n'
        "<|im_end|>\n"
        "<|im_start|>tool\n"
        "<tool_response>\n"
        + read_slice("src/qsa_sparse_gpu.hpp", 54000, 3200)
        + "\n</tool_response>\n<|im_end|>\n"
    )

    turn_d = (
        "<|im_start|>assistant\n"
        '<tool_call>{"name": "read_file", "arguments": {"path": "src/gpu_kernels.hpp", "start": 3115, "end": 3280}}</tool_call>\n'
        "<|im_end|>\n"
        "<|im_start|>tool\n"
        "<tool_response>\n"
        + read_slice("src/gpu_kernels.hpp", 132000, 3200)
        + "\n</tool_response>\n<|im_end|>\n"
    )

    suffix = (
        "<|im_start|>user\n"
        "Based on all the kernel code above, provide a concise technical optimization plan covering: "
        "(1) QSA radix top-512 collective reduction at 64K-128K, "
        "(2) host KV cache set-conflict avoidance when KV overflows VRAM, and "
        "(3) GDN recurrent state FP16 vs BF16 storage tradeoffs. Include exact C++/SYCL pseudocode.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    return {
        "header": header,
        "turn_a": turn_a,
        "turn_b": turn_b,
        "turn_c": turn_c,
        "turn_d": turn_d,
        "suffix": suffix,
    }


def load_or_build_seed_tokens(engine_bin: Path, model: str, env: dict) -> dict[str, list[int]]:
    """Tokenize each Agent seed part once via qwen4_engine and cache exact token IDs."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    parts = build_agent_seed_parts()
    digest = hashlib.sha256(
        json.dumps(parts, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    cache_file = CACHE_DIR / f"agent_seed_tokens_{digest}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    tokenized: dict[str, list[int]] = {}
    for key, text in parts.items():
        with tempfile.NamedTemporaryFile("w", suffix=f"_{key}.txt", delete=False) as tf:
            tf.write(text)
            tf_path = tf.name
        try:
            cmd = [
                str(engine_bin),
                "--device", "gpu",
                "--model", model,
                "--prompt-file", tf_path,
                "--max-ctx", "8192",
                "--n-batch", "4096",
                "--n-predict", "0",
            ]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
            if p.returncode != 0:
                raise RuntimeError(
                    f"Seed tokenization failed for {key} (rc={p.returncode}): {p.stderr[-500:]}"
                )
            tokenized[key] = extract_input_tokens(p.stdout + "\n" + p.stderr)
        finally:
            if os.path.exists(tf_path):
                os.unlink(tf_path)

    cache_file.write_text(json.dumps(tokenized))
    return tokenized


def assemble_exact_tokens(seed_tokens: dict[str, list[int]], target_tokens: int) -> list[int]:
    """Assemble an exact-length realistic multi-turn Agent token sequence."""
    hdr = seed_tokens["header"]
    suf = seed_tokens["suffix"]
    turns = [
        seed_tokens["turn_a"],
        seed_tokens["turn_b"],
        seed_tokens["turn_c"],
        seed_tokens["turn_d"],
    ]
    if target_tokens <= len(hdr) + len(suf):
        raise ValueError(
            f"target_tokens ({target_tokens}) must exceed header+suffix ({len(hdr)+len(suf)})"
        )
    need_body = target_tokens - len(hdr) - len(suf)
    body: list[int] = []
    idx = 0
    while len(body) < need_body:
        chunk = turns[idx % len(turns)]
        rem = need_body - len(body)
        if len(chunk) <= rem:
            body.extend(chunk)
        else:
            body.extend(chunk[:rem])
        idx += 1
    out = hdr + body + suf
    assert len(out) == target_tokens
    return out


def select_real_agent_requests(buckets: list[int]) -> list[dict]:
    """Pick closest clean, non-truncated text requests from /mnt/models/linux/cache/qwen4/requests/details/."""
    if not REQUESTS_DETAILS_DIR.exists():
        return []
    candidates = []
    for p in sorted(REQUESTS_DETAILS_DIR.glob("*.json")):
        try:
            obj = json.loads(p.read_text())
        except Exception:
            continue
        if obj.get("has_error") or obj.get("has_vision") or obj.get("input_truncated"):
            continue
        pt = obj.get("prompt_tokens") or 0
        inp = obj.get("input") or ""
        if pt < 1024 or not inp:
            continue
        candidates.append(
            {
                "id": obj.get("id", p.stem),
                "path": str(p),
                "logged_prompt_tokens": int(pt),
                "logged_decode_tps": float(obj.get("decode_tps") or 0.0),
                "logged_prefill_tps": float(obj.get("prefill_tps") or 0.0),
            }
        )
    if not candidates:
        return []

    chosen = []
    used_ids = set()
    for target in buckets:
        avail = [c for c in candidates if c["id"] not in used_ids]
        if not avail:
            break
        best = min(avail, key=lambda c: abs(c["logged_prompt_tokens"] - target))
        used_ids.add(best["id"])
        chosen.append({"target_bucket": target, **best})
    return chosen


def run_single_case(
    engine_bin: Path,
    model: str,
    env: dict,
    max_ctx: int,
    n_batch: int,
    n_predict: int,
    use_mtp: bool,
    use_profile: bool,
    tokens: list[int] | None = None,
    prompt_text: str | None = None,
) -> tuple[int, dict, float]:
    tmp_path = None
    try:
        cmd = [
            str(engine_bin),
            "--device", "gpu",
            "--model", model,
            "--max-ctx", str(max_ctx),
            "--n-batch", str(n_batch),
            "--n-predict", str(n_predict),
        ]
        if use_mtp:
            cmd.append("--mtp")
        if use_profile:
            cmd.append("--profile")

        if tokens is not None:
            with tempfile.NamedTemporaryFile("w", suffix=".tokens", delete=False) as tf:
                tf.write(",".join(str(t) for t in tokens))
                tmp_path = tf.name
            cmd += ["--tokens-file", tmp_path]
        elif prompt_text is not None:
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
                tf.write(prompt_text)
                tmp_path = tf.name
            cmd += ["--prompt-file", tmp_path]
        else:
            raise ValueError("Either tokens or prompt_text must be provided")

        t0 = time.monotonic()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
        wall_s = round(time.monotonic() - t0, 3)
        combined = p.stdout + "\n" + p.stderr
        metrics = parse_engine_output(combined)
        if p.returncode != 0:
            metrics["error_tail"] = combined[-600:]
        return p.returncode, metrics, wall_s
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def format_markdown_table(record: dict) -> str:
    lines = [
        f"# Unified Multi-Context & Agent Benchmark ({record['tag']})",
        "",
        f"- Timestamp: `{record['timestamp']}`",
        f"- Git SHA: `{record['git_sha']}`",
        f"- Model: `{record['model']}`",
        f"- Flags: `--mtp={record['mtp']} --max-ctx {record['max_ctx']} --n-batch {record['n_batch']} --n-predict {record['n_predict']}`",
        f"- Extra Env: `{json.dumps(record['extra_env'])}`",
        "",
        "| Case | Prompt Tok | Prefill tok/s | Decode tok/s | MTP Acc % | Draft ms/step | Verify ms/step | MoE Hit % | RSS MB | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in record["results"]:
        m = r.get("metrics", {})
        mtp = m.get("mtp", {})
        moe = m.get("moe", {})
        pt = m.get("prefill_tokens", m.get("input_tokens", 0))
        pf = m.get("prefill_tok_s", 0.0)
        dec = m.get("decode_tok_s", 0.0)
        acc = mtp.get("acceptance_pct", 0.0)
        dms = mtp.get("draft_ms_step", 0.0)
        vms = mtp.get("verify_ms_step", 0.0)
        mhit = moe.get("hit_pct", 0.0)
        rss = m.get("rss_mb", 0)
        st = "OK" if r["returncode"] == 0 else f"ERR({r['returncode']})"
        lines.append(
            f"| {r['name']} | {pt} | {pf:.2f} | {dec:.2f} | {acc:.1f}% | {dms:.3f} | {vms:.3f} | {mhit:.1f}% | {rss} | {st} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Unified 4K-128K + Real Agent SYCL benchmark runner")
    ap.add_argument(
        "--suite",
        choices=["gradient", "agent_multiturn", "agent_replay", "all"],
        default="gradient",
        help="Benchmark suite to run",
    )
    ap.add_argument(
        "--contexts",
        default=",".join(str(x) for x in DEFAULT_GRADIENT_CTXS),
        help="Comma-separated exact prompt token counts for gradient suite (default: 4096,16384,32768,65536,128000)",
    )
    ap.add_argument(
        "--replay-buckets",
        default=",".join(str(x) for x in DEFAULT_REPLAY_BUCKETS),
        help="Comma-separated target prompt token buckets for agent_replay",
    )
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--n-batch", type=int, default=24576)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--engine", default=str(ROOT / "build/sycl/qwen4_engine"))
    ap.add_argument("--lock-path", default=str(DEFAULT_LOCK_PATH))
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--extra-env", action="append", default=[], help="KEY=VAL")
    ap.add_argument("--tag", default="ctx_bench")
    ap.add_argument("--no-service-control", action="store_true", help="Do not stop/start qwen4-a750.service")
    ap.add_argument("--restore-service", action="store_true", help="Restart qwen4-a750.service after completion")
    args = ap.parse_args()

    engine_bin = Path(args.engine)
    if not engine_bin.exists():
        print(f"ERROR: engine binary not found: {engine_bin}", file=sys.stderr)
        sys.exit(2)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(BASE_ENV)
    extra_dict = {}
    for kv in args.extra_env:
        k, v = kv.split("=", 1)
        env[k] = v
        extra_dict[k] = v

    results = []
    lock_path = Path(args.lock_path)
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if not args.no_service_control:
                stop_service_for_gpu()

            if args.suite in ("gradient", "all"):
                ctxs = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
                seed_tokens = load_or_build_seed_tokens(engine_bin, args.model, env)
                for tgt in ctxs:
                    eff_max_ctx = max(args.max_ctx, tgt + args.n_predict + 256)
                    toks = assemble_exact_tokens(seed_tokens, tgt)
                    label = f"ctx_{tgt // 1024}k" if tgt % 1024 == 0 else f"ctx_{tgt}"
                    print(f"[RUN] {label} (exact {tgt} tok, max_ctx={eff_max_ctx}, n_predict={args.n_predict})...", flush=True)
                    rc, metrics, wall_s = run_single_case(
                        engine_bin, args.model, env, eff_max_ctx, args.n_batch,
                        args.n_predict, not args.no_mtp, args.profile, tokens=toks,
                    )
                    results.append(
                        {
                            "name": label,
                            "kind": "gradient",
                            "target_tokens": tgt,
                            "returncode": rc,
                            "wall_s": wall_s,
                            "metrics": metrics,
                        }
                    )

            if args.suite in ("agent_multiturn", "all"):
                parts = build_agent_seed_parts()
                prompt = (
                    parts["header"]
                    + parts["turn_a"]
                    + parts["turn_b"]
                    + parts["turn_c"]
                    + parts["turn_d"]
                    + parts["suffix"]
                )
                print(f"[RUN] agent_multiturn (n_predict={args.n_predict})...", flush=True)
                rc, metrics, wall_s = run_single_case(
                    engine_bin, args.model, env, args.max_ctx, args.n_batch,
                    args.n_predict, not args.no_mtp, args.profile, prompt_text=prompt,
                )
                results.append(
                    {
                        "name": "agent_multiturn",
                        "kind": "agent_multiturn",
                        "returncode": rc,
                        "wall_s": wall_s,
                        "metrics": metrics,
                    }
                )

            if args.suite in ("agent_replay", "all"):
                buckets = [int(x.strip()) for x in args.replay_buckets.split(",") if x.strip()]
                selected = select_real_agent_requests(buckets)
                for item in selected:
                    obj = json.loads(Path(item["path"]).read_text())
                    prompt = obj.get("input", "")
                    eff_max_ctx = max(args.max_ctx, item["logged_prompt_tokens"] + args.n_predict + 1024)
                    label = f"replay_{item['target_bucket'] // 1024}k_{item['id'][-8:]}"
                    print(
                        f"[RUN] {label} (logged_pt={item['logged_prompt_tokens']}, max_ctx={eff_max_ctx})...",
                        flush=True,
                    )
                    rc, metrics, wall_s = run_single_case(
                        engine_bin, args.model, env, eff_max_ctx, args.n_batch,
                        args.n_predict, not args.no_mtp, args.profile, prompt_text=prompt,
                    )
                    results.append(
                        {
                            "name": label,
                            "kind": "agent_replay",
                            "request_id": item["id"],
                            "target_bucket": item["target_bucket"],
                            "logged_prompt_tokens": item["logged_prompt_tokens"],
                            "logged_server_decode_tps": item["logged_decode_tps"],
                            "returncode": rc,
                            "wall_s": wall_s,
                            "metrics": metrics,
                        }
                    )
        finally:
            if not args.no_service_control and args.restore_service:
                start_service()

    now = datetime.now()
    sha = git_sha()
    record = {
        "timestamp": now.isoformat(timespec="seconds"),
        "git_sha": sha,
        "suite": args.suite,
        "tag": args.tag,
        "model": args.model,
        "mtp": not args.no_mtp,
        "max_ctx": args.max_ctx,
        "n_batch": args.n_batch,
        "n_predict": args.n_predict,
        "extra_env": extra_dict,
        "results": results,
    }
    stem = f"{now.strftime('%Y%m%d-%H%M%S')}-{sha}-agent-ctx-{args.suite}-{args.tag}"
    json_out = RUNS_DIR / f"{stem}.json"
    md_out = RUNS_DIR / f"{stem}.md"
    json_out.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    md_text = format_markdown_table(record)
    md_out.write_text(md_text)
    print("\n" + md_text)
    print(f"Saved JSON -> {json_out}")
    print(f"Saved MD   -> {md_out}")

    if any(r["returncode"] != 0 for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
