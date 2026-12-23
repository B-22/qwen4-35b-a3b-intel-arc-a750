#!/usr/bin/env python3
"""Regression test for PROD-034:
1. decode_uoff tail-prefill (n_tokens <= 4) buffer overflow / aliasing (a561dd2).
2. verify4 swap-parity alt graph, QSA first/third tail snapshot, and d_res_hc shift (d05495a).
3. launch_host_wait_add{,2,4}_f32 system-acquire fence ordering.

Default mode uses self-contained synthetic multi-turn tool-call conversations
(no user data required). Optional --replay-dir replays local request_store
details (e.g. resp-1798014660-{1..6}.json) for exact production verification.
"""
import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER_BIN = ROOT / "build/sycl/qwen4_server"
DEFAULT_MODEL = "/mnt/models/linux/models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
LOCK_PATH = Path("/tmp/qwen4-gpu-test.lock")

PROD_ENV = {
    "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu",
    "SYCL_CACHE_PERSISTENT": "1",
    "UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0",
    "UR_L0_USE_COPY_ENGINE": "1",
    "UR_L0_BATCH_SIZE": "64",
    "QWEN4_MTP_PRELOAD": "0",
    "QWEN4_LM_HEAD_Q4": "1",
    "QWEN4_KV_V4": "1",
    "QWEN4_QSA_CHUNK": "256",
    "QWEN4_KV_GROW_MAX_PAGES": "4",
    "QWEN4_QSA_HCACHE_BLOCKS": "2048",
    "QWEN4_PF_STREAM_THRESH": "0",
    "QWEN4_PF_PACK_THREADS": "3",
    "QWEN4_MTP_SHORTLIST": "2",
    "QWEN4_GDN_FP16": "1",
    "QWEN4_VRAM_RESERVE_MB": "240",
    "QWEN4_MTP_ADAPT_MARGIN": "8",
    "QWEN4_MTP_REPORT": "1",
    "OMP_NUM_THREADS": "6",
}
OPTIONAL_PROD_PATHS = {
    "QWEN4_PLE_PATH": "/mnt/models/linux/models/engram/Qwen4-35B-A3B-engram-BF16.gguf_file",
}

FORBIDDEN_LOG_PATTERNS = [
    "NaN-GUARD",
    "MTP-GUARD",
    "OUT_OF_DEVICE_MEMORY",
    "DEVICE_LOST",
    "malformed tool call",
    "ended without the expected tool call",
    "no finite token scores",
]

SYNTHETIC_TOOLS = [
    {
        "type": "function",
        "name": "list_dir",
        "description": "List files and directories inside a given path.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Directory path"}},
            "required": ["path"],
        },
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Read a text file from disk.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
    {
        "type": "function",
        "name": "write_file",
        "description": "Write contents to a file path.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "type": "function",
        "name": "grep_text",
        "description": "Search for a literal or regex pattern across files.",
        "parameters": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
            "required": ["pattern"],
        },
    },
]

SYNTHETIC_SYSTEM = (
    "You are a careful coding assistant working in a local repository. "
    "Follow tool schemas strictly and never invent missing arguments.\n"
    + (
        "Workspace rule note: keep edits minimal, verify outputs, preserve existing "
        "interfaces, inspect directory listings before modifying files, and summarize "
        "concrete evidence clearly. "
    )
    * 95
)


def ensure_exclusive_gpu() -> None:
    res = subprocess.run(["pgrep", "-x", "qwen4_server"], capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        raise RuntimeError(
            f"qwen4_server already running (PIDs: {res.stdout.strip()}); "
            "stop qwen4-a750.service first."
        )


def post_json(url: str, payload: dict, timeout: int = 180) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def wait_health(port: int, proc: subprocess.Popen, timeout_s: int = 90) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"server did not become healthy on port {port} within {timeout_s}s")


def run_synthetic_suite(port: int, rounds: int) -> list[str]:
    failures: list[str] = []
    chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    resp_url = f"http://127.0.0.1:{port}/v1/responses"
    chat_tools = [{"type": "function", "function": {k: v for k, v in t.items() if k != "type"}} for t in SYNTHETIC_TOOLS]

    for r in range(1, rounds + 1):
        # Turn 1: ~3.5K system prompt, non-tool short answer (warms prefix cache,
        # exercises mixed verify2/verify4 windows).
        t1_msgs = [
            {"role": "system", "content": SYNTHETIC_SYSTEM},
            {"role": "user", "content": f"Round {r}: reply with just the word READY."},
        ]
        st1, body1 = post_json(chat_url, {
            "model": "qwen4-35b-a3b",
            "messages": t1_msgs,
            "tools": chat_tools,
            "temperature": 0,
            "reasoning_effort": "low",
            "max_tokens": 64,
        })
        if st1 != 200:
            failures.append(f"synthetic r{r} t1 HTTP {st1}: {body1[:240]}")
            continue
        d1 = json.loads(body1)
        a1 = d1["choices"][0]["message"].get("content", "")

        # Turn 2: high prefix reuse + tiny tail prompt (n_tokens <= 4 triggers decode_uoff),
        # requesting a tool call via /v1/responses (same path as PROD-034).
        t2_input = [
            {"role": "system", "content": SYNTHETIC_SYSTEM},
            {"role": "user", "content": f"Round {r}: reply with just the word READY."},
            {"role": "assistant", "content": a1 or "READY"},
            {"role": "user", "content": "Use list_dir with path \"/tmp/project-demo\". After the tool returns, reply with only the listed entries."},
        ]
        st2, body2 = post_json(resp_url, {
            "model": "qwen4-35b-a3b",
            "input": t2_input,
            "tools": SYNTHETIC_TOOLS,
            "temperature": 0,
            "tool_choice": "required",
            "reasoning": {"effort": "high"},
            "max_output_tokens": 512,
        })
        if st2 != 200:
            failures.append(f"synthetic r{r} t2 HTTP {st2}: {body2[:240]}")
            continue
        d2 = json.loads(body2)
        fcalls = [it for it in d2.get("output", []) if it.get("type") == "function_call"]
        if not fcalls:
            failures.append(f"synthetic r{r} t2 missing function_call: {body2[:240]}")
            continue
        try:
            args = json.loads(fcalls[0].get("arguments", ""))
            if not isinstance(args, dict) or "path" not in args:
                failures.append(f"synthetic r{r} t2 bad tool args: {args!r}")
                continue
        except Exception as exc:
            failures.append(f"synthetic r{r} t2 invalid JSON args: {exc} raw={fcalls[0]!r}")
            continue

        # Turn 3: send tool output back and verify follow-up completes cleanly (exercises
        # state swap parity across verify2 rejection -> verify4).
        t3_input = t2_input + [
            {
                "type": "function_call",
                "call_id": fcalls[0].get("call_id", "call_1"),
                "name": fcalls[0]["name"],
                "arguments": fcalls[0]["arguments"],
            },
            {
                "type": "function_call_output",
                "call_id": fcalls[0].get("call_id", "call_1"),
                "output": "README.md\nsrc/\ntests/\n",
            },
            {"role": "user", "content": "OK"},
        ]
        st3, body3 = post_json(resp_url, {
            "model": "qwen4-35b-a3b",
            "input": t3_input,
            "tools": SYNTHETIC_TOOLS,
            "temperature": 0,
            "reasoning": {"effort": "low"},
            "max_output_tokens": 96,
        })
        if st3 != 200:
            failures.append(f"synthetic r{r} t3 HTTP {st3}: {body3[:240]}")
            continue
        print(f"[OK] synthetic round {r}/{rounds}: t1=200 t2=200({fcalls[0]['name']}) t3=200")
    return failures


def run_replay_suite(port: int, replay_dir: Path, prefix: str, t1t2_rounds: int, full_rounds: int) -> list[str]:
    failures: list[str] = []
    files = sorted(replay_dir.glob(f"{prefix}[0-9]*.json"), key=lambda p: int(re.findall(r"(\d+)\.json$", p.name)[0]))
    if not files:
        raise FileNotFoundError(f"no replay files matching {prefix}*.json in {replay_dir}")
    payloads = []
    for f in files:
        rec = json.loads(f.read_text(encoding="utf-8"))
        ep = rec.get("path") or rec.get("endpoint", "/v1/responses")
        req_body = rec["input"] if "input" in rec else rec["request_body"]
        if isinstance(req_body, str):
            req_body = json.loads(req_body)
        req_body = dict(req_body)
        req_body["stream"] = False
        payloads.append((f.name, ep, req_body))

    for r in range(1, t1t2_rounds + 1):
        for name, ep, body in payloads[:2]:
            st, txt = post_json(f"http://127.0.0.1:{port}{ep}", body)
            if st != 200:
                failures.append(f"t1t2 r{r} {name} HTTP {st}: {txt[:240]}")
        print(f"[{'OK' if not failures else 'CHECK'}] replay t1t2 round {r}/{t1t2_rounds}")

    for r in range(1, full_rounds + 1):
        for name, ep, body in payloads:
            st, txt = post_json(f"http://127.0.0.1:{port}{ep}", body)
            if st != 200:
                failures.append(f"full r{r} {name} HTTP {st}: {txt[:240]}")
        print(f"[{'OK' if not failures else 'CHECK'}] replay full round {r}/{full_rounds}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--synthetic-rounds", type=int, default=5)
    ap.add_argument("--replay-dir", type=Path, default=None)
    ap.add_argument("--replay-prefix", default="resp-1798014660-")
    ap.add_argument("--t1t2-rounds", type=int, default=0)
    ap.add_argument("--replay-rounds", type=int, default=0)
    ap.add_argument("--restore-service", action="store_true")
    args = ap.parse_args()

    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        ensure_exclusive_gpu()
        with tempfile.TemporaryDirectory(prefix="qwen4-prod034-reg-") as req_dir:
            log_path = Path(req_dir) / "server.log"
            env = os.environ.copy()
            env.update(PROD_ENV)
            env["QWEN4_REQUEST_LOG_DIR"] = req_dir
            for k, path_str in OPTIONAL_PROD_PATHS.items():
                if Path(path_str).exists():
                    env.setdefault(k, path_str)
            if "QWEN4_PLE_PATH" in env:
                env.setdefault("QWEN4_PLE_IO", "direct")
            cmd = [
                str(SERVER_BIN),
                "--device", "gpu",
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "--max-ctx", "131072",
                "--n-batch", "24576",
                "--cache-slots", "3",
                "--model", args.model,
            ]
            failures: list[str] = []
            try:
                with open(log_path, "w+", encoding="utf-8") as log_f:
                    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
                    try:
                        wait_health(args.port, proc)
                        if args.synthetic_rounds > 0:
                            failures.extend(run_synthetic_suite(args.port, args.synthetic_rounds))
                        if args.replay_dir is not None and (args.t1t2_rounds > 0 or args.replay_rounds > 0):
                            failures.extend(
                                run_replay_suite(
                                    args.port, args.replay_dir, args.replay_prefix,
                                    args.t1t2_rounds, args.replay_rounds,
                                )
                            )
                    finally:
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                bad_hits = [p for p in FORBIDDEN_LOG_PATTERNS if p in log_text]
                for p in bad_hits:
                    failures.append(f"forbidden log pattern found: {p}")
                if not re.search(r"MTP input=\d+ pairs=\d+ wide=\d+", log_text):
                    print("[WARN] no MTP window telemetry line found in log")
                if failures:
                    print("FAILED PROD-034 regression:")
                    for f in failures:
                        print("  -", f)
                    print("--- server log tail ---")
                    print("\n".join(log_text.splitlines()[-40:]))
                    return 1
                print("ALL PASS: PROD-034 regression (0 HTTP failures, 0 forbidden log patterns)")
                return 0
            finally:
                if args.restore_service:
                    subprocess.run(["systemctl", "--user", "start", "qwen4-a750.service"], check=False)


if __name__ == "__main__":
    sys.exit(main())
