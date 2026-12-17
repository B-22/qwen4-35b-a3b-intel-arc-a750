#!/usr/bin/env python3
"""Multi-domain quality regression suite for Qwen4-35B-A3B A750 engine."""
import argparse, fcntl, json, os, re, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "tools"))
from gpu_bench import BASE_ENV, LOCK_PATH, MODEL, RUNS_DIR, ensure_exclusive_gpu, git_sha

def run_case(env, name, prompt, n_predict, checker, n_batch=2048):
    tmp = Path(f"/tmp/qreg_{name}.txt")
    tmp.write_text(prompt)
    cmd = [
        str(ROOT / "build/sycl/qwen4_engine"),
        "--device", "gpu", "--model", MODEL, "--mtp",
        "--prompt-file", str(tmp),
        "--n-batch", str(n_batch),
        "--n-predict", str(n_predict),
    ]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = round(time.time() - t0, 2)
    if tmp.exists():
        tmp.unlink()
    combined = p.stdout + "\n" + p.stderr
    m = re.search(r"GENERATED_TEXT:\s*(.*)", combined, re.S)
    text = m.group(1).strip() if m else ""
    text = text.split("\n[")[0].split("\nprefill=")[0].strip()
    ok, reason = checker(text, p.returncode)
    return {"name": name, "pass": ok, "reason": reason, "elapsed_s": dt, "output_preview": text[:240]}

def run_cross_request_prefill(env):
    """Same-process short prefill followed by a ~13K layer-major prefill.

    Regression for empty dst_q8 writes corrupting an elastically borrowed QSA KV page:
    the second request must stay HTTP 200 and must not trigger [NaN-GUARD].
    """
    short_prompt = ("alpha beta gamma delta epsilon zeta eta theta " * 46)[:1849]
    long_prompt = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi " * 800
    )[:57763]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    model_id = "qwen4-regression"
    cmd = [
        str(ROOT / "build/sycl/qwen4_server"),
        "--device", "gpu", "--host", "127.0.0.1", "--port", str(port),
        "--max-ctx", "32768", "--n-batch", "24576", "--cache-slots", "1",
        "--model", MODEL, "--model-id", model_id,
    ]
    base = f"http://127.0.0.1:{port}"
    def post(path, body, timeout):
        req = urllib.request.Request(
            base + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.load(resp)
    t0 = time.time()
    err = None
    long_usage = None
    long_body = None
    with tempfile.TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(f"qwen4_server exited early with status {proc.returncode}")
                try:
                    with urllib.request.urlopen(base + "/health", timeout=2) as resp:
                        if resp.status == 200:
                            break
                except Exception:
                    time.sleep(0.2)
            else:
                raise RuntimeError("qwen4_server did not become ready")
            status1, r1 = post("/v1/chat/completions", {
                "model": model_id,
                "messages": [{"role": "user", "content": short_prompt}],
                "max_completion_tokens": 1, "stream": False,
            }, timeout=120)
            if status1 != 200:
                raise RuntimeError(f"short request returned HTTP {status1}")
            status2, long_body = post("/v1/chat/completions", {
                "model": model_id,
                "messages": [{"role": "user", "content": long_prompt}],
                "max_completion_tokens": 8, "cache_prompt": False, "stream": False,
            }, timeout=300)
            if status2 != 200:
                raise RuntimeError(f"long request returned HTTP {status2}")
            long_usage = long_body.get("usage", {})
            pt = long_usage.get("prompt_tokens", 0)
            cached = long_usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            if not (12000 <= pt <= 24576):
                raise RuntimeError(f"long prompt token count {pt} outside layer-major test range")
            if cached != 0:
                raise RuntimeError(f"long request was not cold: cached_tokens={cached}")
        except Exception as exc:
            err = exc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        log.seek(0)
        log_text = log.read()
    elapsed = round(time.time() - t0, 2)
    if err is None and "[NaN-GUARD]" in log_text:
        err = RuntimeError("[NaN-GUARD] appeared in server log")
    if err is None and not long_body.get("choices"):
        err = RuntimeError("long request returned no choices")
    if err is not None:
        tail = log_text[-1500:].replace("\n", " ")
        return {
            "name": "cross_request_prefill_13k", "pass": False,
            "reason": f"{err}; server log tail: {tail}",
            "elapsed_s": elapsed, "output_preview": "",
        }
    preview = json.dumps(long_body["choices"][0].get("message", {}), ensure_ascii=False)[:240]
    return {
        "name": "cross_request_prefill_13k", "pass": True,
        "reason": f"short prefill then {long_usage['prompt_tokens']} token cold prefill HTTP 200, 0 NaN-GUARD",
        "elapsed_s": elapsed, "output_preview": preview,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-env", action="append", default=[])
    ap.add_argument("--tag", default="qreg")
    ap.add_argument("--restore-service", action="store_true")
    args = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    body = (ROOT / "src/gpu_backend.cpp").read_text()[:52000]
    needle_prompt = (
        body[:26000]
        + "\n// SECRET_AUDIT_CODE: ALPHA-7749-ZETA\n"
        + body[26000:]
        + "\n\nQuestion: What is the exact SECRET_AUDIT_CODE mentioned in the comment above? Answer with only the code.\nAnswer:"
    )

    cases = [
        (
            "math_exact",
            "Compute 37 * 43 + 19 step by step, and end with FINAL=<number>.",
            64,
            lambda t, rc: (rc == 0 and "1610" in t, "expected 1610"),
            512,
        ),
        (
            "json_strict",
            "Output ONLY a valid minified JSON object with keys 'engine' (string 'qwen4'), 'layers' (int 40), and 'ok' (boolean true). No markdown fences.",
            48,
            lambda t, rc: (
                rc == 0 and all(k in t for k in ('"engine"', '"layers"', "40", '"ok"', "true")),
                "expected valid JSON keys/values",
            ),
            512,
        ),
        (
            "zh_prose",
            "用两句通俗中文解释什么是 GPU 显存带宽瓶颈，不要输出乱码。",
            80,
            lambda t, rc: (
                rc == 0 and len(re.findall(r"[\u4e00-\u9fff]", t)) >= 15 and "\ufffd" not in t,
                "expected >=15 CJK chars without replacement char",
            ),
            512,
        ),
        (
            "cpp_code",
            "Write a short C++ function `int gcd(int a, int b)` using Euclid's algorithm. Output code only.",
            128,
            lambda t, rc: (
                rc == 0 and "gcd" in t and ("%" in t or "while" in t or "return" in t),
                "expected valid C++ gcd implementation",
            ),
            512,
        ),
        (
            "needle_15k",
            needle_prompt,
            24,
            lambda t, rc: (rc == 0 and "ALPHA-7749-ZETA" in t, "expected ALPHA-7749-ZETA"),
            24576,
        ),
    ]

    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        ensure_exclusive_gpu()
        try:
            env = os.environ.copy()
            env.update(BASE_ENV)
            extra_dict = {}
            for kv in args.extra_env:
                k, v = kv.split("=", 1)
                env[k] = v
                extra_dict[k] = v

            results = []
            for name, prompt, npred, chk, nb in cases:
                r = run_case(env, name, prompt, npred, chk, nb)
                results.append(r)
                status = "PASS" if r["pass"] else "FAIL"
                print(f"[{status}] {name} ({r['elapsed_s']}s): {r['output_preview']!r}")

            r = run_cross_request_prefill(env)
            results.append(r)
            status = "PASS" if r["pass"] else "FAIL"
            print(f"[{status}] {r['name']} ({r['elapsed_s']}s): {r['reason']}")

            all_pass = all(r["pass"] for r in results)
            record = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "git_sha": git_sha(),
                "tag": args.tag,
                "extra_env": extra_dict,
                "all_pass": all_pass,
                "cases": results,
            }
            out_file = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{record['git_sha']}-quality-{args.tag}.json"
            out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False))
            print(f"Summary: {'ALL PASS' if all_pass else 'FAILED'} -> {out_file}")
            exit_code = 0 if all_pass else 1
        finally:
            if args.restore_service:
                subprocess.run(["systemctl", "--user", "start", "qwen4-a750.service"], check=False)
    sys.exit(exit_code)

if __name__ == "__main__":
    main()
