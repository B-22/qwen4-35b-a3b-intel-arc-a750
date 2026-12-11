#!/usr/bin/env python3
"""Automated SYCL Kernel Autotuner for Intel Arc A750 (Qwen4-35B-A3B).

Sweeps compile-time -D macro parameter grids (WG, GS, SLM, KV_TILE, SPLITS,
GRF_LARGE, UNROLL, or custom macros), compiles each candidate serially via icpx,
acquires /tmp/a750-gpu.lock, stops qwen4-a750.service if running, enforces a
[PASS] accuracy gate, records median latency & throughput, and writes ranked
Pareto results to experiments/results/autotune/<timestamp>-<name>.json.
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import itertools
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = Path("/tmp/a750-gpu.lock")
OUT_DIR = ROOT / "experiments" / "results" / "autotune"
DEFAULT_ICPX = "/opt/intel/oneapi/compiler/2026.0/bin/icpx"

KNOWN_MACROS = ("WG", "GS", "SLM", "KV_TILE", "SPLITS", "GRF_LARGE", "UNROLL")

BASE_LD_LIBRARY_PATH = (
    "/opt/intel/oneapi/tcm/1.5/lib:"
    "/opt/intel/oneapi/umf/1.1/lib:"
    "/opt/intel/oneapi/tcm/1.5/env/../lib:"
    "/opt/intel/oneapi/tbb/2023.0/env/../lib/intel64/gcc4.8:"
    "/opt/intel/oneapi/mkl/2026.0/lib:"
    "/opt/intel/oneapi/debugger/2026.0/opt/debugger/lib:"
    "/opt/intel/oneapi/compiler/2026.0/lib"
)

BASE_RUN_ENV = {
    "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu",
    "SYCL_CACHE_PERSISTENT": "1",
    "UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0",
    "UR_L0_USE_COPY_ENGINE": "1",
}


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def resolve_icpx(requested: str | None) -> str:
    if requested:
        return requested
    if Path(DEFAULT_ICPX).is_file():
        return DEFAULT_ICPX
    found = shutil.which("icpx")
    if found:
        return found
    return DEFAULT_ICPX


def detect_oneapi_link_flags(icpx_path: str) -> list[str]:
    """Mirror CMakeLists.txt: link libumf and rpath oneAPI libs so Level Zero GPU loads."""
    flags: list[str] = []
    compiler_dir = Path(icpx_path).resolve().parent.parent
    compiler_lib = compiler_dir / "lib"
    if compiler_lib.is_dir():
        flags.append(f"-Wl,-rpath,{compiler_lib}")

    oneapi_root = Path(os.environ.get("ONEAPI_ROOT", "/opt/intel/oneapi"))
    umf_candidates = sorted(glob.glob(str(oneapi_root / "umf" / "*" / "lib" / "libumf.so*")))
    if umf_candidates:
        umf_lib_dir = str(Path(umf_candidates[-1]).parent)
        flags.extend([f"-L{umf_lib_dir}", "-lumf", f"-Wl,-rpath,{umf_lib_dir}"])
    return flags


def load_grid(grid_spec: str) -> list[dict[str, Any]]:
    """Load parameter grid from a JSON file path or an inline JSON string."""
    p = Path(grid_spec)
    if p.is_file():
        raw = json.loads(p.read_text(encoding="utf-8"))
    else:
        raw = json.loads(grid_spec)

    if isinstance(raw, list):
        if not all(isinstance(item, dict) for item in raw):
            raise ValueError("Grid list must contain only JSON objects.")
        return raw

    if isinstance(raw, dict):
        if "params" in raw and isinstance(raw["params"], dict):
            param_map = raw["params"]
        elif "grid" in raw and isinstance(raw["grid"], dict):
            param_map = raw["grid"]
        else:
            param_map = raw

        keys = list(param_map.keys())
        value_lists = [
            v if isinstance(v, list) else [v]
            for v in (param_map[k] for k in keys)
        ]
        configs: list[dict[str, Any]] = []
        for combo in itertools.product(*value_lists):
            configs.append(dict(zip(keys, combo)))
        return configs

    raise ValueError("Grid JSON must be an object of parameter lists or a list of config objects.")


def config_tag(cfg: dict[str, Any]) -> str:
    parts = [f"{k}{cfg[k]}" for k in sorted(cfg.keys())]
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(parts))
    return safe or "default"


def build_compile_cmd(
    icpx: str,
    template: Path,
    out_bin: Path,
    cfg: dict[str, Any],
    device: str,
    include_dirs: list[Path],
    extra_cxxflags: list[str],
    oneapi_link_flags: list[str],
) -> list[str]:
    cmd = [
        icpx,
        "-O3",
        "-std=c++20",
        "-ffp-contract=fast",
        "-fsycl",
        "-fsycl-targets=spir64_gen",
    ]
    for inc in include_dirs:
        cmd.append(f"-I{inc}")

    grf_large = False
    for k, v in cfg.items():
        if k == "GRF_LARGE":
            grf_large = bool(int(v))
            cmd.append(f"-DGRF_LARGE={1 if grf_large else 0}")
        else:
            cmd.append(f"-D{k}={v}")

    cmd.extend(extra_cxxflags)

    xs_opts = f"-device {device}"
    if grf_large:
        xs_opts += " -options -ze-opt-large-register-file"
    cmd.extend(["-Xs", xs_opts])

    cmd.extend([str(template), "-o", str(out_bin)])
    cmd.extend(oneapi_link_flags)
    return cmd


def ensure_exclusive_gpu() -> bool:
    """Stop qwen4-a750.service if active and wait for qwen4_server to exit.

    Returns True if the service was active before stopping.
    """
    was_active = (
        subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", "qwen4-a750.service"],
            check=False,
        ).returncode
        == 0
    )
    subprocess.run(["systemctl", "--user", "stop", "qwen4-a750.service"], check=False)
    for _ in range(15):
        out = subprocess.run(["pgrep", "-f", "qwen4_server"], capture_output=True, text=True)
        if out.returncode != 0:
            return was_active
        time.sleep(0.5)
    raise RuntimeError("qwen4_server still running after stopping qwen4-a750.service!")


def parse_benchmark_output(output: str) -> dict[str, Any]:
    """Parse accuracy gate, latency, throughput, and optional diagnostics from stdout."""
    has_pass = "[PASS]" in output
    has_fail = "[FAIL]" in output
    metrics: dict[str, Any] = {
        "gate_pass": has_pass and not has_fail,
    }

    # 1. Latency (prefer explicit machine-readable tag, then median patterns, then generic us/ms)
    m = re.search(r"MEDIAN_US=([\d.]+)", output)
    if m:
        metrics["median_us"] = float(m.group(1))
    else:
        m = re.search(r"MEDIAN_MS=([\d.]+)", output)
        if m:
            metrics["median_us"] = float(m.group(1)) * 1000.0
        else:
            matches = re.findall(r"med(?:ian)?\s*=\s*([\d.]+)\s*(us|ms)", output, re.IGNORECASE)
            if matches:
                val, unit = matches[-1]
                metrics["median_us"] = float(val) * (1000.0 if unit.lower() == "ms" else 1.0)
            else:
                m_us = re.findall(r"([\d.]+)\s*us\s*\|", output)
                m_ms = re.findall(r"([\d.]+)\s*ms\s*\|", output)
                if m_us:
                    metrics["median_us"] = float(m_us[-1])
                elif m_ms:
                    metrics["median_us"] = float(m_ms[-1]) * 1000.0

    if "median_us" in metrics:
        metrics["median_ms"] = round(metrics["median_us"] / 1000.0, 6)

    # 2. Throughput (GB/s, TFLOPS, tok/s)
    m_gbps = re.search(r"GBPS=([\d.]+)", output)
    if m_gbps:
        metrics["throughput_gbps"] = float(m_gbps.group(1))
    else:
        gbps_all = re.findall(r"([\d.]+)\s*GB/s", output)
        if gbps_all:
            metrics["throughput_gbps"] = float(gbps_all[-1])

    m_tflops = re.search(r"TFLOPS=([\d.]+)", output)
    if m_tflops:
        metrics["throughput_tflops"] = float(m_tflops.group(1))
    else:
        tf_all = re.findall(r"([\d.]+)\s*TFLOPS", output)
        if tf_all:
            metrics["throughput_tflops"] = float(tf_all[-1])

    m_toks = re.search(r"TOK_S=([\d.]+)", output)
    if m_toks:
        metrics["throughput_tok_s"] = float(m_toks.group(1))
    else:
        ts_all = re.findall(r"([\d.]+)\s*tok/s", output)
        if ts_all:
            metrics["throughput_tok_s"] = float(ts_all[-1])

    # Primary throughput scalar for Pareto ranking
    for key, unit in (
        ("throughput_gbps", "GB/s"),
        ("throughput_tflops", "TFLOPS"),
        ("throughput_tok_s", "tok/s"),
    ):
        if key in metrics:
            metrics["throughput"] = metrics[key]
            metrics["throughput_unit"] = unit
            break

    # 3. Accuracy & savings diagnostics
    m_diff = re.search(r"max_abs_diff\s*=\s*([\deE.+-]+)", output)
    if m_diff:
        try:
            metrics["max_abs_diff"] = float(m_diff.group(1))
        except ValueError:
            pass

    m_saved = re.search(r"30L_SAVED_MS=([+-]?[\d.]+)", output)
    if m_saved:
        metrics["saved_30l_ms"] = float(m_saved.group(1))

    return metrics


def compute_pareto_frontier(ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute non-dominated Pareto set for (minimize median_us, maximize throughput)."""
    frontier: list[dict[str, Any]] = []
    for cand in ranked:
        c_lat = cand.get("median_us")
        c_thr = cand.get("throughput")
        if c_lat is None and c_thr is None:
            continue
        dominated = False
        for other in ranked:
            if other is cand:
                continue
            o_lat = other.get("median_us")
            o_thr = other.get("throughput")
            if c_lat is not None and o_lat is not None and c_thr is not None and o_thr is not None:
                if o_lat <= c_lat and o_thr >= c_thr and (o_lat < c_lat or o_thr > c_thr):
                    dominated = True
                    break
            elif c_lat is not None and o_lat is not None:
                if o_lat < c_lat:
                    dominated = True
                    break
            elif c_thr is not None and o_thr is not None:
                if o_thr > c_thr:
                    dominated = True
                    break
        if not dominated:
            frontier.append(cand)
    return frontier


def build_run_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(BASE_RUN_ENV)
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = (
        f"{BASE_LD_LIBRARY_PATH}:{existing_ld}" if existing_ld else BASE_LD_LIBRARY_PATH
    )
    return env


def print_summary_table(ranked: list[dict[str, Any]], total: int, out_file: Path) -> None:
    print("\n" + "=" * 84)
    print(f"AUTOTUNE RANKED RESULTS ({len(ranked)}/{total} passed [PASS] gate)")
    print("=" * 84)
    if not ranked:
        print("No candidates passed the accuracy gate.")
    else:
        print(f"{'Rank':<5} {'Median(us)':>11} {'Throughput':>14} {'MaxDiff':>10} {'Config'}")
        print("-" * 84)
        for idx, r in enumerate(ranked, 1):
            lat_s = f"{r['median_us']:.3f}" if r.get("median_us") is not None else "n/a"
            if r.get("throughput") is not None:
                thr_s = f"{r['throughput']:.2f} {r.get('throughput_unit', '')}"
            else:
                thr_s = "n/a"
            diff_s = f"{r['max_abs_diff']:.2e}" if r.get("max_abs_diff") is not None else "n/a"
            cfg_s = ", ".join(f"{k}={v}" for k, v in r["config"].items())
            print(f"{idx:<5} {lat_s:>11} {thr_s:>14} {diff_s:>10} {cfg_s}")
    print("=" * 84)
    print(f"Saved -> {out_file}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Automated Intel Arc A750 SYCL Kernel Autotuner"
    )
    ap.add_argument("--template", required=True, help="Path to C++ SYCL benchmark template")
    ap.add_argument("--grid", required=True, help="Path to grid JSON file or inline JSON string")
    ap.add_argument("--name", required=True, help="Experiment tag for output JSON filename")
    ap.add_argument("--device", default="acm-g10", help="ocloc AOT device target (default: acm-g10)")
    ap.add_argument("--icpx", default=None, help="Path to icpx compiler")
    ap.add_argument("--include-dir", action="append", default=[], help="Extra -I include directory")
    ap.add_argument("--extra-cxxflag", action="append", default=[], help="Extra compiler flag (repeatable)")
    ap.add_argument("--run-arg", action="append", default=[], help="Argument passed to candidate binary")
    ap.add_argument("--runs", type=int, default=1, help="Invocations per candidate (median taken, default: 1)")
    ap.add_argument("--compile-timeout", type=int, default=300, help="Compile timeout in seconds")
    ap.add_argument("--run-timeout", type=int, default=120, help="Run timeout in seconds")
    ap.add_argument("--restore-service", action="store_true", help="Restart qwen4-a750.service after sweep")
    ap.add_argument("--keep-bins", action="store_true", help="Keep compiled binaries in temp build dir")
    ap.add_argument("--dry-run", action="store_true", help="Print expanded grid and compile commands only")
    args = ap.parse_args()

    template = Path(args.template)
    if not template.is_file():
        alt = ROOT / args.template
        if alt.is_file():
            template = alt
        else:
            print(f"ERROR: template not found: {args.template}", file=sys.stderr)
            return 2
    template = template.resolve()

    configs = load_grid(args.grid)
    if not configs:
        print("ERROR: parameter grid expanded to 0 candidates.", file=sys.stderr)
        return 2

    icpx = resolve_icpx(args.icpx)
    oneapi_link_flags = detect_oneapi_link_flags(icpx)
    include_dirs = [ROOT / "src"] + [Path(d).resolve() for d in args.include_dir]

    extra_cxxflags: list[str] = []
    for item in args.extra_cxxflag:
        extra_cxxflags.extend(shlex.split(item))

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.name)
    ts_str = datetime.now().strftime("%Y%m%d-%H%M%S")
    build_dir = Path(tempfile.mkdtemp(prefix=f"autotune_{safe_name}_{ts_str}_"))

    if args.dry_run:
        print(f"[DRY-RUN] {len(configs)} candidates for {template} (build_dir={build_dir})")
        for idx, cfg in enumerate(configs):
            out_bin = build_dir / f"cand_{idx:03d}_{config_tag(cfg)}"
            cmd = build_compile_cmd(
                icpx, template, out_bin, cfg, args.device, include_dirs, extra_cxxflags, oneapi_link_flags
            )
            print(f"  [{idx + 1}/{len(configs)}] {cfg}")
            print(f"      {' '.join(shlex.quote(c) for c in cmd)}")
        shutil.rmtree(build_dir, ignore_errors=True)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / f"{ts_str}-{safe_name}.json"

    # ---- Phase 1: Serial compilation via icpx ----
    print(f"[autotuner] Compiling {len(configs)} candidates serially with {icpx} ...")
    candidates: list[dict[str, Any]] = []
    for idx, cfg in enumerate(configs):
        tag = config_tag(cfg)
        out_bin = build_dir / f"cand_{idx:03d}_{tag}"
        cmd = build_compile_cmd(
            icpx, template, out_bin, cfg, args.device, include_dirs, extra_cxxflags, oneapi_link_flags
        )
        entry: dict[str, Any] = {
            "id": idx,
            "tag": tag,
            "config": cfg,
            "compile_cmd": cmd,
            "binary": str(out_bin),
            "status": "pending",
            "passed": False,
        }
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=args.compile_timeout,
            )
            entry["compile_s"] = round(time.monotonic() - t0, 3)
            if proc.returncode == 0 and out_bin.is_file():
                entry["status"] = "compiled"
                print(f"  [compile {idx + 1}/{len(configs)}] OK ({entry['compile_s']:.1f}s) {cfg}")
            else:
                entry["status"] = "compile_failed"
                entry["compile_returncode"] = proc.returncode
                entry["compile_stderr_tail"] = (proc.stderr or proc.stdout)[-1500:]
                print(f"  [compile {idx + 1}/{len(configs)}] FAIL (rc={proc.returncode}) {cfg}")
        except subprocess.TimeoutExpired:
            entry["compile_s"] = round(time.monotonic() - t0, 3)
            entry["status"] = "compile_timeout"
            print(f"  [compile {idx + 1}/{len(configs)}] TIMEOUT {cfg}")
        candidates.append(entry)

    # ---- Phase 2: Acquire exclusive GPU lock, stop service, run binaries ----
    compiled_cands = [c for c in candidates if c["status"] == "compiled"]
    print(f"[autotuner] Acquiring {LOCK_PATH} to benchmark {len(compiled_cands)} compiled binaries ...")
    run_env = build_run_env()
    service_was_active = False

    try:
        with open(LOCK_PATH, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            service_was_active = ensure_exclusive_gpu()

            for idx, entry in enumerate(compiled_cands):
                run_cmd = [entry["binary"], *args.run_arg]
                lat_samples: list[float] = []
                thr_samples: list[float] = []
                last_metrics: dict[str, Any] = {}
                last_out = ""
                all_runs_ok = True

                for r_i in range(max(1, args.runs)):
                    try:
                        p = subprocess.run(
                            run_cmd,
                            env=run_env,
                            capture_output=True,
                            text=True,
                            timeout=args.run_timeout,
                        )
                        combined = p.stdout + ("\n" + p.stderr if p.stderr else "")
                        last_out = combined
                        parsed = parse_benchmark_output(combined)
                        last_metrics = parsed
                        if p.returncode != 0:
                            entry["status"] = "run_failed"
                            entry["run_returncode"] = p.returncode
                            all_runs_ok = False
                            break
                        if not parsed.get("gate_pass", False):
                            entry["status"] = "accuracy_failed"
                            all_runs_ok = False
                            break
                        if "median_us" in parsed:
                            lat_samples.append(parsed["median_us"])
                        if "throughput" in parsed:
                            thr_samples.append(parsed["throughput"])
                    except subprocess.TimeoutExpired:
                        entry["status"] = "run_timeout"
                        all_runs_ok = False
                        break

                entry["stdout_tail"] = last_out[-1500:]
                if all_runs_ok:
                    entry["status"] = "passed"
                    entry["passed"] = True
                    if lat_samples:
                        med_us = float(statistics.median(lat_samples))
                        entry["median_us"] = round(med_us, 4)
                        entry["median_ms"] = round(med_us / 1000.0, 6)
                    if thr_samples:
                        entry["throughput"] = round(float(statistics.median(thr_samples)), 4)
                        if "throughput_unit" in last_metrics:
                            entry["throughput_unit"] = last_metrics["throughput_unit"]
                    for extra_k in (
                        "throughput_gbps",
                        "throughput_tflops",
                        "throughput_tok_s",
                        "max_abs_diff",
                        "saved_30l_ms",
                    ):
                        if extra_k in last_metrics:
                            entry[extra_k] = last_metrics[extra_k]
                    print(
                        f"  [run {idx + 1}/{len(compiled_cands)}] PASS "
                        f"med={entry.get('median_us', 'n/a')} us "
                        f"thr={entry.get('throughput', 'n/a')} {entry.get('throughput_unit', '')} "
                        f"{entry['config']}"
                    )
                else:
                    print(f"  [run {idx + 1}/{len(compiled_cands)}] {entry['status'].upper()} {entry['config']}")

            if args.restore_service and service_was_active:
                subprocess.run(["systemctl", "--user", "start", "qwen4-a750.service"], check=False)
    finally:
        if not args.keep_bins:
            shutil.rmtree(build_dir, ignore_errors=True)

    # ---- Phase 3: Rank & compute Pareto frontier ----
    passed_cands = [c for c in candidates if c["passed"]]
    ranked = sorted(
        passed_cands,
        key=lambda c: (
            c["median_us"] if c.get("median_us") is not None else float("inf"),
            -(c["throughput"] if c.get("throughput") is not None else float("-inf")),
        ),
    )
    pareto = compute_pareto_frontier(ranked)

    def slim_entry(c: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "id",
            "tag",
            "config",
            "status",
            "passed",
            "compile_s",
            "median_us",
            "median_ms",
            "throughput",
            "throughput_unit",
            "throughput_gbps",
            "throughput_tflops",
            "throughput_tok_s",
            "max_abs_diff",
            "saved_30l_ms",
        )
        return {k: c[k] for k in keys if k in c}

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "name": args.name,
        "git_sha": git_sha(),
        "template": str(template),
        "device": args.device,
        "icpx": icpx,
        "known_macros": list(KNOWN_MACROS),
        "total_candidates": len(candidates),
        "passed_candidates": len(ranked),
        "best": slim_entry(ranked[0]) if ranked else None,
        "pareto_frontier": [slim_entry(c) for c in pareto],
        "ranked": [slim_entry(c) for c in ranked],
        "all_results": candidates,
    }
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary_table(ranked, len(candidates), out_file)
    return 0 if ranked else 1


if __name__ == "__main__":
    sys.exit(main())
