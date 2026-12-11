#!/usr/bin/env python3
"""Validate experiments/INDEX.yaml and check for duplicate/rejected experiment topics."""
import re, sys, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "experiments" / "INDEX.yaml"

def parse_entries(text: str):
    entries = []
    cur = None
    for line in text.splitlines():
        m = re.match(r"^\s*-\s+id:\s*(\S+)", line)
        if m:
            if cur:
                entries.append(cur)
            cur = {"id": m.group(1), "raw": [line]}
            continue
        if cur is not None:
            cur["raw"].append(line)
            kv = re.match(r"^\s+([a-z_]+):\s*(.+)$", line)
            if kv and kv.group(1) in ("date", "category", "title", "evidence_level", "status", "retest_condition", "root_cause", "doc"):
                cur[kv.group(1)] = kv.group(2).strip().strip('"')
    if cur:
        entries.append(cur)
    return entries

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=str, default=None, help="Search existing experiments for keyword before starting a new experiment")
    args = ap.parse_args()

    text = INDEX.read_text(encoding="utf-8")
    entries = parse_entries(text)
    seen = set()
    errors = []
    valid_levels = {"hardware_capability", "microbenchmark", "kernel_ab", "end_to_end"}
    valid_status = {"verified_prod", "verified_wip", "verified_hardware", "rejected_reverted", "archived_branch", "unverified"}

    for e in entries:
        eid = e["id"]
        if eid in seen:
            errors.append(f"Duplicate ID: {eid}")
        seen.add(eid)
        for req in ("date", "category", "title", "evidence_level", "status"):
            if req not in e:
                errors.append(f"{eid}: missing required field '{req}'")
        if e.get("evidence_level") not in valid_levels:
            errors.append(f"{eid}: invalid evidence_level '{e.get('evidence_level')}'")
        if e.get("status") not in valid_status:
            errors.append(f"{eid}: invalid status '{e.get('status')}'")
        if e.get("status") == "rejected_reverted" and "retest_condition" not in e:
            errors.append(f"{eid}: rejected_reverted entry MUST specify retest_condition")
        if "doc" in e and not (ROOT / e["doc"]).exists():
            errors.append(f"{eid}: linked doc missing: {e['doc']}")

    if errors:
        print("VALIDATION FAILED:", file=sys.stderr)
        for err in errors:
            print("  -", err, file=sys.stderr)
        sys.exit(1)

    print(f"INDEX.yaml OK: {len(entries)} entries validated (0 errors).")

    if args.check:
        kw = args.check.lower()
        hits = [e for e in entries if kw in "\n".join(e["raw"]).lower()]
        print(f"\nSearch '{args.check}' -> {len(hits)} match(es):")
        for h in hits:
            print(f"  [{h['id']}] ({h['status']} | {h['evidence_level']}) {h['title']}")
            if "root_cause" in h:
                print(f"      root_cause: {h['root_cause']}")
            if "retest_condition" in h:
                print(f"      retest_condition: {h['retest_condition']}")

if __name__ == "__main__":
    main()
