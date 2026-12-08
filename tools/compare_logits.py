#!/usr/bin/env python3
import sys, struct, math, argparse, array

def load_logits(path):
    with open(path, 'rb') as f:
        data = f.read()
    arr = array.array('f')
    arr.frombytes(data)
    return arr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref', help='Reference logits .bin')
    ap.add_argument('test', help='Test logits .bin')
    ap.add_argument('--cos-min', type=float, default=0.9999)
    ap.add_argument('--max-diff-max', type=float, default=0.05)
    args = ap.parse_args()

    a = load_logits(args.ref)
    b = load_logits(args.test)
    if len(a) != len(b):
        print(f"SHAPE MISMATCH: {len(a)} vs {len(b)}")
        sys.exit(2)

    dot = 0.0
    na = 0.0
    nb = 0.0
    max_diff = 0.0
    sum_diff = 0.0
    sum_sq = 0.0

    for x, y in zip(a, b):
        if not math.isfinite(y):
            print("FAIL: test logits contain NaN/Inf!")
            sys.exit(2)
        d = abs(x - y)
        if d > max_diff: max_diff = d
        sum_diff += d
        sum_sq += d * d
        dot += x * y
        na += x * x
        nb += y * y

    n = len(a)
    cos = dot / (math.sqrt(na) * math.sqrt(nb) + 1e-30)
    mean_diff = sum_diff / n
    rmse = math.sqrt(sum_sq / n)

    top5_a = sorted(range(n), key=lambda i: -a[i])[:5]
    top5_b = sorted(range(n), key=lambda i: -b[i])[:5]
    top1_match = (top5_a[0] == top5_b[0])
    top5_match = (top5_a == top5_b)

    print(f"n_logits    : {n}")
    print(f"cosine_sim  : {cos:.8f}")
    print(f"max_abs_diff: {max_diff:.6f}")
    print(f"mean_abs_dif: {mean_diff:.6f}")
    print(f"rmse        : {rmse:.6f}")
    print(f"ref  top5   : {[(i, round(a[i], 5)) for i in top5_a]}")
    print(f"test top5   : {[(i, round(b[i], 5)) for i in top5_b]}")
    print(f"top1_match  : {top1_match}  top5_match: {top5_match}")

    ok = top1_match and cos >= args.cos_min and max_diff <= args.max_diff_max
    if not ok:
        print("GATE FAILED")
        sys.exit(1)
    print("GATE PASSED")

if __name__ == '__main__':
    main()
