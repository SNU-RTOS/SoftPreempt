#!/usr/bin/env python3
"""Summarize foreground-latency CSVs produced by run_benchmark.sh."""
import sys
import statistics


def load_latencies(path):
    vals = []
    with open(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.split()
            vals.append(float(parts[-1]))
    return vals


def pctile(vals, p):
    s = sorted(vals)
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def summarize(label, path):
    vals = load_latencies(path)
    if not vals:
        print(f"{label}: no data in {path}")
        return
    print(f"{label} (n={len(vals)}):")
    print(f"  mean   = {statistics.mean(vals):.1f} us")
    print(f"  p50    = {pctile(vals, 0.50):.1f} us")
    print(f"  p95    = {pctile(vals, 0.95):.1f} us")
    print(f"  p99    = {pctile(vals, 0.99):.1f} us")
    print(f"  max    = {max(vals):.1f} us")
    print(f"  stdev  = {statistics.pstdev(vals):.1f} us")


if __name__ == '__main__':
    for path in sys.argv[1:]:
        summarize(path, path)
