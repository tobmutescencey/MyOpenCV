"""Summarize bench_texture CSV from stdin. Errors exclude missing poses."""

import csv
import math
import sys


def p95(rows, key):
    values = sorted(float(row[key]) for row in rows if row[key])
    return f"{values[math.ceil(len(values) * .95) - 1]:.3f}" if values else ""


def report(name, rows):
    passed = sum(int(row["ok"]) for row in rows)
    lost = sum(row["state"] == "lost" for row in rows)
    metrics = ("center_px", "angle_deg", "scale_pct", "ms")
    print(name, len(rows), passed, lost, *(p95(rows, key) for key in metrics), sep=",")


samples = list(csv.DictReader(sys.stdin))
if len(samples) != 775 or any(row.get("ms") is None for row in samples):
    sys.exit("Expected 775 complete rows from bench_texture")
print("group,total,passed,lost,p95_px,p95_deg,p95_scale_pct,p95_ms")
for mode in ("search", "motion", "absent"):
    group = [row for row in samples if row["mode"] == mode]
    report(mode, group)
    if mode == "search":
        inside = [
            row for row in group
            if abs(float(row["angle"])) <= 30 and .8 <= float(row["scale"]) <= 1.2
        ]
        report("search_in_range", inside)
        report("search_half", [row for row in group if float(row["scale"]) == .5])
    for scene in sorted({row["scene"] for row in group}):
        report(f"{mode}_{scene}", [row for row in group if row["scene"] == scene])
