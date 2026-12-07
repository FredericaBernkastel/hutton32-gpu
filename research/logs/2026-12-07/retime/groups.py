"""bench-xl, re-timed against 2026-12-01, by kind of rule: the geometric mean of GHL's new time over its
old one per configuration, on the cases both runs finished and where Golly takes at least 10 ms (shorter
runs are dominated by fixed costs and timer noise).

    python research/logs/2026-12-07/retime/groups.py
"""
import csv
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def rows(path):
    with open(path, encoding="utf-8") as f:
        lines = [l for l in f if not l.startswith("#")]
    return {(r["pattern"], r["generations"], r["rule"]): r for r in csv.DictReader(lines, delimiter="\t")}


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


old = rows(os.path.join(HERE, "..", "..", "2026-12-01", "bench-xl.tsv"))
new = rows(os.path.join(HERE, "bench-xl.tsv"))
with open(os.path.join(HERE, "..", "..", "2026-12-06", "circuits-vs-lut.tsv"), encoding="utf-8") as f:
    forms = {r["rule"]: r for r in csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t")}


def group(rule):
    if re.fullmatch(r"B[0-8]*/S[0-8]*[VH]?", rule):
        return "life-like"
    if rule in ("Hutton32", "Hutton32b", "JvN29", "Nobili32"):
        return "von Neumann"
    f = forms.get(rule)
    if f is None:
        return "no network"
    if f["cpu"] == "network":
        return "network on CPU and GPU"
    if f["gpu"] == "network":
        return "network on GPU"
    return "dropped network"


acc = {}
for k, n in new.items():
    o = old[k]
    g = num(o["golly_s"])
    if g is None or g < 0.01:
        continue
    for cfg in ("auto", "gpu"):
        a, b = num(o[f"ghl_{cfg}_s"]), num(n[f"ghl_{cfg}_s"])
        if a and b:
            acc.setdefault((group(k[2]), cfg), []).append((b / a, k))
print(f"{'group':26s} {'cfg':4s} {'cases':>5s} {'new/old':>8s}  slowest, fastest")
for (grp, cfg), v in sorted(acc.items()):
    gm = math.exp(sum(math.log(x) for x, _ in v) / len(v))
    v.sort()
    print(f"{grp:26s} {cfg:4s} {len(v):5d} {gm:8.2f}  {v[-1][0]:.2f} {v[-1][1][0][-40:]} | {v[0][0]:.2f} {v[0][1][0][-40:]}")
life = sorted(acc.get(("life-like", "auto"), []))
print("\nlife-like auto, the ten slowest new/old:")
for x, k in life[-10:]:
    print(f"  {x:5.2f}  {k[1]:>8s} {k[2]:10s} {k[0][-60:]}  old {num(old[k]['ghl_auto_s']):.4f} s, new {num(new[k]['ghl_auto_s']):.4f} s")
