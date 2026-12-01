"""Read the log of tools/depth_series.sh and print what depth costs.

usage: python depth_report.py LOG

CPU: per network, ns per evaluation and ns per gate with independent evaluations (throughput) and
with dependent ones (latency), on 64-bit and 256-bit words; for the synthetic networks of one size,
how the throughput per gate moves with the depth (least-squares slope). GPU: per network and grid,
cell-updates per second of the plain bit-plane kernel, and gate-evaluations per second.
"""
from __future__ import annotations

import re
import sys


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx else 0.0
    return my - b * mx, b


def main() -> None:
    text = open(sys.argv[1], encoding="utf-8").read()
    cpu = []
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) == 11 and f[0] != "network":
            try:
                cpu.append(dict(name=f[0], gates=int(f[3]), depth=int(f[4]), t64=float(f[5]), t256=float(f[6]), l64=float(f[7]), l256=float(f[8])))
            except ValueError:
                pass
    gpu = []
    for line in text.splitlines():
        m = re.match(r"^(\S+)\t(\d+)\t(\d+)\t.*= ([\d.e+]+) cell-updates/s", line)
        if m:
            kernel, _, name = m.group(1).rpartition(":")
            gpu.append(dict(kernel=kernel or "plain", name=name, side=int(m.group(2)), gens=int(m.group(3)), rate=float(m.group(4))))
            mm = re.search(r"median of gens/s: min ([\d.e+]+), max ([\d.e+]+)", line)
            if mm:
                gpu[-1]["spread"] = float(mm.group(2)) / float(mm.group(1)) - 1
    if cpu:
        print("CPU, one core (ns; per gate in ps)")
        print(f"{'network':30s} {'gates':>5s} {'depth':>5s} {'g/d':>5s} | {'thr64':>7s} {'ps/g':>6s} {'thr256':>7s} {'ps/g':>6s} | {'lat64':>7s} {'lat256':>7s} | {'lat/thr 64':>10s} {'256':>6s}")
        for r in cpu:
            print(f"{r['name']:30s} {r['gates']:5d} {r['depth']:5d} {r['gates'] / max(r['depth'], 1):5.1f} | {r['t64']:7.1f} {1000 * r['t64'] / r['gates']:6.1f} {r['t256']:7.1f} {1000 * r['t256'] / r['gates']:6.1f} | {r['l64']:7.1f} {r['l256']:7.1f} | {r['l64'] / r['t64']:10.2f} {r['l256'] / r['t256']:6.2f}")
        syn = [r for r in cpu if r["name"].startswith("synth")]
        if len(syn) > 2:
            for key in ("t64", "t256", "l64", "l256"):
                a, b = fit([r["depth"] for r in syn], [1000 * r[key] / r["gates"] for r in syn])
                print(f"synthetic, {key}: ps per gate = {a:.1f} + {b:.3f} x depth")
    if gpu:
        print("\nGPU (cell-updates/s; gate-evaluations/s = rate x gates)")
        gates = {r["name"]: r["gates"] for r in cpu}
        depth = {r["name"]: r["depth"] for r in cpu}
        title = {"plain": "plain bit-plane kernel", "tile": "shared-tile kernel, k=4", "tile16": "shared-tile kernel, k=16"}
        for kernel, side in sorted({(g["kernel"], g["side"]) for g in gpu}, key=lambda x: (x[0], -x[1])):
            print(f"-- {title.get(kernel, kernel)}, {side} x {side}")
            # the last measurement of each network counts (the log repeats some)
            last = {}
            for g in gpu:
                if g["kernel"] == kernel and g["side"] == side:
                    last[g["name"]] = g
            for g in last.values():
                n = g["name"]
                ge = g["rate"] * gates[n] if n in gates else float("nan")
                print(f"{n:30s} {gates.get(n, 0):5d} {depth.get(n, 0):5d} {g['rate']:10.3e} cells/s {ge:10.3e} gates/s  spread {100 * g.get('spread', 0):.1f}%")
            syn = [x for x in last.values() if x["name"].startswith("synth") and x["name"] in gates]
            if len(syn) > 2:
                a, b = fit([depth[x["name"]] for x in syn], [1e12 / (x["rate"] * gates[x["name"]]) for x in syn])
                print(f"synthetic: ps per gate-evaluation of a cell = {a:.4f} + {b:.6f} x depth")


if __name__ == "__main__":
    main()
