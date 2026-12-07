"""Best of the rounds of a timing file per network, build variant and order; AVX2 ns per gate and the
change from the baseline (the first variant, order as embedded) to each other combination, beside
the stack traffic counted in the compiled code (asm.tsv). Writes a summary file.

usage: python summarize.py DIR [TIMING SUMMARY [VARIANT:ASM_COLUMN ...]]
  defaults: timing.tsv summary.tsv default:default nomisched:source_nomisched (the first timing)"""
import csv
import io
import os
import statistics
import sys

d = sys.argv[1]
timing = sys.argv[2] if len(sys.argv) > 2 else "timing.tsv"
summary = sys.argv[3] if len(sys.argv) > 3 else "summary.tsv"
asm_of = dict(a.split(":", 1) for a in sys.argv[4:]) or {"default": "default", "nomisched": "source_nomisched"}


def rows(name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return []
    return list(csv.DictReader(io.open(p, encoding="utf-8-sig"), delimiter="\t"))


best, gates, variants = {}, {}, []
for r in rows(timing):
    rule, order = r["network"].rsplit(".", 1)
    if r["variant"] not in variants:
        variants.append(r["variant"])
    k = (r["variant"], rule, order)
    gates[rule] = int(r["gates"])
    t = (float(r["thr64_ns"]), float(r["thr256_ns"]))
    b = best.get(k)
    best[k] = (min(t[0], b[0]), min(t[1], b[1])) if b else t
asm = {r["network"]: r for r in rows("asm.tsv")}
combos = [(v, o) for v in variants for o in ("before", "after")]
out = []
for rule in sorted(gates, key=gates.get):
    if not all((v, rule, o) in best for v, o in combos):
        continue
    g = gates[rule]
    base = best[(combos[0][0], rule, "before")][1]
    row = {"network": rule, "gates": g}
    for v, o in combos:
        t = best[(v, rule, o)][1]
        row[f"avx2_ns_{v}_{o}"] = f"{t:.2f}"
        row[f"ns_per_gate_{v}_{o}"] = f"{t / g:.4f}"
        if (v, o) != combos[0]:
            row[f"change_{v}_{o}"] = f"{(t / base - 1) * 100:+.1f}%"
    for v, o in combos:
        row[f"u64_ns_{v}_{o}"] = f"{best[(v, rule, o)][0]:.2f}"
    a = asm.get(rule, {})
    for v, o in combos:
        row[f"stack_ops_{v}_{o}"] = a.get(f"{asm_of.get(v, v)}_{o}", "")
    out.append(row)
if not out:
    sys.exit(f"no complete rows in {timing}")
with io.open(os.path.join(d, summary), "w", encoding="utf-8", newline="\n") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]), delimiter="\t")
    w.writeheader()
    w.writerows(out)
print(f"{'network':28s} {'gates':>5s}  AVX2 ns per combination ({', '.join(f'{v}/{o}' for v, o in combos)}), change from {combos[0][0]}/before")
for r in out:
    cells = [r[f"avx2_ns_{combos[0][0]}_before"]] + [f"{r[f'avx2_ns_{v}_{o}']} ({r[f'change_{v}_{o}']})" for v, o in combos[1:]]
    print(f"{r['network']:28s} {r['gates']:5d}  " + " | ".join(cells))
for lo, hi in ((0, 300), (300, 900), (900, 10 ** 6)):
    sel = [r for r in out if lo <= r["gates"] < hi]
    if sel:
        parts = []
        for v, o in combos[1:]:
            ch = [float(r[f"change_{v}_{o}"].rstrip("%")) for r in sel]
            parts.append(f"{v} {o}: median {statistics.median(ch):+.1f}% ({sum(c < 0 for c in ch)} faster, {sum(c > 0 for c in ch)} slower)")
        print(f"{lo}-{hi} gates, {len(sel)} networks: " + "; ".join(parts))
