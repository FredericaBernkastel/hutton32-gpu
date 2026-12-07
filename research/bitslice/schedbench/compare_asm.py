"""Stack traffic (ymm stores + loads + stack operands) per network, order as embedded (before) and
scheduled (after), for each build variant spills_<variant>.tsv in DIR. Writes DIR/asm.tsv.
usage: python compare_asm.py [DIR]   (default: research/out/schedule)"""
import csv
import glob
import io
import os
import sys

HERE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "out", "schedule")
variants = sorted(os.path.basename(p)[7:-4] for p in glob.glob(os.path.join(HERE, "spills_*.tsv")))
data = {}
gates = {}
for v in variants:
    for r in csv.DictReader(io.open(os.path.join(HERE, f"spills_{v}.tsv"), encoding="utf-8"), delimiter="\t"):
        rule, order = r["network"].rsplit(".", 1)
        gates[rule] = int(r["gates"])
        data[(v, rule, order)] = int(r["stack_stores"]) + int(r["stack_loads"]) + int(r["stack_operands"])
rules = sorted(gates, key=gates.get)
cols = [f"{v}_{o}" for v in variants for o in ("before", "after")]
with io.open(os.path.join(HERE, "asm.tsv"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("network\tgates\t" + "\t".join(cols) + "\n")
    for rule in rules:
        fh.write(f"{rule}\t{gates[rule]}\t" + "\t".join(str(data.get((v, rule, o), "")) for v in variants for o in ("before", "after")) + "\n")
print(f"{'network':28s} {'gates':>5s}  " + "  ".join(f"{v:>22s}" for v in variants))
for rule in rules:
    cells = []
    for v in variants:
        b, a = data.get((v, rule, "before")), data.get((v, rule, "after"))
        cells.append(f"{b:>6} -> {a:<6} {((a / b - 1) * 100 if b else 0):+5.0f}%" if b is not None and a is not None else " " * 22)
    print(f"{rule:28s} {gates[rule]:5d}  " + "  ".join(cells))
for v in variants:
    for lo, hi in ((0, 300), (300, 900), (900, 10 ** 6)):
        sel = [r for r in rules if lo <= gates[r] < hi]
        b = sum(data.get((v, r, "before"), 0) for r in sel)
        a = sum(data.get((v, r, "after"), 0) for r in sel)
        if b:
            print(f"{v}: {lo}-{hi} gates, {len(sel)} networks: {b} -> {a} ({(a / b - 1) * 100:+.1f}%)")
