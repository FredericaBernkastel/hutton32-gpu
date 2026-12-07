"""Compare a re-timed vs_golly result with the earlier one, case by case.

    python research/logs/2026-12-07/retime/compare.py OLD.tsv NEW.tsv [NEW2.tsv ...]

Prints, for both configurations (auto, gpu): the cases, how many GHL wins, the median ratio
(Golly's time over GHL's), how many reach 10x, the cases whose final state differs, and the cases
whose ratio moved by more than a quarter, with the engines that won before and now. Several NEW
files (the halves of bench-xl) are read as one.
"""
import csv
import statistics
import sys


def rows(path):
    with open(path, encoding="utf-8") as f:
        lines = [l for l in f if not l.startswith("#")]
    return {(r["pattern"], r["generations"], r["rule"]): r for r in csv.DictReader(lines, delimiter="\t")}


def num(x):
    """A number, or None for an empty cell or nan (a run that did not finish)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


old = rows(sys.argv[1])
new = {}
for p in sys.argv[2:]:
    new.update(rows(p))
both = [k for k in new if k in old]
print(f"cases: old {len(old)}, new {len(new)}, in both {len(both)}; only new {len(set(new) - set(old))}, only old {len(set(old) - set(new))}")
for cfg in ("auto", "gpu"):
    col = f"ghl_{cfg}_x"
    o = [num(old[k][col]) for k in both]
    n = [num(new[k][col]) for k in both]
    pairs = [(a, b, k) for a, b, k in zip(o, n, both) if a and b]
    nn = [b for _, b, _ in pairs]
    oo = [a for a, _, _ in pairs]
    print(f"\n{cfg}: {len(pairs)} cases with both ratios")
    print(f"  GHL faster: old {sum(x > 1 for x in oo)}, new {sum(x > 1 for x in nn)}")
    print(f"  median ratio: old {statistics.median(oo):.2f}, new {statistics.median(nn):.2f}")
    print(f"  at 10x or more: old {sum(x >= 10 for x in oo)}, new {sum(x >= 10 for x in nn)}")
    moved = sorted(pairs, key=lambda p: p[1] / p[0])
    big = [p for p in moved if p[1] / p[0] < 0.75 or p[1] / p[0] > 1.25]
    print(f"  moved by more than a quarter: {len(big)}")
    for a, b, k in big:
        eng_o = old[k].get("engines", "")
        eng_n = new[k].get("engines", "")
        print(f"    {b / a:5.2f}  {a:8.2f} -> {b:8.2f}  {k[2]:18s} {k[1]:>8s} {k[0][-60:]}  [{eng_o} -> {eng_n}]")
diff = [k for k in new if "DIFFERS" in new[k].get("state", "")]
print(f"\nfinal states differing from Golly's: {len(diff)}", diff[:10])
unknown = sum("?" in new[k].get("state", "") for k in new)
print(f"final states not compared ('?'): {unknown}")
slower = {cfg: [k for k in new if (num(new[k][f'ghl_{cfg}_x']) or 99) < 1] for cfg in ("auto", "gpu")}
for cfg, ks in slower.items():
    print(f"GHL slower than Golly ({cfg}): {len(ks)}")
