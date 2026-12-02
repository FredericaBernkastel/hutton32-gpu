"""The size of every pattern of bench-xl as it is loaded: its live cells and the box around them.

    python research/tools/bench_xl_cells.py [--log FILE] [--out FILE]

A case's cell-updates are the cells of its pattern's box at the start times the generations run
(`fig_results.py`, Fig. 8's right-hand plot). The box is GHL's own, of the universe the benchmark
loads: `ghl/examples/run.rs <pattern> 0` with the rule as `ghl/tests/fixtures/vs_golly.py` passes it
prints the population and the bounding box after no generation. Writes
`pattern<TAB>population<TAB>width<TAB>height`, one row per pattern of the log
(research/logs/2026-12-01/bench-xl.tsv), to research/logs/2026-12-02/bench-xl-cells.tsv.
"""
import argparse
import csv
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PAT = os.path.join(ROOT, "research", "patterns")
RULES = os.path.join(ROOT, "research", "rules")
BGOLLY = os.environ.get("BGOLLY") or r"C:\Program Files\golly-5.1-win-64bit\bgolly.exe"
RUN = os.path.join(ROOT, "target", "release", "examples", "run" + (".exe" if os.name == "nt" else ""))


def rule_file(rule):
    """The file of a rule that is neither B/S notation nor built into GHL, found where
    `vs_golly.py` finds it: research/rules, research/rules/golly-3.2, Golly's Rules folder."""
    for d in (RULES, os.path.join(RULES, "golly-3.2"), os.path.join(os.path.dirname(BGOLLY), "Rules")):
        for ext in (".rule", ".table", ".tree"):
            if os.path.exists(os.path.join(d, rule + ext)):
                return os.path.join(d, rule + ext)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=os.path.join(ROOT, "research", "logs", "2026-12-01", "bench-xl.tsv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "logs", "2026-12-02", "bench-xl-cells.tsv"))
    a = ap.parse_args()
    with open(a.log, encoding="utf-8", newline="") as f:
        patterns = sorted({(r["pattern"], r["rule"]) for r in csv.DictReader(f, delimiter="\t")})
    assert len({p for p, _ in patterns}) == len(patterns), "a pattern has one rule"
    rows, failed = [], []
    for p, rule in patterns:
        path = p if os.path.isabs(p) else os.path.join(PAT, p)
        found = rule_file(rule)
        rule_arg = found if found and rule not in ("Hutton32", "Hutton32b") else rule
        out = subprocess.run([RUN, path, "0", "--rule", rule_arg, "--config", "cpu", "--max-runs", "1"], capture_output=True, text=True, errors="replace", timeout=600)
        m = re.search(r"population (\d+) bbox (\d+)x(\d+)", out.stdout + out.stderr)
        if not m:
            failed.append((p, (out.stdout + out.stderr).strip()[-200:]))
            continue
        rows.append((p, m.group(1), m.group(2), m.group(3)))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        f.write("pattern\tpopulation\twidth\theight\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    print(f"{len(rows)} patterns of {len(patterns)} written to {a.out}")
    for p, why in failed:
        print(f"no size: {p}: {why}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
