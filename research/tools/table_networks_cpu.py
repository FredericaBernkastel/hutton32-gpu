"""What an embedded table network is worth on the CPU: GHL's default (base tiles of 2×2 cells,
the table or tree looked up cell by cell, plain cells by events) against base tiles of 8×8 cells
whose floor interprets the network, per rule with an embedded network, on its first pattern in
bench-xl for 65,536 generations, with the CPU alone; and the GPU in the race, which compiles it.

    python research/tools/table_networks_cpu.py [--out LOG]

Golly's time is the cached one of bench-xl (research/out/vs_golly/bench-xl-golly.tsv).
"""
import glob
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import bench_xl_suite as bx  # noqa: E402

RUN = os.path.join(ROOT, "target", "release", "examples", "run.exe" if os.name == "nt" else "run")
GOLLY = os.path.dirname(os.environ.get("BGOLLY") or r"C:\Program Files\golly-5.1-win-64bit\bgolly.exe")


def ghl(pat, rule_file, extra):
    cmd = [RUN, pat, "65536", "--rule", rule_file, "--min-time", "0.5", "--max-runs", "3"] + extra
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout
    except subprocess.TimeoutExpired:
        return None, "timeout"
    m = re.search(r"seconds (\S+) .*hash (\S+) engines (\S*)", out)
    return (float(m.group(1)), m.group(3)) if m else (None, out.strip()[-80:])


def main():
    out_path = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    nets = {os.path.basename(p)[: -len(".netlist")]: sum(1 for l in open(p, encoding="utf-8") if "=" in l.split("#")[0])
            for p in glob.glob(os.path.join(ROOT, "ghl", "src", "rule", "generated", "tables", "*.netlist"))}
    dirs = bx.rule_dirs(GOLLY)
    golly = {}
    cache = os.path.join(ROOT, "research", "out", "vs_golly", "bench-xl-golly.tsv")
    for line in open(cache, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if len(f) > 3 and f[1] == "65536" and f[3]:
            golly[(f[0], f[2])] = float(f[3])
    first = {}
    for line in open(os.path.join(ROOT, "ghl", "tests", "fixtures", "bench_xl.tsv"), encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        name, gens = line.rstrip("\n").split("\t")[:2]
        if gens != "65536":
            continue
        pat = name if os.path.isabs(name) else os.path.join(ROOT, "research", "patterns", name)
        rule = bx.rule_of(open(pat, "rb").read())
        if rule in nets and rule not in first and (name, rule) in golly:
            first[rule] = (name, pat)
    lines = ["rule\tgates\tpattern\tgolly_s\tcpu_2x2_lookups_s\tcpu_8x8_network_s\tnetwork/lookups\tgpu_race_s\tgpu_engine"]
    for rule in sorted(first, key=lambda r: nets[r]):
        name, pat = first[rule]
        rf = next(os.path.join(d, rule + ".rule") for d in dirs if os.path.exists(os.path.join(d, rule + ".rule")))
        a, _ = ghl(pat, rf, ["--config", "auto"])
        b, _ = ghl(pat, rf, ["--config", "auto", "--base-tile", "3"])
        g, ge = ghl(pat, rf, ["--config", "gpu"])
        ratio = f"{b / a:.2f}" if a and b else ""
        row = f"{rule}\t{nets[rule]}\t{os.path.basename(pat)}\t{golly[(name, rule)]:.5f}\t{a if a else ''}\t{b if b else ''}\t{ratio}\t{g if g else ''}\t{ge if g else ''}"
        print(row, flush=True)
        lines.append(row)
    if out_path:
        with open(out_path, "w", newline="\n", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
