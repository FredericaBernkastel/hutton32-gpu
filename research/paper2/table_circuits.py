"""Table I of the paper: every gate network GHL embeds, with its size and what
it gains over the rule's lookups on each platform.

    python research/paper2/table_circuits.py [circuits-vs-lut.tsv]

Reads the benchmark of rule forms (research/tools/circuits_vs_lut.py, one row
per rule) and the header of each embedded netlist (states, neighbourhood,
gates, depth, how equality with the table was established). Prints the
Markdown table and a summary of the counts the text quotes. A rule's network
is embedded where it is the default form on the CPU or on the GPU.
"""
import csv
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
GEN = os.path.join(ROOT, "ghl", "src", "rule", "generated")
TSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    ROOT, "research", "logs", "2026-12-06", "circuits-vs-lut.tsv")

CANONICAL = ["Hutton32b", "Hutton32", "Nobili32", "JvN29"]
CITE = {"JvN29": " [@jvn29]", "Hutton32b": " [@hutton32b]",
        "Hutton32": " [@hutton32]", "Nobili32": " [@nobili32]"}
NBHD = {"vonNeumann": "vN", "Moore": "M", "hexagonal": "hex",
        "oneDimensional": "1D"}


def netlist_path(rule, kind):
    if rule in CANONICAL:
        return os.path.join(GEN, rule.lower() + ".netlist")
    if kind == "adder":
        return os.path.join(GEN, "tables", "Life-" + rule.replace("/", "_") + ".netlist")
    return os.path.join(GEN, "tables", rule + ".netlist")


def header(path):
    with open(path, encoding="utf-8") as f:
        head = [next(f) for _ in range(3)]
    m1 = re.match(r"# \S+ \((\d+) states, (\w+), (\d+) transitions\)", head[0])
    proven = head[1].startswith("# Proven")
    m2 = re.search(r"on (\d+) neighbourhoods \(all of them\)", head[1])
    m3 = re.match(r"# (\d+) gates \(AND (\d+), OR (\d+), XOR (\d+), NOT (\d+)\), depth (\d+)", head[2])
    assert m1 and m2 and m3, path
    return {"states": int(m1.group(1)), "nbhd": m1.group(2),
            "transitions": int(m1.group(3)), "proven": proven,
            "neighbourhoods": int(m2.group(1)),
            "gates": int(m3.group(1)), "depth": int(m3.group(6))}


def ratio(x):
    x = float(x)
    return f"{x:.1f}×" if x >= 10 else f"{x:.2f}×"


def cell(value, default_is_network, random=None, why=""):
    if "too short to tell" in why:
        return "tie"
    if value and float(value) > 0:
        text = ratio(value)
        return f"**{text}**" if default_is_network else text
    if random:
        return f"({ratio(random)})"
    return "—"


rows = [r for r in csv.DictReader(
    (l for l in open(TSV, encoding="utf-8") if not l.startswith("#")), delimiter="\t")]
emb = [r for r in rows if r["cpu"] == "network" or r["gpu"] == "network"]


def order(r):
    if r["rule"] in CANONICAL:
        return (0, CANONICAL.index(r["rule"]), "")
    return ({"table": 1, "tree": 2, "adder": 3}[r["kind"]], 0, r["rule"].lower())


emb.sort(key=order)
print("| Rule | States | Neighbours | Gates | Depth | Against | CPU | GPU |")
print("|---|---|---|---|---|---|---|---|")
for r in emb:
    h = header(netlist_path(r["rule"], r["kind"]))
    assert h["gates"] == int(r["gates"]), (r["rule"], h["gates"], r["gates"])
    name = r["rule"] + ("†" if h["proven"] else "") + CITE.get(r["rule"], "")
    if r["kind"] == "adder":
        against = "adder tree"
        cpu = (float(r["engine_adder_s"]) / float(r["engine_network_s"])
               if r["engine_adder_s"] and r["engine_network_s"] else None)
        gpu = None
        if r["gpu_net"] and r["gpu_adder"]:
            g = (float(r["gpu_net"]) / float(r["gpu_adder"])
                 * float(r["gpu_net_shared"]) / float(r["gpu_adder_shared"])) ** 0.5
            gpu = g
        cpu_c = cell(cpu and f"{cpu}", r["cpu"] == "network", why=r["cpu_why"])
        gpu_c = cell(gpu and f"{gpu}", r["gpu"] == "network", why=r["gpu_why"])
    else:
        against = "rule tree" if r["gpu_lookup"] == "tree" else "LUT"
        rnd = None
        if r["gpu_net_random"] and r["gpu_lookup_random"]:
            rnd = float(r["gpu_net_random"]) / float(r["gpu_lookup_random"])
        cpu_c = cell(r["engine_speedup"], r["cpu"] == "network", why=r["cpu_why"])
        gpu_c = cell(r["gpu_speedup"], r["gpu"] == "network",
                     rnd if not r["gpu_speedup"] else None, why=r["gpu_why"])
    print(f"| {name} | {h['states']} | {NBHD.get(h['nbhd'], h['nbhd'])} | {h['gates']} | "
          f"{h['depth']} | {against} | {cpu_c} | {gpu_c} |")

both = [r["rule"] for r in emb if r["cpu"] == "network" and r["gpu"] == "network"]
gpu_only = [r["rule"] for r in emb if r["gpu"] == "network" and r["cpu"] != "network"]
cpu_only = [r["rule"] for r in emb if r["cpu"] == "network" and r["gpu"] != "network"]
lost = [r["rule"] for r in rows if r not in emb]
undecided = [r["rule"] for r in emb if "not decided" in r["decided_by"]]
print()
print(f"embedded: {len(emb)} of {len(rows)} rules; network default on both: {len(both)}, "
      f"GPU only: {len(gpu_only)}, CPU only: {len(cpu_only)}")
print("not embedded:", ", ".join(lost))
print("embedded without a real pattern:", ", ".join(undecided))
print("gates of the embedded:", sum(int(r["gates"]) for r in emb))
