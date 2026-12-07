"""Emit `tables.rs`, `tables_compiled.rs` and copy `tables/*.netlist`: the gate networks of rule
tables and trees beyond the four canonical rules, which a rule file whose first rule section is one
of these receives, and the compiled code that runs them on the CPU.

    python ghl/src/rule/generated/emit_tables.py [--all] [--decisions TSV] [--netlists DIR]
                                                 [--orders DIR] [--gate-order TSV] [--rules DIR ..]

--netlists DIR holds one `<rule>.netlist` per rule, as `ruletable2netlist` writes them (default: the
batch results in research/logs/2026-12-01/circuits/netlists). The gate order comes from the timing
in GHL's build without pins, --gate-order TSV (research/logs/2026-12-07/gate-order/order.tsv): where a
network's `order` is `after`, the netlist of `<--orders DIR>/after` (research/out/schedule/after: the
same gates put in an order that keeps fewer values live by `netlist-schedule`, proven equal)
replaces the batch's; the gates are written in that order, and LLVM schedules them as it will. The rule files are looked up by name
in the --rules DIRs (default: research/rules, research/rules/golly-3.2 and Golly 5.1's Rules
folder). A network is a candidate when its rule file's first rule section is a `@TABLE` or a
`@TREE` (the section Golly runs), the network has gates, and the rule is none of the four canonical
ones, whose circuits are compiled by `emit.py`.

Which candidates are embedded, and where each runs, comes from measurement: --decisions TSV (default
research/logs/2026-12-06/circuits-vs-lut.tsv, written by research/tools/circuits_vs_lut.py) has a row
per rule with `cpu` and `gpu` columns, `network` where the network outran the platform's lookups
(the CPU: 2x2 lookups at engine level; the GPU: its byte-LUT or tree kernel) and `lookups` where it
did not. A network is embedded when it wins on at least one platform. With --all every candidate is
embedded (the decisions of the TSV where it has them, otherwise the GPU only, as a network compiled
at run time): the build the measurement runs on.

--life DIR holds the compiled networks of Life-like rules on the Moore neighbourhood,
`B<counts>_S<counts>.netlist` (research/out/life, from ruletable2netlist; its `life.tsv` names the
suite rule whose measurement decides each, B0 rules by the halves Golly's conversion makes). They are
keyed by their B and S sets; where a platform runs them, or where the LUT outran the adder tree, the
entry carries the choice (`Use::Network`, `Adder`, `Lookups`); a rule whose adder tree won on both
platforms gets no entry.

The key of a section is `table_key` of `rule::hutton`: FNV-1a (64 bits) over the section's lines
with comments cut off, surrounding white space trimmed, runs of white space made one space, and
empty lines dropped, joined by `\\n`. A copy of a rule file that differs in comments or spacing gets
the network; one that differs otherwise does not.

`tables_compiled.rs` has one function per network, generic in the word type (`Lanes`: 64 cells in a
`u64`, 256 in an AVX2 register), as `emit.py` writes the canonical circuits, and two entry points per
network the engines call through a pointer: the `u64` one and the AVX2 one.
"""
import argparse
import csv
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CANONICAL = {"Hutton32", "Hutton32b", "Nobili32", "JvN29"}
DEFAULT_NETLISTS = os.path.join(ROOT, "research", "logs", "2026-12-01", "circuits", "netlists")
DEFAULT_ORDERS = os.path.join(ROOT, "research", "out", "schedule")
DEFAULT_GATE_ORDER = os.path.join(ROOT, "research", "logs", "2026-12-07", "gate-order", "order.tsv")
DEFAULT_DECISIONS = os.path.join(ROOT, "research", "logs", "2026-12-06", "circuits-vs-lut.tsv")
DEFAULT_LIFE = os.path.join(ROOT, "research", "out", "life")
DEFAULT_RULES = [os.path.join(ROOT, "research", "rules"), os.path.join(ROOT, "research", "rules", "golly-3.2"), r"C:\Program Files\golly-5.1-win-64bit\Rules"]
# the positions of `cpu::leaf` (IC, IN, INE, IE, ISE, IS, ISW, IW, INW)
POSITIONS = ["c", "n", "ne", "e", "se", "s", "sw", "w", "nw"]


def sections(text):
    """(name, body) of every section, as Golly splits a .rule file: a line starting with '@' and an
    upper-case letter starts one."""
    out, name, body = [], None, []
    for line in text.splitlines():
        if re.match(r"@[A-Z]", line):
            if name is not None:
                out.append((name, "\n".join(body)))
            name, body = line.split()[0], []
        elif name is not None:
            body.append(line)
    if name is not None:
        out.append((name, "\n".join(body)))
    return out


def table_key(body):
    lines = []
    for line in body.splitlines():
        line = re.sub(r"\s+", " ", line.split("#")[0].strip())
        if line:
            lines.append(line)
    h = 0xCBF29CE484222325
    for b in "\n".join(lines).encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def parse(path):
    """(inputs, gates [(name, op, args)], outputs {k: signal}) of a netlist file."""
    inputs, gates, outputs = [], [], {}
    for line in open(path, encoding="utf-8"):
        t = line.split("#")[0].split()
        if not t:
            continue
        if t[0] == "INPUT":
            inputs += t[1:]
        elif t[0] == "OUTPUT":
            outputs[int(t[1][1:])] = t[2]
        else:
            assert t[1] == "=", line
            gates.append((t[0], t[2], t[3:]))
    return inputs, gates, outputs


def gate_count(path):
    return len(parse(path)[1])


def ident(rule):
    s = re.sub(r"[^0-9a-zA-Z]+", "_", rule).strip("_").lower()
    return "net_" + s if s[0].isdigit() else s


def emit_fn(fn, rule, path):
    """The generic function of one network, its two entry points and its row of `TABLES`."""
    inputs, gates, outputs = parse(path)
    bits = len(outputs)
    assert 1 <= bits <= 8, f"{rule}: {bits} planes"
    names = {g[0] for g in gates}
    # the gates the outputs need, and the inputs they read
    by_name = {g[0]: g for g in gates}
    need, stack = set(), [outputs[k] for k in range(bits)]
    while stack:
        s = stack.pop()
        if s in need or s in ("0", "1", "ZERO", "ONE"):
            continue
        need.add(s)
        if s in by_name:
            stack += by_name[s][2]
    used_inputs = []
    for name in inputs:
        if name in need:
            m = re.fullmatch(r"([a-z]+)(\d+)", name)
            assert m and m.group(1) in POSITIONS and name not in names, f"{rule}: input {name}"
            used_inputs.append((int(m.group(2)), POSITIONS.index(m.group(1)), name))

    def sig(s):
        if s in ("0", "ZERO"):
            return "W::ZERO"
        if s in ("1", "ONE"):
            return "W::ONES"
        return s

    body = [f"  let {name} = nb[{k}][{p}];" for k, p, name in used_inputs]
    for name, op, args in gates:
        if name not in need:
            continue
        a = [sig(x) for x in args]
        if op == "NOT":
            body.append(f"  let {name} = !{a[0]};")
        else:
            gate = f"{a[0]} {dict(AND='&', OR='|', XOR='^')[op]} {a[1]}"
            body.append(f"  let {name} = {gate};")
    body += [f"  o[{k}] = {sig(outputs[k])};" for k in range(bits)]
    n = sum(1 for g in gates if g[0] in need)
    text = (
        f"/// {rule} (`{os.path.basename(path)}`): {n} gates, {bits} plane(s).\n"
        f"#[inline(always)]\nfn {fn}<W: Lanes>(nb: &[[W; 9]; 8], o: &mut [W; 8]) {{\n" + "\n".join(body) + "\n}\n"
        f"fn {fn}_u64(nb: &[[u64; 9]; 8], o: &mut [u64; 8]) {{\n  {fn}(nb, o)\n}}\n"
        f"#[cfg(target_arch = \"x86_64\")]\n#[target_feature(enable = \"avx2\")]\nunsafe fn {fn}_avx2(nb: &[[Y; 9]; 8], o: &mut [Y; 8]) {{\n  {fn}(nb, o)\n}}\n"
    )
    ins = ", ".join(f"({k}, {p})" for k, p, _ in used_inputs)
    row = f'  Compiled {{ name: "{rule}", planes: {bits}, gates: {n}, inputs: &[{ins}], u64: {fn}_u64, #[cfg(target_arch = "x86_64")] avx2: {fn}_avx2 }},'
    return text, row, n


USES = {"network": "Network", "adder": "Adder", "lookups": "Lookups"}


def read_decisions(path):
    """From the measurement's TSV: rule -> (cpu, gpu, netlist, cpu_why, gpu_why) with `cpu` and `gpu`
    the `Use` that computes the rule there (Network, Adder, Lookups), for the candidate networks
    (`kind` table or tree) and the Life-like rules of the suite (`kind` adder, by suite rule), and
    [(rule, cpu_why, gpu_why)] of the rules whose forms come from elsewhere (the canonical circuits;
    Life-like rules that keep their adder trees)."""
    out, measured = {}, []
    if not os.path.exists(path):
        return out, measured
    with open(path, encoding="utf-8") as f:
        rows = csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t")
        for r in rows:
            cpu, gpu = USES.get(r.get("cpu", "")), USES.get(r.get("gpu", ""))
            if cpu is None or gpu is None:
                continue
            if r.get("kind") in ("circuit", "adder"):
                measured.append((r["rule"], r.get("cpu_why", ""), r.get("gpu_why", "")))
            if r.get("kind") != "circuit":
                out[r["rule"]] = (cpu, gpu, r.get("netlist", "") or "", r.get("cpu_why", ""), r.get("gpu_why", ""))
    return out, measured


def gate_orders(path):
    """network -> order (`before` or `after`) of the gate-order timing without pins."""
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"):
                out[r["network"]] = r["order"]
    return out


def life_candidates(lifedir):
    """(name, birth, survive, netlist path, suite rule whose measurement decides it) of the compiled
    networks of Life-like rules: `<B..>_<S..>.netlist` in `lifedir`, the suite rules from its
    `life.tsv` (the first one named)."""
    suite = {}
    tsv = os.path.join(lifedir, "life.tsv")
    if os.path.exists(tsv):
        with open(tsv, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                suite[r["network"]] = r["suite rules"].split(",")[0].strip()
    out = []
    for name in sorted(os.listdir(lifedir)) if os.path.isdir(lifedir) else []:
        m = re.fullmatch(r"B(\d*)_S(\d*)\.netlist", name)
        if not m:
            continue
        birth = sum(1 << int(d) for d in m.group(1))
        survive = sum(1 << int(d) for d in m.group(2))
        rule = f"B{m.group(1)}/S{m.group(2)}"
        out.append((rule, birth, survive, os.path.join(lifedir, name), suite.get(rule, rule)))
    return out


def rs(text):
    """A Rust string literal."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="embed every candidate (the measurement's build)")
    ap.add_argument("--decisions", default=DEFAULT_DECISIONS)
    ap.add_argument("--netlists", default=DEFAULT_NETLISTS)
    ap.add_argument("--orders", default=DEFAULT_ORDERS)
    ap.add_argument("--gate-order", default=DEFAULT_GATE_ORDER)
    ap.add_argument("--rules", nargs="*", default=DEFAULT_RULES)
    ap.add_argument("--life", default=DEFAULT_LIFE)
    args = ap.parse_args()
    decisions, measured = read_decisions(args.decisions)
    orders = gate_orders(args.gate_order)
    outdir = os.path.join(HERE, "tables")
    if os.path.isdir(outdir):
        shutil.rmtree(outdir)
    os.makedirs(outdir)
    rows = []
    for name in sorted(os.listdir(args.netlists), key=str.lower):
        if not name.endswith(".netlist"):
            continue
        rule = name[: -len(".netlist")]
        if rule in CANONICAL:
            continue
        path = os.path.join(args.netlists, name)
        order = orders.get(rule, "before")
        if order == "after" and os.path.exists(os.path.join(args.orders, "after", name)):
            path = os.path.join(args.orders, "after", name)
        if gate_count(path) == 0:
            print(f"skip {rule}: no gates (the rule leaves every cell as it is)")
            continue
        src = next((os.path.join(d, rule + ".rule") for d in args.rules if os.path.exists(os.path.join(d, rule + ".rule"))), None)
        if src is None:
            print(f"skip {rule}: no rule file")
            continue
        secs = [s for s in sections(open(src, encoding="utf-8", errors="replace").read()) if s[0] in ("@TABLE", "@TREE")]
        if not secs:
            print(f"skip {rule}: no @TABLE or @TREE")
            continue
        if rule in decisions:
            cpu, gpu, _, cpu_why, gpu_why = decisions[rule]
        elif args.all:
            cpu, gpu, cpu_why, gpu_why = "Lookups", "Network", "", ""
        else:
            print(f"skip {rule}: not measured ({os.path.relpath(args.decisions, ROOT)})")
            continue
        if "Network" not in (cpu, gpu) and not args.all:
            # (not embedded; the measurement stays, the reason a rule of this file runs on lookups)
            print(f"skip {rule}: the network lost on the CPU and on the GPU")
            measured.append((rule, cpu_why, gpu_why))
            continue
        shutil.copyfile(path, os.path.join(outdir, rule + ".netlist"))
        rows.append((rule, secs[0][0], table_key(secs[0][1]), rule + ".netlist", gate_count(path), src, cpu, gpu, cpu_why, gpu_why))
    # the compiled networks of Life-like rules: keyed by their B and S sets on the Moore
    # neighbourhood; embedded where a platform runs them, or where the LUT outran the adder tree
    # (the entry carries that choice); a rule that keeps its adder tree on both needs no entry
    for rule, birth, survive, path, suite in life_candidates(args.life):
        if suite in decisions:
            cpu, gpu, _, cpu_why, gpu_why = decisions[suite]
        elif args.all:
            cpu, gpu, cpu_why, gpu_why = "Adder", "Adder", "", ""
        else:
            print(f"skip {rule}: not measured ({suite})")
            continue
        if (cpu, gpu) == ("Adder", "Adder") and not args.all:
            print(f"skip {rule}: the adder tree of {suite} won on the CPU and on the GPU")
            continue
        name = "Life-" + os.path.basename(path)
        shutil.copyfile(path, os.path.join(outdir, name))
        rows.append((rule, "@LIFE", birth | survive << 16, name, gate_count(path), path, cpu, gpu, cpu_why, gpu_why))
    keys = [(r[1] == "@LIFE", r[2]) for r in rows]
    assert len(set(keys)) == len(keys), "two entries with one key"
    out = [
        "// The gate networks of rule tables and trees other than the canonical four, keyed by `table_key` of",
        "// the rule file's first `@TABLE` or `@TREE` section, and where each runs; emitted by",
        "// `emit_tables.py` from the netlists in `tables/` and the measurement's decisions. Do not edit.",
        "",
        "use super::hutton::{Embedded, Keyed};",
        "use super::Use;",
        "",
        "pub(crate) const TABLE_CIRCUITS: &[Embedded] = &[",
    ]
    for rule, sec, key, name, g, src, cpu, gpu, cpu_why, gpu_why in rows:
        keyed = {"@TABLE": "Table", "@TREE": "Tree", "@LIFE": "Life"}[sec]
        out.append(
            f'  Embedded {{ name: "{rule}", keyed: Keyed::{keyed}, key: 0x{key:016x}, netlist: include_str!("tables/{name}"), '
            f"cpu: Use::{cpu}, gpu: Use::{gpu}, cpu_why: {rs(cpu_why)}, gpu_why: {rs(gpu_why)} }}, // {g} gates"
        )
    out.append("];")
    out.append("")
    out.append("/// `(rule, why on the CPU, why on the GPU)`: the measurement behind the forms of rules whose")
    out.append("/// networks are compiled elsewhere (the canonical circuits, the adder trees of Life-like rules)")
    out.append("/// or not embedded (a network that lost to the lookups on both platforms).")
    out.append("pub(crate) const MEASURED: &[(&str, &str, &str)] = &[")
    for rule, cw, gw in measured:
        out.append(f"  ({rs(rule)}, {rs(cw)}, {rs(gw)}),")
    out.append("];")
    with open(os.path.join(HERE, "tables.rs"), "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    fns, table = [], []
    for rule, sec, key, name, g, src, cpu, gpu, _, _ in rows:
        text, row, _ = emit_fn(ident(rule), rule, os.path.join(outdir, name))
        fns.append(text)
        table.append(row)
    comp = [
        "// The networks of `tables.rs` compiled for the CPU, generic in the word type (`Lanes`), with an",
        "// entry point per word type; emitted by `emit_tables.py`. Do not edit.",
        "",
        "\n".join(fns),
        "/// The compiled networks, in the order of `rule::tables::TABLE_CIRCUITS`.",
        f"pub static TABLES: [Compiled; {len(table)}] = [",
        "\n".join(table),
        "];",
        "",
    ]
    with open(os.path.join(HERE, "tables_compiled.rs"), "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(comp))
    print(f"{len(rows)} networks to tables.rs and tables_compiled.rs")
    for rule, sec, key, name, g, src, cpu, gpu, _, _ in rows:
        print(f"  {rule:28s} {sec:7s} {g:5d} gates  {key:016x}  cpu {cpu:8s} gpu {gpu:8s} {src}")


if __name__ == "__main__":
    main()
