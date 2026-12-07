"""Emit `circuits_generic.rs` from the netlists of this folder.

    python ghl/src/rule/generated/emit.py

Each netlist (`INPUT ...`, `tN = NOT a | AND a b | OR a b | XOR a b`, `OUTPUT oK signal`) becomes a
Rust function generic in the word type (`Lanes`: 64 cells in a `u64`, 256 in an AVX2 register):
element k of an argument is bit k of the state of the cell at that position. The netlists are
checked against the rules' tables on all 2^25 neighbourhoods by the tests of `rule::hutton`.

The gate order comes from research/logs/2026-12-07/gate-order/order.tsv (the timing in GHL's build,
without pins): where it says `after`, the netlist of research/out/schedule/after (the same gates, put
in an order that keeps fewer values live by `netlist-schedule`, proven equal) is copied over the one
here, where it says `before` that of research/out/schedule/before, so that the netlist of this
folder and the code stay one source; where those folders are missing the netlist here is used as it
is. The gates are written in that order, and LLVM schedules them as it will.
"""
import csv
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
ORDER = os.path.join(ROOT, "research", "logs", "2026-12-07", "gate-order", "order.tsv")
ORDERS = os.path.join(ROOT, "research", "out", "schedule")
# (function, netlist file)
CIRCUITS = [("hutton32b_step", "hutton32b.netlist"), ("hutton32_step", "hutton32.netlist"), ("nobili32_step", "nobili32.netlist"), ("jvn29_step", "jvn29.netlist")]
POSITIONS = "cnesw"


def orders():
    """network -> order (`before` or `after`) from order.tsv."""
    out = {}
    if os.path.exists(ORDER):
        with open(ORDER, encoding="utf-8") as f:
            for r in csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"):
                out[r["network"]] = r["order"]
    return out


def signal(name, gates):
    if name in ("0", "ZERO"):
        return "W::ZERO"
    if name in ("1", "ONE"):
        return "W::ONES"
    m = re.fullmatch(r"([cnesw])(\d+)", name)
    if m and name not in gates:
        return f"{m.group(1)}[{m.group(2)}]"
    return name


def emit(fn, path):
    lines = [l.split("#")[0].strip() for l in open(path, encoding="utf-8")]
    lines = [l for l in lines if l]
    inputs, gates, outputs = [], {}, {}
    body = []
    for l in lines:
        t = l.split()
        if t[0] == "INPUT":
            inputs += t[1:]
        elif t[0] == "OUTPUT":
            outputs[int(t[1][1:])] = t[2]
        else:
            assert t[1] == "=", l
            name, op, args = t[0], t[2], t[3:]
            a = [signal(x, gates) for x in args]
            gates[name] = True
            if op == "NOT":
                body.append(f"  let {name} = !{a[0]};")
            else:
                sym = {"AND": "&", "OR": "|", "XOR": "^"}[op]
                body.append(f"  let {name} = {a[0]} {sym} {a[1]};")
    bits = len(outputs)
    assert sorted(inputs) == sorted(f"{p}{k}" for p in POSITIONS for k in range(bits)), "von Neumann inputs of every bit"
    outs = ", ".join(signal(outputs[k], gates) for k in range(bits))
    sig = ", ".join(f"{p}: [W; {bits}]" for p in POSITIONS)
    head = f"/// `{os.path.basename(path)}`: {len(gates)} gates.\n#[inline(always)]\npub fn {fn}<W: Lanes>({sig}) -> [W; {bits}] {{\n"
    return head + "\n".join(body) + f"\n  [{outs}]\n}}\n", len(gates)


def main():
    dec = orders()
    out = ["// The circuits of the canonical rules, generic in the word type (`Lanes`); emitted from the netlists", "// of this folder by `emit.py`. Do not edit."]
    for fn, name in CIRCUITS:
        path = os.path.join(HERE, name)
        net = name[: -len(".netlist")]
        order = dec.get(net)
        src = os.path.join(ORDERS, order, name) if order else None
        if src and os.path.exists(src):
            shutil.copyfile(src, path)
        if not os.path.exists(path):
            continue
        text, n = emit(fn, path)
        out.append(text)
        print(f"{fn}: {n} gates from {name} ({order or 'as it is'})")
    with open(os.path.join(HERE, "circuits_generic.rs"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


main()
