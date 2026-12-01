"""Netlists that compute the same function with the same gates at another depth.

usage: python depth_variants.py NETLIST OUT_DIR [--modes min,max,mix50] [--seed N]

Every maximal tree of one associative operation (AND, OR or XOR) whose inner gates feed only
their parent is regrouped: `min` pairs its leaves by arrival time, the two earliest first (the
least depth such a tree can have), `max` makes it a chain with the latest leaf at the bottom (the
most), `mixP` does one or the other at random, `min` with probability P percent. Gates, their
operations and the signals they read from outside the trees stay as they are, so only the depth
and the order of evaluation change. Each variant is written as NAME-MODE.netlist; check it against
the rule with `ruletable2netlist RULE --check FILE`.
"""
from __future__ import annotations

import argparse
import heapq
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bitslice"))
from xag import Netlist  # noqa: E402

ASSOC = ("AND", "OR", "XOR")


def regroup(nl: Netlist, mode: str, rng: random.Random) -> Netlist:
    users: dict[str, list[str]] = {}
    op_of = {name: op for name, op, _, _ in nl.gates}
    for name, op, a, b in nl.gates:
        for x in (a, b):
            if x is not None:
                users.setdefault(x, []).append(name)
    outs = set(nl.outputs.values())

    def inner(sig: str, op: str) -> bool:
        """`sig` is a gate of `op` that only one gate of `op` reads, and no output."""
        u = users.get(sig, [])
        return op_of.get(sig) == op and sig not in outs and len(u) == 1 and op_of[u[0]] == op

    gate = {name: (op, a, b) for name, op, a, b in nl.gates}

    def leaves(sig: str, op: str, acc: list[str]) -> None:
        for x in gate[sig][1:]:
            if inner(x, op):
                leaves(x, op, acc)
            else:
                acc.append(x)

    out = Netlist(inputs=nl.inputs)
    depth = {s: 0 for s in nl.inputs}
    depth["0"] = depth["1"] = 0
    rename: dict[str, str] = {s: s for s in nl.inputs}
    rename["0"], rename["1"] = "0", "1"
    count = 0

    def emit(op: str, a: str, b: str | None) -> str:
        nonlocal count
        name = f"t{count}"
        count += 1
        out.gates.append((name, op, a, b))
        depth[name] = (depth[a] if b is None else max(depth[a], depth[b])) + 1
        return name

    for name, op, a, b in nl.gates:
        if op == "NOT":
            rename[name] = emit("NOT", rename[a], None)
            continue
        if inner(name, op):
            continue  # its root regroups it
        ls: list[str] = []
        leaves(name, op, ls)
        ls = [rename[x] for x in ls]
        how = mode
        if mode.startswith("mix"):
            how = "min" if rng.random() * 100 < int(mode[3:]) else "max"
        if how == "min":
            heap = [(depth[x], i, x) for i, x in enumerate(ls)]
            heapq.heapify(heap)
            k = len(ls)
            while len(heap) > 1:
                _, _, x = heapq.heappop(heap)
                _, _, y = heapq.heappop(heap)
                g = emit(op, x, y)
                heapq.heappush(heap, (depth[g], k, g))
                k += 1
            rename[name] = heap[0][2]
        elif how == "max":
            ls.sort(key=lambda x: -depth[x])
            acc = ls[0]
            for x in ls[1:]:
                acc = emit(op, acc, x)
            rename[name] = acc
        else:
            raise SystemExit(f"unknown mode {mode}")
    out.outputs = {o: rename[s] for o, s in nl.outputs.items()}
    assert len(out.gates) == len(nl.gates), (len(out.gates), len(nl.gates))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("netlist")
    ap.add_argument("out_dir")
    ap.add_argument("--modes", default="min,max")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name")
    a = ap.parse_args()
    nl = Netlist.from_text(open(a.netlist, encoding="utf-8").read())
    stem = a.name or os.path.splitext(os.path.basename(a.netlist))[0]
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"{stem}: {len(nl.gates)} gates, depth {nl.depth()}, at most {nl.max_live()} live")
    for mode in a.modes.split(","):
        v = regroup(nl, mode, random.Random(a.seed))
        path = os.path.join(a.out_dir, f"{stem}-{mode}.netlist")
        head = f"{stem} regrouped ({mode}) by depth_variants.py from {os.path.basename(a.netlist)}\n{len(v.gates)} gates, depth {v.depth()}"
        open(path, "w", encoding="utf-8", newline="\n").write(v.to_text(head))
        print(f"  {mode:6s} {len(v.gates)} gates, depth {v.depth()}, at most {v.max_live()} live -> {path}")


if __name__ == "__main__":
    main()
