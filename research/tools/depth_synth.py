"""Synthetic gate networks of a chosen size and depth, for measuring what depth costs a kernel.

usage: python depth_synth.py OUT_DIR --gates 342 --depths 8,16,32,64,128 [--seed N]

Each network has the interface of a 32-state von Neumann rule (inputs c0..c4 n0..n4 e0..e4 s0..s4
w0..w4, outputs o0..o4), so the CPU and GPU harnesses run it like a rule's circuit. Its gates
form `depth` layers of equal width: every gate reads one gate of the layer before (which makes
the depth exact) and one signal from anywhere earlier, preferring signals nothing reads yet, and
the operations are AND, OR and XOR in the proportions of the rules' circuits. Signals that nothing
reads at the end are folded into the outputs, so that a compiler cannot drop a gate. The function
computed means nothing.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bitslice"))
from xag import Netlist  # noqa: E402

INPUTS = [f"{c}{b}" for c in "cnesw" for b in range(5)]


def synth(gates: int, depth: int, rng: random.Random) -> Netlist:
    nl = Netlist(inputs=INPUTS)
    width = max(1, round(gates / depth))
    layers: list[list[str]] = [list(INPUTS)]
    unread: set[str] = set(INPUTS)
    count = 0
    ops = ["AND"] * 45 + ["OR"] * 25 + ["XOR"] * 20 + ["NOT"] * 10

    def pick(pool: list[str]) -> str:
        fresh = [s for s in pool if s in unread]
        return rng.choice(fresh or pool)

    earlier: list[str] = list(INPUTS)
    for _ in range(depth):
        layer = []
        for _ in range(width):
            a = pick(layers[-1])
            op = rng.choice(ops)
            name = f"t{count}"
            count += 1
            if op == "NOT":
                nl.gates.append((name, "NOT", a, None))
                unread.discard(a)
            else:
                b = pick([s for s in earlier if s != a] or earlier)
                nl.gates.append((name, op, a, b))
                unread.discard(a)
                unread.discard(b)
            unread.add(name)
            layer.append(name)
        layers.append(layer)
        earlier += layer
    # the last layer and whatever else is unread go to five outputs by XOR
    left = [s for s in earlier if s in unread and not s.startswith(tuple("cnesw"))]
    outs: list[list[str]] = [[] for _ in range(5)]
    for i, s in enumerate(left):
        outs[i % 5].append(s)
    for o in range(5):
        if not outs[o]:
            outs[o].append(layers[-1][o % len(layers[-1])])
        # pairwise, which adds the least depth
        level = outs[o]
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level) - 1, 2):
                name = f"t{count}"
                count += 1
                nl.gates.append((name, "XOR", level[i], level[i + 1]))
                nxt.append(name)
            if len(level) % 2:
                nxt.append(level[-1])
            level = nxt
        nl.outputs[f"o{o}"] = level[0]
    return nl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--gates", type=int, default=342)
    ap.add_argument("--depths", default="8,16,32,48,64,80,96,128,171")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for d in (int(x) for x in a.depths.split(",")):
        nl = synth(a.gates, d, random.Random(a.seed * 1000 + d))
        path = os.path.join(a.out_dir, f"synth{a.gates}-d{d:03d}.netlist")
        open(path, "w", encoding="utf-8", newline="\n").write(nl.to_text(f"synthetic: {a.gates} gates in {d} layers by depth_synth.py\n{len(nl.gates)} gates, depth {nl.depth()}"))
        print(f"{path}: {len(nl.gates)} gates, depth {nl.depth()}, at most {nl.max_live()} live")


if __name__ == "__main__":
    main()
