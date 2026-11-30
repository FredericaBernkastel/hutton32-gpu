"""The paper's figures on the rule as a circuit, drawn from GHL's own data; no number is typed in.

    fig_rule_cost.svg    one word of 32 real cells evaluated three ways (branches, a lookup table,
                         a bit-sliced gate network), and what the last two cost against the bytes
                         of table a kernel must keep cached
    fig_circuits.svg     a rule table on its way to a gate network, and the four networks GHL embeds,
                         each drawn in full

    cargo run --release -p ghl --example figparts      (writes research/out/figparts/)
    python research/tools/fig_rule.py                  (writes research/figures/)

Sources: research/out/figparts/ (ghl/examples/figparts.rs: the cells, the table entries they
address); ghl/src/rule/generated/*.netlist (the embedded circuits) and Hutton32b.rule (the icons
of the states, as Golly draws them); the logs in research/logs/2026-11-30: rule-forms-gpu.txt and
rule-forms-cpu.txt (reproduce.sh targets of the same names: the first design's harness running the
circuit GHL embeds), cpu-caches.txt (tools/cpu_caches.py), rule-compile.txt (ruletable2netlist), and
rule-optimise-jvn29.txt (the run that made JvN29's embedded circuit, 2026-11-29).
"""
import glob
import json
import math
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ddfig as dd  # noqa: E402
from ddfig import BLUE, GREY, INK, MID, VERMILION, Svg  # noqa: E402

ROOT = os.path.join(HERE, "..", "..")
DATA = os.path.join(HERE, "..", "out", "figparts")
LOGS = os.path.join(HERE, "..", "logs")
OUT = os.path.join(HERE, "..", "figures")
GENERATED = os.path.join(ROOT, "ghl", "src", "rule", "generated")

# the rules' colour in every figure of the paper: blue for rules of many states
dd.entities({"Hutton32b": BLUE, "Hutton32": BLUE, "JvN29": BLUE, "Nobili32": BLUE})

# The evaluation GPU's caches, from the vendor's description of the GB206 die as recorded in
# sources/search_20261130_012901_rtx5060ti_gb206_architecture.json (the headline figure's block
# diagram, tools/fig_gpu_tiles.py, uses the same two numbers)
GPU_L1 = 128 << 10        # bytes of L1 and shared memory per streaming multiprocessor
GPU_L2 = 32 << 20         # bytes of L2 on the die
LANES_GPU, LANES_CPU = 32, 256          # cells per u32 word of a GPU thread; per AVX2 register


# ---- data ------------------------------------------------------------------------------------------

class Net:
    """A netlist file of ca-rule: INPUT names, `t = OP a [b]` in evaluation order, OUTPUT name signal."""

    def __init__(self, path):
        self.inputs, self.gates, self.outputs, self.order = [], {}, {}, []
        for line in open(path, encoding="utf-8"):
            t = line.split("#")[0].split()
            if not t:
                continue
            if t[0] == "INPUT":
                self.inputs += t[1:]
            elif t[0] == "OUTPUT":
                self.outputs[t[1]] = t[2]
            else:
                assert t[1] == "=" and t[2] in ("AND", "OR", "XOR", "NOT"), line
                self.gates[t[0]] = (t[2], t[3:])
                self.order.append(t[0])

    def evaluate(self, words, mask):
        """Every signal for the given input words: bit i of every word belongs to cell i."""
        v = dict(words)
        for n in self.order:
            op, a = self.gates[n]
            v[n] = (~v[a[0]] & mask) if op == "NOT" else v[a[0]] & v[a[1]] if op == "AND" else v[a[0]] | v[a[1]] if op == "OR" else v[a[0]] ^ v[a[1]]
        return v

    def count(self):
        c = {}
        for op, _ in self.gates.values():
            c[op] = c.get(op, 0) + 1
        return c

    def depth(self):
        lvl = {i: 0 for i in self.inputs}
        for n in self.order:
            lvl[n] = 1 + max(lvl[a] for a in self.gates[n][1])
        return max(lvl[s] for s in self.outputs.values())


def planes(cells, w, h, dx, dy):
    """Bit k of every cell's neighbour at (dx, dy) on the wrapped grid, as one integer per k: bit
    y * w + x belongs to the cell (x, y)."""
    out = [0] * 5
    for y in range(h):
        row = cells[((y + dy) % h) * w:((y + dy) % h + 1) * w]
        row = row[dx % w:] + row[:dx % w] if dx else row
        for k in range(5):
            bits = int.from_bytes(bytes((c >> k) & 1 for c in row), "little")      # one byte per cell
            # pack a byte per cell into a bit per cell
            packed = 0
            for x, c in enumerate(row):
                if c >> k & 1:
                    packed |= 1 << x
            del bits
            out[k] |= packed << (y * w)
    return out


def size(b):
    """Bytes as the figure prints them (1 KB = 1,024 bytes): 15 KB, 83 KB, 13 MB, 32 MB."""
    if b < 1 << 20:
        return f"{b / 1024:.0f} KB"
    return f"{b / (1 << 20):.0f} MB"


def cpu_caches():
    """The CPU's data caches from the log of tools/cpu_caches.py: [(level, bytes)]."""
    out = []
    for line in open(os.path.join(LOGS, "2026-11-30", "cpu-caches.txt"), encoding="utf-8"):
        m = re.match(r"L(\d) (?:data|unified): (\d+) bytes", line)
        if m:
            out.append((int(m[1]), int(m[2])))
    assert [l for l, _ in out] == [1, 2, 3], "three levels of cache in cpu-caches.txt"
    return out


def gpu_rates():
    """rule-forms-gpu.txt: {content: {"network": r, "table": r, "classes": r}} in cell-updates/s, and
    the circuit's gates as its header states them."""
    out = {}
    path = os.path.join(LOGS, "2026-11-30", "rule-forms-gpu.txt")
    text = open(path, encoding="utf-8").read()
    head = re.search(r"Generated by research/bitslice/emit.py from (\S+) - do not edit.\n.*\n// (\d+) gates", text)
    assert head and head[1] == "hutton32b.netlist", "the GPU's kernels ran the circuit GHL embeds"
    for line in text.splitlines():
        m = re.match(r"\[(.+?) \| (bit-plane|byte LUT) *\] (bit-plane kernel|full LUT \(32 MiB\)|class-compressed LUT \(2 MiB\)):.* = ([0-9.e+]+) cell-updates/s.*verify[^:]*: 0 mismatching", line)
        if m:
            kind = {"bit-plane kernel": "network", "full LUT (32 MiB)": "table", "class-compressed LUT (2 MiB)": "classes"}[m[3]]
            out.setdefault(m[1], {})[kind] = float(m[4])
    assert set(out) == {"random, held constant", "counter tiled", "chaotic tiled", "ROM tiled"}, sorted(out)
    assert all(len(v) == 3 for v in out.values())
    return out, int(head[2])


def cpu_rates():
    """Every run of the CPU's bench in rule-forms-cpu.txt: [(content, cells, {engine: rate})], and
    the size of the factored table in bytes."""
    text = open(os.path.join(LOGS, "2026-11-30", "rule-forms-cpu.txt"), encoding="utf-8", errors="replace").read()
    runs = text.count("circuit: ghl/src/rule/generated/hutton32b.netlist")
    assert runs >= 2 and runs == text.count("target features: avx2"), "every run measured the circuit GHL embeds, with AVX2"
    assert text.count("0 mismatches of 33554432 entries") == 2 * runs and text.count("check against the table: 0 mismatches") == runs, "every engine equals the table"
    assert not re.search(r"\b[1-9][0-9]* differing cells", text), "the engines' grids agree after every generation"
    small = {int(m) for m in re.findall(r"small tables \(form C\): .* = (\d+) bytes", text)}
    assert len(small) == 1
    out = []
    if True:
        for line in text.splitlines():
            m = re.match(r"(uniform random states|hutton32b_8bit_counter x\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+\S+\s+(\S+)$", line)
            if m:
                r = dict(table=float(m[3]), scalar=float(m[4]), small=float(m[5]))
                if m[7] != "-":
                    r["avx2"] = float(m[7])
                out.append(("random" if m[1].startswith("uniform") else "counter", int(m[2]), r))
    assert len(out) == 4 * runs, "four rows per run of the bench"
    return out, small.pop()


def rule_icons(path, side=31):
    """The icons that a Golly rule file ships (@ICONS, XPM), at `side` px: one per state from 1,
    each `side` rows of (r, g, b). Returns (icons, grey): `grey` when every pixel is a shade of
    grey, which Golly then tints with the state's colour."""
    text = open(path, encoding="utf-8", errors="replace").read()
    strings = re.findall(r'"([^"]*)"', text[text.index("@ICONS"):])
    i = 0
    while i < len(strings):
        w, hh, ncol, cpp = map(int, strings[i].split()[:4])
        assert cpp == 1 and hh % w == 0, strings[i]
        if w == side:
            colour = {}
            for line in strings[i + 1:i + 1 + ncol]:
                m = re.search(r"c\s+#([0-9A-Fa-f]{6})", line[1:])
                colour[line[0]] = dd.hex_rgb("#" + m[1])
            rows = strings[i + 1 + ncol:i + 1 + ncol + hh]
            icons = [[[colour[ch] for ch in r] for r in rows[k * w:(k + 1) * w]] for k in range(hh // w)]
            return icons, all(c[0] == c[1] == c[2] for c in colour.values())
        i += 1 + ncol + hh
    raise ValueError(f"{path}: no icons of {side} px")


def icon_png(state_rows, icons, grey, pal, scale=2):
    """Cells drawn as Golly draws them at this zoom: every state as its icon, a grey icon tinted
    with the state's colour, state 0 empty. `state_rows`: rows of states."""
    side = len(icons[0])
    index, palette, rows = {}, [(0, 0, 0)], []
    for states in state_rows:
        lines = [bytearray() for _ in range(side)]
        for st in states:
            for k in range(side):
                if st == 0:
                    lines[k] += bytes(side)
                    continue
                for px in icons[st - 1][k]:
                    c = tuple(round(v * px[0] / 255) for v in pal[st]) if grey else px
                    if c not in index:
                        index[c] = len(palette)
                        palette.append(c)
                    lines[k].append(index[c] if any(c) else 0)
        rows += [bytes(l) for l in lines]
    assert len(palette) <= 256
    return dd.png_indexed(rows, palette, scale=scale)


# ---- parts -----------------------------------------------------------------------------------------

def luminance(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def hexc(c):
    return "#%02x%02x%02x" % tuple(c)


def cost_figure():
    D = json.load(open(os.path.join(DATA, "figparts.json"), encoding="utf-8"))
    C = D["counter"]
    w, h = C["w"], C["h"]
    cells = open(os.path.join(DATA, C["cells"]), "rb").read()
    nxt = open(os.path.join(DATA, C["next"]), "rb").read()
    pal = [tuple(c) for c in C["palette"]]
    assert len(cells) == w * h == len(nxt)
    entries = struct.unpack(f"<{os.path.getsize(os.path.join(DATA, C['entries'])) // 4}I", open(os.path.join(DATA, C["entries"]), "rb").read())
    F = D["footprint"]
    foot = {(r["key"], r["gens"], r["w"]): r for r in F["rows"]}
    show = next(r for r in F["rows"] if r["used"] == "show")
    assert show["entries"] == len(entries) and len({e >> 6 for e in entries}) == show["lines"]
    table_bytes = F["table_entries"]

    # the network on every cell of the pattern (wrapped, as the table was applied): bit-sliced with
    # one bit per cell in a single integer per plane
    net = Net(os.path.join(GENERATED, "hutton32b.netlist"))
    gates = len(net.order)
    words = {}
    for name, (dx, dy) in (("c", (0, 0)), ("n", (0, -1)), ("e", (1, 0)), ("s", (0, 1)), ("w", (-1, 0))):
        for k, p in enumerate(planes(cells, w, h, dx, dy)):
            words[f"{name}{k}"] = p
    assert set(words) == set(net.inputs)
    full = (1 << (w * h)) - 1
    val = net.evaluate(words, full)
    got = bytearray(w * h)
    for k in range(5):
        o = val[net.outputs[f"o{k}"]]
        for i in range(w * h):
            if o >> i & 1:
                got[i] |= 1 << k
    assert bytes(got) == nxt, "the network gives the table's next generation on every cell of the pattern"

    # the word: the first of the words of 32 cells with the most distinct states
    at = lambda x, y: cells[(y % h) * w + x % w]
    best = max(((len({at(x0 + i, y) for i in range(32)}), -y, -x0) for y in range(h) for x0 in range(0, w - 31, 32)))
    d, wy, wx = best[0], -best[1], -best[2]
    lane = [at(wx + i, wy) for i in range(32)]
    states = sorted(set(lane), key=lane.index)
    index = [at(wx + i - 1, wy) | at(wx + i, wy + 1) << 5 | at(wx + i + 1, wy) << 10 | at(wx + i, wy - 1) << 15 | at(wx + i, wy) << 20 for i in range(32)]
    assert all(e in set(entries) for e in index)
    word_lines = len({e >> 6 for e in index})
    # all words with a live cell: how many states they hold
    per_word = [len({at(x0 + i, y) for i in range(32)}) for y in range(h) for x0 in range(0, w - 31, 32) if any(at(x0 + i, y) for i in range(32))]
    several = sum(1 for n in per_word if n > 1) / len(per_word)
    mean_states = sum(per_word) / len(per_word)

    svg = Svg(1200, margin=24)
    M = svg.M
    svg.text(M, 36, "One rule, three ways to compute it", size=16, weight="bold")

    # -- the pattern, and the word with its neighbours --
    px, py = M, 74
    CELL, GX = 24, 320
    rows_png = [bytes(cells[y * w:(y + 1) * w]) for y in range(h)]
    svg.rect(px, py, w, h, fill="#000000")
    svg.image(px, py, w, h, dd.png_indexed(rows_png, pal, scale=3))
    ry = py + h - 3 * CELL
    fx0, fy0 = px + wx - 1, py + wy - 1
    svg.cone((fx0 + 34, fy0), (fx0 + 34, fy0 + 3), (GX - CELL, ry), (GX - CELL, ry + 3 * CELL), split=px + w, axis=0)
    svg.rect(fx0, fy0, 34, 3, stroke="#ffffff", sw=1.2)
    icons, grey = rule_icons(os.path.join(GENERATED, "Hutton32b.rule"))
    assert len(icons) == len(pal) - 1, "an icon for every state but the empty one"
    svg.image(GX - CELL, ry, 34 * CELL, 3 * CELL, icon_png([[at(wx + i, wy + dy) for i in range(-1, 33)] for dy in (-1, 0, 1)], icons, grey, pal))
    svg.path("".join(f"M{GX + i * CELL},{ry}v{3 * CELL}" for i in range(0, 33)) + "".join(f"M{GX - CELL},{ry + r * CELL}h{34 * CELL}" for r in (1, 2)), stroke="#3a3a3a", sw=0.6)
    svg.rect(GX - CELL, ry, 34 * CELL, 3 * CELL, stroke="#ffffff", sw=1.2)
    svg.rect(GX, ry + CELL, 32 * CELL, CELL, stroke=INK, sw=2)
    lx = GX + 33 * CELL + 7
    svg.text(lx, ry + 16, "row above", size=9.5, fill=GREY)
    svg.text(lx, ry + CELL + 16, "the word", size=9.5, weight="bold")
    svg.text(lx, ry + 2 * CELL + 16, "row below", size=9.5, fill=GREY)
    for q, (kind, t) in enumerate([("full", "**measured**: kernels timed on the evaluation machine, each compared with the rule's table first"),
                                   ("partial", "**counted**: by GHL's rule table on the cells shown, the same on every run"),
                                   ("model", "**argued** from how a GPU executes branches: not built, not timed")]):
        dd.status_mark(svg, kind, GX - CELL + 4.6, py + 6.4 + q * 14)
        svg.text(GX - CELL + 15, py + 10 + q * 14, t, size=10.5, fill=GREY)
    ty_ = svg.para(GX - CELL, ry - 78, f"A cell's next state depends on its own state and on its four neighbours'. Under [[Hutton32b]] a cell has one of {len(pal)} states, so the rule is a function of 25 bits. "
                   "Below, the same 32 cells get their next states in three ways.", 34 * CELL, size=11.5, fill=INK)
    svg.para(GX - CELL, ty_ + 6, f"The cells are one **word**: 32 neighbours in a row, the unit that a group of 32 GPU threads or a 32-bit register handles at once. This one is the first of the pattern's words that hold the most distinct states, {d}; "
             "it is shown enlarged with the rows above and below it, every cell as the icon that the rule's file `Hutton32b.rule` gives its state, in the state's colour, as Golly draws it.", 34 * CELL, size=10.5)
    svg.text(px, py + h + 15, f"`{C['file']}`", size=11, weight="bold")
    svg.text(px, py + h + 29, f"{w - 2 * C['gap']} × {h - 2 * C['gap']} cells, a counter with its display", size=10, fill=GREY)
    svg.text(GX, ry + 3 * CELL + 16, "The 32 columns of a, b and c below are the 32 cells of the word.", size=10, fill=GREY)

    TW = GX - CELL - M - 22            # the width of the text column
    y = py + h + 52

    # -- a. branches --
    PITCH = 11.5
    svg.text(M, y + 11, "a", size=13, weight="bold")
    svg.text(M + 16, y + 11, "Branch on the states", size=13, weight="bold")
    ta = svg.para(M, y + 29, f"The transition function written as conditionals. The 32 threads of a GPU **warp** share one instruction stream: where their cells differ, each path runs in turn on the threads whose cells take it (coloured) while the others wait (grey). A kernel that branches on a cell's own state alone runs {d} paths for this word: {32 * (d - 1)} of {32 * d} thread-turns are waiting. Branches on the neighbours split further.", TW, size=10.5)
    dd.status_mark(svg, "partial", M + 4.6, ta + 2.4)
    ta = svg.para(M + 13, ta + 6, f"{dd.pct(several, 0)} of the pattern's {dd.thousands(len(per_word))} words with a live cell hold several states, {mean_states:.1f} on average.", TW - 13, size=10.5)
    dd.status_mark(svg, "model", M + 4.6, ta + 2.4)
    ta = svg.para(M + 13, ta + 6, "No branching kernel was built or timed.", TW - 13, size=10.5)
    for r, s in enumerate(states):
        yy = y + r * PITCH
        for i in range(32):
            on = lane[i] == s
            svg.rect(GX + i * CELL + 1, yy + 1, CELL - 2, PITCH - 2, fill=hexc(pal[s]) if on and s else "#2b2b2b" if on else "#ececec", stroke="#777777" if on else None, sw=0.5)
        if s:
            svg.image(GX - 15, yy + 0.75, 10, 10, icon_png([[s]], icons, grey, pal, scale=1))
        else:
            svg.rect(GX - 15, yy + 0.75, 10, 10, fill="#000000")
        svg.text(lx, yy + 9.4, f"path {r + 1}: state {s}", size=9.5, fill=GREY)
    ya = max(ta, y + d * PITCH + 6) + 20

    # -- b. the table --
    y = ya
    svg.text(M, y + 11, "b", size=13, weight="bold")
    svg.text(M + 16, y + 11, "Look the next state up", size=13, weight="bold")
    tb = svg.para(M, y + 29, f"One load from a table with an entry for every neighbourhood, {dd.thousands(table_bytes)} bytes (32 MB), addressed by the five states. No branch, but the load is fast only while the part of the table in use stays in a cache.", TW, size=10.5)
    dd.status_mark(svg, "partial", M + 4.6, tb + 2.4)
    tb = svg.para(M + 13, tb + 6, f"This word: 32 loads from {word_lines} cache lines of 64 bytes. The pattern, tiled, over {show['gens']} generations: {dd.thousands(show['entries'])} entries on {dd.thousands(show['lines'])} lines, {size(show['lines'] * 64)}. Uniform random states: every line of the table.", TW - 13, size=10.5)
    sx0, sx1 = GX, GX + 32 * CELL
    strip_y = y + 58
    X = lambda e: sx0 + (sx1 - sx0) * e / table_bytes
    for i, e in enumerate(index):
        cx = GX + i * CELL + CELL / 2
        svg.rect(GX + i * CELL + 1, y, CELL - 2, 9, fill=hexc(pal[lane[i]]), stroke="#777777", sw=0.5)
        svg.path(f"M{cx:.1f},{y + 9:.1f}C{cx:.1f},{y + 38:.1f} {X(e):.1f},{y + 30:.1f} {X(e):.1f},{strip_y:.1f}", stroke=VERMILION, sw=0.9, opacity=0.8)
    svg.text(lx, y + 8.5, "the cells", size=9.5, fill=GREY)
    svg.rect(sx0, strip_y, sx1 - sx0, 18, fill="#f1f1f1", stroke=MID, sw=0.6)
    svg.path("".join(f"M{X(c << 20):.1f},{strip_y}v18" for c in range(1, 32)), stroke="#ffffff", sw=1)
    svg.path("".join(f"M{X(e):.1f},{strip_y + 1}v16" for e in entries), stroke=INK, sw=0.5, opacity=0.55)
    svg.path("".join(f"M{X(e):.1f},{strip_y - 1}v20" for e in index), stroke=VERMILION, sw=1.2)
    for c in range(0, 32, 4):
        svg.text(X(c << 20) + CELL / 2, strip_y + 30, str(c), size=9.5, anchor="middle", fill=GREY)
    svg.text(lx, strip_y + 12.5, "the table", size=9.5, weight="bold")
    svg.text(lx, strip_y + 30, "cell's state", size=9.5, fill=GREY)
    svg.text(sx0, strip_y + 45, f"The table laid out by address, one block of 1 MB per state of the cell itself; grey: the {dd.thousands(show['entries'])} entries the pattern addresses; red: the 32 loads of this word.", size=10, fill=GREY, max_width=sx1 - sx0 + 80)
    yb = max(tb, strip_y + 50) + 20

    # -- c. the network --
    y = yb
    count = net.count()
    svg.text(M, y + 11, "c", size=13, weight="bold")
    svg.text(M + 16, y + 11, "A gate network on bit-planes", size=13, weight="bold")
    tc = svg.para(M, y + 29, f"What GHL does. The rule becomes a network of {gates} gates ({count['AND']} AND, {count['OR']} OR, {count['XOR']} XOR, {count['NOT']} NOT). A cell is five bits, and bit k of 32 cells is kept in one word, a **bit-plane**. A gate then combines two whole words: one operation, 32 cells. No branch, and no load but the cells themselves, so the speed does not depend on what the cells hold.", TW, size=10.5)
    tc = svg.para(M, tc + 6, f"Each row at the right is one gate, in the order of evaluation: its output for the 32 cells of the word (dark: 1). {gates} operations for 32 cells are {gates / LANES_GPU:.0f} per cell on the GPU; a 256-bit register of the CPU holds 256 cells, {gates / LANES_CPU:.1f} per cell.", TW, size=10.5)
    dd.status_mark(svg, "full", M + 4.6, tc + 2.4)
    tc = svg.para(M + 13, tc + 6, f"Checked while drawing: on all {dd.thousands(w * h)} cells of the pattern the network's five outputs are the table's next states.", TW - 13, size=10.5)
    wmask = (1 << 32) - 1
    wv = net.evaluate({f"{n}{k}": sum(((at(wx + i + dx, wy + dy) >> k) & 1) << i for i in range(32)) for n, (dx, dy) in (("c", (0, 0)), ("n", (0, -1)), ("e", (1, 0)), ("s", (0, 1)), ("w", (-1, 0))) for k in range(5)}, wmask)
    grows = [bytes((wv[g] >> i) & 1 for i in range(32)) for g in net.order]
    svg.image(GX, y, 32 * CELL, gates, dd.png_indexed(grows, [(232, 238, 246), (24, 78, 130)], scale=1), pixelated=True)
    svg.path("".join(f"M{GX + i * CELL},{y}v{gates}" for i in range(1, 32)), stroke="#ffffff", sw=1)
    for g in [1] + list(range(50, gates + 1, 50)):
        svg.line(GX - 5, y + g - 0.5, GX, y + g - 0.5, stroke=MID, sw=0.8, check=False)
        svg.text(GX - 8, y + g + 3, f"gate {g}" if g == 1 else str(g), size=9.5, anchor="end", fill=GREY)
    oy = y + gates + 20
    after = [sum(((wv[net.outputs[f"o{k}"]] >> i) & 1) << k for k in range(5)) for i in range(32)]
    assert after == [nxt[wy * w + wx + i] for i in range(32)]
    svg.image(GX, oy, 32 * CELL, CELL, icon_png([after], icons, grey, pal))
    svg.path("".join(f"M{GX + i * CELL},{oy}v{CELL}" for i in range(1, 32)), stroke="#3a3a3a", sw=0.6)
    svg.rect(GX, oy, 32 * CELL, CELL, stroke=INK, sw=2)
    svg.text(lx, oy + 12, "the word,", size=9.5, weight="bold")
    svg.text(lx, oy + 23.5, "next", size=9.5, weight="bold")
    svg.text(lx, y + 10, "outputs of", size=9.5, fill=GREY)
    svg.text(lx, y + 21.5, "the gates", size=9.5, fill=GREY)
    svg.path(f"M{GX + 16 * CELL},{y + gates + 3}v12", stroke=GREY, sw=1.3, arrow=True)
    svg.text(GX + 16 * CELL + 9, y + gates + 14, "five of the outputs are the bits of the next state", size=9.5, fill=GREY)
    yc = max(tc, oy + CELL) + 30

    # -- what it costs --
    y = yc
    svg.line(M, y - 12, svg.W - M, y - 12, stroke="#dddddd", sw=1, check=False)
    svg.text(M, y + 12, "What b and c cost: a table is as fast as the part of it in use is small; the network is as fast on any content", size=13, weight="bold")
    svg.text(M, y + 29, "Cell-updates per second against the bytes of table that a kernel addresses during one timed run, counted in whole cache lines of 64 bytes (1 KB = 1,024 bytes).", size=10.5, fill=GREY)
    dd.status_row(svg, svg.W - M, y + 29, [("full", "rates"), ("partial", "bytes in use")], size=10.5)
    caches = cpu_caches()
    (G, g_gates), (Cr, small) = gpu_rates(), cpu_rates()
    assert g_gates == gates, "the GPU measured the network drawn above"
    x0, x1 = M + 46, svg.W - M
    Xs = dd.Log(4.5e3, 4.6e7, x0, x1)
    BG = "#f6f6f6"

    def plot(top, ph, ylo, yhi, title, marks, levels, bands, ticks):
        """One chart. marks: (bytes, [rates], kind, name, note); levels: (bytes, name), the caches;
        bands: (lo, hi, dash, label, where), the network, which has no table."""
        Ys = dd.Log(ylo, yhi, top + ph, top)
        svg.text(x0, top - 9, title, size=11.5, weight="bold")
        svg.rect(x0, top, x1 - x0, ph, fill=BG)
        dd.log_grid(svg, Xs, top, top + ph)
        dd.log_grid(svg, Ys, x0, x1, vertical=False)
        for e in Ys.decades():
            svg.text(x0 - 6, Ys(10 ** e) + 3.5, dd.pow10(e), size=10, anchor="end", fill=GREY)
        if ticks:
            for v, name in ((16 << 10, "16 KB"), (64 << 10, "64 KB"), (256 << 10, "256 KB"), (1 << 20, "1 MB"), (4 << 20, "4 MB"), (16 << 20, "16 MB")):
                svg.path(f"M{Xs(v):.1f},{top + ph}v4", stroke=GREY, sw=0.8)
                svg.text(Xs(v), top + ph + 15, name, size=10, anchor="middle", fill=GREY)
            svg.text((x0 + x1) / 2, top + ph + 31, "bytes of table in use during one timed run", size=10.5, anchor="middle", fill=GREY)
        # a cache: what lies left of its line fits in it
        taken = []                       # the boxes of the texts drawn in the chart
        for b, name in levels:
            svg.path(f"M{Xs(b):.1f},{top}v{ph}", stroke=GREY, sw=1, dash="5 3")
            wd = svg.text(Xs(b) - 5, top + 12, name, size=9.5, anchor="end", fill=GREY, halo=BG)
            taken.append((Xs(b) - 7 - wd, top + 2, Xs(b) - 3, top + 15))
        for lo, hi, dash, label, where in bands:
            ya_, yb_ = Ys(hi), Ys(lo)
            svg.rect(x0, ya_, x1 - x0, max(yb_ - ya_, 1.6), fill=BLUE, opacity=0.26 if dash is None else 0.13)
            svg.path(f"M{x0},{(ya_ + yb_) / 2:.1f}H{x1}", stroke=BLUE, sw=1.4, dash=dash)
            by = ya_ - 5 if where[1] == "a" else yb_ + 13
            wd = svg.text(Xs(where[0]) + 9, by, label, size=10, fill=BLUE, weight="bold", halo=BG)
            taken.append((Xs(where[0]) + 7, by - 10, Xs(where[0]) + 11 + wd, by + 3))
            taken.append((x0, ya_ - 1, x1, yb_ + 1))          # the band itself
        pts = []
        for xb, vals, kind, name, note in marks:
            cx = Xs(xb)
            if len(vals) > 1:
                svg.path(f"M{cx:.1f},{Ys(max(vals)):.1f}V{Ys(min(vals)):.1f}", stroke=INK, sw=0.8, opacity=0.5)
            for v in vals:
                if kind == "dot":
                    svg.circle(cx, Ys(v), 3.6, fill=INK, stroke="#ffffff", sw=0.8)
                else:
                    svg.rect(cx - 3.4, Ys(v) - 3.4, 6.8, 6.8, fill="#ffffff", stroke=INK, sw=1.3)
            pts.append(dict(x=cx, y=Ys(math.sqrt(min(vals) * max(vals))), top=Ys(max(vals)), bottom=Ys(min(vals)), ys=[Ys(v) for v in vals], name=name, note=note, w=max(dd.text_width(name, 9.5), dd.text_width(note, 9.5))))
        # labels: each where it touches no text, band, mark, cache line or edge, tried in this
        # order: beside its mark (right, then left), above or below it, then beside it moved up or
        # down and tied to it by a leader
        walls = [Xs(b) for b, _ in levels]
        dots = [(q["x"], yv) for q in pts for yv in q["ys"]]
        leaders = []

        def hits(seg, b):
            return dd._crosses(seg, b)

        def free(b, own):
            if b[0] < x0 + 2 or b[2] > x1 - 2 or b[1] < top + 2 or b[3] > top + ph - 2:
                return False
            if any(b[0] < wl < b[2] for wl in walls):
                return False
            if any(b[0] - 8 < mx < b[2] + 8 and b[1] - 6 < my < b[3] + 6 for mx, my in dots if (mx, my) not in own):
                return False
            # a band counts only where the label would cover its line, not its pale edge
            if any(hits(seg, b) for seg in leaders):
                return False
            return not any(b[0] < t[2] and t[0] < b[2] and b[1] < t[3] and t[1] < b[3] for t in taken)

        def leader(o, p):
            anchor, tx, yy = o[0], o[1], o[2]
            return (p["x"] + (5 if anchor == "start" else -5), p["y"], tx + (-3 if anchor == "start" else 3), yy + 3)

        # marks close together: their labels in one column beside them, in the order of the marks
        pts.sort(key=lambda q: q["x"])
        clusters = []
        for q in pts:
            if clusters and q["x"] - clusters[-1][-1]["x"] < 60 and abs(q["y"] - clusters[-1][-1]["y"]) < 40:
                clusters[-1].append(q)
            else:
                clusters.append([q])
        singles = []
        for c in clusters:
            if len(c) == 1:
                singles.append(c[0])
                continue
            need = max(q["w"] for q in c) + 6
            lo_, hi_ = c[0]["x"], c[-1]["x"]
            wall_l = max([x0] + [wl for wl in walls if wl < lo_])
            wall_r = min([x1] + [wl for wl in walls if wl > hi_])
            side = "end" if lo_ - 10 - wall_l >= need else "start" if wall_r - hi_ - 10 >= need else None
            assert side, f"no room beside the marks of {[q['name'] for q in c]}"
            tx = lo_ - 10 if side == "end" else hi_ + 10
            # the label of the mark nearest the column on top, the farthest at the bottom: the leaders
            # of marks at about one height then never cross
            order = sorted(c, key=lambda q: q["x"] if side == "end" else -q["x"])
            ytop = min(q["y"] for q in c) - 3
            for k, q in enumerate(order):
                yy = ytop + 26.0 * k
                seg = (q["x"] + (-5 if side == "end" else 5), q["y"], tx + (3 if side == "end" else -3), yy + 3)
                leaders.append(seg)
                svg.line(*seg, stroke=MID, sw=0.7)
                svg.text(tx, yy - 1.5, q["name"], size=9.5, anchor=side, halo=BG)
                svg.text(tx, yy + 10, q["note"], size=9.5, anchor=side, fill=GREY, halo=BG)
                bx = tx - q["w"] if side == "end" else tx
                taken.append((bx - 2, yy - 11, bx + q["w"] + 2, yy + 13))

        for p in sorted(singles, key=lambda q: -q["x"]):     # from the right: marks at an edge have fewer places
            w, own = p["w"], [(p["x"], yv) for yv in p["ys"]]
            options = []
            for dy in (0, None, -14, 14, -28, 28, -42, 42, -56, 56):
                if dy is None:
                    for where, yy in (("above", p["top"] - 21), ("below", p["bottom"] + 15.5)):
                        options.append(("middle", p["x"], yy, 0, (p["x"] - w / 2 - 2, yy - 10, p["x"] + w / 2 + 2, yy + 14)))
                        options.append(("end", p["x"] + 4, yy, 0, (p["x"] + 2 - w, yy - 10, p["x"] + 6, yy + 14)))
                        options.append(("start", p["x"] - 4, yy, 0, (p["x"] - 6, yy - 10, p["x"] - 2 + w, yy + 14)))
                    continue
                for side in ("start", "end"):
                    tx = p["x"] + 10 if side == "start" else p["x"] - 10
                    bx = tx if side == "start" else tx - w
                    options.append((side, tx, p["y"] + dy, dy, (bx - 2, p["y"] + dy - 11, bx + w + 2, p["y"] + dy + 13)))
            pick = next((o for o in options if free(o[4], own) and (not o[3] or not any(hits(leader(o, p), t) for t in taken))), None)
            if pick is None:
                def why(o):
                    bb = o[4]
                    if bb[0] < x0 + 2 or bb[2] > x1 - 2 or bb[1] < top + 2 or bb[3] > top + ph - 2:
                        return "edge"
                    if any(bb[0] < wl < bb[2] for wl in walls):
                        return "cache line"
                    if any(bb[0] - 8 < mx < bb[2] + 8 and bb[1] - 6 < my < bb[3] + 6 for mx, my in dots if (mx, my) not in own):
                        return "mark"
                    if any(hits(seg, bb) for seg in leaders):
                        return "on a leader"
                    t = [t for t in taken if bb[0] < t[2] and t[0] < bb[2] and bb[1] < t[3] and t[1] < bb[3]]
                    return f"text {t[0]}" if t else "its leader crosses text"
                raise AssertionError(f"no room for the label of {p['name']!r} at {p['x']:.0f},{p['y']:.0f}: " + "; ".join(f"{o[0]} {o[3]}: {why(o)}" for o in options))
            anchor, tx, yy, dy, box = pick
            taken.append(box)
            if anchor == "middle" or abs(tx - p["x"]) == 4:
                svg.text(tx, yy, p["name"], size=9.5, anchor=anchor, halo=BG)
                svg.text(tx, yy + 11.5, p["note"], size=9.5, anchor=anchor, fill=GREY, halo=BG)
                continue
            if dy:
                seg = leader(pick, p)
                leaders.append(seg)
                svg.line(*seg, stroke=MID, sw=0.7)
            svg.text(tx, yy - 1.5, p["name"], size=9.5, anchor=anchor, halo=BG)
            svg.text(tx, yy + 10, p["note"], size=9.5, anchor=anchor, fill=GREY, halo=BG)

    # the GPU: every content of the log, the table's rate against what it addresses
    gname = {"counter tiled": ("counter-gpu", "`advanced counter v2.rle`"), "chaotic tiled": ("chaotic", "`chaotic.rle`"), "ROM tiled": ("rom", "`lotr1.ANSI-1M.rle`")}
    marks = []
    for content, (key, label) in gname.items():
        r = next(v for k, v in foot.items() if k[0] == key and k[1] == 64)
        marks.append((r["lines"] * 64, [G[content]["table"]], "dot", label, f"tiled: {size(r['lines'] * 64)} in use"))
    rnd = next(v for k, v in foot.items() if k[0] == "random" and k[2] == 16384)
    assert rnd["lines"] * 64 == table_bytes, "random states on the GPU's grid address every line of the table"
    marks.append((table_bytes, [G["random, held constant"]["table"]], "dot", "uniform random states", "all 32 MB in use"))
    marks.append((2 << 20, [G["random, held constant"]["classes"]], "square", "random states, a table indexed by classes of states", "at most its 2 MB in use"))
    nets = [v["network"] for v in G.values()]
    top1, ph1 = y + 62, 190
    plot(top1, ph1, 8e9, 6e11, "On the GPU: grids of 16,384 × 16,384 cells, tiled patterns and random states, one generation per dispatch", marks,
         [(GPU_L1, f"L1 of one multiprocessor: {size(GPU_L1)}"), (GPU_L2, f"L2: {size(GPU_L2)}")],
         [(min(nets), max(nets), None, f"c: the gate network, {dd.sci(min(nets), 3)} to {dd.sci(max(nets), 3)} on all four contents", (GPU_L1, "b"))], False)
    worst = G["random, held constant"]
    best_t = max(G[c]["table"] for c in gname)

    # one CPU core: every run of the bench
    by = {}
    for content, ncells, r in Cr:
        gens = 16 if ncells == 4096 * 4096 else 1024
        if content == "counter":
            f = next(v for k, v in foot.items() if k[0] == "counter" and k[1] == gens and v["used"] == "cpu")
        else:
            f = next(v for k, v in foot.items() if k[0] == "random" and k[2] == math.isqrt(ncells))
        by.setdefault((content, ncells, f["lines"] * 64), []).append(r)
    marks = []
    for (content, ncells, b), runs in sorted(by.items(), key=lambda t: t[0][2]):
        what = "the counter, tiled" if content == "counter" else "uniform random states"
        marks.append((b, [r["table"] for r in runs], "dot", what, f"{dd.thousands(math.isqrt(ncells))}²: {size(b)} in use"))
    smalls = [r["small"] for _, _, r in Cr]
    marks.append((small, smalls, "square", "a table factored into", f"five chained loads: {size(small)}"))
    avx = [r["avx2"] for _, _, r in Cr if "avx2" in r]
    sc = [r["scalar"] for _, _, r in Cr]
    t_counter = [r["table"] for c, _, r in Cr if c == "counter"]
    t_random = [r["table"] for c, _, r in Cr if c == "random"]
    assert max(sc) < min(t_random), "the network one cell at a time is slower than every table"
    top2, ph2 = top1 + ph1 + 44, 215
    plot(top2, ph2, 1e7, 1e10, f"On one CPU core: {len(Cr)} runs of the same kernels on grids of 512² and 4,096² cells", marks,
         [(b, f"L{l}: {size(b)}") for l, b in caches],
         [(min(avx), max(avx), None, f"c: the gate network in 256-bit registers, {dd.sci(min(avx))} to {dd.sci(max(avx))}", (caches[1][1], "b")),
          (min(sc), max(sc), "4 3", f"the same network, one cell at a time: {dd.sci(min(sc))} to {dd.sci(max(sc))}", (caches[1][1], "a"))], True)
    ky = top2 + ph2 + 54
    svg.circle(M + 5, ky - 3.5, 3.6, fill=INK)
    kx = M + 14 + svg.text(M + 14, ky, "b: the table of one byte per neighbourhood, one mark per run", size=10.5, fill=GREY) + 18
    svg.rect(kx + 1.6, ky - 6.9, 6.8, 6.8, fill="#ffffff", stroke=INK, sw=1.3)
    kx = kx + 14 + svg.text(kx + 14, ky, "b with smaller tables", size=10.5, fill=GREY) + 18
    svg.rect(kx, ky - 8, 16, 8, fill=BLUE, opacity=0.4)
    kx = kx + 22 + svg.text(kx + 22, ky, "c: the gate network, which has no table (the band spans its runs)", size=10.5, fill=GREY) + 18
    svg.path(f"M{kx},{ky - 12}v14", stroke=GREY, sw=1, dash="5 3")
    svg.text(kx + 7, ky, "the size of a cache: what lies left of it fits", size=10.5, fill=GREY)
    chained = ("are no faster than one load from L2." if max(smalls) <= min(t_counter) else
               f"reach {min(smalls) / max(t_counter):.1f} to {max(smalls) / min(t_counter):.1f} times one load from L2." if min(smalls) > max(t_counter) else
               "are about as fast as one load from L2.")
    yy = svg.para(M, ky + 20, f"On the GPU the table reaches {dd.sci(best_t, 3)} cell-updates/s at best, on circuits that keep it within the {size(GPU_L1)} of L1, and {dd.sci(worst['table'], 3)} on random states, which address all of it: "
                  f"{worst['network'] / worst['table']:.0f} times below the network on the same cells. On the CPU core the table is {min(t_counter) / max(t_random):.0f} to {max(t_counter) / min(t_random):.0f} times slower on random states than on the counter; "
                  f"five chained loads from a table small enough for L1 {chained} The network one cell at a time is slower than every table: its gain is the slicing, 32 or 256 cells per operation.",
                  svg.W - 2 * M, size=10.5)
    yy = svg.para(M, yy + 5, f"Measured with the harness of GHL's first design running the {gates}-gate network drawn above, on a quiet machine; every kernel was compared with the table before it was timed. "
                  "The bytes in use were counted with GHL's own table on the measured contents: a tiled pattern on one copy with its margin, wrapped, over the generations of one timed run.", svg.W - 2 * M, size=10.5)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "fig_rule_cost.svg")
    svg.save(out, yy + 6)
    print(f"fig_rule_cost.svg: word at ({wx}, {wy}), {d} states, {word_lines} lines; {gates} gates; "
          f"GPU table {worst['table']:.3g}..{best_t:.3g}, network {min(nets):.4g}..{max(nets):.4g}; "
          f"CPU table random {min(t_random):.2g}..{max(t_random):.2g}, counter {min(t_counter):.2g}..{max(t_counter):.2g}, small {min(smalls):.2g}..{max(smalls):.2g}, avx2 {min(avx):.2g}..{max(avx):.2g}, scalar {min(sc):.2g}..{max(sc):.2g}")


GATE = {"AND": BLUE, "OR": dd.ORANGE, "XOR": dd.GREEN, "NOT": "#3a3a3a"}     # as in the headline figure
RULES = [("JvN29", "JvN29.table", "jvn29"), ("Hutton32b", "Hutton32b.rule", "hutton32b"), ("Hutton32", "Hutton32.table", "hutton32"), ("Nobili32", "Nobili32.table", "nobili32")]


def compile_log():
    """rule-compile.txt: per rule what ruletable2netlist reports about the embedded netlist and
    about the table compiled as built."""
    out = {}
    for line in open(os.path.join(LOGS, "2026-11-30", "rule-compile.txt"), encoding="utf-8"):
        m = re.match(r"netlist (\w+)\.netlist \| rule (\w+), (\d+) states.*\| (\d+) nodes \| (\d+) gates \(AND (\d+), OR (\d+), XOR (\d+), NOT (\d+)\), depth (\d+) \| equal to the table on (\d+) neighbourhoods \(all\)", line)
        if m:
            out.setdefault(m[2], {}).update(states=int(m[3]), nodes=int(m[4]), gates=int(m[5]), depth=int(m[10]), checked=int(m[11]))
        m = re.match(r"rule (\w+) \|.*\| (\d+) transitions, (\d+) with symmetries, (\d+) after simplification \| built: (.*?) nodes \| not optimised: (\d+) nodes \((\w+)\) \| (\d+) gates \(.*?\), depth (\d+) \| checked on (\d+) neighbourhoods \(all\)", line)
        if m:
            built = [(k, int(v)) for k, v in (p.split() for p in m[5].split(", "))]
            out.setdefault(m[1], {}).update(transitions=int(m[2]), simplified=int(m[4]), built=built, raw_gates=int(m[8]), raw_depth=int(m[9]))
        m = re.match(r"symmetry (\w+): a turn of order (\d+) with the states relabelled; (\d+) centre states symmetric, (\d+) with an orientation; (\d+) transitions for orientation 0", line)
        if m:
            out.setdefault(m[1], {}).update(turn=int(m[2]), symmetric=int(m[3]), oriented=int(m[4]), folded=int(m[5]))
    assert all(len(v) == 14 for v in out.values()) and set(out) == {r[0] for r in RULES}, out
    return out


def optimise_log():
    """The run that produced the embedded circuit of JvN29: [(seconds, nodes after the step, kind)],
    the widened sets, and the last line's gates."""
    steps, text = [], open(os.path.join(LOGS, "2026-11-29", "rule-optimise-jvn29.txt"), encoding="utf-8").read()
    for line in text.splitlines():
        m = re.match(r"\[\s*([0-9.]+)s\] (\w+): (sweep \d+ \(effort \d+\)|restructured by [a-z0-9 ]+): (\d+) -> (\d+) nodes", line)
        if m and m[2] == "Fold":
            steps.append((float(m[1]), int(m[5]), "sweep" if m[3].startswith("sweep") else "restructure"))
    wid = re.search(r"simplified: (\d+) transitions left of (\d+), (\d+) sets widened, (\d+) of them to every state", text)
    inv = re.search(r"\[\s*([0-9.]+)s\] Fold: with inverters: (\d+) -> (\d+) gates in \d+ rounds, (\d+) nodes", text)
    end = re.search(r"\[\s*([0-9.]+)s\] (\d+) gates \(NOT (\d+), AND (\d+), OR (\d+), XOR (\d+)\), depth (\d+)", text)
    return steps, tuple(map(int, wid.groups())), (float(inv[1]), int(inv[2]), int(inv[3]), int(inv[4])), (float(end[1]), int(end[2]), int(end[7]))


def read_table(path):
    """A Golly rule table without symmetries: [(sets of the five cells C, N, E, S, W; the new state
    or the index of the cell it copies)], and the number of states."""
    var, rows, states = {}, [], 0
    text = open(path, encoding="utf-8", errors="replace").read()
    if "@TABLE" in text:
        text = text[text.index("@TABLE"):].split("\n@", 1)[0]
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("n_states:"):
            states = int(line.split(":")[1])
        m = re.match(r"var (\w+)\s*=\s*\{(.*)\}", line)
        if m:
            var[m[1]] = frozenset(x for p in m[2].split(",") for x in (var[p.strip()] if p.strip() in var else [int(p)]))
        elif re.fullmatch(r"\w+(,\w+){5}", line.replace(" ", "")):
            items = line.replace(" ", "").split(",")
            sets = [var[i] if i in var else frozenset([int(i)]) for i in items[:5]]
            new = items[5]
            rows.append((sets, ("copy", items[:5].index(new)) if new in var else ("state", int(new))))
    return rows, states


def repeat(pattern, period, reps):
    """`pattern` (an integer of `period` bits) repeated `reps` times, by doubling."""
    out, have, length = 0, 0, 0
    block, n = pattern, 1
    while reps:
        if reps & 1:
            out |= block << length
            length += period * n
        block |= block << (period * n)
        n *= 2
        reps >>= 1
    return out


def all_neighbourhoods(states):
    """The 25 input planes of a network over every neighbourhood of a rule with `states` states:
    bit i belongs to the neighbourhood whose cells C, N, E, S, W are the digits of i to base `states`."""
    words = {}
    for d, name in enumerate("cnesw"):
        run = states ** d
        ones = (1 << run) - 1
        for k in range(5):
            pattern = sum(ones << (v * run) for v in range(states) if v >> k & 1)
            words[f"{name}{k}"] = repeat(pattern, run * states, states ** (4 - d))
    return words, states ** 5


def draw_net(svg, net, x0, x1, top, bottom, r=2.6, shade=None, in_labels=False):
    """A network in full: inputs at the left grouped by cell, outputs at the right."""
    from ddgraph import layered, draw_wires
    preds = {g: list(a) for g, (_, a) in net.gates.items()}
    names = [f"{c}{k}" for c in "cnesw" for k in range(5)]
    hgt = bottom - top
    in_y = {n: top + hgt * (i + 0.5 + 0.6 * (i // 5)) / (25 + 0.6 * 4) for i, n in enumerate(names)}
    outs = [net.outputs[f"o{k}"] for k in range(5)]
    out_y = {s: top + hgt * (0.3 + 0.1 * k) for k, s in enumerate(outs)} if len(set(outs)) == 5 else None
    L = layered(preds, x0, x1, top, bottom, in_y=in_y, out_y=out_y)
    draw_wires(svg, L, shade=shade, sw=0.7)
    for node, (gx, gy) in L.pos.items():
        if node in net.gates:
            op = net.gates[node][0]
            svg.circle(gx, gy, r * (0.72 if op == "NOT" else 1), fill=GATE[op], stroke="#ffffff", sw=0.4)
    if in_labels:
        for i, c in enumerate("cnesw"):
            yy = [in_y[f"{c}{k}"] for k in range(5)]
            svg.path(f"M{x0 - 5},{yy[0] - 3:.1f}h-4V{yy[-1] + 3:.1f}h4", stroke=MID, sw=0.9)
            svg.text(x0 - 13, (yy[0] + yy[-1]) / 2 + 3.5, ["the cell", "north", "east", "south", "west"][i], size=10, anchor="end", fill=GREY)
        if out_y:
            ys = sorted(L.pins[s][1] if hasattr(L, "pins") and s in L.pins else out_y[s] for s in outs)
            svg.path(f"M{x1 + 5},{ys[0] - 3:.1f}h4V{ys[-1] + 3:.1f}h-4", stroke=MID, sw=0.9)
            svg.text(x1 + 13, (ys[0] + ys[-1]) / 2 - 2, "the cell,", size=10, fill=GREY)
            svg.text(x1 + 13, (ys[0] + ys[-1]) / 2 + 10, "next", size=10, fill=GREY)
    return L


def circuits_figure():
    info = compile_log()
    steps, (kept, of, widened, to_all), (t_inv, g_before, g_after, n_inv), (t_end, g_end, d_end) = optimise_log()
    nets = {name: Net(os.path.join(GENERATED, f"{stem}.netlist")) for name, _, stem in RULES}
    for name, net in nets.items():
        assert len(net.order) == info[name]["gates"] and net.depth() == info[name]["depth"], name
    J = info["JvN29"]
    assert (kept, of) == (J["simplified"], J["transitions"]) and g_end == J["gates"] == g_after - 1 + 0 * g_before or g_end == J["gates"]
    rows, states = read_table(os.path.join(GENERATED, "JvN29.table"))
    assert len(rows) == J["transitions"] and states == J["states"]

    svg = Svg(1200, margin=24)
    M = svg.M
    svg.text(M, 36, "From a rule table to a gate network, with no step by hand", size=16, weight="bold")
    svg.text(M, 55, f"`JvN29.table`, von Neumann's rule of {states} states, through the compiler `ruletable2netlist`; below, the other three networks that GHL embeds. Every network is drawn in full.", size=11.5, fill=GREY)

    # -- the stages --
    top = 92
    # 1. the table: a row per transition, per cell the set of states it accepts
    cw, rh = 1.3, 2
    tx0 = M
    colw = states * cw
    svg.text(tx0, top - 8, f"1  The table: {of} transitions", size=12, weight="bold")
    prow = []
    for sets, new in rows:
        line = bytearray()
        for sset in sets:
            line += bytes(1 if v in sset else 0 for v in range(states)) + b"\x02\x02\x02"
        line += bytes([3 if new[0] == "state" else 4]) * 8
        prow.append(bytes(line))
    pw = len(prow[0])
    disp_w = pw * cw
    svg.image(tx0, top + 14, disp_w, of * rh, dd.png_indexed(prow, [(236, 236, 236), (30, 30, 30), (255, 255, 255), dd.hex_rgb(BLUE), dd.hex_rgb(dd.ORANGE)], scale=3), pixelated=True)
    for i, label in enumerate(("cell", "north", "east", "south", "west")):
        svg.text(tx0 + i * (states + 3) * cw + colw / 2, top + 10, label, size=9.5, anchor="middle", fill=GREY)
    svg.text(tx0 + 5 * (states + 3) * cw + 5, top + 10, "new", size=9.5, anchor="middle", fill=GREY)
    yy = svg.para(tx0, top + 14 + of * rh + 14, f"A row is a transition; in each of its five columns a dark mark for every state that the cell may have ({states} per column). Blue: the new state is a fixed one; orange: it copies a cell. The first row that matches applies.", disp_w + 14, size=10)
    b1 = yy

    # 2. simplified, and its symmetry found
    x2 = tx0 + disp_w + 44
    w2 = 190
    svg.arrow(tx0 + disp_w + 8, top + 80, x2 - 8, top + 80)
    svg.text(x2, top - 8, "2  Simplified", size=12, weight="bold")
    sy = dd.stat(svg, x2, top + 36, str(kept), f"transitions left of {of}: one is dropped if later ones give the same state wherever it is the first to match", w2, size=26)
    sy = dd.stat(svg, x2, sy + 26, str(widened), f"sets of states widened, {to_all} of them to every state: a cell that no longer matters", w2, size=26)
    sy = dd.stat(svg, x2, sy + 26, str(J["folded"]), f"transitions serve all {J['oriented']} states that have an orientation: the rule looks the same after a quarter turn with the states relabelled, which the compiler finds from the function", w2, size=26)

    # 3. built in five ways
    x3 = x2 + w2 + 44
    w3 = 200
    svg.arrow(x2 + w2 + 8, top + 80, x3 - 8, top + 80)
    svg.text(x3, top - 8, "3  Built, five ways", size=12, weight="bold")
    styles = {}
    for k, v in J["built"]:
        styles[k] = min(v, styles.get(k, v))               # one style is built with two settings
    built = sorted(styles.items(), key=lambda t: -t[1])
    Xb = dd.Lin(0, max(v for _, v in built), x3 + 44, x3 + w3 - 34)
    for q, (k, v) in enumerate(built):
        by = top + 22 + q * 22
        svg.text(x3 + 38, by + 9.5, k, size=10.5, anchor="end", fill=GREY)
        svg.rect(x3 + 44, by, Xb(v) - (x3 + 44), 13, fill=BLUE if v == built[-1][1] else "#b9c7d6")
        svg.text(Xb(v) + 5, by + 10, dd.thousands(v), size=10.5, weight="bold" if v == built[-1][1] else None)
    py3 = svg.para(x3, top + 22 + len(built) * 22 + 14, f"Nodes of two inputs, as built from the simplified transitions: a predicate per cell and set of states, conditions as sums of products, common factors built once. The smallest goes on.", w3, size=10)
    dd.stat(svg, x3, py3 + 30, str(J["raw_gates"]), f"gates before any optimisation ({built[-1][1]} nodes and their inverters), depth {J['raw_depth']}", w3, size=26)

    # 4. optimised: the run
    x4 = x3 + w3 + 56
    svg.arrow(x3 + w3 + 6, top + 80, x4 - 36, top + 80)
    svg.text(x4 - 28, top - 8, "4  Optimised: the run that made the embedded circuit", size=12, weight="bold")
    cx0, cx1, ctop, ch = x4, svg.W - M, top + 10, 196
    lo_n = min(n for _, n, _ in steps)
    Xt, Yn = dd.Log(steps[0][0], t_end, cx0, cx1), dd.Lin(100, 180, ctop + ch, ctop)
    svg.rect(cx0, ctop, cx1 - cx0, ch, fill="#f6f6f6")
    dd.log_grid(svg, Xt, ctop, ctop + ch)
    dd.lin_grid(svg, Yn, cx0, cx1, ticks=[120, 140, 160, 180], vertical=False, colour="#ffffff", sw=1)
    for v in (100, 120, 140, 160, 180):
        svg.text(cx0 - 6, Yn(v) + 3.5, str(v), size=10, anchor="end", fill=GREY)
    for v in (30, 100, 300):
        svg.path(f"M{Xt(v):.1f},{ctop + ch}v4", stroke=GREY, sw=0.8)
        svg.text(Xt(v), ctop + ch + 15, f"{v} s", size=10, anchor="middle", fill=GREY)
    svg.path("".join(f"M{Xt(t) - 1:.1f},{Yn(min(n, 180)) - 1:.1f}h2v2h-2z" for t, n, kind in steps if kind == "restructure"), stroke=None, fill=dd.ORANGE, opacity=0.7)
    best, pts = 10 ** 9, []
    for t, n, kind in steps:
        if n < best:
            best = n
            pts.append((t, n))
    pts.append((t_end, best))
    dd.curve(svg, [(t, min(n, 180)) for t, n in pts], Xt, Yn, colour=BLUE, sw=1.8, step=True)
    assert best == lo_n == n_inv == J["nodes"]
    svg.text(cx1 - 6, Yn(best) - 7, f"{best} nodes", size=10.5, anchor="end", fill=BLUE, weight="bold", halo="#f6f6f6")
    svg.text(cx0 + 6, ctop + 13, "nodes", size=10, fill=GREY, halo="#f6f6f6")
    svg.para(x4 - 28, ctop + ch + 32, f"Blue: the smallest network so far. A node is replaced by a constant, another node or a gate or two wherever the whole still equals the table; when nothing helps, the network is derived again from cuts (orange: its size then) and the search resumes. "
             f"After {t_end:.0f} s: {best} nodes, {g_end} gates once the inverters are placed.", cx1 - x4 + 28, size=10)

    # -- the result, in full --
    y = max(b1, sy, ctop + ch + 90) + 26
    svg.line(M, y - 14, svg.W - M, y - 14, stroke="#dddddd", sw=1, check=False)
    jn = nets["JvN29"]
    count = jn.count()
    svg.text(M, y + 8, f"5  The network: {g_end} gates, equal to the table on all {dd.thousands(J['checked'])} neighbourhoods", size=13, weight="bold")
    words, total = all_neighbourhoods(states)
    assert total == J["checked"]
    val = jn.evaluate(words, (1 << total) - 1)
    share = {s: val[s].bit_count() / total for s in val}
    nx0, nx1, ntop, nbot = M + 70, svg.W - M - 64, y + 30, y + 30 + 300
    L = draw_net(svg, jn, nx0, nx1, ntop, nbot, r=3.2, shade=lambda s: share[s], in_labels=True)
    ky = nbot + 22
    kx = M
    for op in ("AND", "OR", "XOR", "NOT"):
        svg.circle(kx + 5, ky - 3.5, 3.4 if op != "NOT" else 2.6, fill=GATE[op])
        kx += 14 + svg.text(kx + 13, ky, f"{count[op]} {op}", size=10.5, fill=GREY) + 16
    kx += 8 + svg.text(kx, ky, f"depth {d_end}: the longest path from a cell's bit to a bit of its next state.", size=10.5, fill=GREY)
    svg.text(kx + 6, ky, "Wire shade: the share of all neighbourhoods on which the signal is 1.", size=10.5, fill=GREY)
    ky = svg.para(M, ky + 16, f"Inputs, left: the five bits of the cell and of each of its four neighbours. Every gate works on a whole word of such bits, so on 32 cells at once on the GPU and on 256 in a register of the CPU. "
                  f"The network was compared with the table on every neighbourhood by `ruletable2netlist`, again for this figure.", svg.W - 2 * M, size=10.5)

    # -- the other three --
    y = ky + 20
    svg.line(M, y - 14, svg.W - M, y - 14, stroke="#dddddd", sw=1, check=False)
    svg.text(M, y + 8, "The other embedded networks, each equal to its table on all 33,554,432 neighbourhoods", size=13, weight="bold")
    others = [r for r in RULES if r[0] != "JvN29"]
    assert all(info[n]["checked"] == 1 << 25 for n, _, _ in others)
    colw_ = (svg.CW - 2 * 28) / 3
    bottoms = []
    for q, (name, file, stem) in enumerate(others):
        x0 = M + q * (colw_ + 28)
        I, net = info[name], nets[name]
        c = net.count()
        svg.text(x0, y + 32, f"[[{name}]]", size=12.5, weight="bold")
        svg.text(x0 + colw_, y + 32, f"{I['gates']} gates, depth {I['depth']}", size=12.5, weight="bold", anchor="end")
        draw_net(svg, net, x0 + 4, x0 + colw_ - 4, y + 42, y + 42 + 200, r=1.9 if I["gates"] < 500 else 1.5)
        head = open(os.path.join(GENERATED, f"{stem}.netlist"), encoding="utf-8").readline()
        by_hand = "circuit.netlist" in head
        t = (f"`{file}`: {I['transitions']} transitions, {I['simplified']} after simplification; as built today, not optimised: {dd.thousands(I['raw_gates'])} gates. "
             + (f"Embedded: {I['gates']} gates ({c['AND']} AND, {c['OR']} OR, {c['XOR']} XOR, {c['NOT']} NOT), optimised from a network written by hand."
                if by_hand else f"Embedded: {I['gates']} gates ({c['AND']} AND, {c['OR']} OR, {c['XOR']} XOR, {c['NOT']} NOT), compiled from the table.")
             + (f" It is larger than today's build: the embedded circuit predates the compiler's present ways of building." if I["gates"] > I["raw_gates"] else ""))
        bottoms.append(svg.para(x0, y + 42 + 200 + 16, t, colw_, size=10))
    os.makedirs(OUT, exist_ok=True)
    svg.save(os.path.join(OUT, "fig_circuits.svg"), max(bottoms) + 4)
    print("fig_circuits.svg: " + "; ".join(f"{n} {info[n]['transitions']}>{info[n]['simplified']} tr, raw {info[n]['raw_gates']}, embedded {info[n]['gates']} gates depth {info[n]['depth']}" for n, _, _ in RULES)
          + f"; JvN29 run {len(steps)} steps, {best} nodes at {t_end:.0f} s")


if __name__ == "__main__":
    which = sys.argv[1:] or ["cost", "circuits"]
    if "cost" in which:
        cost_figure()
    if "circuits" in which:
        circuits_figure()
