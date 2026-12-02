"""The drawing of the main window in ui/spec.html, made of the kit's pieces from the engines' own data.

    python ui/tools/mock_main.py            # rewrites the section `main` of ui/spec.html

One state is drawn: `squares.rle` under Hutton32 at generation 20,480, at full speed on the CPU alone, in a
window of 2560 x 1440. The window is HTML in the kit's classes (ui/tools/kit.py writes them into the
specification); what the kit has no piece for, because it is GHL's own subject, is a drawing: the cells, the
overlay of tiles, the rule's network. What it is drawn from:

    research/out/figparts/              written by `cargo run --release --example figparts` in ghl/:
        figparts.json, squares_20480.bin, squares_20480_before.bin, squares_series.bin
                                        the cells at generation 20,480 and two generations before, the CPU
                                        tiles held and stepped with their strips, and the strips stepped in
                                        each of 65,536 generations
    ghl/src/rule/generated/hutton32.netlist
                                        the rule's gate network, evaluated here on 32 cells of the pattern
    research/logs/2026-12-01/bench-xl.tsv
                                        the paper's benchmark of every known pattern, with the GPU in the race
    research/logs/2026-12-02/uibench-cpu.tsv
                                        the session's own numbers on this pattern: rates, frames, races

The script checks what it draws: two steps of the network from the cells of generation 20,478 give the cells
of generation 20,480, and the strips drawn as stepped and as changed are as many as the engine reported.
The layout of the network is research/tools/ddgraph.py, as in the paper's figures.
"""
import base64
import csv
import json
import math
import os
import re
import struct
import sys
import urllib.parse
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
SPEC = os.path.join(ROOT, "ui", "spec.html")
DATA = os.path.join(ROOT, "research", "out", "figparts")
sys.path.insert(0, os.path.join(ROOT, "research", "tools"))
from ddgraph import layered  # noqa: E402
import icons  # noqa: E402
import kit  # noqa: E402
from kit import arc, ic, polar, stage  # noqa: E402

W, H = 2560, 1440            # the window: a display of 2560 x 1440, one unit of the drawing a device pixel
UX, UY, PX = 320, 100, 3     # the universe's cell (0, 0) in the window, and the pixels of a cell
TILE, STRIP = 64, 4          # the CPU's tiles: 64 x 64 cells, in strips of 4 rows
TZ = 4                       # the pixels of a cell in the enlarged tile
RY = 44                      # where the rulers begin, under the top strip
OWN = "misc/squares.rle"     # this pattern's case in bench-xl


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
        v = dict(words)
        for n in self.order:
            op, a = self.gates[n]
            v[n] = (~v[a[0]] & mask) if op == "NOT" else v[a[0]] & v[a[1]] if op == "AND" else v[a[0]] | v[a[1]] if op == "OR" else v[a[0]] ^ v[a[1]]
        return v

    def depth(self):
        lvl = {i: 0 for i in self.inputs}
        for n in self.order:
            lvl[n] = 1 + max(lvl[a] for a in self.gates[n][1])
        return max(lvl[s] for s in self.outputs.values())


def planes_of(cells):
    """Bit k of every cell as one integer per k: bit i belongs to cell i."""
    return [int(bytes(48 + ((c >> k) & 1) for c in reversed(cells)).decode(), 2) for k in range(5)]


def neighbour_words(planes, fw, full):
    """The network's 25 inputs from the five planes of a grid of width `fw` with a dead margin."""
    words = {}
    for name, shift in (("c", 0), ("n", fw), ("e", -1), ("s", -fw), ("w", 1)):
        for k, p in enumerate(planes):
            words[f"{name}{k}"] = (p << shift) & full if shift >= 0 else p >> -shift
    return words


def png_indexed(rows, palette):
    """A palette PNG, a pixel a cell; state 0 is left clear, so the ground shows where nothing lives."""
    raw = b"".join(b"\x00" + bytes(r) for r in rows)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    plte = b"".join(bytes(c) for c in palette)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 3, 0, 0, 0))
            + chunk(b"PLTE", plte) + chunk(b"tRNS", b"\x00") + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def uri(png):
    return "data:image/png;base64," + base64.b64encode(png).decode()


def tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def sci(v):
    """4.45 and 4 for 44,491: the digits and the power of ten."""
    e = int(math.floor(math.log10(v)))
    return f"{v / 10 ** e:.2f}", e


# ---- the pieces of a drawing --------------------------------------------------------------------------

def T(x, y, s, size=10, weight=600, fill="--c-ink3", anchor=None, more=""):
    """Words in a drawing, in the kit's face. `s` is markup: an exponent is `up()`."""
    a = f' text-anchor="{anchor}"' if anchor else ""
    return f'<text x="{x:.1f}" y="{y:.1f}"{a}{more} style="font:{weight} {size}px var(--c-font);fill:var({fill})">{s}</text>'


def up(e):
    """An exponent: the face has no raised digits."""
    return f'<tspan dy="-0.45em" style="font-size:64%">{e}</tspan><tspan dy="0.29em">​</tspan>'


def seg(cx, cy, r0, r1, a):
    x0, y0 = polar(cx, cy, r0, a)
    x1, y1 = polar(cx, cy, r1, a)
    return f"M{x0:.1f},{y0:.1f}L{x1:.1f},{y1:.1f}"


def mask_uri(shapes):
    m = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">' + shapes + "</svg>"
    return "data:image/svg+xml," + urllib.parse.quote(m, safe=" =/:,.-")


KEEP = []    # the boxes of the instruments, which the lattice keeps out of


def at(x, y, w=None, h=None, inner="", item=None, n=None, cls="", more="", box=None):
    """A thing at its place in the window; with `item` it is bound to the registry, with `n` it wears a callout.
    `box`: its size where the markup does not give one."""
    bw_, bh_ = box or (w, h)
    KEEP.append((x - 8, y - 8, x + bw_ + 8, y + bh_ + 8))
    b = f' data-item="{item}"' if item else ""
    cl = f'<span class="cl">{n}</span>' if n else ""
    size = (f"width:{w}px;" if w is not None else "") + (f"height:{h}px;" if h is not None else "")
    return f'<div class="at{" " + cls if cls else ""}"{b}{more} style="left:{x}px;top:{y}px;{size}">{cl}{inner}</div>'


def named(act):
    """An action's name and its key, both taken by the page from the key table."""
    return f'<span class="nm" data-act="{act}"></span><i class="k-key"><b class="ky" data-act="{act}"></b></i>'


def dial(rate, rate_first, fps):
    """The dial: the ladder of speeds as a scale, the speed had as a band in its engine's colour with a needle,
    a notch where the first run stood, and who held the state over the last minute as the inner ring."""
    c, R, a0, a1 = 160, 105, 135.0, 405.0
    o = [f'<circle cx="{c}" cy="{c}" r="150" style="fill:var(--c-bg);fill-opacity:.8"/>',
         '<g class="k-turn"><path class="k-g-tick" d="' + "".join(seg(c, c, 136, 142 if a % 45 == 0 else 139, a) for a in range(0, 360, 9))
         + f'"/><path class="k-g-arc is-hot" style="stroke-width:3" d="{arc(c, c, 139, 250, 292)}"/></g>',
         f'<path class="k-g-fine" d="{arc(c, c, R, a0, a1)}"/>',
         '<path class="k-g-tick" d="' + "".join(seg(c, c, R, R + (9 if k % 5 == 0 else 4), a0 + (a1 - a0) * k / 20) for k in range(21)) + '"/>']
    for k in (0, 10):
        x, y = polar(c, c, R + 20, a0 + (a1 - a0) * k / 20)
        o.append(T(x, y + 3.5, "1" if k == 0 else "2" + up(k), 10, 600, "--c-ink3", "middle"))
    ah = a0 + (a1 - a0) * math.log2(rate) / 20
    af = a0 + (a1 - a0) * math.log2(rate_first) / 20
    o.append(f'<path class="k-g-arc" style="stroke:var(--c-eng-tiles);stroke-width:7" d="{arc(c, c, R - 9, a0, ah)}"/>')
    o.append(f'<path style="fill:none;stroke:var(--c-bg);stroke-width:2" d="{seg(c, c, R - 13.5, R - 4.5, af)}"/>')
    o.append(f'<path data-lit="glow" style="fill:none;stroke:var(--c-glow);stroke-width:2" d="{seg(c, c, R - 24, R + 12, ah)}"/>')
    xm, ym = polar(c, c, R + 12, a1)
    o.append(f'<path style="fill:var(--c-ink)" d="M{xm:.1f},{ym:.1f}l11,-2l-5,10z"/>' + T(xm - 2, ym + 25, "asked: max, 2" + up(20), 10, 600, "--c-ink2", "middle"))
    # who held the state over the last minute: sixty marks, the newest at the far end
    held = {False: "", True: ""}
    for i in range(60):
        held[21 <= i <= 23] += arc(c, c, R - 29, a0 + (a1 - a0) * (i + .12) / 60, a0 + (a1 - a0) * (i + .88) / 60)
    o.append(f'<path style="fill:none;stroke:var(--c-eng-tiles);stroke-width:4;stroke-opacity:.8" d="{held[False]}"/>'
             f'<path style="fill:none;stroke:var(--c-eng-recursion);stroke-width:4" d="{held[True]}"/>')
    digits, e = sci(rate)
    d1, e1 = sci(rate_first)
    o += [T(c, c - 38, "CPU tiles", 15, 700, "--c-eng-tiles", "middle"),
          T(c, c + 16, digits, 50, 300, "--c-ink", "middle", ' class="tn"'),
          T(c, c + 35, "× 10" + up(e) + " generations a second", 10, 600, "--c-ink3", "middle"),
          T(c, c + 51, f"first run {d1} × 10" + up(e1), 10, 600, "--c-ink3", "middle"),
          T(c, c + 97, f"{fps:.0f}", 20, 600, "--c-ink", "middle", ' class="tn"'),
          T(c, c + 111, "frames a second", 10, 600, "--c-ink3", "middle")]
    return "".join(o)


def frames(w, h, fps, gap99, gapmax):
    """A bar a frame, the newest lit. The bench kept the rate, the 99th percentile and the worst frame; the bars
    between them are drawn."""
    x0, y1, per_ms = 34, h - 4, (h - 14) / 4.0
    o = [f'<path class="k-c-grid" d="M{x0},{y1 - 2 * per_ms:.1f}H{w}M{x0},{y1 - 4 * per_ms:.1f}H{w}"/>',
         T(x0 - 6, y1 - 2 * per_ms + 3.5, "2 ms", 10, 600, "--c-ink3", "end"), T(x0 - 6, y1 - 4 * per_ms + 3.5, "4 ms", 10, 600, "--c-ink3", "end")]
    n = int((w - x0) // 2.5)
    seed = 20480
    for i in range(n):
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        u = seed / 0x7FFFFFFF
        ms = 1000.0 / fps - 0.16 + 0.34 * u * u
        if i in (17, 58):
            ms = gap99
        if i == n - 4:
            ms = gapmax
        now = i == n - 1
        o.append(f'<rect class="k-c-bar{" is-now" if now else ""}"{kit.LIT_GLOW if now else ""} x="{x0 + i * 2.5:.1f}" y="{y1 - ms * per_ms:.1f}" width="1.6" height="{ms * per_ms:.1f}"/>')
    return "".join(o)


def circuit(net, val, ones, word, nxt, pal, w, h, row_x):
    """The rule's network in full, lit by the 32 cells of the word: at the left a row a bit-plane of the cell and
    of each neighbour, at the right the five planes of the next generation; above them the word and what it becomes."""
    o = []
    top, bottom, q = 78, h - 16, 4.5
    names = list(net.inputs)
    groups = []
    for n_ in names:
        g_ = re.match(r"[a-z]+", n_)[0]
        if g_ not in groups:
            groups.append(g_)
    assert groups == list("cnesw") and len(names) == 25
    gi = {n_: groups.index(re.match(r"[a-z]+", n_)[0]) for n_ in names}
    hgt = bottom - top
    in_y = {n_: top + hgt * (i + 0.5 + 0.6 * gi[n_]) / (len(names) + 0.6 * (len(groups) - 1)) for i, n_ in enumerate(names)}
    outs = [net.outputs[f"o{k}"] for k in range(5)]
    assert len(set(outs)) == 5 and all(s in net.gates for s in outs)
    out_y = {s: top + hgt * (0.5 + 0.13 * (k - 2)) for k, s in enumerate(outs)}
    mat_w = 32 * q
    mx, ox = 66, w - 22 - mat_w
    gx0, gx1 = mx + mat_w + 16, ox - 16
    L = layered({g: list(a) for g, (_, a) in net.gates.items()}, gx0, gx1, top, bottom, in_y=in_y, out_y=out_y)

    def level(sig):
        return 0 if ones[sig] == 0 else 1 + min(3, (ones[sig] - 1) // 8)
    wires = {}
    for sig, (xa, ya), (xb, yb) in L.wires:
        m = (xb - xa) * 0.5
        wires[level(sig)] = wires.get(level(sig), "") + f"M{xa:.1f},{ya:.1f}C{xa + m:.1f},{ya:.1f} {xb - m:.1f},{yb:.1f} {xb:.1f},{yb:.1f}"
    o.append(f'<path class="k-c-link" d="{wires.get(0, "")}"/>')
    for k, strength in ((1, .35), (2, .55), (3, .8)):
        o.append(f'<path class="k-c-link is-on" style="stroke-opacity:{strength}" d="{wires.get(k, "")}"/>')
    o.append(f'<path class="k-c-link is-on"{kit.LIT_GLOW} d="{wires.get(4, "")}"/>')

    def gate(op, x, y, k, big=1.0):
        cls = "k-c-node" + (" is-on" if k else "")
        st = f' style="fill-opacity:{(.45, .65, .85, 1)[k - 1]}"' if k else ""
        if op == "AND":
            return f'<circle class="{cls}"{st} cx="{x:.1f}" cy="{y:.1f}" r="{2.5 * big:.1f}"/>'
        if op == "NOT":
            return f'<circle class="{cls}"{st} cx="{x:.1f}" cy="{y:.1f}" r="{1.5 * big:.1f}"/>'
        if op == "OR":
            return f'<rect class="{cls}"{st} x="{x - 2.2 * big:.1f}" y="{y - 2.2 * big:.1f}" width="{4.4 * big:.1f}" height="{4.4 * big:.1f}"/>'
        r = 3.2 * big
        return f'<path class="{cls}"{st} d="M{x:.1f},{y - r:.1f}l{r:.1f},{r:.1f}l{-r:.1f},{r:.1f}l{-r:.1f},{-r:.1f}z"/>'
    for node, (gx, gy) in L.pos.items():
        if node in net.gates:
            o.append(gate(net.gates[node][0], gx, gy, level(node)))

    def matrix(x, rows):
        on = off = ""
        for sig, y in rows:
            for i in range(32):
                sq = f"M{x + i * q:.1f},{y - 2.5:.1f}h{q - 1}v5h{1 - q}z"
                if val[sig] >> i & 1:
                    on += sq
                else:
                    off += sq
        return f'<path style="fill:var(--k-chrome);fill-opacity:.4" d="{off}"/><path style="fill:var(--c-ink)" d="{on}"/>'
    o.append(matrix(mx, [(n_, in_y[n_]) for n_ in names]))
    for g_, lab in zip(groups, ("cell", "N", "E", "S", "W")):
        ys = [in_y[f"{g_}{k}"] for k in range(5)]
        o.append(f'<path class="k-g-tick" d="M{mx - 6},{ys[0] - 2.5:.1f}h-3V{ys[-1] + 2.5:.1f}h3"/>' + T(mx - 14, (ys[0] + ys[-1]) / 2 + 3.5, lab, 10, 600, "--c-ink2", "end"))
    out_rows = [(s, L.pins[s][1] if s in L.pins else out_y[s]) for s in outs]
    o.append(matrix(ox, out_rows))
    o.append(T(ox, min(y for _, y in out_rows) - 12, "the cell, next: a row a bit-plane", 10, 600, "--c-ink2"))
    # the word, enlarged, and the word it becomes
    rq = 9
    for j, (lab, row) in enumerate((("now", word), ("next", nxt))):
        y = 16 + 14 * j
        o.append(T(row_x - 10, y + 7.5, lab, 10, 600, "--c-ink2", "end"))
        for i, c in enumerate(row):
            col = pal[c]
            o.append(f'<rect x="{row_x + i * rq}" y="{y}" width="{rq - 1}" height="{rq - 1}" style="fill:#{col[0]:02x}{col[1]:02x}{col[2]:02x};stroke:var(--k-chrome);stroke-width:.5"/>')
    lx = 468
    for op in ("AND", "OR", "XOR", "NOT"):
        o.append(gate(op, lx, 30, 4, 1.4) + T(lx + 10, 34.5, op.lower(), 12, 600, "--c-ink2"))
        lx += 52
    where = dict(graph=(gx0 - 6, top - 6, gx1 + 6, bottom + 6), planes=(mx - 52, top - 6, mx + mat_w + 4, bottom + 6),
                 rows=(row_x - 40, 12, row_x + 32 * rq + 4, 42), wires=len(L.wires), crossings=L.crossings)
    return "".join(o), where


# ---- the window ------------------------------------------------------------------------------------------

def main():
    D = json.load(open(os.path.join(DATA, "figparts.json"), encoding="utf-8"))
    S = D["tiles"]["squares"]
    snap = S["snaps"][0]
    gen = snap["g"]
    fx, fy, fw, fh = S["frame"]
    pal = [tuple(c) for c in S["palette"]]
    cells = open(os.path.join(DATA, snap["cells"]), "rb").read()
    before = open(os.path.join(DATA, snap["before"]), "rb").read()
    assert len(cells) == fw * fh == len(before) and S["name"] == "squares.rle" and S["rule"] == "Hutton32"
    bx, by, bw, bh = snap["bbox"]
    assert (bx, by) == (0, 0) and pal[0] == (0, 0, 0)

    def cell(x, y, grid=cells):
        return grid[(y - fy) * fw + (x - fx)]

    def rgb(state):
        c = pal[state]
        return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"

    # the network, checked: two steps from generation g - 2 give generation g on every cell of the frame
    net = Net(os.path.join(ROOT, "ghl", "src", "rule", "generated", "hutton32.netlist"))
    full = (1 << (fw * fh)) - 1
    step = planes_of(before)
    for _ in range(2):
        v = net.evaluate(neighbour_words(step, fw, full), full)
        step = [v[net.outputs[f"o{k}"]] for k in range(5)]
    now = planes_of(cells)
    assert step == now, "two steps of the network from generation g - 2 give the cells of generation g"
    words_all = neighbour_words(now, fw, full)

    # the tiles: those the engine stepped, with their strips, and those that hold live cells
    stepped = {(t[0], t[1]): (t[2], t[3]) for t in snap["tiles"]}
    held = set()
    for ty in range(fh // TILE):
        for tx in range(fw // TILE):
            if any(cells[(ty * TILE + r) * fw + tx * TILE:(ty * TILE + r) * fw + (tx + 1) * TILE].strip(b"\x00") for r in range(TILE)):
                held.add((tx, ty))
    # (the engine holds a few tiles more than have live cells: `held` here is the ones that can be seen)
    assert len(held) <= snap["held"] and len(stepped) == snap["stepped"], (len(held), snap["held"])
    assert sum(bin(m).count("1") for m, _ in stepped.values()) == snap["strips"]
    assert sum(bin(c).count("1") for _, c in stepped.values()) == snap["changed"]
    held |= set(stepped)

    # the word under the cursor: of the words of 32 cells in the lower array, the first with the most states
    best = None
    for y in range(236, 332):
        for x0 in range(224, 608, 32):
            n = len({cell(x0 + i, y) for i in range(32)})
            if best is None or n > best[0]:
                best = (n, x0, y)
    _, wx0, wy = best
    word = [cell(wx0 + i, wy) for i in range(32)]
    cx = wx0 + next((i for i, c in enumerate(word) if c >= 17), 16)
    cy = wy
    i0 = (wy - fy) * fw + (wx0 - fx)
    m32 = (1 << 32) - 1
    val = net.evaluate({k: (p >> i0) & m32 for k, p in words_all.items()}, m32)
    nxt = [sum(((val[net.outputs[f"o{k}"]] >> i) & 1) << k for k in range(5)) for i in range(32)]
    ones = {n: bin(v).count("1") for n, v in val.items()}

    # the session's own numbers, and the benchmark's
    ub = next(r for r in tsv(os.path.join(ROOT, "research", "logs", "2026-12-02", "uibench-cpu.tsv")) if r["pattern"] == "squares.rle")
    assert ub["engine_max"] == "Some(HostCells)" and int(ub["cells"]) == bw * bh
    rate, rate_first, fps = float(ub["rate_after_rewind"]), float(ub["rate_max"]), float(ub["fps_500"])
    gap99, gapmax = float(ub["gap_500_p99_ms"]), float(ub["gap_500_max_ms"])
    races = (int(ub["races_held"]), int(ub["races_changed"]), int(ub["races_not_held"]))
    series = struct.unpack(f"<{S['gens'] * 4}I", open(os.path.join(DATA, S["series"]), "rb").read())
    assert series[2::4][gen - 1] == snap["strips"]
    bench = [r for r in tsv(os.path.join(ROOT, "research", "logs", "2026-12-01", "bench-xl.tsv")) if r["golly_s"] and r["ghl_gpu_s"]]
    own = next(r for r in bench if r["pattern"].replace("\\", "/").endswith(OWN))
    own_times = float(own["golly_s"]) / float(own["ghl_gpu_s"])

    def px(x):
        return UX + PX * x

    def py(y):
        return UY + PX * y

    # ======== the universe: nothing here glows; the cells are their own colours in their own pixels ========
    uni = []
    sk = 99
    dust = ""
    for layer in ("d1", "d2"):
        dots = ""
        for i in range(90):
            sk = (sk * 1103515245 + 12345) & 0x7FFFFFFF
            dxx = sk % W
            sk = (sk * 1103515245 + 12345) & 0x7FFFFFFF
            dots += f'<circle cx="{dxx}" cy="{sk % H}" r="{0.7 + (sk >> 9) % 3 * 0.35:.1f}"/>'
        dust += f'<g class="{layer}">{dots}</g>'
    uni.append(f'<svg class="lay dust" viewBox="0 0 {W} {H}">{dust}</svg>')
    rows = [bytes(cell(x, y) for x in range(bw)) for y in range(bh)]
    uni.append(f'<img class="cells" alt="" src="{uri(png_indexed(rows, pal))}" style="left:{UX}px;top:{UY}px;width:{bw * PX}px;height:{bh * PX}px">')

    # the overlay of the CPU's tiles: held, stepped, the strips stepped and the strips that changed
    d_held = d_step = d_strip = d_chg = ""
    s = TILE * PX
    for (tx, ty) in sorted(held):
        x, y = px((tx - 1) * TILE), py((ty - 1) * TILE)
        if (tx, ty) not in stepped:
            d_held += f"M{x + .5},{y + .5}h{s - 1}v{s - 1}h{1 - s}z"
            continue
        d_step += f"M{x + .5},{y + .5}h{s - 1}v{s - 1}h{1 - s}z"
        ms, mc = stepped[(tx, ty)]
        for i in range(TILE // STRIP):
            yy, hh = y + i * STRIP * PX, STRIP * PX
            if ms >> i & 1:
                d_strip += f"M{x + 1},{yy + 1}h{s - 2}v{hh - 2}h{2 - s}z"
            if mc >> i & 1:
                d_chg += f"M{x + 1},{yy + 1}h4v{hh - 2}h-4z"
    over = (f'<path class="o-line" style="stroke-opacity:.22" d="{d_held}"/><path class="o-fill" style="fill-opacity:.085" d="{d_strip}"/>'
            f'<path class="o-line" style="stroke-opacity:.55" d="{d_step}"/><path class="o-fill" d="{d_chg}"/>')

    # what changed in the last two generations: white over the cell, and at the peak where the display has it
    d_lit, chg, changed, per_tile = "", [], 0, {}
    for y in range(bh):
        x = 0
        while x < bw:
            if cell(x, y) == cell(x, y, before):
                x += 1
                continue
            n = 1
            while x + n < bw and cell(x + n, y) != cell(x + n, y, before):
                n += 1
            d_lit += f"M{px(x)},{py(y)}h{PX * n}v{PX}h{-PX * n}z"
            changed += n
            chg += [(x + i, y) for i in range(n)]
            per_tile[(x // TILE, y // TILE)] = per_tile.get((x // TILE, y // TILE), 0) + n
            x += n
    uni.append(f'<svg class="lay" viewBox="0 0 {W} {H}">{over}<path class="o-new" d="{d_lit}"/></svg>')
    uni.append(f"""<i class="k-light" style="--lit:var(--k-peak);--k-m:url('{mask_uri(f'<path fill="#fff" fill-opacity=".45" d="{d_lit}"/>')}')"></i>""")
    for (x, y) in chg[::max(1, len(chg) // 130)]:
        sk = (sk * 1103515245 + 12345) & 0x7FFFFFFF
        uni.append(f'<i class="k-spark sp" style="left:{px(x)}px;top:{py(y)}px;animation-delay:-{(sk % 2400) / 1000:.2f}s"></i>')

    # ======== the instruments: one group that glows =========================================================
    fxl = []
    tcx, tcy = cx // TILE, cy // TILE
    rx, ry = px(cx) + PX / 2, py(cy) + PX / 2
    b0, b1 = px(wx0) - 4, px(wx0 + 32) + 4
    t0x, t0y, ts = px(tcx * TILE), py(tcy * TILE), TILE * PX
    ex, es = W - 12 - TILE * TZ, TILE * TZ                  # the enlarged tile, at the right edge
    ey = t0y + ts - es
    cpx, cpy, cpw, cph = 988, 1128, 1192, 300              # the circuit's plate
    row_x = (b0 + b1) // 2 - 144 - cpx                      # its word lies under the word in the universe

    # ---- over the universe: the rulers, the reticle, the lines that join a thing to its enlargement ------
    g = [f'<path class="k-g-tick" d="M0,{RY + .5}H{W}M.5,{RY}V{H}"/>']
    minor = major = ""
    for c in range(-(UX // PX) // 16 * 16, (W - UX) // PX + 1, 16):
        x = px(c) + .5
        if c % 64:
            minor += f"M{x},{RY}v4"
        else:
            major += f"M{x},{RY}v12"
            g.append(T(x + 4, RY + 11, str(c).replace("-", "−"), 9, 600))
    for c in range(-((UY - RY) // PX) // 16 * 16, (H - UY) // PX + 1, 16):
        y = py(c) + .5
        if c % 64:
            minor += f"M0,{y}h4"
        else:
            major += f"M0,{y}h12"
            g.append(T(0, 0, str(c).replace("-", "−"), 9, 600, more=f' transform="translate(10,{y - 4}) rotate(-90)"'))
    g.append(f'<path class="k-g-fine" d="{minor}"/><path class="k-g-tick" d="{major}"/>')
    g.append(f'<path data-lit="focus" style="fill:none;stroke:var(--c-accent);stroke-width:2" d="M{rx},{RY}v13M0,{ry}h13"/>')
    g.append(f'<rect class="k-lead" data-lit="hot" x="{t0x + .5}" y="{t0y + .5}" width="{ts - 1}" height="{ts - 1}"/>')
    g.append(f'<path class="k-lead is-dash" data-lit="hot" d="M{t0x + ts},{t0y}L{ex},{ey}M{t0x + ts},{t0y + ts}L{ex},{ey + es}"/>')
    g.append(f'<path class="k-lead is-dash" data-lit="hot" d="M{b0 + .5},{ry + 5.5}L{cpx + row_x},{cpy + 15}M{b1 - .5},{ry + 5.5}L{cpx + row_x + 32 * 9 - 1},{cpy + 15}"/>')
    g.append(f'<g class="k-turn"><circle cx="{rx}" cy="{ry}" r="24" style="fill:none;stroke:var(--c-accent);stroke-dasharray:2 6"/></g>'
             f'<g class="k-turn is-back" style="--k-turn:40s"><path class="k-lead" style="stroke-width:2" d="{arc(rx, ry, 38, 20, 80)}{arc(rx, ry, 38, 200, 250)}"/>'
             f'<circle cx="{rx}" cy="{ry}" r="46" style="fill:none;stroke:var(--k-chrome2);stroke-opacity:.9;stroke-dasharray:1 9"/></g>'
             f'<rect data-lit="focus" x="{b0 + .5}" y="{ry - 5.5}" width="{b1 - b0 - 1}" height="11" style="fill:none;stroke:var(--c-accent)"/>'
             f'<rect data-lit="focus" x="{rx - 3.5}" y="{ry - 3.5}" width="7" height="7" style="fill:none;stroke:var(--c-accent);stroke-width:1.5"/>')
    fxl.append(stage(W, H, "".join(g), ";position:absolute;left:0;top:0;pointer-events:none"))

    # ---- the top strip: the program and the file, the way to every command, Windows' three buttons --------
    btn = "".join(f'<path d="M{20 + 44 * i + .5},{(22 if i == 0 else 14) + .5}{d}"/>' for i, d in enumerate(("h11", "h10v10h-10z", "l10,10m0,-10l-10,10")))
    fxl.append(at(0, 0, W, RY, cls="top", inner=(
        '<span class="k-label brand">GHL</span><span class="k-file">squares.rle</span>'
        f'<span class="k-field is-strong pal" data-act="keys.palette">{ic("search", "k-small")}{named("keys.palette")}</span>'
        f'<svg class="winbtn" viewBox="0 0 140 {RY}" width="140" height="{RY}">{btn}</svg>')))
    for cls, x, y in (("tr", W - 20, RY + 8), ("br", W - 20, H - 20), ("bl", 20, H - 20)):
        fxl.append(f'<i class="k-corner {cls}" style="left:{x - (0 if cls == "bl" else 12)}px;top:{y - (0 if cls == "tr" else 12)}px"></i>')

    # ---- top left: the generation, the pattern, who holds the state, the dial ----------------------------
    fxl.append(at(24, 68, item="frame.status", n=4, box=(330, 156), inner=(
        f'<div class="k-readout k-large"><b>{gen:,}</b><span>generation</span><small>full speed · second run, after a rewind</small></div>')))
    fxl.append(at(28, 238, 300, box=(300, 54), cls="about", inner=(
        f'<span class="k-file">squares.rle</span><span class="k-body">{bw} × {bh} cells · Hutton32, 32 states</span>'
        f'<span class="k-cap k-dim">population {snap["population"]:,} · {PX} pixels a cell</span>')))
    eng = (("--c-eng-tiles", "CPU tiles", f"holds the state · {snap['stepped']} of {snap['held']} tiles stepped"),
           ("--c-eng-recursion", "Recursion", f"raced {races[0]}×, took the state {'once' if races[1] == 1 else str(races[1]) + '×'}"),
           ("--c-eng-gpu", "GPU", "off: the CPU alone"))
    fxl.append(at(20, 300, 292, item="viseng.holder", box=(292, 92), inner='<div class="k-rows" style="gap:2px">' + "".join(
        f'<div class="k-row k-eng" style="--e:var({e})"><b>{name}</b><span>{what}</span></div>' for e, name, what in eng) + "</div>"))
    fxl.append(at(420, 58, 320, 320, item="run.speed", n=5, inner=stage(320, 320, dial(rate, rate_first, fps))))

    # ---- left: bench-xl as fans, and the keys of the place the focus is in --------------------------------
    fan_svg, n_cases, _ = kit.fans(252, 314, OWN)
    fxl.append(at(16, 404, 288, 434, item="visres.xl-ratio", n=7, inner=(
        '<div class="k-plate k-float k-s2 k-cut-tl k-cut-br k-bar-r k-panel fill">'
        f'<div class="k-head">{ic("chart-network")}bench-xl</div>'
        f'<div class="k-cap" style="margin-top:8px">{n_cases} cases, the GPU in the race</div>'
        '<div class="k-cap">how many times faster than Golly, by Golly’s time</div><div class="k-cap k-dim">the paper’s log, 2026-12-01</div>'
        + stage(252, 314, fan_svg) + "</div>")))
    acts = ("run.play", "run.step", "run.faster", "run.rewind", "view.cursor", "view.fit", "probe.race", "light.glow",
            "vis.find", "probe.hud", "light.hdr", "keys.help")
    fxl.append(at(16, 856, 288, item="keys.help", n=11, box=(288, 510), inner=(
        f'<div class="k-head">{ic("keyboard")}Keys</div><div class="k-rows keys">' + "".join(
            f'<div class="k-row k-act" data-act="{a}">{ic(icons.of_action(a))}{named(a)}</div>' for a in acts) + "</div>")))

    # ---- right: every frame's time, the boards, the probe's readings, the tile under the cursor ------------
    fxl.append(at(W - 12 - 256, 68, 256, 190, item="probe.frames", n=8, inner=(
        '<div class="k-plate k-float k-s2 k-cut-tl k-cut-br k-bar-r k-panel fill">'
        f'<div class="k-head">{ic("activity")}Frames</div>'
        f'<div class="k-cap" style="margin-top:8px">99 % within {gap99:.2f} ms · worst {gapmax:.2f} ms</div>'
        + stage(220, 104, frames(220, 104, fps, gap99, gapmax)) + "</div>")))
    fxl.append(at(W - 12 - 256, 300, item="vis.boards", n=12, box=(148, 140), inner=(
        f'<div class="k-tag boards-h">{ic("layout-dashboard", "k-small")}Boards</div><div class="boards">' + "".join(
            f'<span class="k-tile k-small{" is-on" if i == 2 else " is-off" if i >= 6 else ""}">{i + 1}</span>' for i in range(9)) + "</div>")))
    ms_, mc_ = stepped.get((tcx + 1, tcy + 1), (0, 0))
    state = cell(cx, cy)
    fxl.append(at(ex, ey - 190, item="probe.cell", cls="probe", box=(256, 64), inner=(
        f'<div class="k-readout k-small"><b>{cx}, {cy}</b><span>cursor</span></div>'
        f'<div class="k-readout k-small"><b><span class="k-state"><i style="--st:{rgb(state)}"></i>{state}</span></b><span>state</span></div>')))
    fxl.append(at(ex, ey - 116, item="probe.tile", box=(256, 110), inner=(
        f'<div class="k-readout k-small"><b>{tcx}, {tcy}</b><span>tile</span>'
        f'<small>{bin(ms_).count("1")} of {TILE // STRIP} strips stepped · {bin(mc_).count("1")} changed</small></div>')))
    trow = [bytes(cell(tcx * TILE + x, tcy * TILE + y) for x in range(TILE)) for y in range(TILE)]
    d_s = d_c = d_l = ""
    for i in range(TILE // STRIP):
        yy = i * STRIP * TZ
        d_l += f"M10,{yy + .5}h{es}"
        if ms_ >> i & 1:
            d_s += f"M0,{yy + 1}h4v{STRIP * TZ - 2}h-4z"
        if mc_ >> i & 1:
            d_c += f"M5,{yy + 1}h3v{STRIP * TZ - 2}h-3z"
    wyy, wxx = (cy - tcy * TILE) * TZ, 10 + (wx0 - tcx * TILE) * TZ
    tile_svg = (f'<path class="o-line" style="stroke-opacity:.2" d="{d_l}"/><path class="o-fill" style="fill-opacity:.45" d="{d_s}"/><path class="o-fill" d="{d_c}"/>'
                f'<rect class="k-g-tick" x="9.5" y="-.5" width="{es + 1}" height="{es + 1}"/>'
                f'<rect data-lit="focus" x="{wxx - .5}" y="{wyy - 1.5}" width="{32 * TZ + 1}" height="{TZ + 3}" style="fill:none;stroke:var(--c-accent)"/>')
    fxl.append(at(ex - 10, ey, es + 10, es, item="viseng.tile", n=9, cls="tile", inner=(
        f'<div class="k-cap tile-h">{ic("grid-lines", "k-small")}Tile {tcx}, {tcy} · {TZ} pixels a cell</div>'
        f'<img class="cells" alt="" src="{uri(png_indexed(trow, pal))}" style="left:10px;top:0;width:{es}px;height:{es}px">'
        + stage(es + 10, es, tile_svg, ";position:absolute;left:0;top:0;overflow:visible")
        + '<div class="k-tag tile-k"><i class="o-k1"></i>stepped<i class="o-k2"></i>changed</div>')))

    # ---- bottom: the rule as its gate network, lit by the 32 cells under the cursor; the strips ------------
    net_svg, where = circuit(net, val, ones, word, nxt, pal, cpw, cph, row_x)

    def zone(item, box, n=None):
        x0, y0, x1, y1 = box
        cl = f'<span class="cl">{n}</span>' if n else ""
        return f'<span class="zone" data-item="{item}" style="left:{x0:.0f}px;top:{y0:.0f}px;width:{x1 - x0:.0f}px;height:{y1 - y0:.0f}px">{cl}</span>'
    fxl.append(at(cpx, cpy, cpw, cph, inner=(
        '<div class="k-plate k-float k-s2 k-cut-tl k-cut-br k-bar-l k-bar-hot fill">'
        + stage(cpw, cph, net_svg, ";position:absolute;left:0;top:0")
        + f'<div class="k-head circuit-h">{ic("circuit-board")}Circuit</div>'
        f'<div class="circuit-c"><span class="k-cap">Hutton32 · {len(net.order)} gates · depth {net.depth()}</span>'
        '<span class="k-cap k-dim">lit by how many of the 32 cells give a one</span></div></div>'
        + zone("visrule.word", where["graph"], 10) + zone("visrule.planes", where["planes"]) + zone("visrule.cells", where["rows"]))))
    meter_svg, m_gen, m_every = kit.meter(316, 132, caption=False)
    assert m_gen == gen
    fxl.append(at(W - 12 - 352, cpy, 352, cph, item="viseng.strips", n=6, inner=(
        '<div class="k-plate k-float k-s2 k-cut-tr k-cut-bl k-bar-r k-panel fill">'
        f'<div class="k-head">{ic("rows-3")}Strips</div>'
        f'<div class="strips-n"><b class="k-big">{snap["strips"]:,}</b><span class="k-cap">stepped in this generation, of {snap["held"] * TILE // STRIP:,}<br>{snap["changed"]} of them changed</span></div>'
        + stage(316, 132, meter_svg)
        + f'<div class="k-cap k-dim">a bar a generation · every {m_every}th, from {gen - 63 * m_every:,} to {gen:,}</div></div>')))

    # ---- what else is bound: places in the universe itself ------------------------------------------------
    busy = max((k for k in per_tile if k != (tcx, tcy) and k[1] < 5), key=lambda k: per_tile[k])
    fxl.append(zone("view.cells", (px(352), py(4), px(644), py(124)), 1))
    fxl.append(zone("overlay.tiles", (px(64), py(128), px(192), py(192)), 2))
    fxl.append(zone("view.cursor", (b0 - 8, ry - 16, b1 + 8, ry + 16), 3))
    fxl.append(zone("light.activity", (px(busy[0] * TILE), py(busy[1] * TILE), px(busy[0] * TILE + TILE), py(busy[1] * TILE + TILE)), 13))

    # the lattice: a cross at every corner of a tile, across the whole window, but not under an instrument
    lattice = []
    for j in range(-1, 9):
        for i in range(-2, 13):
            x, y = px(i * TILE), py(j * TILE)
            if 20 < x < W - 8 and RY + 20 < y < H - 8 and not any(x0 < x < x1 and y0 < y < y1 for x0, y0, x1, y1 in KEEP):
                lattice.append(f'<i class="k-cross" style="left:{x}px;top:{y}px"></i>')
    uni = lattice + uni
    # the layout, checked: no instrument lies over a live cell (the lines that join things, and the reticle, do)
    for x0, y0, x1, y1 in KEEP[1:]:
        c0, c1 = max(0, (int(x0) + 8 - UX) // PX), min(bw, -(-(int(x1) - 8 - UX) // PX))
        for r in range(max(0, (int(y0) + 8 - UY) // PX), min(bh, -(-(int(y1) - 8 - UY) // PX))):
            assert c0 >= c1 or not rows[r][c0:c1].strip(b"\x00"), ("an instrument covers live cells", x0, y0, x1, y1, r)

    figure = f'''<figure class="mock whole" id="mock-main">
<div class="app hero">
<div class="win k-ground" aria-label="The main window: squares.rle at generation {gen:,}">
<div class="uni">
{chr(10).join(uni)}
</div>
<div class="fx k-glow">
{chr(10).join(fxl)}
</div>
</div>
</div>
<a class="whole-close" href="#main">Back to the document</a>
<figcaption><b>The main window on a display of {W}×{H}, one unit of the drawing a device pixel.</b> <code>squares.rle</code> at generation
{gen:,}, at full speed on the CPU alone, in its second run after a rewind; the overlay of tiles and strips is on, and the cursor is on a
word of 32 cells in the lower array. <a href="#mock-main">See it at the size of the window</a>: on a display of {W}×{H} with the browser
in fullscreen it is then at its true size.</figcaption>
<ul class="clkey">
<li><span class="cl">1</span><span>The universe, edge to edge: there is no frame around it, and every instrument floats over it. {snap["population"]:,} live cells at {PX} pixels a cell; the rulers along the window's top and left edges are in cells.</span></li>
<li><span class="cl">2</span><span>The overlay of the CPU's tiles: {snap["held"]} tiles held, {snap["stepped"]} stepped in the last generation, {snap["strips"]} strips of them, a mark at the left of each of the {snap["changed"]} that changed.</span></li>
<li><span class="cl">3</span><span>The cursor: a cell and the word of 32 cells it lies in, in the focus colour, with a mark on each ruler. This is the one focus mark on screen.</span></li>
<li><span class="cl">4</span><span>The generation, the largest thing on screen; under it the pattern, and who holds the state.</span></li>
<li><span class="cl">5</span><span>The dial: the scale is the ladder of speeds from 1 to 2<sup>20</sup> generations a second, the band is the speed had, in the colour of the engine that gives it, with a needle at its end and a notch where the first run stood; the inner ring is who held the state over the last minute.</span></li>
<li><span class="cl">6</span><span>The strips stepped in every {m_every}th generation up to this one, the engine's own count, the newest lit.</span></li>
<li><span class="cl">7</span><span>The paper's bench-xl as fans: a fibre a case, from the engine that finished first up to the case's place, Golly's time across and how many times faster GHL was up. Printed data, dated; this pattern's own case in the warm colour, {own_times:.1f} times.</span></li>
<li><span class="cl">8</span><span>A bar a frame, the newest lit.</span></li>
<li><span class="cl">9</span><span>The tile under the cursor at {TZ} pixels a cell, joined to its place in the universe by two dashed lines, with its strips at its left edge; above it the probe's readings.</span></li>
<li><span class="cl">10</span><span>The rule's network in full, every wire and gate lit by how many of the 32 cells of the word give a one there; at the left the word's bit-planes and its neighbours', at the right the next generation's. Above them the word itself, three times enlarged and joined to the universe, and the word it becomes.</span></li>
<li><span class="cl">11</span><span>The keys of the place the focus is in, each with its icon and its name, all three from the key table.</span></li>
<li><span class="cl">12</span><span>The boards, by their digits: the third is the one shown.</span></li>
<li><span class="cl">13</span><span>Light what changed: the {changed:,} cells that are not what they were two generations ago are white at the peak for a tenth of a second, and a few give off sparks.</span></li>
</ul>
</figure>'''
    stats = dict(gen=gen, bw=bw, bh=bh, pop=snap["population"], held=snap["held"], stepped=snap["stepped"], strips=snap["strips"], changed_strips=snap["changed"],
                 changed_cells=changed, gates=len(net.order), depth=net.depth(), rate=rate, rate_first=rate_first, fps=fps, gap99=gap99, gapmax=gapmax,
                 races=races, cursor=(cx, cy), word=(wx0, wy), wires=where["wires"], crossings=where["crossings"], cases=n_cases, own_times=round(own_times, 2),
                 busy=busy, figure_bytes=len(figure))
    print(stats)
    return figure, stats


STYLE = '''<style>
/* The main window's drawing: a window of 2560 x 1440 in the kit's classes (the product-kit block), made as small as
   the page needs. What follows is only what places the pieces, and the few things that are GHL's own subject. */
.hero{position:relative;container-type:inline-size;aspect-ratio:16/9;border-radius:0;overflow:hidden;background:#000}
.app.hero>.win{position:absolute;left:0;top:0;width:2560px;height:1440px;border-radius:0;overflow:hidden;transform-origin:0 0;
  --z:tan(atan2(100cqw,2560px));scale:var(--z)}
.win .uni,.win .fx{position:absolute;inset:0}
.win .at,.win .zone,.win .fill,.win .k-corner,.win .sp{position:absolute}
.win .fill{inset:0}
.win svg.lay{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.win img.cells{position:absolute;image-rendering:pixelated;max-width:none}
.win text.tn{font-variant-numeric:tabular-nums}
/* the universe's own: the lattice of tiles, the overlay in the colour of the engine whose tiles they are, what changed */
.win .uni>.k-cross{position:absolute;translate:-6px -6px}
.win .dust circle{fill:var(--k-chrome2)} .win .dust .d1{opacity:.5;animation:m-drift 27s ease-in-out infinite alternate}
.win .dust .d2{opacity:.3;animation:m-drift 43s ease-in-out infinite alternate-reverse}
@keyframes m-drift{to{translate:16px -10px}}
.win .o-line{fill:none;stroke:var(--c-eng-tiles)} .win .o-fill{fill:var(--c-eng-tiles)} .win .o-new{fill:#fff;fill-opacity:.4}
.win .sp{width:3px;height:3px;animation:m-spark 2.4s linear infinite}
@keyframes m-spark{from{translate:0 0;opacity:.95}to{translate:5px -44px;opacity:0}}
@media (prefers-reduced-motion:reduce){.win .dust g,.win .sp{animation:none}}
/* the top strip and the corners of the screen */
.win .top{display:flex;align-items:center;gap:14px;padding:0 0 0 24px}
.win .top .brand{font-weight:700;letter-spacing:.16em}
.win .top .pal{position:absolute;left:50%;top:10px;translate:-50% 0;gap:10px}
.win .top .winbtn{position:absolute;right:0;top:0;fill:none;stroke:var(--k-chrome2)}
.win .k-corner.tr{rotate:90deg} .win .k-corner.br{rotate:180deg} .win .k-corner.bl{rotate:270deg}
/* placing inside the pieces */
.win .about{display:grid;gap:3px}
.win .k-plate>.k-stage{margin-top:8px}
.win .keys{margin-top:12px;gap:6px}
.win .boards-h,.win .tile-h{display:flex;align-items:center;gap:8px}
.win .boards{display:grid;grid-template-columns:repeat(3,44px);gap:8px;margin-top:10px}
.win .probe{display:flex;gap:8px}
.win .tile{background:linear-gradient(var(--c-sunk),var(--c-sunk)) 10px 0/256px 256px no-repeat}
.win .tile-h{position:absolute;left:10px;top:-26px;white-space:nowrap} .win .tile-k{position:absolute;left:10px;top:262px;display:flex;align-items:center;gap:6px}
.win .o-k1,.win .o-k2{width:4px;height:10px;background:var(--c-eng-tiles)} .win .o-k1{opacity:.45} .win .o-k2{width:3px;margin-left:12px}
.win .circuit-h{position:absolute;left:22px;top:16px} .win .circuit-c{position:absolute;left:176px;top:17px;display:grid;gap:3px}
.win .strips-n{display:flex;align-items:flex-end;gap:12px;margin-top:10px}
/* a control's name and its key come from the key table, through the page */
.hero .nm::before{content:attr(data-tip)} .hero .ky{font:inherit} .hero .ky::before{content:attr(data-key)}
.app.hero [data-b]{opacity:1}
html.marks .app.hero .nm,html.marks .app.hero .ky{outline:0}
/* a callout is the page's, so it keeps the page's size however small the window is drawn */
.hero .cl{position:absolute;left:0;top:0;z-index:3;transform-origin:0 0;scale:calc(1 / var(--z));translate:-8px -8px}
/* the drawing at the size of the window: the figure taken out of the page while it is the link's target */
figure.mock.whole .whole-close{display:none}
figure.mock.whole:target{position:fixed;inset:0;z-index:70;margin:0;background:#000;display:grid;place-items:center}
figure.mock.whole:target .hero{width:min(100vw,177.78vh);border:0}
figure.mock.whole:target figcaption,figure.mock.whole:target .clkey,figure.mock.whole:target .cl{display:none}
figure.mock.whole:target .whole-close{display:block;position:fixed;right:10px;bottom:8px;font:11px var(--body);color:#8BA9B6;opacity:.6}
</style>'''


SECTION = '''<section id="main" data-icon="d-anatomy" data-group="Front matter" data-title="The main window, drawn">
<h2>The main window, drawn</h2>
<p>One drawing of the whole window, in <a href="#look">the look</a> and made of <a href="#kit">the kit</a>'s pieces. It is
flat: the universe is face-on and fills the window, a cell three pixels, untouched by glow; every instrument floats over
it, placed where the pattern leaves room, and a thing shown twice is joined to its enlargement by two dashed lines. It
does not follow <a href="#anatomy">Anatomy of the window</a>: there are no docks and no status line in it. The window is
drawn for a display of 2560×1440, one unit a device pixel; a board for a smaller display, down to 1920×1080, holds fewer
instruments, and is not drawn here. The drawing moves a little, as the program would: rings turn about the cursor and the
dial, sparks leave the cells that changed, dust drifts.</p>
__STYLE__
__FIGURE__

<h3>What of the kit it is made of</h3>
<p>Nothing in the window has a look of its own: each instrument is a piece of the kit, in the kit's measures, and the
drawing's own style sheet only places them. Three things are not pieces, because they are GHL's subject and not its
chrome: the cells, the overlay of tiles in the colour of the engine whose tiles they are, and the dust.</p>
<div class="tw"><table>
<tr><th>In the window</th><th>The kit's piece</th></tr>
<tr><td>The generation; the cursor, the state and the tile under it</td><td>Readouts: the large one, and three small ones, the state with its square</td></tr>
<tr><td>bench-xl, the frames, the strips, the circuit</td><td>Plates at a tenth strength with two corners cut, a head of an icon and a name, a bar at an edge</td></tr>
<tr><td>Who holds the state; the keys</td><td>Rows: an engine a row with a bar in its colour; a command a row with its icon, its name and its key in brackets</td></tr>
<tr><td>The way to every command; the boards</td><td>A field with a key; numbered tiles, the one in use warm, the empty ones faint</td></tr>
<tr><td>The dial, the reticle</td><td>The dial and the reticle as the kit draws them, the dial half as large again</td></tr>
<tr><td>bench-xl, the network, the two meters</td><td>The graphs: fans from three roots, links with a node a gate, a bar a sample</td></tr>
<tr><td>The lines from the tile and from the word to their enlargements</td><td>Dashed leaders, in the warm colour</td></tr>
<tr><td>The crosses at the corners of tiles, the corners of the screen, the rulers</td><td>Marks: crosses, corners, and ticks</td></tr>
</table></div>
<p>And the light is the kit's. Plates, hairlines, rings, ticks and the lattice stand at chrome; words, numbers, icons, the
series of a chart and the cells themselves at paper white. Lit, where the display has the light: the warm bar of the
circuit's plate, which is the instrument in use, since it computes the word under the cursor; the reticle and its marks on
the rulers and in the enlarged tile, which are the focus; the dashed lines and the outline of the tile; the needle of the
dial; the newest bar of each meter; the wires of the network that carry a one for more than three quarters of the word;
this pattern's fibre among the fans. At the peak: the cells that changed, and their sparks. Each of these has a second
sign, a colour or a shape or a place, and a display without the light shows that.</p>

<h3>What in it is measured, and what is only drawn</h3>
<p>The drawing is made by <code>ui/tools/mock_main.py</code> from the engines' own dumps and logs, and the script
checks what it draws: two steps of the rule's network from the cells of generation __G2__ give the cells of generation
__GEN__ on the whole frame, and the strips drawn as stepped and as changed are as many as the engine reported.</p>
<div class="tw"><table>
<tr><th>In the drawing</th><th>Where it is from</th></tr>
<tr><td>The cells; the cells lit as changed (__CHG__ of them, in the last two generations)</td><td>The CPU tiles' run of the paper's Fig. 4, at generation __GEN__ and two generations before</td></tr>
<tr><td>Tiles held and stepped, strips stepped and changed; the meter of strips</td><td>The same run: the engine's own report, generation by generation</td></tr>
<tr><td>The network, the word's bit-planes, every wire's and gate's light, the next generation</td><td><code>hutton32.netlist</code>, the network the engine runs, evaluated on the 32 cells under the cursor</td></tr>
<tr><td>__RATE__ and __RATE1__ generations a second, __FPS__ frames a second, the 99th percentile and the worst frame, the races counted</td><td>The session's own bench on this pattern with the CPU alone, 2026-12-02: the rate after a rewind and on the first run</td></tr>
<tr><td>The fans: every case of bench-xl that both programs finished</td><td>The paper's log of 2026-12-01, with the GPU in the race</td></tr>
<tr><td>The heights of the frame meter's other bars, and which minute-marks of the dial's inner ring are the recursion's</td><td>Drawn: the bench kept the percentiles and the count of races, not every frame and not the moment of each race</td></tr>
</table></div>

<h3>What was taken from the films' interfaces</h3>
<p>Two things were read before the window was first drawn: a survey of interfaces made for films
(<a href="https://www.sitepoint.com/14-top-sci-fi-designs-to-inspire-your-next-interface/">SitePoint, 2018</a>), and the
reference library of <a href="#look">the look</a>, which the kit was then cut from.</p>
<div class="tw"><table>
<tr><th>Seen there</th><th>Here</th></tr>
<tr><td>One subject fills the screen, and the readouts stand around it, tied to its parts by thin lines</td><td>The universe is the window. An instrument is joined to what it reads: the word to the circuit, the tile to its enlargement</td></tr>
<tr><td>One number far larger than everything else: a countdown, a reading in the middle of a ring</td><td>The generation, at a hundred pixels; the rate in the dial</td></tr>
<tr><td>Round gauges: a ring of ticks, a band, a figure inside</td><td>The dial of speed asked and speed had, with the holders of the last minute as its inner ring</td></tr>
<tr><td>Panes with cut corners that fit round each other, not rectangles in a grid</td><td>Plates of unequal sizes with two cut corners each, placed in the pattern's own empty regions</td></tr>
<tr><td>Rulers along the edges of a picture, and a reticle on the thing looked at</td><td>The two rulers in cells along the window's edges, and the cursor marked on them</td></tr>
<tr><td>The subject twice, whole and enlarged, side by side</td><td>The tile under the cursor at four pixels a cell, with its strips; the word at nine</td></tr>
<tr><td>Rows of small charts in one ink, with hardly a word</td><td>Strips and frames: two meters, labels of a few words</td></tr>
<tr><td>Line art in one colour on black; a wall of small lit parts</td><td>The rule's network: every gate, lit by the cells</td></tr>
<tr><td>A numbered strip to choose from; a row of named keys</td><td>The boards by digit; the keys of the focused place, with their names</td></tr>
</table></div>
<p>The cross at every corner of a tile, the bands across the tiles and the rulers look like dressing and are each a
reading; the dust is dressing and nothing else.</p>

<h3>What this drawing changes</h3>
<p>Until it is accepted or redrawn, this section is a proposal, and <a href="#anatomy">Anatomy of the window</a>
still says what the regions are. Accepted, it replaces these parts of it:</p>
<div class="tw"><table>
<tr><th>Anatomy says</th><th>The drawing has</th></tr>
<tr><td>Three panels at the left, right and lower edge, which open, close and give way</td><td>Instruments, each placed and sized by itself, over the universe; a board is a set of them with their places</td></tr>
<tr><td>A status line along the bottom</td><td>No line: the generation at the top left, the rate in the dial, the cursor's readings beside its tile, the pattern's name under the generation</td></tr>
<tr><td>The viewport is what the panels leave</td><td>The universe is the whole window; a fitted pattern is placed so that its own empty regions and the margins hold the instruments</td></tr>
<tr><td>Windows' own title bar</td><td>The universe runs under the top edge: the name at the left, the way to every command in the middle, Windows' three buttons at the right</td></tr>
<tr><td>A key strip only while a group is open</td><td>The keys of the focused place as rows, which a person can put away</td></tr>
</table></div>
</section>'''


def splice(figure, st):
    s = open(SPEC, encoding="utf-8", newline="").read()
    crlf = "\r\n" in s
    if crlf:
        s = s.replace("\r\n", "\n")
    digits, e = sci(st["rate"])
    d1, e1 = sci(st["rate_first"])
    sec = (SECTION.replace("__STYLE__", STYLE).replace("__FIGURE__", figure)
           .replace("__GEN__", f"{st['gen']:,}").replace("__G2__", f"{st['gen'] - 2:,}").replace("__CHG__", f"{st['changed_cells']:,}")
           .replace("__RATE__", f"{digits} × 10<sup>{e}</sup>").replace("__RATE1__", f"{d1} × 10<sup>{e1}</sup>").replace("__FPS__", f"{st['fps']:.0f}"))
    m = re.search(r'<section id="main"[^>]*>.*?</section>\n', s, flags=re.S)
    if m:
        s = s[:m.start()] + sec + "\n" + s[m.end():]
    else:
        i = s.index('<section id="s-view"')
        s = s[:i] + sec + "\n\n" + s[i:]
    if crlf:
        s = s.replace("\n", "\r\n")
    open(SPEC, "w", encoding="utf-8", newline="").write(s)
    print("spec.html", len(s), "bytes; the section", len(sec))


if __name__ == "__main__":
    fig, st = main()
    splice(fig, st)
