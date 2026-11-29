"""The headline figure of paper.md (research/figures/ghl_overview.svg): how GHL advances a universe,
the words used, one pattern carried through the race and through every engine, and every case
against Golly. The layout follows the first design's overview (ghl_overview_first_design.svg): a head,
a strip of steps that defines the terms, and numbered panels.

    cargo run --release -p ghl --example figdata      (research/out/figdata: states and engine data)
    python research/tools/fig_overview.py

Nothing is typed in. The pattern's states, the memo's base tiles, the strips the CPU's tiles step
and the tiles the GPU's dispatches step come from `ghl/examples/figdata.rs`, which checks each part
against the engine's own counters before writing it; the times come from the logs of
`tests/fixtures/vs_golly.py` and `examples/gpubench.rs` (research/logs/2026-11-29); the network is read
from its netlist file and evaluated here on every cell of the frame against the next state.

Panels 1 and 2 (six universes; the rule as a circuit) are the first design's, drawn by its own code
(`ghl_diagram.py`, from `research/out/overview.json`) and unchanged; the engines' panels show the same
moment of `squares.rle`, generation 20,480, and mark the 32 cells of panel 2.

    python research/tools/fig_overview.py [OUT.svg]        (default research/figures/ghl_overview.svg)
"""
import json
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ddfig as dd  # noqa: E402
from ddfig import GREY, INK, MID, Svg  # noqa: E402
import fig_gpu_tiles as gt  # noqa: E402
from fig_gpu_tiles import png_clear  # noqa: E402
import fig_results as fr  # noqa: E402
import ghl_diagram as gd  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(ROOT, "research", "out", "figdata")
LOGS = os.path.join(ROOT, "research", "logs", "2026-11-29")
NETDIR = os.path.join(ROOT, "ghl", "src", "rule", "generated")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "research", "figures", "ghl_overview.svg")
# the race on one pattern and every case against Golly: its own figure, in the paper's section on the race
RACE_OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "research", "figures", "fig_race.svg")
# the time limit of a Golly configuration in the sweep that timed Golly at 2^22 generations
# (`vs_golly.py --timeout 150`, paper Appendix A)
GOLLY_LIMIT_S = 150
# the engines' colours, the same in every figure of the paper (blue and green belong to the rules)
COLOUR = fr.COLOUR
ENG = {"Host": "recursion", "HostCells": "CPU tiles", "GpuSharedTile": "GPU tiles"}
GATE = {"AND": "#7f9bd0", "OR": "#f0a35e", "XOR": "#5fb89a", "NOT": "#b0b0b0"}
GROUND = "#0b0b0b"
PLOT = "#f6f6f6"
# the light cone's colours and scale, chosen by the author with research/out/picker/light_cone.html
# (written by the same data) on 2026-11-29
CONE_STYLE = {"gradient": ["#fcfe7c", "#fc8961", "#b73779", "#51127c", "#000004"], "scale": "sqrt", "clamp": 96,
              "background": "#000000", "bands": "#212121", "band_edges": "#7d7d7d", "cone": "#c9c9c9", "epoch_lines": "#ffffff"}


# ---- data ---------------------------------------------------------------------------------------

def load():
    d = json.load(open(os.path.join(DATA, "figdata.json"), encoding="utf-8"))
    w, h = d["frame"]["w"], d["frame"]["h"]
    d["state"] = {}
    for s in d["states_files"]:
        b = open(os.path.join(DATA, s["file"]), "rb").read()
        assert len(b) == w * h
        d["state"][s["generation"]] = b
    raw = open(os.path.join(DATA, d["memo"]["file"]), "rb").read()
    d["blocks"] = [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw), 4)]
    assert len(d["blocks"]) == d["memo"]["blocks_w"] * d["memo"]["blocks_h"]
    return d


def sweep():
    """Times of `squares.rle` per run length: Golly, each engine alone, the two races."""
    rows = {}
    for r in fr.tsv("ghl-squares-runlength.tsv"):
        g = int(r["generations"])
        eng = [ENG[e.strip()] for e in r["engines"].split(" | ")]
        assert r["state"] == "same,same,same,same,same", f"{g}: a final state differs from Golly's"
        assert eng[2] == "recursion" and eng[3] == "CPU tiles" and eng[4] == "GPU tiles", eng
        rows[g] = dict(golly=float(r["golly_s"]), race=float(r["ghl_gpu_s"]), race_win=eng[0], cpu_race=float(r["ghl_auto_s"]), cpu_win=eng[1],
                       recursion=float(r["ghl_host_s"]), tiles=float(r["ghl_tiles_s"]), gpu=float(r["ghl_shared_s"]))
    four = fr.tsv("ghl-squares-runlength-4m.tsv")
    assert len(four) == 1
    f = four[0]
    big = int(f["generations"])
    # the first sweep's row of 2^22 runs over several lines: the engines' field holds what the three
    # runs that failed printed
    with open(os.path.join(LOGS, "ghl-squares-runlength-first.tsv"), encoding="utf-8") as fh:
        text = fh.read()
    row = re.search(rf"(?m)^misc/squares\.rle\t{big}\tHutton32\t([^\t]*)\t", text)
    assert row and row.group(1) == "", "Golly did not finish"
    assert text[row.start():].count("allocation of 2147483648 bytes failed") == 3, "the race, the CPU's race and the recursion each ran out of memory"
    assert f["golly_s"] == "", "Golly did not finish"
    rows[big] = dict(golly=None, race=None, cpu_race=None, recursion=None, tiles=float(f["ghl_tiles_s"]), gpu=float(f["ghl_shared_s"]))
    return rows, big


def raster(state, w, h, palette, x0=0, y0=0, cw=None, ch=None, dim=None, scale=1):
    cw, ch = cw or w, ch or h
    pal = [tuple(c) for c in palette]
    if dim is not None:
        pal = [tuple(int(v * dim) for v in c) for c in pal]
    rows = [state[(y0 + y) * w + x0:(y0 + y) * w + x0 + cw] for y in range(ch)]
    return dd.png_indexed(rows, pal, scale=scale)


def generations(g):
    e = g.bit_length() - 1
    return f"2^{{{e}}}" if 1 << e == g else dd.thousands(g)


def seconds(s):
    return fr.duration(s)


def cells_of_panel2(d, D, cells32):
    """Where the 32 cells of panel 2 lie in GHL's frame: the first design's frame of `squares.rle` at the
    same generation is found inside GHL's state, cell for cell (two programs, one state)."""
    sw = D["sweep"]
    assert sw["generation"] == d["at"], "panels 1-2 and the engines' panels show one moment"
    old = gd.grid_rows(sw["cells"])
    ow, oh = len(old[0]), len(old)
    w, h = d["frame"]["w"], d["frame"]["h"]
    st = d["state"][d["at"]]
    hits = []
    for oy in range(0, h - oh + 1):
        for ox in range(0, w - ow + 1):
            if all(st[(oy + j) * w + ox:(oy + j) * w + ox + ow] == old[j] for j in range(oh)):
                hits.append((ox, oy))
    assert len(hits) == 1, f"the first design's frame lies {len(hits)} times in GHL's"
    ox, oy = hits[0]
    return (None, cells32[0] + ox, cells32[1] + oy)


# ---- the strip: how it works, and the words --------------------------------------------------------

def pic_tiles(svg, xr, yc):
    for k, c in enumerate(["#9a9a9a", "#d6d6d6", "#9a9a9a", "#d6d6d6", "#5c5c5c", "#9a9a9a"]):
        svg.rect(xr - 30 + (k % 3) * 10, yc - 8.5 + (k // 3) * 9, 9, 8, fill=c)


def pic_race(svg, xr, yc):
    for k, (name, n) in enumerate((("recursion", 15), ("CPU tiles", 10), ("GPU tiles", 23))):
        svg.rect(xr - 30, yc - 8 + k * 6, n, 4, fill=COLOUR[name])
    svg.line(xr - 5, yc - 10, xr - 5, yc + 9, stroke=INK, sw=1.3, check=False)


def pic_first(svg, xr, yc):
    svg.rect(xr - 30, yc + 1, 23, 4, fill=COLOUR["GPU tiles"])
    svg.line(xr - 5, yc - 10, xr - 5, yc + 9, stroke=INK, sw=1.3, check=False)
    svg.path(f"M{xr - 5:.1f},{yc - 10:.1f}h-9l3,3l-3,3h9", stroke=None, fill=INK)


def pic_memo(svg, xr, yc):
    for k in range(4):
        cx = xr - 27 + k * 7.5
        svg.line(xr - 16, yc - 6, cx, yc + 6, stroke=MID, sw=0.8, check=False)
        svg.circle(cx, yc + 6, 2.3, fill=MID)
    svg.circle(xr - 16, yc - 6, 3.2, fill=COLOUR["recursion"])


def pic_strips(svg, xr, yc):
    svg.rect(xr - 22, yc - 9, 18, 18, fill="#ffffff", stroke=MID, sw=0.8)
    for k in (1, 2):
        svg.rect(xr - 22, yc - 9 + k * 4.5, 18, 4.5, fill=COLOUR["CPU tiles"])


def pic_gpu(svg, xr, yc):
    for k in range(6):
        svg.rect(xr - 30 + (k % 3) * 10, yc - 8 + (k // 3) * 8.5, 9, 7.5, fill=COLOUR["GPU tiles"] if k in (1, 4) else "#d6d6d6")


def pic_gates(svg, xr, yc):
    a, b, c, o = (xr - 28, yc - 6), (xr - 28, yc + 6), (xr - 16, yc), (xr - 4, yc)
    for p, q in ((a, c), (b, c), (c, o)):
        svg.line(p[0], p[1], q[0], q[1], stroke=MID, sw=0.9, check=False)
    svg.circle(a[0], a[1], 1.6, fill=INK)
    svg.circle(b[0], b[1], 1.6, fill=INK)
    svg.circle(c[0], c[1], 3.2, fill=GATE["AND"])
    svg.circle(o[0], o[1], 2.6, fill=GATE["XOR"])


def strip(svg, y):
    items = [
        dict(n=3, title="The universe: a quadtree of tiles", picture=pic_tiles, at=(0, 0),
             text="The cells are cut into square **base tiles**, 8×8 cells here. Equal tiles get one ID, and equal squares of tiles are one **node** of a quadtree."),
        dict(title="A run: three engines race", picture=pic_race, at=(0, 1),
             text="The three engines below start from the same state, each on threads of its own. Nothing predicts which will be the fastest."),
        dict(title="The first to finish ends it", picture=pic_first, at=(0, 2),
             text="Its state is the result: every engine is **exact**, it computes the rule's own function and skips only what equal states imply. The others stop."),
        dict(n=3, title="Memo: the HashLife recursion", picture=pic_memo, at=(1, 0),
             text="The future of a node, once computed, is kept in the **memo**: a square seen before is looked up, not computed again."),
        dict(n=3, title="Plain cells on the CPU", picture=pic_strips, at=(1, 1),
             text="**Plain cells**: every cell computed, nothing kept. **Tiles** of 64×64 cells; only **strips** of 4 rows whose surroundings changed are stepped."),
        dict(n=4, title="Plain cells on the GPU", picture=pic_gpu, at=(1, 2),
             text="**Active tiles** of 64×48 cells advance 16 generations per **dispatch**, a launch on the GPU; a tile is skipped while its surroundings repeat."),
        dict(n=2, title="The rule as a circuit", picture=pic_gates, at=(1, 3), style="frame",
             text="Every engine applies the rule as logic **gates** compiled from its table; on bit-planes a gate advances 32 cells at once on the GPU, 256 on the CPU."),
    ]
    boxes, bottom = dd.cards(svg, svg.M, y, svg.CW, items, cols=4, row_gap=40)
    dd.connect(svg, boxes[0], boxes[1])
    # the race starts the three engines; the first of them to finish goes on to the result
    bx, by, bw, bh = boxes[1]
    gy = by + bh + 20
    cx = {k: boxes[k][0] + boxes[k][2] / 2 for k in (3, 4, 5)}
    svg.line(bx + bw / 2, by + bh + 2, bx + bw / 2, gy, stroke=GREY, sw=1.3, check=False)
    svg.line(cx[3], gy, cx[5], gy, stroke=GREY, sw=1.3, check=False)
    for k in (3, 4, 5):
        svg.arrow(cx[k], gy, cx[k], boxes[k][1] - 3)
    svg.text(bx + bw / 2 + 7, gy - 5, "starts all three from one state", size=10.5, fill=GREY)
    fx = boxes[2][0] + boxes[2][2] - 36
    svg.arrow(fx, boxes[5][1] - 3, fx, boxes[2][1] + boxes[2][3] + 3)
    svg.text(fx - 7, gy - 5, "the first to finish", size=10.5, fill=GREY, anchor="end")
    # the circuit serves every engine
    sx, sy, sw_, sh = boxes[6]
    svg.line(sx - 3, sy + sh / 2, boxes[5][0] + boxes[5][2] + 3, sy + sh / 2, stroke=GREY, sw=1.3, dash="4 3", arrow=True)
    # the key of the marks, in the free slot of the first row
    lx, ly, lw, _ = boxes[2]
    lx += lw + 22
    dd.status_legend(svg, lx, ly + 16, "How each part is known",
                     [("full", "ran in GHL as built, timed on one desktop computer or counted exactly"),
                      ("partial", "derived from the cells by an engine's own rule, then checked against that engine's counters")], width=lw)
    return bottom


# ---- 1. one pattern, run for longer and longer ------------------------------------------------------

def panel_race(svg, y, d, rows, big, head=True):
    """The race on `squares.rle` across run lengths. `head`: the numbered heading of a panel; without
    it the part starts at y (a figure of its own draws its title)."""
    lengths = sorted(g for g in rows if g != big)
    xs = lengths + [big]
    assert all(b == 4 * a for a, b in zip(xs, xs[1:])), "run lengths four times apart"
    if head:
        y = dd.section(svg, y, 5, "The race, and what it buys", f"`{d['pattern']}` from {generations(xs[0])} to {generations(big)} generations; "
                       f"every case against Golly", [("full", "timed")])
    x0, x1 = svg.M + 66, svg.W - svg.M - 136
    gap = 12
    s = (x1 - x0 + gap) / len(xs)
    tw = s - gap
    X = lambda g: x0 + tw / 2 + math.log(g / xs[0], 4) * s  # noqa: E731
    fw, fh = d["frame"]["w"], d["frame"]["h"]
    th = tw * fh / fw
    top = y + 4
    for g in lengths:
        tx = X(g) - tw / 2
        svg.rect(tx, top, tw, th, fill=GROUND)
        svg.image(tx, top, tw, th, raster(d["state"][g], fw, fh, d["palette"]))
        r = rows[g]
        svg.text(tx, top + th + 14, f"generation {dd.thousands(g)}", size=10.5, weight="bold", max_width=tw)
        svg.text(tx, top + th + 28, f"[[Golly]] {seconds(r['golly'])}", size=10.5, fill=GREY, max_width=tw)
        svg.text(tx, top + th + 42, f"race {seconds(r['race'])}: {fr.ratio(r['golly'] / r['race'])}", size=10.5, fill=COLOUR[r["race_win"]], max_width=tw)
    tx = X(big) - tw / 2
    svg.rect(tx, top, tw, th, fill="#ffffff", stroke=MID, sw=1, dash="3 2")
    yy = svg.para(tx + 7, top + 16, f"no state: the [[recursion]] runs out of memory at {generations(big)} generations, and no race returns", tw - 14, size=10.5)
    svg.text(tx, top + th + 14, f"generation {dd.thousands(big)}", size=10.5, weight="bold", max_width=tw)
    svg.text(tx, top + th + 28, f"[[Golly]] over {GOLLY_LIMIT_S} s", size=10.5, fill=GREY, max_width=tw)
    svg.text(tx, top + th + 42, f"[[GPU tiles]] alone {seconds(rows[big]['gpu'])}", size=10.5, fill=GREY, max_width=tw)
    # the chart
    pt = top + th + 58
    pb = pt + 250
    Y = dd.Log(0.002, 400, pb, pt)
    svg.rect(x0, pt, x1 - x0, pb - pt, fill=PLOT)
    dd.log_grid(svg, Y, x0, x1, vertical=False, minor="#cbcbcb")
    for g in xs:
        svg.line(X(g), pt, X(g), pb, stroke="#ffffff", sw=1, check=False)
        svg.text(X(g), pb + 15, generations(g), size=10, anchor="middle", fill=GREY)
    svg.text((x0 + x1) / 2, pb + 31, "generations run (log scale)", size=10.5, anchor="middle", fill=GREY)
    for e in Y.decades():
        svg.text(x0 - 7, Y(10.0 ** e) + 3.5, {-2: "10 ms", -1: "0.1 s", 0: "1 s", 1: "10 s", 2: "100 s"}.get(e, ""), size=10, anchor="end", fill=GREY)
    svg.text(x0 - 48, (pt + pb) / 2, "time of the run", size=10.5, anchor="middle", fill=GREY, rotate=-90)
    ends = {}
    for key, colour, name in (("golly", INK, "Golly"), ("recursion", COLOUR["recursion"], "recursion"), ("tiles", COLOUR["CPU tiles"], "CPU tiles"),
                              ("gpu", COLOUR["GPU tiles"], "GPU tiles")):
        pts = [(g, rows[g][key]) for g in xs if rows[g][key] is not None]
        svg.path("M" + " L".join(f"{X(g):.1f},{Y(t):.1f}" for g, t in pts), stroke=colour, sw=1.7, join="round")
        for g, t in pts:
            if key == "golly":
                svg.rect(X(g) - 3.2, Y(t) - 3.2, 6.4, 6.4, fill=colour)
            else:
                svg.circle(X(g), Y(t), 2.8, fill=colour)
        ends[name] = pts[-1]
    for g in lengths:
        r = rows[g]
        svg.circle(X(g) - 9, Y(r["cpu_race"]), 5.2, fill="#ffffff", stroke=COLOUR[r["cpu_win"]], sw=2)
        svg.circle(X(g) + 9, Y(r["race"]), 5.4, fill=COLOUR[r["race_win"]], stroke="#ffffff", sw=1)
    # 2^22: the recursion out of memory, Golly not done
    gx = X(big)
    rec = rows[lengths[-1]]["recursion"]
    svg.path(f"M{gx - 5:.1f},{Y(rec) - 5:.1f}L{gx + 5:.1f},{Y(rec) + 5:.1f}M{gx - 5:.1f},{Y(rec) + 5:.1f}L{gx + 5:.1f},{Y(rec) - 5:.1f}",
             stroke=COLOUR["recursion"], sw=2.2)
    svg.path(f"M{X(lengths[-1]):.1f},{Y(rec):.1f}L{gx - 7:.1f},{Y(rec):.1f}", stroke=COLOUR["recursion"], sw=1.2, dash="3 3")
    gl = Y(GOLLY_LIMIT_S)
    svg.path(f"M{X(lengths[-1]):.1f},{Y(rows[lengths[-1]]['golly']):.1f}L{gx:.1f},{gl:.1f}", stroke=INK, sw=1.2, dash="3 3")
    svg.line(gx, gl, gx, Y(GOLLY_LIMIT_S * 2.2), stroke=INK, sw=1.4, arrow=True, check=False)
    # the names at the right, with what happened at 2^22
    lab = [("Golly", f"[[Golly]]: over {GOLLY_LIMIT_S} s", gl), ("CPU tiles", "[[CPU tiles]]", Y(ends["CPU tiles"][1])),
           ("recursion", "[[recursion]]: out of memory", Y(rec)), ("GPU tiles", "[[GPU tiles]]", Y(ends["GPU tiles"][1]))]
    ly = dd.spread([v for _, _, v in lab], 14)
    for (name, text, py), yy2 in zip(lab, ly):
        svg.line(gx + 7, py, x1 + 8, yy2, stroke=MID if name == "Golly" else COLOUR[name], sw=0.7, check=False)
        svg.text(x1 + 11, yy2 + 3.6, text, size=10.5, max_width=svg.W - svg.M - x1 - 11)
    # the key, and what to see
    ky = pb + 50
    kx = x0
    svg.circle(kx + 5, ky - 4, 5, fill="#ffffff", stroke=INK, sw=2)
    kx += 14 + svg.text(kx + 14, ky, "the race on the CPU alone", size=10.5, fill=GREY) + 20
    svg.circle(kx + 5, ky - 4, 5.2, fill=INK)
    kx += 14 + svg.text(kx + 14, ky, "the race with the GPU in it; the colour of a race is the engine that finished first", size=10.5, fill=GREY) + 20
    g1 = lengths[-1]
    r1 = rows[g1]
    over = {g: rows[g]["race"] / rows[g]["gpu"] for g in lengths}
    assert all(rows[g]["race_win"] == "GPU tiles" for g in lengths)
    cross_at = next(g for g in lengths if rows[g]["tiles"] < rows[g]["recursion"])
    assert all(rows[g]["cpu_win"] == "recursion" for g in lengths if g >= cross_at)
    g_hi = max(over, key=over.get)
    text = (f"[[Golly]]'s time grows with the run, since the circuit computes new numbers and HashLife has little to look up: at {dd.thousands(g1)} generations it "
            f"needs {seconds(r1['golly'])}, the race {seconds(r1['race'])} ({fr.ratio(r1['golly'] / r1['race'])} as fast). [[GPU tiles]] finish first at every length; the "
            f"race takes {min(over.values()):.2f} to {max(over.values()):.2f} times as long as the GPU alone, the most at {dd.thousands(g_hi)} generations, where the "
            f"recursion first runs alone for a millisecond. From {dd.thousands(cross_at)} generations on, [[CPU tiles]] alone beat the [[recursion]] alone, yet the race "
            f"on the CPU ends with the recursion: where most of a universe's 16×16 blocks occurred in the generations before, the tiles first wait for an eighth of "
            f"their estimated time and then run beside the recursion on a core fewer. At {generations(big)} generations the recursion exhausts the memory and aborts "
            f"the process; [[GPU tiles]] alone take {seconds(rows[big]['gpu'])} and [[CPU tiles]] alone {seconds(rows[big]['tiles'])}.")
    return svg.para(svg.M, ky + 22, text, svg.CW, size=11)


# ---- 2. the rule as a circuit ---------------------------------------------------------------------

# ---- 3. the CPU's engines at one moment ---------------------------------------------------------------

# ---- 4. the GPU's active tiles in one epoch -------------------------------------------------------------

# ---- 5. what it buys, and what the GPU costs ---------------------------------------------------------

def panel_results(svg, y):
    cases = fr.suite_cases()
    coll = fr.collection_rows()
    top = y + 6
    # left: on the GPU a small universe is bound by latency
    lat, series = fr.gpubench()
    lw = 400.0
    svg.text(svg.M, top + 10, "On the GPU, latency bounds small universes", size=12, weight="bold")
    pl, pr = svg.M + 46, svg.M + lw
    pt, pb = top + 24, top + 24 + 210
    X = dd.Log(40, 12000, pl, pr)
    Y = dd.Log(0.3, 400, pb, pt)
    svg.rect(pl, pt, pr - pl, pb - pt, fill=PLOT)
    dd.log_grid(svg, X, pt, pb, minor="#cbcbcb")
    dd.log_grid(svg, Y, pl, pr, vertical=False, minor="#cbcbcb")
    svg.line(pl, Y(lat["dispatch"]), pr, Y(lat["dispatch"]), stroke=INK, sw=0.9, dash="5 3", check=False)
    svg.text(pr - 4, Y(lat["dispatch"]) + 13, f"one chained dispatch: {lat['dispatch']:.2f} µs", size=10, anchor="end", fill=GREY, halo=PLOT)
    for key, colour in (("plain", MID), ("tiles", COLOUR["GPU tiles"])):
        pts = [(s_, us) for s_, us, _ in series["Hutton32"][key]]
        svg.path("M" + " L".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts), stroke=colour, sw=1.7, join="round")
        for a, b in pts:
            svg.circle(X(a), Y(b), 2.8, fill=colour)
    p0 = series["Hutton32"]["plain"]
    svg.text(X(p0[0][0]) + 6, Y(max(us for s_, us, _ in p0[:3])) - 10, "plain kernel: one generation per dispatch", size=10, fill=MID, halo=PLOT)
    t0 = series["Hutton32"]["tiles"]
    svg.text(X(t0[0][0]) + 6, Y(t0[0][1]) + 16, f"active tiles: {series['Hutton32']['tile'][2]} generations per dispatch", size=10, fill=COLOUR["GPU tiles"], halo=PLOT)
    for s_ in [s_ for s_, _, _ in p0]:
        svg.text(X(s_), pb + 14, f"{dd.short(s_)}^{{2}}" if s_ >= 1000 else f"{s_}^{{2}}", size=9.5, anchor="middle", fill=GREY)
    svg.text((pl + pr) / 2, pb + 29, "cells of a random soup, [[Hutton32]]", size=10.5, anchor="middle", fill=GREY)
    for e in Y.decades():
        svg.text(pl - 6, Y(10.0 ** e) + 3.5, {0: "1 µs", 1: "10 µs", 2: "100 µs"}.get(e, dd.pow10(e)), size=10, anchor="end", fill=GREY)
    yl = svg.para(svg.M, pb + 48, f"Time per generation. A dispatch costs {lat['dispatch']:.1f} µs whatever it holds, a submission {lat['submit']:.0f} µs and a "
                  f"read-back {lat['readback']:.0f} µs, so the active tiles advance {series['Hutton32']['tile'][2]} generations per dispatch and the host computes the "
                  f"light cone instead of asking the GPU.", lw, size=10.5)
    # right: every case against Golly
    rx = svg.M + lw + 40
    rw = svg.W - svg.M - rx
    svg.text(rx, top + 10, "Every case against Golly 5.1 at its best", size=12, weight="bold")
    P = dd.Log(0.25, 10000, rx + 8, rx + rw - 8)
    rows = [(f"the suite, the CPU alone", [(c["cpu"], COLOUR[c["cpu_engine"]]) for c in cases], "ring"),
            (f"the suite, the GPU in the race", [(c["gpu"], COLOUR[c["gpu_engine"]]) for c in cases], "dot"),
            (f"the patterns that come with [[Golly]], the CPU alone", [(c["x"], COLOUR[c["engine"]]) for c in coll], "dot")]
    yy = top + 24
    for label, pts, kind in rows:
        svg.text(rx, yy + 10, label, size=10.5, fill=GREY)
        band = yy + 17
        hgt = 50 if len(pts) < 100 else 104
        assert all(P.lo <= v <= P.hi for v, _ in pts), "a case outside the axis"
        svg.rect(rx, band, rw, hgt, fill=PLOT)
        dd.log_grid(svg, P, band, band + hgt, minor="#d0d0d0")
        svg.line(P(1), band, P(1), band + hgt, stroke=INK, sw=1.1, check=False)
        pts = sorted(pts)
        dd.swarm(svg, [v for v, _ in pts], P, band + hgt / 2, r=1.9 if len(pts) > 100 else 2.8, colours=[c_ for _, c_ in pts])
        med = statistics.median(v for v, _ in pts)
        wins = sum(v > 1 for v, _ in pts)
        svg.line(P(med), band - 2, P(med), band + hgt + 2, stroke=INK, sw=1.6, check=False)
        svg.text(rx + rw, yy + 10, f"faster on {wins} of {len(pts)}, median {dd.times(med)}", size=10.5, anchor="end")
        yy = band + hgt + 6
    for e in P.decades():
        svg.text(P(10.0 ** e), yy + 8, dd.pow10(e) + "×", size=10, anchor="middle", fill=GREY)
    best = max(cases, key=lambda c: c["gpu"])
    times = {}
    for line in open(os.path.join(LOGS, "golly-suite-times.tsv"), encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        times[(f[0], int(f[1]))] = f
    bb = times[(best["pattern"], best["gens"])][6]
    bwid, bhgt = map(int, bb.split("x"))
    yr = svg.para(rx, yy + 26, f"[[Golly]]'s time / GHL's, one dot per case, coloured by the engine that finished first ([[recursion]], [[CPU tiles]], [[events]], "
                  f"[[GPU tiles]]); a bar marks the median, the line 1×. The best case, {fr.ratio(best['gpu'])}: `{os.path.basename(best['pattern'])}`, "
                  f"{dd.num(bwid * bhgt / 1e6, 2)} million cells, dense, never repeating. All {len(cases)} cases of the suite end in [[Golly]]'s state.", rw, size=10.5)
    return max(yl, yr)


# ---- the light cone (panel 3, under the picture) -------------------------------------------------------

def light_beam(svg, x, y, w, h, name):
    """The light cone on a seed of a few cells that grows as a soup does: space and time at one scale
    (columns across, generations down; tall, since its debris spreads far below one cell a generation), the
    tiles of each of the GPU's dispatches behind it, and beside it the reach of one cell, the key and what
    to see. The plot is `h` tall; colours and scale are the author's (`CONE_STYLE`)."""
    import array
    c = json.load(open(os.path.join(DATA, f"beam_{name}.json"), encoding="utf-8"))
    counts = array.array("H")
    counts.frombytes(open(os.path.join(DATA, c["counts"]), "rb").read())
    all_cols = c["x"][1] - c["x"][0]
    gens, epoch, k, tw = c["gens"], c["epoch"], c["k"], c["tile_w"]
    assert sys.byteorder == "little" and len(counts) == all_cols * (gens + 1)
    st = CONE_STYLE
    bg = st["background"]
    levels = 64
    ramp = dd.ramp(st["gradient"], levels)
    top_n = st["clamp"]

    def lv(n):
        """The square-root scale of the author's choice: 1 live cell the lightest, `clamp` and more the darkest."""
        assert st["scale"] == "sqrt"
        m = min(n, top_n)
        return min(levels - 1, int(round((levels - 1) * (math.sqrt(m) - 1) / (math.sqrt(top_n) - 1))))

    # the columns shown: every tile a dispatch covers, and a little more
    ox = c["origin"][0]
    xa = max(c["x"][0], min(ox + r[0] * tw for ep in c["epochs"] for r in ep["rects"]) - 24)
    xb = min(c["x"][1], max(ox + r[2] * tw for ep in c["epochs"] for r in ep["rects"]) + 24)
    cols = xb - xa
    lo0, hi0 = c["boxes"][0]
    lo1, hi1 = c["boxes"][-1]
    assert xa <= min(b[0] for b in c["boxes"]) and max(b[1] for b in c["boxes"]) <= xb, "every live cell is in the columns shown"
    # how fast the cells spread: the farther side, over the whole run
    speed = max(lo0 - lo1, hi1 - hi0) / gens
    assert speed <= 0.32, f"the seed spreads at {speed:.2f} cells per generation"

    svg.text(x, y + 10, "The light cone", size=12.5, weight="bold")
    left, pt = x + 34, y + 22
    # as tall as there is room, and no wider than half the column: the text beside it needs the rest
    ph = min(h - 22 - 4, 0.5 * w * gens / cols)
    pw = cols * ph / gens
    sx, sy = pw / cols, ph / gens
    X = lambda v: left + (v - xa) * sx  # noqa: E731
    Y = lambda t: pt + t * sy  # noqa: E731
    clip = lambda v: min(max(v, xa), xb)  # noqa: E731
    svg.rect(left, pt, pw, ph, fill=bg, picture=True)
    for e, ep in enumerate(c["epochs"]):
        for j, r in enumerate(ep["rects"]):
            a, b = clip(ox + r[0] * tw), clip(ox + r[2] * tw)
            svg.rect(X(a), Y(e * epoch + j * k), X(b) - X(a), k * sy, fill=st["bands"], stroke=st["band_edges"], sw=0.35)
    off = xa - c["x"][0]
    img = []
    for t in range(gens):
        row = counts[t * all_cols + off:t * all_cols + off + cols]
        img.append(bytes(0 if v == 0 else 1 + lv(v) for v in row))
    svg.image(left, pt, pw, ph, png_clear(img, [(0, 0, 0)] + ramp, scale=1))
    for e, ep in enumerate(c["epochs"]):
        t0 = e * epoch
        for side, sgn in ((ep["live"][0], -1), (ep["live"][2], 1)):
            xe = clip(side + sgn * epoch)
            svg.line(X(side), Y(t0), X(xe), Y(t0 + abs(xe - side)), stroke=st["cone"], sw=1.1, check=False)
        if e:
            svg.line(left, Y(t0), left + pw, Y(t0), stroke=st["epoch_lines"], sw=0.7, dash="3 2", check=False)
    for t in range(0, gens + 1, 2 * epoch):
        svg.text(left - 5, Y(t) + 3.5, dd.thousands(t), size=10, anchor="end", fill=GREY)
    svg.text(x + 7, pt + ph / 2, "generation", size=10, anchor="middle", fill=GREY, rotate=-90)

    # beside it: what is shown, the reach of one cell, the key, what to see
    rx = left + pw + 24
    rw = x + w - rx
    seed_cells = sum(r.count("o") for r in c["seed_rows"])
    known = {"B3/S23": ("Life", "grows as a soup does"), "B3/S012345678": ("Life without death", "where cells are born as in [[Life]] and never die, grows without end")}
    rule, how = known.get(c["rule"], (c["rule"], "grows"))
    ry = svg.para(rx, pt + 9, f"How the host knows which tiles each dispatch on the GPU must step, without asking. {c['seed'][0].upper() + c['seed'][1:]}, "
                  f"{seed_cells} cells, under [[{rule}]]" + (f" (`{c['rule']}`), " if rule != "Life" else ", ") + f"{how}: its columns across, {dd.thousands(gens)} "
                  f"generations down, both at one scale.", rw, size=10.5) + 4
    cs = 5.0
    rows = c["seed_rows"]
    for j, r in enumerate(rows):
        for i, ch in enumerate(r):
            svg.rect(rx + i * cs, ry + j * cs, cs, cs, fill=st["gradient"][0] if ch == "o" else bg, stroke="#4a4a4a", sw=0.3)
    sb = svg.para(rx + len(rows[0]) * cs + 8, ry + 9, f"the seed. After {dd.thousands(gens)} generations its cells span {dd.thousands(hi1 - lo1)} columns: "
             f"they spread at {speed:.2f} of a cell per generation" + (", gliders at a quarter." if rule == "Life" else ", a third of what the cone allows."),
             rw - len(rows[0]) * cs - 8, size=10)
    ry = max(ry + len(rows) * cs + 4, sb) + 12
    ry = svg.para(rx, ry, "One cell reaches one more neighbour per generation, whatever the rule: the light cone.", rw, size=10.5, weight="bold") + 2
    cs2, n = 3.5, 9
    gx = rx
    for g in (1, 2, 4):
        for j in range(n):
            for i in range(n):
                dist = max(abs(i - n // 2), abs(j - n // 2))
                fill = st["gradient"][0] if dist == 0 else (st["cone"] if dist <= g else bg)
                svg.rect(gx + i * cs2, ry + j * cs2, cs2, cs2, fill=fill, stroke="#3a3a3a", sw=0.3)
        lab = f"after {g}"
        svg.text(gx + n * cs2 + 6, ry + n * cs2 / 2 + 4, lab, size=10, fill=GREY)
        gx += n * cs2 + 12 + dd.text_width(lab, 10) + 14
    ky = ry + n * cs2 + 20

    def swatch(draw, label):
        nonlocal ky
        svg.rect(rx, ky - 9, 22, 11, fill=bg)
        draw(rx)
        ky = svg.para(rx + 28, ky, label, rw - 28, size=10) + 3

    swatch(lambda xx: svg.rect(xx + 3, ky - 7, 16, 7, fill=st["bands"], stroke=st["band_edges"], sw=0.6), f"a band: the tiles one dispatch steps")
    swatch(lambda xx: svg.line(xx + 3, ky - 1, xx + 19, ky - 8, stroke=st["cone"], sw=1.3, check=False), "the cone from an epoch's box")
    swatch(lambda xx: svg.line(xx + 2, ky - 3.5, xx + 20, ky - 3.5, stroke=st["epoch_lines"], sw=0.9, dash="3 2", check=False), "an epoch ends: 32 bytes read back")
    ky += 4
    lab = "live cells in a column:"
    svg.text(rx, ky, lab, size=10, fill=GREY)
    bx = rx + dd.text_width(lab, 10) + 8
    bwid = min(rx + rw - bx - 14, 170)
    svg.image(bx, ky - 9, bwid, 10, dd.png_indexed([bytes(range(levels))], ramp, scale=4))
    for v in (1, 5, 20, top_n):
        xx = bx + bwid * lv(v) / (levels - 1)
        svg.line(xx, ky + 1, xx, ky + 4, stroke=MID, sw=0.8, check=False)
        svg.text(xx, ky + 14, f"{v}+" if v == top_n else str(v), size=9.5, anchor="middle", fill=GREY)
    yb = svg.para(rx, ky + 32, f"A band holds the tiles within {k} cells per dispatch of the cells' box: all that a dispatch can change. The host draws an epoch's "
                  f"{epoch // k} bands in advance and reads nothing back until the epoch ends; then the cone starts again from the new box, so the bands follow "
                  f"the cells however slowly they spread.", rw, size=10.5)
    yb = svg.para(rx, yb + 2, f"Checked: after {len(c['epochs'])} epochs the GPU's cells equal the host's, and each epoch's last band is the engine's own rectangle.",
                  rw, size=10, fill=MID)
    return max(yb, pt + ph + 4)


def golly_steps(path):
    """{generation: seconds} from `bgolly -b -q`: a timestamp after each step, the generation written
    with thousands separators."""
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.fullmatch(r"([0-9.]+(?:e[+-]?[0-9]+)?) ([0-9,]+)", line.strip())
        if m:
            out[int(m.group(2).replace(",", ""))] = float(m.group(1))
    return out


def against_now():
    """Panel 5's comparison with Golly, its twelve rows measured with GHL as it races now. The suite's
    cases come from its logs (`fr.suite_cases`); the rows the suite does not hold from
    `ghl-vs-golly-panel5.tsv` (`ghl/tests/fixtures/vs_golly_panel5.tsv`: the ROM run for one period and
    for two, the two sparse universes of 48 x 48 copies), `golly-soup-hashlife.txt`
    (`ghl/tests/fixtures/golly_soup_hashlife.py`: Golly's HashLife alone on the suite's soup) and
    `golly-rom-periods*.txt` (`bgolly -b`: Golly's time after each step of one run over two periods of the ROM).
    The ROM's second period: Golly's from those timestamps, GHL's as the run of two periods less the
    run of one."""
    gl = gd.ghl_logs
    cases = fr.suite_cases()
    by = {(os.path.basename(c["pattern"]) if not c["pattern"].startswith("soup:") else c["pattern"], c["gens"]): c for c in cases}
    case = lambda name, gens: by[(name, gens)]  # noqa: E731
    bbox, final = {}, {}
    for line in open(os.path.join(LOGS, "golly-suite-times.tsv"), encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        bbox[(os.path.basename(f[0]), int(f[1]))] = f[6]
        final[(os.path.basename(f[0]), int(f[1]))] = f[5:8]
    extra = {}
    for r in fr.tsv("ghl-vs-golly-panel5.tsv"):
        assert r["state"] == "same,same", f"{r['pattern']}: a final state differs from Golly's"
        extra[(os.path.basename(r["pattern"]), int(r["generations"]))] = r

    def over(r):
        """Golly's time over GHL's, on the CPU alone and with the GPU in the race."""
        return {"cpu": float(r["golly_s"]) / float(r["ghl_auto_s"]), "gpu": float(r["golly_s"]) / float(r["ghl_gpu_s"])}

    # the ROM: one period, and the second alone
    period = 1056
    one, two = extra[(gl.ROM, period)], extra[(gl.ROM, 2 * period)]
    w, h = map(int, bbox[(gl.ROM, 2 * period)].split("x"))
    s32 = golly_steps(os.path.join(LOGS, "golly-rom-periods.txt"))
    s64 = golly_steps(os.path.join(LOGS, "golly-rom-periods-64.txt"))
    golly2 = s32[2 * period] - s32[period]
    # at steps of 2^6 even the second period's last 1,024 generations take longer: 2^5 is Golly's best
    assert s64[2 * period] - s64[period + 32] >= golly2, "Golly's second period is faster at steps of 2^6"
    rom2 = {k: golly2 / (float(two[f"ghl_{c}_s"]) - float(one[f"ghl_{c}_s"])) for k, c in (("cpu", "auto"), ("gpu", "gpu"))}
    # the soup, against Golly's HashLife: the suite's GHL runs, Golly's HashLife ending where its QuickLife does
    soup = case("soup:2048:1", 4096)
    assert soup["config"].startswith("QuickLife"), soup["config"]
    f = next(l for l in open(os.path.join(LOGS, "golly-soup-hashlife.txt"), encoding="utf-8") if l.startswith("soup:2048:1\t")).rstrip("\n").split("\t")
    assert f[4].startswith("HashLife") and f[5:8] == final[("soup:2048:1", 4096)], "HashLife's final state is QuickLife's"
    soup_hl = {k: float(f[3]) / (soup["golly"] / soup[k]) for k in ("cpu", "gpu")}
    # the sparse universes: copies and cells as the first design's logs report the files it exported
    old = gl.Logs(until=gd.FIRST_DESIGN_LOGS)

    def sparse(log, pattern, file):
        assert old.find(log, r"^pattern (.+?) rule \S+: tile ")[0] == pattern
        assert os.path.basename(old.find(log, r"^exported (\S+) ")[0]) == file
        nx, ny, cells = old.find(log, rf"universe: (\d+)x(\d+) copies .* cells \({gl.NUM}\)")
        return int(nx) * int(ny), cells, over(extra[(file, 16384)])

    sc_n, sc_cells, sc = sparse("sparse.txt", gl.COUNTER, "sparse100k.mc")
    su_n, su_cells, su = sparse("life-sparse.txt", gl.ULC, "sparse_ulc.mc")

    def power(v):
        """6.0e10 as 6·10^{10}, 1.0e10 as 10^{10}."""
        e = int(f"{v:.0e}".split("e")[1])
        m = round(v / 10 ** e)
        return f"10^{{{e}}}" if m == 1 else f"{m}·10^{{{e}}}"

    def pts(c):
        # the CPU's mark first, so that the GPU's dot is drawn over it where the two meet
        return [("cpu", c["cpu"]), ("gpu", c["gpu"])]
    idle = [c for c in cases if c["gens"] == 1 << 24 and c["rule"] in ("Hutton32", "Hutton32b") and os.path.basename(c["pattern"]) not in (gl.CHAOTIC, gl.COUNTER)]
    eventful = [c for c in cases if c["rule"] == "B3/S23" and c["gens"] >= 1 << 20 and not c["pattern"].startswith("soup:") and os.path.basename(c["pattern"]) != gl.ULC]
    assert len(idle) == 7 and len(eventful) == 9, (len(idle), len(eventful))
    rows = [
        dict(group=gl.H32, name=f"`{gl.ROM}`, first period", note=f"{w * h / 1e6:.1f} M cells, dense, all new; {dd.thousands(period)} generations", points=pts(over(one))),
        dict(group=gl.H32, name=f"`{gl.ROM}`, once learned", note="the second period; Golly's memo holds the first", points=pts(rom2)),
        dict(group=gl.H32, name=f"`{gl.SQUARES}`", note="65,536 generations", points=pts(case(gl.SQUARES, 65536))),
        dict(group=gl.H32, name=f"`{gl.CHAOTIC}`", note="16,384 and 2^{24} generations", points=[("cpu", case(gl.CHAOTIC, 1 << 24)["cpu"]), ("gpu", case(gl.CHAOTIC, 16384)["gpu"])]),
        dict(group=gl.H32, name=f"`{gl.COUNTER}`", note="2^{20} and 2^{24} generations", points=[("cpu", case(gl.COUNTER, 1 << 24)["cpu"]), ("gpu", case(gl.COUNTER, 1 << 20)["gpu"])]),
        dict(group=gl.H32, name=f"{sc_n:,} × `{gl.COUNTER}`", note=f"sparse, {power(sc_cells)} cells; 16,384 generations", points=pts(sc)),
        dict(group=gl.H32, name=f"{gl.WORDS[len(idle)]} idle circuits", note="2^{24} generations", range=("cpu", min(c["cpu"] for c in idle), max(c["cpu"] for c in idle))),
        dict(group=gl.LIFE, name="random soup, against QuickLife", note="2,048 × 2,048 cells, dense, chaotic", points=pts(soup)),
        dict(group=gl.LIFE, name="random soup, against HashLife", note="the same run", points=pts(soup_hl)),
        dict(group=gl.LIFE, name=f"`{gl.ULC}`", note="4,096 and 2^{24} generations", points=[("cpu", case(gl.ULC, 1 << 24)["cpu"]), ("gpu", case(gl.ULC, 4096)["gpu"])]),
        dict(group=gl.LIFE, name=f"{su_n:,} × `{gl.ULC}`", note=f"sparse, {power(su_cells)} cells; 16,384 generations", points=pts(su)),
        dict(group=gl.LIFE, name=f"{gl.WORDS[len(eventful)]} eventful patterns", note="2^{20} or 2^{24} generations", range=("cpu", min(c["cpu"] for c in eventful), max(c["cpu"] for c in eventful))),
    ]
    vals = [v for r in rows for v in ([p[1] for p in r["points"]] if "points" in r else list(r["range"][1:]))]
    # room for a label left of the slowest mark and right of the fastest
    lo, hi = math.log10(min(vals)) - 0.75, math.log10(max(vals)) + 0.7
    return dict(rows=rows, same=True, lo=lo, hi=hi, faster="GHL faster",
                title="Against Golly 5.1 at its best: GHL's speed over Golly's",
                kinds=(("gpu", "GHL with the GPU in the race"), ("cpu", "GHL on the CPU alone")),
                note="Each case run by both programs to the same generation; every final state equals Golly's. Golly runs in its "
                     "fastest configuration of algorithm and step size; on the soup's second row, HashLife.")


def build():
    d = load()
    svg = Svg(1200, margin=20)
    # the first design's arrows keep their names
    svg._markers.update({gd.INK: "ah-ink", gd.GREY: "ah-grey", gd.BLUE: "ah-blue"})
    y = dd.title(svg, "GHL", "HashLife and plain cells race, the rule as a circuit of logic gates",
                 note="Every picture and number is drawn from GHL and its logs.",
                 intro="How a universe advances, and the words used below; the number on a step is the panel that shows it. Every part ran in GHL as built.")
    y = strip(svg, y + 4) + 18
    # panels 1 and 2: the first design's overview, by its own code, unchanged
    D = json.load(open(gd.DATA, encoding="utf-8"))
    logs = gd.ghl_logs.collect()
    old = gd.Svg()
    y = gd.section(old, y, 1, "Six universes, two rules", "real patterns, named by their files; colour is the cell state")
    y = gd.panel_universes(old, y, D)
    y = gd.section(old, y + 10, 2, "Below the floor: the rule as a circuit", "[[Hutton32b]], 32 states, as a network of two-input gates",
                   built=[("gpu", "built and measured on the GPU")])
    y, net, cells32 = gd.panel_circuit(old, y, D, logs)
    y = gd.panel_life(old, y + 4, D, logs)
    # panel 3: the first design's, by its own code, from the data the library writes now
    # (`ghl/examples/overview.rs`; equal to the harness's key by key, `compare_overview.py`)
    lib = json.load(open(os.path.join(ROOT, "research", "out", "overview_ghl.json"), encoding="utf-8"))
    for key in ("palette", "patterns", "sweep", "table"):
        assert lib[key] == D[key], f"the library's {key} differs from the first design's"
    y = gd.section(old, y + 10, 3, "Above the floor: a quadtree of tiles, IDs and a memo", "a node is four IDs; its result is found by its ID",
                   built=[("cpu", "from a run of the host's recursion")])
    cols = {}
    # the picture's tiles and the columns beside it: the quadtree, the memo and the floor of the host's recursion,
    # from a run of the engine (`figdata.rs`); the frame and the cells are the first design's
    qt = json.load(open(os.path.join(DATA, "quadtree.json"), encoding="utf-8"))
    assert qt["generation"] == lib["sweep"]["generation"]
    y = gd.panel_tiles(old, y, lib, net, cells32, out=cols, quadtree=qt)
    # under the memo table: the first design's atlas of missed windows (its panel 4), unchanged
    # under the tables: the floor of the host's recursion, on the windows the step shown missed
    atlas_bottom, atlas_w = gd.floor_windows(old, cols["right_x"], cols["right"] + 16, qt, lib["palette"])
    assert cols["right_x"] + atlas_w <= gd.W - gd.M, "the atlas fits the right column"
    svg.o.extend(old.o)
    # under the picture: the light cone, on the seed the author picked (the r-pentomino under Life without death)
    cone_bottom = light_beam(svg, gd.M, cols["left"] + 18, cols["right_x"] - 26 - gd.M, atlas_bottom - cols["left"] - 18, "lwod")
    y = max(y, atlas_bottom + 2, cone_bottom + 2)
    y = gt.panel(svg, y + 26)
    # panel 5: the first design's, by its own code; its rates from the newest logs (the same targets
    # measured again), its comparison with Golly the same twelve cases timed again with GHL as it races now
    old5 = gd.Svg()
    y = gd.section(old5, y + 10, 5, "Why a floor, and what it buys", None, built=[("gpu", "rates and ratios measured"), ("model", "the floor: model")])
    y = gd.panel_why(old5, y, D, logs, against=against_now())
    svg.o.extend(old5.o)
    svg.save(OUT, y + 6, title="GHL at a glance: three exact engines race from one state; squares.rle through every engine")


def build_race():
    """The paper's figure of the race (its section on the race): `squares.rle` run by each engine alone and
    by the race across run lengths, then every case against Golly and what one GPU dispatch costs."""
    d = load()
    rows, big = sweep()
    lengths = sorted(g for g in rows if g != big)
    cases = fr.suite_cases()
    ratios = [rows[g]["golly"] / rows[g]["race"] for g in lengths]
    wins = sum(c["gpu"] > 1 for c in cases)
    svg = Svg(1200, margin=20)
    y = 30
    svg.text(svg.M, y, f"The race keeps the fastest engine: {fr.ratio(min(ratios))} to {fr.ratio(max(ratios))} as fast as [[Golly]] on `{d['pattern']}`, "
             f"faster on {wins} of {len(cases)} cases", size=16, weight="bold")
    y = svg.para(svg.M, y + 21, f"Above: `{d['pattern']}`, a [[{d['rule']}]] circuit that computes the squares of the integers and shows them, run for "
                 f"{generations(lengths[0])} to {generations(big)} generations by each engine alone and by the race, on the CPU alone and with the GPU in it. "
                 f"Below: what one dispatch costs on the GPU, and every case of the evaluation against [[Golly]] 5.1 at its best. Every number is read from the "
                 f"logs, and every final state equals [[Golly]]'s.", svg.CW, size=11.5) + 8
    y = panel_race(svg, y, d, rows, big, head=False) + 10
    y = panel_results(svg, y)
    svg.save(RACE_OUT, y + 12, title="The race on squares.rle across run lengths, and every case against Golly 5.1 at its best")


if __name__ == "__main__":
    build()
    build_race()
