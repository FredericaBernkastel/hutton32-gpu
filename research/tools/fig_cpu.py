"""The paper's figure on plain cells on the CPU, drawn from the engines' own reports; no number is
typed in.

    fig_cpu_cells.svg    a random soup of Life on the CPU's tiles at three moments, with the strips
                         stepped in each, and the last tile in view that is still stepped, enlarged;
                         the strips stepped in every generation of the run, beside those of
                         squares.rle; a glider far from the soup; a turmite on the event engine

    cargo run --release -p ghl --example figparts      (writes research/out/figparts/)
    python research/tools/fig_cpu.py                   (writes research/figures/)

Source: research/out/figparts/ (ghl/examples/figparts.rs). Nothing here is timed: every number is a
count that the engines report, the same on every run.
"""
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ddfig as dd  # noqa: E402
from ddfig import BLUE, GREEN, GREY, INK, ORANGE, SKY, Svg  # noqa: E402

DATA = os.path.join(HERE, "..", "out", "figparts")
OUT = os.path.join(HERE, "..", "figures")

# the paper's colours: rules of many states blue, Life-like rules green; the CPU's tiles orange,
# the events sky blue (tools/fig_results.py)
dd.entities({"Life": GREEN, "Hutton32": BLUE, "CPU tiles": ORANGE, "events": SKY})
SHOWN = (4, 1024, 4096)                    # the moments of the soup that are drawn
ZOOM_AT = 4096                             # the moment whose last stepped tile is enlarged
CROP = 1                                   # tiles of the exported frame left out on every side
STEPPED, LIVE, BORN, DIED = (112, 72, 0), (232, 232, 232), (240, 228, 66), (226, 74, 51)
BG = "#f6f6f6"


def read(name):
    return open(os.path.join(DATA, name), "rb").read()


def series(name, width):
    b = read(name)
    v = struct.unpack(f"<{len(b) // 4}I", b)
    return [v[k::width] for k in range(width)]


def bits(mask):
    return [r for r in range(16) if mask >> r & 1]


def hexc(c):
    return "#%02x%02x%02x" % tuple(c)


def check_snapshot(snap, fw, fh):
    """What the engine reports about a moment, against the cells themselves: the strips it calls
    changed are those holding a cell that differs from two generations before, every one of them
    was stepped, and a tile it did not step did not change. Returns (cells, cells before, marks)."""
    now, before = read(snap["cells"]), read(snap["before"])
    assert len(now) == fw * fh == len(before)
    marks = {(tx, ty): (need, mask) for tx, ty, need, mask in snap["tiles"]}
    for ty in range(fh // 64):
        for tx in range(fw // 64):
            differ = 0
            for r in range(16):
                for y in range(ty * 64 + 4 * r, ty * 64 + 4 * r + 4):
                    a = y * fw + tx * 64
                    if now[a:a + 64] != before[a:a + 64]:
                        differ |= 1 << r
            need, mask = marks.get((tx, ty), (0, 0))
            assert differ == mask, f"generation {snap['g']}, tile {tx},{ty}: strips that differ {differ:#x}, reported {mask:#x}"
            assert mask & ~need == 0, "a strip that changed was stepped"
    return now, before, marks


def binned(values, bins=320):
    """A series over generations 1..n as (generation, min, mean, max) per bin of a log axis."""
    n = len(values)
    out, a = [], 0
    for k in range(1, bins + 1):
        b = min(max(a + 1, int(round(n ** (k / bins)))), n)
        if b > a:
            part = values[a:b]
            out.append(((a + 1 + b) / 2, min(part), sum(part) / len(part), max(part)))
            a = b
    return out


def tile_rows(now, before, need):
    """One tile as colour indices: 0 empty, 1 live as two generations ago, 2 empty in a stepped
    strip, 3 live and new, 4 empty where a cell lived two generations ago."""
    rows = []
    for yy in range(64):
        row = bytearray(64)
        for xx in range(64):
            a, b = now[yy * 64 + xx], before[yy * 64 + xx]
            row[xx] = (3 if a != b else 1) if a else 4 if b else 2 if need >> (yy // 4) & 1 else 0
        rows.append(bytes(row))
    return rows


def number(svg, x, y, n):
    """A numbered mark on a dark picture."""
    svg.circle(x, y, 8, fill="#ffffff", stroke="#000000", sw=1)
    svg.text(x, y + 3.6, str(n), size=10.5, weight="bold", anchor="middle", halo="#ffffff", check=False)


def build():
    D = json.load(open(os.path.join(DATA, "figparts.json"), encoding="utf-8"))
    T, E = D["tiles"], D["events"]
    S, Q = T["soup"], T["squares"]
    fx, fy, fw, fh = S["frame"]
    snaps = {s["g"]: s for s in S["snaps"]}
    held, tiles_stepped, strips, changed = series(S["series"], 4)
    _, _, q_strips, _ = series(Q["series"], 4)
    gens = S["gens"]
    assert len(strips) == gens == len(q_strips)
    assert sum(strips) == S["strip_gens"] and sum(tiles_stepped) == S["tile_gens"]
    checked_tiles, shots = 0, {}
    for g in SHOWN + (gens,):
        shots[g] = check_snapshot(snaps[g], fw, fh)
        checked_tiles += (fw // 64) * (fh // 64)
        assert snaps[g]["strips"] == strips[g - 1]
    qs = Q["snaps"][0]
    check_snapshot(qs, Q["frame"][2], Q["frame"][3])
    checked_tiles += (Q["frame"][2] // 64) * (Q["frame"][3] // 64)
    last = snaps[gens]
    vt = fw // 64 - 2 * CROP                 # the view: this many tiles a side
    vc = vt * 64

    svg = Svg(1200, margin=24)
    M = svg.M
    svg.text(M, 36, "On the CPU, plain cells are stepped only where something changed", size=16, weight="bold")
    svg.text(M, 55, f"A random soup of [[Life]], {S['side']} × {S['side']} cells (the suite's `{S['name']}`), on the [[CPU tiles]] for {dd.thousands(gens)} generations. Orange: the strips of cells that the engine stepped to reach the generation shown.", size=11.5, fill=GREY)

    # -- the soup at three moments, and the last tile in view that is still stepped --
    top, side, gap = 74, 270, 24
    px = side / vc
    xs = [M + k * (side + gap) for k in range(4)]
    for k, g in enumerate(SHOWN):
        now, _, marks = shots[g]
        rows = [bytearray(1 if c else 0 for c in now[(y + 64 * CROP) * fw + 64 * CROP:(y + 64 * CROP) * fw + 64 * CROP + vc]) for y in range(vc)]
        in_view = 0
        for (tx, ty), (need, _) in marks.items():
            if not (CROP <= tx < CROP + vt and CROP <= ty < CROP + vt):
                continue
            in_view += 1
            for r in bits(need):
                for y in range((ty - CROP) * 64 + 4 * r, (ty - CROP) * 64 + 4 * r + 4):
                    row = rows[y]
                    for x in range((tx - CROP) * 64, (tx - CROP) * 64 + 64):
                        if not row[x]:
                            row[x] = 2
        x0 = xs[k]
        svg.rect(x0, top, side, side, fill="#000000")
        svg.image(x0, top, side, side, dd.png_indexed([bytes(r) for r in rows], [(0, 0, 0), LIVE, STEPPED], scale=2))
        svg.path("".join(f"M{x0 + i * side / vt:.1f},{top}v{side}M{x0},{top + i * side / vt:.1f}h{side}" for i in range(1, vt)), stroke="#ffffff", sw=0.5, opacity=0.22)
        s = snaps[g]
        svg.text(x0, top + side + 16, f"generation {dd.thousands(g)}", size=12, weight="bold")
        svg.text(x0, top + side + 30.5, f"{dd.thousands(s['strips'])} strips stepped, in {s['stepped']} of the {dd.thousands(s['held'])} tiles held", size=10.5, fill=GREY, max_width=side + gap - 6)
        note = (f"{dd.thousands(s['population'])} live cells, all in view" if s["outside"] == 0 else
                f"{in_view} of those tiles in view; {s['outside']} cells have left the view")
        svg.text(x0, top + side + 44, note, size=10.5, fill=GREY, max_width=side + gap - 6)

    now, before, marks = shots[ZOOM_AT]
    cand = [(tx, ty) for (tx, ty) in marks if CROP <= tx < CROP + vt and CROP <= ty < CROP + vt]
    assert len(cand) == 1, "one tile in view is still stepped at the moment enlarged"
    ztx, zty = cand[0]
    need, mask = marks[(ztx, zty)]
    cut = lambda cells: b"".join(cells[(zty * 64 + yy) * fw + ztx * 64:(zty * 64 + yy) * fw + ztx * 64 + 64] for yy in range(64))
    tnow, tbefore = cut(now), cut(before)
    zx, Z = xs[3], side / 64
    k3 = SHOWN.index(ZOOM_AT)
    qx, qy, qs_ = xs[k3] + (ztx - CROP) * 64 * px, top + (zty - CROP) * 64 * px, 64 * px
    svg.cone((qx + qs_, qy), (qx + qs_, qy + qs_), (zx, top), (zx, top + side), split=xs[k3] + side, axis=0)
    svg.rect(qx, qy, qs_, qs_, stroke=SKY, sw=1.6)
    svg.rect(zx, top, side, side, fill="#000000")
    svg.image(zx, top, side, side, dd.png_indexed(tile_rows(tnow, tbefore, need), [(0, 0, 0), LIVE, STEPPED, BORN, DIED], scale=8))
    svg.path("".join(f"M{zx},{top + 4 * Z * r:.2f}h{side}" for r in range(1, 16)), stroke="#ffffff", sw=0.5, opacity=0.3)
    svg.rect(zx, top, side, side, stroke=SKY, sw=1.6)
    # the marks: at the cells that changed, on a stepped strip, at a resting oscillator
    diff = [(i % 64, i // 64) for i in range(4096) if tnow[i] != tbefore[i]]
    free = lambda cx_, cy_: all(not tnow[yy * 64 + xx] and not tbefore[yy * 64 + xx] for yy in range(max(0, cy_ - 2), min(64, cy_ + 3)) for xx in range(max(0, cx_ - 2), min(64, cx_ + 3)))
    spot = lambda cells_: min(((xx + d, yy) for xx, yy in cells_ for d in (4, -4, 5, -5, 6, -6) if 3 <= xx + d < 61 and free(xx + d, yy)), key=lambda p: (abs(p[1] - sum(c[1] for c in cells_) / len(cells_)), p[0]))
    m1 = spot(diff)
    stepped_rows = bits(need)
    idle_live = [(i % 64, i // 64) for i in range(4096) if tnow[i] and not need >> (i // 256) & 1]
    assert idle_live and all(tnow[yy * 64 + xx] == tbefore[yy * 64 + xx] for xx, yy in idle_live)
    # the third mark goes to the resting cells farthest from the stepped strips
    far_y = max(idle_live, key=lambda c: min(abs(c[1] // 4 - r) for r in stepped_rows))[1]
    m3 = spot([c for c in idle_live if abs(c[1] - far_y) <= 3])
    number(svg, zx + (m1[0] + 0.5) * Z, top + (m1[1] + 0.5) * Z, 1)
    number(svg, zx + side - 14, top + (4 * stepped_rows[0] + 2) * Z, 2)
    number(svg, zx + (m3[0] + 0.5) * Z, top + (m3[1] + 0.5) * Z, 3)
    ny = top + side + 16
    svg.text(zx, ny, "the one tile in view still stepped", size=12, weight="bold")
    svg.text(zx, ny + 14.5, f"at generation {dd.thousands(ZOOM_AT)}, enlarged: 64 × 64 cells", size=10.5, fill=GREY)
    ny += 36
    for n, text in ((1, f"The last reaction here: {len(diff)} cells differ from **two generations ago** (yellow: new; red: gone)."),
                    (2, f"Stepped: {len(stepped_rows)} of the tile's 16 **strips** of four rows. A strip is stepped only if it, a strip beside it or the strip facing it in the next tile changed against two generations ago; {len(bits(mask))} did."),
                    (3, f"Not stepped: {len(idle_live)} cells in blocks, beehives and blinkers. A blinker has period 2: like a still life it equals its state of two generations ago, which the tile still holds.")):
        svg.badge(zx + 8, ny - 3.6, n, r=8, size=10.5)
        ny = svg.para(zx + 22, ny, text, side - 22, size=10.5) + 7

    # -- the key, and the trace of the run --
    ky = top + side + 68
    svg.rect(M, ky - 8.5, 14, 9, fill=hexc(STEPPED))
    kx = M + 19 + svg.text(M + 19, ky, "a strip stepped in this generation", size=10.5, fill=GREY) + 18
    svg.rect(kx, ky - 8.5, 9, 9, fill="#000000")
    svg.rect(kx + 2.5, ky - 6, 4, 4, fill=hexc(LIVE))
    kx = kx + 14 + svg.text(kx + 14, ky, "a live cell", size=10.5, fill=GREY) + 18
    svg.rect(kx, ky - 9, 10, 10, fill="#000000", stroke="#8a8a8a", sw=0.8)
    svg.text(kx + 15, ky, f"a **tile**: 64 × 64 cells, made where live cells reach a border; the view is {vt} × {vt} tiles around the soup", size=10.5, fill=GREY)

    # a glider far away, beside the notes
    live_far = [f for f in last["far"] if f[4]]
    all_now, all_before = read(f"soup_{gens}_far.bin"), read(f"soup_{gens}_far_before.bin")
    assert len(all_now) == 4096 * len(live_far) == len(all_before)
    for k, (_, _, need_k, mask_k, _) in enumerate(live_far):
        differ = 0
        for r in range(16):
            if all_now[k * 4096 + r * 256:k * 4096 + (r + 1) * 256] != all_before[k * 4096 + r * 256:k * 4096 + (r + 1) * 256]:
                differ |= 1 << r
        assert differ == mask_k and mask_k & ~need_k == 0
    # what has left the view: every group of touching cells is five cells in a 3 x 3 box, a glider
    away = {(f[0] * 64 + i % 64, f[1] * 64 + i // 64) for k, f in enumerate(live_far) for i in range(4096) if all_now[k * 4096 + i]}
    assert len(away) == last["outside"], "every live cell outside the view lies in a stepped tile"
    gliders, left = 0, set(away)
    while left:
        stack, group = [left.pop()], []
        while stack:
            cx_, cy_ = stack.pop()
            group.append((cx_, cy_))
            for n_ in ((cx_ + dx, cy_ + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                if n_ in left:
                    left.remove(n_)
                    stack.append(n_)
        assert len(group) == 5 and max(x for x, _ in group) - min(x for x, _ in group) == 2 and max(y_ for _, y_ in group) - min(y_ for _, y_ in group) == 2
        gliders += 1
    inset = lambda k: min(min(i % 64, 63 - i % 64, i // 64, 63 - i // 64) for i in range(4096) if all_now[k * 4096 + i])
    pick = max(range(len(live_far)), key=lambda k: (inset(k), -k))
    ftx, fty, fneed, fmask, _ = live_far[pick]
    gnow, gbefore = all_now[pick * 4096:(pick + 1) * 4096], all_before[pick * 4096:(pick + 1) * 4096]
    y = ky + 34
    left_w = xs[2] + side - M
    svg.text(M, y, "Strips stepped in every generation of the run", size=13, weight="bold")
    cx0, cx1 = M + 40, M + left_w
    ctop, ch = y + 16, 150
    X, Y = dd.Log(1, gens, cx0, cx1), dd.Lin(0, 1200, ctop + ch, ctop)
    svg.rect(cx0, ctop, cx1 - cx0, ch, fill=BG)
    dd.log_grid(svg, X, ctop, ctop + ch)
    dd.lin_grid(svg, Y, cx0, cx1, ticks=[300, 600, 900, 1200], vertical=False, colour="#ffffff", sw=1)
    for v in (0, 300, 600, 900, 1200):
        svg.text(cx0 - 6, Y(v) + 3.5, dd.thousands(v), size=10, anchor="end", fill=GREY)
    for e in X.decades():
        svg.text(X(10 ** e), ctop + ch + 15, "1" if e == 0 else "10" if e == 1 else dd.pow10(e), size=10, anchor="middle", fill=GREY)
    svg.text(cx1, ctop + ch + 15, "generation 65,536", size=10, anchor="end", fill=GREY)
    for vals, colour in ((q_strips, BLUE), (strips, GREEN)):
        b = binned(vals)
        d = "M" + " L".join(f"{X(g):.1f},{Y(hi):.1f}" for g, _, _, hi in b) + " L" + " L".join(f"{X(g):.1f},{Y(lo):.1f}" for g, lo, _, _ in reversed(b)) + " Z"
        svg.path(d, stroke=None, fill=colour, opacity=0.25)
        dd.curve(svg, [(g, m) for g, _, m, _ in b], X, Y, colour=colour, sw=1.6)
    for g in SHOWN:
        svg.path(f"M{X(g):.1f},{ctop + ch}v-8", stroke=INK, sw=1.8)
    q_lo, q_hi, q_mean = min(q_strips[2:]), max(q_strips[2:]), sum(q_strips) / gens
    svg.text(X(30), Y(q_hi) - 8, f"`{Q['name']}` under [[Hutton32]]: {q_lo} to {q_hi} of the {dd.thousands(16 * qs['held'])} strips of its {qs['held']} tiles, {q_mean:.0f} on average", size=10.5, halo=BG)
    svg.text(X(30), Y(strips[29]) + 20, "the soup of [[Life]]", size=10.5, halo=BG)
    end = strips[-1]
    svg.text(cx1 - 6, Y(end) - 9, f"{end} strips for {gliders} gliders", size=10.5, anchor="end", fill=GREEN, weight="bold", halo=BG)
    half = next(i + 1 for i, s_ in enumerate(strips) if i > 2 and s_ < max(strips) / 2)
    ty_ = svg.para(M, ctop + ch + 36, f"The soup settles: {max(strips)} strips are stepped at the start, fewer than half as many from generation {dd.thousands(half)} on, and {end} at the end, in {last['stepped']} tiles around the {gliders} gliders that fly away. "
                   f"The {dd.thousands(last['population'] - last['outside'])} cells left behind are still lifes and blinkers and are never stepped again; nor are the {dd.thousands(last['held'])} tiles that the gliders crossed and left empty. "
                   f"`{Q['name']}`, a circuit that keeps computing, stays busy. In the first two generations every strip of every tile is stepped: a state just loaded has no history. "
                   "Bands: the least and the most per span of the axis; marks on the axis: the three moments above.", left_w, size=10.5)

    gcells = [(i % 64, i // 64) for i in range(4096) if gnow[i]]
    gside = 96
    gy = ny + 8
    svg.rect(zx, gy, gside, gside, fill="#000000")
    svg.image(zx, gy, gside, gside, dd.png_indexed(tile_rows(gnow, gbefore, fneed), [(0, 0, 0), LIVE, STEPPED, BORN, DIED], scale=6))
    svg.rect(zx, gy, gside, gside, stroke="#8a8a8a", sw=0.8)
    gyy = svg.para(zx + gside + 12, gy + 10, f"At generation {dd.thousands(gens)}: tile ({ftx}, {fty}), {dd.thousands(max(abs(ftx), abs(fty)) * 64)} cells from the soup. A glider, {len(gcells)} cells, costs {len(bits(fneed))} strips, not its tile. "
                   f"Of the {len(live_far)} such tiles, the one whose cells lie farthest from its border.", side - gside - 12, size=10.5)

    # -- events --
    y = max(ty_, gy + gside + 6, gyy) + 24
    svg.line(M, y - 14, svg.W - M, y - 14, stroke="#dddddd", sw=1, check=False)
    svg.text(M, y + 8, "A rule without a gate network: only the cells whose neighbourhood changed are evaluated", size=13, weight="bold")
    ew, eh = E["w"], E["h"]
    grid = read(E["grid"])
    act, area = series(E["series"], 2)
    assert sum(act) == E["evaluated"] and area[-1] == ew * eh and len(grid) == ew * eh
    pal = [tuple(c) for c in E["palette"]]
    live = [(i % ew, i // ew) for i, c in enumerate(grid) if c]
    bx0, bx1 = max(0, min(x for x, _ in live) - 8), min(ew, max(x for x, _ in live) + 9)
    by0, by1 = max(0, min(yy for _, yy in live) - 8), min(eh, max(yy for _, yy in live) + 9)
    ex, ey = M, y + 22
    svg.rect(ex, ey, bx1 - bx0, by1 - by0, fill="#000000")
    svg.image(ex, ey, bx1 - bx0, by1 - by0, dd.png_indexed([grid[r * ew + bx0:r * ew + bx1] for r in range(by0, by1)], pal, scale=3))
    svg.text(ex, ey + by1 - by0 + 16, f"`{E['file']}`", size=11, weight="bold")
    svg.text(ex, ey + by1 - by0 + 30, f"after {dd.thousands(E['gens'])} generations", size=10.5, fill=GREY)
    tx = ex + (bx1 - bx0) + 28
    steady = max(set(act[1:]), key=act.count)
    assert set(act[1:]) == {steady}, "the same number of cells in every generation but the first"
    cw = (svg.W - M - tx - 2 * 24) / 3
    s1 = dd.stat(svg, tx, ey + 30, str(steady), "cells evaluated per generation, in every one but the first", cw, colour=SKY, size=32)
    s2 = dd.stat(svg, tx + cw + 24, ey + 30, dd.thousands(ew * eh), "cells in the grid at the end: what stepping every cell evaluates per generation", cw, size=32)
    s3 = dd.stat(svg, tx + 2 * (cw + 24), ey + 30, dd.thousands(E["evaluated"]), f"evaluations in all {dd.thousands(E['gens'])} generations", cw, size=32)
    pe = svg.para(tx, max(s1, s2, s3) + 12, f"A turmite from Golly's collection, under a rule of {E['states']} states that GHL reads from its rule file and for which it has no gate network. The [[events]] engine keeps one state per cell in a rectangle "
                  f"that grows along whatever moves (here from {dd.thousands(area[0])} to {dd.thousands(area[-1])} cells) and a list of the cells whose neighbourhood changed in the last generation; only those are looked up in the rule. "
                  f"The turmite changes a cell or two per generation, wherever it is; the picture shows the {dd.thousands(len(live))} cells it has left behind.", svg.W - M - tx, size=10.5)
    yb = max(ey + by1 - by0 + 36, pe) + 14
    yy = svg.para(M, yb, f"Checked while drawing: at the moments shown, in all {dd.thousands(checked_tiles)} tiles of the exported frames and the {len(live_far)} tiles of gliders, the strips the engine reports as changed are exactly those holding a cell that differs from two generations before, "
                  "each of them was stepped, and no tile left unstepped differs. Checked by the program that wrote the data: in every tile of every generation the number of strips stepped follows from the changes of the generation before; "
                  "the cells of the tiles and of the events equal those of the HashLife recursion at the moments shown and at the end.", svg.W - 2 * M, size=10.5)
    os.makedirs(OUT, exist_ok=True)
    svg.save(os.path.join(OUT, "fig_cpu_cells.svg"), yy + 4)
    print(f"fig_cpu_cells.svg: soup strips {max(strips)} -> {end}, half from {half}; zoom tile ({ztx}, {zty}) need {need:#x} mask {mask:#x}, {len(diff)} cells differ, {len(idle_live)} rest; "
          f"glider tile ({ftx}, {fty}) {len(bits(fneed))} strips; squares {q_lo}..{q_hi} mean {q_mean:.0f}; events {steady}/generation")


if __name__ == "__main__":
    build()
