"""Panel 4 of the headline figure (`fig_overview.py`): the GPU's active tiles on 2 x 2 Unit Life Cells through
one epoch, one workgroup's sixteen generations as the kernel runs them, and the GPU of the evaluation
machine as a block diagram with the bandwidth measured on every link.

Data: research/out/figdata/ulc* (`ghl/examples/figdata.rs`, checked there against the GPU's own record and
the host's cells); research/logs/2026-11-30/gpu-mem.txt (`ca-research gpu-mem`, research/src/cmd_mem.rs);
research/logs/2026-11-29/bitplane-sizes.txt and ghl-gpubench.txt. The chip's structure (GB206: 3 GPC x 6 TPC
x 2 SM, 128 cores in four slices and 128 KB of L1 per SM, 32 MB of L2, 128 bits of GDDR7 at 28 Gbps, PCIe 5.0
x8) is from TechPowerUp's description of the GB206 (https://www.techpowerup.com/review/gainward-geforce-rtx-5060-ti-8-gb/2.html,
read on 2026-11-30; the facts taken from it are kept in the git-ignored sources/ folder); the host and its link
are this machine's own report.

Tiles on the map carry a faint fill (stepped: 10 %, else none) and a border whose opacity, 0 to 75 %, says
how many of the epoch's dispatches stepped them: the cells stay readable under them."""
import json
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ddfig as dd  # noqa: E402
from ddfig import GREY, MID  # noqa: E402
import fig_results as fr  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(ROOT, "research", "out", "figdata")
L29 = os.path.join(ROOT, "research", "logs", "2026-11-29")
L30 = os.path.join(ROOT, "research", "logs", "2026-11-30")
GROUND = "#0b0b0b"
VERM = fr.COLOUR["GPU tiles"]
SKY = "#56B4E9"
INK = "#1a1a1a"
CELL = "#f2f2f2"
FILL = 0.10           # the fill of a stepped tile
BORDER = 0.75         # the strongest border


def png_clear(rows, palette, scale=1):
    """A palette PNG whose colour 0 is transparent (a tRNS chunk before the image data): what lies
    under the picture shows through its empty cells in its own colour."""
    png = dd.png_indexed(rows, palette, scale)
    at = png.index(b"IDAT") - 4
    return png[:at] + dd._chunk(b"tRNS", bytes([0])) + png[at:]


# ---- the epoch on 2 x 2 Unit Life Cells ------------------------------------------------------------------
U = json.load(open(os.path.join(DATA, "ulc.json"), encoding="utf-8"))
G = U["gpu"]
NTX, NTY, TW, TH, K = G["ntx"], G["nty"], G["tile_w"], G["tile_h"], U["k"]
raw = open(os.path.join(DATA, U["flags_file"]), "rb").read()
assert len(raw) == 33 * NTX * NTY
F = [raw[i * NTX * NTY:(i + 1) * NTX * NTY] for i in range(33)]   # F[0]: the dispatch before; F[j + 1]: dispatch j
FW, FH = U["frame"]["w"], U["frame"]["h"]
FX, FY = U["frame"]["x"], U["frame"]["y"]
AX, AY = G["frame_at"]
assert AX % TW == 0 and AY % TH == 0
TX0, TY0 = AX // TW, AY // TH
NFX, NFY = FW // TW, -(-FH // TH)
DISP = G["dispatches"]
N = len(DISP)
STEPPED = [set(map(tuple, d["stepped"])) for d in DISP]
STEPS = {}
for s in STEPPED:
    for t in s:
        STEPS[t] = STEPS.get(t, 0) + 1
SC = U["showcase"]
SJ, (STX, STY) = SC["dispatch"], SC["tile"]
WIN = SC["window"]
WW, WH = WIN["w"], WIN["h"]
wraw = open(os.path.join(DATA, SC["file"]), "rb").read()
assert len(wraw) == SC["gens"] * WW * WH
WINS = [wraw[i * WW * WH:(i + 1) * WW * WH] for i in range(SC["gens"])]
AT = U["at"]


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


EDGE = 0.55               # the width of a tile's edge on the map


def cells_png():
    """The frame at the epoch's start, two cells to a picture element each way: light where cells live,
    clear where none do (what lies below shows through)."""
    raw = open(os.path.join(DATA, U["frame_file"]), "rb").read()
    assert len(raw) == FW * FH and FW % 2 == 0 and FH % 2 == 0
    pal = [rgb(GROUND), rgb("#b4b4b4"), rgb("#dcdcdc"), rgb("#f4f4f4"), rgb("#ffffff")]
    rows = []
    for y in range(0, FH, 2):
        r0, r1 = raw[y * FW:(y + 1) * FW], raw[(y + 1) * FW:(y + 2) * FW]
        rows.append(bytes(r0[i] + r0[i + 1] + r1[i] + r1[i + 1] for i in range(0, FW, 2)))
    return png_clear(rows, pal)


def draw_map(svg, x, y, size, value):
    """The frame at the epoch's start under its tiles. `value(tx, ty)` is the share, 0 to 1, of the epoch's
    dispatches that stepped a tile: a stepped tile gets a faint fill, and the share is the opacity of its
    border. Every edge between two tiles is drawn once, as strong as the stronger of the two. The cells
    lie on top. Returns the tiles' shares."""
    s = size / FW
    svg.rect(x, y, size, size, fill=GROUND, picture=True)
    vals = {t: value(*t) or 0.0 for t in frame_tiles()}

    def X(tx):
        return x + (tx * TW - AX) * s

    def Y(ty):
        return y + min(ty * TH - AY, FH) * s

    # every tile's edges, faintly: the grid the kernel works on
    grid = [f"M{X(tx):.2f},{y:.2f}V{y + size:.2f}" for tx in range(TX0, TX0 + NFX + 1)]
    grid += [f"M{x:.2f},{Y(ty):.2f}H{x + size:.2f}" for ty in range(TY0, TY0 + NFY + 1)]
    svg.path("".join(grid), stroke="#ffffff", sw=0.4, opacity=0.09)
    fills = "".join(f"M{X(tx):.2f},{Y(ty):.2f}H{X(tx + 1):.2f}V{Y(ty + 1):.2f}H{X(tx):.2f}z" for (tx, ty), v in vals.items() if v)
    svg.path(fills, stroke=None, fill=VERM, opacity=FILL)
    by_v = {}
    at = lambda tx, ty: vals.get((tx, ty), 0.0)  # noqa: E731
    for ty in range(TY0, TY0 + NFY):
        for tx in range(TX0, TX0 + NFX + 1):
            v = max(at(tx - 1, ty), at(tx, ty))
            if v:
                by_v.setdefault(round(v, 4), []).append(f"M{X(tx):.2f},{Y(ty):.2f}V{Y(ty + 1):.2f}")
    for ty in range(TY0, TY0 + NFY + 1):
        for tx in range(TX0, TX0 + NFX):
            v = max(at(tx, ty - 1), at(tx, ty))
            if v:
                by_v.setdefault(round(v, 4), []).append(f"M{X(tx):.2f},{Y(ty):.2f}H{X(tx + 1):.2f}")
    for v, d in sorted(by_v.items()):
        svg.path("".join(d), stroke=VERM, sw=EDGE, opacity=round(BORDER * v, 3))
    svg.image(x, y, size, size, cells_png())
    svg.rect(x, y, size, size, stroke="#3a3a3a", sw=0.8)
    return vals


def clear_of_tiles(vals, c0, r0, c1, r1):
    """Whether no tile that was stepped touches the frame's cells [c0, c1) x [r0, r1)."""
    return not any(v and tx * TW - AX < c1 and (tx + 1) * TW - AX > c0 and ty * TH - AY < r1 and (ty + 1) * TH - AY > r0 for (tx, ty), v in vals.items())


def scale(svg, x, y, size, vals):
    """The map's scale, inside its frame as on a map: ticks along the bottom, a small one per tile's width,
    a long one and a number per Unit Life Cell's. No stepped tile lies under it."""
    s = size / FW
    light = "#e4e4e4"
    assert clear_of_tiles(vals, 0, FH - 26 / s, FW, FH), "the bottom of the frame is free for the scale"
    yb = y + size
    svg.path("".join(f"M{x + c * s:.2f},{yb:.2f}v-3.5" for c in range(TW, FW, TW)), stroke=light, sw=0.6)
    for c in range(0, FW + 1, U["pitch"]):
        last = c == FW
        if 0 < c < FW:
            svg.line(x + c * s, yb, x + c * s, yb - 8, stroke=light, sw=1.0, check=False)
        svg.text(x + c * s + (4 if c == 0 else -4 if last else 0), yb - 12, dd.thousands(c) + (" cells" if last else ""), size=9.5,
                 anchor="start" if c == 0 else "end" if last else "middle", fill=light, halo=GROUND)


def frame_tiles():
    for ty in range(TY0, TY0 + NFY):
        for tx in range(TX0, TX0 + NFX):
            yield tx, ty


def tile_box(x, y, s, tx, ty):
    """The tile's rectangle on a map of the frame drawn at (x, y), s pixels per cell, cut at the frame."""
    cx, cy = tx * TW - AX, ty * TH - AY
    h = min(TH, FH - cy)
    return x + cx * s, y + cy * s, TW * s, h * s


def mark(svg, bx, by, bw, bh, filled, border, sw):
    if filled:
        svg.rect(bx, by, bw, bh, fill=VERM, opacity=FILL)
    if border > 0:
        svg.rect(bx + sw / 2, by + sw / 2, bw - sw, bh - sw, stroke=VERM, sw=sw, opacity=round(BORDER * border, 3))


def legend_chips(svg, x, y, items, w=16, h=12, gap=30):
    """Tiles as the maps draw them, on the maps' ground: items of (filled, border, label below)."""
    svg.rect(x - 6, y - 5, len(items) * gap + 2, h + 10, fill=GROUND, picture=True)
    for i, (filled, border, lab) in enumerate(items):
        cx = x + i * gap
        mark(svg, cx, y, w, h, filled, border, 1.3)
        svg.text(cx + w / 2, y + h + 18, lab, size=9.5, anchor="middle", fill=GREY)
    return x + len(items) * gap


def numbers():
    per = [len(s) for s in STEPPED]
    return dict(stepped_lo=min(per), stepped_hi=max(per), total=sum(per), frame=NFX * NFY,
                every=sum(1 for v in STEPS.values() if v == N), covered=sum((d["rect"][2] - d["rect"][0]) * (d["rect"][3] - d["rect"][1]) for d in DISP))


# the GPU, from the sources; the host and the link, from this machine (nvidia-smi, the system's own report)
GPU = dict(name="GeForce RTX 5060 Ti 16 GB", die="GB206", gpc=3, tpc=6, sm_per_tpc=2, cores=128, slices=4, l1_kb=128, l2_mb=32,
           bus_bits=128, gbps=28, vram_gb=16, pcie="PCIe 5.0 ×8")
HOST = dict(cpu="Intel Core i5-6600K", cores=4, l3_mb=6, ram="DDR4-2133, one module", ram_gb=16, ram_nominal=2133 * 8 / 1000, link_gen=3, link_width=8)
PCIE3_LANE = 8 * 128 / 130 / 8          # GB/s per lane of generation 3: 8 GT/s, 128b/130b


def sci(v):
    e = math.floor(math.log10(v))
    return f"{v / 10 ** e:.2f}·10^{{{e}}}"


def tb(v):
    return f"{v / 1000:.1f} TB/s" if v >= 1000 else f"{v:.0f} GB/s"


def read(path):
    return open(path, encoding="utf-8").read()


def measured():
    m = read(os.path.join(L30, "gpu-mem.txt"))
    d = {}
    d["shared"] = float(re.search(r"workgroup memory read: .*?: ([\d.]+) GB/s", m).group(1))
    rd, cp = m.split("global memory copy")
    unit = {"KiB": 1 << 10, "MiB": 1 << 20}
    d["reads"] = [(int(a) * unit[b], float(c)) for a, b, c in re.findall(r"footprint\s+(\d+) (KiB|MiB):\s+([\d.]+) GB/s", rd)]
    d["copies"] = [(int(a) * unit[b], float(c)) for a, b, c in re.findall(r"footprint\s+(\d+) (KiB|MiB) each:\s+([\d.]+) GB/s", cp)]
    d["up"] = [(int(a) * unit[b], float(us), float(gb)) for a, b, us, gb in re.findall(r"host to GPU \(queue\.write_buffer\),\s+(\d+) (KiB|MiB):\s+([\d.]+) us, ([\d.]+) GB/s", m)]
    d["down"] = [(int(a) * unit[b], float(us), float(gb)) for a, b, us, gb in re.findall(r"GPU to host \(copy to a mappable buffer, map, read\),\s+(\d+) (KiB|MiB):\s+([\d.]+) us, ([\d.]+) GB/s", m)]
    t = re.search(r"host memory read, (\d+) threads .*?: ([\d.]+) GB/s", m)
    d["threads"], d["host_read"] = int(t.group(1)), float(t.group(2))
    d["host_copy"] = float(re.search(r"host memory copy, 1 thread .*?: ([\d.]+) GB/s", m).group(1))
    r = dict(d["reads"])
    d["l1_read"] = statistics.median(v for f, v in d["reads"] if f <= 64 << 10)
    d["l2_read"] = statistics.median(v for f, v in d["reads"] if 4 << 20 <= f <= 32 << 20)
    d["vram_read"] = statistics.median(v for f, v in d["reads"] if f >= 64 << 20)
    d["l2_copy"] = statistics.median(v for f, v in d["copies"] if 2 << 20 <= f <= 16 << 20)
    d["vram_copy"] = statistics.median(v for f, v in d["copies"] if f >= 64 << 20)
    # the knees are where the specification puts the caches
    assert r[128 << 10] > 0.9 * d["l1_read"] and r[512 << 10] < 0.8 * d["l1_read"], "the read rate falls past the L1's 128 KB"
    assert r[32 << 20] > 4 * d["vram_read"] and r[64 << 20] < 1.1 * d["vram_read"], "the read rate falls past the L2's 32 MB"
    b = read(os.path.join(L29, "bitplane-sizes.txt"))
    d["plain_rate"] = float(re.search(r"\[32768 x 32768 random\] bit-plane kernel: .* = ([\d.e+]+) cell-updates/s", b).group(1))
    d["plain_mib"] = int(re.search(r"\[32768 x 32768 random\] bit-plane kernel: .*\((\d+) MiB per buffer\)", b).group(1))
    d["identity_rate"] = statistics.median(float(x) for x in re.findall(r"\[side 32768 identity\] bit-plane kernel: .* = ([\d.e+]+) cell-updates/s", b))
    g = re.search(r"\[32768 x 32768 random\] circuit: .*\((\d+) binary operations, (\d+) inversions", b)
    d["gates"] = int(g.group(1)) + int(g.group(2))
    gb = read(os.path.join(L29, "ghl-gpubench.txt")).split("Hutton32: shared tile")[1]
    d["h_plain"] = float(re.search(r"8192\^2 plain\s+[\d.]+ us/generation\s+([\d.e+]+) cell-updates/s", gb).group(1))
    d["h_tile"] = float(re.search(r"8192\^2 shared\s+[\d.]+ us/generation\s+([\d.e+]+) cell-updates/s", gb).group(1))
    d["plain_bytes"] = 2 * 5 / 8
    d["tile_bytes"] = (4 * 80 + 2 * 48) * 4 * 5 / (64 * 48 * 16)
    d["nominal"] = GPU["bus_bits"] * GPU["gbps"] / 8
    return d


# ---- inside one workgroup: the kernel's own steps ---------------------------------------------------

def kernel_run():
    """The active tile kernel on the workgroup's window, as `gpu::kernels::active_tile` runs it: 4 x 80
    lanes of one word, nothing beyond the window's sides, a band of rows that loses one above and one
    below per generation; a lane whose nine words are empty skips the rule. Returns the cells after
    every generation and per generation which lanes ran the rule (2), skipped it (1) or lie outside the
    band (0). Checked: after 16 generations the tile is the host's."""
    W_ = U["workgroup"]
    hw, hh = W_["window"]["w"], W_["window"]["h"]
    raw = open(os.path.join(DATA, W_["file"]), "rb").read()
    host = [raw[i * hw * hh:(i + 1) * hw * hh] for i in range(W_["gens"])]
    cur = [list(host[0][r * hw:(r + 1) * hw]) for r in range(hh)]
    frames, lanes = [[row[:] for row in cur]], []
    for g in range(1, K + 1):
        nxt = [row[:] for row in cur]
        lane = [[0] * (hw // 32) for _ in range(hh)]
        word = [[any(cur[r][q * 32:(q + 1) * 32]) for q in range(hw // 32)] for r in range(hh)]
        for r in range(g, hh - g):
            for q in range(hw // 32):
                busy = any(word[rr][qq] for rr in (r - 1, r, r + 1) for qq in (q - 1, q, q + 1) if 0 <= qq < hw // 32)
                lane[r][q] = 2 if busy else 1
            up, me, dn = cur[r - 1], cur[r], cur[r + 1]
            for c in range(hw):
                n = 0
                for cc in (c - 1, c, c + 1):
                    if 0 <= cc < hw:
                        n += up[cc] + me[cc] + dn[cc]
                n -= me[c]
                nxt[r][c] = 1 if n == 3 or (n == 2 and me[c]) else 0
        cur = nxt
        frames.append([row[:] for row in cur])
        lanes.append(lane)
    hx, hy = W_["halo"]
    for r in range(hy, hy + TH):
        assert bytes(cur[r][hx:hx + TW]) == bytes(1 if v else 0 for v in host[K][r * hw + hx:r * hw + hx + TW]), "the kernel's tile is the host's"
    return frames, lanes


def workgroup(svg, x, y, w, h):
    W_ = U["workgroup"]
    hw, hh = W_["window"]["w"], W_["window"]["h"]
    hx, hy = W_["halo"]
    frames, lanes = kernel_run()
    nw = hw // 32
    tx, ty = W_["tile"]
    j = W_["dispatch"]
    before, after = F[j][ty * NTX + tx], F[j + 1][ty * NTX + tx]
    assert before & 1, "the tile's own change wakes it"
    svg.text(x, y + 12, "Inside one workgroup: one tile, 16 generations on the chip", size=12.5, weight="bold")
    yy = svg.para(x, y + 28, f"The busiest tile of dispatch {j + 1}, as the kernel steps it. A workgroup is {nw * hh} lanes, one per 32-bit word of the tile and "
                  f"its halo ({nw} words × {hh} rows); its cells never leave the SM between the load and the write.", w, size=10.5)
    z = (w - 2 * 14) / (3 * hw)
    top = yy + 26
    steps = [(0, "(2) load", f"each lane reads its word: {nw * hh * 4:,} bytes from global memory"),
             (K // 2, f"(3) step, {K} times", "every lane applies the rule to its word and its neighbours', then all wait at a barrier"),
             (K, "(4) write back", f"the tile's {TW // 32} × {TH} words: {TW // 32 * TH * 4} bytes, and one word of flags")]
    gx = x
    for g, head, sub in steps:
        f = frames[g]
        svg.text(gx, top - 9, head, size=11, weight="bold")
        svg.text(gx + dd.text_width(head, 11, True) + 6, top - 9, f"generation {dd.thousands(W_['from'])}" if g == 0 else f"+{g}", size=10, fill=GREY)
        svg.rect(gx, top, hw * z, hh * z, fill=GROUND, picture=True)
        for b in range(hh):
            row = f[b]
            inband = g <= b < hh - g
            for a in range(hw):
                if row[a]:
                    ok = inband and g <= a < hw - g
                    svg.rect(gx + a * z, top + b * z, z, z, fill=CELL if ok else "#606060")
        if g:
            # rows that are no longer stepped, and the columns that the sides have reached
            svg.rect(gx, top, hw * z, g * z, fill="#8a8a8a", opacity=0.22)
            svg.rect(gx, top + (hh - g) * z, hw * z, g * z, fill="#8a8a8a", opacity=0.22)
            svg.rect(gx, top + g * z, g * z, (hh - 2 * g) * z, fill="#8a8a8a", opacity=0.22)
            svg.rect(gx + (hw - g) * z, top + g * z, g * z, (hh - 2 * g) * z, fill="#8a8a8a", opacity=0.22)
            svg.rect(gx + g * z, top + g * z, (hw - 2 * g) * z, (hh - 2 * g) * z, stroke=VERM, sw=1.2, dash="4 2", opacity=BORDER)
        for q in range(1, nw):
            svg.line(gx + q * 32 * z, top, gx + q * 32 * z, top + hh * z, stroke=SKY, sw=0.6, opacity=0.55, check=False)
        svg.rect(gx + hx * z, top + hy * z, TW * z, TH * z, stroke="#ffffff", sw=1.3)
        svg.para(gx, top + hh * z + 13, sub, hw * z, size=10)
        gx += hw * z + 14
    # one lane and the nine words it reads, on the first frame
    lr, lq = hy + TH // 2, 1
    svg.rect(x + (lq - 1) * 32 * z, top + (lr - 1) * z, 96 * z, 3 * z, stroke=SKY, sw=0.9)
    svg.rect(x + lq * 32 * z, top + lr * z, 32 * z, z, fill=SKY, opacity=0.9)
    svg.text(x + 4, top + (lr - 1) * z - 4, "one lane: 32 cells; it reads nine words", size=9.5, fill=SKY, halo=GROUND)
    svg.text(x + hx * z + TW * z / 2, top + hy * z - 4, f"the tile, {TW} × {TH}", size=9.5, anchor="middle", fill="#ffffff", halo=GROUND)
    # which lanes work, generation by generation
    ly = top + hh * z + 50
    ran = sum(v == 2 for lane in lanes for row in lane for v in row)
    quiet = sum(v == 1 for lane in lanes for row in lane for v in row)
    svg.text(x, ly, "The 320 lanes in each of the 16 generations", size=11, weight="bold")
    lw, lh = 8.0, 1.5
    mx = x
    my = ly + 10
    pitch = (w - nw * lw) / (K - 1)
    for g in range(K):
        svg.rect(mx - 1, my - 1, nw * lw + 2, hh * lh + 2, fill=GROUND, picture=True)
        cells_ran, cells_quiet = [], []
        for r in range(hh):
            for q in range(nw):
                v = lanes[g][r][q]
                if v:
                    (cells_ran if v == 2 else cells_quiet).append(f"M{mx + q * lw:.1f},{my + r * lh:.2f}h{lw - 0.8:.1f}v{lh:.2f}h-{lw - 0.8:.1f}z")
        if cells_quiet:
            svg.path("".join(cells_quiet), stroke=None, fill="#4c4c4c")
        if cells_ran:
            svg.path("".join(cells_ran), stroke=None, fill=VERM)
        svg.text(mx + nw * lw / 2, my + hh * lh + 12, str(g + 1), size=9.5, anchor="middle", fill=GREY)
        mx += pitch
    ky = my + hh * lh + 30
    kx = x
    for col, lab in ((VERM, f"ran the rule: {ran:,} lane-steps"), ("#4c4c4c", f"skipped it, all nine words empty: {quiet:,}"), (GROUND, f"outside the band, not stepped: {nw * hh * K - ran - quiet:,}")):
        svg.rect(kx, ky - 8.5, 10, 9, fill=col, stroke="#8a8a8a" if col == GROUND else None, sw=0.5)
        kx += 14 + svg.text(kx + 14, ky, lab, size=10, fill=GREY) + 16
    bits = [n for b_, n in ((4, "top"), (8, "bottom"), (16, "left"), (32, "right")) if after & b_]
    strips = (" and in its " + ", ".join(bits[:-1]) + (" and " if len(bits) > 1 else "") + bits[-1] + (" strips" if len(bits) > 1 else " strip")) if bits else ""
    b = svg.para(x, ky + 18, f"(1) Before loading, lane 0 reads nine flags, the tile's own and its neighbours' from the dispatch before; here its own says "
                 f"\"changed\", so the tile is stepped. (3) The band of rows stepped loses one row above and one below per generation, and what the sides do not know "
                 f"moves in a cell at a time (dashed: still exact; grey: not). After {K} generations the tile (white) is exact with {hx - K} cells to spare each "
                 f"side. (4) Flag written: {'changed' if after & 1 else 'unchanged'}, {'live' if after & 2 else 'empty'}{strips}. "
                 f"Checked while drawing: run this way, the kernel's tile equals the host's.", w, size=10)
    return b


# ---- the GPU as a block diagram ------------------------------------------------------------------------

def pipe_w(v):
    return 3.0 + 5.2 * math.log10(v)


def architecture(svg, x, y, w):
    """The GPU of the evaluation machine and its host as a block diagram: the chip to its structure, every
    link as a pipe as wide as the logarithm of its measured rate, and under it the read rate by footprint
    with the memory-bound case."""
    d = measured()
    n_sm = GPU["gpc"] * GPU["tpc"] * GPU["sm_per_tpc"]
    svg.text(x, y + 12, f"Where the cells travel: the {GPU['name']} and its host, with the bandwidth measured on every link", size=12.5, weight="bold")
    yy = svg.para(x, y + 28, f"The chip is drawn to its structure: {GPU['gpc']} clusters (GPC) of {GPU['tpc']} pairs of streaming multiprocessors (SM), "
                  f"{n_sm} SMs of {GPU['cores']} cores, {n_sm * GPU['cores']:,} in all. A pipe's width grows with the logarithm of its measured rate; measured rates are "
                  f"in bold, nominal ones in grey. Orange: the way of one tile through the tile kernel, in and out.", w, size=10.5)
    top = yy + 10
    H = 340
    raw = svg.o.append
    raw('<defs><linearGradient id="pipe" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#9bd9fc"/><stop offset="0.45" stop-color="#56B4E9"/>'
        '<stop offset="1" stop-color="#2a86bf"/></linearGradient><linearGradient id="pipev" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#9bd9fc"/>'
        '<stop offset="0.45" stop-color="#56B4E9"/><stop offset="1" stop-color="#2a86bf"/></linearGradient>'
        '<radialGradient id="die" cx="0.5" cy="0.42" r="0.8"><stop offset="0" stop-color="#1d2733"/><stop offset="1" stop-color="#06080b"/></radialGradient>'
        '<pattern id="grain" width="6" height="6" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="0.55" fill="#ffffff" opacity="0.06"/></pattern>'
        '<filter id="soft" x="-5%" y="-5%" width="110%" height="114%"><feDropShadow dx="0" dy="1.6" stdDeviation="2.2" flood-color="#000000" flood-opacity="0.16"/></filter></defs>')

    def hpipe(x1, x2, cy, v):
        t = pipe_w(v)
        raw(f'<rect x="{x1:.1f}" y="{cy - t / 2:.1f}" width="{x2 - x1:.1f}" height="{t:.1f}" fill="url(#pipe)" stroke="#2a86bf" stroke-width="0.5"/>')
        return t

    def vpipe(cx, y1, y2, v):
        t = pipe_w(v)
        raw(f'<rect x="{cx - t / 2:.1f}" y="{y1:.1f}" width="{t:.1f}" height="{y2 - y1:.1f}" fill="url(#pipev)" stroke="#2a86bf" stroke-width="0.5"/>')
        return t

    def plate(px, py, pw, ph, fill, stroke, rx=5):
        raw(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.1" filter="url(#soft)"/>')

    def chip(px, py, pw, ph):
        raw(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3" fill="url(#die)" stroke="#3a4654" stroke-width="1.2"/>')
        raw(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3" fill="url(#grain)"/>')
        svg.rect(px, py, pw, ph, fill="none", picture=True)

    lab = "#cfd8e2"
    dim = "#8e9bab"
    # ---- the frame of everything: the host, the card with the die and the memory, one SM enlarged ----
    hx0, hw_ = x, 160
    cx0, card_w = hx0 + hw_ + 110, 620
    dx, dy, dw, dh = cx0 + 14, top + 26, 412, H - 40
    cy_link = dy + 30
    # ---- the host ----
    plate(hx0, top + 10, hw_, H - 20, "#f6f6f6", MID)
    svg.text(hx0 + 12, top + 27, "Host", size=11.5, weight="bold")
    px, py, pw_, ph_ = hx0 + 12, top + 36, hw_ - 24, 80
    svg.rect(px, py, pw_, ph_, fill="#ffffff", stroke=INK, sw=1.1, rx=3)
    svg.text(px + 7, py + 14, HOST["cpu"], size=9.5)
    cw_ = 26.0
    gap = (pw_ - 14 - HOST["cores"] * cw_) / (HOST["cores"] - 1)
    for i in range(HOST["cores"]):
        svg.rect(px + 7 + i * (cw_ + gap), py + 21, cw_, cw_, fill="#eef2f6", stroke=INK, sw=0.9, rx=2)
        svg.text(px + 7 + i * (cw_ + gap) + cw_ / 2, py + 37.5, "core", size=9, anchor="middle", fill=GREY)
    svg.rect(px + 7, py + 53, pw_ - 14, 18, fill="#eef2f6", stroke=INK, sw=0.9, rx=2)
    svg.text(px + pw_ / 2, py + 65.5, f"L3 cache: {HOST['l3_mb']} MB", size=9, anchor="middle", fill=GREY)
    # the memory module: a board, its chips, its contacts
    my0 = py + ph_ + 40
    vpipe(px + pw_ / 2, py + ph_, my0, d["host_read"])
    svg.rect(px, my0, pw_, 30, fill="#2f6a4f", stroke="#1f4a37", sw=1, rx=2)
    for i in range(8):
        svg.rect(px + 7 + i * (pw_ - 14) / 8 + 1.5, my0 + 5, (pw_ - 14) / 8 - 3, 14, fill="#15191d", rx=1)
    svg.rect(px + 2, my0 + 24, pw_ - 4, 5, fill="#d9b45a")
    svg.rect(px + pw_ * 0.56, my0 + 23, 3, 7, fill="#f6f6f6")
    svg.text(px, my0 + 44, f"{HOST['ram']}: {HOST['ram_gb']} GB", size=9, fill=GREY)
    svg.text(px, my0 + 62, f"{d['host_read']:.1f} GB/s read", size=10.5, weight="bold")
    svg.text(px, my0 + 75, f"on {d['threads']} cores", size=9.5, fill=INK)
    svg.text(px, my0 + 90, f"{d['host_copy']:.1f} GB/s copy", size=10.5, weight="bold")
    svg.text(px, my0 + 103, "on one core", size=9.5, fill=INK)
    svg.text(px, my0 + 118, f"{HOST['ram_nominal']:.1f} GB/s nominal", size=9.5, fill=GREY)
    # ---- the card ----
    plate(cx0, top, card_w, H, "#fbfbfb", MID, rx=6)
    svg.text(cx0 + 14, top + 17, GPU["name"], size=11.5, weight="bold")
    chip(dx, dy, dw, dh)
    svg.text(dx + 8, dy + 14, f"{GPU['die']} die", size=10.5, weight="bold", fill="#ffffff", halo="#0b0f14")
    svg.text(dx + dw - 8, dy + 14, f"{n_sm * GPU['cores']:,} cores in {n_sm} SMs", size=9.5, anchor="end", fill=dim, halo="#0b0f14")
    # the link, from the processor to the chip's interface
    up, down = max(d["up"], key=lambda r: r[2]), max(d["down"], key=lambda r: r[2])
    s_up, s_down = min(d["up"]), min(d["down"])
    hpipe(px + pw_, dx + 10, cy_link, up[2])
    lx = hx0 + hw_ + 7
    nominal_link = PCIE3_LANE * HOST["link_width"]
    svg.text(lx, cy_link - 23, f"{up[2]:.1f} GB/s up", size=10.5, weight="bold")
    svg.text(lx, cy_link - 10, f"{down[2]:.1f} GB/s down", size=10.5, weight="bold")
    for i, (t_, col) in enumerate(((f"through wgpu, {up[0] >> 20} MiB", INK), (f"{s_up[0] >> 10} KiB: {s_up[1]:.0f} µs up,", INK), (f"{s_down[1]:.0f} µs down", INK),
                                   (f"PCIe ×{HOST['link_width']}, generation {HOST['link_gen']}", GREY), (f"here: {nominal_link:.1f} GB/s nominal", GREY), ("(the card: generation 5)", GREY))):
        svg.text(lx, cy_link + 19 + i * 12, t_, size=9.5, fill=col)
    # the blocks beside the clusters
    gy = dy + 22
    bx = dx + 8
    for name, bw_ in ((GPU["pcie"], 86), ("GigaThread engine", 106), ("AI management", 90), ("optical flow · video", 106)):
        svg.rect(bx, gy, bw_ - 6, 16, fill="#18212b", stroke="#46566a", sw=0.7, rx=2)
        svg.text(bx + (bw_ - 6) / 2, gy + 11.5, name, size=9, anchor="middle", fill=lab, halo="#18212b")
        bx += bw_
    # the clusters: 128 cores an SM, four slices of 32, a dash each; under them its L1
    gw_, gt = 130.0, gy + 26
    sm_w, sm_h, rgap = 56.0, 21.0, 4.0
    sm_at = {}
    for c in range(GPU["gpc"]):
        gx = dx + 8 + c * (gw_ + 3)
        svg.rect(gx, gt, gw_, 14 + GPU["tpc"] * (sm_h + rgap) + 2, fill="#10161d", stroke="#3a4654", sw=0.8, rx=2)
        svg.text(gx + 5, gt + 10.5, f"GPC {c + 1}", size=9, fill=lab, halo="#10161d")
        svg.text(gx + gw_ - 5, gt + 10.5, f"{GPU['tpc'] * GPU['sm_per_tpc']} SMs", size=9, anchor="end", fill=dim, halo="#10161d")
        for t in range(GPU["tpc"]):
            ry = gt + 14 + t * (sm_h + rgap)
            svg.rect(gx + 3, ry - 1.5, gw_ - 6, sm_h + 3, fill="#141c25", stroke="#2c3948", sw=0.5, rx=2)
            for s_ in range(GPU["sm_per_tpc"]):
                sx_ = gx + 5 + s_ * (sm_w + 8)
                sm_at[(c, t, s_)] = (sx_, ry)
                svg.rect(sx_, ry, sm_w, sm_h, fill="#0b1016", stroke="#4d5f74", sw=0.6, rx=1.5)
                rows = "".join(f"M{sx_ + 2.4:.1f},{ry + 3.2 + k_ * 3.4:.1f}h{32 * 1.6:.1f}" for k_ in range(GPU["slices"]))
                raw(f'<path d="{rows}" stroke="#9db4cc" stroke-width="2.2" stroke-dasharray="1.1 0.5" fill="none"/>')
                svg.rect(sx_ + 2.4, ry + sm_h - 4.6, 32 * 1.6, 2.6, fill=SKY)
    clusters_bottom = gt + 14 + GPU["tpc"] * (sm_h + rgap) + 2
    # the L2 and the memory interface
    l2y, l2w = clusters_bottom + 22, 3 * gw_ + 6
    gpc_x = [dx + 8 + c * (gw_ + 3) + gw_ / 2 for c in range(GPU["gpc"])]
    for gx in gpc_x:
        vpipe(gx, clusters_bottom, l2y, d["l2_read"])
    svg.rect(dx + 8, l2y, l2w, 20, fill="#123049", stroke=SKY, sw=1, rx=2)
    svg.path("".join(f"M{dx + 8 + i * l2w / GPU['l2_mb']:.1f},{l2y + 3}v14" for i in range(1, GPU["l2_mb"])), stroke=SKY, sw=0.5, opacity=0.55)
    name = f"L2 cache: {GPU['l2_mb']} MB"
    svg.text(dx + 14, l2y + 14, name, size=10, weight="bold", fill="#ffffff", halo="#123049")
    svg.text(dx + 14 + dd.text_width(name, 10, True) + 14, l2y + 14, f"{tb(d['l2_read'])} read · {tb(d['l2_copy'])} copy", size=10, fill="#ffffff", halo="#123049")
    my_ = l2y + 34
    xi = dx + 8 + l2w - 44
    vpipe(xi, l2y + 20, my_, d["vram_read"])
    svg.rect(dx + 8, my_, l2w, 16, fill="#18212b", stroke="#46566a", sw=0.7, rx=2)
    svg.text(dx + 14, my_ + 11.5, f"memory interface: {GPU['bus_bits']} bits of GDDR7", size=9.5, fill=lab, halo="#18212b")
    bus_y = my_ + 8
    # the memory: a square a gigabyte, the bus straight into it
    vx = dx + dw + 84
    vw_ = cx0 + card_w - 14 - vx
    vy = top + 84
    vh = dy + dh - vy
    t_bus = hpipe(dx + 8 + l2w, vx + 2, bus_y, d["vram_read"])
    svg.rect(vx, vy, vw_, vh, fill="#e3f1fb", stroke=SKY, sw=1.2, rx=3)
    svg.text(vx + 8, vy + 16, "GDDR7", size=11, weight="bold", halo="#e3f1fb")
    svg.text(vx + vw_ - 8, vy + 16, f"{GPU['vram_gb']} GB", size=10.5, anchor="end", halo="#e3f1fb")
    cols_, rows_ = 2, GPU["vram_gb"] // 2
    gcw = (vw_ - 16 - 4) / cols_
    gch = (bus_y - t_bus / 2 - 8 - (vy + 26)) / rows_
    for i in range(GPU["vram_gb"]):
        gx_, gy_ = vx + 8 + (i % cols_) * (gcw + 4), vy + 26 + (i // cols_) * gch
        svg.rect(gx_, gy_, gcw, gch - 3, fill="#bcdcf3", stroke=SKY, sw=0.7, rx=1.5)
        svg.path("".join(f"M{gx_ + 3:.1f},{gy_ + 3.5 + k_ * 3.2:.1f}h{gcw - 6:.1f}" for k_ in range(int((gch - 8) / 3.2))), stroke="#ffffff", sw=1.1, opacity=0.75)
    svg.text(vx + vw_ / 2, vy + vh - 6, "a square: 1 GB", size=9, anchor="middle", fill=GREY, halo="#e3f1fb")
    svg.text(vx, vy - 20, f"{GPU['bus_bits']} pins × {GPU['gbps']} Gbps", size=9.5, fill=GREY)
    svg.text(vx, vy - 8, f"= {d['nominal']:.0f} GB/s nominal", size=9.5, fill=GREY)
    svg.text(vx - 6, bus_y - t_bus / 2 - 18, f"{d['vram_read']:.0f} GB/s read", size=10, weight="bold", anchor="end")
    svg.text(vx - 6, bus_y - t_bus / 2 - 6, f"{d['vram_copy']:.0f} GB/s copy", size=10, weight="bold", anchor="end")
    # ---- one SM, enlarged ----
    zx = cx0 + card_w + 26
    zw_ = x + w - zx
    zy, zh = top, H
    src = sm_at[(GPU["gpc"] - 1, 0, 1)]
    turn = dx + dw + 10
    svg.path(f"M{src[0] + sm_w + 1:.1f},{src[1] + sm_h / 2:.1f}H{turn:.1f}V{top + 9:.1f}H{zx - 12:.1f}V{zy + 40:.1f}H{zx:.1f}", stroke="#8a8a8a", sw=0.9)
    svg.rect(src[0] - 1, src[1] - 1, sm_w + 2, sm_h + 2, stroke="#ffffff", sw=1.2)
    svg.text(zx, zy + 12, f"One SM of {n_sm}", size=11.5, weight="bold")
    raw(f'<rect x="{zx:.1f}" y="{zy + 22:.1f}" width="{zw_:.1f}" height="{zh - 22:.1f}" rx="3" fill="url(#die)" stroke="#3a4654" stroke-width="1.2" filter="url(#soft)"/>')
    raw(f'<rect x="{zx:.1f}" y="{zy + 22:.1f}" width="{zw_:.1f}" height="{zh - 22:.1f}" rx="3" fill="url(#grain)"/>')
    svg.rect(zx, zy + 22, zw_, zh - 22, fill="none", picture=True)
    slw = (zw_ - 14) / GPU["slices"]
    for k_ in range(GPU["slices"]):
        sx_, sy_ = zx + 7 + k_ * slw, zy + 30
        svg.rect(sx_, sy_, slw - 4, 150, fill="#10161d", stroke="#3a4654", sw=0.7, rx=2)
        for i, name in enumerate(("warp sched.", "registers")):
            svg.rect(sx_ + 3, sy_ + 4 + i * 16, slw - 10, 13, fill="#18212b", stroke="#46566a", sw=0.6, rx=1.5)
            svg.text(sx_ + (slw - 4) / 2, sy_ + 13.5 + i * 16, name, size=9, anchor="middle", fill=lab, halo="#18212b")
        cs = (slw - 12) / 4
        for i in range(32):
            svg.rect(sx_ + 4 + (i % 4) * cs, sy_ + 38 + (i // 4) * (cs * 0.74), cs - 1.2, cs * 0.74 - 1.2, fill="#9db4cc", rx=0.8)
        ly_ = sy_ + 38 + 8 * cs * 0.74 + 3
        svg.text(sx_ + (slw - 4) / 2, ly_ + 9, "32 cores", size=9, anchor="middle", fill=lab, halo="#10161d")
        for i, name in enumerate(("load/store", "tensor")):
            svg.rect(sx_ + 3, ly_ + 15 + i * 15, slw - 10, 12, fill="#18212b", stroke="#46566a", sw=0.6, rx=1.5)
            svg.text(sx_ + (slw - 4) / 2, ly_ + 24 + i * 15, name, size=9, anchor="middle", fill=lab if i == 0 else "#7d8896", halo="#18212b")
        vpipe(sx_ + (slw - 4) / 2, sy_ + 150, zy + 200, d["shared"] / n_sm)
    l1y, l1w = zy + 200, zw_ - 14
    svg.rect(zx + 7, l1y, l1w, 24, fill="#123049", stroke=SKY, sw=1, rx=2)
    life_b, h32_b = 2 * 4 * 80 * 4, 2 * 4 * 80 * 4 * 5
    svg.rect(zx + 7, l1y, l1w * h32_b / (GPU["l1_kb"] * 1024), 24, stroke=VERM, sw=1.2, dash="3 2")
    svg.rect(zx + 7, l1y, l1w * life_b / (GPU["l1_kb"] * 1024), 24, fill=VERM)
    svg.text(zx + 7 + l1w - 5, l1y + 15.5, f"L1 and shared memory: {GPU['l1_kb']} KB", size=9.5, anchor="end", fill="#ffffff", halo="#123049")
    svg.text(zx + 7, l1y + 39, f"{d['shared'] / n_sm:.0f} GB/s from workgroup memory", size=10.5, weight="bold", fill="#ffffff", halo="#0b0f14")
    svg.text(zx + 7, l1y + 52, f"({tb(d['shared'])} on {n_sm} SMs); global, in L1: {tb(d['l1_read'])}", size=9.5, fill=lab, halo="#0b0f14")
    svg.rect(zx + 7, l1y + 62, 9, 9, fill=VERM)
    svg.text(zx + 20, l1y + 70, f"a workgroup's two arrays, to scale: {life_b / 1024:.1f} KB", size=9.5, fill=lab, halo="#0b0f14")
    svg.text(zx + 20, l1y + 82, f"for Life, {h32_b / 1024:.1f} KB (dashed) for 32 states", size=9.5, fill=lab, halo="#0b0f14")
    svg.text(zx + 20, l1y + 94, f"its {4 * 80} lanes run as {4 * 80 // 32} warps of 32", size=9.5, fill=lab, halo="#0b0f14")
    # a tile's way: from the memory over the bus and the L2 into an SM, sixteen generations there, and back
    gx = gpc_x[-1]
    ysm = src[1] + sm_h / 2
    way = [(vx + 9, bus_y), (xi, bus_y), (xi, l2y + 10), (gx, l2y + 10), (gx, ysm), (src[0] + 5, ysm)]
    for pts, off in ((way, -2.4), (way[::-1], 2.4)):
        svg.path("M" + " L".join(f"{a + off:.1f},{b + off:.1f}" for a, b in pts), stroke=VERM, sw=1.5, arrow=True)
    # the sixteen generations: a turn of five sixths of a circle, clockwise, with its head drawn by hand (a
    # marker's head is as large as the whole turn)
    lcx, lcy, lr = zx + 14.0, l1y + 110.0, 6.2
    a0, a1 = math.radians(-60), math.radians(240)
    p0 = (lcx + lr * math.cos(a0), lcy + lr * math.sin(a0))
    p1 = (lcx + lr * math.cos(a1), lcy + lr * math.sin(a1))
    tan = (-math.sin(a1), math.cos(a1))
    nor = (-tan[1], tan[0])
    svg.path(f"M{p0[0]:.2f},{p0[1]:.2f}A{lr},{lr} 0 1 1 {p1[0]:.2f},{p1[1]:.2f}", stroke=VERM, sw=1.6)
    head = [(p1[0] + 4.6 * tan[0], p1[1] + 4.6 * tan[1]), (p1[0] + 2.9 * nor[0], p1[1] + 2.9 * nor[1]), (p1[0] - 2.9 * nor[0], p1[1] - 2.9 * nor[1])]
    svg.path("M" + " L".join(f"{a:.2f},{b:.2f}" for a, b in head) + "Z", stroke=None, fill=VERM)
    svg.text(zx + 30, l1y + 113.5, f"{K} generations here; then the tile goes back", size=9.5, fill=lab, halo="#0b0f14")
    bottom = top + H
    # ---- under it: the read rate by footprint, and the memory-bound case ----
    ch_y = bottom + 34
    cw2, chh = 430.0, 120.0
    svg.text(x, ch_y - 12, "Read and copy rate by how much memory a sweep covers: the caches show where the chip has them", size=11, weight="bold")
    x = x + 14                           # room for the unit on the top tick
    X = dd.Log(12 << 10, 1500 << 20, x + 52, x + 52 + cw2)
    Y = dd.Log(55, 14000, ch_y + chh, ch_y)
    svg.rect(x + 52, ch_y, cw2, chh, fill="#f6f6f6")
    dd.log_grid(svg, Y, x + 52, x + 52 + cw2, vertical=False)
    for v in (100, 1000, 10000):
        svg.text(x + 46, Y(v) + 3.5, f"{v:,}" + (" GB/s" if v == 10000 else ""), size=9.5, anchor="end", fill=GREY)
    for f_, name in ((16 << 10, "16 KiB"), (1 << 20, "1 MiB"), (64 << 20, "64 MiB"), (1 << 30, "1 GiB")):
        svg.line(X(f_), ch_y + chh, X(f_), ch_y + chh + 4, stroke=MID, sw=0.8, check=False)
        svg.text(X(f_), ch_y + chh + 15, name, size=9.5, anchor="middle", fill=GREY)
    for f_, name in ((GPU["l1_kb"] << 10, f"L1: {GPU['l1_kb']} KB"), (GPU["l2_mb"] << 20, f"L2: {GPU['l2_mb']} MB")):
        svg.line(X(f_), ch_y, X(f_), ch_y + chh, stroke=INK, sw=0.9, dash="4 3", check=False)
        svg.text(X(f_) + 4, ch_y + 11, name, size=9.5, fill=INK, halo="#f6f6f6")
    svg.line(x + 52, Y(d["nominal"]), x + 52 + cw2, Y(d["nominal"]), stroke=GREY, sw=0.9, dash="2 2", check=False)
    svg.text(x + 56, Y(d["nominal"]) - 4, f"the bus, nominal: {d['nominal']:.0f} GB/s", size=9.5, fill=GREY, halo="#f6f6f6")
    for pts, col, name in ((d["copies"], "#2f8fc9", "copy"), (d["reads"], SKY, "read")):
        pts = [(f_ * (2 if name == "copy" else 1), v) for f_, v in pts]
        svg.path("M" + " L".join(f"{X(f_):.1f},{Y(v):.1f}" for f_, v in pts), stroke=col, sw=1.6, dash="4 2" if name == "copy" else None)
        for f_, v in pts:
            svg.circle(X(f_), Y(v), 2.2, fill=col)
    svg.text(X(48 << 10), Y(d["l1_read"]) - 7, "read", size=10, fill=SKY, halo="#f6f6f6")
    svg.text(X(40 << 10), Y(2700) + 13, "copy (both buffers)", size=10, fill="#2f8fc9", halo="#f6f6f6")
    need = d["plain_rate"] * d["plain_bytes"] / 1e9
    tile_need = d["h_tile"] * d["tile_bytes"] / 1e9
    tile_mib = 2 * 8192 * 8192 * 5 / 8 / 2 ** 20
    px2 = X(2 * d["plain_mib"] << 20)
    svg.circle(px2, Y(need), 4.5, fill=VERM)
    svg.text(px2 - 8, Y(need) + 14, f"the plain kernel: {need:.0f} GB/s", size=10, anchor="end", fill=VERM, halo="#f6f6f6")
    tx2 = X(tile_mib * 2 ** 20)
    svg.circle(tx2, Y(tile_need), 4.5, fill="#f6f6f6", stroke=VERM, sw=1.8)
    svg.text(tx2 + 9, Y(tile_need) + 3.5, f"the tile kernel: {tile_need:.0f} GB/s", size=10, fill=VERM, halo="#f6f6f6")
    # the case in words
    tx_ = x + 52 + cw2 + 30
    tw_ = x - 14 + w - tx_
    b = svg.para(tx_, ch_y + 2, f"The memory-bound case. The plain kernel for [[Hutton32b]] reads and writes five bits per cell-update, {d['plain_bytes']:.2f} bytes. On "
                 f"32,768² cells ({2 * d['plain_mib']:,} MiB in its two buffers, far beyond the L2) it runs at {sci(d['plain_rate'])} cell-updates a second: {need:.0f} GB/s, "
                 f"{100 * need / d['vram_copy']:.0f} % of what the bus copies and {100 * need / d['nominal']:.0f} % of its nominal rate. With all {d['gates']} gates taken out it "
                 f"runs at {sci(d['identity_rate'])}: no smaller circuit can make it faster.", tw_, size=10.5, fill=INK)
    b = svg.para(tx_, b + 6, f"The way out is to move less. The tile kernel loads a tile once and steps it {K} generations in the SM's shared memory: "
                 f"{d['tile_bytes']:.2f} bytes per cell-update, {tile_need:.0f} GB/s at {sci(d['h_tile'])} cell-updates a second on [[Hutton32]] at 8,192², "
                 f"{d['h_tile'] / d['h_plain']:.1f} times the plain kernel there and far below the bus. Rates: `gpu-mem` on this machine, a sweep that reads a byte again "
                 f"only after every other byte of its footprint; the chip's structure and cache sizes from its published description.", tw_, size=10.5, fill=INK)
    return max(b, ch_y + chh + 22)


# ---- the panel -------------------------------------------------------------------------------------------

def panel(svg, y):
    """Panel 4 at `y`: the map of the epoch, the workgroup beside it, the GPU under both. Returns its bottom."""
    y = dd.section(svg, y, 4, "The GPU's active tiles",
                   f"{U['copies']} × {U['copies']} Unit Life Cells, {N} dispatches of {K} generations from generation {dd.thousands(AT)}",
                   [("partial", "derived from the cells, checked against the GPU's record")])
    top = y + 6
    S = 440
    vals = draw_map(svg, svg.M, top, S, lambda tx, ty: STEPS.get((tx, ty), 0) / N)
    scale(svg, svg.M, top, S, vals)
    ly0 = ly = top + S + 14
    end = legend_chips(svg, svg.M + 6, ly, [(True, m / N, str(m)) for m in (1, 4, 8, 16, 24, N)])
    ly = svg.para(end + 4, ly + 9, f"dispatches of {N} that stepped the tile: its border; faint fill: stepped at least once", S - (end + 4 - svg.M), size=10)
    nb = numbers()
    y1 = svg.para(svg.M, max(ly, ly0 + 34) + 10, f"[[GPU tiles]]: tiles of {TW}×{TH} cells (faint lines; on the scale a small tick is a tile's width, a number a Unit Life Cell's), "
                  f"each dispatch advancing a tile {K} generations at once. A tile is stepped "
                  f"only if it, or a neighbour's strip of {K} cells facing it, changed in the dispatch before; otherwise everything that can reach it repeats, and it "
                  f"already holds the result. {nb['stepped_lo']}–{nb['stepped_hi']} of the frame's {dd.thousands(nb['frame'])} tiles are stepped per dispatch, "
                  f"{nb['every']} of them every time: the guns and signals inside the cells and the gliders they send out.", S, size=10.5)
    fx = svg.M + S + 28
    bottom = max(y1, workgroup(svg, fx, top, svg.W - svg.M - fx, y1 - top))
    return architecture(svg, svg.M, bottom + 26, svg.W - 2 * svg.M)
