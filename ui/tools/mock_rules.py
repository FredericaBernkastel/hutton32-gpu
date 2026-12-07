"""The drawing of the Rules window in ui/spec.html, in three states, made of the kit's pieces.

    python ui/tools/mock_rules.py      # rewrites the drawing between its markers in the section `s-rules`

The window is a panel over the universe, which plays on beneath it, as the settings window is (mock_settings.py): at its
left a field that finds rules by name and the list of every rule the library holds, a group a folder; at its right the
page of the rule chosen: the rule as it was written, what it amounts to, and its circuit where ghl has one. Three
states are drawn, one a figure:

  1. at rest, on Hutton32b, which ghl knows by name: its table as ghl holds it, its circuit of 317 gates;
  2. on B3/S23, Life, written in B/S notation: no table file, and the adder tree ghl builds for it, 40 gates;
  3. while a search runs: "loop" typed, the list narrowed to the self-reproducing loops, Langtons-Loops chosen: a
     table of Golly's and its circuit of some 760 gates, the largest the library embeds, drawn in full.

ghl embeds a circuit only where it outran the lookups on a platform, so the library's largest is whichever won.

Nothing on the page is typed. What the drawing is made from:

    the rule files                  Golly's own folder (beside $BGOLLY, or its default install), research/rules and
                                    research/rules/golly-3.2, and the four tables of von Neumann's family that ghl
                                    holds (ghl/src/rule/generated): the list, each file's text, and its statistics,
                                    counted from the text
    ghl/src/rule/generated          every netlist ghl embeds (tables/ and the family's beside it), as mock_vis.py
                                    reads them for its own drawings, and their layout (mock_vis.gallery_layout,
                                    kept in research/out/gallery)
    research/out/figparts           the universe under the window, as in the settings window's drawing
    research/out/visdump/netlists   what ghl builds rather than embeds: Life's adder tree as a netlist, and how each
                                    platform computes each rule drawn, Rule::forms (`cargo run --release --manifest-path
                                    ui/tools/visdump/Cargo.toml --target-dir target/visdump -- netlists`)

A circuit of thousands of gates is drawn as a picture (PNG), its wires and gates rasterised here; a smaller one as SVG.
"""
import json
import struct
import zlib
import html
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import icons  # noqa: E402,F401
import kit  # noqa: E402
import mock_settings as ms  # noqa: E402
import mock_vis as mv  # noqa: E402
from kit import ic  # noqa: E402

SPEC = os.path.join(ROOT, "ui", "spec.html")
BEGIN, END = "<!-- mock_rules: begin -->", "<!-- mock_rules: end -->"
FW, FH = ms.FW, ms.FH
PANEL = ms.PANEL               # the window: where the settings window is
LEFT = 320                     # the column of the field and the list
GOLLY = os.path.join(os.path.dirname(os.environ["BGOLLY"]), "Rules") if os.environ.get("BGOLLY") else r"C:\Program Files\golly-5.1-win-64bit\Rules"
FOLDERS = (("Golly's rules", GOLLY), ("research/rules", os.path.join(ROOT, "research", "rules")),
           ("research/rules/golly-3.2", os.path.join(ROOT, "research", "rules", "golly-3.2")))
FAMILY = (("Hutton32", "Hutton32.table"), ("Hutton32b", "Hutton32b.rule"), ("Nobili32", "Nobili32.table"), ("JvN29", "JvN29.table"))
CELLS = {"vonNeumann": 5, "Moore": 9, "hexagonal": 7, "oneDimensional": 3}
NBHD = {"vonNeumann": "von Neumann", "Moore": "Moore", "hexagonal": "hexagonal", "oneDimensional": "one-dimensional"}
TABLE_MAX = 1 << 26            # ghl tabulates a rule of up to 2^26 neighbourhoods (ghl::rule, table_circuits)
LINE = 15                      # the height of a line of the text, px
DUMP = os.path.join(ROOT, "research", "out", "visdump", "netlists")
LIFE = "B3/S23"
RASTER = 6000                  # wire segments past which a circuit is drawn as a picture


# ---- what the drawing is made from -----------------------------------------------------------------------------------
def circuits():
    """Every netlist ghl embeds, by the rule's name: its facts and the path of its file."""
    out = {}
    files = [os.path.join(mv.GALLERY, f + ".netlist") for f in mv.FAMILY]
    files += [os.path.join(mv.GALLERY, "tables", f) for f in os.listdir(os.path.join(mv.GALLERY, "tables")) if f.endswith(".netlist")]
    files.append(os.path.join(DUMP, "B3-S23.netlist"))
    for p in files:
        info, ins, gates, outs = mv.netlist_of(p)
        out[info["name"]] = dict(info, path=p, ins=ins, gates_list=gates, outs=outs, gates=len(gates))
    return out


def forms():
    """How each platform computes each rule drawn, as ghl says (Rule::forms), dumped by visdump."""
    return json.load(open(os.path.join(DUMP, "forms.json"), encoding="utf-8"))


def notation_text(name):
    """A Life-like rule written in B/S notation: no file, the notation itself, and what it amounts to."""
    m = re.fullmatch(r"B(\d*)/S(\d*)", name)
    born, keeps = m[1], m[2]
    words = lambda d: " or ".join(", ".join(d[:-1]).split(", ") + [d[-1]]) if len(d) > 1 else d  # noqa: E731
    return dict(name=name, kind="notation", lines=1, text=[name], about=[f"Life-like, in B/S notation: a cell is born with {words(born)} live neighbours "
                f"and survives with {words(keeps)}; written as a name, not a file"], states=2, nbhd="Moore", entries=2 ** 9, transitions=0, variables=0, nodes=0,
                born=born, keeps=keeps)


def rule_text(path):
    """A rule file as it is written, and what it amounts to, counted from the text."""
    text = open(path, encoding="utf-8", errors="replace").read().replace("\r\n", "\n")
    lines = text.rstrip("\n").split("\n")
    name = os.path.splitext(os.path.basename(path))[0]
    st = dict(lines=len(lines), kind=None, about=[])
    if path.endswith(".table"):
        st["kind"] = "table"
    for k, line in enumerate(lines):
        t = line.strip()
        if t.startswith("@RULE"):
            name = t.split(None, 1)[1].strip() if len(t.split()) > 1 else name
            # the words under the name, before the first section: what the file says the rule is
            for u in lines[k + 1:]:
                if u.strip().startswith("@"):
                    break
                if u.strip():
                    st["about"].append(u.strip())
        elif t == "@TABLE":
            st["table"] = True
        elif t == "@TREE":
            st["tree"] = True
    sec = None
    tr = var = nodes = 0
    for line in lines:
        t = line.split("#", 1)[0].strip()
        if t.startswith("@"):
            sec = t.split()[0]
            continue
        if not t or (sec not in ("@TABLE", "@TREE") and not path.endswith(".table")):
            continue
        if ":" in t and re.match(r"(n_states|neighborhood|symmetries)\s*:", t):
            key, val = [x.strip() for x in t.split(":", 1)]
            st[key] = val
        elif re.match(r"(num_states|num_neighbors|num_nodes)\s*=", t):
            key, val = [x.strip() for x in t.split("=", 1)]
            st[key] = val
        elif t.startswith("var "):
            var += 1
        elif sec == "@TREE":
            nodes += 1
        else:
            tr += 1
    st.update(name=name, transitions=tr, variables=var, nodes=nodes, colours=any(x.strip() == "@COLORS" for x in lines),
              icons=any(x.strip() == "@ICONS" for x in lines), text=lines)
    # a file of Golly's may give the rule both as a table and as a tree: it is a table, with a tree beside it
    if path.endswith(".table") or st.get("table"):
        st["kind"] = "table"
    elif st.get("tree"):
        st["kind"] = "tree"
    if st["kind"] == "tree":
        st["states"] = int(st.get("num_states", 0))
        n = int(st.get("num_neighbors", 8))
        st["nbhd"] = {4: "vonNeumann", 8: "Moore", 6: "hexagonal", 2: "oneDimensional"}.get(n, "Moore")
    else:
        st["states"] = int(st.get("n_states", 0))
        st["nbhd"] = st.get("neighborhood", "Moore")
    st["entries"] = st["states"] ** CELLS.get(st["nbhd"], 9) if st["states"] else 0
    return st


def library():
    """The list: von Neumann's family as ghl holds it, then every folder of rules in its order, a rule once."""
    groups, seen = [], set()
    fam = [(LIFE, None)]
    seen.add(LIFE.lower())
    for name, f in FAMILY:
        fam.append((name, os.path.join(mv.GALLERY, f)))
        seen.add(name.lower())
    groups.append(("In ghl, by name", fam))
    for title, d in FOLDERS:
        if not os.path.isdir(d):
            continue
        rows = []
        for f in sorted(os.listdir(d), key=str.lower):
            stem, ext = os.path.splitext(f)
            if ext not in (".rule", ".table", ".tree") or stem.lower() in seen:
                continue
            seen.add(stem.lower())
            rows.append((stem, os.path.join(d, f)))
        if rows:
            groups.append((title, rows))
    return groups


# ---- the drawing ---------------------------------------------------------------------------------------------------
def esc(t):
    return html.escape(str(t), quote=False)


def nbytes(n):
    for unit, k in (("GiB", 30), ("MiB", 20), ("KiB", 10)):
        if n >= 1 << k:
            return f"{n / (1 << k):.1f} {unit}"
    return f"{n} bytes"


def head():
    ctl = "".join(f'<i data-act="{a}">{ic(icons.of_action(a))}</i>' for a in kit.PANEL_BUTTONS[1:])
    return f'<div class="r-hd"><div class="k-head">{ic("file-code")}RULES</div><span class="k-ctl">{ctl}</span></div>'


def find(q, found, n=None):
    cl = f'<span class="cl">{n}</span>' if n else ""
    if q:
        field = (f'<div class="k-input k-large is-caret k-focus" data-item="rules.find">{ic("list-filter")}<span>{esc(q)}</span>'
                 f'<small>{found} left</small><i>{ic("x")}</i></div>')
    else:
        field = f'<div class="k-input k-large" data-item="rules.find">{ic("list-filter")}<span data-hint="Find a rule by its name"></span></div>'
    return f'<div class="r-find">{cl}{field}</div>'


def rows_of(groups, chosen, circ, kinds, q="", room=36):
    """The list's rows: a group a folder with its count, a row a rule, its gates or its form at the right. Only the
    rows the list's height holds are drawn, the chosen one among them; the rest are scrolled past."""
    out = []
    for title, rules in groups:
        rules = [r for r in rules if q in r[0].lower()]
        if not rules:
            continue
        out.append(("group", title, len(rules)))
        for name, path in rules:
            c = circ.get(name)
            out.append(("rule", name, f"{c['gates']:,} gates" if c else kinds.get(name, ""), bool(c), name == chosen))
    at = next(i for i, r in enumerate(out) if r[0] == "rule" and r[4])
    lo = max(0, min(len(out) - room, at - room // 3))
    shown = out[lo:lo + room]
    html_ = []
    for r in shown:
        if r[0] == "group":
            html_.append(f'<div class="r-grp">{ic("chevron-down")}<span>{esc(r[1])}</span><small>{r[2]}</small></div>')
        else:
            _, name, right, has, on = r
            html_.append(f'<div{" class=\"is-on\"" if on else ""}><i></i>{ic("circuit-board" if has else "square-function")}<span>{esc(name)}</span><small>{esc(right)}</small></div>')
    return "".join(html_), (lo / len(out), len(shown) / len(out)), len(out)


def colour_line(line, kind):
    """A line of a rule file in the colours of what it is: a comment, a keyword or section, a variable, a transition."""
    body, _, note = line.partition("#")
    t = body.strip()
    if not t and note:
        return f'<span class="c-note">{esc(line)}</span>'
    if t.startswith("@"):
        out = f'<span class="c-sec">{esc(body)}</span>'
    elif re.match(r"(n_states|neighborhood|symmetries)\s*:|(num_states|num_neighbors|num_nodes)\s*=", t):
        k, sep, v = re.split(r"([:=])", body, maxsplit=1) if re.search(r"[:=]", body) else (body, "", "")
        out = f'<span class="c-key">{esc(k)}{esc(sep)}</span><span class="c-val">{esc(v)}</span>'
    elif t.startswith("var "):
        out = f'<span class="c-var">{esc(body)}</span>'
    elif kind and t:
        out = f'<span class="c-tr">{esc(body)}</span>'
    else:
        out = f'<span class="c-txt">{esc(body)}</span>'
    return out + (f'<span class="c-note">#{esc(note)}</span>' if note else "")


def written(st, room, n=None):
    lines = st["text"][:room]
    rows = []
    in_rule = False
    for k, line in enumerate(lines, 1):
        t = line.strip()
        if t in ("@TABLE", "@TREE"):
            in_rule = True
        elif t.startswith("@"):
            in_rule = False
        rows.append(f'<div><b>{k}</b><code>{colour_line(line, in_rule) or "&nbsp;"}</code></div>')
    frac = min(1, room / st["lines"])
    cl = f'<span class="cl">{n}</span>' if n else ""
    return (f'<div class="r-code" data-item="rules.code">{cl}<div class="r-sub"><span class="k-label">As written</span><small>{st["lines"]:,} lines</small></div>'
            f'<div class="r-lines">{"".join(rows)}<i class="k-scroll" style="top:0;height:{frac * 100:.1f}%"></i></div></div>')


def kv(rows):
    return "".join(f'<span>{esc(a)}</span><b>{b}</b>' for a, b in rows)


def form_words(f):
    """A platform's form as the strip and the readout say it: network, N gates · LUT · rule tree."""
    return f"network, {f['gates']:,} gates" if f["form"] == "network" else {"lut": "LUT", "tree": "rule tree"}[f["form"]]


def amounts(st, c, fm, n=None, nf=None):
    cells = CELLS.get(st["nbhd"], 9)
    rows = [("states", f"{st['states']}"), ("neighbourhood", f"{NBHD.get(st['nbhd'], st['nbhd'])}, {cells} cells")]
    if st["kind"] == "table":
        rows += [("symmetries", esc(st.get("symmetries", "none"))), ("transitions as written", f"{st['transitions']:,}"), ("variables", f"{st['variables']:,}")]
    if st["kind"] == "notation":
        rows += [("born with", f"{', '.join(st['born'])} live neighbours"), ("survives with", f"{', '.join(st['keeps'])}")]
    if st.get("tree"):
        rows += [("nodes of its tree" if st["kind"] == "table" else "nodes of the tree", f"{st['nodes']:,}")]
    e = st["entries"]
    rows.append(("its LUT", f"{e:,} entries, {nbytes(e)}" if e <= TABLE_MAX else f"{e:,} entries: more than ghl tabulates"))
    if c:
        b = c["by"]
        rows += [("circuit", f"{c['gates']:,} gates, depth {c['depth']}"), ("by kind", f"AND {b['AND']:,} · OR {b['OR']:,} · XOR {b['XOR']:,} · NOT {b['NOT']:,}")]
    else:
        rows.append(("circuit", "none embedded"))
    cl = f'<span class="cl">{n}</span>' if n else ""
    clf = f'<span class="cl">{nf}</span>' if nf else ""
    why = lambda r: f'<small class="r-why">{esc(r)}</small>' if r else ""  # noqa: E731
    form = (f'<div class="r-form" data-item="run.form">{clf}<span class="k-label">How it is computed</span>'
            f'<div class="r-kv">{kv([("on the CPU", form_words(fm["cpu"]) + why(fm["cpu"].get("reason"))), ("on the GPU", form_words(fm["gpu"]) + why(fm["gpu"].get("reason")))])}</div></div>')
    proof = f'<p class="k-body r-proof">{esc(c["proof"])}.</p>' if c else ""
    return (f'<div class="r-stats" data-item="rules.stats">{cl}<div class="r-sub"><span class="k-label">What it amounts to</span></div>'
            f'<div class="r-kv">{kv(rows)}</div>{proof}{form}</div>')


def png_rgba(w, h, px):
    raw = b"".join(b"\x00" + bytes(px[y * w * 4:(y + 1) * w * 4]) for y in range(h))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)  # noqa: E731
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 9)) + ch(b"IEND", b"")


def circuit_png(c, w, h, k=2):
    """The network in full as a picture of `k` times w x h pixels: every wire's curve sampled half a pixel apart, its
    light added where wires pass one over another; the gates over them, a pixel and a half across."""
    raw = open(c["path"], "rb").read()
    lay = mv.gallery_layout(c["ins"], c["gates_list"], c["outs"], raw)
    W, H = w * k, h * k
    s = min(W / mv.GW, H / mv.GH)
    ox, oy = (W - mv.GW * s) / 2, (H - mv.GH * s) / 2
    acc = [0.0] * (W * H)
    a = max(.10, min(.5, 30 / max(1, len(lay["wires"])) ** .5))
    for _, xa, ya, xb, yb in lay["wires"]:
        xa, ya, xb, yb = ox + xa * s, oy + ya * s, ox + xb * s, oy + yb * s
        m = (xb - xa) / 2
        n = max(2, int(2 * (abs(xb - xa) + abs(yb - ya))))
        for i in range(n + 1):
            t = i / n
            u = 1 - t
            x = u * u * u * xa + 3 * u * u * t * (xa + m) + 3 * u * t * t * (xb - m) + t * t * t * xb
            y = u * u * u * ya + 3 * u * u * t * ya + 3 * u * t * t * yb + t * t * t * yb
            xi, yi = int(x), int(y)
            if 0 <= xi < W and 0 <= yi < H:
                acc[yi * W + xi] += a
    glow, hot = (0xC6, 0xDB, 0xE0), (0xDA, 0x8B, 0x64)
    px = bytearray(W * H * 4)
    for i, v in enumerate(acc):
        if v:
            px[4 * i:4 * i + 4] = bytes((*glow, min(255, int(255 * v))))
    r = max(1, round(.75 * k))
    for x, y in lay["pos"]:
        xi, yi = int(ox + x * s), int(oy + y * s)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if 0 <= xi + dx < W and 0 <= yi + dy < H:
                    j = 4 * ((yi + dy) * W + xi + dx)
                    px[j:j + 4] = bytes((*hot, 255))
    return f'<img alt="" src="data:image/png;base64,{__import__("base64").b64encode(png_rgba(W, H, px)).decode()}" style="display:block;width:{w}px;height:{h}px">'


def circuit_svg(c, w, h):
    """The network in full from its layout, scaled to w x h: wires faint, the fainter the more of them; gates in their
    shapes, at least a pixel and a half across."""
    raw = open(c["path"], "rb").read()
    lay = mv.gallery_layout(c["ins"], c["gates_list"], c["outs"], raw)
    s = min(w / mv.GW, h / mv.GH)
    d = []
    for _, xa, ya, xb, yb in lay["wires"]:
        m = (xb - xa) / 2
        d.append(f"M{xa:.0f},{ya:.0f}C{xa + m:.0f},{ya:.0f} {xb - m:.0f},{yb:.0f} {xb:.0f},{yb:.0f}")
    op_of = [op for _, op, _ in c["gates_list"]]
    gap = 5.4 if c["gates"] < 400 else 2.4 if c["gates"] < 1500 else 1.2
    r = max(gap * .45, 1.6 / s)
    shapes = {"AND": [], "OR": [], "XOR": [], "NOT": []}
    for (x, y), op in zip(lay["pos"], op_of):
        if op == "AND":
            shapes[op].append(f"M{x - r:.1f},{y:.1f}a{r:.1f},{r:.1f} 0 1,0 {2 * r:.1f},0a{r:.1f},{r:.1f} 0 1,0 {-2 * r:.1f},0z")
        elif op == "NOT":
            q = r * .6
            shapes[op].append(f"M{x - q:.1f},{y:.1f}a{q:.1f},{q:.1f} 0 1,0 {2 * q:.1f},0a{q:.1f},{q:.1f} 0 1,0 {-2 * q:.1f},0z")
        elif op == "OR":
            shapes[op].append(f"M{x - r * .9:.1f},{y - r * .9:.1f}h{r * 1.8:.1f}v{r * 1.8:.1f}h{-r * 1.8:.1f}z")
        else:
            q = r * 1.3
            shapes[op].append(f"M{x:.1f},{y - q:.1f}l{q:.1f},{q:.1f}l{-q:.1f},{q:.1f}l{-q:.1f},{-q:.1f}z")
    alpha = max(.12, min(.6, 40 / max(1, len(lay["wires"])) ** .5))
    ins = "".join(f'<path class="k-g-tick" d="M{14:.0f},{y:.0f}h12"/>' for y in lay["in_y"])
    outs = "".join(f'<path class="k-g-tick" d="M{mv.GW - 26:.0f},{y:.0f}h12"/>' for y in lay["out_y"])
    gates = "".join(f'<path class="k-c-node is-on" d="{"".join(v)}"/>' for v in shapes.values() if v)
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {mv.GW} {mv.GH}" preserveAspectRatio="xMidYMid meet">'
            f'<g style="vector-effect:non-scaling-stroke">{ins}{outs}</g>'
            f'<path class="k-c-link is-on" style="stroke-opacity:{alpha:.2f};stroke-width:{.6 / s:.2f}" d="{"".join(d)}"/>{gates}</svg>')


def pictured(c):
    """Whether a circuit is drawn as a picture: more wire segments than SVG carries well."""
    return bool(c["path"]) and len(mv.gallery_layout(c["ins"], c["gates_list"], c["outs"], open(c["path"], "rb").read())["wires"]) > RASTER


def drawing(st, c, w, h, n=None):
    cl = f'<span class="cl">{n}</span>' if n else ""
    if c:
        b = c["by"]
        inside = circuit_png(c, w, h) if pictured(c) else circuit_svg(c, w, h)
        groups = []
        for x in c["ins"]:
            g = re.match(r"[a-z]+", x)[0]
            if g not in groups:
                groups.append(g)
        cap = (f'{c["gates"]:,} gates in {c["depth"]} columns; at the left the inputs, {len(c["ins"])} of them, a group a cell of the neighbourhood '
               f'({", ".join(groups)}); at the right the {len(c["outs"])} planes of the next state')
        keys = "".join(f'<span class="v-key"><svg width="12" height="12" viewBox="-6 -6 12 12"><path class="k-c-node is-on" d="{d_}"/></svg>{op.lower()} {b[op]:,}</span>'
                       for op, d_ in (("AND", "M-2.5,0a2.5,2.5 0 1,0 5,0a2.5,2.5 0 1,0 -5,0z"), ("OR", "M-2.2,-2.2h4.4v4.4h-4.4z"),
                                      ("XOR", "M0,-3.2l3.2,3.2l-3.2,3.2l-3.2,-3.2z"), ("NOT", "M-1.5,0a1.5,1.5 0 1,0 3,0a1.5,1.5 0 1,0 -3,0z")))
        body = f'<div class="r-net">{inside}</div><div class="r-cap"><span class="k-cap">{esc(cap)}</span><span class="v-keys">{keys}</span></div>'
    else:
        body = (f'<div class="r-net is-none"><div class="k-note">{ic("circuit-board")}<span><b>No circuit.</b> ghl embeds none for {esc(st["name"])}: '
                f'it is computed by its LUT or its rule tree, as the row above says.</span></div></div>')
    return f'<div class="r-circ" data-item="rules.circuit">{cl}<div class="r-sub"><span class="k-label">Its circuit</span></div>{body}</div>'


def page(st, c, fm, crumbs, n0):
    badges = [f'<span class="k-badge">{st["states"]} states</span>', f'<span class="k-badge">{esc(NBHD.get(st["nbhd"], st["nbhd"]))}</span>']
    badges.append(f'<span class="k-badge is-cool">{c["gates"]:,} gates</span>' if c else f'<span class="k-badge">a rule {st["kind"]}</span>')
    if st["kind"] == "notation":
        badges.append('<span class="k-badge">B/S notation</span>')
    about = " ".join(st["about"])[:220]
    top = (f'<div class="r-head"><span class="cl">{n0}</span><div class="k-crumbs"><span>{esc(crumbs)}</span>{ic("chevron-right")}<span>{esc(st["name"])}</span></div>'
           f'<div class="r-title"><p class="k-head">{ic("circuit-board" if c else "square-function")}{esc(st["name"])}</p>{"".join(badges)}<span class="r-grow"></span>'
           f'<span class="k-btn is-quiet k-small" data-act="file.soup">A soup under it</span></div>'
           + (f'<p class="k-body r-about">{esc(about)}</p>' if about else "") + '</div>')
    room = 49 if about else 51
    return top + (f'<div class="r-cols">{written(st, room, n0 + 1)}<div class="r-right">{amounts(st, c, fm, n0 + 2, n0 + 3)}'
                  f'{drawing(st, c, 452, 262, n0 + 4)}</div></div>')


def window(left, right, scroll, foot):
    x, y, w, h = PANEL
    sc = f'<i class="k-scroll" style="top:{scroll[0] * 100:.1f}%;height:{scroll[1] * 100:.1f}%"></i>'
    return (f'<div class="r-win k-plate k-float k-s2 k-cut-tl k-cut-br k-pane is-over" data-item="rules.open" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px">'
            f'{head()}<div class="r-body"><div class="r-left">{left[0]}<div class="k-tree r-list">{left[1]}{sc}</div></div>'
            f'<div class="r-page">{right}</div></div>{foot}</div>')


def foot(groups, circ, made):
    n = sum(len(r) for _, r in groups)
    with_c = [name for _, rs in groups for name, _ in rs if name in circ]
    # a circuit visdump dumped is one ghl builds when it loads the rule (Life's adder tree), not one it embeds
    built = [name for name in with_c if os.path.dirname(circ[name]["path"]) == DUMP]
    also = f", {len(with_c) - len(built)} of them embedded and {len(built)} built when the rule loads ({', '.join(built)})" if built else " ghl embeds"
    return (f'<div class="r-foot"><span class="k-body">{n} rules in {len(groups)} places; {len(with_c)} of them with a circuit{also}. '
            f'The window reads: {made}.</span><span class="r-grow"></span><span class="k-btn" data-act="panel.close">Close</span></div>')


STYLE = '''<style>
/* The Rules window's drawing: a part of the main window, 1440 x 1060, in the kit's classes, made as small as the page
   needs, as the settings window's is. What follows only places the pieces, and gives a rule's text its colours. */
.rulefig{position:relative;container-type:inline-size;aspect-ratio:1440/1060;overflow:hidden;background:#000}
.app.rulefig>.win{position:absolute;left:0;top:0;width:1440px;height:1060px;overflow:hidden;transform-origin:0 0;--z:tan(atan2(100cqw,1440px));scale:var(--z)}
.rulefig .win img.cells{position:absolute;left:0;top:0;image-rendering:pixelated;max-width:none;opacity:.9}
.rulefig .cl{position:absolute;left:0;top:0;z-index:3;transform-origin:0 0;scale:calc(1 / var(--z));translate:calc(-7px / var(--z)) calc(-7px / var(--z))}
figure.mock.whole:target .rulefig{width:min(100vw,135.8vh)}
.app.rulefig [data-b]{opacity:1}
.rulefig .r-win{position:absolute;display:flex;flex-direction:column;padding:14px 0 0 0;filter:drop-shadow(0 18px 40px #000)}
.rulefig .r-hd{display:flex;justify-content:space-between;align-items:center;padding:0 16px 0 22px}
.rulefig .r-body{flex:1;min-height:0;display:grid;grid-template-columns:''' + str(LEFT) + '''px minmax(0,1fr);margin-top:12px}
.rulefig .r-left{position:relative;display:flex;flex-direction:column;gap:10px;padding:0 0 12px 12px;min-height:0;border-right:1px solid color-mix(in srgb,var(--k-chrome2) 25%,transparent)}
.rulefig .r-find{position:relative;padding:0 12px 0 10px}
.rulefig .r-list{position:relative;overflow:hidden;padding-right:10px;align-content:start}
.rulefig .r-list>.k-scroll{right:2px}
.rulefig .r-list>div.r-grp{grid-template-columns:12px minmax(0,1fr) auto;height:26px;margin-top:4px;padding-left:8px}
.rulefig .r-list>div.r-grp>span{font:600 var(--k-t-cap)/1 var(--c-font);letter-spacing:.06em;text-transform:uppercase;color:var(--c-ink3)}
.rulefig .r-list>div>i:first-child{width:12px}
.rulefig .r-page{position:relative;min-height:0;overflow:hidden;display:flex;flex-direction:column;padding:0 24px 0 22px}
.rulefig .r-head{position:relative;display:grid;gap:7px;padding:2px 0 12px}
.rulefig .r-head>.cl{left:-10px;top:-2px}
.rulefig .r-title{display:flex;align-items:center;gap:10px}
.rulefig .r-title>.k-head{font-size:24px;margin-right:6px} .rulefig .r-title>.k-head>.k-icon{width:22px;height:22px}
.rulefig .r-grow{flex:1}
.rulefig .r-about{margin:0;color:var(--c-ink2);max-width:860px}
.rulefig .r-cols{flex:1;min-height:0;display:grid;grid-template-columns:410px minmax(0,1fr);gap:22px}
.rulefig .r-sub{display:flex;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:6px}
.rulefig .r-sub>small{font:600 var(--k-t-cap)/1 var(--c-font);color:var(--c-ink3)}
.rulefig .r-code,.rulefig .r-stats,.rulefig .r-circ,.rulefig .r-form{position:relative}
.rulefig .r-code>.cl,.rulefig .r-stats>.cl,.rulefig .r-circ>.cl,.rulefig .r-form>.cl{left:-12px;top:-4px}
.rulefig .r-lines{position:relative;height:calc(100% - 22px);overflow:hidden;padding:6px 10px 6px 0;background:color-mix(in srgb,var(--k-chrome) var(--k-s2),transparent);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--k-chrome2) 22%,transparent)}
.rulefig .r-lines>div{display:grid;grid-template-columns:38px minmax(0,1fr);gap:10px;height:''' + str(LINE) + '''px;white-space:pre;overflow:hidden}
.rulefig .r-lines>div>b{font:400 10.5px/''' + str(LINE) + '''px var(--c-num);color:var(--c-ink3);text-align:right}
.rulefig .r-lines>div>code{font:400 11.5px/''' + str(LINE) + '''px var(--c-mono);overflow:hidden;text-overflow:ellipsis}
.rulefig .r-lines>.k-scroll{right:3px}
.rulefig .c-note{color:var(--c-ink3)} .rulefig .c-sec{color:var(--c-hot)} .rulefig .c-key{color:var(--c-ink2)} .rulefig .c-val{color:var(--c-ink)}
.rulefig .c-var{color:var(--c-cool2)} .rulefig .c-tr{color:var(--c-holo2)} .rulefig .c-txt{color:var(--c-ink2)}
.rulefig .r-right{display:flex;flex-direction:column;gap:16px;min-width:0}
.rulefig .r-kv{display:grid;grid-template-columns:150px minmax(0,1fr);gap:5px 12px;align-items:baseline}
.rulefig .r-kv>span{font:500 var(--k-t-body)/1.25 var(--c-font);color:var(--c-ink2)}
.rulefig .r-kv>b{font:400 var(--k-t-body)/1.25 var(--c-num);color:var(--c-ink)}
.rulefig .r-proof{margin:8px 0 0;color:var(--c-ink3)}
.rulefig .r-form{margin-top:12px;padding-top:10px;box-shadow:inset 0 1px 0 color-mix(in srgb,var(--k-chrome2) 25%,transparent)}
.rulefig .r-form>.k-label{display:block;margin-bottom:6px}
.rulefig .r-form .r-kv>b{font-family:var(--c-font);font-weight:500;color:var(--c-ink)}
.rulefig .r-form .r-kv>b>.r-why{display:block;margin-top:2px;font:500 var(--k-t-cap)/1.3 var(--c-font);color:var(--c-ink3)}
.rulefig .r-net{position:relative;background:color-mix(in srgb,var(--k-chrome) var(--k-s2),transparent);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--k-chrome2) 22%,transparent)}
.rulefig .r-net.is-none{display:grid;align-items:center;height:262px;padding:0 18px}
.rulefig .r-net>svg{display:block}
.rulefig .r-cap{display:grid;gap:6px;margin-top:6px}
.rulefig .r-foot{position:relative;display:flex;align-items:center;gap:10px;padding:11px 18px 12px 22px;box-shadow:inset 0 1px 0 color-mix(in srgb,var(--k-chrome2) 25%,transparent)}
.rulefig .r-foot>.k-body{color:var(--c-ink3)} .rulefig .r-foot>.k-btn{min-width:96px}
.rulefig .r-find>.cl{left:6px;top:4px}
</style>'''


def figure(fid, inner, caption, keys):
    key = "".join(f'<li><span class="cl">{i}</span><span>{t}</span></li>' for i, t in enumerate(keys, 1))
    return (f'<figure class="mock whole" id="{fid}">\n<div class="app rulefig">\n<div class="win k-ground">{kit.numbers(inner)}</div>\n</div>\n'
            f'<a class="whole-close" href="#s-rules">Back to the document</a>\n'
            f'<figcaption>{caption} <a href="#{fid}">This link</a> shows it at the size of the browser\'s window.</figcaption>\n<ul class="clkey">{key}</ul>\n</figure>')


def main():
    d, snap, cells = ms.figparts()
    under = ms.universe(d, snap, cells)
    circ = circuits()
    groups = library()
    texts = {name: rule_text(path) if path else notation_text(name) for _, rs in groups for name, path in rs}
    kinds = {n: ("a table and a tree" if t.get("table") and t.get("tree") else "B/S notation" if t["kind"] == "notation" else f"a {t['kind']}" if t["kind"] else "")
             for n, t in texts.items()}
    where_ = {name: title for title, rs in groups for name, _ in rs}
    fms = forms()
    made = "choosing a rule changes nothing on screen"
    keys = ["The field that finds a rule by its name (<span data-badge=\"rules.find\"></span>), and the list: the rules ghl knows by name, then each folder of rules in "
            "the order the library looks in them; a rule with a circuit has its gates beside it, one without its form",
            "The rule chosen: its name, its states and neighbourhood, its circuit's gates, the words its file opens with, and a soup under it (<span data-badge=\"file.soup\"></span>)",
            "The rule as written, numbered from its first line, a colour for what each line is (<span data-badge=\"rules.code\"></span>)",
            "What it amounts to, counted from the file and from the circuit, with how the circuit was proven equal to the table (<span data-badge=\"rules.stats\"></span>)",
            "How each platform computes it, as ghl says: its network with its gates, its LUT or its rule tree, and why, where it was measured (<span data-badge=\"run.form\"></span>)",
            "The circuit in full, in columns by depth (<span data-badge=\"rules.circuit\"></span>)"]

    def state(name, q=""):
        st, c = texts[name], circ.get(name)
        assert c, f"{name} has a circuit"
        rows, scroll, _ = rows_of(groups, name, circ, kinds, q)
        left = sum(1 for _, rs in groups for n_, _ in rs if q in n_.lower())
        return st, c, window((find(q, left, n=1), rows), page(st, c, fms[name], where_[name], 2), scroll, foot(groups, circ, made)), left

    # 1. at rest, on Hutton32b
    st, c, win, _ = state("Hutton32b")
    one = figure("mock-rules", under + win,
                 f"<b>The Rules window, at rest.</b> <span data-badge=\"rules.open\"></span> Over the universe, which plays on beneath it: Hutton32b chosen, "
                 f"{st['transitions']} transitions of {st['states']} states as the table ghl holds writes them, and its circuit, {c['gates']:,} gates. "
                 f"Every rule, line and number is read from the rule files, ghl's netlists and ghl's own answer for how each platform computes the rule.", keys)
    # 2. Life, in B/S notation, and the adder tree ghl builds for it
    st2, c2, win2, _ = state(LIFE)
    two = figure("mock-rules-life", under + win2,
                 f"<b>The Rules window, on a Life-like rule.</b> {LIFE}, Life: written as a name in B/S notation, not as a file, with the adder tree ghl builds "
                 f"from it, {c2['gates']} gates in {c2['depth']} columns, checked against the rule on every neighbourhood.",
                 ["The list, Life first among the rules ghl knows by name", "The rule chosen: Life, in B/S notation", "As written: the notation itself; there is no file",
                  "What it amounts to: born and survives, and its LUT of 512 entries", "How each platform computes it, as ghl says", "The adder tree, in full"])
    # 3. while a search runs: "loop", Langtons-Loops chosen
    q, three_name = "loop", "Langtons-Loops"
    st3, c3, win3, left = state(three_name, q)
    largest = max(circ.values(), key=lambda c: c["gates"])
    which = "the largest circuit the library embeds" if largest["name"] == three_name else f"a circuit of the library's (its largest, {largest['name']}'s, has {largest['gates']:,})"
    how = "as a picture" if pictured(c3) else "every wire a line"
    three = figure("mock-rules-find", under + win3,
                   f"<b>The Rules window, while it finds.</b> <span data-badge=\"rules.find\"></span> “{q}” typed: {left} of the library's rules hold it, and "
                   f"{three_name} is chosen: {st3['transitions']} transitions of {st3['states']} states, and {which}, "
                   f"{c3['gates']:,} gates in {c3['depth']} columns, drawn in full, {how}.",
                   ["The words typed, and how many rules are left", "The rule chosen", "Its table as written, with its tree beside it in the same file",
                    "What it amounts to", "How each platform computes it, as ghl says", f"Its circuit: every gate and wire, {how}"])

    block = BEGIN + "\n" + STYLE + "\n" + one + "\n" + two + "\n" + three + "\n" + END
    s = open(SPEC, encoding="utf-8", newline="").read()
    crlf = "\r\n" in s
    if crlf:
        s = s.replace("\r\n", "\n")
    s = s[:s.index(BEGIN)] + block + s[s.index(END) + len(END):]
    open(SPEC, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
    print(f"spec.html: the Rules window, {len(block):,} bytes; {sum(len(r) for _, r in groups)} rules, {sum(1 for _, rs in groups for n_, _ in rs if n_ in circ)} with a circuit; "
          f"'{q}' leaves {left}")


if __name__ == "__main__":
    main()
