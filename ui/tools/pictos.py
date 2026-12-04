"""The lamps of the console: a pictogram for every visual and every overlay of the specification.

    python ui/tools/pictos.py        # checks the table against the registry of ui/spec.html and prints its size

An overlay's pictogram is its action's icon (ui/tools/icons.py). A visual has no action of its own and no icon in
the two sets says "a memo table, slot by slot", so a visual's pictogram is drawn here, in the icons' manner: a grid
of 24, a line of one and a half with round ends, a few filled points. A pictogram is a small picture of what the
visual draws, not a measurement. A lamp wears the colour of what its visual reads: an engine's colour, the rule's,
the results'.

ui/tools/kit.py shows the lamp as a piece and makes each family's light; ui/tools/mock_main.py lays the console.
"""
import json
import math
import os
import re
import urllib.parse

import icons

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.normpath(os.path.join(HERE, "..", "spec.html"))

# a family: its class in the kit, the token of its colour
FAMILIES = (("rule", "--c-cool"), ("memo", "--c-eng-recursion"), ("tiles", "--c-eng-tiles"), ("events", "--c-eng-events"),
            ("gpu", "--c-eng-gpu"), ("race", "--c-holo"), ("results", "--c-glow"))
AXES = "M4 4V20H21"


def p(d, more=""):
    return f'<path d="{d}"{more}/>'


def dot(x, y, r=1.3):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="#fff" stroke="none"/>'


def box(x, y, w, h, full=False):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}"' + (' fill="#fff" stroke="none"/>' if full else "/>")


def dots(*xy, r=1.3):
    return "".join(dot(x, y, r) for x, y in xy)


# id of the item: (family, the drawing)
VISUALS = (
    # ---- the rule as a circuit ----
    ("visrule.network", "rule", p("M4 6H9M4 12H9M4 18H9M9 6L15 9M9 12L15 9M9 12L15 15M9 18L15 15M15 9L20 12M15 15L20 12") + dots((4, 6), (4, 12), (4, 18), (15, 9), (15, 15), (20, 12))),
    ("visrule.word", "rule", "".join(box(x, 3, 3, 3, True) for x in (2.5, 6.5, 10.5, 14.5, 18.5)) + p("M4 8.5V12L12 18M12 8.5V18M20 8.5V12L12 18") + dot(12, 19.5, 2)),
    ("visrule.cells", "rule", "".join(box(x, y, 3, 3) for y in (4, 17) for x in (3, 8, 13, 18)) + "".join(box(x, 10.5, 3, 3, True) for x in (3, 8, 13, 18))),
    ("visrule.paths", "rule", p("M3 12H7L12 6H21M7 12L12 18H21M12 6L16 10H21M12 18L16 14H21") + dot(3, 12)),
    ("visrule.table", "rule", box(3, 4, 18, 16) + p("M3 9.3H21M3 14.7H21M9 4V20M15 4V20") + box(10, 10.3, 4, 3.4, True)),
    ("visrule.rows", "rule", p("M3 4.5H8M10.5 4.5H21M3 8.5H13M15.5 8.5H21M3 12.5H5.5M8 12.5H17M3 16.5H11M13.5 16.5H21M3 20.5H16")),
    ("visrule.cost", "rule", p(AXES) + p("M6 17C10 16 13 9 20 7") + p("M6 8C11 8 14 12 20 16")),
    ("visrule.transitions", "rule", "".join(box(3, y, 4, 4) + p(f"M9.5 {y + 2}H15.5M13.8 {y + .5}L15.5 {y + 2}L13.8 {y + 3.5}") + box(17.5, y, 4, 4, True) for y in (3, 10, 17))),
    ("visrule.compile", "rule", p(AXES) + p("M6 7H10V11H14V15H18V17.5H21")),
    ("visrule.share", "rule", p("M4.5 12L20 5", ' stroke-width=".7"') + p("M4.5 12H20", ' stroke-width="3"') + p("M4.5 12L20 19", ' stroke-width="1.5"') + dot(4.5, 12, 2)),
    ("visrule.gallery", "rule", "".join(box(x, y, 8, 8) + p(f"M{x + 2} {y + 5.5}L{x + 4} {y + 2.5}L{x + 6} {y + 5.5}") for x in (3, 13) for y in (3, 13))),
    ("visrule.planes", "rule", "".join(box(3 + 3.8 * i, 3.5 + 4.6 * k, 2.6, 2.6, True) for k, row in enumerate(("10110", "01101", "11010", "00111")) for i, c in enumerate(row) if c == "1")
     + p("M3 7.6H21M3 12.2H21M3 16.8H21M3 21.4H21", ' stroke-width=".6"')),
    ("visrule.gate", "rule", p("M7 6H12A6 6 0 0 1 12 18H7Z") + p("M2.5 9H7M2.5 15H7M18 12H21.5") + dot(12, 12, 1.6)),
    # ---- the recursion's memo ----
    ("vismemo.tree", "memo", box(3, 3, 18, 18) + p("M12 3V21M3 12H21M16.5 3V12M12 7.5H21")),
    ("vismemo.computed", "memo", "".join(box(3 + 6.5 * i, 3 + 6.5 * j, 5, 5, (i, j) in ((1, 0), (2, 1), (0, 2))) for i in range(3) for j in range(3))),
    ("vismemo.node", "memo", box(2.5, 7, 9, 10) + p("M7 7V17M2.5 12H11.5M13.5 12H17.5M15.8 10.3L17.5 12L15.8 13.7") + box(19, 10, 3, 4, True)),
    ("vismemo.table", "memo", "".join(box(3 + 4 * i, 4.5 + 4.2 * j, 2.6, 2.6, True) if (i + 2 * j) % 3 == 0 else dot(4.3 + 4 * i, 5.8 + 4.2 * j, .7) for i in range(5) for j in range(4))),
    ("vismemo.floor", "memo", p("M2 20H22") + box(4, 13, 4.5, 7) + box(10.5, 8, 4.5, 12) + box(17, 15, 3.5, 5)),
    ("vismemo.learning", "memo", p(AXES) + p("M6 6C8 15 13 18 20 18.5")),
    ("vismemo.waves", "memo", p("M4 19A15 15 0 0 1 19 4M4 13.5A9.5 9.5 0 0 1 13.5 4M4 8.5A4.5 4.5 0 0 1 8.5 4") + dot(4.5, 4.5, 1.4)),
    # ---- the engines at work ----
    ("viseng.cone", "gpu", p("M12 4L4 20H20Z") + p("M8.5 11H15.5M6.3 15.5H17.7")),
    ("viseng.epoch", "gpu", box(3, 3, 18, 18) + p("M9 3V21M15 3V21M3 9H21M3 15H21") + dots((6, 6), (12, 6), (12, 12), (18, 12), (18, 18), r=1.5)),
    ("viseng.lanes", "gpu", p("M5 3V21M9.7 3V21M14.3 3V21M19 3V21") + dots((5, 7), (9.7, 11), (14.3, 15), (19, 19), r=1.6)),
    ("viseng.machine", "gpu", box(3, 4, 7, 6) + box(14, 4, 7, 6) + box(8.5, 14, 7, 6) + p("M10 7H14M6.5 10V17H8.5M17.5 10V17H15.5")),
    ("viseng.cost", "gpu", p(AXES) + p("M6 17L11 14L15 10L20 6") + p("M6 9.5H13", ' stroke-dasharray="2 2.5"')),
    ("viseng.selection", "tiles", box(3, 15, 5, 5) + box(11, 3, 10, 10) + p("M3 15L11 3M8 20L21 13", ' stroke-dasharray="2 2.5"')),
    ("viseng.strips", "tiles", box(3, 3.5, 18, 3, True) + p("M3 10H21M3 13.5H21") + box(3, 16.5, 18, 3, True) + p("M3 21.5H21", ' stroke-width=".6"')),
    ("viseng.work", "tiles", p("M12 21C12 14 5 12 5 6M12 21C12 14 10 10 10 4M12 21C12 14 15 11 16 7M12 21C12 15 19 13 20 9") + dots((5, 6), (10, 4), (16, 7), (20, 9), (12, 21))),
    ("viseng.events", "events", p("M4 20V14H9V9H14V5H18.5") + dot(19.5, 5, 2)),
    ("viseng.film", "race", box(2.5, 7, 5.5, 10) + box(9.3, 7, 5.5, 10) + box(16, 7, 5.5, 10) + dots((4, 4), (8, 4), (12, 4), (16, 4), (20, 4), (4, 20), (8, 20), (12, 20), (16, 20), (20, 20), r=.8)),
    ("viseng.lengths", "race", p(AXES) + p("M6 8L20 16M6 16L20 8M6 12.5H20")),
    ("viseng.holder", "race", box(3, 8, 7, 6, True) + box(10.8, 8, 4, 6) + box(15.6, 8, 5.4, 6, True) + p("M3 18.5H21M3 17.5V19.5M12 17.5V19.5M21 17.5V19.5")),
    ("viseng.race", "race", p("M4 3.5V20.5") + box(4, 5.5, 11, 3, True) + box(4, 10.5, 16, 3, True) + box(4, 15.5, 7, 3, True)),
    # ---- the floor and the results ----
    ("visres.universes", "results", box(3, 9, 10, 10) + p("M7 9V6H17V16H13M11 6V3H21V13H17")),
    ("visres.floor", "results", p("M3 14H21", ' stroke-dasharray="2 2.5"') + box(5, 8, 3, 12, True) + box(10.5, 11, 3, 9, True) + box(16, 5, 3, 15, True)),
    ("visres.suite", "results", p("M7 6H17M9 12H19M5 18H13") + dots((7, 6), (17, 6), (9, 12), (19, 12), (5, 18), (13, 18), r=1.6)),
    ("visres.xl-ratio", "results", p("M3 17H21") + dots((5, 13), (7.5, 8), (10, 11), (12, 5), (14.5, 9), (17, 12), (19, 7), (9, 20), r=1.2)),
    ("visres.xl-rate", "results", p(AXES) + dots((7, 17), (9.5, 14), (11, 16), (13, 11), (15.5, 12), (17, 8), (19.5, 6), r=1.2)),
    ("visres.here", "results", dots((5, 16), (8, 9), (17, 6), (19, 15), (11, 19), r=1.2) + dot(13, 12, 1.5) + '<circle cx="13" cy="12" r="4.5"/>'),
    ("visres.again", "results", '<circle cx="12" cy="13.5" r="7.5"/>' + p("M12 13.5V9.5M10 3H14M12 3V6")),
)

# an overlay: its action (whose icon it wears), its family
OVERLAYS = (("overlay.bbox", "results"), ("overlay.tiles", "tiles"), ("overlay.events", "events"), ("overlay.nodes", "memo"),
            ("overlay.gpu", "gpu"), ("overlay.outcomes", "memo"), ("overlay.changed", "results"))

# the console's groups, overlays first: an area of the registry, its letter in the map below, its name in one word,
# and how many cells the name takes
GROUPS = (("overlay", "U", "Universe", 3), ("visrule", "R", "Rule", 2), ("vismemo", "M", "Memo", 2),
          ("viseng", "E", "Engines", 3), ("visres", "X", "Results", 3))
# The console is a honeycomb with no cell left empty: a row of twelve, every other row half a cell in, and a region
# of touching cells for each group. A group's name lies in the first run of cells of its region that holds it; its
# lamps fill the rest, row by row. The map is drawn by hand for the lamps there are: a group that gains or loses a
# lamp no longer fills its region, and hive() says so.
HIVE = ("UUUUURRRRRRR",
        "UUUUURRRRRRR",
        "MMMMMREEEEEE",
        "MMMMXEEEEEEE",
        "XXXXXXXXXEEE")
DX, DY = 22, 20              # a cell's step across and down; a lamp is 20 square
HEX_A, HEX_B = 13.3, 6.7     # a cell's outline: its points this far above and below its middle, its sides this far (a + b = DY)
GAP = 3                      # the groups stand this far apart: each one's outline is drawn half of it inside its cells' edge


def mask(inner):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
           + inner + "</svg>")
    return "url('data:image/svg+xml," + urllib.parse.quote(svg, safe=" =/:,.-") + "')"


def registry():
    s = open(SPEC, encoding="utf-8").read()
    reg = json.loads(re.search(r'<script[^>]*id="spec-registry"[^>]*>(.*?)</script>', s, flags=re.S).group(1))
    return reg


def lamps():
    """Every lamp, in the console's order: (area, item, action or None, family, mask)."""
    reg = registry()
    items = {i["id"]: i for i in reg["items"]}
    acts = {k["action"]: k for k in reg["keys"]}
    out = []
    for act, fam in OVERLAYS:
        k = acts[act]
        assert k["item"] == act and act in items, act
        out.append(("overlay", act, act, fam, mask(icons.shapes(k["icon"], icons.L))))
    for item, fam, drawing in VISUALS:
        assert item in items, f"no item {item}"
        out.append((item.split(".")[0], item, None, fam, mask(drawing)))
    assert len({o[1] for o in out}) == len(out)
    # every visual of the catalogue has a lamp: the items of the four areas of visuals, but for the three that are
    # not visuals (a control of all of them, a capability, an action on a case)
    want = {i for i in items if i.split(".")[0] in ("visrule", "vismemo", "viseng", "visres")} - {"vismemo.level", "vismemo.elsewhere", "visres.case"}
    have = {o[1] for o in out if o[0] != "overlay"}
    assert want == have, (sorted(want - have), sorted(have - want))
    return out, {a["id"]: a["name"] for a in reg["areas"]}


def lamp(item, act, fam, m, on=False, more="", place=""):
    bind = f' data-act="{act}"' if act else f' data-item="{item}"'
    return f'<i class="k-lamp is-{fam}{" is-on" if on else ""}"{bind}{more} style="{place}--p:{m}"></i>'


def neighbours(r, c):
    """The six cells round a cell of the honeycomb, with the two ends of the side each lies across (from the
    cell's middle). Odd rows stand half a cell to the right."""
    k = r % 2
    h = DX / 2
    return (((r, c + 1), (h, -HEX_B), (h, HEX_B)), ((r, c - 1), (-h, -HEX_B), (-h, HEX_B)),
            ((r - 1, c - 1 + k), (0, -HEX_A), (-h, -HEX_B)), ((r - 1, c + k), (0, -HEX_A), (h, -HEX_B)),
            ((r + 1, c - 1 + k), (0, HEX_A), (-h, HEX_B)), ((r + 1, c + k), (0, HEX_A), (h, HEX_B)))


def island(cells):
    """The outline of a region of cells, drawn GAP / 2 inside its edge, so that two regions stand GAP apart all along
    the side they share: the path of every closed line round the region."""
    def centre(r, c):
        return c * DX + (DX // 2 if r % 2 else 0) + 11, r * DY + 10

    def key(x, y):
        return round(x * 10), round(y * 10)
    # the sides at the region's edge, each with the unit normal that points into its cell
    sides, ends = [], {}
    for r, c in cells:
        cx, cy = centre(r, c)
        for n, (ax, ay), (bx, by) in neighbours(r, c):
            if n in cells:
                continue
            nx, ny = by - ay, ax - bx
            if nx * (ax + bx) + ny * (ay + by) > 0:
                nx, ny = -nx, -ny
            d = math.hypot(nx, ny)
            a, b = (cx + ax, cy + ay), (cx + bx, cy + by)
            sides.append((a, b, (nx / d, ny / d)))
            for p in (a, b):
                ends.setdefault(key(*p), []).append(len(sides) - 1)
    assert all(len(v) == 2 for v in ends.values()), "a corner of the outline has two sides"
    path, left = "", set(range(len(sides)))
    while left:
        i = min(left)
        a, b, _ = sides[i]
        start, at_, loop = key(*a), b, [i]
        left.discard(i)
        while key(*at_) != start:
            j = next(j for j in ends[key(*at_)] if j in left)
            left.discard(j)
            loop.append(j)
            a, b, _ = sides[j]
            at_ = b if key(*a) == key(*at_) else a
        # a corner moves in along both its sides' normals: the mitre of two lines each GAP / 2 in
        pts = []
        for k, j in enumerate(loop):
            i = loop[k - 1]
            (v,) = {key(*p) for p in sides[i][:2]} & {key(*p) for p in sides[j][:2]}
            (n1x, n1y), (n2x, n2y) = sides[i][2], sides[j][2]
            f = GAP / 2 / (1 + n1x * n2x + n1y * n2y)
            pts.append(f"{v[0] / 10 + f * (n1x + n2x):.1f},{v[1] / 10 + f * (n1y + n2y):.1f}")
        path += "M" + "L".join(pts) + "Z"
    return path


def hive(lit=(), more=None):
    """The console: (markup, width, height). Every lamp in its cell of the honeycomb, each group's name in its own
    cells, and each group an island: its own hairline round it, GAP from the next. `lit`: the items that are on;
    `more(item)`: what else a lamp's tag carries."""
    all_, _ = lamps()
    rows, cols = len(HIVE), len(HIVE[0])
    assert all(len(r) == cols for r in HIVE)

    def at(r, c):
        return HIVE[r][c] if 0 <= r < rows and 0 <= c < cols else None

    def left(r, c):
        return c * DX + (DX // 2 if r % 2 else 0) + 1

    out, lines = [], ""
    for area, letter, name, span in GROUPS:
        cells = [(r, c) for r in range(rows) for c in range(cols) if HIVE[r][c] == letter]
        mine = [o for o in all_ if o[0] == area]
        assert len(cells) == len(mine) + span, f"{name}: {len(mine)} lamps and a name of {span} cells do not fill {len(cells)} cells"
        # the region is one piece
        seen, todo = {cells[0]}, [cells[0]]
        while todo:
            r, c = todo.pop()
            for n, _, _ in neighbours(r, c):
                if n in cells and n not in seen:
                    seen.add(n)
                    todo.append(n)
        assert len(seen) == len(cells), f"{name}: its cells do not touch"
        # the name: the first run of `span` cells of the region in one row
        run = next([(r, c + i) for i in range(span)] for r, c in cells if all(at(r, c + i) == letter for i in range(span)))
        x0, y0 = left(*run[0]), run[0][0] * DY
        out.append(f'<span class="k-tag" style="left:{x0}px;top:{y0}px;width:{span * DX - 2}px">{name}</span>')
        for (r, c), (_, item, act, fam, m) in zip([p for p in cells if p not in run], mine):
            out.append(lamp(item, act, fam, m, item in lit, more(item) if more else "", f"left:{left(r, c)}px;top:{r * DY}px;"))
        lines += island(set(cells))
    w, h = cols * DX + DX // 2, (rows - 1) * DY + 20
    return (f'<div class="k-hive" style="width:{w}px;height:{h}px"><svg viewBox="0 0 {w} {h}" width="{w}" height="{h}"><path d="{lines}"/></svg>'
            + "".join(out) + "</div>"), w, h


if __name__ == "__main__":
    all_, areas = lamps()
    print(len(all_), "lamps:", ", ".join(f"{name}: {sum(1 for o in all_ if o[0] == g)}" for g, _, name, _ in GROUPS))
    print("the console:", "%d x %d" % hive()[1:])
