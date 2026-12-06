"""The drawing of the settings window in ui/spec.html, in two states, made of the kit's pieces.

    python ui/tools/mock_settings.py      # rewrites the drawing between its markers in the section `s-own`

The window is a panel over the universe, which plays on beneath it (ui/spec.html, Making it one's own): at its left a
field that finds settings by name and the tree of every group of settings, as deep as they go; at its right the page
of the group chosen. Two states are drawn, one a figure:

  1. at rest, on The program > Light, two settings changed: the light's page, each changed setting with its shipped
     value beside it and a way back;
  2. while a search runs: "glow" typed, the tree narrowed to the groups that hold a match, each with its count, and
     the fourth of six matches on its page, four levels down (Visuals > The rule as a circuit > Network > Colours).

The settings are declared here as data, as the program declares them (a name, what it changes, a kind, a range, the
shipped value, the item of the registry it belongs to); the tree, its counts and what a search finds are computed from
the declarations, not typed. What the drawing is made from:

    research/out/figparts/figparts.json, squares_20480.bin
                                    the universe under the window: squares.rle at generation 20,480, as in the
                                    drawing of the main window, and Hutton32's 32 colours for the states that glow
    research/logs/2026-12-05/spike/probe.txt
                                    the display the window is on, as wgpu read it from Windows: its peak, its full
                                    frame, its SDR white, its gamut and its bits
    ui/spike/egui-board/src/look.rs the sparks a frame at most, as the look's cost was measured with them
    ui/tools/pictos.py, ui/tools/mock_vis.py
                                    the visuals and overlays, a group each, by the names their panels have
    the light's controls table and the registry of ui/spec.html
                                    the light's ranges, its shipped values and the words for what each changes

Where the specification does not give a value (the glow's shipped strength, a visual's settings) the drawing shows a
control and no shipped value, and its caption says which settings are proposed here.
"""
import html
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
SPEC = os.path.join(ROOT, "ui", "spec.html")
sys.path.insert(0, HERE)
import icons  # noqa: E402
import kit  # noqa: E402
import pictos  # noqa: E402
from kit import ic  # noqa: E402
from mock_main import png_indexed, uri  # noqa: E402

FW, FH = 1440, 1060           # the figure: a part of the main window of 2560 x 1440, one unit a device pixel
PANEL = (80, 40, 1280, 990)   # the settings window in it: its place and size
LEFT = 344                    # the width of the column of the search and the tree
PX = 3                        # the universe's pixels a cell, as in the main window
CROP = (40, 12)               # the universe's cell at the figure's upper left
BEGIN, END = "<!-- mock_settings: begin -->", "<!-- mock_settings: end -->"


# ---- what the drawing is made from -----------------------------------------------------------------------------------
def figparts():
    d = json.load(open(os.path.join(ROOT, "research", "out", "figparts", "figparts.json"), encoding="utf-8"))["tiles"]["squares"]
    snap = d["snaps"][0]
    assert d["name"] == "squares.rle" and d["rule"] == "Hutton32" and len(d["palette"]) == 32
    cells = open(os.path.join(ROOT, "research", "out", "figparts", snap["cells"]), "rb").read()
    return d, snap, cells


def display():
    """The display, as the spike's probe read it through wgpu: peak, full frame, SDR white, gamut, bits."""
    t = open(os.path.join(ROOT, "research", "logs", "2026-12-05", "spike", "probe.txt"), encoding="utf-8").read()
    g = lambda pat: re.search(pat, t).group(1)  # noqa: E731
    return {"peak": float(g(r"max_nits: Some\(([\d.]+)\)")), "full": float(g(r"max_full_frame_nits: Some\(([\d.]+)\)")),
            "white": float(g(r"sdr_white_nits: Some\(([\d.]+)\)")), "gamut": g(r"gamut: Some\((\w+)\)"), "bits": int(g(r"bits_per_color: Some\((\d+)\)")),
            "hdr": g(r"high_dynamic_range: Some\((\w+)\)") == "true"}


def sparks_a_frame():
    s = open(os.path.join(ROOT, "ui", "spike", "egui-board", "src", "look.rs"), encoding="utf-8").read()
    return int(re.search(r"pub const SPARK_BUDGET: u32 = (\d+);", s).group(1))


def registry():
    s = open(SPEC, encoding="utf-8").read()
    reg = json.loads(re.search(r'<script type="application/json" id="spec-registry">(.*?)</script>', s, flags=re.S).group(1))
    return {o["id"]: o for o in reg["items"]}, {k["action"]: k for k in reg["keys"]}


# the visuals and overlays a group each, by the names their panels have (mock_vis.py) and short ones for the rest
VIS_NAMES = {
    "visrule.network": "Rule network", "visrule.word": "Network", "visrule.cells": "Word", "visrule.paths": "Paths", "visrule.table": "Table loads",
    "visrule.rows": "Gate rows", "visrule.cost": "Table or network", "visrule.transitions": "Transitions", "visrule.compile": "Compilation",
    "visrule.share": "Wire share", "visrule.gallery": "Gallery", "visrule.planes": "Bit-planes", "visrule.gate": "Gate",
    "vismemo.tree": "Quadtree", "vismemo.computed": "Computed", "vismemo.node": "Memo entry", "vismemo.table": "Memo table", "vismemo.floor": "Floor",
    "vismemo.learning": "Learning", "vismemo.waves": "Waves",
    "viseng.cone": "Light cone", "viseng.epoch": "Epoch", "viseng.lanes": "Lanes", "viseng.machine": "Machine", "viseng.cost": "GPU cost",
    "viseng.selection": "Selection", "viseng.strips": "Strips", "viseng.work": "Tiles", "viseng.events": "Events", "viseng.film": "Film",
    "viseng.lengths": "Run lengths", "viseng.holder": "Holder", "viseng.race": "Races",
    "visres.universes": "Universes", "visres.floor": "Why the floor", "visres.suite": "Suite", "visres.xl-ratio": "bench-xl, how many times",
    "visres.xl-rate": "bench-xl, cell-updates", "visres.here": "This run", "visres.again": "As the benchmark",
}
OVL_NAMES = {"overlay.bbox": "Box of the live cells", "overlay.tiles": "Tiles of plain cells", "overlay.events": "Events", "overlay.nodes": "Nodes by ID",
             "overlay.gpu": "The GPU's grid", "overlay.outcomes": "What was computed", "overlay.changed": "Changed cells"}
AREAS = (("visrule", "The rule as a circuit"), ("vismemo", "The recursion's memo"), ("viseng", "The engines at work"), ("visres", "The floor and the results"))
# a visual's settings, by vis.settings: what it shows, its scales, its labels, its colours, its rate, its detail
VIS_GROUPS = ("What it shows", "Scales", "Labels", "Colours", "Rate", "Detail")
PANELS = ("Readout", "Dial", "Frames", "Engines", "Probe", "Boards", "Drawer", "Console")
PROGRAM = ("Run", "View", "Light", "Scale", "Fullscreen and screensaver", "Keys", "The look", "Colours", "Files and folders")


# ---- the declarations -------------------------------------------------------------------------------------------------
class S:
    """A setting, as the program declares it: its name, what it changes, its kind and its range, the shipped value, its
    value now, the item it belongs to, its icon. Only the drawn ones carry their kind; the others are named so that a
    search can find them."""

    def __init__(self, name, what="", kind="", item="", icon=None, **k):
        self.name, self.what, self.kind, self.item, self.icon, self.k = name, what, kind, item, icon, k

    @property
    def changed(self):
        return "now" in self.k and "shipped" in self.k and self.k["now"] != self.k["shipped"]


class G:
    def __init__(self, name, icon=None, kids=(), sets=(), item=None):
        self.name, self.icon, self.kids, self.sets, self.item = name, icon, list(kids), list(sets), item

    def all_sets(self):
        return self.sets + [s for g in self.kids for s in g.all_sets()]

    def find(self, path):
        g = self
        for name in path:
            g = next(k for k in g.kids if k.name == name)
        return g


def tree(disp, pal, budget, titles):
    white = disp["white"]
    light = G("Light", "sun", item="light.hdr", kids=[
        G("The display", sets=[
            S("HDR output", "Which swapchain the window has; nothing at or under paper white changes appearance", "switch", "light.hdr", "sun",
              now=True, shipped=True, shipped_words="on where the display is in HDR"),
            S("Paper white", "Everything that is not lit, together", "slider", "light.paper", "sunrise",
              lo=80, hi=400, now=240, shipped=white, unit="nits", shipped_words=f"{white:.0f} nits, Windows' SDR white here"),
            S("Peak", "The ceiling of every lit thing", "slider", "light.peak", "arrow-up-to-line",
              lo="paper", hi=1000, now=min(1000, disp["peak"]), shipped=min(1000, disp["peak"]), unit="nits"),
            S("Mean limit", "The scale applied to a frame that is bright all over", "slider", "light.limit", "thermometer-sun",
              lo=100, hi=1000, now=250, shipped=250, unit="nits")]),
        G("What changed", sets=[
            S("Light what changed", "A cell glows five times as bright in the frame it changed", "switch", "light.activity", "lightbulb", now=True, shipped=True),
            S("Fall", "How long a cell that changed takes to fall back to paper white", "slider", "light.activity", None,
              lo=0.05, hi=1, now=0.1, shipped=0.1, unit="s"),
            S("Which states glow", "Whether a cell that changes into a state glows", "chips", "light.states", "list-checks",
              now=frozenset(range(32)) - {13, 14, 15, 16}, shipped=frozenset(range(32)), pal=pal, shipped_words="every state, as shipped")]),
        G("The instruments", sets=[
            S("Glow", "Line work, plates and numbers spread light onto what is around them; the cells never", "slider", "light.glow", "sun-dim",
              lo=0, hi=3.4, now=3.4, unit="×", lo_words="none", hi_words="the reference's"),
            S("Sparks", "A cell that changed gives off a spark that drifts off and fades in half a second", "switch-number", "light.sparks", "star-north",
              now=True, shipped=True, number=budget, unit="a frame at most"),
            S("Be kept from a flashing screen", "Where more than a quarter of the view would flash more than three times a second, changed cells keep their own light",
              "switch", "light.flash", "zap-off", now=True, shipped=True)]),
        G("The test card", sets=[
            S("Test card", "Steps from 100 to 1000 nits, each with its number, and where the display clips", "button", "light.card", "monitor-check",
              label="Show the test card")]),
    ])
    program = G("The program", "sliders-horizontal", item="own.window", kids=[light if n == "Light" else G(n) for n in PROGRAM])
    panels = G("Panels", "gauge", item="frame.panel-settings", kids=[G(n) for n in PANELS])
    panels.find(["Dial"]).sets = [S("The needle glows", item="frame.panel-settings")]
    visuals = G("Visuals", "chart-network", item="vis.settings", kids=[
        G(area, kids=[G(VIS_NAMES[v], kids=[G(x) for x in VIS_GROUPS], item=v) for v, _, _ in pictos.VISUALS if v.startswith(pre + ".")])
        for pre, area in AREAS])
    net = visuals.find(["The rule as a circuit", "Network", "Colours"])
    net.sets = [
        S("Gates", "What a gate's fill says: its kind, its depth, or nothing", "select", "vis.settings", None, now="by kind", options=("by kind", "by depth", "one colour")),
        S("Wires that glow", "A wire glows while it carries a one for more than this share of the word's 32 cells", "slider", "vis.settings", None,
          lo=50, hi=100, now=75, unit="%"),
        S("A wire at zero", "How a wire that carries nothing is drawn", "seg", "vis.settings", None, now="faint", options=("faint", "hidden")),
        S("Gates' outlines", "The edge of a gate's plate", "seg", "vis.settings", None, now="hairline", options=("hairline", "none"))]
    visuals.find(["The recursion's memo", "Computed", "Colours"]).sets = [S("Computed tiles glow", item="vis.settings")]
    visuals.find(["The engines at work", "Tiles", "Colours"]).sets = [S("The tile under the cursor glows", item="vis.settings")]
    overlays = G("Overlays", "layers", item="overlay.settings", kids=[G(OVL_NAMES[o]) for o, _ in pictos.OVERLAYS])
    return [program, panels, visuals, overlays]


# ---- drawing -------------------------------------------------------------------------------------------------------
def esc(t):
    return html.escape(str(t), quote=False)


def lit(name, q):
    """A name with what a search found in it marked."""
    if not q:
        return esc(name)
    i = name.lower().find(q.lower())
    if i < 0:
        return esc(name)
    return esc(name[:i]) + f'<span class="k-hl">{esc(name[i:i + len(q)])}</span>' + esc(name[i + len(q):])


def hits(g, q):
    return [s for s in g.all_sets() if q.lower() in s.name.lower()]


def fmt(v, unit=""):
    if isinstance(v, float) and v != int(v):
        t = f"{v:.2f}".rstrip("0").rstrip(".") if v < 1 else f"{v:g}"
    else:
        t = f"{v:g}" if isinstance(v, (int, float)) else str(v)
    return t


def tree_rows(nodes, open_path, chosen, q="", depth=0, prefix=()):
    """The tree's rows: a group a row, its kids under it where it is open. At rest a group with a changed setting in it
    has the warm mark, and a closed group its count of groups; while a search runs only the groups that hold a match
    are there, each with its count of matches, and all of them open."""
    out = []
    for g in nodes:
        path = prefix + (g.name,)
        n_hit = len(hits(g, q)) if q else 0
        if q and not n_hit:
            continue
        is_open = bool(g.kids) and (q or path == tuple(open_path[:len(path)]))
        chev = ic("chevron-down" if is_open else "chevron-right") if g.kids else "<i></i>"
        icon = ic(g.icon) if g.icon else "<i></i>"
        if q:
            right = f'<span class="k-badge is-cool">{n_hit}</span>'
        elif any(s.changed for s in g.all_sets()):
            right = '<span class="k-mod"></span>'
        elif g.kids and not is_open:
            right = f"<small>{len(g.kids)}</small>"
        else:
            right = ""
        on = ' class="is-on"' if path == tuple(chosen) else ""
        out.append(f'<div style="--d:{depth}"{on}>{chev}{icon}<span>{lit(g.name, q)}</span>{right}</div>')
        if is_open:
            out += tree_rows(g.kids, open_path, chosen, q, depth + 1, path)
    return out


def control(s, items, q=""):
    """A setting's control, bound to its item."""
    k, b = s.k, f' data-item="{s.item}"' if s.item else ""
    if s.kind == "switch":
        return f'<span class="k-switch{" is-on" if k["now"] else ""}"{b}></span><span class="k-body">{"on" if k["now"] else "off"}</span>'
    if s.kind == "switch-number":
        return (f'<span class="k-switch{" is-on" if k["now"] else ""}"{b}></span>'
                f'<span class="k-number"{b}><b>{k["number"]}</b><small>{esc(k["unit"])}</small><i></i></span>')
    if s.kind == "slider":
        lo, hi = k["lo"], k["hi"]
        if lo == "paper":
            lo = None
        lo_v = lo if lo is not None else k.get("paper", 240)
        v = 100 * (k["now"] - lo_v) / (hi - lo_v)
        mark = f';--s:{100 * (k["shipped"] - lo_v) / (hi - lo_v):.1f}%' if "shipped" in k else ""
        u = "<u></u>" if "shipped" in k else ""
        mod = " is-mod" if s.changed else ""
        lo_t = k.get("lo_words") or ("paper white" if lo is None else fmt(lo))
        hi_t = k.get("hi_words") or fmt(hi)
        num = f'<span class="k-number{mod}"{b}><b>{fmt(k["now"])}</b><small>{esc(k["unit"])}</small><i></i></span>'
        return (f'<span class="s-rng"><span class="k-slider{mod}" style="--v:{v:.1f}%{mark}"{b}><i></i><b></b>{u}</span>'
                f'<span class="s-ends"><small>{esc(lo_t)}</small><small>{esc(hi_t)}</small></span></span>{num}')
    if s.kind == "chips":
        return '<span class="k-chips"' + b + ">" + "".join(
            f'<span class="k-chip{" is-on" if i in k["now"] else ""}{" is-off" if i == 0 else ""}" style="--st:{k["pal"][i]}"><i></i>{i}</span>'
            for i in range(32)) + "</span>"
    if s.kind == "select":
        return f'<span class="k-select"{b}><span>{esc(k["now"])}</span>{ic("chevron-down")}</span>'
    if s.kind == "seg":
        return f'<span class="k-seg"{b}>' + "".join(f'<span{" class=is-on" if o == k["now"] else ""}>{esc(o)}</span>' for o in k["options"]) + "</span>"
    if s.kind == "button":
        return f'<span class="k-btn is-line"{b}>{esc(k["label"])}</span>'
    raise ValueError(s.kind)


def setting(s, items, q="", searching=False, n=None):
    cls = ["k-set"]
    if s.changed:
        cls.append("is-mod")
    if searching:
        cls.append("is-hit" if q.lower() in s.name.lower() else "is-dim")
    if s.kind == "chips":
        cls.append("is-wide")
    back = ""
    if s.changed:
        words = s.k.get("shipped_words") or f'{fmt(s.k["shipped"])} {s.k.get("unit", "")}'.strip()
        back = f'<span class="k-reset">{esc(words)} <span class="k-btn k-small" data-item="own.reset">Put back</span></span>'
    cl = f'<span class="cl">{n}</span>' if n else ""
    icon = ic(s.icon) if s.icon else '<span class="s-noi"></span>'
    return (f'<div class="{" ".join(cls)}">{cl}<div>{icon}<b>{lit(s.name, q)}</b><span>{esc(s.what)}</span></div>'
            f'<div>{control(s, items, q)}</div><div>{back}</div></div>')


def head():
    """The window's head: its icon and its name, and the four buttons the settings window has (the gear is not one)."""
    ctl = "".join(f'<i data-act="{a}">{ic(icons.of_action(a))}</i>' for a in kit.PANEL_BUTTONS[1:])
    return f'<div class="s-hd"><div class="k-head">{ic("sliders-horizontal")}SETTINGS</div><span class="k-ctl">{ctl}</span></div>'


def search(q, found=None, at=None, n=None, changed=0):
    cl = f'<span class="cl">{n}</span>' if n else ""
    if q:
        field = (f'<div class="k-input k-large is-caret k-focus" data-item="own.find">{ic("list-filter")}<span>{esc(q)}</span>'
                 f'<small>{at} of {found}</small><i class="is-up"></i><i class="is-down"></i><i>{ic("x")}</i></div>')
    else:
        field = (f'<div class="k-input k-large" data-item="own.find">{ic("list-filter")}<span data-hint="Find a setting by its name"></span>'
                 f'<i class="k-key"><b class="ky" data-act="own.find"></b></i></div>')
    seg = f'<span class="k-seg" data-item="own.changed"><span class="is-on">All</span><span><span class="k-mod"></span>Changed {changed}</span></span>'
    return f'<div class="s-find">{cl}{field}<div class="s-only">{seg}</div></div>'


def page_light(g, items, disp, n0):
    sets = g.all_sets()
    ch = sum(1 for s in sets if s.changed)
    note = (f'<div class="k-note">{ic("sun")}<span><b>This display:</b> in HDR, a peak of {disp["peak"]:g} nits ({disp["full"]:.1f} over the whole frame), '
            f'SDR white {disp["white"]:.0f} nits; {disp["gamut"].replace("DisplayP3", "Display P3")}, {disp["bits"]} bits a colour</span><span class="cl">{n0 + 1}</span></div>')
    body = []
    k = 0
    for sub in g.kids:
        # the last group, of one button, is folded: a group folds as a person leaves it
        shut = sub.name == "The test card"
        body.append(f'<div class="k-fold">{ic("chevron-right" if shut else "chevron-down")}{esc(sub.name)} <small>{len(sub.sets)}</small></div>')
        if shut:
            continue
        for s in sub.sets:
            k += 1
            mark = n0 + 2 if s.name == "Paper white" else None
            body.append(setting(s, items, n=mark))
    top = (f'<div class="s-head"><div class="k-crumbs"><span>The program</span>{ic("chevron-right")}<span>Light</span></div>'
           f'<div class="s-title"><p class="k-head">{ic("sun")}Light</p><span class="k-badge">{len(sets)} settings</span>'
           f'<span class="k-badge is-hot">{ch} changed</span><span class="s-grow"></span>'
           f'<span class="k-btn is-quiet k-small" data-item="own.reset">Put the section back</span></div></div>')
    return top + note + "".join(body), len(sets), ch


def page_found(g, path, items, q, owner_title, n0):
    sets = g.sets
    found = sum(1 for s in sets if q in s.name.lower())
    crumbs = f'{ic("chevron-right")}'.join(f"<span>{esc(p)}</span>" for p in path)
    top = (f'<div class="s-head"><div class="k-crumbs">{crumbs}</div>'
           f'<div class="s-title"><p class="k-head">{ic("chart-network")}Colours</p><span class="k-badge">{len(sets)} settings</span>'
           f'<span class="k-badge is-cool">{found} found</span><span class="s-grow"></span></div>'
           f'<p class="k-body s-sub">of the visual <b>Network</b>: {esc(owner_title[0].lower() + owner_title[1:])}</p></div>')
    rows = [setting(s, items, q, searching=True, n=(n0 if q in s.name.lower() else None)) for s in sets]
    return top + "".join(rows)


def foot(made, n=None):
    """The window's foot: every change is in force at once, so OK only closes it; Cancel puts back what was changed since
    it opened, then closes it."""
    cl = f'<span class="cl">{n}</span>' if n else ""
    return (f'<div class="s-foot">{cl}<span class="k-body">Every change is in force at once: {made} made since the window opened.</span>'
            f'<span class="s-grow"></span><span class="k-btn is-main" data-act="own.ok">OK</span><span class="k-btn" data-act="own.cancel">Cancel</span></div>')


def window(left, right, scroll=None, n_tree=None, bottom=""):
    x, y, w, h = PANEL
    th = f'<span class="cl">{n_tree}</span>' if n_tree else ""
    sc = f'<i class="k-scroll" style="top:{scroll[0]}px;height:{scroll[1]}px"></i>' if scroll else ""
    return (f'<div class="s-win k-plate k-float k-s2 k-cut-tl k-cut-br k-pane is-over" data-item="own.window" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px">'
            f'{head()}<div class="s-body"><div class="s-left">{left[0]}{th}<div class="k-tree s-tree" data-item="own.tree">{left[1]}</div></div>'
            f'<div class="s-right"><div class="s-page">{right}</div>{sc}</div></div>{bottom}</div>')


def universe(d, snap, cells):
    """The universe at 3 pixels a cell under the window, as in the drawing of the main window."""
    fx, fy, fw, fh = d["frame"]
    cx, cy = CROP
    nw, nh = FW // PX + 1, FH // PX + 1
    rows = []
    for j in range(nh):
        y = cy + j
        row = []
        for i in range(nw):
            x = cx + i
            row.append(cells[(y - fy) * fw + (x - fx)] if fx <= x < fx + fw and fy <= y < fy + fh else 0)
        rows.append(row)
    png = png_indexed(rows, [tuple(c) for c in d["palette"]])
    return f'<img class="cells" alt="" src="{uri(png)}" style="width:{nw * PX}px;height:{nh * PX}px">'


STYLE = '''<style>
/* The settings window's drawing: a part of the main window, 1440 x 960, in the kit's classes, made as small as the page
   needs. What follows only places the pieces. */
.setfig{position:relative;container-type:inline-size;aspect-ratio:1440/1060;overflow:hidden;background:#000}
.app.setfig>.win{position:absolute;left:0;top:0;width:1440px;height:1060px;overflow:hidden;transform-origin:0 0;--z:tan(atan2(100cqw,1440px));scale:var(--z)}
.setfig .win img.cells{position:absolute;left:0;top:0;image-rendering:pixelated;max-width:none;opacity:.9}
.setfig .cl{position:absolute;left:0;top:0;z-index:3;transform-origin:0 0;scale:calc(1 / var(--z));translate:calc(-7px / var(--z)) calc(-7px / var(--z))}
.setfig .ky::before{content:attr(data-key)} .setfig .ky{font:inherit}
/* at the size of the browser's window while it is the link's target, as the main window's drawing is */
figure.mock.whole:target .setfig{width:min(100vw,135.8vh)}
/* bound controls keep their light in the drawing, as in the main window's; the reader's marks still ring them */
.app.setfig [data-b]{opacity:1}
.setfig .s-win{position:absolute;display:flex;flex-direction:column;padding:14px 0 0 0;filter:drop-shadow(0 18px 40px #000)}
.setfig .s-win>.s-hd{display:flex;justify-content:space-between;align-items:center;padding:0 16px 0 22px}
.setfig .s-body{flex:1;min-height:0;display:grid;grid-template-columns:''' + str(LEFT) + '''px minmax(0,1fr);margin-top:12px}
.setfig .s-left{position:relative;display:flex;flex-direction:column;gap:10px;padding:0 0 12px 12px;min-height:0;border-right:1px solid color-mix(in srgb,var(--k-chrome2) 25%,transparent)}
.setfig .s-find{position:relative;display:grid;gap:8px;padding:0 12px 0 10px}
.setfig .s-only{display:flex;justify-content:flex-start}
.setfig .s-only .k-seg>span{height:20px;padding:0 9px;font-size:var(--k-t-cap);gap:6px}
.setfig .s-tree{position:relative;overflow:hidden;padding-right:4px}
.setfig .s-tree>div>.k-badge{height:15px}
.setfig .s-right{position:relative;min-height:0;overflow:hidden}
.setfig .s-page{display:grid;align-content:start;gap:2px;padding:0 26px 8px 24px}
.setfig .s-head{position:relative;display:grid;gap:8px;padding:2px 0 10px}
.setfig .s-title{display:flex;align-items:center;gap:10px}
.setfig .s-title>.k-head{font-size:24px;margin-right:6px} .setfig .s-title>.k-head>.k-icon{width:22px;height:22px}
.setfig .s-title>.s-grow{flex:1}
.setfig .s-head>.s-sub{margin:0} .setfig .s-head>.s-sub>b{color:var(--c-ink)}
.setfig .k-note{margin:2px 0 6px}
.setfig .k-fold{margin-top:6px;height:26px}
.setfig .k-set{--ctl-w:300px;--back-w:156px;padding-top:6px;padding-bottom:6px}
.setfig .k-set>.cl,.setfig .k-note>.cl{left:2px;top:2px}
.setfig .k-set .s-noi{grid-column:1;grid-row:1/span 2;width:16px}
.setfig .k-set>div:nth-of-type(2) .k-body{color:var(--c-ink2)}
.setfig .s-rng{position:relative;flex:1;display:grid;gap:3px;padding-top:6px}
.setfig .s-rng>.s-ends{display:flex;justify-content:space-between}
.setfig .s-rng>.s-ends>small{font:500 var(--k-t-cap)/1 var(--c-font);color:var(--c-ink3)}
.setfig .k-set>div:nth-of-type(2)>.k-number{margin-left:4px}
.setfig .k-chips{gap:4px 4px}
.setfig .k-set.is-wide>div:nth-of-type(2){padding:8px 0 0 24px}
.setfig .s-find>.cl{left:6px;top:4px}
.setfig .s-left>.cl{left:8px;top:74px}
.setfig .s-foot{position:relative;display:flex;align-items:center;gap:10px;padding:11px 18px 12px 22px;box-shadow:inset 0 1px 0 color-mix(in srgb,var(--k-chrome2) 25%,transparent)}
.setfig .s-foot>.k-body{color:var(--c-ink3)} .setfig .s-foot>.s-grow{flex:1} .setfig .s-foot>.k-btn{min-width:96px}
.setfig .s-foot>.cl{left:6px;top:6px}
</style>'''


def figure(fid, inner, caption, keys):
    key = "".join(f'<li><span class="cl">{i}</span><span>{t}</span></li>' for i, t in enumerate(keys, 1))
    return (f'<figure class="mock whole" id="{fid}">\n<div class="app setfig">\n<div class="win k-ground">{kit.numbers(inner)}</div>\n</div>\n'
            f'<a class="whole-close" href="#s-own">Back to the document</a>\n'
            f'<figcaption>{caption} <a href="#{fid}">This link</a> shows it at the size of the browser\'s window.</figcaption>\n<ul class="clkey">{key}</ul>\n</figure>')


def main():
    items, keys = registry()
    d, snap, cells = figparts()
    pal = ["#%02x%02x%02x" % tuple(c) for c in d["palette"]]
    disp = display()
    assert disp["hdr"], "the probe's display is in HDR"
    budget = sparks_a_frame()
    roots = tree(disp, pal, budget, items)
    under = universe(d, snap, cells)
    changed_all = sum(1 for g in roots for s in g.all_sets() if s.changed)

    # 1. at rest, on The program > Light
    light = roots[0].find(["Light"])
    rows = tree_rows(roots, ["The program", "Light"], ["The program", "Light"])
    page, n_light, n_changed = page_light(light, items, disp, 2)
    left = (search("", n=1, changed=changed_all), "".join(rows))
    one = figure("mock-settings", under + window(left, page, n_tree=2, bottom=foot(changed_all, n=5)),
                 f"<b>The settings window, at rest.</b> <span data-badge=\"own.window\"></span> Over the universe, which plays on beneath it: "
                 f"the program's group <i>Light</i> chosen, {n_light} settings in four groups, {n_changed} of them changed. "
                 f"The light's ranges, shipped values and words are the light's own table's; the display is the evaluation machine's, as wgpu read it; "
                 f"the sparks a frame are the number the look's cost was measured with.",
                 ["The field that finds settings by name, and the way to show only the changed ones (<span data-badge=\"own.find\"></span>, <span data-badge=\"own.changed\"></span>)",
                  "The tree of every group, as deep as the settings go: a closed group says how many it holds, one with a changed setting in it has the warm mark (<span data-badge=\"own.tree\"></span>)",
                  "What the window is on: the display's own range, read from Windows",
                  "A changed setting: the warm bar at its left, the mark of the shipped value over its track, the shipped value beside it and the way back (<span data-badge=\"own.reset\"></span>)",
                  "OK closes the window and keeps every change, each in force since it was made (<span data-badge=\"own.ok\"></span>); Cancel puts back what was changed since the window opened, then closes it (<span data-badge=\"own.cancel\"></span>)"])

    # 2. while a search runs: "glow"
    q = "glow"
    all_hits = [(g, s) for g in roots for s in hits(g, q)]
    path = ["Visuals", "The rule as a circuit", "Network", "Colours"]
    order = [s.name for _, s in all_hits]
    at = order.index("Wires that glow") + 1
    rows2 = tree_rows(roots, path, path, q)
    owner = items["visrule.word"]["title"]
    page2 = page_found(roots[2].find(path[1:]), path, items, q, owner, 3)
    left2 = (search(q, found=len(all_hits), at=at, n=1, changed=changed_all), "".join(rows2))
    groups_hit = sum(1 for _ in re.finditer(r"k-badge is-cool", "".join(rows2)))
    two = figure("mock-settings-find", under + window(left2, page2, n_tree=2, bottom=foot(changed_all)),
                 f"<b>The settings window, while it finds.</b> <span data-badge=\"own.find\"></span> “{q}” typed: {len(all_hits)} settings hold it, "
                 f"the tree keeps the {groups_hit} groups on their ways down, and the {at}th match is shown on its page, four groups down. "
                 f"A visual's settings are proposed here: the specification names their kinds (<span data-badge=\"vis.settings\"></span>), not yet each one.",
                 ["The words typed; which match is shown, of how many, and the steps to the one before and after",
                  "Only the groups that hold a match are left, all open, each with its count of matches; the words lit in teal wherever they stand",
                  "The match on its page: a teal ground and bar; the page's other settings stay, dimmed, so the match is seen among its neighbours"])

    block = BEGIN + "\n" + STYLE + "\n" + one + "\n" + two + "\n" + END
    s = open(SPEC, encoding="utf-8", newline="").read()
    crlf = "\r\n" in s
    if crlf:
        s = s.replace("\r\n", "\n")
    if BEGIN in s:
        s = s[:s.index(BEGIN)] + block + s[s.index(END) + len(END):]
    else:
        at_ = s.index('<h3>What is kept, and where</h3>', s.index('<section id="s-own"'))
        s = s[:at_] + block + "\n\n" + s[at_:]
    open(SPEC, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
    print(f"spec.html: the settings window, {len(block):,} bytes; {len(all_hits)} matches for '{q}', {n_light} light settings, {changed_all} changed")


if __name__ == "__main__":
    main()
