"""GHL's UI kit: tokens and components in the manner of the reference library, written as CSS and shown on a page.

    python ui/tools/kit.py        # writes ui/kit/kit.css and ui/kit/index.html, and the kit's tokens and
                                  # section into ui/spec.html
    python ui/tools/kit.py swatches PATH/hdr_swatch.py
                                  # first makes ui/kit/light again: the lit colours as pictures with gain maps, by
                                  # the specification skill's script. Needed when a lit colour or a level changes

The measures come from ui/kit/reference.json (ui/tools/reference/aep_measures.py over a dump of the reference
project) and from single compositions read with ui/tools/reference/aep_comp.py; each component on the page says
which. The reference's shapes and words are not in the kit: its sizes, weights, strengths and times are.
The icons are Lucide's and Lucide Lab's, as ui/tools/icons.py chose and redrew them; the page carries their symbols.
The colours, the faces and the light are the specification's own tokens (the `product-tokens` block of
ui/spec.html), copied into kit.css, never typed twice. A level of light is kept as a multiple of paper white (its
nits divided by paper white's), and a colour above paper white as a picture of itself in ui/kit/light, since a style
sheet cannot write one.
"""
import csv
import importlib.util
import json
import math
import os
import re
import struct
import sys
import urllib.parse

import controls
import icons
import pictos

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
SPEC = os.path.join(ROOT, "ui", "spec.html")
KIT = os.path.join(ROOT, "ui", "kit")
REF = json.load(open(os.path.join(KIT, "reference.json"), encoding="utf-8"))


# ---- light: the specification's levels as multiples of paper white, and the colours the kit lights ------

NUM_TOKEN = re.compile(r"&#?[0-9A-Za-z]+;|.", re.S)


def numbers(markup, cls="k-n"):
    """Every number in the text of a drawing's markup in an element of class `k-n` (the numbers'
    face), as the program sets numbers (ui/src/compose/theme.rs, `job`): a run of digits with the
    commas and points between them, unless it touches a letter, `_` or `-` (then it is part of a
    name). Tags, attributes, style, script and character references are left as they are. In SVG
    a `tspan`, elsewhere a `span`."""
    out = []
    pos = 0
    svg_depth = 0
    skip = None
    for m in re.finditer(r"<[^>]*>", markup):
        text = markup[pos:m.start()]
        out.append(text if skip or not text.strip() else _wrap_numbers(text, "tspan" if svg_depth else "span", cls))
        tag = m.group(0)
        name = re.match(r"</?\s*([A-Za-z][\w:-]*)", tag)
        name = name.group(1).lower() if name else ""
        closing = tag.startswith("</")
        if name in ("style", "script"):
            skip = None if closing else name
        elif name == "svg" and not tag.endswith("/>"):
            svg_depth += -1 if closing else 1
        out.append(tag)
        pos = m.end()
    tail = markup[pos:]
    out.append(tail if skip else _wrap_numbers(tail, "tspan" if svg_depth else "span", cls))
    return "".join(out)


def _wrap_numbers(text, el, cls):
    toks = NUM_TOKEN.findall(text)

    def digit(i):
        return 0 <= i < len(toks) and len(toks[i]) == 1 and toks[i].isdigit()

    def numeric(i):
        return digit(i) or (toks[i] in (",", ".") and digit(i - 1) and digit(i + 1))

    def joins(i):
        return 0 <= i < len(toks) and len(toks[i]) == 1 and (toks[i].isalpha() or toks[i] in "_-")

    out, i = [], 0
    while i < len(toks):
        if not numeric(i):
            out.append(toks[i])
            i += 1
            continue
        j = i
        while j < len(toks) and numeric(j):
            j += 1
        run = "".join(toks[i:j])
        out.append(run if joins(i - 1) or joins(j) else f'<{el} class="{cls}">{run}</{el}>')
        i = j
    return "".join(out)


def spec_block():
    s = open(SPEC, encoding="utf-8", newline="").read().replace("\r\n", "\n")
    return re.search(r'<style id="product-tokens">\n(.*?)\n</style>', s, flags=re.S).group(1)


TOK = dict(re.findall(r"(--c-[a-z0-9-]+):\s*([^;]+);", spec_block()))
NITS = {k: float(TOK["--c-nits-" + k]) for k in ("chrome", "paper", "lit", "peak", "mean")}
TIMES = {k: NITS[k] / NITS["paper"] for k in ("chrome", "paper", "lit", "peak")}
LEVELS = (("chrome", "Chrome"), ("paper", "Paper white"), ("lit", "Lit"), ("peak", "Peak"))
# A lit colour is a picture of itself with a gain map: the file's name, the colour, the level. The first four are
# the kit's own, named in kit.css; the rest light specimens of the page.
LIGHTS = (("hot", "--c-hot", "lit"), ("focus", "--c-accent", "lit"), ("glow", "--c-glow", "lit"), ("peak", "#FFFFFF", "peak"),
          ("white-lit", "#FFFFFF", "lit"), ("hot-peak", "--c-hot", "peak"), ("state", "#00FF80", "glow"), ("state-9", "#5959FF", "glow"))
# A cell that has just changed glows (the specification's Light): white in a rule of two states, its state's own colour
# in a rule of more, GLOW_MAX times as bright as that colour is at paper white in the frame it changed, and never so
# bright that the display would have to pale it; then it falls back to once over the frames after. The pictures here
# are of the glow in the frame of the change.
GLOW_MAX = 5.0
# A lamp that is on stands at the top of the display's range: its colour as bright as the peak lets that colour be,
# which is where its strongest primary reaches the peak. One picture a family of lamps (ui/tools/pictos.py).
LIGHTS += tuple(("lamp-" + tok[4:], tok, "top") for _, tok in pictos.FAMILIES)
LIGHT = os.path.join(KIT, "light")
LIT_GLOW = ' data-lit="glow"'
# A panel's small buttons, in their order from the left: its settings (the gear), into a window of its own, down to its
# head, as large as the window, away. The settings window, which is where the gear leads, has the last four only.
PANEL_BUTTONS = ("panel.settings", "panel.undock", "panel.min", "panel.max", "panel.close")
SNAP = 10        # the pixels within which a dragged edge snaps to an edge it faces, and an end lines up with an end


def colour(c):
    """A token's colour, or the colour itself, as #RRGGBB."""
    return (TOK[c] if c.startswith("--") else c).strip().upper()


def luminance(c):
    """A colour's own light, white's being 1."""
    h = colour(c)
    r, g, b = (u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4 for u in (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def nits(c, level):
    """What a colour comes to at a level: the level multiplies the colour's own light."""
    return luminance(c) * NITS[level]


def top_times(c):
    """How many times its own light a colour has when its strongest primary stands at the peak."""
    h = colour(c)
    lin = [u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4 for u in (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))]
    return round(TIMES["peak"] / max(lin), 2)


def top_nits(c):
    """What a colour comes to at the top of the display's range."""
    return luminance(c) * top_times(c) * NITS["paper"]


def glow_times(c, times=GLOW_MAX):
    """How many times its own light a state's colour has in the frame its cell changed: `times`, or, where the
    display's peak is too low for that, as many as bring its strongest primary to the peak. Past that the other two
    primaries alone could rise, and the colour would pale."""
    return min(float(times), top_times(c))


def lights():
    return {n: {"colour": colour(c), "times": top_times(c) if lv == "top" else glow_times(c) if lv == "glow" else TIMES[lv]} for n, c, lv in LIGHTS}


def make_lights(script, directory, want):
    """Write a directory of lit colours, {name: {colour, times}}, with the specification skill's hdr_swatch.py."""
    spec = importlib.util.spec_from_file_location("hdr_swatch", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    os.makedirs(directory, exist_ok=True)
    for name, w in want.items():
        open(os.path.join(directory, name + ".jpg"), "wb").write(mod.swatch(w["colour"], w["times"]))
    json.dump(want, open(os.path.join(directory, "light.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print(os.path.relpath(directory, os.path.join(HERE, "..")).replace(os.sep, "/") + ":", ", ".join(f"{n} {w['colour']} x{w['times']:g}" for n, w in want.items()))


def stale_lights(directory, want):
    """Whether a directory of lit colours is not of the colours and the multiples wanted now."""
    path = os.path.join(directory, "light.json")
    have = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None
    return have != want or any(not os.path.exists(os.path.join(directory, n + ".jpg")) for n in want)


def swatches(script):
    """Make ui/kit/light again with the specification skill's hdr_swatch.py, whose path is given."""
    make_lights(script, LIGHT, lights())


def check_lights():
    """The pictures are of the colours and the levels the tokens give now, or the kit is not written."""
    if stale_lights(LIGHT, lights()):
        raise SystemExit("ui/kit/light is not of the tokens' colours and levels. Make it again:\n"
                         "  python ui/tools/kit.py swatches PATH/TO/ui-spec-artifact/scripts/hdr_swatch.py")


# ---- the kit's own tokens, added to the specification's block ------------------------------------------
KIT_TOKENS = '''  /* kit · type: the reference's sizes, leading 1.2, no tracking; nothing meant to be read is set under 10 */
  --k-t-micro:8px; --k-t-cap:10px; --k-t-body:12px; --k-t-label:15px; --k-t-num:20px; --k-t-head:30px; --k-t-big:50px; --k-t-display:100px; --k-leading:1.2;
  /* kit · strength: how much of its colour a fill is drawn with */
  --k-s1:5%; --k-s2:10%; --k-s3:15%; --k-s4:30%; --k-s5:50%; --k-s6:75%;
  /* kit · measure: the pieces every component is cut from */
  --k-bar:4px; --k-cut:12px; --k-gap:8px; --k-row:42px; --k-field:23px; --k-labelbar:32px; --k-tile-w:87px; --k-tile-h:56px; --k-dot:2px; --k-cross:6px; --k-icon:24px; --k-icon-small:16px; --k-icon-large:40px;
  /* kit · motion: a move, a fade, the step between rows, the step between the parts of one thing */
  --k-move:1s; --k-ease:cubic-bezier(.84,0,.16,1); --k-fade:.4s; --k-step:.2s; --k-tick:.04s; --k-slide:60px; --k-turn:72s;
  /* kit · light: the levels above as multiples of paper white (kit.py divides them), and how long a thing that changed takes to fall back */
  --k-l-chrome:__CHROME__; --k-l-paper:1; --k-l-lit:__LIT__; --k-l-peak:__PEAK__; --k-fall:.1s;'''
KIT_TOKENS = KIT_TOKENS.replace("__CHROME__", f"{TIMES['chrome']:g}").replace("__LIT__", f"{TIMES['lit']:g}").replace("__PEAK__", f"{TIMES['peak']:g}")

CSS = r'''
/* ---- ground and type ------------------------------------------------------------------------------------ */
.k-ground{background:radial-gradient(ellipse 80% 78% at 50% 42%,var(--c-ramp0) 0%,#020C14 55%,var(--c-ramp1) 100%);color:var(--c-ink2);
  font:500 var(--k-t-body)/var(--k-leading) var(--c-font)}
.k-glow{filter:drop-shadow(0 0 4px color-mix(in srgb,var(--c-holo) 70%,transparent))}
.k-display{font:400 var(--k-t-display)/1 var(--c-font);color:var(--c-glow)}
.k-big{font:400 var(--k-t-big)/1 var(--c-num);color:var(--c-ink)}
.k-head{display:flex;align-items:center;gap:10px;font:500 var(--k-t-head)/1 var(--c-font);color:var(--c-glow);margin:0}
.k-head>.k-icon{color:var(--c-holo2)}
.k-num{font:400 var(--k-t-num)/1 var(--c-num);color:var(--c-ink)}
/* a number among words: the numbers' face, its digits as tall as the words' capitals */
.k-n{font-family:var(--c-num);font-size:.92em;font-weight:400}
:is(.k-big,.k-num,.k-tile,.k-readout>b,.k-row>b,.k-state,.k-chip,.k-number>b) .k-n{font-size:1em}
.k-label{font:500 var(--k-t-label)/var(--k-leading) var(--c-font);color:var(--c-ink)}
.k-body{font:500 var(--k-t-body)/var(--k-leading) var(--c-font);color:var(--c-ink2)}
.k-cap{font:600 var(--k-t-cap)/var(--k-leading) var(--c-font);color:var(--c-ink2)}
.k-tag{font:600 var(--k-t-cap)/var(--k-leading) var(--c-font);letter-spacing:.06em;text-transform:uppercase;color:var(--c-ink3)}
.k-micro{font:500 var(--k-t-micro)/var(--k-leading) var(--c-font);color:var(--c-ink3)}
.k-file{font:400 11.5px/var(--k-leading) var(--c-mono);color:var(--c-holo2)}
.k-warm{color:var(--c-hot)} .k-dim{color:var(--c-ink3)}

/* ---- icons: Lucide and Lucide Lab on a grid of 24; the stroke is one pixel at any size ------------------------ */
__ICON_CSS__
.k-icon{width:var(--k-icon);height:var(--k-icon);flex:none;display:inline-block;vertical-align:middle;overflow:visible;color:inherit}
.k-icon.k-small{width:var(--k-icon-small);height:var(--k-icon-small)} .k-icon.k-large{width:var(--k-icon-large);height:var(--k-icon-large)}
.k-tool{display:inline-grid;place-items:center;width:32px;height:32px;--ctr:8px;color:var(--c-glow);
  background:color-mix(in srgb,var(--k-chrome) var(--k-s3),transparent);clip-path:polygon(0 0,calc(100% - var(--ctr)) 0,100% var(--ctr),100% 100%,0 100%)}
.k-tool.is-on{background:var(--c-hot);color:var(--c-bg)} .k-tool.is-off{background:color-mix(in srgb,var(--k-chrome) var(--k-s1),transparent);color:var(--c-ink3)}

/* ---- for the pointer: the menu, the tools with a tip, and the four small buttons every panel has -------------------- */
.k-menu{display:inline-flex;align-items:center}
.k-menu>span{display:inline-flex;align-items:center;height:28px;padding:0 10px;font:500 var(--k-t-label)/1 var(--c-font);color:var(--c-ink);white-space:nowrap}
.k-menu>span.is-on{background:color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent);color:var(--c-glow)}
.k-tools{display:inline-flex;align-items:center;gap:4px}
.k-sep{flex:none;width:1px;height:20px;margin:0 7px;background:var(--k-chrome2);opacity:.7}
.k-tip{position:relative;display:inline-grid;gap:5px;padding:9px 14px 10px 12px;background:linear-gradient(color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent) 0 0),var(--c-bg)}
.k-tip::before{content:"";position:absolute;left:0;top:0;right:0;height:1px;background:var(--c-glow)}
.k-tip>b{display:flex;align-items:baseline;gap:12px;font:600 var(--k-t-label)/1.1 var(--c-font);color:var(--c-ink);white-space:nowrap}
.k-tip>span{font:500 var(--k-t-body)/1.25 var(--c-font);color:var(--c-ink2);white-space:nowrap}
.k-ctl{display:inline-flex;gap:2px;opacity:0;visibility:hidden;transition:opacity var(--k-step) linear .3s,visibility 0s linear calc(.3s + var(--k-step))}
:is(.k-pane:hover,.k-pane.is-over) .k-ctl{opacity:1;visibility:visible;transition-delay:0s}
.k-ctl>i{display:grid;place-items:center;width:18px;height:18px;color:var(--c-ink3);background:color-mix(in srgb,var(--k-chrome) var(--k-s2),transparent)}
.k-ctl>i>.k-icon{width:12px;height:12px}
/* the padlock of a panel that follows the cursor: a panel button before the five, in their size and look. Open, it is
   there with them, while the pointer is over the panel; shut (.is-on), it is warm and there at all times, and the place
   the panel is locked on is named before it (.k-lock>b). It takes its room at all times; the place's name does only
   while there is one, at the left of the padlock, so nothing in the head moves. .k-held: that place in the viewport,
   a warm hairline around the cells with the padlock on a warm square at its upper left corner. */
.k-lock{display:inline-flex;align-items:center;gap:6px;flex:none;margin-left:auto;white-space:nowrap;opacity:0;visibility:hidden;
  transition:opacity var(--k-step) linear .3s,visibility 0s linear calc(.3s + var(--k-step))}
.k-lock>b{font:600 var(--k-t-cap)/1 var(--c-font);color:var(--c-hot)}
.k-lock>i{display:grid;place-items:center;width:18px;height:18px;color:var(--c-ink3);background:color-mix(in srgb,var(--k-chrome) var(--k-s2),transparent)}
.k-lock>i>.k-icon,.k-held>i>.k-icon{width:12px;height:12px}
:is(.k-pane:hover,.k-pane.is-over) .k-lock,.k-lock.is-on{opacity:1;visibility:visible;transition-delay:0s}
.k-lock.is-on>i,.k-held>i{background:var(--c-hot);color:var(--c-bg)}
.k-held{position:absolute;box-sizing:border-box;border:1px solid var(--c-hot);pointer-events:none}
.k-held>i{position:absolute;left:-1px;bottom:100%;display:grid;place-items:center;width:14px;height:14px}
/* a keyboard (.k-kb) of keycaps (.k-kc), a key's place and size in units of --u, the gap between two keys 4: every key of
   a keyboard as it is on the desk, ANSI, without the number pad. A cap has its legend at its upper left, and where the
   key means something, the action's icon at its upper right and its name under them in two lines at most. A key that
   means nothing here is a faint plate; one that means something is a plate at 15 %; one that opens a group of second
   keys (.is-group) has a warm bar at its left and the group's name; a modifier that is held (.is-on) is a warm fill.
   A key pressed (.is-down) has a bar of the focus colour along its foot, lit; the one whose action has just been done
   (.is-hit) flashes at the peak and falls back. */
.k-kb{position:relative;--u:60px;width:calc(18.25 * var(--u) - 4px);height:calc(6.5 * var(--u) - 4px);flex:none}
.k-kc{position:absolute;box-sizing:border-box;left:calc(var(--x) * var(--u));top:calc(var(--y) * var(--u));width:calc(var(--w, 1) * var(--u) - 4px);
  height:calc(var(--u) - 4px);padding:5px 6px 4px 7px;display:flex;flex-direction:column;gap:3px;overflow:hidden;
  background:color-mix(in srgb,var(--k-chrome) var(--k-s1),transparent);clip-path:polygon(0 0,calc(100% - 7px) 0,100% 7px,100% 100%,7px 100%,0 calc(100% - 7px))}
.k-kc::before{content:"";position:absolute;inset:0;pointer-events:none;border:1px solid color-mix(in srgb,var(--k-chrome) 40%,transparent);
  clip-path:inherit}
.k-kc>b{font:600 var(--k-t-cap)/1 var(--c-font);color:var(--c-ink3);white-space:nowrap}
.k-kc>.lv{display:none;flex-direction:column;gap:3px;min-height:0;margin-top:-13px} .k-kc>.lv.is-shown{display:flex}   /* a layer a key: one shown */
.k-kc>.lv>.k-icon{width:16px;height:16px;align-self:flex-end;color:var(--c-holo2);flex:none}
.k-kc>.lv>span{font:500 var(--k-t-cap)/1.15 var(--c-font);color:var(--c-ink2);overflow:hidden;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2}
.k-kc>.lv.is-wide>span{-webkit-line-clamp:1}
.k-kc.is-bound{background:color-mix(in srgb,var(--k-chrome) var(--k-s3),transparent)}
.k-kc.is-bound::before{border-color:color-mix(in srgb,var(--c-holo2) 55%,transparent)}
.k-kc.is-bound>b{color:var(--c-ink)} .k-kc.is-bound>.lv>span{color:var(--c-ink)}
.k-kc.is-group{box-shadow:inset 3px 0 0 var(--c-hot)} .k-kc.is-group>.lv>span{color:var(--c-hot);font-weight:600}
.k-kc.is-group>.lv>small{font:500 var(--k-t-cap)/1 var(--c-font);color:var(--c-ink3)}
.k-kc>.lv:not(:has(>.k-icon)){margin-top:0}
.k-kc.is-on{background:color-mix(in srgb,var(--c-hot) var(--k-s4),transparent)} .k-kc.is-on>b{color:var(--c-ink)}
.k-kc.is-faint{opacity:.3}
.k-kc.is-down::after,.k-kc.is-hit::after{content:"";position:absolute;left:0;right:0;bottom:0;height:3px;background:var(--c-accent);pointer-events:none}
.k-kc.is-hit::after{background:#fff;animation:k-fall .6s linear both}
/* the chain on the seam of two snapped panels: a panel button in size and look, on the middle of the stretch the two
   share. Unlinked, it is there while the pointer is over either panel (.k-pair, the two and their chain; .is-over holds
   it there); linked (.is-on), it is warm and there at all times. The line two edges will meet on while a panel is
   dragged: one pixel of the focus colour (.k-snap.k-lit.is-focus), across or down (.is-h, .is-v). */
.k-pair{position:relative}
.k-link{position:absolute;z-index:2;display:grid;place-items:center;width:18px;height:18px;translate:-50% -50%;color:var(--c-ink3);
  background:color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent);opacity:0;visibility:hidden;
  transition:opacity var(--k-step) linear .3s,visibility 0s linear calc(.3s + var(--k-step))}
.k-link>.k-icon{width:12px;height:12px}
:is(.k-pair:has(.k-pane:hover),.k-pair.is-over) .k-link,.k-link.is-on{opacity:1;visibility:visible;transition-delay:0s}
.k-link.is-on{background:var(--c-hot);color:var(--c-bg)}
.k-snap{position:absolute;z-index:2;pointer-events:none} .k-snap.is-h{height:1px} .k-snap.is-v{width:1px}

/* ---- the tree: folders and what is in them, a row a thing; the grip that puts a drawer away ---------------------------- */
.k-tree{display:grid}
.k-tree>div{position:relative;display:grid;grid-template-columns:12px 16px minmax(0,1fr) auto;gap:6px;align-items:center;height:24px;padding:0 10px 0 calc(8px + var(--d,0)*14px)}
.k-tree>div>.k-icon{width:16px;height:16px;color:var(--c-holo2)} .k-tree>div>.k-icon:first-child{width:12px;height:12px;color:var(--c-ink3)}
.k-tree>div>span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font:500 var(--k-t-body)/1 var(--c-font);color:var(--c-ink)}
.k-tree>div>span.k-file{font:400 11.5px/1 var(--c-mono);color:var(--c-holo2)}
.k-tree>div>small{font:600 var(--k-t-cap)/1 var(--c-font);color:var(--c-ink3);white-space:nowrap}
.k-tree>div.is-on{background:color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent)} .k-tree>div.is-on>span.k-file{color:var(--c-ink)}
.k-tree>div.is-on::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--c-hot)}
.k-grip{display:grid;place-items:center;width:14px;height:56px;color:var(--c-ink2);background:color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent);
  clip-path:polygon(0 0,100% 8px,100% calc(100% - 8px),0 100%)}
.k-grip>.k-icon{width:12px;height:12px}

/* ---- the lamp: a pictogram that says whether its thing is on. Off, it has half its colour and is a little dimmer; on,
   it has all of it, a bar under it, and where the display has the light it stands at the top of the display's range --- */
.k-hive{position:relative;margin:4px 0}
.k-hive>svg{position:absolute;left:0;top:0;overflow:visible;pointer-events:none}
.k-hive>svg>path{fill:none;stroke:var(--k-chrome);stroke-opacity:.5;stroke-width:1}
.k-hive>.k-lamp{position:absolute}
.k-hive>.k-lamp.is-on::after{left:5px;right:5px;bottom:1px}
.k-hive>.k-tag{position:absolute;height:20px;display:grid;place-items:center;white-space:nowrap}
.k-lamp{position:relative;display:inline-block;flex:none;width:20px;height:20px}
.k-lamp::before{content:"";position:absolute;inset:2px;background:var(--e,var(--c-glow));-webkit-mask:var(--p) 0 0/100% 100% no-repeat;mask:var(--p) 0 0/100% 100% no-repeat;
  filter:saturate(.5) brightness(.8)}
.k-lamp.is-on::before{filter:none}
.k-lamp.is-on::after{content:"";position:absolute;left:0;right:0;bottom:0;height:2px;background:var(--e,var(--c-glow))}
__LAMP_CSS__

/* ---- the plate: a fill at one of six strengths, with cut corners and a bar at an edge; the warm bar is lit --- */
.k-plate{position:relative;background:color-mix(in srgb,var(--k-chrome) var(--s,var(--k-s2)),transparent);
  clip-path:polygon(var(--ctl,0px) 0,calc(100% - var(--ctr,0px)) 0,100% var(--ctr,0px),100% calc(100% - var(--cbr,0px)),calc(100% - var(--cbr,0px)) 100%,var(--cbl,0px) 100%,0 calc(100% - var(--cbl,0px)),0 var(--ctl,0px))}
.k-s1{--s:var(--k-s1)} .k-s2{--s:var(--k-s2)} .k-s3{--s:var(--k-s3)} .k-s4{--s:var(--k-s4)} .k-s5{--s:var(--k-s5)} .k-s6{--s:var(--k-s6)}
.k-cut-tl{--ctl:var(--k-cut)} .k-cut-tr{--ctr:var(--k-cut)} .k-cut-br{--cbr:var(--k-cut)} .k-cut-bl{--cbl:var(--k-cut)}
.k-bar-l::before,.k-bar-r::after{content:"";position:absolute;top:0;bottom:0;width:var(--k-bar);background:var(--bar,var(--k-chrome2))}
.k-bar-l::before{left:0} .k-bar-r::after{right:0}
.k-bar-hot{--bar:var(--c-hot)} .k-bar-half{--bar:color-mix(in srgb,var(--k-chrome2) 50%,transparent)}
.k-panel{padding:14px 16px 14px 20px}
/* a plate that floats over the universe: a veil of the ground under its fill, so that what lies under it does not read through its words */
.k-plate.k-float{background:linear-gradient(color-mix(in srgb,var(--k-chrome) var(--s,var(--k-s2)),transparent) 0 0),color-mix(in srgb,var(--c-bg) 82%,transparent)}

/* ---- numbered tile, label bar, field, key ------------------------------------------------------------------ */
.k-tile{width:var(--k-tile-w);height:var(--k-tile-h);display:inline-grid;place-items:center;--ctr:14px;
  background:color-mix(in srgb,var(--k-chrome) var(--k-s5),transparent);color:var(--c-bg);font:400 var(--k-t-big)/1 var(--c-num);
  clip-path:polygon(0 0,calc(100% - var(--ctr)) 0,100% var(--ctr),100% 100%,0 100%)}
.k-tile.is-on{background:var(--c-hot)}
.k-tile.is-off{background:color-mix(in srgb,var(--k-chrome) var(--k-s2),transparent);color:var(--c-ink3)}
.k-tile.k-small{width:44px;height:30px;--ctr:8px;font-size:22px}
.k-labelbar{position:relative;display:inline-flex;align-items:center;height:var(--k-labelbar);padding:0 14px 0 calc(var(--k-bar) + 10px);
  background:color-mix(in srgb,var(--k-chrome) var(--k-s6),transparent);color:var(--c-bg);font:700 var(--k-t-label)/1 var(--c-font)}
.k-labelbar::before{content:"";position:absolute;left:0;top:0;bottom:0;width:var(--k-bar);background:var(--c-glow)}
.k-labelbar.is-on{background:var(--c-hot)}
.k-field{display:inline-flex;align-items:center;height:var(--k-field);padding:0 12px;--ctr:6px;color:var(--c-ink);font:500 var(--k-t-body)/1 var(--c-font);
  background:color-mix(in srgb,var(--k-chrome) var(--k-s3),transparent);clip-path:polygon(0 0,calc(100% - var(--ctr)) 0,100% var(--ctr),100% 100%,0 100%)}
.k-field.is-strong{background:color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent)}
.k-key{font:600 var(--k-t-body)/1 var(--c-font);color:var(--c-glow);white-space:nowrap}
.k-key::before{content:"[ ";color:var(--k-chrome)} .k-key::after{content:" ]";color:var(--k-chrome)}

/* ---- readout: one number, a warm name under it ---------------------------------------------------------------- */
.k-readout{position:relative;display:inline-grid;gap:2px;padding:12px 16px 12px 14px;
  background:
    linear-gradient(var(--k-chrome2),var(--k-chrome2)) 0 0/2px 2px no-repeat,linear-gradient(var(--k-chrome2),var(--k-chrome2)) 100% 0/2px 2px no-repeat,
    linear-gradient(var(--k-chrome2),var(--k-chrome2)) 0 100%/2px 2px no-repeat,linear-gradient(var(--k-chrome2),var(--k-chrome2)) 100% 100%/2px 2px no-repeat,
    color-mix(in srgb,var(--k-chrome) var(--k-s1),transparent)}
.k-readout>b{font:400 var(--k-t-big)/1 var(--c-num);color:var(--c-ink)}
.k-readout>span{font:600 var(--k-t-label)/1.1 var(--c-font);color:var(--c-hot)} .k-readout>span::after{content:" ="}
.k-readout>small{font:500 var(--k-t-cap)/1.3 var(--c-font);color:var(--c-ink3)}
.k-readout.k-small>b{font-size:24px} .k-readout.k-small>span{font-size:var(--k-t-body)}
.k-readout.k-large{padding:14px 22px 14px 18px} .k-readout.k-large>b{font:400 var(--k-t-display)/.9 var(--c-num);color:var(--c-glow)}

/* ---- rows: a number, words, a tag, a bar at the end --------------------------------------------------------------- */
.k-rows{display:grid;gap:var(--k-gap)}
.k-row{position:relative;display:grid;grid-template-columns:40px minmax(0,1fr) auto;gap:12px;align-items:center;height:var(--k-row);padding:0 calc(var(--k-bar) + 10px) 0 8px;
  background:color-mix(in srgb,var(--k-chrome) var(--k-s2),transparent)}
.k-row::after{content:"";position:absolute;right:0;top:0;bottom:0;width:1px;background:var(--k-chrome2)}
.k-row>b{font:400 var(--k-t-num)/1 var(--c-num);color:var(--c-ink);text-align:right}
.k-row>span{font:500 var(--k-t-body)/1.2 var(--c-font);color:var(--c-ink2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.k-row>i{font:600 var(--k-t-body)/1 var(--c-font);font-style:normal;color:var(--c-ink3)}
.k-row.is-hot>b{color:var(--c-hot)} .k-row.is-on{background:color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent)}
.k-row.k-eng{grid-template-columns:minmax(0,auto) minmax(0,1fr);height:28px;padding-left:calc(var(--k-bar) + 10px);background:none}
.k-row.k-eng::before{content:"";position:absolute;left:0;top:4px;bottom:4px;width:3px;background:var(--e,var(--c-holo2))} .k-row.k-eng::after{content:none}
.k-row.k-eng>b{font-size:var(--k-t-label);text-align:left;color:var(--e,var(--c-ink))}
.k-row.k-act{grid-template-columns:var(--k-icon) minmax(0,1fr) auto;height:32px;padding-left:10px}
.k-row.k-act>.k-icon{color:var(--c-holo2)} .k-row.k-act>span{font-size:var(--k-t-label);color:var(--c-ink)} .k-row>.k-key{color:var(--c-glow)}
.k-row.k-act.is-on>.k-icon{color:var(--c-glow)}
.k-radio{display:inline-block;width:13px;height:13px;border:1px solid var(--k-chrome2);border-radius:50%;vertical-align:-2px}
.k-radio.is-on{background:radial-gradient(circle,var(--c-hot) 0 2.5px,transparent 3px)}

/* ---- bars ------------------------------------------------------------------------------------------------------------ */
.k-prog{position:relative;height:6px;padding:0 9px;background:
  linear-gradient(var(--k-chrome2),var(--k-chrome2)) 0 50%/5px 12px no-repeat,linear-gradient(var(--k-chrome2),var(--k-chrome2)) 100% 50%/5px 12px no-repeat}
.k-prog>i{display:block;height:100%;background:repeating-linear-gradient(to right,color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent) 0 1.4px,transparent 1.4px 5.8px)}
.k-prog>i>i{position:relative;display:block;height:100%;width:var(--v,50%);background:var(--c-holo2)}
.k-prog>i>i::after{content:"";position:absolute;right:0;top:0;bottom:0;width:2px;background:var(--c-glow)}
.k-prog.is-hot>i>i{background:var(--c-hot)}
.k-state{display:inline-flex;align-items:center;gap:7px;font:400 24px/1 var(--c-num);color:var(--c-ink)}
.k-state>i{width:13px;height:13px;border:1px solid var(--c-ink3);background:var(--st,#000)}

/* ---- marks: what stands at corners, on points and between things ------------------------------------------------------ */
.k-cross{display:inline-block;width:calc(var(--k-cross)*2 + 1px);height:calc(var(--k-cross)*2 + 1px);
  background:linear-gradient(var(--k-chrome),var(--k-chrome)) 50% 50%/100% 1px no-repeat,linear-gradient(var(--k-chrome),var(--k-chrome)) 50% 50%/1px 100% no-repeat;opacity:.7}
.k-corner{display:inline-block;width:var(--k-cut);height:var(--k-cut);background:var(--k-chrome2);clip-path:polygon(0 0,100% 0,0 100%)}
.k-dots{display:inline-block;width:var(--k-dot);height:var(--k-dot);background:var(--k-chrome2);box-shadow:5px 0 var(--k-chrome2),0 5px var(--k-chrome2)}
.k-mark{display:inline-block;width:13px;height:13px;border:1px solid var(--k-chrome2);border-radius:50%;background:radial-gradient(circle,var(--c-glow) 0 1.5px,transparent 2px)}
.k-frame{position:relative}
.k-frame::before,.k-frame::after{content:"";position:absolute;width:34px;height:34px;border:1px solid var(--k-chrome);opacity:.7;pointer-events:none}
.k-frame::before{left:0;top:0;border-right:0;border-bottom:0} .k-frame::after{right:0;bottom:0;border-left:0;border-top:0}
.k-rule{height:9px;background:
  linear-gradient(var(--k-chrome),var(--k-chrome)) 0 100%/100% 1px no-repeat,
  repeating-linear-gradient(to right,var(--k-chrome) 0 1px,transparent 1px 128px) 0 0/100% 8px no-repeat,
  repeating-linear-gradient(to right,color-mix(in srgb,var(--k-chrome) 70%,transparent) 0 1px,transparent 1px 32px) 0 5px/100% 3px no-repeat}

/* ---- drawn things: gauges, charts, leaders (classes for SVG) --------------------------------------------------------------- */
.k-g-disc{fill:var(--k-chrome);fill-opacity:.15} .k-g-ring{fill:none;stroke:var(--k-chrome2);stroke-width:.75} .k-g-dot{fill:var(--c-glow)}
.k-g-arc{fill:none;stroke:var(--c-holo2);stroke-width:5} .k-g-arc.is-hot{stroke:var(--c-hot)} .k-g-arc.is-dim{stroke:var(--k-chrome);stroke-opacity:.5}
.k-g-tick{fill:none;stroke:var(--k-chrome);stroke-opacity:.8;stroke-width:1} .k-g-fine{fill:none;stroke:var(--k-chrome);stroke-opacity:.4;stroke-width:1}
.k-c-grid{fill:none;stroke:var(--k-chrome);stroke-opacity:.28;stroke-width:1;stroke-dasharray:2 4}
.k-c-bar{fill:var(--c-holo2);fill-opacity:.8} .k-c-bar.is-hot{fill:var(--c-hot)} .k-c-bar.is-now{fill:var(--c-glow);fill-opacity:1}
.k-c-line{fill:none;stroke:var(--e,var(--c-holo2));stroke-width:1.5} .k-c-dot{fill:var(--e,var(--c-holo2))}
.k-c-fib{fill:none;stroke:var(--e,var(--c-holo2));stroke-width:.6;stroke-opacity:.34} .k-c-pt{fill:var(--e,var(--c-holo2))}
.k-c-link{fill:none;stroke:var(--k-chrome2);stroke-width:.6;stroke-opacity:.4} .k-c-link.is-on{stroke:var(--c-glow);stroke-opacity:.9;stroke-width:.9}
.k-c-node{fill:var(--k-chrome2);fill-opacity:.55} .k-c-node.is-on{fill:var(--c-hot);fill-opacity:1}
.k-c-now{fill:none;stroke:var(--c-hot);stroke-width:1.5} .k-c-stem{fill:none;stroke:var(--k-chrome);stroke-opacity:.7;stroke-width:1}
.k-lead{fill:none;stroke:var(--c-hot);stroke-width:1} .k-lead.is-dash{stroke-dasharray:3 3}
svg text.k-tag{fill:var(--c-ink3)} svg text.k-cap{fill:var(--c-ink2)} svg text.k-num{fill:var(--c-ink)} svg text.k-big{fill:var(--c-ink)} svg text.k-warm{fill:var(--c-hot)}

/* ---- light -----------------------------------------------------------------------------------------------------------------------
   The specification's levels, as multiples of paper white (--k-l-chrome, --k-l-lit, --k-l-peak):
     chrome       line work and plates: the hologram's two colours at that level, --k-chrome and --k-chrome2
     paper white  every word, number, icon and state; every fill, the warm one of the thing in use among them
     lit          lines and points only: the bar of the instrument in use, a leader, a wire that carries, a series'
                  line, how far work has come, the focus
     peak         a spark, white: where something happens now, the newest sample of a series; what changed in the
                  generation shown, in its own colour; and the most a cell glows in the tenth of a second after it
                  changed: white in a rule of two states, its state's own colour in a rule of more, 5 times as bright
                  in the frame it changed, falling back to once over --k-fall. A visual lights its marks this way
                  with its own pictures, made in the page (ui/tools/vis/vis.js), and its cells through the GPU
   A style sheet cannot write a colour above paper white, so each lit colour is a picture of itself: one colour with a
   gain map (light/*.jpg, made by ui/tools/kit.py), which a display with the headroom shows at its level and any other
   shows as the plain colour. A fill takes the picture as its background, at exactly its own size and with square
   corners, or it is drawn plain. A line of a drawing cannot take one, so a layer lies over the drawing, cut to the
   line: .k-light in a .k-stage, whose --k-m is the line as a mask. Nothing is lit that has no second sign. */
.app{--k-chrome:color-mix(in srgb-linear,var(--c-holo) calc(var(--k-l-chrome)*100%),#000);--k-chrome2:color-mix(in srgb-linear,var(--c-holo2) calc(var(--k-l-chrome)*100%),#000);
  --k-lit-hot:url("light/hot.jpg");--k-lit-focus:url("light/focus.jpg");--k-lit-glow:url("light/glow.jpg");--k-peak:url("light/peak.jpg")}
.k-lit{background:var(--lit-c,var(--c-hot))} .k-lit.is-focus{--lit-c:var(--c-accent);--lit:var(--k-lit-focus)} .k-lit.is-glow{--lit-c:var(--c-glow);--lit:var(--k-lit-glow)}
.k-peak{background:#fff} .k-spark{display:inline-block;width:var(--k-dot);height:var(--k-dot);background:#fff}
/* a cell that has just changed: white in a rule of two states; in a rule of more (.is-own) its state's own colour, lit by that colour's picture in --st-lit */
.k-changed{position:relative} .k-changed::after{content:"";position:absolute;inset:0;pointer-events:none;background:#fff;animation:k-fall var(--k-fall) linear both}
.k-changed.is-own::after{background:var(--st,#000)}
.k-stage{position:relative;flex:none} .k-stage>svg{display:block;width:100%;height:100%}
.k-light{display:none;position:absolute;inset:0;pointer-events:none;background:var(--lit,var(--k-lit-hot)) 0 0/100% 100% no-repeat;
  -webkit-mask:var(--k-m) 0 0/100% 100% no-repeat;mask:var(--k-m) 0 0/100% 100% no-repeat}
/* the focus: a hairline in its colour, inside the thing's own edge since a corner of it may be cut */
.k-focus{position:relative}
.k-focus::after{content:"";position:absolute;inset:0;width:auto;height:auto;padding:var(--c-hair);pointer-events:none;background:var(--c-accent);
  -webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);-webkit-mask-composite:xor;mask:linear-gradient(#000 0 0) content-box exclude,linear-gradient(#000 0 0)}
.k-state.is-lit>i{border-color:var(--c-ink)}
@media (dynamic-range:high){
  .k-lit{background:var(--lit,var(--k-lit-hot)) 0 0/100% 100% no-repeat}
  .k-peak,.k-spark,.k-changed::after{background:var(--k-peak) 0 0/100% 100% no-repeat}
  .k-changed.is-own::after{background:var(--st-lit,var(--st,#000)) 0 0/100% 100% no-repeat}
  .k-light{display:block}
  .k-focus::after{background:var(--k-lit-focus) 0 0/100% 100% no-repeat}
  .k-bar-hot.k-bar-l::before,.k-bar-hot.k-bar-r::after{background:var(--k-lit-hot) 0 0/100% 100% no-repeat}
  .k-prog>i>i::after{background:var(--k-lit-glow) 0 0/100% 100% no-repeat}
  .k-state.is-lit>i{background:var(--st-lit,var(--st,#000)) 0 0/100% 100% no-repeat}
  .k-lamp.is-on::before,.k-lamp.is-on::after{background:var(--lamp,var(--k-peak)) 0 0/100% 100% no-repeat}
  .k-kc.is-down::after{background:var(--k-lit-focus) 0 0/100% 100% no-repeat}
  .k-kc.is-hit::after{background:var(--k-peak) 0 0/100% 100% no-repeat}
}
/* a person's own limit, on any element and all it holds: nothing past white; or the browser's softer share of the headroom */
.k-light-off{dynamic-range-limit:standard} .k-light-soft{dynamic-range-limit:constrained}

/* ---- motion ---------------------------------------------------------------------------------------------------------------------- */
@keyframes k-move{from{translate:var(--dx,0) var(--dy,var(--k-slide))}to{translate:0 0}}
@keyframes k-fade{from{opacity:0}to{opacity:1}}
@keyframes k-flicker{0%{opacity:.15}14%{opacity:.15}28%{opacity:.5}42%{opacity:.1}56%{opacity:.02}70%{opacity:.85}84%{opacity:.15}100%{opacity:1}}
@keyframes k-draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
/* A turn is a `transform`, not a `rotate`: on a part of an SVG drawing the browser moves a transform by itself, and
   for the single property it lays the whole page out again at every frame, for as long as the thing turns. */
@keyframes k-turn{to{transform:rotate(360deg)}}
@keyframes k-pulse{from{opacity:.45}to{opacity:1}}
@keyframes k-fall{from{opacity:1}to{opacity:0}}
.k-in{animation:k-move var(--k-move) var(--k-ease) both,k-fade var(--k-fade) linear both;animation-delay:calc(var(--i,0)*var(--k-step))}
.k-in-left{--dx:var(--k-slide);--dy:0px}
.k-in-fade{animation:k-fade var(--k-fade) linear both;animation-delay:calc(var(--i,0)*var(--k-tick))}
.k-in-flicker{animation:k-flicker .56s steps(1,end) both;animation-delay:calc(var(--i,0)*var(--k-tick))}
.k-in-draw{stroke-dasharray:1;animation:k-draw var(--k-move) var(--k-ease) both;animation-delay:calc(var(--i,0)*var(--k-step))}
.k-turn{transform-box:fill-box;transform-origin:center;animation:k-turn var(--k-turn) linear infinite} .k-turn.is-back{animation-direction:reverse}
.k-pulse{animation:k-pulse 1.1s ease-in-out infinite alternate}
@media (prefers-reduced-motion:reduce){[class*="k-in"],.k-turn,.k-pulse{animation:none!important} .k-changed::after{animation:none!important;opacity:0}}
'''

# the controls (ui/tools/controls.py), before the motion
CSS = CSS.replace("\n/* ---- motion ---", "\n" + controls.CSS.strip("\n") + "\n\n/* ---- motion ---", 1)
CSS = CSS.replace("__LAMP_CSS__", " ".join(
    f'.k-lamp.is-{fam}{{--e:var({tok});--lamp:url("light/lamp-{tok[4:]}.jpg")}}' for fam, tok in pictos.FAMILIES))
# in the specification the icons' rules stand in their own block, and the pictures of light lie one directory down
SPEC_CSS =CSS.replace("__ICON_CSS__\n", "").replace('url("light/', 'url("kit/light/')
CSS = CSS.replace("__ICON_CSS__", icons.CSS)


def ic(name, cls=""):
    """An icon of the set, by its name."""
    return f'<svg class="k-icon{" " + cls if cls else ""}" aria-hidden="true"><use href="#i-{name}"/></svg>'


# ---- geometry -------------------------------------------------------------------------------------------
def polar(cx, cy, r, deg):
    a = math.radians(deg)
    return cx + r * math.cos(a), cy + r * math.sin(a)


def arc(cx, cy, r, a0, a1):
    x0, y0 = polar(cx, cy, r, a0)
    x1, y1 = polar(cx, cy, r, a1)
    return f"M{x0:.1f},{y0:.1f}A{r},{r} 0 {1 if a1 - a0 > 180 else 0} 1 {x1:.1f},{y1:.1f}"


def gauge(cx, cy, arcs, label="", value=""):
    """The reference's ring gauge: a disc, a ring inside it, a smaller disc, a point, and arcs of five pixels."""
    o = [f'<circle class="k-g-disc" cx="{cx}" cy="{cy}" r="60.5"/><circle class="k-g-ring" cx="{cx}" cy="{cy}" r="55"/>',
         f'<circle class="k-g-disc" cx="{cx}" cy="{cy}" r="31"/><circle class="k-g-dot" cx="{cx}" cy="{cy}" r="2.9"/>']
    for a0, a1, cls in arcs:
        lit = ' data-lit="hot"' if cls == "is-hot" else ""
        o.append(f'<path class="k-g-arc {cls}"{lit} d="{arc(cx, cy, 55, a0, a1)}"/>')
    if label:
        o.append(f'<text class="k-label" x="{cx - 60}" y="{cy - 74}" style="font:500 15px var(--c-font);fill:var(--c-ink)">{label}</text>')
    if value:
        o.append(f'<text x="{cx - 60}" y="{cy + 78}" style="font:500 12px var(--c-font);fill:var(--c-ink2)">{value}</text>')
    return "".join(o)


LIT_STROKE = {"k-g-arc": 5, "k-lead": 1, "k-c-link": 0.9, "k-c-now": 1.5}


def stage(w, h, inner, style=""):
    """A drawing with its light. Every shape marked data-lit lies again, white, in a mask over the drawing: one layer
    a lit colour, shown where the display has the headroom. The drawing fills its stage, so the layer fits it."""
    layers = {}
    for m in re.finditer(r"<(path|circle|rect|line)\b([^>]*?)/>", inner):
        attrs = m.group(2)
        name = re.search(r'data-lit="([a-z-]+)"', attrs)
        if not name:
            continue
        cls = (re.search(r'class="([^"]*)"', attrs) or (0, ""))[1].split()
        st = (re.search(r'style="([^"]*)"', attrs) or (0, ""))[1]
        geom = " ".join(f'{k}="{v}"' for k, v in re.findall(r'(?<![-\w])(d|cx|cy|r|x|y|width|height|x1|y1|x2|y2)="([^"]*)"', attrs))
        width = next((LIT_STROKE[c] for c in cls if c in LIT_STROKE), None)
        own = re.search(r"stroke-width:([\d.]+)", st)
        if width is None and not own and "stroke:" not in st:
            shape = f'<{m.group(1)} {geom} fill="#fff"/>'
        else:
            dash = "3 3" if "is-dash" in cls else (re.search(r"stroke-dasharray:([\d. ]+)", st) or (0, ""))[1].strip()
            shape = f'<{m.group(1)} {geom} stroke="#fff" stroke-width="{own.group(1) if own else width or 1}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"
        layers.setdefault(name.group(1), []).append(shape)
    out = f'<div class="k-stage" style="width:{w}px;height:{h}px{style}"><svg viewBox="0 0 {w} {h}">{inner}</svg>'
    for name, shapes in layers.items():
        mask = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" fill="none">' + "".join(shapes) + "</svg>"
        uri = urllib.parse.quote(mask, safe=" =/:,.-")
        out += f"""<i class="k-light" style="--lit:var(--k-lit-{name});--k-m:url('data:image/svg+xml,{uri}')"></i>"""
    return out + "</div>"


def meter(w, h, n=64, every=64, caption=True):
    """A meter: the strips stepped in every 64th generation of the showcase pattern up to the one the mockup shows, a
    bar a sample, the newest at the right and lit."""
    d = os.path.join(ROOT, "research", "out", "figparts")
    part = json.load(open(os.path.join(d, "figparts.json"), encoding="utf-8"))["tiles"]["squares"]
    series = struct.unpack(f"<{part['gens'] * 4}I", open(os.path.join(d, part["series"]), "rb").read())
    gen = part["snaps"][0]["g"]
    v = series[2::4][gen - 1 - (n - 1) * every:gen:every]
    assert part["name"] == "squares.rle" and len(v) == n and v[-1] == part["snaps"][0]["strips"]
    x0, x1, y0, y1 = 50, w - 86, 12, h - (24 if caption else 8)
    top = max(v)
    pitch = (x1 - x0) / n
    o = [f'<path class="k-c-grid" d="M{x0},{y0}H{x1}M{x0},{y1}H{x1}"/>',
         f'<text class="k-tag" x="{x0 - 8}" y="{y0 + 3.5}" text-anchor="end" style="font:600 10px var(--c-font)">{top:,}</text>',
         f'<text class="k-tag" x="{x0 - 8}" y="{y1 + 3.5}" text-anchor="end" style="font:600 10px var(--c-font)">0</text>']
    for i, q in enumerate(v):
        bh = (y1 - y0) * q / top
        now = i == n - 1
        o.append(f'<rect class="k-c-bar{" is-now" if now else ""}"{LIT_GLOW if now else ""} x="{x0 + i * pitch:.1f}" y="{y1 - bh:.1f}" width="{pitch - 1.5:.1f}" height="{bh:.1f}"/>')
    o.append(f'<text x="{x1 + 10}" y="{y1 - (y1 - y0) * v[-1] / top + 4:.1f}" style="font:600 12px var(--c-font);fill:var(--c-glow)">{v[-1]:,}</text>')
    if caption:
        o.append(f'<text class="k-tag" x="{x0}" y="{h - 6}" style="font:600 10px var(--c-font)">strips stepped in a generation · every {every}th, from {gen - (n - 1) * every:,} to {gen:,}</text>')
    return "".join(o), gen, every


def tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def fans(w, h, own=None):
    """bench-xl as fans: a fibre a case from the engine that finished first (the reference's way with a graph).
    `own`: the end of one case's path; its fibre is drawn again in the warm colour, lit, with a ring where it ends."""
    bench = [r for r in tsv(os.path.join(ROOT, "research", "logs", "2026-12-01", "bench-xl.tsv")) if r["golly_s"] and r["ghl_gpu_s"]]
    x0, x1, y0, y1 = 46, w - 14, 24, h - 96
    root_y = h - 46

    def kind(r):
        e = r["engines"].split(" | ")[1].strip()
        return 2 if e.startswith("Gpu") else 1 if e.startswith("HostCells") or e.startswith("HostEvents") else 0

    def bx(g):
        return x0 + (x1 - x0) * (math.log10(g) + 5) / 7

    def by(v):
        return y1 - (y1 - y0) * (math.log10(max(0.2, v)) + 0.7) / 4.5
    o = ['<path class="k-c-grid" d="' + "".join(f"M{x0 - 6},{by(10.0 ** d):.1f}H{x1}" for d in range(4)) + '"/>']
    for d, lab in enumerate(("1×", "10×", "100×", "1,000×")):
        o.append(f'<text class="k-tag" x="{x0 - 10}" y="{by(10.0 ** d) + 3.5:.1f}" text-anchor="end" style="font:600 10px var(--c-font)">{lab}</text>')
    o.append('<path class="k-g-tick" d="' + "".join(f"M{bx(10.0 ** d):.1f},{y0 - 5}v5" for d in (-4, -2, 0)) + '"/>')
    for d, lab in ((-4, "0.1 ms"), (-2, "10 ms"), (0, "1 s")):
        o.append(f'<text x="{bx(10.0 ** d):.1f}" y="{y0 - 9}" text-anchor="middle" style="font:600 10px var(--c-font);fill:var(--c-ink3)">{lab}</text>')
    for k, (eng, name) in enumerate((("--c-eng-recursion", "recursion"), ("--c-eng-tiles", "CPU cells"), ("--c-eng-gpu", "GPU"))):
        rx = x0 + (x1 - x0) * (k + 0.5) / 3
        fib = pts = ""
        n = 0
        for r in bench:
            if kind(r) != k:
                continue
            n += 1
            g, t = float(r["golly_s"]), float(r["ghl_gpu_s"])
            x, y = bx(g), by(g / t)
            fib += f"M{rx:.1f},{root_y}C{rx:.1f},{root_y - 0.62 * (root_y - y):.1f} {x:.1f},{y + 0.3 * (root_y - y):.1f} {x:.1f},{y:.1f}"
            pts += f"M{x - 1:.1f},{y:.1f}a1,1 0 1,0 2,0a1,1 0 1,0 -2,0"
        o.append(f'<g style="--e:var({eng})"><path class="k-c-fib" d="{fib}"/><path class="k-c-pt" d="{pts}"/>'
                 f'<circle class="k-g-ring" cx="{rx:.1f}" cy="{root_y}" r="9"/><circle class="k-c-dot" cx="{rx:.1f}" cy="{root_y}" r="2.4"/>'
                 f'<text x="{rx:.1f}" y="{root_y + 26}" text-anchor="middle" style="font:600 12px var(--c-font);fill:var({eng})">{name}</text>'
                 f'<text class="k-tag" x="{rx:.1f}" y="{root_y + 40}" text-anchor="middle" style="font:600 10px var(--c-font)">{n}</text></g>')
    if own:
        r = next(r for r in bench if r["pattern"].replace("\\", "/").endswith(own))
        g, t = float(r["golly_s"]), float(r["ghl_gpu_s"])
        x, y, rx = bx(g), by(g / t), x0 + (x1 - x0) * (kind(r) + 0.5) / 3
        o.append(f'<path class="k-c-now" data-lit="hot" d="M{rx:.1f},{root_y}C{rx:.1f},{root_y - 0.62 * (root_y - y):.1f} {x:.1f},{y + 0.3 * (root_y - y):.1f} {x:.1f},{y:.1f}"/>'
                 f'<circle class="k-c-now" data-lit="hot" cx="{x:.1f}" cy="{y:.1f}" r="4.5"/>'
                 f'<text x="{x - 9:.1f}" y="{y - 9:.1f}" text-anchor="end" style="font:600 12px var(--c-font);fill:var(--c-hot)">this pattern · {g / t:.1f}×</text>')
    shares = [sum(1 for r in bench if kind(r) == k) for k in range(3)]
    return "".join(o), len(bench), shares


def links(w, h):
    """The rule's inputs and the gates that read them directly: a line a wire (the reference's node links)."""
    ins, gates = [], []
    for line in open(os.path.join(ROOT, "ghl", "src", "rule", "generated", "hutton32.netlist"), encoding="utf-8"):
        t = line.split("#")[0].split()
        if not t:
            continue
        if t[0] == "INPUT":
            ins += t[1:]
        elif t[0] != "OUTPUT" and all(a in ins for a in t[3:]):
            gates.append((t[0], t[2], t[3:]))
    gates = gates[:18]
    yi = {n: 16 + (h - 32) * i / (len(ins) - 1) for i, n in enumerate(ins)}
    o = []
    for j, (g, op, args) in enumerate(gates):
        gy = 16 + (h - 32) * j / (len(gates) - 1)
        on = j % 5 == 2
        for a in args:
            m = (w - 150) * 0.5
            o.append(f'<path class="k-c-link{" is-on" if on else ""}"{LIT_GLOW if on else ""} d="M70,{yi[a]:.1f}C{70 + m:.0f},{yi[a]:.1f} {w - 80 - m:.0f},{gy:.1f} {w - 80},{gy:.1f}"/>')
        o.append(f'<text x="{w - 72}" y="{gy + 3.5:.1f}" style="font:500 10px var(--c-font);fill:var(--c-ink2)">{op.lower()} {g}</text>')
    for n, y in yi.items():
        o.append(f'<text x="62" y="{y + 3.5:.1f}" text-anchor="end" style="font:500 10px var(--c-font);fill:var(--c-ink2)">{n}</text>')
    return "".join(o), len(ins), len(gates)


def bars_and_lines(w, h):
    """This pattern by run length, from the paper's log: bars for the GPU, lines for the engines and for Golly."""
    race = tsv(os.path.join(ROOT, "research", "logs", "2026-11-29", "ghl-squares-runlength.tsv"))
    x0, x1, y0, y1 = 50, w - 86, 14, h - 26

    def rx(g):
        return x0 + (x1 - x0) * (math.log2(g) - 10) / 10

    def ry(s):
        return y1 - (y1 - y0) * (math.log10(s) + 3) / 5
    o = ['<path class="k-c-grid" d="' + "".join(f"M{x0},{ry(10.0 ** d):.1f}H{x1}" for d in range(-3, 3)) + '"/>']
    for d, lab in ((-3, "1 ms"), (-1, "0.1 s"), (1, "10 s")):
        o.append(f'<text class="k-tag" x="{x0 - 8}" y="{ry(10.0 ** d) + 3.5:.1f}" text-anchor="end" style="font:600 10px var(--c-font)">{lab}</text>')
    for r in race:
        g = int(r["generations"])
        y = ry(float(r["ghl_shared_s"]))
        o.append(f'<rect class="k-c-bar" x="{rx(g) - 5:.1f}" y="{y:.1f}" width="10" height="{y1 - y:.1f}" style="fill:var(--c-eng-gpu);fill-opacity:.55"/>')
        o.append(f'<path class="k-c-stem" d="M{rx(g):.1f},{y:.1f}V{y0 + 6}"/><circle class="k-g-dot" cx="{rx(g):.1f}" cy="{y0 + 6}" r="1.6"/>')
        e = g.bit_length() - 1
        o.append(f'<text class="k-tag" x="{rx(g):.1f}" y="{y1 + 15}" text-anchor="middle" style="font:600 10px var(--c-font)">2<tspan dy="-4" style="font-size:7px">{e}</tspan></text>')
    series = []
    for key, eng, name in (("golly_s", "--c-ink3", "Golly"), ("ghl_host_s", "--c-eng-recursion", "recursion"), ("ghl_tiles_s", "--c-eng-tiles", "CPU tiles")):
        pts = [(rx(int(r["generations"])), ry(float(r[key]))) for r in race]
        series.append([pts[-1][1], eng, name, pts])
    series.sort(key=lambda q: q[0])
    for a, b in zip(series, series[1:]):
        b[0] = max(b[0], a[0] + 14)
    for ly, eng, name, pts in series:
        o.append(f'<g style="--e:var({eng})"><path class="k-c-line" d="M' + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>' +
                 "".join(f'<circle class="k-c-dot" cx="{x:.1f}" cy="{y:.1f}" r="2.6"/>' for x, y in pts) +
                 f'<text x="{pts[-1][0] + 10:.1f}" y="{ly + 4:.1f}" style="font:600 12px var(--c-font);fill:var({eng})">{name}</text></g>')
    o.append(f'<text x="{x1 + 10}" y="{y1 - 2}" style="font:600 12px var(--c-font);fill:var(--c-eng-gpu)">GPU</text>')
    return "".join(o)


# ---- the page ---------------------------------------------------------------------------------------------
def top(pairs, n=6, unit=""):
    return ", ".join(f"{k}{unit} ({v})" for k, v in pairs[:n])


def hutton32():
    """Hutton32's 32 colours, as the rule's palette gives them to the drawings (research/out/figparts)."""
    d = json.load(open(os.path.join(ROOT, "research", "out", "figparts", "figparts.json"), encoding="utf-8"))["tiles"]["squares"]
    assert d["rule"] == "Hutton32" and len(d["palette"]) == 32
    return ["#%02x%02x%02x" % tuple(c) for c in d["palette"]]


def controls_page(comp):
    """The controls on the kit's page: one block of every control in a state that shows it, their measures, and the
    map from shadcn/ui's components to the kit."""
    c = controls.counts()
    m, o = controls.map_rows()
    rows = (
        ("Input", "<code>.k-input</code>: 23 high at 15 %, one corner cut 6; an icon of 14, the words in Medium 12, a hint in the third ink; <code>.k-large</code>, 32 high in Medium 15, for the field that is a place's way in, as the settings' search is; a caret of one pixel in the focus colour; its own small buttons of 18", "ours, from the field"),
        ("Switch, check", "<code>.k-switch</code>: 34 × 16 at 30 %, a slab of 12 × 10; on, warm with the slab dark at its end. <code>.k-check</code>: 14 square with a hairline; on, warm with a dark tick; some of a group, a warm bar. The radio is the kit's ring (<code>.k-radio</code>)", "ours: on is warm, as a tool that is on"),
        ("Slider, figure", "<code>.k-slider</code>: the progress bar's ticks, 1.4 every 5.8 and 6 high, pale up to the value; the value a post of 3 × 18 in the glow colour, warm when changed; the shipped value a small mark over the track (<code>--s</code>). <code>.k-number</code>: the figure in Semibold 12, its unit in the third ink, two steps of 14", "ours, from the progress bar"),
        ("Select, list", "<code>.k-select</code>: a field with its arrow; <code>.k-list</code>: rows of 24 on the tip's ground with its pale line on top, the chosen one with a warm tick, the one the keys are on at 30 %", "ours, from the tip"),
        ("Choices, buttons", "<code>.k-seg</code>: 23 high at 10 %, the chosen one warm. <code>.k-btn</code>: 28 high at 30 %, one corner cut 7; the one action a place asks for warm (<code>.is-main</code>), quiet, outlined, a warning", "ours, from the tool"),
        ("Badge, changed, the way back", "<code>.k-badge</code>: 16 high, Semibold 10; teal for what a search found, warm for what is changed. <code>.k-mod</code>: a warm diamond of 7. <code>.k-reset</code>: the shipped value and a small button that puts it back", "ours"),
        ("A state", "<code>.k-chip</code>: 46 × 22, the state's colour in a square of 13 and its number; on, a warm line under it; off, its colour at a third", "ours, from the state"),
        ("Setting", "<code>.k-set</code>: a row: an icon, the name in Semibold 15, what it changes in Medium 12; the control; the shipped value where it is changed. Changed, a warm bar at its left; found by a search, a teal ground and a teal bar at its right; not found while a search is on, dimmed", "ours, after IntelliJ IDEA's settings and Zed's"),
        ("Crumbs, fold, tabs", "<code>.k-crumbs</code>: a page's groups from the top, chevrons of 10 between; <code>.k-fold</code>: a group's head in Semibold 15 in the glow colour, a hairline to the edge; <code>.k-tabs</code>: names in Semibold 15, the one shown with a warm line of 2", "ours"),
        ("Found, note, nothing", "<code>.k-hl</code>: what a search found, teal on a teal ground with a teal hairline under it; <code>.k-note</code>: a line about the place on 5 % with a bar; <code>.k-empty</code>: what was looked for, and the way out", "ours: teal is the look's accent for small marks"),
        ("Light", "chrome and paper white. A control is a fill, and no fill is lit: only the caret and the focus's hairline are, at the lit level", "ours: the specification's levels"),
    )
    what = ("The pieces a person sets a value with, which the kit had none of until the settings window was drawn. They are cut from the field and keep its rules: "
            "what is on or chosen is a warm fill, the keyboard's focus is its hairline and nothing else is in that colour, and what a search found is teal. "
            "The program builds them from egui_component (MIT; its release 0.4.0, for egui 0.37), restyled to these measures, and carries them to the set shadcn/ui has.")
    return comp("controls", "Controls", what, controls.specimens(ic, hutton32()), rows, third="From") + f'''<section class="kc" id="controls-map"><h3>From egui_component, to shadcn/ui's set</h3>
<p>For each of shadcn/ui's {len(controls.MAP)} components: the module of egui_component it starts from, the kit's piece, and where it stands: {c.get("drawn", 0)} drawn with the controls,
{c.get("kit", 0)} pieces of the kit already, {c.get("to draw", 0)} to draw, {c.get("no", 0)} not needed here. Then what the kit has that shadcn/ui has no component for.</p>
<table><tr><th>shadcn/ui</th><th>egui_component</th><th>The kit</th><th>Here</th><th>What for</th></tr>{m}</table>
<table style="margin-top:12px"><tr><th>Ours</th><th>egui_component</th><th>The kit</th><th>Here</th><th>What for</th></tr>{o}</table></section>'''


def page(tokens):
    t = {(x["weight"], x["size"]): x for x in REF["type"]}

    def used(weight, size):
        x = t.get((weight, float(size)))
        return f"{x['count']} times" if x else "rare"
    fan_svg, n_cases, shares = fans(520, 430)

    def share_arc(k):
        return ((-90, -90 + 360 * shares[k] / n_cases, "is-hot" if shares[k] == max(shares) else ""),)

    def pct(k):
        return f"{100 * shares[k] / n_cases:.0f} % · {shares[k]} of {n_cases}"
    link_svg, n_in, n_gates = links(520, 300)
    chart_svg = bars_and_lines(520, 250)
    meter_svg, m_gen, m_every = meter(520, 112)
    mv = REF["motion"]["moves"][0]
    dial = (f'<g class="k-turn"><path class="k-g-fine" d="' + "".join(
        f"M{polar(100, 100, 82, a)[0]:.1f},{polar(100, 100, 82, a)[1]:.1f}L{polar(100, 100, 88 if a % 45 == 0 else 85, a)[0]:.1f},{polar(100, 100, 88 if a % 45 == 0 else 85, a)[1]:.1f}" for a in range(0, 360, 9))
        + f'"/><path class="k-g-arc is-hot" style="stroke-width:3" d="{arc(100, 100, 85, 250, 292)}"/></g>'
        f'<path class="k-g-fine" d="{arc(100, 100, 70, 135, 405)}"/><path class="k-g-tick" d="' + "".join(
            f"M{polar(100, 100, 70, 135 + 13.5 * k)[0]:.1f},{polar(100, 100, 70, 135 + 13.5 * k)[1]:.1f}L{polar(100, 100, 76 if k % 5 == 0 else 73, 135 + 13.5 * k)[0]:.1f},{polar(100, 100, 76 if k % 5 == 0 else 73, 135 + 13.5 * k)[1]:.1f}" for k in range(21))
        + f'"/><path class="k-g-arc" style="stroke:var(--c-eng-tiles);stroke-width:6" d="{arc(100, 100, 63, 135, 135 + 270 * math.log2(44491) / 20)}"/>'
        '<text x="100" y="92" text-anchor="middle" style="font:700 12px var(--c-font);fill:var(--c-eng-tiles)">CPU tiles</text>'
        '<text x="100" y="124" text-anchor="middle" style="font:300 34px var(--c-font);fill:var(--c-ink)">4.45</text>'
        '<text x="100" y="140" text-anchor="middle" style="font:600 10px var(--c-font);fill:var(--c-ink3)">× 10⁴ gen/s</text>'.replace("⁴ gen/s", '<tspan dy="-4" style="font-size:7px">4</tspan><tspan dy="4"> gen/s</tspan>'))
    reticle = (f'<g class="k-turn"><circle cx="70" cy="70" r="24" style="fill:none;stroke:var(--c-accent);stroke-dasharray:2 6"/></g>'
               f'<g class="k-turn is-back" style="--k-turn:40s"><path class="k-lead" style="stroke-width:2" d="{arc(70, 70, 38, 20, 80)}{arc(70, 70, 38, 200, 250)}"/>'
               f'<circle cx="70" cy="70" r="46" style="fill:none;stroke:var(--c-holo);stroke-opacity:.6;stroke-dasharray:1 9"/></g>'
               '<rect data-lit="focus" x="38" y="64.5" width="64" height="11" style="fill:none;stroke:var(--c-accent)"/><rect data-lit="focus" x="66.5" y="66.5" width="7" height="7" style="fill:none;stroke:var(--c-accent);stroke-width:1.5"/>')

    def comp(cid, name, what, specimen, rows, cls="", third="Measured in the reference"):
        body = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
        return (f'<section class="kc" id="{cid}"><h3>{name}</h3><p>{what}</p><div class="spec k-ground k-glow {cls}">{specimen}</div>'
                f'<table><tr><th>Part</th><th>In the kit</th><th>{third}</th></tr>{body}</table></section>')

    means = icons.meanings()
    keys = {k["action"]: k for k in icons.keys()}
    n_l, n_b = icons.counts()

    def act_row(action, cls=""):
        k = keys[action]
        return (f'<div class="k-row k-act{" " + cls if cls else ""}">{ic(k["icon"])}<span>{k["label"]}</span>'
                + (f'<i class="k-key">{k["key"]}</i>' if k.get("key") else '<i>by name</i>') + "</div>")

    def key_line(action):
        k = keys[action]
        return f'<span><span class="k-key">{k["key"]}</span> {ic(k["icon"], "k-small")} <span class="k-body">{k["label"]}</span></span>'
    iconset = "".join(
        f'<div class="set"><b>{group}</b><div>' + "".join(
            f'<span{" class=lab" if where == icons.B else ""} title="{means[name][3]}">{ic(name)}<small>{name}</small></span>' for name, where, _, _ in items)
        + "</div></div>" for group, items in icons.ICONS)

    colours = (
        ("--c-ramp0", "Ground, centre", "the ramp's middle"), ("--c-bg", "Ground, edge", "where the ramp ends"), ("--c-holo", "Hologram", "most line work and every plate"),
        ("--c-holo2", "Hologram, light", "bars, rings, the nearer line"), ("--c-glow", "Glow", "heads; what light spreads in"), ("--c-hot", "Hot", "the one in use; names under numbers; leaders"),
        ("--c-cool", "Cool", "a second series, small marks"), ("--c-odd", "Odd", "one thing a screen at most"), ("--c-ink", "Ink", "numbers and words that are read"),
        ("--c-ink2", "Second ink", "body words"), ("--c-ink3", "Third ink", "tags, units"), ("--c-accent", "Focus", "the keyboard's focus only"),
        ("--c-eng-recursion", "Recursion", "engine"), ("--c-eng-tiles", "CPU tiles", "engine"), ("--c-eng-events", "Events", "engine"), ("--c-eng-gpu", "GPU", "engine"))
    # the levels each colour is used at
    use = {"--c-ramp0": ("paper",), "--c-bg": ("paper",), "--c-holo": ("chrome",), "--c-holo2": ("chrome", "paper"), "--c-glow": ("paper", "lit"),
           "--c-hot": ("paper", "lit"), "--c-cool": ("paper",), "--c-odd": ("paper",), "--c-ink": ("paper",), "--c-ink2": ("paper",), "--c-ink3": ("paper",),
           "--c-accent": ("lit",), "--c-eng-recursion": ("paper",), "--c-eng-tiles": ("paper",), "--c-eng-events": ("paper",), "--c-eng-gpu": ("paper",),
           "#FFFFFF": ("paper", "peak")}
    names = dict(LEVELS)
    chip = {"--c-holo": "var(--k-chrome)", "--c-holo2": "linear-gradient(90deg,var(--k-chrome2) 50%,var(--c-holo2) 50%)"}

    def n0(v):
        return f"{v:.0f}" if v >= 10 else f"{v:.1f}"

    def at(v):
        return "; ".join(f"{names[lv].lower()}, {n0(nits(v, lv))} nits" for lv in use[v])
    sw = "".join(f'<div class="sw"><i style="background:{chip.get(v, "var(" + v + ")")}"></i><b>{n}</b><code>{v}</code><span>{d}<br>{at(v)}</span></div>' for v, n, d in colours)
    x = {k: f"{TIMES[k]:g}" for k in TIMES}
    patch = {
        "chrome": '<i style="background:color-mix(in srgb-linear,#fff calc(var(--k-l-chrome)*100%),#000)"></i><i style="background:color-mix(in srgb-linear,var(--c-hot) calc(var(--k-l-chrome)*100%),#000)"></i>',
        "paper": '<i style="background:#fff"></i><i style="background:var(--c-hot)"></i>',
        "lit": '<i class="k-lit" style="--lit-c:#fff;--lit:url(light/white-lit.jpg)"></i><i class="k-lit"></i>',
        "peak": '<i class="k-peak"></i><i class="k-lit" style="--lit:url(light/hot-peak.jpg)"></i>'}
    stands = {
        "chrome": ("Every plate and every fill at a strength; hairlines, rings, ticks, grids, stems and marks; the plain bar at a plate's edge; the brackets of a key. "
                   "They are drawn in <code>--k-chrome</code> and <code>--k-chrome2</code>, the hologram's two colours at this level.", "Not lit."),
        "paper": ("Every word, number and icon; a state's square; a series of a chart and the arc of a gauge; the fill of the thing in use, which is warm. "
                  "No fill of the kit is brighter than this.", "Not lit."),
        "lit": ("Lines and points only: the warm bar of the instrument in use; a leader; a wire that carries; a gauge's warm arc; the newest sample of a meter and how far work "
                "has come; the focus.",
                "Its colour: warm, pale, or the focus's, among blue. The focus is a hairline in any light."),
        "peak": ("A spark; the most a cell glows in the tenth of a second after it changed (<code>.k-changed</code>, which falls back over <code>--k-fall</code>): white in a rule of two "
                 f"states, its state's own colour in a rule of more (<code>.is-own</code>), {GLOW_MAX:g} times as bright as at paper white in the frame it changed and falling back to once; "
                 "the pictogram of a lamp that is on, in its own colour as bright as the peak lets that colour be.",
                 "A changed cell is in the changed-cells overlay too; a spark is dressing and says nothing; a lamp that is on has all its colour and a bar under it.")}
    level_rows = "".join(
        f'<tr><td><b>{name}</b><br>{NITS[lv]:.0f} nits</td><td><code>--k-l-{lv}</code><br>{x[lv]} ×</td><td><div class="pt">{patch[lv]}</div>'
        f'<small>{n0(nits("#FFFFFF", lv))} and {n0(nits("--c-hot", lv))} nits</small></td><td>{stands[lv][0]}</td><td>{stands[lv][1]}</td></tr>' for lv, name in LEVELS)
    nit_rows = "".join(
        f"<tr><td>{n}</td>" + "".join(f"<td>{n0(nits(v, lv))}</td>" if lv in use[v] else '<td class="no">·</td>' for lv, _ in LEVELS) + "</tr>"
        for v, n in (("#FFFFFF", "White: a state at full white; a spark"),) + tuple((v, n) for v, n, _ in colours if v not in ("--c-ramp0", "--c-bg")))
    light = f'''<h3 style="margin-top:34px" id="light">Light</h3>
<p>A colour here is a hue at a level. The specification gives the levels in nits and says what each is for (<a href="../spec.html#look">the look</a>, <i>Light, in nits</i>);
the kit keeps them as multiples of paper white, {x["chrome"]}, 1, {x["lit"]} and {x["peak"]}, so that they follow the white a person sets. A level multiplies a colour's own light, so
a saturated colour at a level is dimmer than white at it, and the nits named with each colour are its own. Two rules sort the kit's pieces: a fill is never brighter than paper
white, and what is lit is a line or a point that says what is happening now.</p>
<p class="lsw"><span>This display <b id="k-dr">is being asked</b>.</span> <span>Light</span> <button type="button" data-l="" aria-pressed="true">full</button><button type="button" data-l="k-light-soft" aria-pressed="false">soft</button><button type="button" data-l="k-light-off" aria-pressed="false">off</button></p>
<table class="lv"><tr><th>Level</th><th>Of paper white</th><th>White and warm at it</th><th>What of the kit stands at it</th><th>Its other sign</th></tr>{level_rows}
<tr><td><b>Mean of a frame</b><br>{NITS["mean"]:.0f} nits</td><td><code>--c-nits-mean</code></td><td></td><td colspan="2">A limit, not a level, and the program's to hold: a frame whose mean
would pass it is dimmed as a whole. The kit keeps out of its way. A white fill at the lit level could cover {100 * NITS["mean"] / NITS["lit"]:.0f} % of a frame before the mean alone came to the limit,
and at the peak {100 * NITS["mean"] / NITS["peak"]:.0f} %; the widest thing the kit lights is a bar of 4 pixels.</td></tr></table>
<div class="spec k-ground" style="margin-top:14px;align-items:center">
<div class="k-plate k-s2 k-cut-tr k-bar-l k-bar-hot k-panel" style="width:214px"><p class="k-label" style="margin:0">The instrument in use</p><p class="k-body" style="margin:4px 0 0">its bar is lit; its words are not</p></div>
<div class="cap2"><span class="k-field k-focus">64 gen/s</span><small>the focus</small></div>
<div class="cap2"><span class="k-state is-lit" style="--st:#00FF80;--st-lit:url(light/state.jpg)"><i></i>25</span><small>a state whose cells glow, where that is chosen</small></div>
<div class="cap2"><span class="k-state" style="--st:#5959FF;--st-lit:url(light/state-9.jpg)"><i class="k-changed is-own d-fall"></i>9</span><small>changed, 32 states: its own colour, {GLOW_MAX:g} ×, then back</small></div>
<div class="cap2"><span class="k-state" style="--st:#FFFFFF"><i class="k-changed d-fall"></i>1</span><small>changed, two states: white, {GLOW_MAX:g} ×, then back</small></div>
<div class="cap2"><span style="display:inline-flex;gap:9px;height:24px;align-items:center"><i class="k-spark"></i><i class="k-spark"></i><i class="k-spark"></i></span><small>sparks, at the peak</small></div>
<div class="cap2"><div class="k-prog" style="--v:62%;width:170px;margin:9px 0"><i><i></i></i></div><small>how far work has come</small></div>
</div>
<table class="nit"><tr><th>Colour, in nits at the levels it is used at</th>{"".join(f"<th>{name}, {NITS[lv]:.0f}</th>" for lv, name in LEVELS)}</tr>{nit_rows}</table>
<p style="margin-top:12px">A browser shows a level above paper white only on a display in HDR, and only as a picture: each lit colour is a small image of itself with a gain map
(<code>ui/kit/light</code>), laid as a fill's background or over a line of a drawing. On any other display the same page draws the plain colours. The specimens above stand outside
the kit's glow so that they can be compared with the lit pieces further down, which stand in it. The program has no such pictures: it multiplies a token's colour by its level in linear light.</p>'''
    strengths = "".join(f'<div><i class="k-plate {c}" style="display:block;height:44px"></i><b>{p}</b><span>{u}</span></div>' for c, p, u in (
        ("k-s1", "5 %", "the ground of a readout"), ("k-s2", "10 %", "a row, a quiet plate"), ("k-s3", "15 %", "a field, a gauge's disc"),
        ("k-s4", "30 %", "a field that matters"), ("k-s5", "50 %", "a tile; half a bar"), ("k-s6", "75 %", "a label bar")))
    scale = "".join(f'<tr><td><span class="{c}"{st}>{s}</span></td><td><code>.{c.split()[0]}</code></td><td>{w} {px}</td><td>{u}</td></tr>' for c, st, s, w, px, u in (
        ("k-display", ' style="font-size:64px"', "N", "Regular", "100 px (shown at 64)", "a letter that names a region: " + used("Regular", 100)),
        ("k-big", "", "20,480", "Share Tech Mono", "50 px", "one number a plate is about"),
        ("k-head", "", "FRAMES", "Medium", "30 px", "a plate's head: " + used("Medium", 30)),
        ("k-num", "", "03", "Share Tech Mono", "20 px", "the number of a row"),
        ("k-label", "", "CPU tiles", "Medium, Semibold", "15 px", "a name, a value's label: " + used("Medium", 15) + " and " + used("Semibold", 15)),
        ("k-body", "", "holds the state · 46/72 tiles", "Medium", "12 px", "what is read: " + used("Medium", 12)),
        ("k-cap", "", "99 % within 2.68 ms", "Semibold", "10 px", "the smallest that is read: " + used("Semibold", 10)),
        ("k-tag", "", "generation", "Semibold", "10 px, capitals, 6 % tracking", "a short tag over a value"),
        ("k-micro", "", "squares.rle · 650 × 423", "Medium", "8 px", "dressing only: the reference goes to 5 px (" + used("Medium", 5) + "), which nobody reads"),
        ("k-file", "", "squares.rle", "Cascadia Mono", "11.5 px", "a file's name"),
        ("k-n", "", "1,048,576", "Share Tech Mono", "0.92 of the words around it", "a number among words, its digits as tall as their capitals")))

    html = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>GHL · UI kit</title><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="kit.css">
<style>
/* the page around the kit: not part of it */
body{{margin:0;background:#020609;color:var(--c-ink2);font:500 14px/1.5 var(--c-font)}}
main{{max-width:1180px;margin:0 auto;padding:44px 28px 120px}}
h1{{font:300 64px/1 var(--c-font);color:var(--c-glow);margin:0 0 6px}}
h2{{font:500 30px/1 var(--c-font);color:var(--c-glow);margin:64px 0 10px;padding-top:18px;border-top:1px solid var(--c-line)}}
h3{{font:600 20px/1.1 var(--c-font);color:var(--c-ink);margin:0 0 4px}}
p{{max-width:76ch;margin:0 0 12px}} code{{font:11.5px var(--c-mono);color:var(--c-holo2)}} td code{{white-space:nowrap}} a{{color:var(--c-holo2)}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0 0}} th,td{{text-align:left;padding:5px 14px 5px 0;border-bottom:1px solid var(--c-line);vertical-align:top}}
th{{font:600 10px var(--c-font);letter-spacing:.06em;text-transform:uppercase;color:var(--c-ink3)}}
.lede{{font-size:17px;color:var(--c-ink2)}}
.kc{{margin:34px 0 0}} .kc th:first-child{{width:13%}} .kc th:last-child{{width:24%}} .spec{{padding:26px 28px;display:flex;flex-wrap:wrap;gap:22px 34px;align-items:flex-start;border:1px solid var(--c-line)}}
.spec.col{{flex-direction:column}} .spec svg:not(.k-icon){{display:block;overflow:visible}}
.sws{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px 22px;margin-top:14px}}
.sw{{display:grid;grid-template-columns:22px 1fr;gap:0 10px}} .sw i{{grid-row:span 3;width:22px;height:22px;border:1px solid var(--c-line)}} .sw b{{color:var(--c-ink);font-weight:600}} .sw span{{font-size:12px;color:var(--c-ink3)}}
.ladder{{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-top:14px}} .ladder b{{display:block;color:var(--c-ink);margin-top:6px}} .ladder span{{font-size:12px;color:var(--c-ink3)}}
.sets{{flex-basis:100%;display:grid;gap:14px}} .set{{display:grid;grid-template-columns:130px 1fr;gap:0 12px;align-items:start}}
.set>b{{font:600 12px/24px var(--c-font);color:var(--c-ink3);letter-spacing:.06em;text-transform:uppercase}}
.set>div{{display:grid;grid-template-columns:repeat(auto-fill,minmax(104px,1fr));gap:12px 6px}}
.set span{{display:grid;justify-items:center;gap:5px;color:var(--c-glow)}} .set small{{font:500 10px/1.15 var(--c-font);color:var(--c-ink3);text-align:center}}
.set span.lab small::after{{content:" · Lab";color:var(--c-cool)}}
.lv td:first-child,.lv td:nth-child(2){{white-space:nowrap}} .lv b{{color:var(--c-ink);font-weight:600}} .lv small{{font-size:11px;color:var(--c-ink3)}}
.pt{{display:flex;gap:6px;margin:2px 0 4px}} .pt i{{display:block;width:52px;height:24px}}
.lsw{{display:flex;flex-wrap:wrap;gap:6px;align-items:center}} .lsw>span:nth-child(2){{margin-left:14px;color:var(--c-ink3)}} .lsw b{{color:var(--c-ink);font-weight:600}}
.lsw button{{font:600 12px var(--c-font);color:var(--c-ink2);background:none;border:1px solid var(--c-line);padding:3px 11px;cursor:pointer}}
.lsw button[aria-pressed="true"]{{color:var(--c-bg);background:var(--c-holo2);border-color:var(--c-holo2)}}
.nit{{max-width:760px}} .nit td:not(:first-child),.nit th:not(:first-child){{text-align:right;font-family:var(--c-num)}} .nit td:not(:first-child){{color:var(--c-ink)}} .nit td.no{{color:var(--c-ink3)}}
.cap2{{display:grid;gap:7px;justify-items:start}} .cap2 small{{font:600 10px/1.2 var(--c-font);color:var(--c-ink3)}}
@keyframes d-fall{{0%{{opacity:1}}5%,100%{{opacity:0}}}}
@media (prefers-reduced-motion:no-preference){{.d-fall::after{{animation:d-fall 2s linear infinite}}}}
.demo{{animation-iteration-count:infinite!important;animation-duration:4s!important}}
@keyframes d-move{{0%,10%{{translate:var(--dx,0) var(--dy,60px);opacity:0}}20%{{opacity:1}}35%,90%{{translate:0 0;opacity:1}}100%{{translate:0 0;opacity:0}}}}
.d-in{{animation:d-move 4s var(--k-ease) infinite;animation-delay:calc(var(--i,0)*var(--k-step))}}
@keyframes d-draw{{0%,8%{{stroke-dashoffset:1}}33%,92%{{stroke-dashoffset:0}}100%{{stroke-dashoffset:1}}}}
.d-draw{{stroke-dasharray:1;animation:d-draw 4s var(--k-ease) infinite}}
@keyframes d-flick{{0%,10%{{opacity:0}}12%{{opacity:.15}}14%{{opacity:.5}}16%{{opacity:.1}}18%{{opacity:.02}}20%{{opacity:.85}}22%{{opacity:.15}}24%,92%{{opacity:1}}100%{{opacity:0}}}}
.d-flick{{animation:d-flick 4s steps(1,end) infinite;animation-delay:calc(var(--i,0)*var(--k-tick))}}
</style></head>
<body class="app">
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
{icons.symbols()}
</defs></svg>
<main>
<h1>UI kit</h1>
<p class="lede">The pieces GHL's interface is made from, in the manner of the reference library and at its measures. The colours, the faces and the
light are the specification's tokens (<a href="../spec.html#look">the look</a>); what is added here is a scale of type, a ladder of strengths, a handful of
measures, the times of motion, a set of icons, the level of light each piece stands at, and the components cut from them.</p>
<p>The measures were read out of the reference's project by After Effects itself: {REF["source"]["compositions"]} element compositions, {REF["source"]["layers"]:,} layers
(<code>ui/tools/reference/aep_dump.jsx</code>, then <code>aep_measures.py</code> into <code>reference.json</code>). Its shapes and its words are its author's and are not
here; each table says which of its numbers a piece was cut to. Where the kit departs from a number it says so: nothing meant to be read is under 10 pixels, and
words keep their case.</p>

<h2>Foundations</h2>
<h3>Colour</h3>
<p>From the reference's seven colour controls and its ramp; the engines' colours are the paper's. A fill is always one of these at a strength, never a colour of its own. Under each: the levels of light it is used at, and what it comes to there.</p>
<div class="sws">{sw}</div>

{light}

<h3 style="margin-top:34px">Strength</h3>
<p>Nearly every element of the reference is white at a few fixed strengths, and takes its hue from the scene. Layers stand at
{top(REF["strength"]["layer"][1:8], 7, " %")}; groups inside them at {top(REF["strength"]["group"][1:6], 5, " %")}. The kit keeps six.</p>
<div class="ladder">{strengths}</div>

<h3 style="margin-top:34px">Type</h3>
<p>Rajdhani for words and Share Tech Mono for numbers (every digit as wide as the others, chosen 2026-12-06: Rajdhani's digits are of many widths, its one is three fifths of its eight, and it has no figures of one width to ask for), leading 1.2, no tracking ({REF["tracking"][0][1]} of the reference's text layers have none). The reference sets everything in capitals;
here only heads and tags are.</p>
<table><tr><th>Specimen</th><th>Class</th><th>Weight, size</th><th>For, and how often the reference used it</th></tr>{scale}</table>

<h3 style="margin-top:34px">Line, measure and marks</h3>
<p>Strokes in the reference: {top(REF["stroke_width"], 6, " px")}. On a display a hairline is one device pixel, so the kit has two weights: a hairline for everything
thin, and the bar. Its smallest pieces are squares of {top(REF["squares"], 4, " px")} and rings of {top(REF["circle_diameters"], 3, " px")}.</p>
<table><tr><th>Measure</th><th>Token</th><th>Value</th><th>Measured in the reference</th></tr>
<tr><td>Bar at a plate's edge</td><td><code>--k-bar</code></td><td>4 px</td><td>4.0 to 4.8 px wide, the plate's height (Text line_01, Text Block_01)</td></tr>
<tr><td>Cut corner</td><td><code>--k-cut</code></td><td>12 px</td><td>corner triangles of 11.6 px, 64 of them</td></tr>
<tr><td>Row</td><td><code>--k-row</code></td><td>42 px</td><td>a row's plate, 294 × 42 at 10 % (Text Block_01)</td></tr>
<tr><td>Field</td><td><code>--k-field</code></td><td>23 px</td><td>73 × 23 at 15 %, one corner cut; 206 × 23 at 30 % (Text line_01)</td></tr>
<tr><td>Label bar</td><td><code>--k-labelbar</code></td><td>32 px</td><td>138 × 32 at 75 %, caps of 5 × 32 (Text Block_01)</td></tr>
<tr><td>Tile</td><td><code>--k-tile-w</code>, <code>--k-tile-h</code></td><td>87 × 56 px</td><td>87 × 56 at 50 %, the number in it dark (Text Block_01)</td></tr>
<tr><td>Gap</td><td><code>--k-gap</code></td><td>8 px</td><td>fields 73 wide at a pitch of 81 (Text line_01)</td></tr>
<tr><td>Dot, cross</td><td><code>--k-dot</code>, <code>--k-cross</code></td><td>2 px; arms of 6 px</td><td>squares of 2 px ({REF["squares"][0][1]:,}); crosses of two 6.2 px lines</td></tr>
</table>
<div class="spec k-ground k-glow" style="margin-top:14px;align-items:center">
<i class="k-cross"></i><i class="k-corner"></i><i class="k-dots"></i><i class="k-mark"></i><span class="k-radio"></span><span class="k-radio is-on"></span>
<div class="k-rule" style="width:420px"></div><div class="k-frame" style="width:150px;height:80px"></div>
</div>

<h3 style="margin-top:34px">Motion</h3>
<p>A thing arrives by sliding: {mv["count"]} of the reference's moves are of position, over {mv["seconds"]} s, eased {mv["ease_out"]} % out of the first key and {mv["ease_in"]} % into
the second, which is <code>cubic-bezier(.84,0,.16,1)</code>. They come from {top(REF["motion"]["slide_pixels"], 4, " px")} away, upwards more often than not. The rows of one
block start {top(REF["motion"]["first_key_at"][1:5], 4, " s")} after the first; the parts of one thing {top(REF["motion"]["stagger"][:2], 2, " s")} apart. A fade takes 0.4 s and is linear. Lines draw
themselves from their far end in the same second. Rings turn slowly, five degrees a second. The kit's slide is 60 pixels: the reference moves decoration, the kit moves instruments a person is waiting for.</p>
<div class="spec k-ground k-glow">
<div class="k-rows" style="width:300px">
<div class="k-row d-in" style="--i:0"><b>01</b><span>slides in over one second</span><i>move</i></div>
<div class="k-row d-in" style="--i:1"><b>02</b><span>a fifth of a second after it</span><i>step</i></div>
<div class="k-row d-in is-hot" style="--i:2"><b>03</b><span>and the next after that</span><i>step</i></div>
</div>
<svg width="220" height="140" viewBox="0 0 220 140"><path class="k-lead d-draw" pathLength="1" d="M10,120H90L130,40H210"/><circle class="k-g-dot d-flick" cx="210" cy="40" r="3" style="--i:20"/>
<g class="k-turn"><circle cx="60" cy="50" r="30" style="fill:none;stroke:var(--c-holo2);stroke-dasharray:2 6"/></g><text class="k-tag" x="10" y="136" style="font:600 10px var(--c-font)">a line draws itself; a ring turns</text></svg>
<div><span class="k-field d-flick" style="--i:0">flickers on</span> <span class="k-field d-flick" style="--i:3">one after</span> <span class="k-field is-strong d-flick" style="--i:6">another</span></div>
</div>
<table><tr><th>Class</th><th>Does</th><th>Token</th></tr>
<tr><td><code>.k-in</code>, <code>.k-in-left</code></td><td>slides in from below or from the right and fades on; <code>--i</code> is its place in the row of things that arrive</td><td><code>--k-move</code>, <code>--k-ease</code>, <code>--k-slide</code>, <code>--k-step</code></td></tr>
<tr><td><code>.k-in-fade</code>, <code>.k-in-flicker</code></td><td>fades on; flickers on as a tube does</td><td><code>--k-fade</code>, <code>--k-tick</code></td></tr>
<tr><td><code>.k-in-draw</code></td><td>a path with <code>pathLength="1"</code> draws itself</td><td><code>--k-move</code></td></tr>
<tr><td><code>.k-turn</code>, <code>.is-back</code></td><td>turns about its own middle, for ever</td><td><code>--k-turn</code></td></tr>
<tr><td><code>.k-pulse</code></td><td>the newest sample of a chart</td><td></td></tr>
</table>

<h2>Components</h2>
''' + comp("plate", "Plate", "The ground of every instrument: a fill at one strength, corners cut where it meets nothing, a bar at one edge, and a head: an icon, then a name. It has no outline; its edge is where its fill ends.",
           '''<div class="k-plate k-s2 k-cut-tl k-cut-br k-bar-l k-bar-hot k-panel" style="width:300px"><p class="k-head">''' + ic("activity") + '''FRAMES</p><p class="k-cap" style="margin:6px 0 0">99 % within 2.68 ms · worst 3.97</p><p class="k-tag" style="margin:14px 0 0">late</p><p class="k-big" style="margin:0">0</p></div>
<div class="k-plate k-s1 k-cut-tr k-bar-r k-panel" style="width:220px"><p class="k-head">''' + ic("rows-3") + '''STRIPS</p><p class="k-body" style="margin:6px 0 0">a quiet plate, behind</p></div>
<div class="k-plate k-s4 k-cut-tr k-panel" style="width:200px"><p class="k-label" style="margin:0">A plate that matters</p><p class="k-body" style="margin:4px 0 0">thirty in a hundred</p></div>''',
           (("Fill", "<code>.k-plate</code> with <code>.k-s1</code> to <code>.k-s6</code>", "plates at 5, 10, 15 and 30 %; no strokes around them"),
            ("Cut corners", "<code>.k-cut-tl</code> … <code>.k-cut-bl</code>, 12 px", "five- and eight-cornered plates, corner triangles of 11.6 px"),
            ("Bar", "<code>.k-bar-l</code>, <code>.k-bar-r</code>; <code>.k-bar-hot</code>", "4 to 5 px, full height, at full strength or at half"),
            ("Head", "<code>.k-head</code>: Medium 30, after its icon in the light hologram colour", "heads in Medium 30, each after two strokes, which the kit leaves out; a single letter in Regular 100"),
            ("Over the universe", "<code>.k-float</code>: a veil of the ground at 82 % under the fill, so that cells and overlays under the plate do not read through its words", "ours: the reference's panes stand on an empty ground"),
            ("Light", "the fill and a plain bar at chrome; the head and the words at paper white; <code>.k-bar-hot</code>, the bar of the instrument in use, is lit", "ours: the specification's chrome and lit"))) + comp(
        "tile", "Numbered tile and label bar", "One of several that a digit chooses: the boards, the kept views, the overlay sets. The number is cut out of the tile; the one in use is warm.",
        '''<div style="display:grid;gap:15px"><div style="display:flex;gap:12px;align-items:flex-end"><span class="k-tile">01</span><span class="k-tile is-on">03</span><span class="k-tile is-off">07</span></div>
<div style="display:flex;gap:8px"><span class="k-labelbar">the rule</span><span class="k-labelbar is-on">plain cells</span></div></div>
<div style="display:grid;grid-template-columns:repeat(3,44px);gap:6px">''' + "".join(f'<span class="k-tile k-small{" is-on" if i == 3 else " is-off" if i > 6 else ""}">{i:02d}</span>' for i in range(1, 10)) + '''</div>''',
        (("Tile", "<code>.k-tile</code> 87 × 56, top right corner cut 14; <code>.k-small</code> 44 × 30", "87 × 56 at 50 %"),
         ("Number", "Semibold 50 in the ground's colour", "Semibold 50, black: 3 tiles; Medium 34.6 on the small ones"),
         ("In use, empty", "<code>.is-on</code> warm at full strength; <code>.is-off</code> at 10 %", "one bar of three in the warm colour"),
         ("Label bar", "<code>.k-labelbar</code> 32 high at 75 %, Bold 15 in the ground's colour, a cap of 4 at its left", "138 × 32 at 75 %, caps 5 × 32, Bold 15 black"),
         ("Light", "tiles and bars at chrome; the one in use is a warm fill at paper white and no brighter, since a fill is not lit", "ours"))) + comp(
        "field", "Field, key and state", "A value in a row of values; a key with its brackets; a cell's state with its colour.",
        '''<div style="display:flex;gap:8px;flex-wrap:wrap"><span class="k-field k-focus">64 gen/s</span><span class="k-field">2 px a cell</span><span class="k-field is-strong">Hutton32 · 32 states</span></div>
<div style="display:grid;gap:9px">''' + key_line("run.play") + key_line("overlay.tiles") + key_line("keys.palette") + '''</div>
<div style="display:flex;gap:22px"><span class="k-state is-lit" style="--st:#00FF80;--st-lit:url(light/state.jpg)"><i></i>25</span><span class="k-state" style="--st:#5959FF;--st-lit:url(light/state-9.jpg)"><i class="k-changed is-own d-fall"></i>9</span><span class="k-state" style="--st:#FFFFFF"><i class="k-changed d-fall"></i>1</span><span class="k-state"><i></i>0</span></div>''',
        (("Field", "<code>.k-field</code> 23 high at 15 %, top right corner cut 6, Medium 12; <code>.is-strong</code> 30 %", "73 × 23 at 15 %, 206 × 23 at 30 %, Medium 12"),
         ("Key", "<code>.k-key</code>: the key between brackets, Semibold 12, then the action's icon and its name", "labels between brackets, Medium 15: <code>[N]</code>, <code>[M]</code>"),
         ("State", "<code>.k-state</code>: a square of 13 in the state's colour, the number in Share Tech Mono 24", "ours: the reference has no cells"),
         ("Focus", "<code>.k-focus</code> on any piece: a hairline in the focus colour inside the piece's own edge, lit", "ours: the specification's lit"),
         ("A state that glows, a cell that changed", "<code>.k-state.is-lit</code>, where the states that glow are chosen: the square lit by its colour's picture in <code>--st-lit</code>, with an outline. "
          f"<code>.k-changed</code> on a square, a cell in the frame it changed: white in a rule of two states; with <code>.is-own</code>, in a rule of more, the state's own colour from the same picture; "
          f"either {GLOW_MAX:g} times as bright as at paper white, falling back to once over <code>--k-fall</code>",
          "ours: the specification's glow"))) + comp(
        "readout", "Readout", "One number a person looks for, with its name under it in the warm colour and a line of smaller words. Four dots mark its corners.",
        '''<div class="k-readout k-large"><b>20,480</b><span>generation</span><small>full speed · second run, after a rewind</small></div>
<div class="k-readout"><b>44,491</b><span>generations a second</span><small>CPU tiles</small></div>
<div class="k-readout k-small"><b>545, 300</b><span>cursor</span></div><div class="k-readout k-small"><b>8, 4</b><span>tile</span><small>16/16 strips stepped</small></div>''',
        (("Number", "Share Tech Mono 50; <code>.k-small</code> 24; <code>.k-large</code>, the one number a window is about, 100 in the pale colour", "Light 50: <code>376</code>, <code>278</code>; Regular 100 for a title (ours in Share Tech Mono, every digit of one width)"),
         ("Name", "Semibold 15, warm, with an equals sign after it", "Semibold 15: <code>REALPART =</code>"),
         ("Ground", "5 %, a dot of 2 at each corner", "187 × 187 at 5 %, dots of 1.7 at the corners, 9 in from the edge"),
         ("Light", "the number and its name at paper white; the ground and the corners at chrome", "ours"))) + comp(
        "rows", "Rows", "A list a person moves through: a number, words, a tag, and a hairline at the end. One row can be warm in its number, or stronger in its ground. An engine is a row with a bar in its colour.",
        '''<div class="k-rows" style="width:360px"><div class="k-row"><b>21</b><span>squares.rle</span><i>Hutton32</i></div><div class="k-row is-on"><b>17</b><span>hutton32b_8bit_counter.rle</span><i>Hutton32b</i></div><div class="k-row is-hot"><b>82</b><span>metapixel-galaxy.mc.gz</span><i>B3/S23</i></div></div>
<div class="k-rows" style="width:330px;gap:2px"><div class="k-row k-eng" style="--e:var(--c-eng-tiles)"><b>CPU tiles</b><span>holds the state · 46/72 tiles</span></div><div class="k-row k-eng" style="--e:var(--c-eng-recursion)"><b>Recursion</b><span>raced 8×, took it once</span></div><div class="k-row k-eng" style="--e:var(--c-eng-gpu)"><b>GPU</b><span>off: CPU alone</span></div></div>''',
        (("Row", "<code>.k-row</code> 42 high at 10 %, rows 8 apart; <code>.is-on</code> 30 %", "294 × 42 at 10 %; rows of three, 0.2 s apart in arriving"),
         ("Number", "Share Tech Mono 20; <code>.is-hot</code> warm", "Semibold 20: <code>73</code>, <code>28</code>; two of seven in the warm colour (ours in Share Tech Mono)"),
         ("Words, tag", "Medium 12; Semibold 12 in the third ink", "Regular and Medium 12; <code>FTR//01</code> Semibold 12"),
         ("End", "a hairline at the right", "a line of 1 × 42 with two ticks of 1.2 × 4.4"),
         ("Engine", "<code>.k-row.k-eng</code>: a bar of 3 in the engine's colour, its name in that colour", "ours, after the reference's rows with a warm bar of 2 × 78"),
         ("Light", "grounds and end lines at chrome; words, numbers and an engine's bar at paper white; the row the focus is on wears <code>.k-focus</code>", "ours"))) + comp(
        "progress", "Progress", "Work in flight: ticks every 5.8 pixels, filled as far as it has come, a cap at each end.",
        '''<div style="width:330px;display:grid;gap:16px"><div class="k-prog" style="--v:38%"><i><i></i></i></div><div class="k-prog is-hot" style="--v:81%"><i><i></i></i></div></div>''',
        (("Track", "<code>.k-prog</code> 6 high, a tick of 1.4 every 5.8", "ticks of 1.4 × 5.8, 1,242 of them"),
         ("Fill", "<code>--v</code>, in the light hologram colour; <code>.is-hot</code>", "segments of 41.6 × 5.8"),
         ("Caps", "5 × 12 at each end", "end caps on every bar of the reference"),
         ("Head", "the last 2 px of the fill, pale and lit: how far the work has come", "ours: the newest sample of a meter"))) + comp(
        "icons", "Icons", f"What stands before a word: at a plate's head, before a command in the palette, before a key's name; and alone on a control too small for its name. {n_l + n_b} of them, {n_l} from Lucide and {n_b} from Lucide Lab, one for every action of the key table and a few for things. The stroke is one pixel at every size.",
        '''<div style="display:flex;gap:26px;align-items:center;color:var(--c-glow)">''' + "".join(f'<svg class="k-icon" style="width:{z}px;height:{z}px"><use href="#i-radar"/></svg>' for z in (16, 24, 40, 64, 96)) + '''</div>
<div style="display:flex;gap:6px">''' + "".join(f'<span class="k-tool{c}" title="{keys[a]["label"]}">{ic(keys[a]["icon"])}</span>' for a, c in (
            ("run.rewind", ""), ("run.play", " is-on"), ("run.step", " k-focus"), ("run.tick", ""), ("run.slower", ""), ("run.faster", ""), ("run.max", ""), ("edit.undo", " is-off"))) + '''</div>
<div class="k-rows" style="width:380px;gap:4px">''' + act_row("view.fit") + act_row("view.follow", "is-on") + act_row("file.soup") + act_row("full.clean") + act_row("light.sparks") + '''</div>
<div class="sets">''' + iconset + '''</div>''',
        (("Icon", "<code>.k-icon</code> 24; <code>.k-small</code> 16, <code>.k-large</code> 40", "Lucide and Lucide Lab: a grid of 24, round ends and corners"),
         ("Stroke", "one pixel at every size: the line does not scale with the icon (<code>--i-stroke</code>, <code>--i-fx</code> for a drawing that is itself scaled)", f"the sets draw theirs 2 wide; the reference's own strokes are {top(REF['stroke_width'], 3, ' px')}"),
         ("Colour", "the colour of the words beside it and at their level, paper white; at a head, the light hologram colour", "ours"),
         ("Tool", "<code>.k-tool</code>: 32 square at 15 %, a corner cut 8; <code>.is-on</code> warm, <code>.is-off</code> at 5 %", "ours, cut as the field is"),
         ("Command", "<code>.k-row.k-act</code>: 32 high, the icon, the name in Medium 15, the key between brackets", "ours, after the reference's rows")), third="From") + comp(
        "gauge", "Gauge, dial and reticle", "Round things. A gauge is a share of a whole; here, of bench-xl's cases, how many each engine finished first. The dial is GHL's own: the speed asked and had. The reticle is the cursor.",
        f'''{stage(620, 180, gauge(70, 92, share_arc(0), "recursion", pct(0)) + gauge(275, 92, share_arc(1), "CPU cells", pct(1)) + gauge(480, 92, share_arc(2), "GPU", pct(2)))}
<svg width="200" height="200" viewBox="0 0 200 200">{dial}</svg>{stage(140, 140, reticle)}''',
        (("Gauge", "a disc of 121 at 15 %, a ring of 110 at 0.75, a disc of 62 at 15 %, a point of 5.8", "exactly those (Circle_Graph_04)"),
         ("Arcs", "<code>.k-g-arc</code> 5 wide on the ring; <code>.is-hot</code>, <code>.is-dim</code>", "arcs of 5 px, one of them warm"),
         ("Name, value", "Medium 15 above, Medium 12 beside", "<code>CH_01</code> Medium 15; <code>I = 4;</code> Medium 12"),
         ("Dial", "the gauge's ring with a scale of 21 marks, a band in the engine's colour, a ring of marks that turns", "ours, from the reference's rings of ticks"),
         ("Reticle", "two rings that turn against each other about the cursor's cell and word, in the focus colour", "ours, from its targets"),
         ("Light", "discs, rings and scales at chrome; an arc at paper white; the warm arc is lit, and the reticle's box, which is the focus", "ours"))) + comp(
        "charts", "Graphs", f"Four ways. Fans, as the reference's scene 19 draws a graph: a fibre from a root to every point that belongs to it; here bench-xl's {n_cases} cases from the engine that finished first. Links: a curve a wire between two lists; here the rule's {n_in} inputs and the first {n_gates} gates that read them. Bars with stems, and lines with dots, on dashed grids; here this pattern by run length. A meter: a bar a sample, the newest pale and lit; here the strips stepped in every {m_every}th generation up to {m_gen:,}.",
        f'''<svg width="520" height="430" viewBox="0 0 520 430">{fan_svg}</svg><div style="display:grid;gap:22px">{stage(520, 300, link_svg)}<svg width="520" height="250" viewBox="0 0 520 250">{chart_svg}</svg>{stage(520, 112, meter_svg)}</div>''',
        (("Fibre", "<code>.k-c-fib</code> 0.6 wide at a third strength, in its engine's colour; a point of 1 at its end", "hundreds of hairlines from seven roots, brighter where they cross (Scene_19)"),
         ("Root", "a ring of 9 with a point, its name and its count under it", "a ring under each fan"),
         ("Link", "<code>.k-c-link</code> 0.6 wide; <code>.is-on</code> for the ones that carry", "curves between two columns of rows, 0.5 wide (Text Block_02)"),
         ("Node", "<code>.k-c-node</code>, a small shape where links meet; <code>.is-on</code>, warm, for one that gives something", "ours: the main window's network has a shape a gate"),
         ("Bars, stems", "<code>.k-c-bar</code>, <code>.k-c-stem</code> with a point at its top", "bars with stems and points; warm bars for the ones that matter (Graph_01)"),
         ("Grid", "<code>.k-c-grid</code> dashed 2 and 4", "dashes of 2 px"),
         ("Meter", "<code>.k-c-bar</code> a sample; <code>.is-now</code>, the newest, pale and lit", "ours: the specification's lit"),
         ("Light", "grids, stems, fibres and idle links at chrome; a series at paper white in its engine's colour; a wire that carries (<code>.k-c-link.is-on</code>) is lit", "ours"))) + comp(
        "callout", "Leader and callout", "What joins an instrument to the thing it reads: a line with one elbow in the warm colour, a ring with a point where it lands, and a chip that says what is there.",
        stage(420, 160, '''<path class="k-lead" data-lit="hot" d="M30,100H150L190,40H300"/><circle cx="30" cy="100" r="6.3" style="fill:none;stroke:var(--c-holo2)"/><circle class="k-g-dot" cx="30" cy="100" r="1.5"/>
<rect x="300" y="28" width="104" height="24" style="fill:var(--c-holo);fill-opacity:.5"/><text x="310" y="44" style="font:600 12px var(--c-font);fill:var(--c-bg)">word 544–575</text>
<path class="k-lead is-dash" data-lit="hot" d="M30,146L120,146"/><text class="k-tag" x="128" y="149" style="font:600 10px var(--c-font)">dashed: a thing and its enlargement</text>'''),
        (("Line", "<code>.k-lead</code>, a hairline in the warm colour with one elbow; <code>.is-dash</code>", "polylines of three segments, 0.25 and 1 wide (Callout_01)"),
         ("Where it lands", "a ring of 12.6 with a point of 3", "exactly that, 9 on one callout"),
         ("Chip", "the label on a fill at 50 %, Semibold 12", "30 × 7 at 50 % with Semibold 7: enlarged here, since it is read"),
         ("Light", "the line is lit: the core of a glowing line; the ring and the chip are chrome", "ours: the specification's lit")))
    # ---- the pieces a pointer uses, the tree, the lamps --------------------------------------------------
    menus = list(dict.fromkeys(re.sub(r" \(.*\)$", "", k["group"]) for k in icons.keys()))

    def tool(action, cls="", icon=None):
        return f'<span class="k-tool{" " + cls if cls else ""}" title="{keys[action]["label"]}">{ic(icon or keys[action]["icon"])}</span>'
    ctl = '<span class="k-ctl">' + "".join(f'<i title="{keys[a]["label"]}">{ic(keys[a]["icon"])}</i>' for a in PANEL_BUTTONS) + "</span>"
    chain = ic(keys["panel.link"]["icon"])

    def mini(icon, name, line, w, h, cut, more=""):
        """A small plate for the specimens of snapping: `w` × `h` with its padding inside, one corner cut, a small head
        and a line under it."""
        return (f'<div class="k-plate k-s2 {cut} k-pane" style="position:absolute;box-sizing:border-box;{more}width:{w}px;height:{h}px;padding:12px 14px">'
                f'<p class="k-tag" style="margin:0;display:flex;align-items:center;gap:8px">{ic(icon, "k-small")}{name}</p>'
                f'<p class="k-cap" style="margin:8px 0 0">{line}</p></div>')
    all_lamps, areas = pictos.lamps()
    titles = {i["id"]: i["title"] for i in pictos.registry()["items"]}
    lit = {"overlay.tiles", "visrule.word", "visrule.cells", "visrule.planes", "viseng.selection", "viseng.strips", "viseng.work", "viseng.holder"}
    lamp_rows, hive_w, hive_h = pictos.hive(lit, lambda item: f' title="{titles[item]}"')
    hive_names = ", ".join(name for _, _, name, _ in pictos.GROUPS)
    lamp_nits = ", ".join(f"{name} {top_nits(tok):.0f}" for name, tok in (("the rule's cyan", "--c-cool"), ("the recursion's pink", "--c-eng-recursion"), ("the tiles' orange", "--c-eng-tiles"),
                                                                         ("the events' blue", "--c-eng-events"), ("the GPU's vermilion", "--c-eng-gpu"), ("the race's violet", "--c-holo"), ("the results' pale", "--c-glow")))
    html += comp(
        "pointer", "Menu, tools, tip and panel buttons", "What a person with a pointer uses. A menu a group of the key table; a tool an action, drawn on while its switch is on; a tip that names the tool under the pointer, with its key and where it stands; and at the head of a panel, while the pointer is over the panel, five small buttons: its settings (the gear), into a window of its own, down to its head, as large as the window, and away.",
        '''<div style="display:grid;gap:14px;justify-items:start"><div class="k-menu">''' + "".join(f'<span{" class=is-on" if i == 3 else ""}>{g}</span>' for i, g in enumerate(menus[:7])) + '''</div>
<div class="k-tools">''' + tool("run.rewind") + tool("run.play", "is-on", "pause") + tool("run.step") + tool("run.max", "is-on") + '<i class="k-sep"></i>' + tool("edit.draw") + tool("edit.select") + tool("edit.undo", "is-off") + '<i class="k-sep"></i>' + tool("view.fit") + tool("overlay.tiles", "is-on") + '''</div>
<div class="k-tip"><b>''' + keys["run.max"]["label"] + '<i class="k-key">' + keys["run.max"]["key"] + '''</i></b><span>on · 2<sup>20</sup> generations a second asked, 4.45 × 10<sup>4</sup> had</span></div></div>
<div style="display:grid;gap:14px"><div class="k-plate k-s2 k-cut-tl k-cut-br k-bar-r k-panel k-pane is-over" style="width:300px"><div style="display:flex;justify-content:space-between;align-items:flex-start"><p class="k-head">''' + ic("activity") + "Frames</p>" + ctl + '''</div><p class="k-cap" style="margin:8px 0 0">the pointer over it: its five buttons</p></div>
<div class="k-plate k-s2 k-cut-tl k-cut-br k-bar-r k-panel k-pane" style="width:300px"><div style="display:flex;justify-content:space-between;align-items:flex-start"><p class="k-head">''' + ic("rows-3") + "Strips</p>" + ctl + '''</div><p class="k-cap" style="margin:8px 0 0">at rest: none, until the pointer comes</p></div></div>''',
        (("Menu", "<code>.k-menu</code>: titles in Medium 15, 28 high; the open one at 30 %", "ours, cut as the field is"),
         ("Tools", "<code>.k-tools</code>: tools of 32, 4 apart; <code>.k-sep</code>, a hairline of 20, between kinds", "ours"),
         ("Tip", "<code>.k-tip</code>: the action's label in Semibold 15 with its key between brackets, a line in Medium 12 under it, a pale hairline along its top; on the ground at 30 %, opaque", "ours, after the reference's chips"),
         ("Panel buttons", "<code>.k-ctl</code> at the right of a head: five buttons of 18 at 10 %, 2 apart, icons of 12 in the third ink, the gear first. They are in the panel only while the pointer is over it (<code>.k-pane</code>, the panel; <code>.is-over</code> holds them there, as on the first plate here), they take their room at all times so that nothing moves when they come, and they stay three tenths of a second after the pointer has left", "ours"),
         ("Light", "all of it at chrome and paper white; a tool that is on is a warm fill, and a fill is not lit", "ours")), third="From") + comp(
        "snap", "Seam, chain and snap line", f"Panels snap while they are dragged: an edge that comes within {SNAP} pixels of an edge it faces jumps onto it, and the two touch. On the seam of two snapped panels lies a chain; a click on it links them, and a linked pair moves as one. While a panel is held, the edges it will meet are drawn as one line in the focus colour.",
        '<div style="display:flex;flex-wrap:wrap;gap:26px 48px;align-items:flex-start">'
        '<div><div class="k-pair is-over" style="width:360px;height:76px">' + mini("activity", "Frames", "a bar a frame", 180, 76, "k-cut-tl")
        + mini("rows-3", "Strips", "a bar a generation", 180, 76, "k-cut-br", "left:180px;") + f'<i class="k-link" style="left:180px;top:52px">{chain}</i></div>'
        '<p class="k-cap" style="margin:10px 0 0">snapped, the pointer over them: the chain, unlit</p></div>'
        '<div><div class="k-pair" style="width:180px;height:152px">' + mini("chart-scatter", "Tiles", "a point a tile", 180, 76, "k-cut-tl")
        + mini("library", "Patterns", "the folders", 180, 76, "k-cut-br", "top:76px;") + f'<i class="k-link is-on" style="left:90px;top:76px">{chain}</i></div>'
        '<p class="k-cap" style="margin:10px 0 0">linked: lit, and there at all times</p></div>'
        '<div><div class="k-pair" style="width:340px;height:76px">' + mini("cpu", "Engines", "who holds the state", 180, 76, "k-cut-tl")
        + mini("layout-dashboard", "Boards", "1 to 9", 160, 60, "k-cut-br", "left:180px;top:0;")
        + '<i class="k-snap is-v k-lit is-focus" style="left:180px;top:0;height:60px"></i></div>'
        '<p class="k-cap" style="margin:10px 0 0">held: where it will land, the seam they share lit</p></div></div>',
        (("Seam", f"two snapped panels touch, edge on edge; an edge within {SNAP} of an edge it faces, along a stretch the two share, jumps onto it, and then an end within {SNAP} of the other's end lines up with it", "ours"),
         ("Chain", "<code>.k-link</code> on the middle of the stretch the two share: a panel button, 18 at 30 %, its icon of 12. In a <code>.k-pair</code> it is there while the pointer is over either panel (<code>.is-over</code> holds it, as on the first pair); linked, <code>.is-on</code>, it is warm and there at all times", "ours"),
         ("Snap line", "<code>.k-snap</code> (<code>.is-v</code>, <code>.is-h</code>) with <code>.k-lit.is-focus</code>: one pixel of the focus colour along the stretch the edges share, while the panel is held", "ours"),
         ("Light", "the chain at chrome and paper white, and a warm fill when linked, which is not lit; the snap line lit, as the focus is", "ours")), third="From") + comp(
        "lock", "Padlock and held place", "A panel that follows the cursor has a padlock before its five buttons. Open, it comes and goes with them. Shut, the panel keeps the cells it showed: the padlock is warm and there at all times, the place is named before it, and in the viewport the place is framed, with the same padlock at its corner.",
        '<div style="display:flex;flex-wrap:wrap;gap:26px 48px;align-items:flex-start">'
        '<div style="display:grid;gap:14px"><div class="k-plate k-s2 k-cut-tl k-cut-br k-bar-r k-panel k-pane is-over" style="width:340px"><div style="display:flex;align-items:flex-start;gap:8px"><p class="k-head">'
        + ic("binary") + 'Word</p><span class="k-lock"><i title="' + keys["panel.lock"]["label"] + '">' + ic("lock-open") + "</i></span>" + ctl
        + '</div><p class="k-cap" style="margin:8px 0 0">the pointer over it: the padlock, open, before the five</p></div>'
        '<div class="k-plate k-s2 k-cut-tl k-cut-br k-bar-r k-panel k-pane" style="width:340px"><div style="display:flex;align-items:flex-start;gap:8px"><p class="k-head">'
        + ic("binary") + 'Word</p><span class="k-lock is-on"><b>x 544, y 300</b><i title="' + keys["panel.lock"]["label"] + '">' + ic(keys["panel.lock"]["icon"]) + "</i></span>" + ctl
        + '</div><p class="k-cap" style="margin:8px 0 0">locked: warm and there at all times, the place before it</p></div></div>'
        '<div><div style="position:relative;width:240px;height:96px;background:var(--c-sunk)"><i class="k-held" style="left:58px;top:44px;width:130px;height:6px">'
        '<i>' + ic(keys["panel.lock"]["icon"]) + '</i></i></div>'
        '<p class="k-cap" style="margin:10px 0 0">in the viewport: the 32 cells it holds, framed</p></div></div>',
        (("Padlock", "<code>.k-lock</code> before <code>.k-ctl</code> in a head: a panel button, 18 at 10 %, its icon of 12, the head's gap from the five. Open, it is in the panel only while the pointer is over it (<code>.is-over</code> holds it, as on the first plate); shut, <code>.is-on</code>, it is a warm fill and there at all times, with the place before it in Semibold 10 in the warm colour", "ours, as the chain is"),
         ("Held place", "<code>.k-held</code>: a warm hairline around the cells the panel is locked on, with the padlock of 12 on a warm square of 14 over its upper left corner", "ours"),
         ("Light", "the padlock at chrome and paper white; the warm fills and the frame are not lit", "ours")), third="From") + comp(
        "keyboard", "Keyboard and keycap", "The keys drawn on the keyboard they are pressed on: the keys panel, which Alt brings to the middle of the window, and the cheat sheet of the specification's Keys. A key is where it is on the desk; what it does is written on it.",
        '<div class="k-kb" style="--u:60px;width:476px;height:116px">'
        + "".join(f'<div class="k-kc{" " + c if c else ""}" style="--x:{x};--y:{y}{";--w:" + str(w) if w != 1 else ""}"><b>{leg}</b>{inner}</div>' for x, y, w, leg, c, inner in (
            (0, 0, 1, "Esc", "", ""),
            (1, 0, 1, "O", "is-bound is-group", '<span class="lv is-shown"><span>Overlays…</span><small>then 18 keys</small></span>'),
            (2, 0, 1, "D", "is-bound is-down", f'<span class="lv is-shown">{ic(keys["edit.draw"]["icon"])}<span>{keys["edit.draw"]["label"]}</span></span>'),
            (3, 0, 1, ".", "is-bound is-hit", f'<span class="lv is-shown">{ic(keys["run.step"]["icon"])}<span>{keys["run.step"]["label"]}</span></span>'),
            (4, 0, 1, "H", "is-bound is-faint", f'<span class="lv is-shown">{ic(keys["keys.hints"]["icon"])}<span>{keys["keys.hints"]["label"]}</span></span>'),
            (5, 0, 1, "J", "", ""),
            (0, 1, 2.25, "Shift", "is-on", ""),
            (2.25, 1, 5.75, "Space", "is-bound", f'<span class="lv is-shown is-wide">{ic(keys["run.play"]["icon"])}<span>{keys["run.play"]["label"]}</span></span>'))) + "</div>",
        (("Board", "<code>.k-kb</code>: 18.25 × 6.5 units of <code>--u</code> (60 in the specification, 64 in the window's panel), ANSI without the number pad; the function keys half a unit above the rest", "ours: the keyboard on the desk"),
         ("Keycap", "<code>.k-kc</code> at <code>--x</code>, <code>--y</code>, <code>--w</code> units, 4 apart, two corners cut 7, a hairline at 40 %; its legend in Semibold 10 at its upper left; a layer of it (<code>.lv.is-shown</code>) the action's icon of 16 at its upper right and its name in Medium 10, two lines at most", "ours"),
         ("Means something", "<code>.is-bound</code>: the plate at 15 %, the hairline of the light hologram colour, the legend and the name in ink. Nothing: 5 %, the legend in the third ink. Not where the focus is: <code>.is-faint</code>, at 30 %", "ours"),
         ("Group, held", "<code>.is-group</code>: a warm bar of 3 at its left, the group's name warm, how many keys follow under it. <code>.is-on</code>: a modifier held, or the group open, a warm fill at 30 %", "the reference's warm bar"),
         ("Pressed", "<code>.is-down</code>: a bar of 3 of the focus colour along its foot, lit; <code>.is-hit</code>: the bar white at the peak, falling back over 0.6 s", "ours"),
         ("Light", "the focus bar lit, the white bar at the peak; the plates at chrome", "ours")), third="From") + comp(
        "tree", "Tree and grip", "Folders and what is in them: the drawer of patterns. A row a thing, its depth by its indent; the thing that is open has a warm bar. The grip at a drawer's edge puts it away.",
        '''<div style="display:flex;align-items:flex-start"><div class="k-plate k-s2 k-bar-r" style="width:300px;padding:8px 4px 8px 0"><div class="k-tree">
<div style="--d:0">''' + ic("chevron-down") + ic("folder") + '''<span>misc</span><small>19</small></div>
<div style="--d:1"><i></i>''' + ic("file") + '''<span class="k-file">golly-ticker.rle</span><small>B3/S23</small></div>
<div style="--d:1" class="is-on"><i></i>''' + ic("file") + '''<span class="k-file">squares.rle</span><small>Hutton32</small></div>
<div style="--d:1"><i></i>''' + ic("file") + '''<span class="k-file">hutton32b_8bit_counter_with_a_long_name.rle</span><small>Hutton32b</small></div>
<div style="--d:0">''' + ic("chevron-right") + ic("folder") + '''<span>presets</span><small>7</small></div>
</div></div><span class="k-grip" style="margin-top:30px">''' + ic("panel-left") + '''</span></div>''',
        (("Row", "<code>.k-tree</code>: rows of 24; a folder's name in Medium 12, a file's in the mono face, a count or a rule at the right in Semibold 10", "ours, after the reference's rows"),
         ("Depth", "<code>--d</code>: 14 in for each level; a chevron of 12 before a folder", "ours"),
         ("Open", "<code>.is-on</code>: the row at 30 % with a warm bar of 3 at its left", "one bar of three in the warm colour"),
         ("Grip", "<code>.k-grip</code>: 14 × 56 at 30 %, its two outer corners cut 8", "ours"),
         ("Light", "chrome and paper white; the warm bar is a fill and is not lit", "ours")), third="From") + comp(
        "lamp", "Lamp", f"A pictogram that says whether its thing is on, as on a console: here one for each of the {sum(1 for o in all_lamps if o[0] != 'overlay')} visuals and the {sum(1 for o in all_lamps if o[0] == 'overlay')} overlays, in the colour of what each reads. A click turns its thing on or off; its name is its tip.",
        f'''<div style="width:290px">{lamp_rows}</div>''',
        (("Lamp", "<code>.k-lamp</code> 20 square, 2 apart, with a pictogram of 16 and no ground of its own: what lies under the console shows between the strokes; its family gives its colour (<code>.is-rule</code>, <code>.is-memo</code>, <code>.is-tiles</code>, <code>.is-events</code>, <code>.is-gpu</code>, <code>.is-race</code>, <code>.is-results</code>)", "ours"),
         ("Hive", f"<code>.k-hive</code>: the lamps as a honeycomb with no cell empty, {hive_w} × {hive_h}: a cell 22 across and 20 down, every other row half a cell in. A group is a region of touching cells with its name, one word, in cells of its own ({hive_names}), and an island: its own hairline round it, {pictos.GAP} from the next group's all along. A lit lamp's bar is 10 long here, to stay inside its cell", "ours: a console's lamps, packed"),
         ("Pictogram", "an overlay's is its action's icon; a visual's is drawn by <code>ui/tools/pictos.py</code> in the icons' manner, a small picture of what the visual draws", "ours: the two sets have no icon for a memo table or a light cone"),
         ("Off", "half its colour and eight tenths of its light", "ours"),
         ("On", "<code>.is-on</code>: all its colour, and a bar of 2 under it", "ours"),
         ("Light", f"on, the pictogram and its bar stand at the top of the display's range: the colour as bright as a peak of {NITS['peak']:.0f} nits lets that colour be, which is {lamp_nits} nits. Only white comes to the peak itself", "ours: the specification's peak")), third="From")
    html += controls_page(comp)
    html += '''
<h2>What is not in the kit</h2>
<p>The reference's own icons, which are few and its author's: the kit's are Lucide's. Its particle renders, maps and
processor drawings: they are pictures of things GHL does not have; GHL's subject is the universe, and it is drawn as it is. Glow is one class on a group
(<code>.k-glow</code>), a soft shadow that stands in for the program's own, which spreads from what is lit. And the light itself is a stand-in here, as <a href="#light">Light</a> says:
a browser is handed pictures, the program numbers.</p>
</main>
<script>
/* the page's own: what the display can show, and the reader's limit on it */
(function () {
  var root = document.documentElement, out = document.getElementById("k-dr");
  var high = window.matchMedia ? matchMedia("(dynamic-range: high)") : null;
  function say() { out.textContent = high && high.matches ? "has the headroom: what is called lit here is lit" : "has no headroom now: everything here is drawn plain"; }
  if (high && high.addEventListener) high.addEventListener("change", say);
  say();
  var buttons = document.querySelectorAll(".lsw button");
  buttons.forEach(function (b) {
    b.addEventListener("click", function () {
      root.classList.remove("k-light-soft", "k-light-off");
      if (b.dataset.l) root.classList.add(b.dataset.l);
      buttons.forEach(function (o) { o.setAttribute("aria-pressed", String(o === b)); });
    });
  });
})();
</script>
</body></html>
'''
    return html


def main():
    check_lights()
    s = open(SPEC, encoding="utf-8", newline="").read()
    crlf = "\r\n" in s
    if crlf:
        s = s.replace("\r\n", "\n")
    m = re.search(r'(<style id="product-tokens">\n)(.*?)(\n</style>)', s, flags=re.S)
    block = m.group(2)
    block = re.sub(r"\n  /\* kit · .*?(?=\n\})", "", block, flags=re.S)
    assert block.rstrip().endswith("}")
    block = block.rstrip()[:-1].rstrip() + "\n" + KIT_TOKENS + "\n}"
    s = s[:m.start(2)] + block + s[m.end(2):]
    section = SECTION.replace("__XC__", f"{TIMES['chrome']:g}").replace("__XL__", f"{TIMES['lit']:g}").replace("__XP__", f"{TIMES['peak']:g}")
    cm = controls.counts()
    mrows, orows = controls.map_rows()
    section = (section.replace("__NMAP__", str(len(controls.MAP))).replace("__NDRAWN__", str(cm.get("drawn", 0))).replace("__NKIT__", str(cm.get("kit", 0)))
               .replace("__NTODRAW__", str(cm.get("to draw", 0))).replace("__NNO__", str(cm.get("no", 0)))
               .replace("__MAPROWS__", mrows.replace("</tr><tr", "</tr>\n<tr")).replace("__OURROWS__", orows.replace("</tr><tr", "</tr>\n<tr")))
    k = re.search(r'<section id="kit"[^>]*>.*?</section>\n', s, flags=re.S)
    if k:
        s = s[:k.start()] + section + s[k.end():]
    else:
        at = s.index('<section id="icons"')
        s = s[:at] + section + "\n" + s[at:]
    # the kit's classes, for the drawings of surfaces in the specification
    own = ('<style id="product-kit">\n/* the kit: written by ui/tools/kit.py, the classes of ui/kit/kit.css. A drawing of a surface is made of these. */'
           + SPEC_CSS.rstrip() + "\n</style>\n")
    k = re.search(r'<style id="product-kit">.*?</style>\n', s, flags=re.S)
    if k:
        s = s[:k.start()] + own + s[k.end():]
    else:
        at = s.index("</style>\n", s.index('<style id="product-icons">')) + len("</style>\n")
        s = s[:at] + own + s[at:]
    open(SPEC, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)

    faces = "\n".join('@font-face{font-family:"Rajdhani";font-style:normal;font-weight:%d;font-display:block;src:url("../fonts/rajdhani/Rajdhani-%s.ttf") format("truetype")}' % (w, n)
                      for w, n in ((300, "Light"), (400, "Regular"), (500, "Medium"), (600, "SemiBold"), (700, "Bold")))
    faces += '\n@font-face{font-family:"Share Tech Mono";font-style:normal;font-weight:400;font-display:block;src:url("../fonts/share-tech-mono/ShareTechMono-Regular.ttf") format("truetype")}'
    css = ("/* GHL's UI kit. Written by ui/tools/kit.py: do not edit. The tokens are the specification's (ui/spec.html, the\n"
           "   product-tokens block); the classes are the kit's own and all begin with k-. */\n" + faces + "\n\n" + block.strip() + "\n" + CSS)
    os.makedirs(KIT, exist_ok=True)
    open(os.path.join(KIT, "kit.css"), "w", encoding="utf-8", newline="\n").write(css)
    html = page(block)
    open(os.path.join(KIT, "index.html"), "w", encoding="utf-8", newline="\n").write(html)
    print("kit.css", len(css), "bytes;", len(re.findall(r"\.k-[a-z0-9-]+", CSS)), "class uses,", len(set(re.findall(r"\.k-[a-z0-9-]+", CSS))), "classes; index.html", len(html), "bytes")


SECTION = '''<section id="kit" data-icon="d-icons" data-group="Reference" data-title="The kit">
<h2>The kit</h2>
<p>The pieces every surface is made from, cut to the reference's measures: <a href="kit/index.html">the kit's own page</a>
shows each with what it was measured from, and <code>ui/kit/kit.css</code> is the kit as CSS. The colours, the faces and
the light are this document's tokens, copied into it; the kit adds a scale of type, a ladder of strengths, a few measures,
the times of motion and the levels of light as multiples of paper white, which are tokens here too (the names that begin
<code>--k-</code>). A drawing of a surface in
this document is made of these pieces, and so is the program: its theme is held equal to the tokens, and its components
to the measures in the table.</p>
<div class="tw"><table>
<tr><th>Piece</th><th>Class</th><th>What it is for here</th><th>Cut to</th></tr>
<tr><td>Plate</td><td><code>.k-plate</code></td><td>The ground of every instrument: a fill at one of six strengths, corners cut, a bar at an edge, a head: its icon, then its name; over the universe it stands on a veil of the ground (<code>.k-float</code>)</td><td>Fills at 5 to 30 %, no outlines; corners of 12; bars of 4</td></tr>
<tr><td>Numbered tile, label bar</td><td><code>.k-tile</code>, <code>.k-labelbar</code></td><td>Boards, kept views, overlay sets: whatever a digit chooses</td><td>87 × 56 at 50 % with the number cut out; 32 high at 75 %</td></tr>
<tr><td>Field, key, state</td><td><code>.k-field</code>, <code>.k-key</code>, <code>.k-state</code></td><td>A value among values; a key between brackets; a cell's state with its colour</td><td>23 high at 15 or 30 %, one corner cut</td></tr>
<tr><td>Icon, tool, command</td><td><code>.k-icon</code>, <code>.k-tool</code>, <code>.k-row.k-act</code></td><td>What stands before a word: at a plate's head, before a command in the palette, before a key's name; alone on a control too small for its name (<a href="#icons">Icons</a>)</td><td>Lucide and Lucide Lab on a grid of 24; the stroke one pixel at any size</td></tr>
<tr><td>Menu, tools, tip</td><td><code>.k-menu</code>, <code>.k-tools</code>, <code>.k-tip</code></td><td>For the pointer: a menu a group of the key table; a tool an action; a tip that names the tool under the pointer, with its key and where it stands</td><td>Ours: titles in Medium 15; tools of 32, 4 apart</td></tr>
<tr><td>Panel buttons</td><td><code>.k-ctl</code></td><td>At the head of a panel while the pointer is over it (<code>.k-pane</code>): its settings, into a window of its own, down to its head, as large as the window, away</td><td>Ours: five of 18 with icons of 12</td></tr>
<tr><td>Padlock, held place</td><td><code>.k-lock</code>, <code>.k-held</code></td><td>In the head of a panel that follows the cursor: shut, the panel keeps the cells it showed; and the frame of those cells in the viewport</td><td>Ours: a panel button before the five, warm when shut; a warm hairline</td></tr>
<tr><td>Keyboard, keycap</td><td><code>.k-kb</code>, <code>.k-kc</code></td><td>The keys panel while Alt is held, and the specification's cheat sheet: every key on its place, what it does written on it</td><td>Ours: the keyboard on the desk, a plate a key, two corners cut</td></tr>
<tr><td>Chain, snap line</td><td><code>.k-link</code>, <code>.k-snap</code></td><td>On the seam of two snapped panels, the chain that links them; while a panel is dragged, the line its edge will meet</td><td>Ours: the chain a panel button; the line one pixel, lit</td></tr>
<tr><td>Tree, grip</td><td><code>.k-tree</code>, <code>.k-grip</code></td><td>The drawer of patterns: folders and files, a row a thing; the grip at its edge puts the drawer away</td><td>Ours: rows of 24, 14 in a level</td></tr>
<tr><td>Lamp</td><td><code>.k-lamp</code></td><td>The console: a pictogram for every visual and every overlay, in the colour of what it reads, which says whether its thing is on</td><td>Ours: 20 square with a pictogram of 16, on no ground, packed as a honeycomb of islands, a group an island (<code>.k-hive</code>); off, half its colour</td></tr>
<tr><td>Readout</td><td><code>.k-readout</code></td><td>The generation, the cursor, a rate: one number with its name under it in the warm colour</td><td>Share Tech Mono 50 over Semibold 15, on 5 %, a dot at each corner</td></tr>
<tr><td>Rows</td><td><code>.k-row</code></td><td>The library, the recent patterns, the palette's matches, the engines</td><td>42 high at 10 %, 8 apart, a number in Share Tech Mono 20</td></tr>
<tr><td>Progress</td><td><code>.k-prog</code></td><td>Work in flight</td><td>A tick of 1.4 every 5.8, 6 high, a cap at each end</td></tr>
<tr><td>Gauge, dial, reticle</td><td><code>.k-g-*</code></td><td>A share of a whole; the speed asked and had; the cursor</td><td>Discs of 121 and 62 at 15 %, a ring of 110, arcs of 5</td></tr>
<tr><td>Graphs</td><td><code>.k-c-*</code></td><td>Fans from a root to its points, links between two lists, bars with stems, lines with dots</td><td>Hairlines at a third strength; grids dashed 2 and 4</td></tr>
<tr><td>Leader, callout</td><td><code>.k-lead</code></td><td>What joins an instrument to the thing it reads</td><td>One elbow, warm; a ring of 12.6 with a point of 3 where it lands</td></tr>
<tr><td>Marks</td><td><code>.k-cross</code>, <code>.k-corner</code>, <code>.k-dots</code>, <code>.k-rule</code>, <code>.k-frame</code></td><td>The lattice, corners, bullets, rulers</td><td>Crosses with arms of 6, squares of 2</td></tr>
<tr><td>Motion</td><td><code>.k-in</code>, <code>.k-in-draw</code>, <code>.k-turn</code></td><td>Arriving, drawing on, turning</td><td>One second at 84 % and 84 %; rows 0.2 s apart; fades of 0.4 s</td></tr>
<tr><td>Input, figure, select, list</td><td><code>.k-input</code>, <code>.k-number</code>, <code>.k-select</code>, <code>.k-list</code></td><td>A name, a path, a search; an amount with its unit; one of many, and the list it opens</td><td>The field's 23 at 15 %, one corner cut; 32 for a place's way in; rows of 24 on the tip's ground</td></tr>
<tr><td>Switch, check, slider, choices, state</td><td><code>.k-switch</code>, <code>.k-check</code>, <code>.k-radio</code>, <code>.k-slider</code>, <code>.k-seg</code>, <code>.k-chip</code></td><td>On or off; one of several; an amount in a range with the shipped value marked on its track; a few choices side by side; a state of the rule to switch</td><td>On is warm; the slider is the progress bar's ticks with a post of 3 × 18</td></tr>
<tr><td>Button, badge, changed</td><td><code>.k-btn</code>, <code>.k-badge</code>, <code>.k-mod</code>, <code>.k-reset</code></td><td>An action, the one a place asks for warm; a count or a kind; a value that is not the shipped one, and the way back to it</td><td>28 high at 30 %; 16 high; a warm diamond of 7</td></tr>
<tr><td>Setting, crumbs, fold, tabs, found, note, nothing</td><td><code>.k-set</code>, <code>.k-crumbs</code>, <code>.k-fold</code>, <code>.k-tabs</code>, <code>.k-hl</code>, <code>.k-note</code>, <code>.k-empty</code></td><td>The settings window's rows and their groups; where a page stands; what a search found, in teal</td><td>Ours, after IntelliJ IDEA's settings and Zed's</td></tr>
</table></div>
<h3>Controls, and where they come from</h3>
<p>The kit had no controls for ordinary input until <a href="#s-own">the settings window</a> was drawn; they are the rows above from
<i>Input</i> on, cut from the field. The program builds them from <a href="https://github.com/March-mitsuki/egui_component">egui_component</a>
(MIT; headless components with every visual attribute a style, its release 0.4.0 for egui 0.37, so it is carried to the
egui 0.38 of our fork), restyled from the kit's tokens and measures, and widened to the set
<a href="https://ui.shadcn.com/docs/components">shadcn/ui</a> has (work <code>kit-controls</code>). For each of shadcn/ui's
__NMAP__ components the table says the module it starts from, the kit's piece and where it stands: __NDRAWN__ drawn,
__NKIT__ pieces of the kit already, __NTODRAW__ to draw, __NNO__ not needed here (chat, dates, sign-in and paging have no
place in this program).</p>
<div class="tw"><table class="cmap">
<tr><th>shadcn/ui</th><th>egui_component</th><th>The kit</th><th>Here</th><th>What for</th></tr>
__MAPROWS__
</table></div>
<div class="tw"><table class="cmap">
<tr><th>Ours</th><th>egui_component</th><th>The kit</th><th>Here</th><th>What for</th></tr>
__OURROWS__
</table></div>
<p>Each piece stands at one of the levels of light of <a href="#look">the look</a>, which the kit keeps as multiples of
paper white (<code>--k-l-chrome</code>, <code>--k-l-lit</code>, <code>--k-l-peak</code>), so that they follow the white a person
sets. Two rules sort the pieces: a fill is never brighter than paper white, and what is lit is a line or a point that says
what is happening now. Every lit thing has a second sign, since most displays will not show its light.</p>
<div class="tw"><table>
<tr><th>Level</th><th>Of paper white</th><th>What of the kit stands at it</th></tr>
<tr><td>Chrome</td><td>__XC__</td><td>Plates and every fill at a strength; hairlines, rings, ticks, grids and marks; the plain bar of a plate. Drawn in <code>--k-chrome</code> and <code>--k-chrome2</code>, the hologram's two colours at this level</td></tr>
<tr><td>Paper white</td><td>1</td><td>Words, numbers and icons; a state's square; a chart's series and a gauge's arc; the warm fill of the thing in use</td></tr>
<tr><td>Lit</td><td>__XL__</td><td>The warm bar of the instrument in use (<code>.k-bar-hot</code>); a leader; a wire that carries; a gauge's warm arc; the newest sample of a meter (<code>.is-now</code>) and the head of a progress bar; the focus (<code>.k-focus</code>)</td></tr>
<tr><td>Peak</td><td>__XP__</td><td>A spark (<code>.k-spark</code>); a cell in the frame it changed (<code>.k-changed</code>: white in a rule of two states, its state's own colour, <code>.is-own</code>, in a rule of more, five times as bright as at paper white), which falls back to once over <code>--k-fall</code>; the pictogram of a lamp that is on (<code>.k-lamp.is-on</code>), in its own colour as bright as the peak lets that colour be</td></tr>
</table></div>
<p>A style sheet cannot write a colour above paper white, so in <code>ui/kit/kit.css</code> each lit colour is a picture of
itself with a gain map (<code>ui/kit/light</code>, written by <code>kit.py swatches</code> with the script that makes this
document's own light), which a display with the headroom shows at its level and any other shows plain. The program has no
such pictures: it multiplies a token's colour by its level, in linear light (<a href="#s-light">Light</a>).</p>
<p>How the measures were had: After Effects itself wrote the reference's project out as data
(<code>ui/tools/reference/aep_dump.jsx</code>), <code>aep_measures.py</code> counted over its element compositions into
<code>ui/kit/reference.json</code>, and <code>aep_comp.py</code> laid single compositions out to read a piece's sizes.
<code>ui/tools/kit.py</code> writes the kit and this section from them.</p>
</section>
'''

if __name__ == "__main__":
    if sys.argv[1:2] == ["swatches"]:
        swatches(sys.argv[2])
    main()
