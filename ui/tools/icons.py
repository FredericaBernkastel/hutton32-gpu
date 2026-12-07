"""GHL's icons: chosen from Lucide and Lucide Lab, each redrawn with a stroke of one pixel.

    python ui/tools/icons.py fetch    # downloads the chosen files that are not on disk yet, and each set's licence
    python ui/tools/icons.py          # writes the symbols, their styles, the Icons section and every action's icon
                                      # into ui/spec.html

The table ICONS is the whole choice: an icon by its name in its set, the actions of the key table it stands for,
and what it means here where that is not the action's own label. An action has one icon and no two actions share
one; `build` refuses a table that breaks that, or that leaves an action of the key table without one.

The files in ui/icons/lucide and ui/icons/lucide-lab are the sets' own, as downloaded, at the commits named in
ui/icons/SOURCE.json. They are read as text: only shapes and numbers that match the patterns below reach a page.
ui/tools/kit.py and ui/tools/mock_main.py draw with what this module gives them (symbols, of_action, CSS).
"""
import datetime
import html
import json
import os
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
SPEC = os.path.join(ROOT, "ui", "spec.html")
DIR = os.path.join(ROOT, "ui", "icons")

SETS = {  # directory under ui/icons: (repository, name, licence)
    "lucide": ("lucide-icons/lucide", "Lucide", "ISC, with parts from Feather under MIT"),
    "lucide-lab": ("lucide-icons/lucide-lab", "Lucide Lab", "ISC"),
}
L, B = "lucide", "lucide-lab"

# group: rows of (name in its set, set, actions it stands for, meaning here or None for the first action's label)
ICONS = (
    ("Run", (
        ("play", L, ("run.play",), None),
        ("pause", L, (), "Pause: what Play is drawn as while the pattern runs"),
        ("step-forward", L, ("run.step",), None),
        ("skip-forward", L, ("run.tick",), None),
        ("timer", L, ("run.set-tick",), None),
        ("chevrons-right", L, ("run.step-n",), None),
        ("turtle", L, ("run.slower",), None),
        ("rabbit", L, ("run.faster",), None),
        ("rocket", L, ("run.max",), None),
        ("gearbox", B, ("run.stride",), None),
        ("skip-back", L, ("run.rewind",), None),
        ("anchor", L, ("run.origin",), None),
        ("milestone", L, ("run.goto",), None),
    )),
    ("View", (
        ("move", L, ("view.pan",), None),
        ("chevrons-left-right", L, ("view.page",), None),
        ("zoom-in", L, ("view.zoom-in",), None),
        ("zoom-out", L, ("view.zoom-out",), None),
        ("scan", L, ("view.fit",), None),
        ("ruler-dimension-line", L, ("view.scale",), None),
        ("square-dot", L, ("view.one",), None),
        ("crosshair-2-dot", B, ("view.cursor",), "Cell cursor"),
        ("radar", L, ("view.follow",), None),
        ("crosshair-plus-dot", B, ("view.goto",), None),
        ("bookmark-plus", L, ("view.keep",), "Keep this view"),
        ("bookmark", L, ("view.recall",), "Back to a kept view"),
    )),
    ("Palette and focus", (
        ("search", L, ("keys.palette",), None),
        ("keyboard", L, ("keys.help",), None),
        ("type-square", B, ("keys.hints",), None),
        ("repeat", L, ("keys.repeat",), None),
        ("mouse-pointer-ban", L, ("keys.pointer",), None),
        ("arrow-right-to-line", L, ("frame.next",), None),
        ("arrow-left-to-line", L, ("frame.prev",), None),
    )),
    ("Window", (
        ("panel-left", L, ("frame.left",), None),
        ("fullscreen", L, ("full.toggle",), None),
        ("planet", B, ("full.clean",), None),
        ("monitor-play", L, ("full.saver",), None),
        ("power", L, ("frame.quit",), None),
        ("wand-sparkles", L, ("own.dressing",), None),
        ("camera", L, ("own.shot",), None),
        ("sliders-horizontal", L, ("own.window",), "The settings"),
        ("check", L, ("own.ok",), "OK: close the settings window and keep what was changed"),
        ("rotate-ccw", L, ("own.cancel",), "Cancel: take back what was changed since the settings window opened"),
    )),
    ("File", (
        ("folder-open", L, ("file.open",), None),
        ("refresh-cw", L, ("file.reload",), None),
        ("folder-clock", L, ("file.recent",), None),
        ("library", L, ("file.library",), None),
        ("square-function", L, ("file.rule",), "The rule"),
        ("file-code", L, ("rules.open",), None),
        ("dices", L, ("file.soup",), None),
        ("floppy-disk", B, ("file.save",), None),
    )),
    ("Overlays", (
        ("square-dashed", L, ("overlay.bbox",), None),
        ("layout-grid", L, ("overlay.tiles",), None),
        ("zap", L, ("overlay.events",), None),
        ("network", L, ("overlay.nodes",), None),
        ("gpu", L, ("overlay.gpu",), None),
        ("target", L, ("overlay.outcomes",), None),
        ("diff", L, ("overlay.changed",), None),
        ("palette", L, ("overlay.legend",), None),
        ("layers", L, ("overlay.set",), "An overlay set"),
        ("eye-off", L, ("overlay.none",), None),
    )),
    ("Visuals", (
        ("chart-network", L, ("vis.find",), "A visual; find one"),
        ("layout-dashboard", L, ("vis.board",), "A board of visuals"),
        ("snowflake", L, ("vis.hold",), None),
        ("file-chart-column", L, ("vis.paper",), None),
        ("focus", L, ("vis.middle",), None),
        ("list-x", L, ("vis.none",), None),
        ("lock-keyhole", L, ("vis.lock-all",), "Lock every panel that follows the cursor"),
    )),
    ("Panel", (
        ("minus", L, ("panel.min",), "Minimize a panel to its head"),
        ("square", L, ("panel.max",), "Maximize a panel"),
        ("external-link", L, ("panel.undock",), "Undock a panel into a window of its own"),
        ("x", L, ("panel.close",), None),
        ("settings", L, ("panel.settings",), "A panel's settings: its gear"),
        ("link", L, ("panel.link",), "Link two snapped panels, or unlink them"),
        ("scaling", L, ("panel.move",), "Move and size a panel by keys"),
        ("lock", L, ("panel.lock",), "A panel locked on the cells it shows: its padlock, shut"),
        ("lock-open", L, (), "A panel that follows the cursor: its padlock, open"),
        ("locate-fixed", L, ("panel.goto",), "Go to the cells a panel is locked on"),
    )),
    ("Light", (
        ("sun", L, ("light.hdr",), "HDR output"),
        ("sunrise", L, ("light.paper-up",), None),
        ("sunset", L, ("light.paper-down",), None),
        ("arrow-up-to-line", L, ("light.peak",), None),
        ("thermometer-sun", L, ("light.limit",), None),
        ("zap-off", L, ("light.flash",), None),
        ("lightbulb", L, ("light.activity",), None),
        ("sun-dim", L, ("light.glow",), None),
        ("star-north", B, ("light.sparks",), None),
        ("monitor-check", L, ("light.card",), None),
        ("list-checks", L, ("light.states",), None),
    )),
    ("Instruments", (
        ("gauge", L, ("probe.hud",), None),
        ("activity", L, ("probe.frames",), None),
        ("flag", L, ("probe.race",), None),
        ("pin", L, ("probe.engine",), None),
        ("logs", L, ("probe.log",), None),
    )),
    ("Edit", (
        ("pencil", L, ("edit.draw",), None),
        ("swatch-book", L, ("edit.state",), None),
        ("square-dashed-mouse-pointer", L, ("edit.select",), None),
        ("eraser", L, ("edit.clear",), None),
        ("copy", L, ("edit.copy",), None),
        ("clipboard-paste", L, ("edit.paste",), None),
        ("undo-2", L, ("edit.undo",), None),
        ("redo-2", L, ("edit.redo",), None),
    )),
    ("Things", (
        ("circuit-board", L, (), "The rule as a circuit"),
        ("rows-3", L, (), "Strips of plain cells"),
        ("grid-lines", B, (), "The selection or a tile, cell by cell"),
        ("cpu", L, (), "The engines of the host"),
        ("database", L, (), "The memo"),
        ("binary", L, (), "A row of cells as a word"),
        ("triangle-exclamation-point", L, (), "Something was refused, or lost"),
        ("folder", L, (), "A folder of patterns"),
        ("file", L, (), "A pattern file"),
        ("chevron-right", L, (), "A folder, closed"),
        ("chevron-down", L, (), "A folder, open"),
        ("list-filter", L, ("own.find",), "Narrow a list by typing: the settings window's field, the drawer's"),
        ("chart-scatter", L, (), "The tiles at work"),
    )),
)

# The styles every page that draws an icon carries. A symbol is drawn on a grid of 24 with a stroke of 1; in a page
# the stroke does not scale with the icon, so it is one pixel at any size. A drawing that is itself scaled (a
# mockup in the window's units) turns that off (--i-fx:none) and gives each icon the stroke that is one of its own
# units (--i-stroke: 24 over the icon's size).
CSS = '''symbol[id^="i-"]{stroke-width:var(--i-stroke,1)}
symbol[id^="i-"] *{vector-effect:var(--i-fx,non-scaling-stroke)}'''

SHAPE = re.compile(r"<(path|circle|rect|line|ellipse|polyline|polygon)\b([^<>]*?)/?>")
ATTR = re.compile(r'([a-z][a-z0-9-]*)="([^"]*)"')
NUM = re.compile(r"^-?[0-9]*\.?[0-9]+$")
PATH = re.compile(r"^[MmLlHhVvCcSsQqTtAaZz0-9eE .,+-]+$")
GEOMETRY = {"path": ("d",), "circle": ("cx", "cy", "r"), "rect": ("x", "y", "width", "height", "rx", "ry"), "line": ("x1", "y1", "x2", "y2"),
            "ellipse": ("cx", "cy", "rx", "ry"), "polyline": ("points",), "polygon": ("points",)}


def rows():
    for group, items in ICONS:
        for name, where, acts, means in items:
            yield group, name, where, acts, means


def path_of(name, where):
    return os.path.join(DIR, where, name + ".svg")


def shapes(name, where):
    """The icon's shapes, rewritten from what the patterns admit: nothing else of the file is kept."""
    text = open(path_of(name, where), encoding="utf-8").read()
    if len(text) > 8000 or 'viewBox="0 0 24 24"' not in text or re.search(r"<!|<\?|script|href|style|url\(|\bon[a-z]+=", text):
        raise SystemExit(f"{where}/{name}.svg is not a plain icon on a grid of 24")
    out = []
    for tag, rest in SHAPE.findall(text):
        attrs = dict(ATTR.findall(rest))
        keep = []
        for k in GEOMETRY[tag]:
            if k in attrs:
                if not (PATH if k in ("d", "points") else NUM).match(attrs[k]):
                    raise SystemExit(f"{where}/{name}.svg: {tag} {k} is not geometry")
                keep.append(f'{k}="{attrs[k]}"')
        if attrs.get("fill") == "currentColor":
            keep.append('fill="currentColor"')
        out.append(f"<{tag} {' '.join(keep)}/>")
    if not out or len(out) != len(re.findall(r"<(?!/?svg\b)[a-z]", text)):
        raise SystemExit(f"{where}/{name}.svg has something that is not a shape")
    return "".join(out)


def labels():
    """The key table's actions and their labels, from the registry in the specification."""
    s = open(SPEC, encoding="utf-8").read()
    return dict(re.findall(r'^\{"action": "([^"]+)", "label": "([^"]+)"', s, flags=re.M))


def keys():
    """The key table's rows, in its order."""
    s = open(SPEC, encoding="utf-8").read()
    return [json.loads(line.rstrip(",")) for line in re.findall(r'^\{"action": "[^"]+", "label": .*\},?$', s, flags=re.M)]


def meanings():
    """name -> (group, set, actions, meaning), checked against the key table."""
    lab = labels()
    out, seen = {}, {}
    for group, name, where, acts, means in rows():
        assert name not in out, f"{name} is in the table twice"
        for a in acts:
            assert a in lab, f"{name}: no action {a} in the key table"
            assert a not in seen, f"{a} has two icons: {seen[a]} and {name}"
            seen[a] = name
        out[name] = (group, where, acts, means or lab[acts[0]].rstrip("…"))
    missing = sorted(set(lab) - set(seen))
    assert not missing, f"actions without an icon: {missing}"
    return out


def of_action(action):
    for _, name, _, acts, _ in rows():
        if action in acts:
            return name
    raise KeyError(action)


def symbols():
    """One <symbol> an icon, a line each, in the table's order."""
    m = meanings()
    return "\n".join(
        f'<symbol id="i-{name}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1" stroke-linecap="round" stroke-linejoin="round">'
        f"<title>{html.escape(m[name][3], quote=False)}</title>{shapes(name, m[name][1])}</symbol>" for name in m)


def counts():
    n = {where: sum(1 for r in rows() if r[2] == where) for where in SETS}
    return n[L], n[B]


# ---- fetch -----------------------------------------------------------------------------------------------

def get(url, limit):
    last = None
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "icons.py"}), timeout=40) as r:
                data = r.read(limit + 1)
            if len(data) > limit:
                raise SystemExit(f"{url} is larger than {limit} bytes")
            return data
        except OSError as e:
            last = e
            time.sleep(2 * (k + 1))
    raise SystemExit(f"{url}: {last}")


def fetch():
    src_path = os.path.join(DIR, "SOURCE.json")
    src = json.load(open(src_path, encoding="utf-8")) if os.path.exists(src_path) else {}
    for where, (repo, title, licence) in SETS.items():
        os.makedirs(os.path.join(DIR, where), exist_ok=True)
        if where not in src:
            sha = json.loads(get(f"https://api.github.com/repos/{repo}/commits/main", 200000))["sha"]
            assert re.fullmatch(r"[0-9a-f]{40}", sha)
            src[where] = {"set": title, "repository": f"https://github.com/{repo}", "commit": sha, "licence": licence,
                          "fetched": datetime.date.today().isoformat()}
        base = f"https://raw.githubusercontent.com/{repo}/{src[where]['commit']}"
        lic = os.path.join(DIR, where, "LICENSE")
        if not os.path.exists(lic):
            open(lic, "wb").write(get(base + "/LICENSE", 20000))
            print("fetched", where, "LICENSE")
        for _, name, w, _, _ in rows():
            if w == where and not os.path.exists(path_of(name, where)):
                assert re.fullmatch(r"[a-z0-9-]+", name)
                open(path_of(name, where), "wb").write(get(f"{base}/icons/{name}.svg", 8000))
                print("fetched", where, name)
    json.dump(src, open(src_path, "w", encoding="utf-8", newline="\n"), indent=1)
    for _, name, where, _, _ in rows():
        shapes(name, where)
    print("ui/icons:", *("%d from %s at %s" % (n, SETS[w][1], src[w]["commit"][:10]) for w, n in zip((L, B), counts())))


# ---- build: the specification's symbols, styles, section and registry -----------------------------------------

SECTION = '''<section id="icons" data-icon="d-icons" data-group="Reference" data-title="Icons">
<h2>Icons</h2>
<p>The interface is words, numbers and visuals first. An icon stands beside a word: at the head of a plate, before a
command in the palette, before a key in a list of keys, and alone only on a control too small for its name, which then
says its name when it is pointed at or focused. None of them is drawn here. All __N__ are taken from two open sets,
<a href="https://github.com/lucide-icons/lucide">Lucide</a> (__NL__ of them) and
<a href="https://github.com/lucide-icons/lucide-lab">Lucide Lab</a> (__NB__, marked below), both under the ISC licence,
with the icons Lucide has from Feather under MIT; the sets' own files and licences are kept in <code>ui/icons</code>,
with the commit each was taken at.</p>
<p>The rules they keep. One grid of 24, and one stroke of one pixel at every size an icon is drawn at: the sets draw
theirs two wide, and here the line is as thin as every other hairline of <a href="#look">the look</a>. Ends and corners
are round, as the sets have them. An icon takes the colour of the words beside it and glows with them. Every action of
<a href="#keys">the key table</a> has one icon and no two actions share one: its line of the registry names it
(<code>"icon"</code>), so the palette, the lists of keys and the program's own files cannot disagree. An icon never
carries a measurement; an engine is never an icon, it is its colour and its name; and a state of a rule is drawn with
the rule's own icon from its file, never with one of these.</p>
<p>One is added as a row in the table of <code>ui/tools/icons.py</code>: <code>icons.py fetch</code> downloads the file,
and <code>icons.py</code> writes the symbols at the head of this file, each action's icon into the registry and this
section. The symbols are the single source: <code>spec.py export icons</code> writes each as a file for the program.</p>
<div data-icons>
__GALLERY__
<p class="quiet">__N__ icons: __NL__ from Lucide, __NB__ from Lucide Lab.</p>
</div>
</section>
'''

PAGE_CSS = '''<style id="product-icons">
/* icons: written by ui/tools/icons.py. On a grid of 24, the stroke one pixel at any size. */
__CSS__
#icons .icons{grid-template-columns:repeat(auto-fill,minmax(230px,1fr))}
#icons .icons div svg{width:24px;height:24px} #icons .ico{--s:24px}
#icons .icons div.lab code::after{content:" · Lab"}
#icons h3{margin:22px 0 0}
svg.kicon{width:16px;height:16px;margin-right:9px;vertical-align:-3px;color:var(--ink2)}
</style>'''


def build():
    m = meanings()
    nl, nb = counts()
    s = open(SPEC, encoding="utf-8", newline="").read()
    crlf = "\r\n" in s
    if crlf:
        s = s.replace("\r\n", "\n")

    # the symbols, in the block that is theirs
    head = '<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>\n'
    a = s.index(head, s.index("The icon vocabulary")) + len(head)
    b = s.index("</defs></svg>", a)
    s = s[:a] + symbols() + "\n" + s[b:]

    # their styles, after the faces
    css = PAGE_CSS.replace("__CSS__", CSS)
    old = re.search(r'<style id="product-icons">.*?</style>\n', s, flags=re.S)
    if old:
        s = s[:old.start()] + css + "\n" + s[old.end():]
    else:
        f = re.search(r'<style id="product-fonts">.*?</style>\n', s, flags=re.S)
        s = s[:f.end()] + css + "\n" + s[f.end():]

    # each action's icon, in its line of the registry
    def with_icon(line):
        action = line.group(1)
        body = re.sub(r', "icon": "[^"]*"', "", line.group(0))
        end = "}," if body.endswith("},") else "}"
        return body[:-len(end)] + f', "icon": "{of_action(action)}"' + end
    s, n = re.subn(r'^\{"action": "([^"]+)", "label": .*\},?$', with_icon, s, flags=re.M)
    assert n == len(labels()), (n, len(labels()))

    # the section
    gallery = []
    for group, items in ICONS:
        lab = {B: ' class="lab"'}
        cells = "".join(
            f'<div{lab.get(where, "")}><span class="ico"><svg><use href="#i-{name}"/></svg></span>'
            f"<span>{html.escape(m[name][3], quote=False)}</span><code>{name}</code></div>\n" for name, where, _, _ in items)
        gallery.append(f'<h3>{group}</h3>\n<div class="icons">\n{cells}</div>')
    sec = (SECTION.replace("__GALLERY__", "\n".join(gallery)).replace("__NL__", str(nl)).replace("__NB__", str(nb)).replace("__N__", str(nl + nb)))
    k = re.search(r'<section id="icons"[^>]*>.*?</section>\n', s, flags=re.S)
    s = s[:k.start()] + sec + s[k.end():]

    open(SPEC, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
    print(f"spec.html: {nl + nb} symbols ({nl} Lucide, {nb} Lucide Lab), {n} actions named their icon")


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
    elif not sys.argv[1:]:
        build()
    else:
        raise SystemExit(__doc__)
