"""The keys drawn on a keyboard: the cheat sheet in the Keys section of ui/spec.html, and the keys panel of the main
window's drawing, both from the registry's key table and nothing else.

    python ui/tools/keyboard.py            # rewrites the figure between the marks <!-- keyboard --> in the section `keys`

The board is a keyboard as it is on the desk: ANSI, without the number pad, which no key of the table uses. Every row
of the key table with a key is put on the board's keys: a key with no modifier on the first layer, Shift and Ctrl on a
layer each, and the second keys of a group (O, F, L, P, M, ') on the group's layer, which its first key opens. A
row the board cannot place is refused, so a key added to the table is drawn or the script says why not.

The figure is drawn here, every layer of every key written into the page; its script only chooses which layer and
which place is shown, says what the key under the pointer does, and follows the reader's own keyboard. The main
window's keys panel is the same board, on its first layer, for the viewport (`panel()`).
"""
import html
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import icons  # noqa: E402
from kit import ic  # noqa: E402

SPEC = os.path.join(HERE, "..", "spec.html")
U = 60                       # the pixels of a unit, the side of a letter's key, in the specification's figure

# ---- the board -----------------------------------------------------------------------------------------------------
# (code, legend, x, y, width): a key by the name the browser gives it (KeyboardEvent.code), what is printed on it, where
# its upper left corner is and how wide it is, in units. The function keys stand half a unit above the rest.
LAYOUT = (
    [("Escape", "Esc", 0, 0, 1)] + [(f"F{i}", f"F{i}", x, 0, 1) for i, x in zip(range(1, 13), (2, 3, 4, 5, 6.5, 7.5, 8.5, 9.5, 11, 12, 13, 14))]
    + [("PrintScreen", "PrtSc", 15.25, 0, 1), ("ScrollLock", "ScrLk", 16.25, 0, 1), ("Pause", "Pause", 17.25, 0, 1)]
    + [("Backquote", "`", 0, 1.5, 1)] + [(f"Digit{d}", d, 1 + i, 1.5, 1) for i, d in enumerate("1234567890")]
    + [("Minus", "-", 11, 1.5, 1), ("Equal", "=", 12, 1.5, 1), ("Backspace", "Backspace", 13, 1.5, 2),
       ("Insert", "Ins", 15.25, 1.5, 1), ("Home", "Home", 16.25, 1.5, 1), ("PageUp", "PgUp", 17.25, 1.5, 1)]
    + [("Tab", "Tab", 0, 2.5, 1.5)] + [(f"Key{c}", c, 1.5 + i, 2.5, 1) for i, c in enumerate("QWERTYUIOP")]
    + [("BracketLeft", "[", 11.5, 2.5, 1), ("BracketRight", "]", 12.5, 2.5, 1), ("Backslash", "\\", 13.5, 2.5, 1.5),
       ("Delete", "Del", 15.25, 2.5, 1), ("End", "End", 16.25, 2.5, 1), ("PageDown", "PgDn", 17.25, 2.5, 1)]
    + [("CapsLock", "Caps", 0, 3.5, 1.75)] + [(f"Key{c}", c, 1.75 + i, 3.5, 1) for i, c in enumerate("ASDFGHJKL")]
    + [("Semicolon", ";", 10.75, 3.5, 1), ("Quote", "'", 11.75, 3.5, 1), ("Enter", "Enter", 12.75, 3.5, 2.25)]
    + [("ShiftLeft", "Shift", 0, 4.5, 2.25)] + [(f"Key{c}", c, 2.25 + i, 4.5, 1) for i, c in enumerate("ZXCVBNM")]
    + [("Comma", ",", 9.25, 4.5, 1), ("Period", ".", 10.25, 4.5, 1), ("Slash", "/", 11.25, 4.5, 1), ("ShiftRight", "Shift", 12.25, 4.5, 2.75),
       ("ArrowUp", "↑", 16.25, 4.5, 1)]
    + [("ControlLeft", "Ctrl", 0, 5.5, 1.25), ("MetaLeft", "Win", 1.25, 5.5, 1.25), ("AltLeft", "Alt", 2.5, 5.5, 1.25), ("Space", "Space", 3.75, 5.5, 6.25),
       ("AltRight", "Alt", 10, 5.5, 1.25), ("MetaRight", "Win", 11.25, 5.5, 1.25), ("ContextMenu", "Menu", 12.5, 5.5, 1.25),
       ("ControlRight", "Ctrl", 13.75, 5.5, 1.25), ("ArrowLeft", "←", 15.25, 5.5, 1), ("ArrowDown", "↓", 16.25, 5.5, 1), ("ArrowRight", "→", 17.25, 5.5, 1)])
CODES = {k[0] for k in LAYOUT}
assert len(CODES) == len(LAYOUT) == 87, "a keyboard of 87 keys, each once"
WIDE, HIGH = 18.25, 6.5      # the board in units
MODS = {"ShiftLeft": "shift", "ShiftRight": "shift", "ControlLeft": "ctrl", "ControlRight": "ctrl"}

# the table's names of keys, as the board's
NAMED = {"Space": "Space", "Tab": "Tab", "Home": "Home", "End": "End", "Delete": "Delete", "Insert": "Insert", "Esc": "Escape", "Enter": "Enter",
         "`": "Backquote", "-": "Minus", "=": "Equal", "[": "BracketLeft", "]": "BracketRight", "\\": "Backslash", ";": "Semicolon", "'": "Quote",
         ",": "Comma", ".": "Period", "/": "Slash", "←": "ArrowLeft", "↑": "ArrowUp", "↓": "ArrowDown", "→": "ArrowRight"}
# a group's first key, and the layer it opens
PREFIX = {"O": "o", "F": "f", "L": "l", "P": "p", "M": "m", "'": "q"}
WHERE = {"anywhere": "a", "anywhere but a text field": "t", "viewport": "v", "the settings window": "s"}
# where the focus can be, and which of the table's places mean something there
# the settings window is a panel: its keys mean something where a panel has the focus
PLACES = (("viewport", "The viewport", "avt"), ("panel", "A panel or a list", "ats"), ("text", "A text field", "a"))


def codes(tok):
    """The board's keys for one name of the table: a key, or a run like 1–9."""
    if tok in NAMED:
        return [NAMED[tok]]
    if re.fullmatch(r"[A-Z]", tok):
        return ["Key" + tok]
    if re.fullmatch(r"[0-9]", tok):
        return ["Digit" + tok]
    if re.fullmatch(r"F([1-9]|1[0-2])", tok):
        return [tok]
    m = re.fullmatch(r"([0-9])–([0-9])", tok)
    if m:
        return ["Digit" + str(d) for d in range(int(m[1]), int(m[2]) + 1)]
    raise SystemExit(f"keyboard.py: no key on the board for {tok!r}")


def place(key):
    """(layer, the board's keys, how) for a key of the table: how is "held" for a key that does its thing while held."""
    if key == "Alt, held":
        return "base", ["AltLeft", "AltRight"], "held"
    mod = None
    head = key.split("+", 1)
    if len(head) == 2 and head[0] in ("Shift", "Ctrl"):
        mod, key = head
    t = key.split(" ")
    if mod is None and len(t) == 2 and t[0] in PREFIX:
        return PREFIX[t[0]], codes(t[1]), ""
    return (mod.lower() if mod else "base"), [c for x in t for c in codes(x)], ""


def bindings(keys):
    """{layer: {code: (row, how)}}, every key of the table on the board, and the rows reached by name alone."""
    out, by_name = {}, []
    for k in keys:
        if not k.get("key"):
            by_name.append(k)
            continue
        layer, cs, how = place(k["key"])
        for c in cs:
            assert c in CODES, (k["key"], c)
            was = out.setdefault(layer, {}).get(c)
            assert not was, f"{k['key']} ({k['action']}) and {was[0]['key']} ({was[0]['action']}) are one key on one layer"
            out[layer][c] = (k, how)
    for tok, layer in PREFIX.items():
        assert layer in out, f"no second keys after {tok}"
        assert NAMED.get(tok, "Key" + tok) not in out.get("base", {}), f"{tok} opens a group and means something else besides"
    return out, by_name


def group_name(tok, rows):
    """What a group's first key is called on the board: the table's name of the group, or, for a group of one action,
    that action's name."""
    gs = {r["group"] for r in rows}
    if len(gs) == 1:
        m = re.fullmatch(r"(.+) \(.+, then\)", next(iter(gs)))
        if m:
            return m[1]
    acts = {r["action"] for r in rows}
    if len(acts) == 1:
        return rows[0]["label"]
    raise SystemExit(f"keyboard.py: the keys after {tok} have no one name")


def layers(keys):
    """The board's layers in the order they are offered: (id, name, {code: (row, how)}), and the rows by name alone."""
    b, by_name = bindings(keys)
    out = [("base", "Single keys", b["base"]), ("shift", "Shift +", b.get("shift", {})), ("ctrl", "Ctrl +", b.get("ctrl", {}))]
    for tok, lid in PREFIX.items():
        rows = [r for r, _ in b[lid].values()]
        out.append((lid, f"{tok}, then: {group_name(tok, rows)}", b[lid]))
    assert {lid for lid, _, _ in out} == set(b), "a layer the board does not offer"
    return out, by_name


def board(u=U, place_id="viewport", every=True, cls=""):
    """A board in the kit's pieces, `u` pixels a unit. `every`: every layer written into it (the figure); else the first
    layer alone (the main window's panel). The first layer is the one shown, for the focus in `place_id`."""
    keys = icons.keys()
    L, _ = layers(keys)
    groups = {lid: (name, b) for lid, name, b in L}
    allowed = dict((p, w) for p, _, w in PLACES)[place_id]
    out = []
    for code, legend, x, y, w in LAYOUT:
        parts, cap = [], []
        for lid, name, b in (L if every else L[:1]):
            shown = lid == "base"
            sh = " is-shown" if shown else ""
            if code in b:
                k, how = b[code]
                wide = " is-wide" if w >= 2 else ""
                label = k["label"] + (", while held" if how == "held" else "")
                # in the window's panel a key is a control of the drawing, bound to its action as every control is (its tip,
                # its item); in the figure it is the figure's, which says what it does itself
                bind = "" if every else f' data-act="{k["action"]}"'
                parts.append(f'<span class="lv{sh}{wide}" data-l="{lid}" data-ka="{k["action"]}"{bind} data-w="{WHERE[k["where"]]}">{ic(k["icon"])}'
                             f'<span>{html.escape(label)}</span></span>')
                if shown:
                    cap.append("is-bound")
                    if WHERE[k["where"]] not in allowed:
                        cap.append("is-faint")
            elif lid == "base" and code in {NAMED.get(t, "Key" + t) for t in PREFIX}:
                tok = next(t for t in PREFIX if NAMED.get(t, "Key" + t) == code)
                gname, gb = groups[PREFIX[tok]]
                gname = gname.split(": ", 1)[1]
                parts.append(f'<span class="lv{sh}" data-l="base" data-open="{PREFIX[tok]}"><span>{html.escape(gname)}…</span>'
                             f'<small>then {len(gb)} keys</small></span>')
                cap += ["is-bound", "is-group"]
        mod = MODS.get(code)
        c = " ".join(cap + (["is-mod"] if mod else []))
        style = f"--x:{x:g};--y:{y:g}" + (f";--w:{w:g}" if w != 1 else "")
        out.append(f'<div class="k-kc{" " + c if c else ""}" data-code="{code}"{f" data-mod={chr(34)}{mod}{chr(34)}" if mod else ""} style="{style}">'
                   f"<b>{html.escape(legend)}</b>{''.join(parts)}</div>")
    return (f'<div class="k-kb{" " + cls if cls else ""}" data-layer="base" data-place="{place_id}" style="--u:{u}px">' + "".join(out) + "</div>")


def size(u=U):
    """The board's width and height in pixels, at `u` a unit."""
    return round(WIDE * u - 4), round(HIGH * u - 4)


def panel(u):
    """The main window's keys panel while Alt is held: the board on its first layer, for the viewport."""
    return board(u, "viewport", every=False, cls="is-static")


# ---- the figure -----------------------------------------------------------------------------------------------------------
STYLE = """<style>
/* The keys on a keyboard (ui/tools/keyboard.py): the kit's board and keycaps, the layers and places to choose, what the
   key under the pointer does. The board is drawn at its size, and smaller where the column is narrower. */
.kbfig{margin:22px 0 34px}
.kbfig>.app{padding:18px 20px 16px;border:1px solid var(--rule);border-radius:8px}
.kbfig .kb-bar{display:flex;flex-wrap:wrap;gap:10px 28px;align-items:center;margin-bottom:14px}
.kbfig .kb-bar>div{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
.kbfig .kb-bar .k-tag{margin-right:6px}
.kbfig button.k-field{border:0;cursor:pointer;gap:6px}
.kbfig button.k-field>small{font:600 var(--k-t-cap)/1 var(--c-font);color:var(--c-ink3)}
.kbfig button.k-field[aria-pressed="true"]{background:var(--c-hot);color:var(--c-bg)} .kbfig button.k-field[aria-pressed="true"]>small{color:var(--c-bg)}
.kbfig button.k-field:focus-visible{outline:1px solid var(--c-accent);outline-offset:1px}
.kbfig .kb-fit{container-type:inline-size;max-width:__W__px;aspect-ratio:__W__/__H__;box-sizing:content-box;overflow:hidden;margin:-8px;padding:8px}   /* room for the focus ring, and no taller than the board drawn */
.kbfig .k-kb{transform-origin:0 0;scale:min(1,tan(atan2(100cqw,__W__px)))}
.kbfig .k-kb:focus{outline:none} .kbfig .k-kb:focus-visible{outline:1px dashed var(--c-accent);outline-offset:6px}
.kbfig .k-kc{cursor:default} .kbfig .k-kc.is-bound,.kbfig .k-kc.is-mod{cursor:pointer}
.kbfig .k-kc.is-at::before{border-color:var(--c-accent)}
.kbfig .kb-out{display:flex;align-items:center;gap:14px;min-height:42px;margin-top:14px;padding:0 0 0 2px;flex-wrap:wrap}
.kbfig .kb-say{display:flex;align-items:center;gap:10px;flex:0 1 auto;min-width:0}
.kbfig .kb-say>svg{width:20px;height:20px;flex:none;color:var(--c-holo2)}
.kbfig .kb-say>span{font:500 var(--k-t-label)/1.2 var(--c-font);color:var(--c-ink)}
.kbfig .kb-say>span.k-dim{font-size:var(--k-t-body);color:var(--c-ink3)}
.kbfig .kb-out>.k-cap{white-space:nowrap;color:var(--c-ink2)} .kbfig .kb-out>.k-cap>code{font-size:inherit}
.kbfig .kb-name{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center;margin-top:12px;padding-top:12px;border-top:1px solid color-mix(in srgb,var(--k-chrome) 40%,transparent)}
.kbfig .kb-name>span{display:inline-flex;align-items:center;gap:6px;font:500 var(--k-t-body)/1.2 var(--c-font);color:var(--c-ink2);cursor:default}
.kbfig .kb-name>span>.k-icon{width:16px;height:16px;color:var(--c-holo2)}
.kbfig .kb-name>span:hover{color:var(--c-ink)}
/* a control bound to an item wears the item's state elsewhere; on the board every key is drawn as the key it is */
.app .k-kb [data-b]{opacity:1}
</style>"""

SCRIPT = """<script>
/* The keys on a keyboard: which layer and which place are shown, what the key under the pointer does, and the reader's
   own keyboard while the pointer is over the board or the board has the focus. The board itself is in the page
   (ui/tools/keyboard.py); this only chooses among what is there, and reads the registry for what it says. The registry
   is at the end of the page, so this runs once the page is read. */
addEventListener("DOMContentLoaded", () => {
  const reg = JSON.parse(document.getElementById("spec-registry").textContent);
  const acts = new Map(reg.keys.map((k) => [k.action, k])), items = new Map(reg.items.map((i) => [i.id, i]));
  const STATE = { built: "built", partial: "partly built", ready: "ready to build", waiting: "waiting", cut: "cut" };
  const el = (t, c, kids) => { const e = document.createElement(t); if (c) e.className = c; for (const k of [].concat(kids || [])) if (k != null) e.append(k); return e; };
  for (const fig of document.querySelectorAll(".kbfig")) {
    const kb = fig.querySelector(".k-kb"), out = fig.querySelector(".kb-out"), idle = out.innerHTML;
    const tabs = [...fig.querySelectorAll("[data-to]")], spots = [...fig.querySelectorAll("[data-at]")], caps = [...kb.querySelectorAll(".k-kc")];
    const allow = { viewport: "avt", panel: "at", text: "a" };
    let pinned = null, over = false;
    const draw = () => {
      const L = kb.dataset.layer, ok = allow[kb.dataset.place];
      for (const c of caps) {
        let lv = null;
        for (const v of c.querySelectorAll(".lv")) { const on = v.dataset.l === L; v.classList.toggle("is-shown", on); if (on) lv = v; }
        c.classList.toggle("is-bound", !!lv);
        c.classList.toggle("is-group", !!(lv && lv.dataset.open));
        c.classList.toggle("is-faint", !!(lv && lv.dataset.w && !ok.includes(lv.dataset.w)));
        c.classList.toggle("is-on", (!!c.dataset.mod && c.dataset.mod === L) || !!c.querySelector('.lv[data-l="base"][data-open="' + L + '"]'));
      }
      for (const t of tabs) t.setAttribute("aria-pressed", String(t.dataset.to === L));
      for (const s of spots) s.setAttribute("aria-pressed", String(s.dataset.at === kb.dataset.place));
    };
    const layer = (L) => { kb.dataset.layer = L; draw(); };
    /* what a key does on the layer shown: its action's icon and name, its key, where it means something, its item */
    const say = (c) => {
      for (const x of caps) x.classList.toggle("is-at", x === c);
      if (!c) { out.innerHTML = idle; return; }
      const lv = c.querySelector(".lv.is-shown"), leg = c.querySelector("b").textContent;
      if (lv && lv.dataset.ka) {
        const a = acts.get(lv.dataset.ka), it = a.item && items.get(a.item);
        const ico = lv.querySelector("svg").cloneNode(true);
        const row = el("div", "kb-say", [ico, el("span", null, lv.querySelector("span").textContent), el("i", "k-key", a.key)]);
        out.replaceChildren(row, el("span", "k-cap", "where: " + a.where), el("span", "k-cap", a.group),
          it ? el("span", "k-cap", [el("code", null, it.id), " " + (STATE[it.state] || it.state) + (it.waits && it.waits.length ? ": " + it.waits.join(", ") : "")]) : null);
      } else if (lv && lv.dataset.open) {
        const t = tabs.find((x) => x.dataset.to === lv.dataset.open);
        out.replaceChildren(el("div", "kb-say", [el("span", null, "Opens the group " + t.textContent.replace(/\\d+$/, "").split(": ")[1] + ": the keys after it take the board's place until one is pressed, or Esc"), el("i", "k-key", leg)]));
      } else if (c.dataset.mod) {
        out.replaceChildren(el("div", "kb-say", [el("span", null, "Held, it shows the keys that go with it"), el("i", "k-key", leg)]));
      } else out.replaceChildren(el("div", "kb-say", [el("span", "k-dim", "Means nothing here"), el("i", "k-key", leg)]));
    };
    const hit = (c) => { c.classList.remove("is-hit"); void c.offsetWidth; c.classList.add("is-hit"); };
    for (const t of tabs) t.addEventListener("click", () => { layer(t.dataset.to); say(null); });
    for (const s of spots) s.addEventListener("click", () => { kb.dataset.place = s.dataset.at; draw(); });
    kb.addEventListener("pointerover", (e) => { const c = e.target.closest(".k-kc"); if (c && !pinned) say(c); });
    kb.addEventListener("pointerenter", () => { over = true; });
    kb.addEventListener("pointerleave", () => { over = false; if (!pinned) say(null); });
    kb.addEventListener("click", (e) => {
      const c = e.target.closest(".k-kc");
      if (!c) return;
      const lv = c.querySelector(".lv.is-shown");
      if (c.dataset.mod) { layer(kb.dataset.layer === c.dataset.mod ? "base" : c.dataset.mod); pinned = null; return say(c); }
      if (lv && lv.dataset.open) { layer(lv.dataset.open); pinned = null; return say(null); }
      pinned = pinned === c ? null : c; say(c); if (lv) hit(c);
    });
    for (const s of fig.querySelectorAll(".kb-name>span")) {
      s.addEventListener("pointerenter", () => { const a = acts.get(s.dataset.ka);
        out.replaceChildren(el("div", "kb-say", [s.querySelector("svg").cloneNode(true), el("span", null, a.label), el("i", "k-key", "Ctrl + K, its name")]), el("span", "k-cap", a.group)); });
      s.addEventListener("pointerleave", () => say(pinned));
    }
    /* the reader's keyboard: a key pressed is marked where it is on the board and says what it does on the layer shown;
       Shift and Ctrl show their layer while held, a group's first key opens its layer until the second or Esc */
    const listening = () => over || kb.contains(document.activeElement) || kb === document.activeElement;
    const capOf = (code) => caps.find((c) => c.dataset.code === code);
    let opened = false;
    addEventListener("keydown", (e) => {
      if (!listening() || e.altKey || e.metaKey) return;
      const c = capOf(e.code);
      if (!c) return;
      e.preventDefault();
      c.classList.add("is-down");
      if (c.dataset.mod) { if (kb.dataset.layer === "base") layer(c.dataset.mod); return say(c); }
      if (e.code === "Escape") { layer("base"); opened = false; return say(null); }
      const lv = c.querySelector(".lv.is-shown");
      if (lv && lv.dataset.open) { layer(lv.dataset.open); opened = true; return say(null); }
      say(c); if (lv) hit(c);
      if (opened) { opened = false; setTimeout(() => { if (kb.dataset.layer !== "base") layer("base"); }, 700); }
    });
    addEventListener("keyup", (e) => {
      const c = capOf(e.code);
      if (c) c.classList.remove("is-down");
      if (c && c.dataset.mod && kb.dataset.layer === c.dataset.mod) layer("base");
    });
    addEventListener("blur", () => { for (const c of caps) c.classList.remove("is-down"); });
    draw();
  }
});
</script>"""


def figure():
    keys = icons.keys()
    L, by_name = layers(keys)
    w, h = size()
    tabs = "".join(f'<button type="button" class="k-field" data-to="{lid}" aria-pressed="{str(lid == "base").lower()}">{html.escape(name)}'
                   f'<small>{len({r["action"] for r, _ in b.values()})}</small></button>' for lid, name, b in L)
    spots = "".join(f'<button type="button" class="k-field" data-at="{pid}" aria-pressed="{str(pid == "viewport").lower()}">{html.escape(name)}</button>'
                    for pid, name, _ in PLACES)
    names = "".join(f'<span data-ka="{k["action"]}">{ic(k["icon"])}{html.escape(k["label"])}</span>' for k in by_name)
    n_keys = sum(1 for k in keys if k.get("key"))
    idle = ('<div class="kb-say"><span class="k-dim">Rest the pointer on a key, or press one: while the pointer is over the board, '
            'or the board has the focus, it follows your keyboard</span></div>')
    return f"""<!-- keyboard: written by ui/tools/keyboard.py from the registry's key table; do not edit -->
{STYLE.replace("__W__", str(w)).replace("__H__", str(h))}
<figure class="kbfig" id="fig-keys">
<div class="app k-ground">
<div class="kb-bar"><div role="group" aria-label="Which keys"><span class="k-tag">Keys</span>{tabs}</div>
<div role="group" aria-label="Where the focus is"><span class="k-tag">The focus in</span>{spots}</div></div>
<div class="kb-fit">{board(U).replace('class="k-kb"', 'class="k-kb" tabindex="0" aria-label="The keyboard, every key of the key table on it"', 1)}</div>
<div class="kb-out" aria-live="polite">{idle}</div>
<div class="kb-name"><span class="k-tag" style="cursor:auto">By name only, in the palette</span>{names}</div>
</div>
<figcaption><b>Every key of the key table, on the keyboard it is pressed on.</b> {n_keys} rows of the table have a key and are on the
board; {len(by_name)} are reached by name alone, under it. The first layer holds the keys pressed alone; Shift and Ctrl each have a
layer, shown while either is held or chosen above; a key with a warm bar opens a group, and the group's second keys take the board's
place until one of them is pressed, or Esc. A key that means nothing where the focus is drawn faint: choose where the focus is above.
Rest the pointer on a key, or click it to keep what it says; with the pointer over the board, the keys you press are found on it.
This is also the keys panel: holding <kbd>Alt</kbd> anywhere in the program puts the same board in the middle of the window, for the place
the focus is in (<a href="#mock-main">the main window, drawn</a>; hold <kbd>Alt</kbd> there).</figcaption>
</figure>
{SCRIPT}
<!-- /keyboard -->"""


def splice(fig):
    s = open(SPEC, encoding="utf-8", newline="").read()
    crlf = "\r\n" in s
    if crlf:
        s = s.replace("\r\n", "\n")
    m = re.search(r"<!-- keyboard: .*?<!-- /keyboard -->", s, flags=re.S)
    if m:
        s = s[:m.start()] + fig + s[m.end():]
    else:
        a = s.index('<section id="keys"')
        i = s.index("<div data-keys></div>", a)
        s = s[:i] + fig + "\n" + s[i:]
    if crlf:
        s = s.replace("\n", "\r\n")
    open(SPEC, "w", encoding="utf-8", newline="").write(s)
    print("spec.html", len(s), "bytes; the keyboard", len(fig))


if __name__ == "__main__":
    L, by_name = layers(icons.keys())
    for lid, name, b in L:
        print(f"{lid:6} {name:34} {len(b):3} keys")
    print("by name", len(by_name))
    splice(figure())
