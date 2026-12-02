"""One composition of the dump laid out: every layer with where it is, how strong, and what it draws, in the
composition's own pixels (layer and group positions and scales applied; rotation is noted, not applied).

    python -I aep_comp.py DUMP.jsonl "COMP NAME" [max layers]
    python -I aep_comp.py DUMP.jsonl --find "text"        which comps set this text
    python -I aep_comp.py DUMP.jsonl --ease               pairs of eases on two-key moves
"""
import collections
import json
import math
import sys

comps = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]


def kids(node, m):
    return [c for c in node.get("c", []) if c["m"] == m]


def val(node, m, default=None):
    for c in node.get("c", []):
        if c["m"] == m and "c" not in c:
            return c.get("v", default)
    return default


def find(node, m):
    if node is None:
        return
    if node["m"] == m:
        yield node
    for c in node.get("c", []):
        yield from find(c, m)


if sys.argv[2] == "--find":
    want = sys.argv[3]
    for c in comps:
        for lay in c["layers"]:
            for n in find(lay.get("p"), "ADBE Text Document"):
                if n.get("v") and want.lower() in (n["v"].get("text") or "").lower():
                    print(c["folder"], "/", c["name"], "| layer", lay["i"], "|", n["v"].get("style"), n["v"].get("size"), "|", repr(n["v"].get("text"))[:50])
    sys.exit()

if sys.argv[2] == "--ease":
    pairs, speeds = collections.Counter(), collections.Counter()
    for c in comps:
        if not c["folder"].startswith("Graphic Elements"):
            continue
        for lay in c["layers"]:
            stack = [lay.get("p")]
            while stack:
                n = stack.pop()
                if not n:
                    continue
                stack += n.get("c", [])
                ks = n.get("k")
                if ks and len(ks) == 2:
                    oe, ie = ks[0].get("oe") or [[0, 0]], ks[1].get("ie") or [[0, 0]]
                    pairs[(n["m"].replace("ADBE ", ""), round(oe[0][1]), round(ie[0][1]), round(ks[1]["t"] - ks[0]["t"], 2))] += 1
    for k, n in pairs.most_common(16):
        print(f"   {n:5d}  {k[0]:22s} out of the first key {k[1]:3d} %, into the second {k[2]:3d} %, over {k[3]} s")
    sys.exit()

name = sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 400
c = next(c for c in comps if c["name"] == name)
print(f"{c['folder']} / {c['name']}  {c['w']}×{c['h']}  {c['dur']} s at {c['fps']}  {len(c['layers'])} layers")


def xform(node, group="ADBE Transform Group", pos="ADBE Position", anc="ADBE Anchor Point", sc="ADBE Scale", rot="ADBE Rotate Z", op="ADBE Opacity"):
    t = (kids(node, group) or [{}])[0]

    def last(m, d):
        for ch in t.get("c", []):
            if ch["m"] == m:
                return ch["k"][-1]["v"] if ch.get("k") else ch.get("v", d)
        return d
    p, a, s = last(pos, [0, 0]), last(anc, [0, 0]), last(sc, [100, 100])
    return (p[0], p[1], a[0], a[1], s[0] / 100.0, s[1] / 100.0, last(rot, 0), last(op, 100))


def apply(tf, x, y):
    px, py, ax, ay, sx, sy, _, _ = tf
    return px + (x - ax) * sx, py + (y - ay) * sy


def shapes(node, tfs, out, depth=0):
    """Paths, rects and ellipses under a contents group, with the stroke and fill beside them."""
    here = []
    stroke = fill = None
    dash = None
    for ch in node.get("c", []):
        m = ch["m"]
        if m == "ADBE Vector Group":
            gt = xform(ch, "ADBE Vector Transform Group", "ADBE Vector Position", "ADBE Vector Anchor", "ADBE Vector Scale", "ADBE Vector Rotation", "ADBE Vector Group Opacity")
            for cont in kids(ch, "ADBE Vectors Group"):
                shapes(cont, tfs + [gt], out, depth + 1)
        elif m == "ADBE Vector Shape - Group":
            for n in find(ch, "ADBE Vector Shape"):
                if n.get("v"):
                    here.append(("path", n["v"]))
        elif m == "ADBE Vector Shape - Rect":
            sz, ps = val(ch, "ADBE Vector Rect Size", [0, 0]), val(ch, "ADBE Vector Rect Position", [0, 0])
            here.append(("rect", (ps[0] - sz[0] / 2, ps[1] - sz[1] / 2, ps[0] + sz[0] / 2, ps[1] + sz[1] / 2)))
        elif m == "ADBE Vector Shape - Ellipse":
            sz, ps = val(ch, "ADBE Vector Ellipse Size", [0, 0]), val(ch, "ADBE Vector Ellipse Position", [0, 0])
            here.append(("ellipse", (ps[0] - sz[0] / 2, ps[1] - sz[1] / 2, ps[0] + sz[0] / 2, ps[1] + sz[1] / 2)))
        elif m == "ADBE Vector Graphic - Stroke":
            stroke = val(ch, "ADBE Vector Stroke Width")
            for d in kids(ch, "ADBE Vector Stroke Dashes"):
                dash = [round(x.get("v", 0), 1) for x in d.get("c", []) if "v" in x]
        elif m == "ADBE Vector Graphic - Fill":
            fill = True
    for kind, g in here:
        if kind == "path":
            pts = g["v"]
        else:
            pts = [(g[0], g[1]), (g[2], g[3])]
        for tf in reversed(tfs):
            pts = [apply(tf, x, y) for x, y in pts]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        op = 1.0
        for tf in tfs:
            op *= tf[7] / 100.0
        curved = kind == "path" and any(abs(t[0]) > 0.01 or abs(t[1]) > 0.01 for t in g["i"] + g["o"])
        out.append((kind + ("~" if curved else "") + (f"/{len(g['v'])}" + ("c" if g["closed"] else "o") if kind == "path" else ""), min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys),
                    stroke, fill, dash, op))


for lay in c["layers"][:limit]:
    p = lay.get("p") or {}
    tf = xform(p)
    eff = [e["m"].replace("ADBE ", "") for g in find(p, "ADBE Effect Parade") for e in g.get("c", [])]
    keyed = []
    stack = [p]
    while stack:
        n = stack.pop()
        stack += n.get("c", [])
        if n.get("k"):
            ks = n["k"]
            keyed.append(f"{n['m'].replace('ADBE ', '')} {ks[0]['t']:.2f}-{ks[-1]['t']:.2f}s")
    head = f"{lay['i']:3d} {lay['t']:6s} op {tf[7]:5.1f} at ({tf[0]:7.1f},{tf[1]:7.1f}) sc {tf[4] * 100:5.1f}"
    if abs(tf[6]) > 0.01:
        head += f" rot {tf[6]:.0f}"
    if lay["t"] == "text":
        d = next(find(p, "ADBE Text Document"), {}).get("v") or {}
        print(head, f"| {d.get('style')} {d.get('size')} px {'black' if d.get('fill') and sum(d['fill'][:3]) < 0.2 else ''} {(d.get('text') or '')[:30]!r}", ("| " + ", ".join(keyed[:3])) if keyed else "")
        continue
    if lay["t"] in ("solid", "comp", "file", "null"):
        print(head, f"| {lay.get('src')} {lay.get('sw')}×{lay.get('sh')}", ("| fx " + ",".join(eff)) if eff else "", ("| " + ", ".join(keyed[:3])) if keyed else "")
        continue
    out = []
    for root in find(p, "ADBE Root Vectors Group"):
        shapes(root, [tf], out)
    agg = collections.Counter()
    for kind, x, y, w, h, stroke, fill, dash, op in out:
        agg[(kind, round(w, 1), round(h, 1), ("s%.2g" % stroke) if stroke is not None else "", "f" if fill else "", str(dash or ""), round(op * 100))] += 1
    desc = "; ".join(f"{n}× {k[0]} {k[1]}×{k[2]} {k[3]}{k[4]} {k[5]} {'' if k[6] == round(tf[7]) else str(k[6]) + '%'}".strip() for k, n in agg.most_common(5))
    box = ""
    if out:
        x0, y0 = min(o[1] for o in out), min(o[2] for o in out)
        x1, y1 = max(o[1] + o[3] for o in out), max(o[2] + o[4] for o in out)
        box = f"box ({x0:.0f},{y0:.0f}) {x1 - x0:.0f}×{y1 - y0:.0f}"
    print(head, "|", box, "|", desc[:230], ("| fx " + ",".join(eff)) if eff else "", ("| " + ", ".join(keyed[:2])) if keyed else "")
