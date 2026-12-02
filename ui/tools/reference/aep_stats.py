"""What the reference's elements measure: read the dump After Effects wrote (one composition a line) and count.

    python -I aep_stats.py DUMP.jsonl SECTION [FOLDER-SUBSTRING]

SECTION: type | shapes | strength | motion | families | all
"""
import collections
import json
import math
import sys

PATH = sys.argv[1]
WHAT = sys.argv[2] if len(sys.argv) > 2 else "all"
ONLY = sys.argv[3] if len(sys.argv) > 3 else ""
comps = [json.loads(line) for line in open(PATH, encoding="utf-8") if line.strip()]
if ONLY:
    comps = [c for c in comps if ONLY.lower() in (c["folder"] + " / " + c["name"]).lower()]
elements = [c for c in comps if c["folder"].startswith("Graphic Elements") and "Prerenders" not in c["folder"]]


def leaves(node, path=()):
    if node is None:
        return
    if "c" in node:
        for ch in node["c"]:
            yield from leaves(ch, path + (node["m"],))
    else:
        yield path, node


def groups(node, want, path=()):
    """Every group with the match name `want`."""
    if node is None or "c" not in node:
        return
    if node["m"] == want:
        yield node
    for ch in node["c"]:
        yield from groups(ch, want, path + (node["m"],))


def top(counter, n=14, fmt=str):
    return "  ".join(f"{fmt(k)}×{v}" for k, v in counter.most_common(n))


def rgb(v):
    return "#%02X%02X%02X" % tuple(max(0, min(255, round(255 * x))) for x in v[:3])


if WHAT in ("type", "all"):
    sizes = collections.Counter()
    examples = collections.defaultdict(list)
    track, lead, just, fills, caps = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    for c in elements:
        for lay in c["layers"]:
            if lay["t"] != "text":
                continue
            for path, leaf in leaves(lay.get("p")):
                if leaf["m"] == "ADBE Text Document" and leaf.get("v"):
                    d = leaf["v"]
                    key = (d.get("style") or d.get("font"), round(d.get("size", 0), 1))
                    sizes[key] += 1
                    if len(examples[key]) < 4:
                        examples[key].append((d.get("text") or "").replace("\r", " / ")[:26])
                    track[d.get("tracking")] += 1
                    if d.get("leading") and d.get("size"):
                        lead[round(d["leading"] / d["size"], 2)] += 1
                    just[d.get("just")] += 1
                    if d.get("fill"):
                        fills[rgb(d["fill"])] += 1
                    caps[bool(d.get("caps"))] += 1
    print("== type: (weight, size) by use, with words set so")
    for k, n in sizes.most_common(40):
        print(f"   {n:5d}  {str(k[0]):10s} {k[1]:6.1f} px   {examples[k]}")
    print("   tracking:", top(track))
    print("   leading / size:", top(lead))
    print("   justification:", top(just), "| all caps flag:", dict(caps))
    print("   text fills:", top(fills))


def bbox(vs):
    xs, ys = [p[0] for p in vs], [p[1] for p in vs]
    return min(xs), min(ys), max(xs), max(ys)


def classify(shape):
    """A path as what it draws: (kind, measures)."""
    vs = shape["v"]
    n = len(vs)
    curved = any(abs(t[0]) > 0.01 or abs(t[1]) > 0.01 for t in shape["i"] + shape["o"])
    x0, y0, x1, y1 = bbox(vs)
    w, h = x1 - x0, y1 - y0
    if n == 2 and not curved:
        ang = math.degrees(math.atan2(vs[1][1] - vs[0][1], vs[1][0] - vs[0][0])) % 180
        ori = "h" if min(ang, 180 - ang) < 1 else "v" if abs(ang - 90) < 1 else "d45" if min(abs(ang - 45), abs(ang - 135)) < 2 else "d"
        return "line-" + ori, (round(math.hypot(w, h), 1),)
    if curved:
        if n == 4 and shape["closed"] and abs(w - h) < 0.6:
            return "circle", (round(w, 1),)
        return ("curve-closed" if shape["closed"] else "curve-open"), (round(w, 1), round(h, 1))
    if shape["closed"]:
        axis = all(abs(vs[i][0] - vs[(i + 1) % n][0]) < 0.05 or abs(vs[i][1] - vs[(i + 1) % n][1]) < 0.05 for i in range(n))
        if n == 4 and axis:
            return "rect", (round(w, 1), round(h, 1))
        if axis:
            return "poly-axis", (round(w, 1), round(h, 1), n)
        # sides that are neither horizontal nor vertical: cut corners
        cuts = []
        for i in range(n):
            a, b = vs[i], vs[(i + 1) % n]
            dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
            if dx > 0.05 and dy > 0.05:
                cuts.append((round(dx, 1), round(dy, 1)))
        if cuts and len(cuts) <= 4 and all(abs(c[0] - c[1]) < 0.6 for c in cuts) and n <= 8:
            return "chamfered", (round(w, 1), round(h, 1), cuts[0][0], len(cuts))
        return "polygon", (round(w, 1), round(h, 1), n)
    segs = []
    for i in range(n - 1):
        a, b = vs[i], vs[i + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        segs.append("h" if abs(dy) < 0.05 else "v" if abs(dx) < 0.05 else "d45" if abs(abs(dx) - abs(dy)) < 0.6 else "d")
    return "polyline", ("".join(s[0] for s in segs)[:8], round(w, 1), round(h, 1))


if WHAT in ("shapes", "all"):
    kinds = collections.Counter()
    meas = collections.defaultdict(collections.Counter)
    sw_by = collections.defaultdict(collections.Counter)
    dashes = collections.Counter()
    rects, ellipses = collections.Counter(), collections.Counter()
    fill_op, stroke_col, fill_col = collections.Counter(), collections.Counter(), collections.Counter()
    for c in elements:
        for lay in c["layers"]:
            if lay["t"] != "shape":
                continue
            for grp in groups(lay.get("p"), "ADBE Vectors Group"):
                shapes, stroke_w, has_fill, dash = [], None, False, None
                for ch in grp["c"]:
                    m = ch["m"]
                    if m == "ADBE Vector Shape - Group":
                        for _, leaf in leaves(ch):
                            if leaf["m"] == "ADBE Vector Shape" and leaf.get("v"):
                                shapes.append(classify(leaf["v"]))
                    elif m == "ADBE Vector Shape - Rect":
                        for _, leaf in leaves(ch):
                            if leaf["m"] == "ADBE Vector Rect Size" and leaf.get("v"):
                                shapes.append(("rect", (round(leaf["v"][0], 1), round(leaf["v"][1], 1))))
                    elif m == "ADBE Vector Shape - Ellipse":
                        for _, leaf in leaves(ch):
                            if leaf["m"] == "ADBE Vector Ellipse Size" and leaf.get("v"):
                                shapes.append(("circle", (round(leaf["v"][0], 1),)))
                    elif m == "ADBE Vector Graphic - Stroke":
                        for path, leaf in leaves(ch):
                            if leaf["m"] == "ADBE Vector Stroke Width":
                                stroke_w = round(leaf["v"], 2) if leaf.get("v") is not None else None
                            elif leaf["m"] == "ADBE Vector Stroke Color" and leaf.get("v"):
                                stroke_col[rgb(leaf["v"])] += 1
                            elif leaf["m"].startswith("ADBE Vector Stroke Dash") or leaf["m"].startswith("ADBE Vector Stroke Gap"):
                                dash = (dash or ()) + ((leaf["m"][-6:].strip(), round(leaf["v"], 1)),)
                    elif m == "ADBE Vector Graphic - Fill":
                        has_fill = True
                        for _, leaf in leaves(ch):
                            if leaf["m"] == "ADBE Vector Fill Opacity" and leaf.get("v") is not None:
                                fill_op[round(leaf["v"])] += 1
                            elif leaf["m"] == "ADBE Vector Fill Color" and leaf.get("v"):
                                fill_col[rgb(leaf["v"])] += 1
                if dash:
                    dashes[dash] += 1
                for k, ms in shapes:
                    how = ("stroke" if stroke_w is not None else "") + ("+fill" if has_fill else "")
                    kinds[(k, how or "none")] += 1
                    meas[k][ms] += 1
                    if stroke_w is not None:
                        sw_by[k][stroke_w] += 1
    print("== shapes by what they draw and how")
    for k, n in kinds.most_common(30):
        print(f"   {n:6d}  {k[0]:13s} {k[1]}")
    for k in ("rect", "chamfered", "circle", "line-h", "line-v", "line-d45", "polyline", "poly-axis"):
        if meas[k]:
            print(f"   {k}: {top(meas[k], 22)}")
    print("   stroke widths by kind:")
    for k, cnt in sw_by.items():
        print(f"      {k:13s} {top(cnt, 8)}")
    print("   dashes:", top(dashes, 10))
    print("   fill opacity:", top(fill_op, 10), "| fill colours:", top(fill_col, 8), "| stroke colours:", top(stroke_col, 8))
    # the heights of filled rectangles (bars), and the sides of small squares (dots)
    hs, sq = collections.Counter(), collections.Counter()
    for (w, h), n in meas["rect"].items():
        if w >= 3 * h:
            hs[h] += n
        if abs(w - h) < 0.3 and w <= 12:
            sq[w] += n
    print("   bar heights (rects at least three times as wide as high):", top(hs, 16))
    print("   small squares:", top(sq, 12))

if WHAT in ("strength", "all"):
    op, bm, kinds, gop = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    eff = collections.Counter()
    for c in elements:
        for lay in c["layers"]:
            kinds[lay["t"]] += 1
            bm[lay.get("bm")] += 1
            for path, leaf in leaves(lay.get("p")):
                if leaf["m"] == "ADBE Opacity" and len(path) == 2 and "k" not in leaf and leaf.get("v") is not None:
                    op[round(leaf["v"])] += 1
                if leaf["m"] == "ADBE Vector Group Opacity" and leaf.get("v") is not None:
                    gop[round(leaf["v"])] += 1
            for g in groups(lay.get("p"), "ADBE Effect Parade"):
                for e in g["c"]:
                    eff[e["m"]] += 1
    print("== layers by kind:", dict(kinds))
    print("   layer opacity (not animated):", top(op, 16))
    print("   group opacity:", top(gop, 10))
    print("   blending modes:", top(bm, 8))
    print("   effects:", top(eff, 12))

if WHAT in ("motion", "all"):
    INTERP = {6612: "linear", 6613: "bezier", 6614: "hold"}
    dur = collections.defaultdict(collections.Counter)
    nkeys = collections.defaultdict(collections.Counter)
    interp, infl = collections.Counter(), collections.Counter()
    slide = collections.Counter()
    slide_dir = collections.Counter()
    flick = collections.Counter()
    trim = collections.Counter()
    rot = collections.Counter()
    starts = collections.Counter()
    scale_from = collections.Counter()
    stagger = collections.Counter()
    for c in elements:
        first = []
        for lay in c["layers"]:
            t_first = None
            for path, leaf in leaves(lay.get("p")):
                ks = leaf.get("k")
                if not ks:
                    continue
                m = leaf["m"]
                d = round(ks[-1]["t"] - ks[0]["t"], 2)
                dur[m][d] += 1
                nkeys[m][leaf.get("nk")] += 1
                t_first = ks[0]["t"] if t_first is None else min(t_first, ks[0]["t"])
                for k in ks:
                    interp[INTERP.get(k.get("oi"), k.get("oi"))] += 1
                    for e in k.get("ie") or []:
                        infl[round(e[1])] += 1
                if m == "ADBE Position" and len(ks) == 2:
                    a, b = ks[0]["v"], ks[1]["v"]
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    slide[round(math.hypot(dx, dy) / 5) * 5] += 1
                    slide_dir["right" if abs(dx) > abs(dy) and dx > 0 else "left" if abs(dx) > abs(dy) else "down" if dy > 0 else "up"] += 1
                if m == "ADBE Opacity" and leaf.get("nk", 0) >= 2:
                    flick[(leaf["nk"], tuple(round(k["v"]) for k in ks[:8]))] += 1
                if m in ("ADBE Vector Trim Start", "ADBE Vector Trim End"):
                    trim[(m[-5:].strip(), round(ks[0]["v"]), round(ks[-1]["v"]), d)] += 1
                if m == "ADBE Rotate Z" and d > 0:
                    rot[round((ks[-1]["v"] - ks[0]["v"]) / d / 5) * 5] += 1
                if m == "ADBE Scale" and len(ks) >= 2:
                    scale_from[(round(ks[0]["v"][0]), round(ks[-1]["v"][0]))] += 1
            if t_first is not None:
                first.append(round(t_first, 2))
                starts[round(t_first, 1)] += 1
        first.sort()
        for a, b in zip(first, first[1:]):
            stagger[round(b - a, 2)] += 1
    print("== motion: what is keyframed, how many keys, how long (seconds from first key to last)")
    for m, cnt in sorted(dur.items(), key=lambda kv: -sum(kv[1].values()))[:10]:
        print(f"   {sum(cnt.values()):5d}  {m:28s} keys {top(nkeys[m], 5)}   lasts {top(cnt, 8)}")
    print("   interpolation out of a key:", top(interp, 5), "| ease influence in:", top(infl, 8))
    print("   slides (pixels, to the nearest 5):", top(slide, 14), "| towards:", dict(slide_dir))
    print("   opacity (keys, values):")
    for k, n in flick.most_common(10):
        print(f"      {n:4d}  {k}")
    print("   trim (which, from, to, seconds):", top(trim, 10))
    print("   rotation, degrees a second:", top(rot, 10))
    print("   scale from → to:", top(scale_from, 8))
    print("   first key of a layer at (s):", top(starts, 14))
    print("   stagger between layers of one comp (s):", top(stagger, 12))

if WHAT in ("families", "all"):
    by = collections.defaultdict(list)
    for c in elements:
        by[c["folder"].replace("Graphic Elements / ", "").replace("Graphic Elements", "(top)")].append(c)
    print("== families")
    for f, cs in sorted(by.items()):
        kinds = collections.Counter(l["t"] for c in cs for l in c["layers"])
        sizes = collections.Counter()
        for c in cs:
            for lay in c["layers"]:
                for _, leaf in leaves(lay.get("p")):
                    if leaf["m"] == "ADBE Text Document" and leaf.get("v"):
                        sizes[round(leaf["v"].get("size", 0))] += 1
        dims = ", ".join(f"{c['name']} {c['w']}×{c['h']}" for c in cs[:4])
        print(f"   {f:22s} {len(cs):3d} comps | layers {dict(kinds)} | text sizes {top(sizes, 6)} | {dims}")
