"""The measures the kit is built from: counts over the element compositions of the dump aep_dump.jsx wrote.

    python -I aep_measures.py DUMP.jsonl ui/kit/reference.json

Only numbers leave the dump: sizes, weights, strengths, times. None of the reference's shapes or words do,
beyond one short example of what each size of type was used for.
"""
import collections
import json
import math
import sys

comps = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
elements = [c for c in comps if c["folder"].startswith("Graphic Elements") and "Prerenders" not in c["folder"]]


def nodes(node):
    stack = [node]
    while stack:
        n = stack.pop()
        if not n:
            continue
        yield n
        stack += n.get("c", [])


def ranked(counter, n=12, keyfmt=str):
    return [[keyfmt(k), v] for k, v in counter.most_common(n)]


types, examples = collections.Counter(), {}
tracking, leading = collections.Counter(), collections.Counter()
stroke, dashes = collections.Counter(), collections.Counter()
layer_op, group_op = collections.Counter(), collections.Counter()
squares, bars, circles, lines = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
moves, fades, slides, towards = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
starts, stagger, trims, kinds, effects = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
keyed = collections.Counter()

for c in elements:
    first = []
    for lay in c["layers"]:
        kinds[lay["t"]] += 1
        t_first = None
        for n in nodes(lay.get("p")):
            m = n["m"]
            v = n.get("v")
            if m == "ADBE Text Document" and v:
                key = (v.get("style") or "", round(v.get("size", 0), 1))
                types[key] += 1
                examples.setdefault(key, (v.get("text") or "").replace("\r", " ").strip()[:14])
                tracking[v.get("tracking")] += 1
                if v.get("leading") and v.get("size"):
                    leading[round(v["leading"] / v["size"], 2)] += 1
            elif m == "ADBE Vector Stroke Width" and v is not None:
                stroke[round(v, 2)] += 1
            elif m == "ADBE Vector Stroke Dashes":
                dashes[tuple(round(x["v"], 1) for x in n.get("c", []) if x.get("v") is not None)] += 1
            elif m == "ADBE Vector Group Opacity" and v is not None:
                group_op[round(v)] += 1
            elif m == "ADBE Effect Parade":
                for e in n.get("c", []):
                    effects[e["m"].replace("ADBE ", "")] += 1
            elif m == "ADBE Vector Shape" and v:
                vs = v["v"]
                xs, ys = [p[0] for p in vs], [p[1] for p in vs]
                w, h = max(xs) - min(xs), max(ys) - min(ys)
                curved = any(abs(t[0]) > 0.01 or abs(t[1]) > 0.01 for t in v["i"] + v["o"])
                if len(vs) == 4 and v["closed"] and not curved:
                    if abs(w - h) < 0.3 and w <= 12:
                        squares[round(w, 1)] += 1
                    elif w >= 3 * h:
                        bars[round(h, 1)] += 1
                elif len(vs) == 4 and v["closed"] and curved and abs(w - h) < 0.6:
                    circles[round(w, 1)] += 1
                elif len(vs) == 2 and not curved:
                    lines[round(math.hypot(w, h), 1)] += 1
            ks = n.get("k")
            if ks:
                keyed[m.replace("ADBE ", "")] += 1
                t_first = ks[0]["t"] if t_first is None else min(t_first, ks[0]["t"])
                if len(ks) == 2:
                    oe, ie = ks[0].get("oe") or [[0, 0]], ks[1].get("ie") or [[0, 0]]
                    d = round(ks[1]["t"] - ks[0]["t"], 2)
                    name = m.replace("ADBE ", "")
                    if name == "Opacity":
                        fades[(round(ks[0]["v"]), round(ks[1]["v"]), d)] += 1
                    else:
                        moves[(name, round(oe[0][1]), round(ie[0][1]), d)] += 1
                    if name == "Position":
                        dx, dy = ks[1]["v"][0] - ks[0]["v"][0], ks[1]["v"][1] - ks[0]["v"][1]
                        slides[round(math.hypot(dx, dy) / 5) * 5] += 1
                        towards["right" if abs(dx) > abs(dy) and dx > 0 else "left" if abs(dx) > abs(dy) else "down" if dy > 0 else "up"] += 1
                    if name.startswith("Vector Trim"):
                        trims[(name[-5:].strip(), round(ks[0]["v"]), round(ks[1]["v"]), d)] += 1
        tg = next((n for n in (lay.get("p") or {}).get("c", []) if n["m"] == "ADBE Transform Group"), {})
        for n in tg.get("c", []):
            if n["m"] == "ADBE Opacity" and not n.get("k") and n.get("v") is not None:
                layer_op[round(n["v"])] += 1
        if t_first is not None:
            first.append(round(t_first, 2))
            starts[round(t_first, 1)] += 1
    first.sort()
    for a, b in zip(first, first[1:]):
        if b > a:
            stagger[round(b - a, 2)] += 1

out = {
    "source": {"compositions": len(elements), "layers": sum(len(c["layers"]) for c in elements), "layers_by_kind": dict(kinds)},
    "type": [{"weight": k[0], "size": k[1], "count": v, "example": examples[k]} for k, v in types.most_common(31)],
    "tracking": ranked(tracking, 4), "leading_over_size": ranked(leading, 3),
    "stroke_width": ranked(stroke, 10), "dashes": ranked(dashes, 6, lambda k: " ".join(str(x) for x in k)),
    "strength": {"layer": ranked(layer_op, 12), "group": ranked(group_op, 10)},
    "squares": ranked(squares, 10), "bar_heights": ranked(bars, 12), "circle_diameters": ranked(circles, 12), "line_lengths": ranked(lines, 6),
    "effects": ranked(effects, 6),
    "motion": {
        "keyed": ranked(keyed, 8),
        "moves": [{"property": k[0], "ease_out": k[1], "ease_in": k[2], "seconds": k[3], "count": v} for k, v in moves.most_common(10)],
        "fades": [{"from": k[0], "to": k[1], "seconds": k[2], "count": v} for k, v in fades.most_common(10)],
        "slide_pixels": ranked(slides, 10), "slide_towards": dict(towards),
        "trim": [{"which": k[0], "from": k[1], "to": k[2], "seconds": k[3], "count": v} for k, v in trims.most_common(6)],
        "first_key_at": ranked(starts, 8), "stagger": ranked(stagger, 8),
    },
}
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
print(sys.argv[2], "written:", len(elements), "compositions,", out["source"]["layers"], "layers")
print("type:", [(t["weight"], t["size"], t["count"]) for t in out["type"][:8]])
print("stroke:", out["stroke_width"][:6], "| strength:", out["strength"]["layer"][:8])
print("moves:", [(m["property"], m["ease_out"], m["ease_in"], m["seconds"], m["count"]) for m in out["motion"]["moves"][:4]], "| stagger:", out["motion"]["stagger"][:5])
