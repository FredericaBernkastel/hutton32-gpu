"""The paper's figures of results, drawn from the measurement logs; no number is typed in.

    fig_suite.svg        every case of the suite, and Golly's JvN29 patterns, against Golly 5.1 at
                         its best: with the CPU alone and with the GPU in the race
    fig_collection.svg   the patterns that come with Golly, against Golly at its best
    fig_gpu.svg          what the GPU costs: latencies, and time per generation by grid side

    python research/tools/fig_results.py          (writes research/figures/)

Sources: research/logs/2026-11-29/ghl-vs-golly-suite.tsv, ghl-gpu-vs-golly-suite.tsv,
ghl-jvn29-vs-golly.tsv, ghl-vs-golly-collection.tsv (tests/fixtures/vs_golly.py) and
ghl-gpubench.txt (ghl/examples/gpubench.rs). The Nobili32 cases were timed again on 2026-11-30, after
Nobili32's gate network went from 825 to 186 gates: research/logs/2026-11-30/ghl-nobili32-vs-golly-suite.tsv,
ghl-gpu-nobili32-vs-golly-suite.tsv and ghl-nobili32-vs-golly-collection.tsv replace their rows.
"""
import csv
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ddfig as dd  # noqa: E402
from ddfig import BLUE, GREEN, GREY, INK, MID, PURPLE, VERMILION, Svg  # noqa: E402

LOGS = os.path.join(HERE, "..", "logs", "2026-11-29")
OUT = os.path.join(HERE, "..", "figures")

# the engines, by the name the harness logs for the one that finished first
ENGINES = {"Host": "recursion", "HostCells": "CPU tiles", "GpuSharedTile": "GPU tiles"}
# the engines, one colour each in every figure of the paper; blue and green belong to the rules
# (32-state and other many-state rules blue, Life-like rules green), as the headline figure's
# first-design panels colour them
COLOUR = {"recursion": dd.PURPLE, "CPU tiles": dd.ORANGE, "events": dd.SKY, "GPU tiles": VERMILION}
dd.entities({**COLOUR, "Hutton32": BLUE, "Hutton32b": BLUE, "JvN29": BLUE, "Nobili32": BLUE, "Life": GREEN, "Golly": INK})


def rule_colour(rule):
    """A rule's colour: green for Life-like rules, blue for rules of many states."""
    return GREEN if rule == "Life" or re.fullmatch(r"B[0-8]*/S[0-8]*[VH]?", rule) else BLUE
EXPLAIN = {
    "recursion": "the HashLife recursion: memoized squares of the quadtree",
    "CPU tiles": "plain cells on the CPU: 64×64 tiles, only strips that changed are stepped",
    "events": "plain cells on the CPU for a rule without a gate network: only cells whose neighbourhood changed",
    "GPU tiles": "plain cells on the GPU: active tiles, 16 generations per dispatch",
}


def _read(path):
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if r]
    return [dict(zip(rows[0], r)) for r in rows[1:]]


# the logs of cases timed again, by the log whose rows they replace (same pattern, run and rule, and
# the same time of Golly's, which was not taken again)
RETIMED = {
    "ghl-vs-golly-suite.tsv": "ghl-nobili32-vs-golly-suite.tsv",
    "ghl-gpu-vs-golly-suite.tsv": "ghl-gpu-nobili32-vs-golly-suite.tsv",
    "ghl-vs-golly-collection.tsv": "ghl-nobili32-vs-golly-collection.tsv",
}
LOGS_RETIMED = os.path.join(HERE, "..", "logs", "2026-11-30")


def tsv(name):
    rows = _read(os.path.join(LOGS, name))
    if name not in RETIMED:
        return rows
    key = lambda r: (r["pattern"], r["generations"], r["rule"])  # noqa: E731
    new = {key(r): r for r in _read(os.path.join(LOGS_RETIMED, RETIMED[name]))}
    assert new, RETIMED[name]
    out = []
    for r in rows:
        n = new.pop(key(r), None)
        if n is not None:
            assert list(n) == list(r), f"{RETIMED[name]}: the columns of {name}"
            assert n["golly_s"] == r["golly_s"], f"{key(r)}: Golly's time is the one of {name}"
            r = n
        out.append(r)
    assert not new, f"{RETIMED[name]}: rows that {name} does not hold: {list(new)}"
    return out


def life_like(rule):
    return re.fullmatch(r"B[0-8]*/S[0-8]*[VH]?", rule) is not None


def duration(s):
    """A time as the paper prints it: 0.43 ms, 41.8 ms, 2.29 s."""
    if s < 0.01:
        return f"{s * 1e3:.2f} ms"
    if s < 1:
        return f"{s * 1e3:.1f} ms"
    return f"{s:.2f} s"


def ratio(v):
    """A ratio as the paper prints it: 0.97×, 3.5×, 14×, 2,042×."""
    return f"{v:,.0f}×" if v >= 100 else dd.times(v)


def stamp(svg, x, y, kind, colour, r=4.2):
    """The mark of a configuration: a ring for the CPU alone, a dot for the GPU in the race."""
    if kind == "cpu":
        svg.circle(x, y, r - 0.4, fill="#ffffff", stroke=colour, sw=1.7)
    else:
        svg.circle(x, y, r, fill=colour)


# ---- every case against Golly ---------------------------------------------------------------------

def suite_cases():
    cpu = {(r["pattern"], int(r["generations"]), r["rule"]): r for r in tsv("ghl-vs-golly-suite.tsv")}
    gpu = {(r["pattern"], int(r["generations"]), r["rule"]): r for r in tsv("ghl-gpu-vs-golly-suite.tsv")}
    assert cpu.keys() == gpu.keys(), "the two runs of the suite hold the same cases"
    cases = []
    for key, c in cpu.items():
        g = gpu[key]
        assert c["state"].split(",")[0] == "same" and g["state"] == "same", f"{key}: a final state differs from Golly's"
        golly = float(c["golly_s"])
        assert golly == float(g["golly_s"]), "both runs divide the same Golly time"
        cases.append(dict(pattern=key[0], gens=key[1], rule=key[2], golly=golly, config=c["golly_config"],
                          cpu=golly / float(c["ghl_auto_s"]), cpu_engine=ENGINES[c["engines"].split(" | ")[0].strip()],
                          gpu=golly / float(g["ghl_gpu_s"]), gpu_engine=ENGINES[g["engines"].strip()]))
    for r in tsv("ghl-jvn29-vs-golly.tsv"):
        if r["rule"] != "JvN29":
            continue                    # its Nobili32 rows repeat cases of the suite
        assert r["state"] == "same,same", f"{r['pattern']}: a final state differs from Golly's"
        golly = float(r["golly_s"])
        e = [ENGINES[x.strip()] for x in r["engines"].split(" | ")]
        cases.append(dict(pattern=r["pattern"], gens=int(r["generations"]), rule="JvN29", golly=golly, config=r["golly_config"],
                          cpu=golly / float(r["ghl_auto_s"]), cpu_engine=e[0], gpu=golly / float(r["ghl_gpu_s"]), gpu_engine=e[1]))
    return cases


def case_name(c):
    p = c["pattern"]
    if p.startswith("soup:"):
        _, side, seed = p.split(":")
        return f"soup {side}×{side}, seed {seed}"
    return f"`{os.path.basename(p)}`"


def fig_suite():
    cases = suite_cases()
    groups = [("32", "[[Hutton32]] and [[Hutton32b]]: 32 states, von Neumann neighbourhood"),
              ("life", "[[Life]] and other Life-like rules: 2 states, Moore neighbourhood"),
              ("jvn", "[[JvN29]] and [[Nobili32]]: 29 and 32 states, von Neumann neighbourhood")]

    def group_of(c):
        return "32" if c["rule"] in ("Hutton32", "Hutton32b") else "jvn" if c["rule"] in ("JvN29", "Nobili32") else "life"

    for c in cases:
        assert group_of(c) != "life" or life_like(c["rule"]), c
    dd.entities({c["rule"]: rule_colour(c["rule"]) for c in cases})
    order = {g: k for k, (g, _) in enumerate(groups)}
    cases.sort(key=lambda c: (order[group_of(c)], c["pattern"].startswith("soup:"), case_name(c).lower(), c["gens"], c["rule"]))
    n = len(cases)
    wins_cpu = sum(c["cpu"] > 1 for c in cases)
    wins_gpu = sum(c["gpu"] > 1 for c in cases)
    ten = sum(c["gpu"] >= 10 for c in cases)
    first = {e: sum(c["gpu_engine"] == e for c in cases) for e in COLOUR}
    med_cpu, med_gpu = statistics.median(c["cpu"] for c in cases), statistics.median(c["gpu"] for c in cases)
    lo_cpu = min(c["cpu"] for c in cases)
    # a pattern at several run lengths: the winner (GPU in the race) as the run grows
    lengths = {}
    for c in cases:
        lengths.setdefault((c["pattern"], c["rule"]), []).append((c["gens"], c["gpu_engine"]))
    several = {k: [e for _, e in sorted(v)] for k, v in lengths.items() if len(v) > 1}
    moved = [k for k, es in several.items() if es[0] != "recursion" and es[-1] == "recursion"]
    for es in several.values():
        if "recursion" in es:
            assert all(e == "recursion" for e in es[es.index("recursion"):]), "a longer run went back to plain cells"

    svg = Svg(1200, margin=24)
    x0 = svg.M
    y = 30
    svg.text(x0, y, f"GHL against [[Golly]] 5.1 at its best: faster on {wins_cpu} of {n} cases with the CPU alone, on {wins_gpu} of {n} with the GPU in the race",
             size=16, weight="bold")
    y += 21
    y = svg.para(x0, y, f"A case is a pattern, a rule and a run length. [[Golly]]'s time is its fastest configuration for the case: every algorithm it has for the rule, "
                 f"each at two steps (1,024 generations and the largest power of two that divides the run), on one core. GHL's is the time of `Universe::step`; "
                 f"its final state equals [[Golly]]'s in every case. The colour of a mark is the engine that finished first.", svg.CW, size=11.5) + 4
    # columns: pattern, rule, generations, Golly's time, then the chart
    size = 10.5
    w_name = max(dd.text_width(case_name(c), size) for c in cases) + 14
    w_rule = max(dd.text_width(f"[[{c['rule']}]]", size) for c in cases) + 14
    w_gens = max(dd.text_width(dd.thousands(c["gens"]), size) for c in cases) + 14
    w_golly = max(dd.text_width(duration(c["golly"]), size) for c in cases) + 16
    cx0 = x0 + w_name + w_rule + w_gens + w_golly + 8
    cx1 = svg.W - svg.M - 52
    P = dd.Log(0.5, 3000, cx0, cx1)
    row, head = 15.5, 21.0
    top = y + 48
    total = n * row + len(groups) * head
    one, tenx = P(1), P(10)
    svg.rect(cx0, top - 4, one - cx0, total + 8, fill="#f1f1f1")
    svg.rect(one, top - 4, cx1 - one, total + 8, fill="#edf3f8")
    dd.log_grid(svg, P, top - 4, top + total + 4, minor="#c4ccd2")
    svg.line(one, top - 4, one, top + total + 4, stroke=INK, sw=1.2, check=False)
    svg.line(tenx, top - 4, tenx, top + total + 4, stroke=INK, sw=0.9, dash="5 3", check=False)
    hy = top - 12
    svg.text(one - 6, hy - 15, "[[Golly]] faster", size=10.5, anchor="end", fill=GREY)
    svg.text(one + 6, hy - 15, "GHL faster", size=10.5, fill=GREY)
    svg.text(tenx + 6, hy - 15, "ten times as fast and more", size=10.5, fill=GREY)
    hx = x0
    for label, w, anchor in (("pattern", w_name, "start"), ("rule", w_rule, "start"), ("generations", w_gens, "end"), ("Golly", w_golly, "end")):
        tx = hx if anchor == "start" else hx + w - 14
        svg.text(tx, hy, label, size=10.5, fill=GREY, anchor=anchor)
        hx += w
    yy = top
    current = None
    for c in cases:
        g = group_of(c)
        if g != current:
            if current is not None:
                svg.line(x0, yy, cx1, yy, stroke=MID, sw=0.8, check=False)
            current = g
            svg.text(x0, yy + 14.5, dict(groups)[g], size=11, fill=GREY)
            yy += head
        cy = yy + row / 2 + 3.6
        tx = x0
        svg.text(tx, cy, case_name(c), size=size, max_width=w_name - 10)
        tx += w_name
        svg.text(tx, cy, f"[[{c['rule']}]]", size=size)
        tx += w_rule
        svg.text(tx + w_gens - 14, cy, dd.thousands(c["gens"]), size=size, anchor="end")
        tx += w_gens
        svg.text(tx + w_golly - 14, cy, duration(c["golly"]), size=size, anchor="end", fill=GREY)
        my = yy + row / 2
        xa, xb = P(c["cpu"]), P(c["gpu"])
        lo, hi = min(xa, xb), max(xa, xb)
        if hi - lo > 1:
            svg.line(lo, my, hi, my, stroke=MID, sw=1, check=False)
        stamp(svg, xa, my, "cpu", COLOUR[c["cpu_engine"]])
        stamp(svg, xb, my, "gpu", COLOUR[c["gpu_engine"]])
        # the values beside the marks: the larger to the right, the smaller to the left, unless they coincide
        big, small = (c["gpu"], c["cpu"]) if c["gpu"] >= c["cpu"] else (c["cpu"], c["gpu"])
        shade = lambda v: "#f1f1f1" if P(v) < one else "#edf3f8"  # noqa: E731
        svg.text(hi + 8, cy, ratio(big), size=10, halo=shade(big * 2))
        if hi - lo > 1 and ratio(small) != ratio(big):
            wl = dd.text_width(ratio(small), 10)
            assert lo - 8 - wl > cx0 + 2, "no room for a value left of its mark"
            svg.text(lo - 8, cy, ratio(small), size=10, anchor="end", halo=shade(small / 2) if lo - 8 - wl > one else "#f1f1f1")
        yy += row
    for e in P.decades():
        svg.text(P(10.0 ** e), top + total + 16, dd.pow10(e) + "×", size=10, anchor="middle", fill=GREY)
    svg.text((cx0 + cx1) / 2, top + total + 31, "[[Golly]]'s time / GHL's time (log scale)", size=10.5, anchor="middle", fill=GREY)
    # the key: what a mark and its colour say
    ky = top + total + 56
    kx = x0
    stamp(svg, kx + 5, ky - 4, "cpu", INK)
    kx += 14 + svg.text(kx + 14, ky, "the CPU alone: the recursion against the CPU's plain cells", size=10.5, fill=GREY) + 22
    stamp(svg, kx + 5, ky - 4, "gpu", INK)
    kx += 14 + svg.text(kx + 14, ky, "the GPU in the race as a third engine", size=10.5, fill=GREY) + 22
    ky += 19
    kx = x0
    svg.text(kx, ky, "finished first:", size=10.5, fill=GREY)
    kx += dd.text_width("finished first:", 10.5) + 12
    for e in ("recursion", "CPU tiles", "GPU tiles"):
        svg.circle(kx + 5, ky - 4, 4.2, fill=COLOUR[e])
        kx += 14 + svg.text(kx + 14, ky, f"[[{e}]], {EXPLAIN[e]}", size=10.5, fill=GREY, max_width=svg.W - svg.M - kx - 14) + 18
        if e == "CPU tiles":
            ky += 17
            kx = x0 + dd.text_width("finished first:", 10.5) + 12
    ky += 25
    ky = svg.para(x0, ky, f"With the GPU in the race, [[GPU tiles]] finished first in {first['GPU tiles']} cases, the [[recursion]] in {first['recursion']} and "
                  f"[[CPU tiles]] in {first['CPU tiles']}; the median ratio is {dd.times(med_gpu)} ({dd.times(med_cpu)} with the CPU alone, never below "
                  f"{dd.times(lo_cpu)}), and {ten} cases are ten times as fast or more. Of the {len(several)} patterns run at several lengths, "
                  f"{len(moved)} were won by plain cells in short runs and by the [[recursion]] in long ones; none went back to plain cells as the run grew.",
                  svg.CW, size=11.5)
    svg.save(os.path.join(OUT, "fig_suite.svg"), ky + 4, title="GHL against Golly 5.1 at its best on every case of the suite and on Golly's JvN29 patterns")
    return dict(n=n, wins_cpu=wins_cpu, wins_gpu=wins_gpu, ten=ten, med_cpu=med_cpu, med_gpu=med_gpu)


# ---- the patterns that come with Golly --------------------------------------------------------------

def both_empty(name):
    """A row whose state is '?' because the harness cannot fingerprint an empty file: accepted only
    where a log shows both programs ending empty (`die658-empty.txt`)."""
    path = os.path.join(LOGS, os.path.splitext(os.path.basename(name))[0] + "-empty.txt")
    if not os.path.exists(path):
        return False
    text = open(path, encoding="utf-8").read()
    return name in text and "population 0 bbox 0x0" in text and re.search(r"(?m)^x = 0, y = 0", text) is not None


def collection_rows():
    """The patterns of Golly's collection that both programs finished, each with its ratio and the
    engine that finished first."""
    return collection()[1]


def collection():
    rows = tsv("ghl-vs-golly-collection.tsv")
    done, neither, only_ghl, only_golly = [], [], [], []
    empty = []
    for r in rows:
        name = r["pattern"].replace("\\", "/").split("/Patterns/")[1]
        g = float(r["golly_s"]) if r["golly_s"] else None
        h = float(r["ghl_auto_s"]) if r["ghl_auto_s"] else None
        if g is None and h is None:
            neither.append(name)
        elif g is None:
            only_ghl.append(name)
        elif h is None:
            only_golly.append(name)
        else:
            if r["state"] == "?" and both_empty(name):
                empty.append(name)
            else:
                assert r["state"] == "same", f"{name}: a final state differs from Golly's"
            e = ENGINES[r["engines"].strip()]
            if e == "CPU tiles" and not (life_like(r["rule"]) or r["rule"] in ("Hutton32", "Hutton32b", "Nobili32", "JvN29")):
                e = "events"            # plain cells for a rule without a gate network
            done.append(dict(name=name, folder=name.split("/")[0], rule=r["rule"], golly=g, ghl=h, x=g / h, engine=e))
    return rows, done, neither, only_ghl, only_golly, empty


def fig_collection():
    rows, done, neither, only_ghl, only_golly, empty = collection()
    n = len(done)
    wins = sum(d["x"] > 1 for d in done)
    med = statistics.median(d["x"] for d in done)
    lost = [d for d in done if d["x"] <= 1]
    short = [d for d in lost if d["golly"] < 0.002]
    movers = [d for d in lost if d not in short and life_like(d["rule"])]
    rest = [d for d in lost if d not in short and d not in movers]
    folders = sorted({d["folder"] for d in done})

    svg = Svg(1200, margin=24)
    x0 = svg.M
    y = 30
    svg.text(x0, y, f"The {len(rows)} patterns that come with [[Golly]], {dd.thousands(65536)} generations each: GHL is faster on {wins} of the {n} both finished",
             size=16, weight="bold")
    y = svg.para(x0, y + 21, f"Every pattern of Golly's folders {', '.join(folders)} whose rule GHL reads, against [[Golly]] at its best (as in the suite). "
                 f"One dot per pattern: across, how long [[Golly]] took; up, how many times faster GHL was; the colour, the engine that finished first. "
                 f"GHL ran on the CPU alone, and every final state equals [[Golly]]'s ({len(empty)} of them empty in both, which the harness cannot fingerprint).",
                 svg.CW, size=11.5) + 6
    pl, pr = x0 + 62, svg.W - svg.M - 300
    pt, pb = y + 10, y + 430
    X = dd.Log(1e-4, 100, pl, pr)
    Y = dd.Log(0.25, 400, pb, pt)
    svg.rect(pl, pt, pr - pl, Y(1) - pt, fill="#edf3f8", picture=True)
    svg.rect(pl, Y(1), pr - pl, pb - Y(1), fill="#f1f1f1", picture=True)
    dd.log_grid(svg, X, pt, pb, minor="#c4ccd2")
    dd.log_grid(svg, Y, pl, pr, vertical=False, minor="#c4ccd2")
    svg.line(pl, Y(1), pr, Y(1), stroke=INK, sw=1.2, check=False)
    svg.line(X(0.002), pt, X(0.002), pb, stroke=INK, sw=0.9, dash="5 3", check=False)
    for d in sorted(done, key=lambda d: d["engine"] == "recursion"):
        svg.circle(X(d["golly"]), Y(d["x"]), 3.1, fill=COLOUR[d["engine"]], stroke="#ffffff", sw=0.5)
    for e in X.decades():
        label = {-4: "0.1 ms", -3: "1 ms", -2: "10 ms", -1: "0.1 s", 0: "1 s", 1: "10 s", 2: "100 s"}[e]
        svg.text(X(10.0 ** e), pb + 15, label, size=10, anchor="middle", fill=GREY)
    svg.text((pl + pr) / 2, pb + 32, "[[Golly]]'s time at its best", size=10.5, anchor="middle", fill=GREY)
    for e in Y.decades():
        svg.text(pl - 7, Y(10.0 ** e) + 3.5, dd.pow10(e) + "×", size=10, anchor="end", fill=GREY)
    svg.text(pl - 46, (pt + pb) / 2, "Golly's time / GHL's", size=10.5, anchor="middle", fill=GREY, rotate=-90)
    svg.text(X(0.002) + 5, pt + 13, "2 ms", size=10, fill=GREY, halo="#edf3f8")
    svg.text(pr - 6, Y(1) - 6, "GHL faster", size=10.5, anchor="end", fill=GREY, halo="#edf3f8")
    svg.text(pr - 6, Y(1) + 14, "[[Golly]] faster", size=10.5, anchor="end", fill=GREY, halo="#f1f1f1")
    # beside the plot: the key and the losses
    kx, ky = pr + 26, pt + 8
    kw = svg.W - svg.M - kx
    svg.text(kx, ky, "finished first", size=11, weight="bold")
    ky += 18
    for e in ("recursion", "CPU tiles", "events"):
        cnt = sum(d["engine"] == e for d in done)
        svg.circle(kx + 5, ky - 4, 3.6, fill=COLOUR[e])
        ky = svg.para(kx + 15, ky, f"[[{e}]] ({cnt}): {EXPLAIN[e]}", kw - 15, size=10.5) + 4
    ky += 10
    svg.text(kx, ky, f"the {len(lost)} it lost", size=11, weight="bold")
    ky += 17
    ky = svg.para(kx, ky, f"{len(short)} runs that take [[Golly]] under 2 ms, where the fixed cost of a run (the census, loading the tiles, a second thread) decides.", kw, size=10.5) + 3
    ky = svg.para(kx, ky, f"{len(movers)} small objects that move or turn under Life-like rules ({', '.join('`' + os.path.basename(d['name']) + '`' for d in movers)}): "
                  f"the tiles step 64×64 cells where [[Golly]]'s QuickLife follows the object more closely.", kw, size=10.5) + 3
    ky = svg.para(kx, ky, f"{len(rest)} at parity: {', '.join('`' + os.path.basename(d['name']) + '`' + ' ' + dd.times(d['x']) for d in rest)}.", kw, size=10.5) + 6
    ky = svg.para(kx, ky, f"Not compared: {len(neither)} that neither finished within its limit, {len(only_ghl)} that only GHL finished.", kw, size=10.5)
    bottom = max(pb + 44, ky + 4)
    bottom = svg.para(x0, bottom + 6, f"The median ratio over all {n} is {dd.times(med)}.", svg.CW, size=11.5)
    svg.save(os.path.join(OUT, "fig_collection.svg"), bottom + 2, title="GHL against Golly 5.1 at its best on the patterns that come with Golly")
    return dict(n=n, wins=wins, med=med, lost=len(lost), short=len(short), movers=len(movers), rest=len(rest), neither=len(neither), only_ghl=len(only_ghl), only_golly=len(only_golly))


# ---- what the GPU costs -------------------------------------------------------------------------------

def gpubench():
    lat, series, rule = None, {}, None
    with open(os.path.join(LOGS, "ghl-gpubench.txt"), encoding="utf-8") as f:
        for line in f:
            m = re.match(r"latency: chained dispatch ([0-9.]+) us, pass ([0-9.]+) us, submit ([0-9.]+) us, dispatch with read-back ([0-9.]+) us", line)
            if m:
                lat = dict(zip(("dispatch", "pass", "submit", "readback"), map(float, m.groups())))
            m = re.match(r"(\S+): shared tile \((\d+), (\d+), (\d+)\)", line)
            if m:
                rule = m.group(1)
                series[rule] = dict(tile=tuple(map(int, m.group(2, 3, 4))), plain=[], tiles=[])
            m = re.match(r"\s+(\d+)\^2 (plain|shared)\s+([0-9.]+) us/generation\s+([0-9.e+]+) cell-updates/s", line)
            if m:
                series[rule]["plain" if m.group(2) == "plain" else "tiles"].append((int(m.group(1)), float(m.group(3)), float(m.group(4))))
    assert lat and set(series) == {"B3/S23", "Hutton32"}
    return lat, series


def fig_gpu():
    lat, series = gpubench()
    svg = Svg(1200, margin=24)
    x0 = svg.M
    y = 30
    t = series["Hutton32"]["tile"]
    svg.text(x0, y, f"On the GPU a small universe is bound by latency: a dispatch costs {lat['dispatch']:.1f} µs, so sixteen generations per dispatch pay",
             size=16, weight="bold")
    y = svg.para(x0, y + 21, f"Random soups of growing side, stepped on the GPU alone (`examples/gpubench.rs`, RTX 5060 Ti, Vulkan). The **plain kernel** advances the whole grid "
                 f"one generation per dispatch; the **active tiles** advance tiles of {32 * t[0]}×{t[1]} cells {t[2]} generations per dispatch in the GPU's workgroup memory. "
                 f"Measured the same day: a dispatch chained after another in one compute pass {lat['dispatch']:.2f} µs, a compute pass {lat['pass']:.2f} µs, "
                 f"a submit {lat['submit']:.1f} µs, a dispatch with a read-back {lat['readback']:.0f} µs.", svg.CW, size=11.5) + 8
    panels = [("B3/S23", "[[Life]] (B3/S23): one bit-plane, an adder tree of the neighbours"), ("Hutton32", "[[Hutton32]]: five bit-planes, a network of 344 gates")]
    w = (svg.CW - 40) / 2
    bottom = y
    for k, (rule, heading) in enumerate(panels):
        px = x0 + k * (w + 40)
        svg.text(px, y + 12, heading, size=11.5)
        pl, pr = px + 52, px + w - 8
        pt, pb = y + 26, y + 316
        sides = [s for s, _, _ in series[rule]["plain"]]
        X = dd.Log(40, 12000, pl, pr)
        Y = dd.Log(0.3, 400, pb, pt)
        svg.rect(pl, pt, pr - pl, pb - pt, fill="#f6f6f6")
        dd.log_grid(svg, X, pt, pb, minor="#c9c9c9")
        dd.log_grid(svg, Y, pl, pr, vertical=False, minor="#c9c9c9")
        svg.line(pl, Y(lat["dispatch"]), pr, Y(lat["dispatch"]), stroke=INK, sw=0.9, dash="5 3", check=False)
        svg.text(pr - 6, Y(lat["dispatch"]) + 14, f"one chained dispatch: {lat['dispatch']:.2f} µs", size=10, anchor="end", fill=GREY, halo="#f6f6f6")
        for key, colour in (("plain", MID), ("tiles", VERMILION)):
            pts = [(s, us) for s, us, _ in series[rule][key]]
            dd.curve(svg, pts, X, Y, colour=colour, sw=1.8)
            for s, us in pts:
                svg.circle(X(s), Y(us), 3.2, fill=colour)
        # the names at the curves' left ends: the plain kernel's above its curve (clear of it along the
        # whole label), the tiles' below theirs
        s0 = sides[0]
        label = "plain kernel: one generation per dispatch"
        lx0, lx1 = X(s0) + 8, X(s0) + 8 + dd.text_width(label, 10.5)
        pts = [(X(s), Y(us)) for s, us, _ in series[rule]["plain"]]
        top_y = min(ya + (yb - ya) * (min(max(x, xa), xb) - xa) / (xb - xa) for (xa, ya), (xb, yb) in zip(pts, pts[1:]) for x in (lx0, lx1, xa, xb)
                    if xb >= lx0 and xa <= lx1)
        svg.text(lx0, top_y - 7, label, size=10.5, fill=MID, halo="#f6f6f6")
        svg.text(X(s0) + 8, Y(series[rule]["tiles"][0][1]) + 17, f"active tiles: {t[2]} generations per dispatch", size=10.5, fill=VERMILION, halo="#f6f6f6")
        # the rates at the largest grid, under the heading
        rates = {key: series[rule][key][-1] for key in ("plain", "tiles")}
        side = rates["plain"][0]
        assert rates["tiles"][0] == side
        svg.text(pl, pb + 47, f"at {dd.thousands(side)}^{{2}} cells: plain kernel {dd.sci(rates['plain'][2])}, active tiles {dd.sci(rates['tiles'][2])} cell-updates/s",
                 size=10.5, fill=GREY)
        for s in sides:
            svg.text(X(s), pb + 15, f"{dd.thousands(s)}^{{2}}", size=10, anchor="middle", fill=GREY)
        svg.text((pl + pr) / 2, pb + 31, "cells in the grid", size=10.5, anchor="middle", fill=GREY)
        for e in Y.decades():
            svg.text(pl - 7, Y(10.0 ** e) + 3.5, {0: "1 µs", 1: "10 µs", 2: "100 µs"}.get(e, dd.pow10(e)), size=10, anchor="end", fill=GREY)
        svg.text(pl - 42, (pt + pb) / 2, "time per generation", size=10.5, anchor="middle", fill=GREY, rotate=-90)
        bottom = max(bottom, pb + 60)
    best = {r: min(us for _, us, _ in series[r]["tiles"]) for r in series}
    flat = max(us for s, us, _ in series["B3/S23"]["plain"] + series["Hutton32"]["plain"] if s <= 256)
    same = f"{best['B3/S23']:.2f} µs for both rules" if f"{best['B3/S23']:.2f}" == f"{best['Hutton32']:.2f}" else \
        f"{best['B3/S23']:.2f} µs ([[Life]]) and {best['Hutton32']:.2f} µs ([[Hutton32]])"
    wide = series["B3/S23"]["plain"][-1][1] < series["B3/S23"]["tiles"][-1][1]
    bottom = svg.para(x0, bottom + 4, f"Up to 256^{{2}} cells the plain kernel costs one dispatch per generation (at most {flat:.2f} µs), whatever the grid holds; "
                      f"the active tiles bring a generation down to {same}."
                      + (f" On the largest grid the plain kernel is the faster for [[Life]]: a tile of {32 * t[0]}×{t[1]} cells also loads and steps "
                         f"a halo of two words in every {t[0] + 2} and {2 * t[2]} rows in every {t[1] + 2 * t[2]}." if wide else ""), svg.CW, size=11.5)
    svg.save(os.path.join(OUT, "fig_gpu.svg"), bottom + 2, title="What the GPU costs: latencies and time per generation by grid side")
    return dict(lat=lat, best=best)


if __name__ == "__main__":
    print(fig_suite())
    print(fig_collection())
    print(fig_gpu())
