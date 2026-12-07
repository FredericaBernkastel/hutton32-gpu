"""The paper's figures of results, drawn from the measurement logs; no number is typed in.

    fig_suite.svg        cases of every kind of rule against Golly 5.1 at its best, with the CPU alone
                         and with the GPU in the race: the suite's cases of von Neumann's family and of
                         Life, and from bench-xl the case that took Golly longest under each of the
                         other rules that took it longest
    fig_bench_xl.svg     bench-xl, 512 cases from every pattern known here, on two plots: how many
                         times faster GHL was, by Golly's time, and GHL's cell-updates a second, by
                         GHL's time; a ring for the CPU alone and a dot for the GPU in the race, joined
                         where they differ
    fig_gpu.svg          what the GPU costs: latencies, and time per generation by grid side

    python research/tools/fig_results.py          (writes research/figures/)

Sources: in research/logs/2026-12-07/retime (the networks and default forms of Table I, timed by
retime.ps1 there), ghl-vs-golly-suite.tsv (the suite, tests/fixtures/vs_golly.py --ghl auto,gpu) and
bench-xl.tsv (bench-xl, its two halves bench-xl-1.tsv and bench-xl-2.tsv in the suite's order, GHL cut
off after 30 s as research/tools/bench_xl.sh does; cases whose final state is too large to fingerprint
are timed again by vs_golly.py without it); in research/logs/2026-12-01, ghl-gpubench.txt
(ghl/examples/gpubench.rs). research/logs/2026-12-06/circuits-vs-lut.tsv gives each rule's form on the
CPU, which decides whether its plain cells on the CPU are tiles or events. die658-empty.txt (research/logs/2026-11-29) shows the one
pattern both programs end empty, which the harness cannot fingerprint. bench-xl-cells.tsv
(research/logs/2026-12-02, research/tools/bench_xl_cells.py) holds the box of every pattern of bench-xl
as it is loaded: a case's cell-updates are that box's cells times the generations run.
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
    "events": "plain cells on the CPU for a rule it evaluates by lookups: only cells whose neighbourhood changed",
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


# ---- the cases of the suite and of bench-xl ------------------------------------------------------------

LOGS_NOW = os.path.join(HERE, "..", "logs", "2026-12-01")
LOGS_TIMED = os.path.join(HERE, "..", "logs", "2026-12-07", "retime")
SUITE = os.path.join(LOGS_TIMED, "ghl-vs-golly-suite.tsv")
BENCH = os.path.join(LOGS_TIMED, "bench-xl.tsv")
# vs_golly.py itself times again, without the final state's fingerprint, the cases whose state is too
# large to visit (colonies of loops of 10^9 cells and more after 2^20 generations): no overlay
BENCH_NOSTATE = None
# each rule's form on the CPU (E4): plain cells on the CPU are tiles where it is a network
FORMS = os.path.join(HERE, "..", "logs", "2026-12-06", "circuits-vs-lut.tsv")


def cpu_network(rule):
    """Whether the CPU evaluates the rule by a network (a compiled circuit or the adder tree), so that
    its plain cells are tiles rather than events."""
    if not hasattr(cpu_network, "forms"):
        with open(FORMS, encoding="utf-8") as f:
            lines = [l for l in f if not l.startswith("#")]
        cpu_network.forms = {r["rule"]: r["cpu"] for r in csv.DictReader(lines, delimiter="\t")}
    return cpu_network.forms.get(rule) in ("network", "adder")
# the box of every pattern of bench-xl as it is loaded (bench_xl_cells.py)
BENCH_CELLS = os.path.join(HERE, "..", "logs", "2026-12-02", "bench-xl-cells.tsv")
GOLLY_DIR = os.path.dirname(os.environ.get("BGOLLY") or r"C:\Program Files\golly-5.1-win-64bit\bgolly.exe")
# the shape of a mark: the kind of rule
SHAPES = {"life-like": "circle", "von Neumann": "square", "table": "triangle", "tree": "diamond"}
KIND_TEXT = {"life-like": "Life-like rules: an adder tree, or on the GPU a compiled network for three", "von Neumann": "von Neumann's family: an embedded circuit, compiled",
             "table": "other rule tables: an embedded network on each platform where it outran lookups (Table I)", "tree": "rule trees: no network, cell by cell"}


def kind_of(rule):
    import bench_xl_suite as bx
    k = bx.family(rule, bx.rule_dirs(GOLLY_DIR))
    assert k, rule
    return k


def engine_of(raw, kind, rule):
    """The engine that finished first, by the harness's name: plain cells on the CPU are the tiles
    where the CPU runs a network for the rule (Life-like rules, von Neumann's family, and the tables
    whose default form on the CPU is their network), events elsewhere."""
    e = ENGINES[raw.replace("(no state)", "").strip()]
    if e == "CPU tiles" and kind not in ("life-like", "von Neumann") and not cpu_network(rule):
        e = "events"
    return e


def mark(svg, x, y, shape, colour, r=3.1, hollow=False):
    fill, stroke, sw = ("#ffffff", colour, 1.3) if hollow else (colour, "#ffffff", 0.5)
    if shape == "circle":
        svg.circle(x, y, r, fill=fill, stroke=stroke, sw=sw)
    elif shape == "square":
        q = r * 0.9
        svg.rect(x - q, y - q, 2 * q, 2 * q, fill=fill, stroke=stroke, sw=sw)
    elif shape == "triangle":
        h = r * 1.3
        svg.path(f"M{x:.1f},{y - h:.1f}L{x + h:.1f},{y + 0.75 * h:.1f}L{x - h:.1f},{y + 0.75 * h:.1f}Z", fill=fill, stroke=stroke, sw=sw)
    else:
        h = r * 1.35
        svg.path(f"M{x:.1f},{y - h:.1f}L{x + h:.1f},{y:.1f}L{x:.1f},{y + h:.1f}L{x - h:.1f},{y:.1f}Z", fill=fill, stroke=stroke, sw=sw)


def cases_of(path, overlay=None):
    """Every row of a vs_golly.py log with both configurations: per configuration (cpu, gpu) GHL's
    time, the ratio and the first finisher, or None where GHL or Golly did not finish."""
    rows = _read(path)
    if overlay:
        key = lambda r: (r["pattern"], r["generations"])  # noqa: E731
        new = {key(r): r for r in _read(overlay)}
        rows = [new.pop(key(r), r) for r in rows]
        assert not new, f"{overlay}: rows the log does not hold"
    out = []
    for r in rows:
        kind = kind_of(r["rule"])
        g = float(r["golly_s"]) if r["golly_s"] else None
        states, engines = r["state"].split(","), r["engines"].split(" | ")
        c = dict(pattern=r["pattern"], gens=int(r["generations"]), rule=r["rule"], kind=kind, golly=g, config=r["golly_config"])
        for key_, col, st, eng in (("cpu", "ghl_auto_s", states[0], engines[0]), ("gpu", "ghl_gpu_s", states[1], engines[1])):
            t = float(r[col]) if r[col] else None
            if t is None or g is None:
                c[key_] = None
                continue
            nostate = "(no state)" in eng
            if st != "same":
                assert st == "?" and (nostate or both_empty(r["pattern"])), f"{r['pattern']}: a final state differs from Golly's ({st})"
            c[key_] = dict(t=t, x=g / t, engine=engine_of(eng, kind, r["rule"]), compared=not nostate)
        c["only_ghl"] = g is None and any(r[col] for col in ("ghl_auto_s", "ghl_gpu_s"))
        out.append(c)
    return out


def both_empty(pattern):
    """A state '?' because the harness cannot fingerprint an empty file: accepted only where a log
    shows both programs ending empty (`die658-empty.txt`)."""
    name = pattern.replace("\\", "/").split("/Patterns/")[-1]
    path = os.path.join(LOGS, os.path.splitext(os.path.basename(name))[0] + "-empty.txt")
    if not os.path.exists(path):
        return False
    text = open(path, encoding="utf-8").read()
    return name in text and "population 0 bbox 0x0" in text and re.search(r"(?m)^x = 0, y = 0", text) is not None


def suite_cases_2026_11_29():
    """The suite as timed on 2026-11-29 (the CPU alone, the GPU in the race, the JvN29 cases), with the
    circuits of that day: the logs behind the headline figure's panel 5 (`fig_overview.against_now`)."""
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


def suite_cases():
    """The suite, timed on 2026-12-01 with the circuits of Table I: one row per case."""
    return cases_of(SUITE)


def bench_cases():
    return cases_of(BENCH, BENCH_NOSTATE)


def case_name(c):
    p = c["pattern"]
    if p.startswith("soup:"):
        _, side, seed = p.split(":")
        return f"soup {side}×{side}, seed {seed}"
    return f"`{os.path.basename(p.replace(chr(92), '/'))}`"

# ---- Fig. 7: cases of every kind of rule --------------------------------------------------------------

# the suite's cases shown, per group: (pattern, generations[, rule]); the other groups are chosen from
# bench-xl by rule (below)
SHOWCASE = {
    "32": [("misc/squares.rle", 65536), ("replicators/Hutton-replicator.rle", 65536), ("32x32 movie/32x32 movie.mc", 65536),
           ("advanced counter v2.rle", 16384), ("advanced counter v2.rle", 16777216), ("misc/chaotic.rle", 16384), ("misc/chaotic.rle", 16777216),
           ("misc/extra/lotr1.ANSI-1M.rle", 2112), ("misc/Segmented ROM (256k).mc", 16777216), ("misc/weird designs/cpu.mc", 16777216)],
    "jvn": [("Self-Rep/JvN/small-JvN-self-replicator.rle", 65536), ("Self-Rep/JvN/partial-constructor.mc", 262144), ("Self-Rep/JvN/JvN-loop-replicator.rle", 65536),
            ("Self-Rep/JvN/codon4-auto-retract.rle", 65536), ("Self-Rep/JvN/codon4-auto-retract.rle", 4311744512), ("Self-Rep/JvN/sphinx.mc", 16777216)],
    "life": [("soup:2048:1", 4096, "B3/S23"), ("soup:512:2", 4096, "B03/S23"), ("life/metapixel-galaxy.mc", 16777216, "B3/S23"),
             ("life/Unit-Life-Cell-512x512.rle", 16777216, "B3/S23"), ("life/catacryst.mc", 1048576, "B3/S23"), ("life/mosquito5.mc", 1048576, "B3/S23")],
}
LOOPS = {"Langtons-Loops", "Byl-Loop", "Chou-Reggia-1", "Chou-Reggia-2", "Evoloop", "Evoloop-finite", "SDSR-Loop", "Perrier", "Tempesti",
         "Codd", "Codd2", "Devore", "Banks-I", "Banks-II", "Banks-III", "Banks-IV"}
# per group of bench-xl: how many rules, one case each (the case that took Golly longest)
FROM_BENCH = {"life": 4, "loops": 12, "tables": 12, "trees": 6}
GROUPS = [("32", "[[Hutton32]] and [[Hutton32b]]: 32 states, von Neumann neighbourhood (the suite)"),
          ("jvn", "[[JvN29]] and [[Nobili32]]: 29 and 32 states, von Neumann neighbourhood (the suite)"),
          ("life", "[[Life]] and other Life-like rules: 2 states, Moore neighbourhood (the suite, then bench-xl)"),
          ("loops", "Self-replicating loops and constructors: rule tables, most with an embedded network (bench-xl)"),
          ("tables", "Other rule tables: wires, particles, lattice gases, worms (bench-xl)"),
          ("trees", "Rule trees, without a network: turmites, ants, emulated block rules (bench-xl)")]


def group_of(c):
    if c["rule"] in ("Hutton32", "Hutton32b"):
        return "32"
    if c["rule"] in ("JvN29", "Nobili32"):
        return "jvn"
    if c["kind"] == "life-like":
        return "life"
    if c["kind"] == "tree":
        return "trees"
    return "loops" if c["rule"] in LOOPS else "tables"


def rule_label(rule):
    """A rule's name as the chart prints it: a long turmite's name cut, its start kept."""
    return rule if len(rule) <= 20 else rule[:17] + "…"


def fig7_cases():
    suite = {(c["pattern"], c["gens"], c["rule"]): c for c in suite_cases()}
    shown = []
    for g, keys in SHOWCASE.items():
        for k in keys:
            hits = [c for (p, n, r), c in suite.items() if p == k[0] and n == k[1] and (len(k) < 3 or r == k[2])]
            assert len(hits) == 1, k
            assert hits[0]["cpu"] and hits[0]["gpu"], k
            shown.append(hits[0])
    best = {}
    for c in bench_cases():
        if not (c["cpu"] and c["gpu"] and c["cpu"]["compared"] and c["gpu"]["compared"]):
            continue
        g = group_of(c)
        if g not in FROM_BENCH or (g == "life" and c["rule"] in ("B3/S23",)):
            continue
        if c["rule"] not in best or c["golly"] > best[c["rule"]]["golly"]:
            best[c["rule"]] = c
    for g, n in FROM_BENCH.items():
        picks = sorted((c for c in best.values() if group_of(c) == g), key=lambda c: -c["golly"])[:n]
        assert len(picks) == n, (g, len(picks))
        shown += picks
    return shown


def fig_suite():
    cases = fig7_cases()
    dd.entities({rule_label(c["rule"]): rule_colour(c["rule"]) for c in cases})
    order = {g: k for k, (g, _) in enumerate(GROUPS)}
    showcase_rank = {(k[0], k[1]): i for g in SHOWCASE for i, k in enumerate(SHOWCASE[g])}
    cases.sort(key=lambda c: (order[group_of(c)], showcase_rank.get((c["pattern"], c["gens"]), 99), -c["golly"]))
    n = len(cases)
    wins_cpu = sum(c["cpu"]["x"] > 1 for c in cases)
    wins_gpu = sum(c["gpu"]["x"] > 1 for c in cases)
    ten = sum(c["gpu"]["x"] >= 10 for c in cases)
    first = {e: sum(c["gpu"]["engine"] == e for c in cases) for e in COLOUR}
    med_cpu, med_gpu = statistics.median(c["cpu"]["x"] for c in cases), statistics.median(c["gpu"]["x"] for c in cases)
    rules = len({c["rule"] for c in cases})

    svg = Svg(1200, margin=24)
    x0 = svg.M
    y = 30
    svg.text(x0, y, f"GHL against [[Golly]] 5.1 at its best on {n} cases under {rules} rules: faster on {wins_cpu} with the CPU alone, on {wins_gpu} with the GPU in the race",
             size=16, weight="bold")
    y += 21
    y = svg.para(x0, y, f"A case is a pattern, a rule and a run length: the suite's cases of von Neumann's family and of Life, then cases of bench-xl, one per rule: under each rule "
                 f"the case that took [[Golly]] longest, for the rules where that took longest. [[Golly]]'s time is its fastest configuration for the case: every algorithm "
                 f"it has for the rule, each at two steps (1,024 generations and the largest power of two that divides the run), on one core. GHL's is the time of "
                 f"`Universe::step`; its final state equals [[Golly]]'s in every case. The colour of a mark is the engine that finished first.", svg.CW, size=11.5) + 4
    size = 10.5
    w_name = min(max(dd.text_width(case_name(c), size) for c in cases) + 14, 300)
    w_rule = max(dd.text_width(f"[[{rule_label(c['rule'])}]]", size) for c in cases) + 14
    w_gens = max(dd.text_width(dd.thousands(c["gens"]), size) for c in cases) + 14
    w_golly = max(dd.text_width(duration(c["golly"]), size) for c in cases) + 16
    cx0 = x0 + w_name + w_rule + w_gens + w_golly + 8
    cx1 = svg.W - svg.M - 52
    vals = [c[k]["x"] for c in cases for k in ("cpu", "gpu")]
    lo = 0.5 if min(vals) >= 0.75 else 10.0 ** math.floor(math.log10(min(vals) / 1.5))
    hi = 10.0 ** math.ceil(math.log10(max(vals) * 1.5))
    P = dd.Log(lo, hi, cx0, cx1)
    row, head = 15.5, 21.0
    top = y + 48
    total = n * row + len(GROUPS) * head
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
            svg.text(x0, yy + 14.5, dict(GROUPS)[g], size=11, fill=GREY)
            yy += head
        cy = yy + row / 2 + 3.6
        tx = x0
        svg.text(tx, cy, case_name(c), size=size, max_width=w_name - 10)
        tx += w_name
        svg.text(tx, cy, f"[[{rule_label(c['rule'])}]]", size=size)
        tx += w_rule
        svg.text(tx + w_gens - 14, cy, dd.thousands(c["gens"]), size=size, anchor="end")
        tx += w_gens
        svg.text(tx + w_golly - 14, cy, duration(c["golly"]), size=size, anchor="end", fill=GREY)
        my = yy + row / 2
        xa, xb = P(c["cpu"]["x"]), P(c["gpu"]["x"])
        lo_, hi_ = min(xa, xb), max(xa, xb)
        if hi_ - lo_ > 1:
            svg.line(lo_, my, hi_, my, stroke=MID, sw=1, check=False)
        stamp(svg, xa, my, "cpu", COLOUR[c["cpu"]["engine"]])
        stamp(svg, xb, my, "gpu", COLOUR[c["gpu"]["engine"]])
        big, small = (c["gpu"]["x"], c["cpu"]["x"]) if c["gpu"]["x"] >= c["cpu"]["x"] else (c["cpu"]["x"], c["gpu"]["x"])
        shade = lambda v: "#f1f1f1" if P(v) < one else "#edf3f8"  # noqa: E731
        svg.text(hi_ + 8, cy, ratio(big), size=10, halo=shade(big * 2))
        if hi_ - lo_ > 1 and ratio(small) != ratio(big):
            wl = dd.text_width(ratio(small), 10)
            assert lo_ - 8 - wl > cx0 + 2, "no room for a value left of its mark"
            svg.text(lo_ - 8, cy, ratio(small), size=10, anchor="end", halo=shade(small / 2) if lo_ - 8 - wl > one else "#f1f1f1")
        yy += row
    for e in P.decades():
        svg.text(P(10.0 ** e), top + total + 16, dd.pow10(e) + "×", size=10, anchor="middle", fill=GREY)
    svg.text((cx0 + cx1) / 2, top + total + 31, "[[Golly]]'s time / GHL's time (log scale)", size=10.5, anchor="middle", fill=GREY)
    ky = top + total + 56
    kx = x0
    stamp(svg, kx + 5, ky - 4, "cpu", INK)
    kx += 14 + svg.text(kx + 14, ky, "the CPU alone: the recursion against the CPU's plain cells", size=10.5, fill=GREY) + 22
    stamp(svg, kx + 5, ky - 4, "gpu", INK)
    kx += 14 + svg.text(kx + 14, ky, "the GPU in the race as a third engine", size=10.5, fill=GREY) + 22
    ky += 19
    kx = x0
    svg.text(kx, ky, "finished first:", size=10.5, fill=GREY)
    kx0 = kx + dd.text_width("finished first:", 10.5) + 12
    kx = kx0
    for e in ("recursion", "CPU tiles", "events", "GPU tiles"):
        w = 14 + dd.text_width(f"{e}, {EXPLAIN[e]}", 10.5) + 18
        if kx + w > svg.W - svg.M:
            ky += 17
            kx = kx0
        svg.circle(kx + 5, ky - 4, 4.2, fill=COLOUR[e])
        kx += 14 + svg.text(kx + 14, ky, f"[[{e}]], {EXPLAIN[e]}", size=10.5, fill=GREY) + 18
    ky += 25
    ky = svg.para(x0, ky, f"With the GPU in the race, [[GPU tiles]] finished first in {first['GPU tiles']} of these cases, the [[recursion]] in {first['recursion']}, "
                  f"[[CPU tiles]] in {first['CPU tiles']} and [[events]] in {first['events']}; the median ratio is {dd.times(med_gpu)} ({dd.times(med_cpu)} with the CPU alone), "
                  f"and {ten} cases are ten times as fast or more.", svg.CW, size=11.5)
    svg.save(os.path.join(OUT, "fig_suite.svg"), ky + 4, title="GHL against Golly 5.1 at its best on cases of every kind of rule")
    return dict(n=n, rules=rules, wins_cpu=wins_cpu, wins_gpu=wins_gpu, ten=ten, med_cpu=med_cpu, med_gpu=med_gpu, first=first)


def suite_summary():
    """The numbers of the whole suite, for the text."""
    cs = suite_cases()
    assert all(c["cpu"] and c["gpu"] for c in cs)
    x = {k: [c[k]["x"] for c in cs] for k in ("cpu", "gpu")}
    return dict(n=len(cs), wins_cpu=sum(v > 1 for v in x["cpu"]), wins_gpu=sum(v > 1 for v in x["gpu"]), med_cpu=statistics.median(x["cpu"]),
                med_gpu=statistics.median(x["gpu"]), lo_cpu=min(x["cpu"]), ten=sum(v >= 10 for v in x["gpu"]),
                first_cpu={e: sum(c["cpu"]["engine"] == e for c in cs) for e in COLOUR}, first_gpu={e: sum(c["gpu"]["engine"] == e for c in cs) for e in COLOUR})


# ---- Fig. 8: bench-xl ---------------------------------------------------------------------------------

def fig_bench_xl(right_x="ghl", out=None):
    """`right_x`: what the right plot has across, GHL's own time ("ghl", the paper's figure, where a
    case's two marks lie apart: its two runs took different times) or Golly's ("golly"). `out`: the
    file, for a variant that is not the paper's."""
    rows = bench_cases()
    n = len(rows)
    pats = len({r["pattern"] for r in rows})
    rules = len({r["rule"] for r in rows})
    lens = sorted({r["gens"] for r in rows})
    both = {k: [r for r in rows if r[k] is not None] for k in ("cpu", "gpu")}
    stats = {}
    for k in both:
        xs = [r[k]["x"] for r in both[k]]
        lost = [r for r in both[k] if r[k]["x"] <= 1]
        short = [r for r in lost if r["golly"] < 0.002]
        movers = [r for r in lost if r not in short and r["kind"] == "life-like"]
        rest = [r for r in lost if r not in short and r not in movers]
        stats[k] = dict(n=len(xs), wins=sum(x > 1 for x in xs), med=statistics.median(xs), ten=sum(x >= 10 for x in xs), lost=lost, short=short,
                        movers=movers, rest=rest, nostate=[r for r in both[k] if not r[k]["compared"]],
                        first={e: sum(r[k]["engine"] == e for r in both[k]) for e in COLOUR})
    only_ghl = [r for r in rows if r["only_ghl"]]
    neither = [r for r in rows if r["golly"] is None and not r["only_ghl"]]
    only_golly = [r for r in rows if r["golly"] is not None and (r["cpu"] is None or r["gpu"] is None)]
    gpu_taxed = [r for r in both["gpu"] if r["gpu"]["x"] <= 1 and r["cpu"] and r["cpu"]["x"] > 1]
    lifted = [r for r in both["gpu"] if r["cpu"] and r["gpu"]["x"] >= 2 * r["cpu"]["x"]]
    allx = [r[k]["x"] for k in both for r in both[k]]
    ally = [r["golly"] for k in both for r in both[k]]
    name = lambda r: "`" + os.path.basename(r["pattern"].replace(chr(92), "/")) + "`"  # noqa: E731

    # a case's work: the cells of its pattern's box as loaded, times the generations run
    cells = {r["pattern"]: int(r["width"]) * int(r["height"]) for r in _read(BENCH_CELLS)}
    assert all(cells.get(r["pattern"], 0) > 0 for r in rows), "bench_xl_cells.py has the box of every pattern"
    for r in rows:
        r["work"] = cells[r["pattern"]] * r["gens"]
    rate = {"golly": [r["work"] / r["golly"] for r in both["cpu"]]}
    for k in both:
        rate[k] = [r["work"] / r[k]["t"] for r in both[k]]
    top = max((r for k in both for r in both[k]), key=lambda r: r["work"] / min(r[k]["t"] for k in both if r[k]))

    svg = Svg(1200, margin=24)
    x0 = svg.M
    y = 30
    svg.text(x0, y, f"bench-xl, {n} cases from every pattern known here: GHL is faster than [[Golly]] on {stats['cpu']['wins']} of {stats['cpu']['n']} "
             f"with the CPU alone, on {stats['gpu']['wins']} of {stats['gpu']['n']} with the GPU in the race", size=16, weight="bold")
    y = svg.para(x0, y + 21, f"{pats} patterns under {rules} rules: those of Golly 5.1's pattern folders whose rule both programs run, those of this repository and those of an "
                 f"older Golly (3.2), each counted once by content; every pattern for {dd.thousands(65536)} generations, {n - pats} of them also for "
                 f"{' or '.join(dd.thousands(g) for g in lens if g != 65536)}. [[Golly]] at its best as in the suite, cut off after 30 s per configuration; GHL after 30 s. "
                 f"Two marks per case that both finished, a ring for the CPU alone and a dot for the GPU in the race, joined by a line where they differ; the colour is the "
                 f"engine that finished first, the shape the kind of rule. "
                 + ("Both plots have [[Golly]]'s time across. Left: how many times faster GHL was. Right: GHL's cell-updates a second. " if right_x == "golly" else
                    "Left: at [[Golly]]'s time across, how many times faster GHL was. Right: at GHL's own time across, GHL's cell-updates a second; the two runs of a case "
                    "did the same work in different times, so the line between its marks falls by a power of ten for each one it goes to the right. ")
                 + f"A case's cell-updates are the cells of its pattern's box as it is loaded times the generations "
                 f"of the run; a run that the recursion leaps through counts every one of them, so the rates of long runs of repetitive patterns say how far a run got, "
                 f"not how many cells were computed.", svg.CW, size=11.5) + 30
    side = 361
    pt, pb = y, y + side
    al, ar = x0 + 52, x0 + 52 + side
    bl, br = ar + 62, ar + 62 + side
    Xs = dd.Log(10.0 ** math.floor(math.log10(min(ally))), 10.0 ** math.ceil(math.log10(max(ally))), al, ar)
    Ys = dd.Log(10.0 ** math.floor(math.log10(min(allx))), 10.0 ** math.ceil(math.log10(max(allx))), pb, pt)
    every = rate["cpu"] + rate["gpu"]
    lo, hi = 10.0 ** math.floor(math.log10(min(every))), 10.0 ** math.ceil(math.log10(max(every)))
    # the right plot: Golly's time across as on the left, GHL's rate up
    Rx, Ry = dd.Log(Xs.lo, Xs.hi, bl, br), dd.Log(lo, hi, pb, pt)
    if right_x == "ghl":
        ts = [r[k]["t"] for k in both for r in both[k]]
        Rx = dd.Log(10.0 ** math.floor(math.log10(min(ts))), 10.0 ** math.ceil(math.log10(max(ts))), bl, br)
    RING, DOT = 2.7, 2.7
    shown = [r for r in rows if r["cpu"] is not None or r["gpu"] is not None]
    svg.text(al, pt - 10, "How many times faster than [[Golly]], by [[Golly]]'s time", size=11.5, weight="bold")
    svg.text(bl, pt - 10, "GHL's cell-updates a second, by " + ("[[Golly]]'s time" if right_x == "golly" else "GHL's time"), size=11.5, weight="bold")

    # left: the ratio; right: GHL's rate
    svg.rect(al, pt, side, Ys(1) - pt, fill="#edf3f8", picture=True)
    svg.rect(al, Ys(1), side, pb - Ys(1), fill="#f1f1f1", picture=True)
    dd.log_grid(svg, Xs, pt, pb, minor="#c4ccd2")
    dd.log_grid(svg, Ys, al, ar, vertical=False, minor="#c4ccd2")
    svg.line(al, Ys(1), ar, Ys(1), stroke=INK, sw=1.2, check=False)
    svg.line(al, Ys(10), ar, Ys(10), stroke=INK, sw=0.9, dash="5 3", check=False)
    svg.line(Xs(0.002), pt, Xs(0.002), pb, stroke=INK, sw=0.9, dash="2 3", check=False)
    svg.rect(bl, pt, side, side, fill="#f1f1f1", picture=True)
    dd.log_grid(svg, Rx, pt, pb, minor="#c4ccd2")
    # (a decade of the rates is some 20 px high: its lines alone, the lines at 2 to 9 times would run together)
    svg.path("".join(f"M{bl:.1f},{Ry(10.0 ** e):.1f}H{br:.1f}" for e in Ry.decades()), stroke="#ffffff", sw=0.8)
    if right_x == "golly":
        svg.line(Rx(0.002), pt, Rx(0.002), pb, stroke=INK, sw=0.9, dash="2 3", check=False)

    def scatter(px, py):
        """The marks of one plot: `px(r, k)` across and `py(r, k)` up for configuration `k`."""
        # a line between the two marks of a case where they lie apart
        for r in shown:
            if r["cpu"] and r["gpu"] and math.hypot(px(r, "cpu") - px(r, "gpu"), py(r, "cpu") - py(r, "gpu")) > RING:
                svg.line(px(r, "cpu"), py(r, "cpu"), px(r, "gpu"), py(r, "gpu"), stroke="#6f6f6f", sw=0.8, check=False)
        # cases timed without the comparison of final states: a dashed circle around their marks
        for r in shown:
            for k in ("cpu", "gpu"):
                if r[k] and not r[k]["compared"]:
                    svg.circle(px(r, k), py(r, k), 6.6, fill="none", stroke=INK, sw=0.8, dash="2 2")
        order = lambda k: sorted((r for r in shown if r[k]), key=lambda r: r[k]["engine"] == "recursion")  # noqa: E731
        for r in order("cpu"):
            mark(svg, px(r, "cpu"), py(r, "cpu"), SHAPES[r["kind"]], COLOUR[r["cpu"]["engine"]], r=RING, hollow=True)
        for r in order("gpu"):
            mark(svg, px(r, "gpu"), py(r, "gpu"), SHAPES[r["kind"]], COLOUR[r["gpu"]["engine"]], r=DOT)

    scatter(lambda r, k: Xs(r["golly"]), lambda r, k: Ys(r[k]["x"]))
    scatter(lambda r, k: Rx(r["golly"] if right_x == "golly" else r[k]["t"]), lambda r, k: Ry(r["work"] / r[k]["t"]))
    seconds = {-6: "1 µs", -5: "10 µs", -4: "0.1 ms", -3: "1 ms", -2: "10 ms", -1: "0.1 s", 0: "1 s", 1: "10 s", 2: "100 s"}
    for e in Xs.decades():
        svg.text(Xs(10.0 ** e), pb + 15, seconds[e], size=10, anchor="middle", fill=GREY)
    for e in Rx.decades():
        svg.text(Rx(10.0 ** e), pb + 15, seconds[e], size=10, anchor="middle", fill=GREY)
    svg.text((al + ar) / 2, pb + 32, "[[Golly]]'s time at its best", size=10.5, anchor="middle", fill=GREY)
    svg.text((bl + br) / 2, pb + 32, "[[Golly]]'s time at its best" if right_x == "golly" else "GHL's time", size=10.5, anchor="middle", fill=GREY)
    for e in Ys.decades():
        svg.text(al - 7, Ys(10.0 ** e) + 3.5, dd.pow10(e) + "×", size=10, anchor="end", fill=GREY)
    svg.text(al - 42, (pt + pb) / 2, "Golly's time / GHL's", size=10.5, anchor="middle", fill=GREY, rotate=-90)
    svg.text(Xs(0.002) + 5, pt + 13, "2 ms", size=10, fill=GREY, halo="#edf3f8")
    svg.text(ar - 6, Ys(1) - 6, "GHL faster", size=10.5, anchor="end", fill=GREY, halo="#edf3f8")
    svg.text(ar - 6, Ys(1) + 14, "[[Golly]] faster", size=10.5, anchor="end", fill=GREY, halo="#f1f1f1")
    svg.text(ar - 6, Ys(10) - 6, "ten times as fast", size=10.5, anchor="end", fill=GREY, halo="#edf3f8")
    for e in Ry.decades():
        if (e - Ry.decades()[0]) % 2 == 0:
            svg.text(bl - 7, Ry(10.0 ** e) + 3.5, dd.pow10(e), size=10, anchor="end", fill=GREY)
    svg.text(bl - 46, (pt + pb) / 2, "GHL's cell-updates a second", size=10.5, anchor="middle", fill=GREY, rotate=-90)
    if right_x == "golly":
        svg.text(Rx(0.002) + 5, pt + 13, "2 ms", size=10, fill=GREY, halo="#f1f1f1")
    pr = br

    # beside the plot: the two configurations, then what colour and shape say
    kx, ky = pr + 26, pt + 10
    kw = svg.W - svg.M - kx
    for key, title in (("cpu", "CPU only"), ("gpu", "CPU + GPU")):
        st = stats[key]
        mark(svg, kx + 5, ky - 4, "circle", INK, r=RING if key == "cpu" else DOT, hollow=key == "cpu")
        svg.text(kx + 15, ky, title, size=11.5, weight="bold")
        ky = svg.para(kx + 15, ky + 16, f"faster than [[Golly]] on {st['wins']} of {st['n']}, the median {dd.times(st['med'])}; "
                      f"ten times as fast or more on {st['ten']}", kw - 15, size=10.5) + 12
    ky += 6
    svg.text(kx, ky, "the colour: the engine that finished first", size=11, weight="bold")
    ky = svg.para(kx, ky + 15, "in how many cases with the CPU alone, then with the GPU in the race", kw, size=10, fill=GREY) + 6
    for e in ("recursion", "CPU tiles", "events", "GPU tiles"):
        svg.circle(kx + 5, ky - 4, 3.6, fill=COLOUR[e])
        ky = svg.para(kx + 15, ky, f"[[{e}]] ({stats['cpu']['first'][e]}, {stats['gpu']['first'][e]}): {EXPLAIN[e]}", kw - 15, size=10.5) + 5
    ky += 11
    svg.text(kx, ky, "the shape: the kind of rule", size=11, weight="bold")
    ky += 17
    for kind in ("life-like", "von Neumann", "table", "tree"):
        cnt = sum(1 for r in rows if r["kind"] == kind)
        mark(svg, kx + 5, ky - 4, SHAPES[kind], INK, r=3.6)
        ky = svg.para(kx + 15, ky, f"{KIND_TEXT[kind]} ({cnt} cases)", kw - 15, size=10.5) + 5
    ns = stats["cpu"]["nostate"]
    ky += 9
    svg.circle(kx + 5, ky - 4, 5.4, fill="none", stroke=INK, sw=0.8, dash="2 2")
    ky = svg.para(kx + 15, ky, f"timed, final state not compared ({len(ns)} cases)", kw - 15, size=10.5)
    bottom = max(pb + 44, ky + 6)

    # under the plot: what was lost in each configuration, and what is not shown
    def losses(key, title):
        st = stats[key]
        item = lambda r: f"{name(r)} ({rule_label(r['rule'])}, {dd.thousands(r['gens'])}) {dd.times(r[key]['x'])}"  # noqa: E731
        return (f"**{title}**, {len(st['lost'])} lost: {len(st['short'])} take [[Golly]] under 2 ms, where the fixed cost of a run decides (the census, loading the tiles, "
                f"a second thread" + (", the GPU's thread and its first epoch" if key == "gpu" else "") + f"); {len(st['movers'])} under Life-like rules, most of them small "
                f"objects that move or turn, followed more closely by [[Golly]]'s QuickLife than by tiles of 64×64 cells: "
                + ", ".join(item(r) for r in sorted(st["movers"], key=lambda r: r[key]["x"])) + f"; {len(st['rest'])} under other rules: "
                + ", ".join(item(r) for r in sorted(st["rest"], key=lambda r: r[key]["x"])) + ".")

    med = lambda v: dd.sci(statistics.median(v))  # noqa: E731
    best = top["work"] / min(top[k]["t"] for k in both if top[k])
    ky = svg.para(x0, bottom + 10, f"**Cell-updates a second**, the median of the cases: GHL {med(rate['cpu'])} with the CPU alone and "
                  f"{med(rate['gpu'])} with the GPU in the race, [[Golly]] {med(rate['golly'])}. GHL's rates span {round(math.log10(hi / lo))} powers of ten because the boxes and the run lengths do: the largest "
                  f"rate, {dd.sci(best)}, is {name(top)} ({rule_label(top['rule'])}), a box of {dd.sci(cells[top['pattern']])} cells run for {dd.thousands(top['gens'])} "
                  f"generations, which the recursion leaps through in both programs.", svg.CW, size=10.5)
    ky = svg.para(x0, ky + 6, losses("cpu", "CPU only"), svg.CW, size=10.5)
    ky = svg.para(x0, ky + 6, losses("gpu", "CPU + GPU"), svg.CW, size=10.5)
    top_lift = max(lifted, key=lambda r: r["gpu"]["x"] / r["cpu"]["x"])
    ky = svg.para(x0, ky + 8, f"A line upward is a case the GPU sped up, a line downward one it slowed: with the GPU in the race {len(lifted)} cases ran at least twice as fast as with the "
                  f"CPU alone, {name(top_lift)} ({rule_label(top_lift['rule'])}) {ratio(top_lift['cpu']['x'])} to {ratio(top_lift['gpu']['x'])}, and {len(gpu_taxed)} cases won by the "
                  f"CPU alone were lost, all but {sum(1 for r in gpu_taxed if r['golly'] >= 0.002)} of them under 2 ms in [[Golly]]. Dashed circles: {len(ns)} self-replicating loops "
                  f"after {dd.thousands(max(r['gens'] for r in ns))} generations, timed but not compared, their colonies of 10^{{9}} cells and more being too large for the harness's "
                  f"fingerprint, which visits every cell, in either program. Every other final state equals [[Golly]]'s. Not shown: {len(only_ghl)} cases that only GHL finished "
                  f"({', '.join(name(r) for r in only_ghl)}), "
                  f"{len(neither)} that neither finished" + (f", {len(only_golly)} that only [[Golly]] finished." if only_golly else "."), svg.CW, size=11.5)
    svg.save(out or os.path.join(OUT, "fig_bench_xl.svg"), ky + 4, title="bench-xl: GHL against Golly 5.1 at its best on every pattern known here, with the CPU alone and with the GPU in the race, "
             "as ratios of times and as cell-updates a second")
    return dict(n=n, pats=pats, rules=rules, rates={k: statistics.median(v) for k, v in rate.items()}, rate_span=(lo, hi), top=(top["pattern"], top["gens"], best), stats={k: {a: (len(v) if isinstance(v, list) else v) for a, v in s.items()} for k, s in stats.items()},
                only_ghl=len(only_ghl), neither=len(neither), only_golly=len(only_golly), gpu_taxed=len(gpu_taxed), lifted=len(lifted))


# ---- what the GPU costs -------------------------------------------------------------------------------

def gpubench():
    lat, series, rule = None, {}, None
    with open(os.path.join(LOGS_NOW, "ghl-gpubench.txt"), encoding="utf-8") as f:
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
    # the network gpubench ran: the one GHL embeds (its gates counted from the netlist)
    h32 = sum(1 for line in open(os.path.join(HERE, "..", "..", "ghl", "src", "rule", "generated", "hutton32.netlist"), encoding="utf-8") if "=" in line.split("#")[0])
    panels = [("B3/S23", "[[Life]] (B3/S23): one bit-plane, an adder tree of the neighbours"), ("Hutton32", f"[[Hutton32]]: five bit-planes, a network of {h32} gates")]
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
    print(fig_bench_xl())
    print(fig_gpu())
