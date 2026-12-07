"""Where a rule's gate network outruns its lookups, per platform, on the rule's real patterns: the
measurement behind the default forms of the networks GHL embeds (ghl/src/rule/generated/
emit_tables.py reads its TSV). The measured choice is only the default: `Config::cpu_form` and `gpu_form` override it
per rule.

    python research/tools/circuits_vs_lut.py --part list|patterns|gpu|cpu|engine|tsv [--group G] [--rules R ..]

Rules: the four canonical circuits, every candidate table or tree network of
ghl/src/rule/generated/tables.rs, and B3/S23 and the Life-like rules of
ghl/tests/fixtures/vs_golly_suite.tsv (compiled network, adder tree, LUT). Patterns: every real
pattern of the rule (bench-xl at any run length, research/patterns, Golly's Patterns read from their copies in research/patterns/golly-5.1 where those exist), those Golly
runs 65,536 generations of in more than GOLLY_CAP seconds (bench-xl's cache) left out, then at most
PER_RULE of them, evenly spread over their sizes (`--part patterns` lists them). A rule without a
real pattern (MRM, Worm-complement, the B0 rules of the suite) is not decided by real content: its
default stays the form it ran on before.

  gpu     examples/formbench: the GPU's dense kernels, the forms on 4096^2 cells, plain and
          shared-tile, each pattern repeated over the grid, and uniform random states (reported as
          the worst case, never deciding); cell-updates/s
  cpu     examples/formbench, one core (GHL_THREADS=1): the compiled network, the adder tree (Life-like
          rules) or the network interpreted, and the LUT and the tree looked up cell by cell, on
          1024^2 cells, the same contents
  engine  examples/run, the CPU alone (--config auto), 65,536 generations of each pattern: lookups on
          2x2 base tiles (--network-on gpu), the compiled network on 8x8 base tiles (16x16 for
          Life-like rules) and the CPU's tiles (--network-on cpu,gpu), and for a Life-like rule its
          adder tree (--adder); median of the runs that add up to 0.5 s, at most 3; a run over
          RUN_TIMEOUT s counts as that long
  tsv     the TSVs: one row per rule with the decisions (circuits-vs-lut.tsv), one per rule and
          pattern (circuits-vs-lut-patterns.tsv)

Groups (--group) split the work into batches of at most ~20 min: circuits (the canonical four and the
Life-like rules), tables (the table and tree networks). Each part keeps its results in
research/out/circuits-vs-lut/<part>.json (a rerun redoes the rules named) and logs its commands and
output to research/logs/2026-12-06/circuits-vs-lut-<part>.txt.

Decisions, per platform: the form of least cost, the cost the geometric mean over the rule's real
patterns of the time per cell-update (GPU: over its plain and its shared-tile kernel both, which
the engine races; they disagree for the largest networks, whose registers cost the shared-tile
kernel its occupancy, and the plain kernel is bound by memory for Life-like rules) or of the engine
run's seconds (CPU, the patterns every form finished; a pattern every form ran in under FLOOR, 10 ms,
does not count: such a run is the engine's overhead, not the rule's cost). A tie, a cost within the
platform's noise band (TIE: 5 % on the GPU's kernels, 20 % for whole engine runs on this machine),
keeps the form the rule ran on before: lookups for the table networks on the CPU and the network on
the GPU, the adder tree for Life-like rules. A default changes only on evidence beyond the noise; the
argument that a network costs the same whatever the content does not hold here (per core, random
states slow the compiled networks of Evoloop and SDSR-Loop threefold, and the per-cell LUT only for
LUTs of megabytes). The spread (the least and the greatest ratio of the patterns) is logged: where it
straddles 1, content flips the choice. A rule whose generations alternate (B0 without S8) runs on a network on the GPU
whatever the numbers say: the LUT kernel cannot tell even generations from odd ones.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import bench_xl_suite as bx  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""
FORMBENCH = os.path.join(ROOT, "target", "release", "examples", "formbench" + EXE)
RUN = os.path.join(ROOT, "target", "release", "examples", "run" + EXE)
GOLLY = os.path.dirname(os.environ.get("BGOLLY") or r"C:\Program Files\golly-5.1-win-64bit\bgolly.exe")
OUT = os.path.join(ROOT, "research", "out", "circuits-vs-lut")
LOGS = os.path.join(ROOT, "research", "logs", "2026-12-06")
TSV = os.path.join(LOGS, "circuits-vs-lut.tsv")
TSV_PATTERNS = os.path.join(LOGS, "circuits-vs-lut-patterns.tsv")
PAT = os.path.join(ROOT, "research", "patterns")
CANONICAL = ["Hutton32b", "Hutton32", "Nobili32", "JvN29"]
# the noise band of a decision, per platform: a form must be this much faster than the one the rule
# ran on before to replace it (the GPU's kernels: strides of 0.2 s, best of three; the engine: whole
# runs on a machine whose timing noise is 5 to 20 %, research/logs/2026-12-06/perf notes)
TIE = {"GPU": 0.05, "CPU": 0.20}
# engine runs shorter than this in every form are overhead, not the rule's cost: they do not decide
FLOOR = 0.010
GENS = 65536
PER_RULE = 6
GPU_PATTERNS = 4
GOLLY_CAP = 5.0
RUN_TIMEOUT = 120


def embedded():
    """(rule, gates, kind 'table'|'tree') of every candidate network, embedded or not: those
    emit_tables.py considers (the batch's netlists with gates, of rules other than the canonical four,
    whose rule files run a @TABLE or a @TREE). The networks of Life-like rules are measured by the
    suite's rules that use them."""
    sys.path.insert(0, os.path.join(ROOT, "ghl", "src", "rule", "generated"))
    import emit_tables as et  # noqa: E402

    dirs = bx.rule_dirs(GOLLY)
    out = []
    for name in sorted(os.listdir(et.DEFAULT_NETLISTS), key=str.lower):
        rule = name[: -len(".netlist")]
        if not name.endswith(".netlist") or rule in et.CANONICAL:
            continue
        gates = et.gate_count(os.path.join(et.DEFAULT_NETLISTS, name))
        src = next((os.path.join(d, rule + ".rule") for d in dirs if os.path.exists(os.path.join(d, rule + ".rule"))), None)
        if gates == 0 or src is None:
            continue
        secs = [x for x in et.sections(open(src, encoding="utf-8", errors="replace").read()) if x[0] in ("@TABLE", "@TREE")]
        if secs:
            out.append((rule, gates, secs[0][0][1:].lower()))
    return out


def life_rules():
    """B3/S23 and the Life-like rules of the evaluation suite."""
    out = ["B3/S23"]
    for line in open(os.path.join(ROOT, "ghl", "tests", "fixtures", "vs_golly_suite.tsv"), encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if not line.startswith("#") and len(f) >= 3 and f[2] and bx.family(f[2], []) == "life-like" and f[2] not in out:
            out.append(f[2])
    return out


def golly_cache():
    """(pattern path, generations, rule) -> (seconds, fingerprint) from bench-xl's cache of Golly."""
    out = {}
    cache = os.path.join(ROOT, "research", "out", "vs_golly", "bench-xl-golly.tsv")
    if os.path.exists(cache):
        for line in open(cache, encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            if len(f) > 3 and f[3]:
                pat = f[0] if os.path.isabs(f[0]) else os.path.join(PAT, f[0])
                out[(os.path.normcase(os.path.abspath(pat)), f[1], f[2])] = (float(f[3]), f[7] if len(f) > 7 else "")
    return out


def repo_copy(pat):
    """The repository's copy of a pattern of Golly's (research/patterns/golly-5.1 at the same subpath),
    where there is one: every pattern a measurement reads lives in the repository."""
    top = os.path.normcase(os.path.join(GOLLY, "Patterns"))
    if os.path.normcase(os.path.abspath(pat)).startswith(top + os.sep):
        copy = os.path.join(PAT, "golly-5.1", os.path.relpath(pat, os.path.join(GOLLY, "Patterns")))
        if os.path.exists(copy):
            return copy
    return pat


def all_patterns(rules):
    """rule -> [pattern path] of every real pattern of the rules: bench-xl, research/patterns, Golly's."""
    found, seen = {}, set()

    def add(pat):
        pat = repo_copy(pat)
        key = os.path.normcase(os.path.abspath(pat))
        if key in seen:
            return
        raw = bx.read(pat)
        if raw is None:
            return
        r = bx.rule_of(raw)
        if r in rules:
            seen.add(key)
            found.setdefault(r, []).append(pat)

    for line in open(os.path.join(ROOT, "ghl", "tests", "fixtures", "bench_xl.tsv"), encoding="utf-8"):
        if not line.startswith("#") and line.strip():
            name = line.rstrip("\n").split("\t")[0]
            add(name if os.path.isabs(name) else os.path.join(PAT, name))
    for top in (PAT, os.path.join(GOLLY, "Patterns")):
        for base, _, files in os.walk(top):
            for f in sorted(files):
                if f.lower().endswith((".rle", ".mc")):
                    add(os.path.join(base, f))
    return found


def digest(path):
    """The content of a pattern file, to tell copies of one pattern in several folders apart."""
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def choose_patterns(rule, pats, golly):
    """At most PER_RULE of `pats`, copies of one file counted once, those Golly takes too long for
    left out, evenly spread over sizes."""
    keep, slow, seen = [], [], set()
    for p in pats:
        d = digest(p)
        if d in seen:
            continue
        seen.add(d)
        g = golly.get((os.path.normcase(os.path.abspath(p)), str(GENS), rule))
        if g is None or g[0] <= GOLLY_CAP:
            keep.append(p)
        else:
            slow.append((g[0], p))
    if not keep and slow:
        # a rule whose patterns all take Golly long keeps the quickest of them
        keep = [min(slow)[1]]
    keep.sort(key=lambda p: (os.path.getsize(p), p))
    if len(keep) <= PER_RULE:
        return keep
    step = (len(keep) - 1) / (PER_RULE - 1)
    return [keep[round(i * step)] for i in range(PER_RULE)]


def cases():
    """[(rule, rule argument, kind, gates, patterns)] of everything measured."""
    dirs = bx.rule_dirs(GOLLY)
    nets = embedded()
    lifes = life_rules()
    names = set(CANONICAL) | {n for n, _, _ in nets} | set(lifes)
    pats = all_patterns(names)
    golly = golly_cache()
    out = [(r, r, "circuit", None, choose_patterns(r, pats.get(r, []), golly)) for r in CANONICAL]
    for name, gates, kind in nets:
        rf = next((os.path.join(d, name + ".rule") for d in dirs if os.path.exists(os.path.join(d, name + ".rule"))), None)
        out.append((name, rf, kind, gates, choose_patterns(name, pats.get(name, []), golly)))
    out += [(r, r, "adder", None, choose_patterns(r, pats.get(r, []), golly)) for r in lifes]
    return out


GROUPS = {"circuits": lambda c: c[2] in ("circuit", "adder"), "tables": lambda c: c[2] in ("table", "tree")}


def log(part, text):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, f"circuits-vs-lut-{part}.txt"), "a", encoding="utf-8", newline="\n") as f:
        f.write(text if text.endswith("\n") else text + "\n")


def load(part):
    p = os.path.join(OUT, part + ".json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def save(part, data):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, part + ".json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1, sort_keys=True)


def quoted(cmd):
    return " ".join(f'"{c}"' if " " in c else c for c in cmd)


def formbench(rule_arg, pats, flags):
    cmd = [FORMBENCH, "--rule", rule_arg] + [x for p in pats for x in ("--pattern", p)] + flags
    env = dict(os.environ, GHL_THREADS="1")
    t = time.time()
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=env)
        text = out.stdout + out.stderr
    except subprocess.TimeoutExpired:
        text = "timeout"
    res = {"measure": {}, "agree": {}, "contents": {}, "lines": text.strip().splitlines(), "seconds": round(time.time() - t, 1)}
    for line in text.splitlines():
        f = line.split()
        if f[:1] == ["measure"] and len(f) == 7:
            # measure <platform> <form> <content> <side> <kernel> <cups>
            res["measure"][f"{f[1]}:{f[2]}:{f[3]}:{f[5]}"] = float(f[6])
        elif f[:1] == ["agree"]:
            res["agree"][" ".join(f[1:-1])] = f[-1] == "true"
        elif f[:1] == ["content"]:
            res["contents"][f[1]] = line.split(None, 3)[3]
    return cmd, res


def engine(rule_arg, pat, flags):
    cmd = [RUN, pat, str(GENS), "--rule", rule_arg, "--config", "auto", "--min-time", "0.5", "--max-runs", "3"] + flags
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=RUN_TIMEOUT)
        text = out.stdout + out.stderr
    except subprocess.TimeoutExpired:
        return cmd, {"seconds": None, "timeout": True, "hash": None, "engines": "timeout"}
    m = re.search(r"seconds (\S+) .*hash (\S+) engines (\S*)", text)
    if not m:
        return cmd, {"seconds": None, "timeout": False, "hash": None, "engines": text.strip()[-200:]}
    return cmd, {"seconds": float(m.group(1)), "timeout": False, "hash": m.group(2), "engines": m.group(3)}


def run_part(part, todo):
    data = load(part)
    log(part, f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} part {part}, {len(todo)} rules")
    t0 = time.time()
    for name, rule_arg, kind, gates, pats in todo:
        if rule_arg is None:
            print(f"{name}: no rule file", flush=True)
            continue
        if part in ("gpu", "cpu"):
            use = pats[:GPU_PATTERNS] if part == "gpu" else pats[:GPU_PATTERNS]
            cmd, res = formbench(rule_arg, use, ["--no-cpu"] if part == "gpu" else ["--no-gpu"])
            data[name] = res
            log(part, "$ " + quoted(cmd))
            log(part, "\n".join(res["lines"]))
            print(f"{name}: {res['seconds']} s, {len(use)} patterns, {len(res['measure'])} measurements, agree {all(res['agree'].values()) if res['agree'] else '-'}", flush=True)
        else:
            forms = [(["--network-on", "gpu"], "lookups"), (["--network-on", "cpu,gpu"], "network")] + ([(["--adder"], "adder")] if kind == "adder" else [])
            row = {}
            for pat in pats:
                rel = os.path.relpath(pat, ROOT) if os.path.normcase(pat).startswith(os.path.normcase(ROOT)) else pat
                runs = {}
                for flags, key in forms:
                    cmd, r = engine(rule_arg, pat, flags)
                    log(part, "$ " + quoted(cmd))
                    log(part, f"seconds {r['seconds']} hash {r['hash']} engines {r['engines']}{' (timeout)' if r['timeout'] else ''}")
                    runs[key] = r
                row[rel] = runs
                print(f"{name} {os.path.basename(pat)}: " + " ".join(f"{k} {v['seconds']}" for k, v in runs.items()), flush=True)
            data[name] = row
        save(part, data)
    print(f"part {part}: {time.time() - t0:.0f} s", flush=True)


def geo(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def fmt(x, spec=".3g"):
    return "" if x is None else format(x, spec)


LABEL = {"network": "compiled network", "adder": "adder tree", "lookups": "LUT"}


def against(platform, lookup_name):
    return "lookups on the CPU" if platform == "CPU" else f"the GPU's {lookup_name} kernel"


def choose(cost, quo, platform, lookup_name, n, short=0):
    """The form of least cost (`cost`: form -> cost or None), a tie within the platform's noise band
    keeping `quo` (the form the rule ran on before), and the reason: how it compares with the
    others on `platform`, over `n` real patterns (`short` more ran under FLOOR and did not count)."""
    tie = TIE[platform]
    have = {f: c for f, c in cost.items() if c}
    if not have or n == 0:
        if short:
            return quo, f"a tie: its {short} real pattern{'s' if short != 1 else ''} ran under {FLOOR * 1e3:.0f} ms in every form on the {platform}, too short to tell"
        return quo, f"not decided by real content: no real pattern measured on the {platform}"
    best = min(have, key=have.get)
    if best != quo and quo in have and have[quo] <= have[best] * (1 + tie):
        best = quo
    over = f", {n} pattern{'s' if n != 1 else ''}" + (f" ({short} more under {FLOOR * 1e3:.0f} ms not counted)" if short else "")
    if set(have) == {"network", "lookups"}:
        r = have["lookups"] / have["network"]
        if 1 / (1 + tie) <= r <= 1 + tie:
            return best, f"tied with {against(platform, lookup_name)} ({r:.2f}×, within the noise of {tie:.0%}){over}"
        if best == "network":
            return best, f"outran {against(platform, lookup_name)} by {r:.1f}×{over}"
        if r < 1 / (1 + tie):
            return best, f"lost to {against(platform, lookup_name)} by {1 / r:.1f}×{over}"
        return best, f"tied with {against(platform, lookup_name)} ({r:.2f}×){over}"
    label = dict(LABEL, lookups=lookup_name)
    parts = [f"{'outran' if have[o] / have[best] > 1 + tie else 'tied with'} the {label[o]} ({have[o] / have[best]:.2f}×)" for o in ("network", "adder", "lookups") if o != best and o in have]
    return best, f"the {label[best]} on the {platform}{over}: " + ", ".join(parts)


def write_tsv():
    gpu, cpu, eng = load("gpu"), load("cpu"), load("engine")
    golly = golly_cache()
    # a Life-like rule's adder trees (research/out/life/life.tsv): of its network, or of the two
    # halves of a B0 rule, "even+odd"; `gates` is its compiled network (of the even half)
    adders = {}
    life = os.path.join(ROOT, "research", "out", "life", "life.tsv")
    if os.path.exists(life):
        for r in csv.DictReader(open(life, encoding="utf-8"), delimiter="\t"):
            for suite in (x.strip() for x in r["suite rules"].split(",")):
                adders[suite] = (adders[suite] + "+" if suite in adders else "") + r["adder_gates"]
    cols = [
        "rule", "kind", "gates", "adder_gates", "real_patterns", "gpu_lookup",
        "gpu_net", "gpu_adder", "gpu_lookup_cups", "gpu_net_shared", "gpu_adder_shared", "gpu_lookup_shared",
        "gpu_net_random", "gpu_adder_random", "gpu_lookup_random", "gpu_speedup", "gpu_speedup_min", "gpu_speedup_max",
        "cpu_compiled", "cpu_adder", "cpu_interpreted", "cpu_lut", "cpu_tree",
        "engine_patterns", "engine_lookups_s", "engine_network_s", "engine_adder_s", "engine_speedup", "engine_speedup_min", "engine_speedup_max",
        "engine_same_state", "engine_golly", "cpu", "gpu", "cpu_why", "gpu_why", "decided_by",
    ]
    lines = [
        "# research/tools/circuits_vs_lut.py: gates: the rule's network as measured (a Life-like rule: its compiled network; adder_gates: its adder tree, "
        "the two halves of a B0 rule even+odd); per rule, geometric means over its real patterns (each repeated over the grid on the GPU and the CPU core; "
        "65,536 generations each at engine level). GPU and one CPU core: cell-updates/s; engine: seconds, the CPU alone. *_speedup: the lookups' cost over "
        "the network's (gpu: over the plain and the shared-tile kernel both; min, max: of the single patterns and kernels); random: uniform random states, the worst case, not deciding. cpu, gpu: the default form (network, "
        "adder, lookups); Config::forms overrides it per rule",
        "\t".join(cols),
    ]
    plines = ["# research/tools/circuits_vs_lut.py: one row per rule and real pattern at engine level, seconds for 65,536 generations, the CPU alone",
              "rule\tpattern\tlookups_s\tnetwork_s\tadder_s\tspeedup\tadder_over_network\tsame_state\tgolly"]
    for name, rule_arg, kind, gates, pats in cases():
        g, c, e = gpu.get(name, {}).get("measure", {}), cpu.get(name, {}).get("measure", {}), eng.get(name, {})
        head = (gpu.get(name, {}).get("lines") or cpu.get(name, {}).get("lines") or [""])[0]
        lut = re.search(r"lut (\d+)", head)
        gpu_lookup = "lut" if lut and int(lut.group(1)) > 0 else "tree"
        m = re.search(r"gates (\d+)", head)
        gates = gates or (int(m.group(1)) if m else None)
        # (copies of one pattern in several folders count once)
        contents = gpu.get(name, {}).get("contents", {})
        firsts, seen = set(), set()
        for label in sorted(contents, key=lambda c: int(c[len("pattern"):])):
            d = digest(contents[label]) if os.path.exists(contents[label]) else label
            if d not in seen:
                seen.add(d)
                firsts.add(label)
        real = sorted({k.split(":")[2] for k in g if k.split(":")[2].startswith("pattern") and (not contents or k.split(":")[2] in firsts)})
        alternates = re.match(r"(?i)b0", name) is not None and not re.search(r"8$", name.split("/")[-1])
        forms = ["network", "adder", "lookups"] if kind == "adder" else ["network", "lookups"]
        gforms = [f for f in forms if not (alternates and f == "lookups")]

        def gm(form, kernel="plain", contents=None):
            return geo([g.get(f"gpu:{form}:{ct}:{kernel}") for ct in (contents or real)])

        def cm(form):
            k = "leaf" if form in ("compiled", "adder", "interpreted") else "cells"
            cs = sorted({x.split(":")[2] for x in c if x.split(":")[2].startswith("pattern") and (not firsts or x.split(":")[2] in firsts)})
            return geo([c.get(f"cpu:{form}:{ct}:{k}") for ct in cs])

        # the GPU decides on the real patterns every form has, on both its kernels: the plain one
        # (the whole grid each generation) and the shared-tile one (the active tiles, in
        # workgroup memory), which the engine runs in its races
        kernels = ("plain", "shared")
        both = [ct for ct in real if all(g.get(f"gpu:{f}:{ct}:{k}") for f in gforms for k in kernels)]
        gcost = {f: geo([1 / g[f"gpu:{f}:{ct}:{k}"] for ct in both for k in kernels]) for f in gforms}
        gratios = [g[f"gpu:network:{ct}:{k}"] / g[f"gpu:lookups:{ct}:{k}"] for ct in both for k in kernels if "lookups" in gforms]
        gsp = gcost["lookups"] / gcost["network"] if gcost.get("lookups") and gcost.get("network") else None
        # the CPU decides on the patterns every form finished at engine level
        once, seen = {}, set()
        for p, r in e.items():
            path = p if os.path.isabs(p) else os.path.join(ROOT, p)
            d = digest(path) if os.path.exists(path) else p
            if d not in seen:
                seen.add(d)
                once[p] = r
        def took(r, f):
            # a run that timed out counts as RUN_TIMEOUT seconds, a bound below its time
            x = r.get(f) or {}
            return x.get("seconds") or (RUN_TIMEOUT if x.get("timeout") else None)

        # the patterns every form finished, or all but some that timed out
        done = {p: r for p, r in once.items() if all(took(r, f) for f in forms) and any((r.get(f) or {}).get("seconds") for f in forms)}
        # runs under FLOOR in every form are overhead: they do not decide
        short = sum(1 for r in done.values() if max(took(r, f) for f in forms) < FLOOR)
        done = {p: r for p, r in done.items() if max(took(r, f) for f in forms) >= FLOOR}
        ecost = {f: geo([took(r, f) for r in done.values()]) for f in forms}
        eratios = [took(r, "lookups") / took(r, "network") for r in done.values()]
        esp = ecost["lookups"] / ecost["network"] if ecost.get("lookups") and ecost.get("network") else None
        # (a run that timed out has no final state to compare)
        same = all(len({(r.get(f) or {}).get("hash") for f in forms} - {None}) == 1 for r in done.values()) if done else None
        verdicts = []
        for p, r in e.items():
            gh = golly.get((os.path.normcase(os.path.abspath(os.path.join(ROOT, p))), str(GENS), name))
            hs = {(r.get(f) or {}).get("hash") for f in forms if (r.get(f) or {}).get("hash")}
            v = "" if not gh or not gh[1] or not hs else ("equal" if hs == {gh[1]} else "differs")
            verdicts.append(v)
            sec = lambda f: took(r, f)  # noqa: E731
            plines.append("\t".join([name, p, fmt(sec("lookups"), ".4f"), fmt(sec("network"), ".4f"), fmt(sec("adder"), ".4f"),
                                     fmt(sec("lookups") / sec("network") if sec("lookups") and sec("network") else None, ".2f"),
                                     fmt(sec("adder") / sec("network") if sec("adder") and sec("network") else None, ".2f"),
                                     "" if not hs else str(len(hs) == 1).lower(), v]))
        agree_golly = "differs" if "differs" in verdicts else ("equal" if "equal" in verdicts else "")
        lookup_name = "LUT" if gpu_lookup == "lut" else "rule tree"
        # the form each platform ran on before: the table networks on the GPU, lookups on the CPU; Life-like rules on their adder trees
        gquo, cquo = {"adder": ("adder", "adder"), "circuit": ("network", "network")}.get(kind, ("network", "lookups"))
        gdec, gwhy = choose(gcost, gquo, "GPU", lookup_name, len(both))
        cdec, cwhy = choose(ecost, cquo, "CPU", "LUT" if kind == "adder" else "lookups", len(done), short)
        if alternates:
            gwhy += "; its generations alternate (B0 without S8): the GPU has no LUT kernel for it"
        decided = "real content" if both and done else ("real content on the GPU only" if both else ("real content on the CPU only" if done else "not decided by real content"))
        if both and not done and short:
            decided = "real content on the GPU; the CPU's runs too short to tell"
        row = [
            name, kind, fmt(gates, "d") if gates else "", adders.get(name, ""), str(len(pats)), gpu_lookup,
            fmt(gm("network")), fmt(gm("adder")), fmt(gm("lookups")), fmt(gm("network", "shared")), fmt(gm("adder", "shared")), fmt(gm("lookups", "shared")),
            fmt(gm("network", contents=["random"])), fmt(gm("adder", contents=["random"])), fmt(gm("lookups", contents=["random"])),
            fmt(gsp, ".2f"), fmt(min(gratios) if gratios else None, ".2f"), fmt(max(gratios) if gratios else None, ".2f"),
            fmt(cm("compiled")), fmt(cm("adder")), fmt(cm("interpreted")), fmt(cm("lut")), fmt(cm("tree")),
            str(len(done)), fmt(ecost.get("lookups"), ".4f"), fmt(ecost.get("network"), ".4f"), fmt(ecost.get("adder"), ".4f"),
            fmt(esp, ".2f"), fmt(min(eratios) if eratios else None, ".2f"), fmt(max(eratios) if eratios else None, ".2f"),
            "" if same is None else str(same).lower(), agree_golly, cdec, gdec, cwhy, gwhy, decided,
        ]
        lines.append("\t".join(row))
    for path, ls in ((TSV, lines), (TSV_PATTERNS, plines)):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(ls) + "\n")
    print(f"{len(lines) - 2} rules to {os.path.relpath(TSV, ROOT)}, {len(plines) - 2} rows to {os.path.relpath(TSV_PATTERNS, ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["gpu", "cpu", "engine", "tsv", "list", "patterns"])
    ap.add_argument("--group", choices=sorted(GROUPS))
    ap.add_argument("--rules", nargs="*", default=[])
    args = ap.parse_args()
    if args.part == "tsv":
        write_tsv()
        return
    todo = [c for c in cases() if (not args.rules or c[0] in args.rules) and (not args.group or GROUPS[args.group](c))]
    if args.part == "list":
        for c in todo:
            print(f"{c[0]}\t{c[2]}\t{c[3] or ''}\t{len(c[4])} patterns")
    elif args.part == "patterns":
        for c in todo:
            for p in c[4]:
                print(f"{c[0]}\t{os.path.getsize(p)}\t{p}")
    else:
        run_part(args.part, todo)


if __name__ == "__main__":
    main()
