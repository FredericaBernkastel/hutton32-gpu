"""GHL against Golly at its best, case by case.

For every case (pattern, rule, generations) Golly is run with each algorithm that accepts the rule
(HashLife and QuickLife for Life-like rules, JvN for the von Neumann family, RuleLoader for rule
files) and at two steps (1024 and the largest power of two that divides the run), timed as in paper
Table XXII (no output, the load-only time subtracted, the median of runs adding up to a second, at
most five); its fastest configuration is the baseline. GHL runs with its default configuration
(`examples/run.rs --config auto`; `--ghl cpu,auto` adds others), timed around `step` alone. The
final states are compared by fingerprint (`ca-research fingerprint` for Golly's output).

usage: python ghl/tests/fixtures/vs_golly.py [--suite FILE] [--only SUBSTRING[,..]] [--ghl CONFIG[,..]]
                                              [--timeout S] [--out FILE] [--golly-cache FILE] [--golly-only]

Before timing, every rule given by a rule file runs once on the GPU, untimed, when a configuration
uses the GPU: the shader compiler needs up to a minute for a network of thousands of gates. A GHL run
whose final state is too large to fingerprint in time (a colony of 10^9 cells) is timed again with
`run.rs --no-state` and its state reported as not compared ('?').

Golly's result of a case is kept in the cache file (research/out/vs_golly/golly.tsv) and reused; delete
a row to time it again. `--golly-only` fills the cache without running GHL. A GHL run is cut off at a
hundred times Golly's time (at least 30 s).

The suite is a TSV of `pattern<TAB>generations[<TAB>rule]`; a pattern is relative to
research/patterns, or `soup:<side>:<seed>` for a random two-state soup written to research/out.
Prints one row per case with the ratio Golly's time / GHL's time (above 1: GHL is faster) and, at the
end, the cases GHL loses.
"""
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PAT = os.path.join(ROOT, "research", "patterns")
RULES = os.path.join(ROOT, "research", "rules") + os.sep
OUT = os.path.join(ROOT, "research", "out", "vs_golly")
_WIN = r"C:\Program Files\golly-5.1-win-64bit\bgolly.exe"
BGOLLY = os.environ.get("BGOLLY") or (_WIN if os.path.exists(_WIN) else shutil.which("bgolly") or "bgolly")
# Golly's own rule files, beside its executable
GOLLY_RULES = os.path.join(os.path.dirname(BGOLLY), "Rules") + os.sep


def rule_file(rule):
    """The file of a rule that is neither B/S notation nor built into Golly: (folder, path) or None.
    research/rules/golly-3.2 holds the rule files of an older Golly's Rules folder that Golly 5.1's
    lacks."""
    for d in (RULES, os.path.join(RULES, "golly-3.2") + os.sep, GOLLY_RULES):
        for ext in (".rule", ".table", ".tree"):
            if os.path.exists(os.path.join(d, rule + ext)):
                return d, os.path.join(d, rule + ext)
    return None


def exe(path):
    return path + ".exe" if os.path.exists(path + ".exe") else path


HARNESS = exe(os.path.join(ROOT, "research", "target", "release", "ca-research"))
RUN = exe(os.path.join(ROOT, "target", "release", "examples", "run"))


def opt(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return v
    return default


def rule_of(path):
    with open(path, "r", errors="replace") as f:
        for i, line in enumerate(f):
            m = re.match(r"#R\s*(\S+)", line) or re.match(r"x\s*=.*rule\s*=\s*(\S+)", line)
            if m:
                return m.group(1)
            if re.match(r"x\s*=", line):
                return "B3/S23"  # an RLE header that names no rule
            if line.startswith((".", "*", "$")):
                return "B3/S23"
            if line.strip() and not line.startswith(("#", "[M2]")):
                break
    return "Hutton32b"


def start_generation(path):
    """The generation a pattern file starts at (`#G n` in a macrocell file, `Gen=n` in an extended RLE
    header): `bgolly -m` is the generation to stop at, not the generations to run."""
    with open(path, "r", errors="replace") as f:
        for i, line in enumerate(f):
            m = re.match(r"#G\s+(\d+)", line) or re.search(r"#CXRLE.*Gen=(\d+)", line)
            if m:
                return int(m.group(1))
            if i > 200 or (line.strip() and not line.startswith(("#", "[M2]"))):
                break
    return 0


def life_like(rule):
    return re.fullmatch(r"(?i)life|b\d*/?s\d*[hv]?|s\d*/?b\d*[hv]?", rule.strip()) is not None


def golly_algos(rule):
    if life_like(rule):
        return ["HashLife", "QuickLife"]
    if rule.lower() in ("hutton32", "nobili32", "jvn29"):
        return ["JvN"]
    return ["RuleLoader"]


def run(cmd, timeout):
    """(seconds, output) or (None, output) on a timeout or an error of the program."""
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
    except subprocess.TimeoutExpired:
        return None, "timeout"
    dt = time.perf_counter() - t
    out = p.stdout + p.stderr
    if p.returncode != 0 or "Fatal error" in out or "panicked" in out:
        return None, out.strip()[-300:]
    return dt, out


def median_runs(once, min_time=1.0, max_runs=5):
    times = []
    while len(times) < max_runs and sum(times) < min_time:
        t = once()
        if t is None:
            return None, len(times)
        times.append(t)
    return statistics.median(times), len(times)


def soup(side, seed):
    """A random two-state soup as RLE without a rule (density one half, xorshift)."""
    os.makedirs(os.path.join(OUT, "soups"), exist_ok=True)
    path = os.path.join(OUT, "soups", f"soup-{side}-{seed}.rle")
    if not os.path.exists(path):
        s = (seed * 2654435761 + 1) & 0xFFFFFFFF or 1
        rows = []
        for _ in range(side):
            row = []
            for _ in range(side):
                s ^= (s << 13) & 0xFFFFFFFF
                s ^= s >> 17
                s ^= (s << 5) & 0xFFFFFFFF
                row.append("o" if s & 0x10000 else "b")
            rows.append("".join(row))
        with open(path, "w", newline="\n") as f:
            f.write(f"x = {side}, y = {side}, rule = B3/S23\n")
            body = "$".join(rows) + "!"
            for i in range(0, len(body), 70):
                f.write(body[i : i + 70] + "\n")
    return path


def fingerprint(path):
    f = subprocess.run([HARNESS, "fingerprint", "--pattern", path], capture_output=True, text=True, timeout=3600)
    m = re.search(r"population (\d+) bbox (\S+) hash (\S+)", f.stdout + f.stderr)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def golly_case(pat, rule, gens, timeout, force_rule):
    """Golly's fastest configuration: (seconds, 'algo step', fingerprint).

    The largest step is tried first; once a configuration has a time, a later one is cut off when it
    has run for twice that (it cannot be the fastest). A time under 30 ms is the difference of two
    process times of about 15 ms each: it is measured again as the median of 30 runs minus the median
    of 30 loads, taken in turns."""
    best = (None, "", None)
    steps = sorted({k for k in (10, (gens & -gens).bit_length() - 1) if gens % (1 << k) == 0} or {0}, reverse=True)
    found = rule_file(rule)
    folder = found[0] if found else RULES

    def base_of(algo):
        return [BGOLLY, "-q", "-q", "-a", algo, "-s", folder, "-M", "8000"] + (["-r", rule] if force_rule else [])

    # the generation to stop at
    stop = start_generation(pat) + gens
    for algo in golly_algos(rule):
        base = base_of(algo)
        load, out = run(base + ["-m", "0", pat], timeout)
        if load is None:
            continue
        for k in steps if algo != "QuickLife" else steps[-1:]:
            limit = timeout if best[0] is None else min(timeout, load + 2 * best[0] + 1)

            def once():
                t, _ = run(base + ["-m", str(stop), "-i", str(1 << k), pat], limit)
                return None if t is None else max(t - load, 1e-6)

            med, _ = median_runs(once)
            if med is not None and (best[0] is None or med < best[0]):
                best = (med, f"{algo} 2^{k}", (algo, k))
    if best[0] is None:
        return None, "", None
    algo, k = best[2]
    base = base_of(algo)
    if best[0] < 0.03:
        loads, fulls = [], []
        for _ in range(30):
            a, _ = run(base + ["-m", "0", pat], timeout)
            b, _ = run(base + ["-m", str(stop), "-i", str(1 << k), pat], timeout)
            if a is not None and b is not None:
                loads.append(a)
                fulls.append(b)
        if loads:
            best = (max(statistics.median(fulls) - statistics.median(loads), 1e-6), best[1], best[2])
    out_file = os.path.join(OUT, "golly-final." + ("rle" if algo == "QuickLife" else "mc"))
    if os.path.exists(out_file):
        os.remove(out_file)
    run(base + ["-m", str(stop), "-i", str(1 << k), "-o", out_file, pat], timeout)
    return best[0], best[1], fingerprint(out_file) if os.path.exists(out_file) else None


def golly_cached(cache, key, compute):
    """Golly's result for a case from the cache file, computed and appended when missing."""
    rows = {}
    if os.path.exists(cache):
        for line in open(cache, encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 8:
                rows[(f[0], f[1], f[2])] = (float(f[3]) if f[3] else None, f[4], (f[5], f[6], f[7]) if f[5] else None)
    k = (key[0], str(key[1]), key[2])
    if k in rows:
        return rows[k]
    g, cfg, fp = compute()
    with open(cache, "a", newline="\n", encoding="utf-8") as f:
        f.write("\t".join([k[0], k[1], k[2], repr(g) if g is not None else "", cfg] + list(fp or ("", "", ""))) + "\n")
    return g, cfg, fp


def ghl_case(pat, rule, gens, config, timeout):
    """(seconds, fingerprint, engines) of `examples/run.rs`."""
    rule_arg = rule
    found = rule_file(rule)
    if found and rule not in ("Hutton32", "Hutton32b"):
        rule_arg = found[1]
    t, out = run([RUN, pat, str(gens), "--rule", rule_arg, "--config", config], timeout)
    if t is None and out == "timeout":
        # the fingerprint visits every live cell, which a universe of 10^9 cells and more makes too
        # long: the time alone, the state not compared
        t, out = run([RUN, pat, str(gens), "--rule", rule_arg, "--config", config, "--no-state"], timeout)
        m = re.search(r"seconds (\S+) runs \d+ engines (\S*) \(no state\)", out) if t is not None else None
        return (float(m.group(1)), None, m.group(2) + " (no state)") if m else (None, None, "timeout")
    if t is None:
        return None, None, out[-120:]
    m = re.search(r"seconds (\S+) runs \d+ population (\d+) bbox (\S+) hash (\S+) engines (\S*)(.*)", out)
    if not m:
        return None, None, out[-120:]
    return float(m.group(1)), (m.group(2), m.group(3), m.group(4)), m.group(5) + (" " + m.group(6).strip() if m.group(6).strip() else "")


def main():
    suite = opt("--suite", os.path.join(HERE, "vs_golly_suite.tsv"))
    only = opt("--only", None)
    configs = opt("--ghl", "auto").split(",")
    timeout = float(opt("--timeout", "600"))
    out_path = opt("--out", os.path.join(OUT, "results.tsv"))
    cache = opt("--golly-cache", os.path.join(OUT, "golly.tsv"))
    golly_only = "--golly-only" in sys.argv
    if golly_only:
        configs = []
    os.makedirs(OUT, exist_ok=True)
    cases = []
    for line in open(suite, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            f = line.rstrip("\n").split("\t")
            cases.append((f[0], int(f[1]), f[2] if len(f) > 2 and f[2] else None))
    if only:
        cases = [c for c in cases if any(o in c[0] for o in only.split(","))]
    # the GPU's kernels of a rule with a rule file compile its network when first made, which takes
    # the shader compiler up to tens of seconds for networks of thousands of gates (the driver caches
    # the result): one untimed run per such rule first, so that the time limit of a case is not
    # spent compiling
    if any(c in ("gpu", "plain", "shared", "memo", "memo-host") for c in configs):
        warmed = set()
        for name, gens, rule_override in cases:
            pat = soup(*map(int, name.split(":")[1:])) if name.startswith("soup:") else os.path.join(PAT, name)
            rule = rule_override or rule_of(pat)
            found = rule_file(rule)
            if found is None or rule in warmed or rule in ("Hutton32", "Hutton32b"):
                continue
            warmed.add(rule)
            t, _ = run([RUN, pat, "256", "--rule", found[1], "--config", "gpu", "--max-runs", "1"], 900)
            print(f"warmed the GPU's kernels of {rule}" + (f" ({t:.1f} s)" if t is not None else " (failed)"), flush=True)
    rows = []
    print(f"{'pattern':<40} {'gens':>11} {'rule':<12} {'golly s':>9} {'golly config':<16} " + " ".join(f"{'ghl ' + c:>12} {'x':>6}" for c in configs) + "  state")
    for name, gens, rule_override in cases:
        if name.startswith("soup:"):
            _, side, seed = name.split(":")
            pat = soup(int(side), int(seed))
        else:
            pat = os.path.join(PAT, name)
        rule = rule_override or rule_of(pat)
        g, gcfg, gfp = golly_cached(cache, (name, gens, rule), lambda: golly_case(pat, rule, gens, timeout, rule_override is not None))
        ghl_limit = timeout if g is None else min(timeout, max(30.0, 100 * g))
        cells = []
        verdicts = []
        engines = []
        for c in configs:
            t, fp, eng = ghl_case(pat, rule, gens, c, ghl_limit)
            ratio = g / t if (g is not None and t) else float("nan")
            cells.append((t, ratio))
            verdicts.append("?" if fp is None or gfp is None else ("same" if tuple(fp) == tuple(gfp) else "DIFFERS"))
            engines.append(eng or "")
        gs = f"{g:9.4f}" if g is not None else "   failed"
        line = f"{name[:40]:<40} {gens:>11} {rule[:12]:<12} {gs} {gcfg:<16} " + " ".join((f"{t:12.4f} {r:6.2f}" if t is not None else f"{'failed':>12} {'':>6}") for t, r in cells) + "  " + ",".join(verdicts) + "  " + " | ".join(engines)
        print(line, flush=True)
        rows.append((name, gens, rule, g, gcfg, cells, verdicts, engines))
    with open(out_path, "w", newline="\n", encoding="utf-8") as f:
        f.write("pattern\tgenerations\trule\tgolly_s\tgolly_config\t" + "\t".join(f"ghl_{c}_s\tghl_{c}_x" for c in configs) + "\tstate\tengines\n")
        for name, gens, rule, g, gcfg, cells, verdicts, engines in rows:
            f.write(f"{name}\t{gens}\t{rule}\t{g if g is not None else ''}\t{gcfg}\t" + "\t".join(f"{t if t is not None else ''}\t{r:.3f}" for t, r in cells) + "\t" + ",".join(verdicts) + "\t" + " | ".join(engines) + "\n")
    if golly_only:
        return
    first = [(r[0], r[1], r[5][0]) for r in rows]
    lost = [(n, g, t, x) for n, g, (t, x) in first if not (x > 1.0)]
    won = len(first) - len(lost)
    print(f"\nGHL ({configs[0]}) is faster than Golly on {won} of {len(first)} cases.")
    for n, g, t, x in sorted(lost, key=lambda r: (r[3] if r[3] == r[3] else -1)):
        print(f"  slower: {n} for {g} generations: {x:.2f}x")
    if any("DIFFERS" in ",".join(r[6]) for r in rows):
        print("FINAL STATES DIFFER in: " + ", ".join(r[0] for r in rows if "DIFFERS" in ",".join(r[6])))


if __name__ == "__main__":
    main()
