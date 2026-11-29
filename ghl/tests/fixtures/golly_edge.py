"""Golly on the edge cases of `benches/stages.rs` (`-- edge`): its time by the method of paper Table XXII
(research/tools/head2head.py: no output, the load-only time subtracted, the median of runs adding up
to a second, at most five) and the fingerprint of its final state (research's `ca-research
fingerprint`, the same fingerprint as `ghl::Universe::fingerprint`).

usage: python ghl/tests/fixtures/golly_edge.py <generations>:<step log2>:<pattern file> ...
       [--rule RULE] [--algo ALGO] [--rules DIR]

Golly's HashLife refuses B0 rules without S8 ("B0-not-Smax rules are not allowed in HashLife"): run
those with --algo QuickLife. Golly 5.1's RuleLoader reads `.rule` files only: wrap a `.table` as
`@RULE <name>` and `@TABLE` before passing its folder with --rules.
"""
import os
import re
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "research", "tools", "head2head.py")
src = open(SRC, encoding="utf-8").read().rstrip()
assert src.endswith("main()")
h2h = types.ModuleType("h2h")
h2h.__file__ = SRC
exec(compile(src[: -len("main()")], SRC, "exec"), h2h.__dict__)
HARNESS = os.path.join(ROOT, "research", "target", "release", "ca-research")
if os.path.exists(HARNESS + ".exe"):
    HARNESS += ".exe"


def opt(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return v
    return default


def main():
    rule = opt("--rule", None)
    algo = opt("--algo", None)
    rules = opt("--rules", h2h.RULES)
    # QuickLife writes no macrocells
    out = os.path.join(ROOT, "research", "out", "edge", "golly-final." + ("rle" if algo == "QuickLife" else "mc"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"{'pattern':<44} {'gens':>11} {'load s':>8} {'golly s':>9} {'runs':>4}  final state")
    for spec in sys.argv[1:]:
        gens, k, pat = spec.split(":", 2)
        r = rule or h2h.rule_of(pat)
        a = algo or h2h.golly_algo(r)
        base = [h2h.BGOLLY, "-q", "-q", "-a", a, "-s", rules, "-M", "8000"] + (["-r", rule] if rule else [])
        load, _ = h2h.timed(base + ["-m", "0", pat], 3600)

        def once():
            t, _ = h2h.timed(base + ["-m", gens, "-i", str(1 << int(k)), pat], 3600)
            return None if t is None else max(t - load, 0.0)

        med, n = h2h.repeat(once, 1.0, 5)
        if os.path.exists(out):
            os.remove(out)
        h2h.timed(base + ["-m", gens, "-i", str(1 << int(k)), "-o", out, pat], 3600)
        f = subprocess.run([HARNESS, "fingerprint", "--pattern", out], capture_output=True, text=True, timeout=3600)
        m = re.search(r"population (\d+) bbox (\S+) hash (\S+)", f.stdout + f.stderr)
        fp = f"population {m.group(1)} bbox {m.group(2)} hash {m.group(3)}" if m else f"no fingerprint: {(f.stdout + f.stderr).strip()[:120]}"
        ms = f"{med:9.4f}" if med is not None else "  timeout"
        print(f"{os.path.basename(pat):<44} {gens:>11} {load:8.3f} {ms} {n:>4}  {fp}", flush=True)


main()
