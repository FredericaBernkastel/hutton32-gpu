"""bench-xl: a suite of 512 cases for ghl/tests/fixtures/vs_golly.py from every pattern we know.

    python research/tools/bench_xl_suite.py [--golly DIR] [--golly-old DIR] [--out FILE] [--cases N]

The patterns: those of Golly 5.1's Patterns folder (the folders of Golly's HashLife family: Life,
HashLife, Life-Like, Loops, Self-Rep, Other-Rules, Turmites, Patersons-Worms, WireWorld), those of
research/patterns, and those of an older Golly's Patterns folder (Golly 3.2 here, with folders of
its own: Banks, Blocks_and_Walls, Codd, Devore, Hutton32, WWEJ3, particles). A pattern counts once,
by content; a gzipped one is read decompressed. Kept are RLE and macrocell files whose rule GHL and
Golly both run unbounded: B/S notation (or S/B) without the non-totalistic extensions (H and V
suffixes allowed), the von Neumann family built into Golly, or a rule file of research/rules,
research/rules/golly-3.2 or Golly 5.1's Rules folder.

Patterns found only in the older Golly are copied to research/patterns/golly-3.2 (decompressed),
and Golly 5.1's gzipped ones not already in research/patterns are decompressed to
research/out/bench-xl/, so that both programs read the same plain file.

The cases: every pattern for 65,536 generations (as Golly's collection was measured), and, to reach
N cases (default 512), a second run length for one pattern after another, taken from the rules in
turn (the rule with the fewest patterns first): 2^20 generations where Golly finished the pattern's
65,536 in under half a second (a cached time in research/out/vs_golly/collection-cache.tsv), 4,096
otherwise. Written as `pattern<TAB>generations` (a path relative to research/patterns, or absolute).
"""
import argparse
import gzip
import hashlib
import os
import re
import shutil
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PAT = os.path.join(ROOT, "research", "patterns")
FOLDERS = ["Life", "HashLife", "Life-Like", "Loops", "Self-Rep", "Other-Rules", "Turmites", "Patersons-Worms", "WireWorld"]
OLD_FOLDERS = FOLDERS + ["Banks", "Blocks_and_Walls", "Codd", "Devore", "Hutton32", "WWEJ3", "particles"]


def read(path):
    raw = open(path, "rb").read()
    if path.lower().endswith(".gz"):
        try:
            raw = gzip.decompress(raw)
        except OSError:
            return None
    return raw


def rule_of(raw):
    """The rule of a pattern, read as vs_golly.py reads it."""
    for line in raw.decode("latin-1").splitlines()[:2000]:
        m = re.match(r"#R\s*(\S+)", line) or re.match(r"x\s*=.*rule\s*=\s*(\S+)", line)
        if m:
            return m.group(1)
        if re.match(r"x\s*=", line) or line.startswith((".", "*", "$")):
            return "B3/S23"
        if line.strip() and not line.startswith(("#", "[M2]")):
            break
    return "Hutton32b"


def rule_dirs(golly):
    return [os.path.join(ROOT, "research", "rules"), os.path.join(ROOT, "research", "rules", "golly-3.2"), os.path.join(golly, "Rules")]


def family(rule, dirs):
    """'life-like', 'von Neumann', 'table', 'tree' or None (not run by both programs)."""
    r = rule.split(":")[0]
    if r != rule:
        return None  # a bounded grid
    if re.fullmatch(r"(?i)life|b[0-8]*/s[0-8]*[hv]?|s[0-8]*/b[0-8]*[hv]?|[0-8]*/[0-8]*[hv]?", r):
        return "life-like"
    if r.lower() in ("hutton32", "nobili32", "hutton32b", "jvn29"):
        return "von Neumann"
    for d in dirs:
        p = os.path.join(d, r + ".rule")
        if os.path.exists(p):
            text = open(p, encoding="latin-1").read()
            t, s = text.find("\n@TABLE"), text.find("\n@TREE")
            return "table" if t >= 0 and (s < 0 or t < s) else "tree"
        for ext in (".table", ".tree"):
            if os.path.exists(os.path.join(d, r + ext)):
                return ext[1:]
    return None


def walk(top, folders):
    for folder in folders:
        for base, _, files in os.walk(os.path.join(top, folder)):
            for name in sorted(files):
                if name.lower().endswith((".rle", ".mc", ".rle.gz", ".mc.gz")):
                    yield os.path.join(base, name), os.path.relpath(os.path.join(base, name), top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golly", default=os.path.dirname(os.environ.get("BGOLLY") or r"C:\Program Files\golly-5.1-win-64bit\bgolly.exe"))
    ap.add_argument("--golly-old", default=r"D:\Program Files\golly-3.2-win")
    ap.add_argument("--out", default=os.path.join(ROOT, "ghl", "tests", "fixtures", "bench_xl.tsv"))
    ap.add_argument("--cases", type=int, default=512)
    a = ap.parse_args()
    dirs = rule_dirs(a.golly)
    seen = {}  # content hash -> (suite path, rule, family)
    skipped = defaultdict(int)
    local = {}  # content hash -> path relative to research/patterns
    for base, _, files in os.walk(PAT):
        for name in files:
            if name.lower().endswith((".rle", ".mc")):
                p = os.path.join(base, name)
                local.setdefault(hashlib.sha1(open(p, "rb").read()).hexdigest(), os.path.relpath(p, PAT))

    def add(raw, suite_path):
        h = hashlib.sha1(raw).hexdigest()
        if h in seen:
            return
        rule = rule_of(raw)
        fam = family(rule, dirs)
        if fam is None:
            skipped[rule.split(":")[0][:40]] += 1
            return
        seen[h] = (suite_path, rule, fam)

    # Golly 5.1 first: its plain files by absolute path, as Golly's collection was measured
    for path, rel in walk(os.path.join(a.golly, "Patterns"), FOLDERS):
        raw = read(path)
        if raw is None:
            continue
        h = hashlib.sha1(raw).hexdigest()
        if not path.lower().endswith(".gz"):
            add(raw, path)
        elif h in local:
            add(raw, local[h].replace(os.sep, "/"))
        else:
            out = os.path.join(ROOT, "research", "out", "bench-xl", rel[: -len(".gz")])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            open(out, "wb").write(raw)
            add(raw, out)
    # research/patterns
    for h, rel in sorted(local.items(), key=lambda x: x[1]):
        add(open(os.path.join(PAT, rel), "rb").read(), rel.replace(os.sep, "/"))
    # the older Golly: copied into research/patterns/golly-3.2
    if os.path.isdir(os.path.join(a.golly_old, "Patterns")):
        for path, rel in walk(os.path.join(a.golly_old, "Patterns"), OLD_FOLDERS):
            raw = read(path)
            if raw is None or hashlib.sha1(raw).hexdigest() in seen:
                continue
            fam = family(rule_of(raw), dirs)
            if fam is None:
                add(raw, path)  # counts it as skipped
                continue
            dst_rel = os.path.join("golly-3.2", rel[: -len(".gz")] if rel.lower().endswith(".gz") else rel)
            dst = os.path.join(PAT, dst_rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst):
                open(dst, "wb").write(raw)
            add(raw, dst_rel.replace(os.sep, "/"))
    pats = sorted(seen.values(), key=lambda v: v[0].lower())
    # Golly's cached times of the collection, for the second run length
    golly = {}
    cache = os.path.join(ROOT, "research", "out", "vs_golly", "collection-cache.tsv")
    if os.path.exists(cache):
        for line in open(cache, encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            if len(f) > 3 and f[1] == "65536" and f[3]:
                golly[f[0]] = float(f[3])
    cases = [(p, 65536) for p, _, _ in pats]
    by_rule = defaultdict(list)
    for p, rule, fam in pats:
        key = "Life" if fam == "life-like" and rule.upper() in ("B3/S23", "LIFE") else rule
        by_rule[key].append(p)
    order = sorted(by_rule, key=lambda r: (len(by_rule[r]), r.lower()))
    taken = defaultdict(int)
    while len(cases) < a.cases:
        grew = False
        for r in order:
            if len(cases) >= a.cases:
                break
            if taken[r] < len(by_rule[r]):
                p = by_rule[r][taken[r]]
                taken[r] += 1
                cases.append((p, 1 << 20 if golly.get(p, 1e9) < 0.5 else 4096))
                grew = True
        if not grew:
            break
    with open(a.out, "w", newline="\n", encoding="utf-8") as f:
        f.write("# bench-xl: research/tools/bench_xl_suite.py; every pattern known here whose rule both programs run, for 65,536 generations, and a second run length for some\n")
        for p, g in cases:
            f.write(f"{p}\t{g}\n")
    fams = defaultdict(int)
    for _, _, fam in pats:
        fams[fam] += 1
    print(f"{len(pats)} patterns ({dict(fams)}), {len(by_rule)} rules; {len(cases)} cases to {a.out}")
    print(f"second run lengths: {sum(1 for c in cases[len(pats):] if c[1] == 1 << 20)} of 2^20, {sum(1 for c in cases[len(pats):] if c[1] == 4096)} of 4,096")
    print("left out (rule: patterns): " + ", ".join(f"{r} ({n})" for r, n in sorted(skipped.items(), key=lambda x: -x[1])[:20]))


if __name__ == "__main__":
    main()
