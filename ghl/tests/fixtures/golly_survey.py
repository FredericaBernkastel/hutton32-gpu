"""A suite for vs_golly.py from the patterns that come with Golly.

usage: python ghl/tests/fixtures/golly_survey.py [--out FILE] [--gens N[,N..]] [FOLDER ..]

Walks the folders of Golly's `Patterns` directory (by default those whose rules GHL runs: Life,
HashLife, Life-Like, Loops, Self-Rep, Other-Rules, Turmites, Patersons-Worms, WireWorld) and writes
one line per pattern and generation count: `absolute path<TAB>generations`. A pattern is kept when
it is RLE or macrocell (not gzipped, not MCell) and its rule is B/S notation without the
non-totalistic extensions, one of the von Neumann family that Golly builds in, or a rule file of
Golly's `Rules` folder or of research/rules.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
GOLLY = os.path.dirname(os.environ.get("BGOLLY") or r"C:\Program Files\golly-5.1-win-64bit\bgolly.exe")
FOLDERS = ["Life", "HashLife", "Life-Like", "Loops", "Self-Rep", "Other-Rules", "Turmites", "Patersons-Worms", "WireWorld"]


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
            if i > 2000:
                break
    return "B3/S23"


def supported(rule):
    r = rule.split(":")[0]
    if r != rule:
        return False  # a bounded grid
    if re.fullmatch(r"(?i)life|b[0-8]*/s[0-8]*[hv]?|[0-8]*/[0-8]*", r):
        return True
    if r.lower() in ("hutton32", "nobili32", "hutton32b", "jvn29"):
        return True
    for d in (os.path.join(GOLLY, "Rules"), os.path.join(ROOT, "research", "rules")):
        for ext in (".rule", ".table", ".tree"):
            if os.path.exists(os.path.join(d, r + ext)):
                return True
    return False


def main():
    out = opt("--out", os.path.join(ROOT, "research", "out", "vs_golly", "survey.tsv"))
    gens = [int(g) for g in opt("--gens", "4096,1048576").split(",")]
    folders = sys.argv[1:] or FOLDERS
    rows, skipped = [], {}
    for folder in folders:
        for base, _, files in os.walk(os.path.join(GOLLY, "Patterns", folder)):
            for name in sorted(files):
                if not name.lower().endswith((".rle", ".mc")):
                    continue
                path = os.path.join(base, name)
                rule = rule_of(path)
                if not supported(rule):
                    skipped[rule] = skipped.get(rule, 0) + 1
                    continue
                for g in gens:
                    rows.append(f"{path}\t{g}\t")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="\n", encoding="utf-8") as f:
        f.write("# patterns of Golly's distribution (golly_survey.py)\n" + "\n".join(rows) + "\n")
    print(f"{len(rows)} cases to {out}")
    if skipped:
        print("rules left out: " + ", ".join(f"{r} ({n})" for r, n in sorted(skipped.items(), key=lambda x: -x[1])[:30]))


main()
