"""Checks of paper.md after a build: the abstract's length, the balance of braces and of \\left/\\right
in every math span, the order of the equation numbers, and that every equation cited in the text
exists. Usage (from the repository's root): python check_math.py paper.md"""
import io
import re
import sys

s = io.open(sys.argv[1], encoding="utf-8").read()
abstract = re.search(r"\*\*Abstract\*\*(?:—|: )(.*)\n", s).group(1)
n = len(re.sub(r"\[\\\[\d+\\\]\]", "", abstract).split())
print("abstract:", n, "words")
assert n <= 250, n

body = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), s, flags=re.S)
body = re.sub(r"`[^`\n]*`", "``", body)
bad = 0
numbers = []
for no, line in enumerate(body.splitlines(), 1):
    spans = [line.strip("$")] if line.startswith("$$") else re.findall(r"\$([^$]*)\$", line)
    if line.startswith("$$"):
        assert line.endswith("$$") and line.count("$") == 4, f"{no}: a display equation is one line between $$"
        m = re.search(r"\\qquad \((\d+)\)\$\$$", line)
        assert m, f"{no}: a display equation ends with its number"
        numbers.append(int(m.group(1)))
    for sp in spans:
        depth = 0
        for ch in sp:
            depth += ch == "{"
            depth -= ch == "}"
            if depth < 0:
                break
        if depth != 0:
            print(f"{no}: unbalanced braces in: {sp[:70]}")
            bad += 1
        if len(re.findall(r"\\left\b", sp)) != len(re.findall(r"\\right\b", sp)):
            print(f"{no}: \\left and \\right do not pair in: {sp[:70]}")
            bad += 1
        if sp.count("(") != sp.count(")") or sp.count("[") != sp.count("]"):
            print(f"{no}: unbalanced ( ) or [ ] in: {sp[:70]}")
            bad += 1
print("display equations:", numbers)
assert numbers == list(range(1, len(numbers) + 1)), "equation numbers are 1..n in order"
# equations cited in the prose: "(n)" not inside math, after the Formalization's own definitions
prose = re.sub(r"\$[^$]*\$", "", chr(10).join(l for l in body.splitlines() if not l.startswith("$$")))
cited = sorted({int(x) for x in re.findall(r"(?<![\w$])\((\d{1,2})\)(?!\$)", prose)})
print("equation numbers cited in the text:", cited)
missing = [c for c in cited if c not in numbers]
assert not missing, f"cited but not defined: {missing}"
print("math spans with problems:", bad)
assert bad == 0
