"""Point Sections 1-9 of implementation.md at Section 10 for what they cite of the first paper.

'paper Table XXII' -> 'Table XXII (§10)', 'paper Tables XXVII and XXVIII' -> 'Tables XXVII and
XXVIII (§10)', likewise for sections, algorithms and equations; a Roman-numbered table without
'paper' gets the same mark (implementation.md numbers none of its own). Prints every change.
Usage: python refs_to_s10.py IMPLEMENTATION
"""
import io
import re
import sys

path = sys.argv[1]
s = io.open(path, encoding="utf-8").read()
head, tail = s.split("## 10. The first design", 1)

R = r"[IVXL]+"
SEC = rf"{R}(?:-[A-Z])?"
patterns = [
    # tables, one or several
    rf"(?:[Pp]aper )?(Tables? {R}(?:(?:, | and | to |–){R})*)",
    # sections of the paper (Roman, optionally with a letter)
    rf"(?:[Pp]aper )(Sections? {SEC}(?:(?:, | and | to |–){SEC})*)",
    rf"(?<![\w.])(Sections? {R}-[A-Z](?:(?:, | and | to |–){SEC})*)",
    # algorithms and equations
    r"(?:[Pp]aper )?(Algorithms? \d(?:(?:–| and |, )\d)*)",
    r"(?:[Pp]aper )?(equations? \(\d\)(?:(?:–| and |, )\(\d\))*)",
]
changes = []


def mark(m):
    whole, core = m.group(0), m.group(1)
    rest = head[m.end():m.end() + 8]
    if rest.startswith(" (§10)"):
        return whole
    new = core + " (§10)"
    changes.append((whole, new))
    return new


for p in patterns:
    head = re.sub(p, mark, head)
# 'paper eq. 7'
head, n = re.subn(r"paper eq\. 7", "equation (7) (§10)", head)
if n:
    changes.append(("paper eq. 7", "equation (7) (§10)"))
io.open(path, "w", encoding="utf-8", newline="\n").write(head + "## 10. The first design" + tail)
for a, b in changes:
    print(f"{a!r:45} -> {b!r}")
print(len(changes), "changes")
