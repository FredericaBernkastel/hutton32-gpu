"""Apply a patch file to paper_src.md. Directives, each on a line of its own:

  @@@ REPLACE <prefix>              the one line that starts with <prefix> becomes the block below
  @@@ BEFORE <prefix>               the block below, and a blank line, go before that line
  @@@ RANGE <prefix> ||| <prefix>   the lines from the first prefix to the next line with the second
                                    one, inclusive, become the block below
  @@@ END

Every prefix must match exactly one line (the second of a RANGE: the first match after the start).
Usage: python apply_patch.py patch.txt"""
import io
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_src.md")
lines = io.open(SRC, encoding="utf-8").read().split("\n")
patch = io.open(sys.argv[1], encoding="utf-8").read().split("\n")


def find(prefix, start=0, unique=True):
    hits = [i for i in range(start, len(lines)) if lines[i].startswith(prefix)]
    assert hits, f"no line starts with: {prefix[:70]!r}"
    assert not unique or len(hits) == 1, f"{len(hits)} lines start with: {prefix[:70]!r}"
    return hits[0]


ops, cur = [], None
for ln in patch:
    if ln.startswith("@@@ "):
        if cur:
            ops.append(cur)
        kind, _, arg = ln[4:].partition(" ")
        cur = None if kind == "END" else [kind, arg, []]
    elif cur is not None:
        cur[2].append(ln)
if cur:
    ops.append(cur)

for kind, arg, block in ops:
    while block and not block[-1].strip():
        block.pop()
    while block and not block[0].strip():
        block.pop(0)
    if kind == "REPLACE":
        i = find(arg)
        lines[i:i + 1] = block
    elif kind == "BEFORE":
        i = find(arg)
        lines[i:i] = block + [""]
    elif kind == "RANGE":
        a, b = (x.strip() for x in arg.split("|||"))
        i = find(a)
        j = find(b, i + 1, unique=False)
        lines[i:j + 1] = block
    else:
        raise SystemExit(f"unknown directive {kind}")
    print(f"{kind:8} {arg[:60]}")
io.open(SRC, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
print(len(ops), "operations applied")
