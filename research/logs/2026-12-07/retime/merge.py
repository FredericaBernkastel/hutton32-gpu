"""Join the two halves of bench-xl (bench-xl-1.tsv, bench-xl-2.tsv) into bench-xl.tsv, in the order of
ghl/tests/fixtures/bench_xl.tsv, asserting that every case appears once.

    python research/logs/2026-12-07/retime/merge.py
"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
order = [l.rstrip("\n").split("\t")[:2] for l in io.open(os.path.join(ROOT, "ghl", "tests", "fixtures", "bench_xl.tsv"), encoding="utf-8-sig")
         if l.strip() and not l.startswith("#")]
header, rows = None, {}
for half in ("bench-xl-1.tsv", "bench-xl-2.tsv"):
    lines = [l.rstrip("\n") for l in io.open(os.path.join(HERE, half), encoding="utf-8") if l.strip()]
    h = lines[0]
    assert header in (None, h), "the halves have the same columns"
    header = h
    for l in lines[1:]:
        f = l.split("\t")
        key = (f[0], f[1])
        assert key not in rows, f"case twice: {key}"
        rows[key] = l
missing = [tuple(k) for k in order if tuple(k) not in rows]
extra = set(rows) - {tuple(k) for k in order}
assert not missing and not extra, (missing[:5], list(extra)[:5])
with io.open(os.path.join(HERE, "bench-xl.tsv"), "w", encoding="utf-8", newline="\n") as f:
    f.write(header + "\n")
    for k in order:
        f.write(rows[tuple(k)] + "\n")
print(f"bench-xl.tsv: {len(order)} cases")
