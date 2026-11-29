"""Update three lines of the memory index (MEMORY.md) to the memories' new content."""
import io

P = r"C:\Users\bernkastel\.claude\projects\C--git-rust-hutton32-gpu\memory\MEMORY.md"
s = io.open(P, encoding="utf-8").read()
for a, b in [
    ("- [Paper rule scope](paper-rule-scope.md) — GHL general over Golly HashLife rules; evaluation = Life + Hutton32(b) only",
     "- [Paper rule scope](paper-rule-scope.md) — GHL general over Golly HashLife rules; evaluation = von Neumann family + 9 Life-like rules (56 cases) + Golly's collection"),
    ("- [Paper build pipeline](paper-build-pipeline.md) — paper.md is generated from paper_src.md by scripts in a temp scratchpad (may vanish); verify before editing",
     "- [Paper build pipeline](paper-build-pipeline.md) — paper.md is generated from research/paper2/paper_src.md (git-ignored) by build_paper.py + reflink.py; checks beside it"),
    ("state: 45/45, 13 at ≥10× with GPU (median 3.5×); limits of plain cells",
     "state: 56/56 both configs, 18 at ≥10× with GPU (median 3.3×), collection 234/247; limits of plain cells"),
]:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("index updated")
