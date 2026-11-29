"""Link the pattern files named in paper_src.md (paper convention: every file named is a link) and
make two rows of the ablation table say exactly what was measured (implementation.md, Section 9)."""
import io
import re

P = r"C:\git\rust\hutton32-gpu\research\paper2\paper_src.md"
s = io.open(P, encoding="utf-8").read()

LINKS = {
    "squares.rle": "research/patterns/misc/squares.rle",
    "chaotic.rle": "research/patterns/misc/chaotic.rle",
    "mosquito5.mc": "research/patterns/life/mosquito5.mc",
    "lotr1.ANSI-1M.rle": "research/patterns/misc/extra/lotr1.ANSI-1M.rle",
    "codon4-auto-retract.rle": "research/patterns/Self-Rep/JvN/codon4-auto-retract.rle",
    "vs_golly_runlength_4m.tsv": "ghl/tests/fixtures/vs_golly_runlength_4m.tsv",
}
parts = re.split(r"(```.*?```)", s, flags=re.S)
n = 0
for i in range(0, len(parts), 2):
    for name, path in LINKS.items():
        pat = r"(?<!\[)`" + re.escape(name) + r"`(?!\])"
        parts[i], k = re.subn(pat, f"[`{name}`]({path})", parts[i])
        n += k
s = "".join(parts)
print("links added:", n)


def sub(a, b):
    global s
    assert s.count(a) == 1, (a[:80], s.count(a))
    s = s.replace(a, b)


sub("| flags: tiles whose surroundings repeat are skipped | soup 2048×2048, B3/S23, 4,096 generations | 125.7 ms (whole grid, one generation per dispatch) | 86.5 ms |",
    "| the tile kernel with flags: 16 generations per dispatch, tiles whose surroundings repeat skipped, one rectangle per epoch | soup 2048×2048, B3/S23, 4,096 generations | 125.7 ms (the plain kernel: the whole grid, one generation per dispatch) | 86.5 ms |")
sub("| light-cone regions | the same soup | 86.5 ms | 35.7 ms |",
    "| light-cone regions, and the grid uploaded directly | the same soup | 86.5 ms | 35.7 ms |")
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("ablation rows edited")
