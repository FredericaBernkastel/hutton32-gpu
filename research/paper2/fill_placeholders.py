"""Fill the placeholders of paper_src.md. The table of circuits is generated from the netlist files;
every other number below was checked against the logs (check_numbers.py checks them again in
paper.md). The abstract may not exceed 250 words."""
import io
import os
import re

ROOT = r"C:\git\rust\hutton32-gpu"
P = os.path.join(ROOT, "research", "paper2", "paper_src.md")
s = io.open(P, encoding="utf-8").read()


def put(key, text):
    global s
    tag = "{" + key + "}"
    assert s.count(tag) == 1, (key, s.count(tag))
    s = s.replace(tag, text.strip("\n"))


def words(t):
    return len(re.sub(r"\[@\w+\]", "", t).split())


ABSTRACT = (
    "Golly's HashLife advances cellular automata whose content recurs by memoizing the future of quadtree nodes, "
    "but content that does not recur defeats it, while engines that step every cell exploit none. The faster approach "
    "depends on the content and the length of the run, and can change within a run. We present GHL, an exact simulator for the "
    "radius-1 rules of Golly's HashLife family that does not predict the winner: it races a depth-first HashLife recursion against "
    "plain-cell engines started from one state and keeps the first to finish. Rules given as Golly tables are compiled into gate "
    "networks, checked on every neighbourhood and evaluated bit-sliced; four rules of 29 and 32 states take 129 to 825 gates. Plain "
    "cells run on sparse CPU tiles that step only where something changed, and on GPU active tiles that advance 16 generations per dispatch "
    "in workgroup memory, skip exactly the tiles whose surroundings repeat, and are dispatched over light-cone regions computed in "
    "advance, so no dispatch waits for a read-back. On one desktop computer, against Golly 5.1 at its best, GHL is faster on all "
    "56 cases of a benchmark suite, by a median of 2.3 times on the CPU alone and 3.3 times with the GPU in the race, at least ten "
    "times faster on 18 cases and over 1,000 times faster on large dense universes whose content never repeats. On the CPU alone it "
    "is faster on 234 of 247 patterns distributed with Golly. Every final state equals Golly's."
)
assert words(ABSTRACT) <= 250, words(ABSTRACT)
put("ABSTRACT", ABSTRACT)

put("FIG1_CAPTION", """
**Fig. 1.** GHL at a glance. The strip on top defines the terms used below: the universe as a quadtree of tiles, a run as a race of three exact engines that the first to finish ends, the memo of the HashLife recursion, plain cells on the CPU and on the GPU, and the rule as a circuit. (1) Six universes of the evaluation as cells, named by their files. (2) The rule as a circuit: a network of Hutton32b written by hand and optimised, 367 gates, drawn in full while it evaluates 32 cells of [`squares.rle`](research/patterns/misc/squares.rle), and the adder tree of Life below it (further optimisation gives the 318 gates of Table {T:circuits}). (3) The memo: `squares.rle` cut into tiles, the same cells as tile IDs, one memo entry and the memo table slot by slot, with the atlas in which the GPU memo table of Section X-B advances missed windows; and the light cone, by which the host knows which tiles each dispatch on the GPU must step, on the suite's 256×256 Life soup. (4) The GPU's active tiles in one epoch of 32 dispatches of 16 generations of `squares.rle`: the tiles each dispatch steps and the rectangles the dispatches cover. (5) Why a floor: the measured rates of brute force, of a table probe and of an insert give the cost of a probe in cell-updates and with it the smallest window whose hit saves more than a probe costs, the floor of Section V; beside them, a comparison with Golly 5.1. Panels 1, 2, 3 and 5 are drawn by [`ghl_diagram.py`](research/tools/ghl_diagram.py) from the measurement harness's data and logs, with which the data GHL's library writes ([`overview.rs`](ghl/examples/overview.rs)) agree key by key; the light cone and panel 4 come from [`figdata.rs`](ghl/examples/figdata.rs), which checks them against the engines' own counters and the GPU's final state against the host's. Nothing in the figure is drawn by hand; [`fig_overview.py`](research/tools/fig_overview.py) draws it.
""")

# the circuits GHL embeds, read from their netlist files
NET = os.path.join(ROOT, "ghl", "src", "rule", "generated")
REF = {"JvN29": "jvn29", "Hutton32b": "hutton32b", "Hutton32": "hutton32", "Nobili32": "nobili32"}
rows = []
for f in ("jvn29.netlist", "hutton32b.netlist", "hutton32.netlist", "nobili32.netlist"):
    head = io.open(os.path.join(NET, f), encoding="utf-8").read().splitlines()[:3]
    m = re.match(r"# (\S+) \((\d+) states, (\w+), (\d+) transitions\)", head[0])
    k = re.search(r"Checked against the table on (\d+) neighbourhoods \(all of them\)", head[1])
    g = re.search(r"(\d+) gates \(AND (\d+), OR (\d+), XOR (\d+), NOT (\d+)\), depth (\d+)", head[2])
    assert m and k and g, head
    rule, states, trans = m.group(1), int(m.group(2)), int(m.group(4))
    checked = int(k.group(1))
    assert checked == states ** 5
    src = "optimised from a network written by hand" if "the netlist" in head[0] else "compiled from its table"
    space = "2^{25}" if checked == 1 << 25 else f"{states}^{{5}}"
    rows.append(f"| {rule} [@{REF[rule]}] | {states} | {trans} | {src} | **{g.group(1)}** | {g.group(2)}, {g.group(3)}, {g.group(4)}, {g.group(5)} | {g.group(6)} | all ${space}$ = {checked:,} |")
put("TABLE_CIRCUITS", "**TABLE {T:circuits}.** The circuits GHL embeds, read from their netlist files; each equals its rule's table on every neighbourhood\n\n"
    "| Rule | States | Transitions | Built | Gates | AND, OR, XOR, NOT | Depth | Neighbourhoods checked |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))

put("FIG_GPU_CAPTION", """
**Fig. 2.** What the GPU costs. Random soups of growing side stepped on the GPU alone ([`gpubench.rs`](ghl/examples/gpubench.rs)): the time per generation of the plain kernel, which advances the whole grid one generation per dispatch, and of the active tiles, which advance tiles of 64×48 cells 16 generations per dispatch, for Life (left) and Hutton32 (right), with the latency of one dispatch chained in a compute pass (dashed). Drawn by [`fig_results.py`](research/tools/fig_results.py) from [`ghl-gpubench.txt`](research/logs/2026-11-29/ghl-gpubench.txt).
""")

put("TABLE_SETS", """
**TABLE {T:sets}.** The benchmark sets

| Set | Size | Rules | Generations per run | Shown in |
|---|---|---|---|---|
| the suite, [`vs_golly_suite.tsv`](ghl/tests/fixtures/vs_golly_suite.tsv) | 56 cases of 31 patterns and 7 random soups | Hutton32, Hutton32b, Nobili32, JvN29; Life and 8 other Life-like rules | 1,024 to 4,311,744,512 | Figs. 3, 4 |
| Golly's collection, [`golly_survey.py`](ghl/tests/fixtures/golly_survey.py) | 256 patterns, 247 finished by both programs | every rule of 9 of Golly's pattern folders that GHL reads | 65,536 | Figs. 3, 5 |
| rule files, [`rule_oracle.py`](ghl/tests/fixtures/rule_oracle.py) | 252 files: 36 for the specification, 150 random, Golly's 62, 4 of von Neumann's family | every neighbourhood and symmetry Golly offers | 40, from two soups | Section IV-D |
| GPU kernels, [`gpubench.rs`](ghl/examples/gpubench.rs) | random soups of 7 sides, $64^{2}$ to $8192^{2}$ cells, × 2 kernels | Life, Hutton32 | 256, the best of three runs after one warm-up | Fig. 2 |
""")

put("FIG_SUITE_CAPTION", """
**Fig. 4.** GHL against Golly 5.1 at its best on the 56 cases of the suite: for each case (pattern, rule, run length), the ratio of Golly's time to GHL's with the CPU alone (ring) and with the GPU in the race (dot), coloured by the engine that finished first, and Golly's own time. Drawn by [`fig_results.py`](research/tools/fig_results.py) from [`ghl-vs-golly-suite.tsv`](research/logs/2026-11-29/ghl-vs-golly-suite.tsv), [`ghl-gpu-vs-golly-suite.tsv`](research/logs/2026-11-29/ghl-gpu-vs-golly-suite.tsv) and [`ghl-jvn29-vs-golly.tsv`](research/logs/2026-11-29/ghl-jvn29-vs-golly.tsv), which also record every final-state comparison.
""")

put("SUITE_PARAGRAPHS", """
Fig. 4 gives every case. With the CPU alone GHL is faster than Golly on all 56, by a median factor of 2.3 and never less than 1.1; with the GPU in the race it is faster on all 56 as well, by a median factor of 3.3, and at least ten times faster on 18. With the GPU in the race its active tiles finished first in 24 cases, the recursion in 31, and the CPU's tiles in one, a B0/S soup that settles into period two at once and is finished on the tiles after four generations (Algorithm 1, line 4).

The 18 cases at ten times or more are of three kinds, and in all of them the GPU's active tiles finished first. Seven are random soups, where blocks rarely recur and Golly's best is QuickLife: 13 to 147 times. Nine are patterns of the 29- and 32-state rules (the Hutton32 replicator, the 32×32 movie, `squares.rle` and `chaotic.rle`, and JvN29's small self-replicator and partial constructor), run for 4,096 to 262,144 generations: 12 to 29 times. Two are the dense ROMs of 2.3 and 9.5 million cells, whose content does not repeat within the run: 65 times with the CPU alone, and 1,024 and 2,042 times with the GPU. Long runs, of $2^{20}$ generations and more, go to the recursion, 1.4 to 6.3 times faster than Golly's HashLife or its built-in algorithm. Of the nine patterns run at several lengths, three were won by the GPU's tiles in short runs and by the recursion in long ones, and none went back to plain cells as the run grew.
""")

put("FIG_COLLECTION_CAPTION", """
**Fig. 5.** The patterns that come with Golly, 65,536 generations each, GHL on the CPU alone against Golly at its best: one dot per pattern, Golly's time across and the ratio up, coloured by the engine that finished first; the key names the losses. Drawn by [`fig_results.py`](research/tools/fig_results.py) from [`ghl-vs-golly-collection.tsv`](research/logs/2026-11-29/ghl-vs-golly-collection.tsv).
""")

put("COLLECTION_PARAGRAPH", """
Fig. 5 widens the comparison to the patterns that come with Golly: every pattern of its folders whose rule GHL reads, 256 in all, each run for 65,536 generations with the CPU alone. Both programs finished 247, and GHL was faster on 234 of them, by a median factor of 2.1. The recursion finished first on 212, the CPU's tiles on 18 and the events on 17, the turmites among them. The largest gains are on two rules with B0 and without S8, which Golly's HashLife refuses and its QuickLife runs without memoization, while GHL's recursion memoizes them as alternating rules: 2,376 and 5,506 times. Of the 13 patterns GHL lost, eight take Golly under two milliseconds, where the fixed costs of a run decide (counting the universe, loading the tiles, starting a second thread); three are small patterns under other Life-like rules, a spaceship among them, whose few active cells the CPU's tiles step in strips 64 cells wide, where QuickLife's smaller units follow them more closely; and two are at parity, Langton's ant at 0.93 and the Hutton32 replicator at 0.97.
""")

put("TABLE_ABLATION", """
**TABLE {T:ablation}.** What each element of the GPU's engine is worth, on the case where it mattered: the build before the element against the build with it (from the measurements recorded in [`implementation.md`](implementation.md), Section 9)

| Element (Section VI-C) | Case | Without | With |
|---|---|---|---|
| flags: tiles whose surroundings repeat are skipped | soup 2048×2048, B3/S23, 4,096 generations | 125.7 ms (whole grid, one generation per dispatch) | 86.5 ms |
| light-cone regions | the same soup | 86.5 ms | 35.7 ms |
| lists of the tiles to step | soup 256×256, B3/S23, 65,536 generations | 2.52 s | 0.166 s |
| edge strips | `squares.rle`, the Hutton32 replicator, the 32×32 movie; 65,536 generations | 0.236, 0.794, 0.636 s | 0.175, 0.530, 0.447 s |
| narrow tiles, 64×48 cells instead of 192×32 | the Hutton32 replicator, 65,536 generations | 0.534 s | 0.331 s |
| a variant for $k = 12$ | the Hutton32 replicator, 65,536 generations | 0.331 s | 0.253 s |
| a record of 32 bytes per epoch | `mosquito5.mc`, $2^{20}$ generations, GPU in the race | 1.07 s | 0.45 s |
| base tiles scattered into the grid on the GPU | uploading `lotr1.ANSI-1M.rle`, 148,221 base tiles | 48 ms | 11.8 ms |
| polling for the cancel flag | `codon4-auto-retract.rle`, 65,536 generations, GPU in the race | 49 ms | 35 ms |
""")

put("TABLE_REPRODUCE", """
**TABLE {T:reproduce}.** One command per result (from the repository's root; `--out FILE` writes a log)

| Result | Commands |
|---|---|
| Fig. 1 | `cargo run --release -p ghl --example figdata`; `cargo run --release -p ghl --example overview -- --out research/out/overview_ghl.json`; `python research/tools/fig_overview.py` |
| Fig. 2 | `cargo run --release -p ghl --example gpubench`; `python research/tools/fig_results.py` |
| Fig. 3 | `python ghl/tests/fixtures/vs_golly.py --suite ghl/tests/fixtures/vs_golly_runlength.tsv --ghl gpu,auto,host,tiles,shared --timeout 150`, the same with `vs_golly_runlength_4m.tsv` and `--ghl tiles,shared`; `python research/tools/fig_overview.py` |
| Fig. 4 | `python ghl/tests/fixtures/vs_golly.py --ghl auto,auto4` and `--ghl gpu`; for the JvN29 cases `--only Self-Rep/JvN --ghl auto,gpu`; `python research/tools/fig_results.py` |
| Fig. 5 | `python ghl/tests/fixtures/golly_survey.py --out S.tsv`; `python ghl/tests/fixtures/vs_golly.py --suite S.tsv --ghl auto`; `python research/tools/fig_results.py` |
| Table I | the netlist files in [`generated/`](ghl/src/rule/generated/); `cargo run --release -p ruletable2netlist -- RULE --seconds S --out DIR` |
| Section IV-D | `python ghl/tests/fixtures/rule_oracle.py` |
""")

left = re.findall(r"\{[A-Z][A-Z0-9_]*\}", s.replace("{REFERENCES}", ""))
assert not left, left
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("filled; abstract", words(ABSTRACT), "words")
