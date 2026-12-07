Where a rule's gate network outruns its lookups, per platform, on the rule's real patterns (E4): the
measurement behind the default forms of the networks GHL embeds. The defaults only: every form is
overridable per universe (Config::cpu_form, gpu_form, network_on; Rule::with_forms).

Commands (2026-12-07, release build of ghl at the state of this log; the display held on, the timer
at 1 ms, the other sessions holding their builds; per-second CPU load in circuits-vs-lut-load.csv,
45 % on average, most of it the engine's own threads in the engine part):

  python research/tools/circuits_vs_lut.py --part gpu                    # 800 s
  python research/tools/circuits_vs_lut.py --part cpu                    # 398 s
  python research/tools/circuits_vs_lut.py --part engine --group circuits   # 148 s
  python research/tools/circuits_vs_lut.py --part engine --group tables     # 1069 s
  python research/tools/circuits_vs_lut.py --part tsv
  python ghl/src/rule/generated/emit_tables.py                           # the index from the TSV

Files: circuits-vs-lut.tsv (a row per rule: geometric means over its real patterns, the spread of
the single patterns, the decisions and their reasons, what decided them), circuits-vs-lut-patterns.tsv
(a row per rule and pattern at engine level), circuits-vs-lut-{gpu,cpu,engine}.txt (the commands and
their output), *-progress.txt (one line per rule or pattern).

Rules: the 4 canonical circuits, the 38 candidate table and tree networks (the MarBlocks ones keyed by
their @TREE), and B3/S23 with the 8 other Life-like rules of the evaluation suite (compiled network,
adder tree, LUT). Patterns: every real pattern of a rule (bench-xl, research/patterns, Golly's
Patterns; copies of one file counted once; 51 of the runs read Golly's install folder, later runs read
the repository's copies in research/patterns/golly-5.1), those Golly takes over 5 s for 65,536 generations left
out unless a rule has no other, at most 6 a rule spread over sizes (4 on the GPU and the CPU core).
105 patterns. MRM, Worm-complement and the B0 rules of the suite have none: their defaults are not
decided by real content and stay what they were.

Parts: the GPU's dense kernels on 4096^2 cells, plain and shared-tile, each pattern repeated over the
grid, and uniform random states (the worst case, reported, never deciding); one CPU core on 1024^2
cells (compiled network, adder tree or interpreted network, LUT and tree cell by cell); the engine on
the CPU alone, 65,536 generations of each pattern, lookups on 2x2 base tiles against the compiled
network on 8x8 tiles and the CPU's tiles (16x16, Life-like) and the adder tree. A run over 120 s
counts as 120 s where another form finished (HPP-demo's lookups); a pattern no form finished in
time (Evoloop, SDSR-Loop) does not decide.

Decisions: the form of least geometric mean cost over the real patterns. An engine run under 10 ms
in every form does not count (49 of the 113 runs: the engine's overhead, not the rule's cost; a rule
with no longer run is a tie on the CPU). A tie, a cost within the platform's noise band (5 % on the
GPU's kernels, timed in strides of 0.2 s, best of three; 20 % for whole engine runs, this machine's
noise), keeps what ran before: the table networks lookups on the CPU and the network on the GPU,
the canonical circuits their networks, Life-like rules the adder tree. A default changes only on
evidence beyond the noise. (That a network's cost does not depend on content, an argument for ties
to go to the network, does not hold here: per core, random states slow the compiled networks of
Evoloop and SDSR-Loop threefold and some others by 10 to 40 %, and the per-cell LUT only where it is
megabytes, Hutton32b, LifeHistory.) The GPU over its plain and its shared-tile kernel both: the plain kernel alone is bound
by memory for Life-like rules (all forms 1.44e12 cell-updates/s), and the largest networks lose the
shared-tile kernel's occupancy (Devore 1.33x on the plain kernel, 0.59x on the shared-tile one).

Correctness: every form agrees with every other after 8 generations on the GPU and 4 on the CPU core,
on every content; at engine level the final states of all forms are equal, and equal to Golly 5.1's
(bench-xl's cache) wherever it has them.

What it shows:
  - the GPU: the network outran the LUT or tree kernel for 33 of 38 table and tree networks (up to
    40x, Blocks_and_Walls on the shared-tile kernel 1279x), lost for the five largest (Devore 0.88x,
    Perrier 0.72x, Tempesti 0.32x, WWEJ3 0.17x, MarBlocks5-OT-2x2-minimal 0.18x); the canonical
    circuits 4.2 to 7.6x; Life-like rules: the compiled networks tie the adder tree for B3/S23 and
    outrun it by 6 to 16 % for B36/S23, B3678/S34678 and B1357/S1357, all far ahead of the LUT.
  - the CPU, engine level: the compiled network outran 2x2 lookups beyond the noise for 5 of 38 table
    and tree networks (MarBlocks-3/5-rep 13-16x, HPP 9.1x, Circle 2.4x, LifeHistory 1.8x) and for
    the canonical circuits 1.2 to 1.9x (Hutton32 1.18x, a tie that keeps its circuit); it lost beyond
    the noise for 18 (1.3 to 5.9x), tied for 4, 7 had runs under 10 ms only (ties), 4 no real run;
    Life-like rules keep the adder tree (1.2 to 2.2x ahead of the compiled network: the adder is
    inlined, the compiled networks are called through a pointer).
  - why the network wins by 10 to 30x per core and loses at engine level for loops, worms and
    WireWorldMarked: at engine level both configurations are won by the HashLife recursion (the run's
    engines are Host for both, the worms' network run aside, which the CPU's tiles won), so the rule
    is evaluated only for the leaves the memo misses. On 2x2 base tiles a leaf is a 4x4 window, and the
    sparse, repeating content of these patterns has few distinct ones; on 8x8 base tiles a leaf is a
    16x16 window stepped 4 generations, 64 times the cells and far more distinct windows to miss. The
    per-cell advantage of the network applies to a small share of the run. (The share itself was not
    measured here.)
  - one core, kernel level, the geometric means over the real patterns: the compiled networks run 1.5
    to 28x faster than the same networks interpreted, and 2.4x (MarBlocks5-OT-2x2-minimal) to 64x
    (WireWorld) faster than the faster of the LUT and the tree cell by cell (cpu_compiled over
    cpu_lut or cpu_tree, the 40 networks with real patterns).
  - the random columns are no worst case for the kernels: the grid steps on through the timed strides
    (it is not reset), and the CPU core's kernel, as the engine's, skips a word of 64 cells whose
    neighbourhood is empty. Uniform random states of MarBlocks5-OT and MarBlocks3-OT die out within
    64 generations (to 0 cells of 52,000 and 44,000 on 256^2), WWEJ3's to 40 cells, so their rate is
    mostly the skip (16x, 2x, 3x their patterns'); Evoloop's and SDSR-Loop's leave some 1.4 % of
    junk spread over the whole grid, which no word escapes, where their repeated patterns keep empty
    margins (3x slower). Checked with run.exe's populations at 1, 64 and 1024 generations.
  - content flips the choice: the least and the greatest pattern ratio straddle 1 for several rules on
    the CPU (circuits-vs-lut-patterns.tsv; Hutton32 0.82-4.7 over all its runs, Codd 0.51-1.43, HPP
    0.93-89, WireWorld 0.88-26, B3/S23 0.64-1.8) and for 4 on the GPU (Banks-IV, CompParticles,
    Devore, Perrier): the defaults are geometric means, a caller who knows the content chooses
    otherwise (Config::cpu_form, gpu_form).

Result: 36 networks embedded (33 table and tree, 3 Life-like: B36/S23, B3678/S34678, B1357/S1357 on
the GPU), besides the 4 canonical circuits; 5 table networks and 8 Life-like ones lost on both
platforms and are not embedded.
