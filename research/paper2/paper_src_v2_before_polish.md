# GHL: Racing HashLife Against Bit-Sliced Plain-Cell Engines for Exact Cellular Automata on the CPU and GPU

*[Author names, affiliations and contact details: to be supplied by the authors.]*

![GHL at a glance](research/figures/ghl_overview.svg)

**Fig. 1.** GHL at a glance. The strip on top defines the terms used below: the universe as a quadtree of tiles, a run as a race of three exact engines that the first to finish ends, the memo of the HashLife recursion, plain cells on the CPU and on the GPU, and the rule as a circuit. (1) Six universes of the evaluation as cells, named by their files. (2) The rule as a circuit: a network of Hutton32b written by hand and optimised, 367 gates, drawn in full while it evaluates 32 cells of [`squares.rle`](research/patterns/misc/squares.rle), and the adder tree of Life below it (further optimisation gives the 318 gates of Table {T:circuits}). (3) The memo of the host's recursion, from a run of the engine: [`squares.rle`](research/patterns/misc/squares.rle) as the quadtree it holds, with the tiles that one step of 8 generations had to compute marked; a node that this step missed, as IDs and as a memo entry; the tables of the memo, slot by slot; the windows that missed, stepped in registers at the floor; and the light cone, by which the host knows which tiles each dispatch on the GPU must step, on five cells that grow without end under the rule Life without death. (4) The GPU's active tiles on 2 × 2 Unit Life Cells in one epoch of 32 dispatches of 16 generations: how many dispatches stepped each tile; one workgroup's 16 generations as the kernel runs them, lane by lane; and the GPU of the evaluation machine as a block diagram, with the bandwidth measured on every link and the plain kernel at the limit of the memory bus. (5) Why a floor: the rates of brute force, of a table probe and of an insert, all measured on the GPU, give the cost of a probe in cell-updates and with it the smallest window whose hit saves more than a probe costs, the floor of the memo table on the GPU of Section X-B; beside them, GHL against Golly 5.1 on twelve cases, Golly in its fastest configuration except on one row that times its HashLife on the soup. Four cases are not in the suite of Section VIII: the ROM's first period, its second period alone, and two sparse universes of 2,304 copies. Golly wins only the ROM's second period, against GHL on the CPU alone (0.13×): its memo already holds the first period, while the plain cells that win GHL's race step it again. Panels 1, 2 and 5 and the cells of panel 3 are drawn by [`ghl_diagram.py`](research/tools/ghl_diagram.py) from the measurement harness's data and logs, with which the data GHL's library writes ([`overview.rs`](ghl/examples/overview.rs)) agree key by key. The quadtree, the memo's requests and tables, the floor windows, the light cone and panel 4's tiles come from [`figdata.rs`](ghl/examples/figdata.rs), which checks them against the engines' own counters and the GPU's final state against the host's; the bandwidths from [`cmd_mem.rs`](research/src/cmd_mem.rs); panel 4 is drawn by [`fig_gpu_tiles.py`](research/tools/fig_gpu_tiles.py). Nothing in the figure is drawn by hand; [`fig_overview.py`](research/tools/fig_overview.py) draws it.

**Abstract**—Golly's HashLife advances cellular automata whose content recurs by memoizing the future of quadtree nodes, but content that does not recur defeats it, while engines that step every cell exploit none. The faster approach depends on the content and the length of the run, and can change within a run. We present GHL, an exact simulator for the radius-1 rules of Golly's HashLife family that does not predict the winner: it races a depth-first HashLife recursion against plain-cell engines started from one state and keeps the first to finish. Rules given as Golly tables are compiled into gate networks, checked on every neighbourhood and evaluated bit-sliced; four rules of 29 and 32 states take 129 to 825 gates. Plain cells run on sparse CPU tiles that step only where something changed, and on GPU active tiles that advance 16 generations per dispatch in workgroup memory, skip exactly the tiles whose surroundings repeat, and are dispatched over light-cone regions computed in advance, so no dispatch waits for a read-back. On one desktop computer, against Golly 5.1 at its best, GHL is faster on all 56 cases of a benchmark suite, by a median of 2.3 times on the CPU alone and 3.3 times with the GPU in the race, at least ten times faster on 18 cases and over 1,000 times faster on large dense universes whose content never repeats. On the CPU alone it is faster on 234 of 247 patterns distributed with Golly. Every final state equals Golly's.

**Index Terms**—Cellular automata, HashLife, memoization, GPU computing, bit slicing, algorithm portfolios, logic synthesis, von Neumann neighbourhood.

---

## I. Introduction

Cellular automata with a radius-1 neighbourhood support a long tradition of engineering. In Conway's Life, patterns range from logic gates to self-similar "metapixels" that emulate Life itself; von Neumann's 29-state automaton [@jvn29] was devised to reproduce itself, and its descendants Nobili32 [@nobili32] and Hutton32 [@hutton32], [@ruletables], and Hutton32b [@hutton32b] are the media of replicators, read-only memories, displays and processors of millions of cells. Golly [@golly] is the program these patterns are built and run in. Its HashLife [@gosper] represents a universe as a quadtree whose equal squares are one node and remembers, for every node, the centre of its square some generations ahead. Where content recurs in space and time this skips almost all the work: Golly advances an idle 32-state display of 612,717 cells by $2^{24}$ generations in 3.35 ms, $3.1 \cdot 10^{15}$ cell-updates/s.

Content that does not recur defeats memoization, because every node is new and its memo entry costs more than the cells it stands for. On every random soup of our suite, Golly's fastest configuration is not HashLife but QuickLife, its algorithm without memoization. On a 32-state ROM of $9.5 \cdot 10^{6}$ cells, 86 % of them live at the end of the run, whose content does not repeat within it, Golly's best configuration needs 266 s for 2,112 generations, $7.5 \cdot 10^{7}$ cell-updates/s. Engines that step every cell, which we call *plain-cell engines*, are at home on such content, above all on a GPU, but they cannot exploit recurrence and lose by orders of magnitude where HashLife wins.

Which kind of engine is faster depends on the content and on the length of the run, and it can change within one run: a circuit computes new content for a while and then idles, a soup settles into still lifes and gliders, a short run of a pattern is plain cells' and a long run of the same pattern is HashLife's. A simulator could try to predict the winner from statistics of the universe. We built such predictors, for the number of threads of the recursion and for an engine per region of the universe priced from the memo's counters, and none was right often enough: a wrong guess costs more than a right one saves. GHL therefore does not predict. It *races*: engines start from the same state on threads of their own, and the state of the first to finish is kept. Racing is safe because every engine is exact, its result bit-identical to stepping every cell by the rule, so that whichever finishes first has computed the answer. Racing has a price, since the engines share cores, caches and memory bandwidth, and the engines are built to keep it low: plain cells on the CPU run in earnest only where the content is new, and the GPU's engine never waits for the GPU inside a run, so it can be stopped within a fraction of a millisecond when it loses.

This paper makes five contributions.

1. **A race of exact engines** (Sections III and VII): a depth-first HashLife recursion, sparse tiles or events on the CPU, and active tiles on the GPU, started from one state, with rules that decide which engines join a run and how eagerly, and no prediction of the winner.
2. **Active tiles on the GPU** (Section VI-C): tiles of 64×48 cells advanced 16 generations per dispatch in workgroup memory, skipped exactly while their surroundings repeat with a period that divides 16, woken only by changes in the edge strips that face them, and dispatched over light-cone regions that the host computes in advance, so that an epoch of up to 1,024 dispatches is one submission and ends with a read of 32 bytes.
3. **Rules as bit-sliced gate networks** (Section IV): a compiler from Golly's rule tables to networks of AND, OR, XOR and NOT gates, checked against the table on every neighbourhood, which turns the four rules of von Neumann's family into networks of 129 to 825 gates evaluated on 256 cells per instruction on the CPU and 32 per word on the GPU; GHL's rule parsers agree with Golly's on all 252 rule files tested.
4. **A HashLife recursion organised around memory latency, and plain cells that step only what changed** (Sections V and VI): open-addressing tables per level with hashes beside the IDs, the lookups of a missed node prefetched together, floor windows brute-forced in vector registers; CPU tiles that step only strips of four rows that changed; events for rules without a network.
5. **An evaluation against Golly 5.1 at its best** (Sections VIII and IX): 56 cases under the four rules of von Neumann's family and nine Life-like rules, and the 247 patterns of Golly's own collection that both programs finished, with every final state compared, losses reported and their causes named.

Section II reviews related work. Section III gives an overview of GHL, Section IV its rule model, Section V the memo engine, Section VI the plain-cell engines and Section VII the race. Section VIII describes the evaluation, Section IX reports it, Section X discusses limitations, and Section XI concludes.

## II. Background and Related Work

### A. HashLife and Golly

Gosper's HashLife [@gosper] hash-conses a quadtree, so that equal squares are one node, and memoizes for each node of side $2s$ its centre of side $s$ advanced $s/2$ generations, obtained from nine overlapping sub-results of the level below and four more built from them. Golly [@golly] implements it twice: a generic HashLife for rule tables and trees with 2×2-cell leaves, and one for two-state rules whose leaves are 8×8 bit squares advanced through a 65,536-entry table. Golly also has QuickLife, a non-memoizing algorithm for Life-like rules that keeps two generations of each block and skips blocks that did not change, a built-in algorithm for von Neumann's 29-state rule and its 32-state extensions, and RuleLoader, which runs rule tables and trees through the generic HashLife. lifelib [@lifelib] stores 16×16 bit-plane leaves and advances them with SIMD instructions on one thread.

### B. Parallel and GPU HashLife

Rokicki sketched a level-by-level ("lockstep") order of the recursion in 2014 [@rokicki14] and observed in 2018 that no parallel HashLife had been seen to outperform a single-threaded one [@rokicki18]. LaForest [@laforest] used a 4×4 → 2×2 lookup table on a GPU and reported 1.18× over plain Life. gol_engines [@golengines] is the one measured parallel HashLife we found: work stealing on the CPU, for Life only, between below 1× and 31× depending on the pattern. GPU hash tables reach some $10^{9}$ operations per second out of cache [@awad], [@junger], [@mccoy], [@polak]; a memo table of block transitions in GPU memory is one of the engines we built and measured (Section X-B).

### C. Plain cells on GPUs

Bit-sliced Life kernels on GPUs reach $10^{12}$ to $10^{13}$ cell-updates/s [@fujita], [@dijkstra], and multi-state rules have been run on GPUs through WebGPU [@frankling]; von Neumann's automaton was simulated on a SIMD machine in 1989 [@signorini]. Advancing a block several steps in fast memory from a halo as wide as the steps, at the price of computing the halo redundantly, is the ghost-zone or overlapped time tiling of iterative stencil codes on GPUs [@meng], [@holewinski]; GHL's active tiles add to it an exact test of which blocks need stepping at all, and regions dispatched without reading anything back. Dispatch overheads of WebGPU, the API family GHL uses through wgpu, are characterised in [@maczan]. Convolution by FFT, used for continuous automata of large radius [@smoothlife], [@lenia], loses to direct kernels at radius 1 [@fftjulia], [@cudatorch].

### D. Activity

Simulating only what changes is old: event-driven ("selective trace") simulation of digital networks evaluates only the elements whose inputs changed [@ulrich], and QuickLife skips Life's blocks that repeat with period one or two [@golly]. GHL uses three forms: per strip of rows and per tile on the CPU, per cell for rules without a network, and per tile and dispatch on the GPU, where the test must be made by the GPU itself, from flags, without the host.

### E. Bit slicing and logic synthesis

Bit slicing evaluates a Boolean circuit on many independent inputs at once, one bit of each per lane of a machine word [@biham]. GHL's rule compiler draws on two-level minimisation of multiple-valued functions [@rudell], extraction of common divisors [@rajski], resubstitution with don't-cares [@mishchenko] guided by simulation [@lee], and restructuring by cuts as in ABC [@abc].

### F. Running several algorithms at once

Running several algorithms on one instance and keeping the first answer is an *algorithm portfolio* [@huberman], [@gomes]: where run times vary widely between algorithms and instances, the portfolio's expected time can be far below that of any member. GHL's engines suit this well, since their times on one universe differ by orders of magnitude in both directions and all give the same answer. Prediction instead of simulation is not available in general either: generations can be skipped in closed form only for additive rules [@robison] and for rules that decompose into linear ones [@moore], and predicting general automata is P-complete [@griffeath].

## III. Overview of GHL

GHL runs every rule of Golly's HashLife family: a deterministic function of a radius-1 neighbourhood (Moore, von Neumann, hexagonal or one-dimensional) over at most 256 states, given in B/S notation, as a rule table (`@TABLE`) or as a rule tree (`@TREE`). As in Golly's HashLife, an empty neighbourhood must stay empty; a rule whose empty neighbourhood gives birth (B0) is run, as Golly runs it, as one or two rules without B0 that alternate between even and odd generations. A cell occupies as many bit-planes as its states need bits: one for Life, five for the 32-state rules.

The state of a universe is a hash-consed quadtree over *base tiles*: squares of 8×8 cells for the 29- and 32-state rules, 16×16 for Life-like rules and 2×2 for rules without a gate network, each held as its bit-planes. Every engine takes this state and returns one; engines that keep the cells their own way (tiles on the CPU or GPU) convert to the quadtree only when something reads the state.

A rule is evaluated through its *gate network* where it has one (Section IV): a circuit of two-input gates that maps the bits of a neighbourhood to the bits of the next state, applied to 32 or 256 cells at once, one bit of each per lane. Life-like rules always have one, and the four rules of von Neumann's family come with compiled circuits; other tables can be compiled at run time, and a rule without a network is evaluated by table lookups or walks of the rule tree.

Algorithm 1 is a run of $T$ generations, the operation a caller asks for. It selects the engines that may finish first and races them (Section VII).

```
Algorithm 1  Advance the universe by T generations (a bulk run)
Input: the state S, a quadtree root; the rule R; T

 1  E <- { the HashLife recursion }                                     (Section V)
 2  if S suits plain cells (at most 2^18 places hold a base tile, and those tiles are few or mostly distinct):
 3      E <- E + { CPU tiles if R has a gate network, else events }     (Sections VI-A, VI-B)
 4      if S is small: run the CPU tiles 4 generations; if no tile is active any more, finish on them and return
 5  if a GPU is configured and 64 <= T <= 2^21 and S fits 256 MiB a buffer:
 6      unless S is wide content for plain cells: run the recursion alone for 1 ms; if it finished, return
 7      E <- E + { the GPU's active tiles }                              (Section VI-C)
 8  start every engine of E from S, each on threads of its own:
 9      plain cells on the CPU run at once where at most half of a generation's 16x16 blocks occurred in the
10      two generations before it, else only once the time passed is an eighth of their own estimated time
11  the first engine to finish raises a cancel flag; its state is kept, the others stop
```

Exactness rests on two facts. Every engine computes the rule's own function, checked against the rule table on every neighbourhood where the rule has a network and by the table itself where it has none. And every skip an engine makes, a memo hit or a tile not stepped, is justified by an equality of states that implies the equality of results; no hash is trusted without comparing what it stands for, and nothing is approximated.

## IV. Rules as Bit-Sliced Gate Networks

### A. Life-like rules

An outer-totalistic two-state rule depends only on a cell and the number of its live neighbours. Its network is an adder tree of 26 two-input operations that sums the eight neighbour bits of 32 cells into four-bit counts, from which the birth and survival sets are decoded. On the CPU the tiles of Section VI-A sum each row's three cells once and use the sums for the rows above and below.

### B. Rule tables compiled to circuits

`ruletable2netlist`, a Rust crate without dependencies outside the repository, compiles a Golly rule table to a netlist of NOT, AND, OR and XOR gates without a manual step. It reads the table format in full [@ruleformat]: the four neighbourhoods, up to 256 states, variables, bound variables (a variable that occurs more than once in a transition) and variables as the new state, every symmetry Golly offers including `permute`, and the comma-free form. A transition with bound variables stands for one transition per combination of their values and each of those for its images under the symmetries; where two images match a neighbourhood and copy different cells, the earlier applies, and the compiler orders them as Golly does.

The transitions are first simplified in the manner of multiple-valued two-level minimisation [@rudell]: a transition is removed if the later ones give the same state wherever it is the first to match, and a cell's set of states is widened where no result changes, each step checked on every neighbourhood it touches. The compiler also finds the rule's own rotational symmetry from the function, even when the table spells out every direction: centre states that turn into one another share one table, read through the centre's orientation, so that "an excited input from any side but the one I point at" becomes one signal. The network has one predicate per cell and set of states, from a Shannon expansion over the bits of the state; the conditions of the transitions are sums of products of those predicates, and divisors shared by many products are extracted and built once [@rajski]. The result is compared with the table on every neighbourhood when there are at most $2^{30}$ of them (all $2^{25}$ of a 32-state rule on the von Neumann neighbourhood take a fraction of a second at 64 neighbourhoods per machine word), and otherwise on four million random neighbourhoods and on neighbourhoods that match each transition or just miss it.

Where the check covers every neighbourhood, the network is then optimised for as long as allowed: resubstitution with observability don't-cares, guided by simulation on a sample of neighbourhoods [@mishchenko], [@lee], replaces a node by a constant, another node or one or two new gates wherever they agree on the neighbourhoods that matter, and a replacement is kept only if the whole network still equals the table on every neighbourhood; when no replacement helps, the network is rederived from a cover by cuts [@abc] and the search continues. Inverters are placed last, by choosing the polarity of each XOR's inputs. Table {T:circuits} lists the circuits GHL embeds, each read from its netlist file.

**TABLE {T:circuits}.** The circuits GHL embeds, read from their netlist files; each equals its rule's table on every neighbourhood

| Rule | States | Transitions | Built | Gates | AND, OR, XOR, NOT | Depth | Neighbourhoods checked |
|---|---|---|---|---|---|---|---|
| JvN29 [@jvn29] | 29 | 102 | compiled from its table | **129** | 55, 32, 25, 17 | 40 | all $29^{5}$ = 20,511,149 |
| Hutton32b [@hutton32b] | 32 | 315 | optimised from a network written by hand | **318** | 133, 98, 56, 31 | 57 | all $2^{25}$ = 33,554,432 |
| Hutton32 [@hutton32] | 32 | 296 | compiled from its table | **344** | 157, 77, 69, 41 | 81 | all $2^{25}$ = 33,554,432 |
| Nobili32 [@nobili32] | 32 | 158 | compiled from its table | **825** | 443, 281, 3, 98 | 34 | all $2^{25}$ = 33,554,432 |

JvN29 needs less than half of Hutton32b's gates: it has neither Hutton32b's crossing state nor its XNOR gate, and its 102 transitions simplify to 68. A rule file whose table equals one of these rules gets its circuit, recognised by the table's hash.

### C. Bit slicing on the CPU and the GPU

A network is applied to bit-planes: each gate updates 32 cells per operation on the GPU, one bit of each in a `u32` word per plane, and 256 cells on the CPU in AVX2 registers. GHL generates the GPU kernels as WGSL from the network, with the rule substituted before compilation, and runs the circuits on the CPU as compiled code for the canonical rules and through a small interpreter for any other network. A rule without a network runs on base tiles of 2×2 cells, as in Golly's generic HashLife: a missed 4×4 window is four table lookups or tree walks.

### D. Agreement with Golly

GHL's parsers for `.rule`, `.table` and `.tree` files were checked against the format's specification [@ruleformat] and, where the text leaves a point open, against Golly's loader [@golly], by running every file from random soups in Golly's RuleLoader and in GHL and comparing the final states, and by compiling every table and checking the netlist against Golly. The files were 36 written for points of the specification (every pair of neighbourhood and symmetry, bound variables, outputs of every kind, the first of two sections, unknown sections, comments and whitespace), 150 random tables, the 62 rule files that come with Golly and the four tables of von Neumann's family. All 252 agree with Golly, and so does the netlist of every rule given as a table.

## V. The Memo Engine

The memo engine is Gosper's recursion [@gosper] on the quadtree of base tiles, depth-first, on one thread, built around the cost that dominates it: the latency of memory, not instructions.

*Tables.* Each level has its own table, open addressing over node IDs with 32 bits of the node's hash beside each ID, at most half full, so that a probe reads one line of the table and a node only where the hash agrees. A node takes 32 bytes, its result beside its children; populations are counted on first use. When a node misses, the five nodes the first half-step builds and the four the second builds do not depend on one another, so their hashes are computed together and their table lines prefetched together before any is read. That alone cut the time of a 32-state counter's run by a third.

*The floor.* Below the level of twice a base tile nothing is memoized: a missed window of 16×16 cells of a 32-state rule, or of 32×32 cells of a Life-like rule, is advanced by the gate network in registers, one row per lane, five 256-bit registers for the 32-state window and four for the Life-like one, with shifts for the neighbours. The base tile is the smallest square whose advance from a window of twice its side is worth more cell-updates of brute force than one table probe costs. On a dense grid the same kernel advances $3.9 \cdot 10^{9}$ cell-updates/s for Hutton32b and $1.7 \cdot 10^{10}$ for Life on one core.

*Steps and memory.* A bulk run takes the largest power of two that fits as one HashLife step, as Golly's better configuration does on most patterns. The recursion cannot reclaim nodes in the middle of a step, so a step is abandoned once it has created as many nodes as the memory limit holds, and taken in shorter steps after the tables are rebuilt from the nodes reachable from the root.

*Threads.* The recursion can also run on several threads that share the tables for the length of a step, inserting by compare-and-swap on table slots and claiming result slots so that each result is computed once; its results are those of one thread, cell for cell. On four cores it shortens wide universes (a 65,536-generation run of the Hutton32 replicator from 2.84 s to 2.72 s, [`squares.rle`](research/patterns/misc/squares.rle) from 1.03 s to 0.82 s, the 32×32 movie from 1.91 s to 1.54 s) and lengthens narrow ones, whose requests wait for one another (a self-replicator's tape from 0.76 s to 1.69 s). None of three automatic choices we built and measured was right often enough to make it the default, so the caller decides.

## VI. Plain-Cell Engines

### A. Sparse tiles on the CPU

The CPU's plain cells keep the universe as tiles of 64×64 cells on bit-planes. A tile holds two states, the even and the odd generation, as QuickLife does: a generation is written over the state of two generations before and compared with it on the way. A tile whose state and inputs equal those of two generations ago produces what it produced then, which its other state already holds, so a tile is stepped again only if it or a neighbour's facing edge changed against two generations ago. What is still or has period two costs nothing, without being looked for, and the argument holds for the alternating rules of a B0 rule as well, since the rule of generation $t$ is that of generation $t - 2$. Within a stepped tile the same holds strip by strip: a tile is sixteen strips of four rows, one 256-bit register per plane, and a strip is stepped only if it, a strip beside it or the facing strip of a neighbouring tile changed. A small object that moves or turns costs its strips, not its tile. Tiles are created where a live edge reaches empty space, so the universe is unbounded, and many active tiles are stepped on every thread but one.

### B. Events for rules without a network

A rule without a network, a rule file as loaded, gets plain cells by events instead: one state per cell in a rectangle that grows along what moves, and in each generation only the cells whose neighbourhood changed in the one before are evaluated, by table lookup or tree walk. A turmite changes a cell or two per generation: on a turmite of Golly's collection (`Highway2074575.rle`), 65,536 generations take the events 8.4 ms, the recursion 115 ms and Golly 92 ms.

### C. Active tiles on the GPU

![What the GPU costs: latencies and time per generation by grid side](research/figures/fig_gpu.svg)

**Fig. 2.** What the GPU costs. Random soups of growing side stepped on the GPU alone ([`gpubench.rs`](ghl/examples/gpubench.rs)): the time per generation of the plain kernel, which advances the whole grid one generation per dispatch, and of the active tiles, which advance tiles of 64×48 cells 16 generations per dispatch, for Life (left) and Hutton32 (right), with the latency of one dispatch chained in a compute pass (dashed). Drawn by [`fig_results.py`](research/tools/fig_results.py) from [`ghl-gpubench.txt`](research/logs/2026-11-29/ghl-gpubench.txt).

The GPU's engine is designed around the measurement of Fig. 2: on the machine of the evaluation a dispatch chained after another in one compute pass costs about 3 µs whatever its size, a submission tens of microseconds and a dispatch with a read-back 127 µs, while the kernels themselves reach $2.0 \cdot 10^{12}$ cell-updates/s for Life and $7.6 \cdot 10^{11}$ for Hutton32. A plain kernel that advances the whole grid one generation per dispatch is therefore bound by latency up to about $256^{2}$ cells for Hutton32 and $1024^{2}$ for Life, and an engine that asked the GPU where the live cells are after every dispatch would wait for read-backs most of the time.

*The tile kernel.* A workgroup advances one tile of 64×48 cells (two words of 32 cells by 48 rows, for each bit-plane) by $k = 16$ generations in workgroup memory, from the tile and a halo of $k$ rows above and below and one word on either side: after $g$ generations only the cells $g$ or more away from the edge of the loaded block are correct, and the tile is $k$ away. Beside each of the two cell buffers the engine keeps a flag word per tile: bit 0 says that the tile's cells after the dispatch that wrote the buffer differ from those before it, bit 1 that a cell in it is live, and bits 2 to 5 that a change occurred in the strip of $k$ cells along its top, bottom, left or right edge.

*Skipping exactly.* A workgroup first reads the flags that the previous dispatch wrote for its tile and its eight neighbours, and if none shows a change that can reach it, it writes nothing and returns, carrying its own flag over as unchanged. The skip is exact. Let the dispatch read buffer $S$, holding generation $g$, and write buffer $D$, which holds generation $g - k$. No change in the tile and in the parts of its neighbours within $k$ cells of it between generations $g - k$ and $g$ means that everything that can reach the tile in $k$ generations is the same at $g$ as at $g - k$, so the tile at $g + k$ equals the tile at $g$, which equals the tile at $g - k$, which is what $D$ already holds. A tile is therefore skipped exactly while its surroundings repeat with a period that divides $k$: empty space, still lifes, the idle wires and clocks of a circuit. Because a change reaches only $k$ cells in $k$ generations, a tile wakes for a neighbour's change only if it happened in the strip that faces it, and for a neighbour at a corner only if both strips that meet at that corner changed, as every change in the corner square does. After anything that leaves the flags meaningless, such as an upload, one dispatch steps every tile it covers.

*Light-cone regions.* A skipped tile still costs its launch, so a dispatch should not cover tiles that nothing can have reached, and the engine should not need to ask the GPU where the cells are to know which those are. It does not need to: whatever the rule, a cell influences its neighbours at one cell per generation. If every cell that may be live at the start of an epoch lies in a box $B$, then after $j$ dispatches of $k$ generations every live cell, and every cell that differs from $k$ generations before, lies within $kj$ cells of $B$, and dispatch $j$, counted from zero, can change only tiles within $k(j + 1)$ cells of $B$. Dispatch $j$ covers exactly those tiles. The host computes all rectangles of an epoch before it records the pass; each dispatch takes its rectangle's origin from its own record in one uniform buffer and its extent from its workgroup counts. The invariant that makes this safe is that a tile outside the dispatched rectangle has both cell buffers empty and both flags zero: it holds after an upload, every dispatch keeps it because cells cannot leave the light cone, and it lets a tile at the rectangle's edge read its outer neighbours' flags as unchanged.

*Lists.* From 256 tiles in a rectangle, a dispatch goes in two. A scan, one invocation per tile, applies the wake test, carries the flags of idle tiles over and appends each tile to wake to a list while counting the workgroups of an indirect dispatch; the tile kernel is then dispatched over the list alone. wgpu validates indirect dispatches with a dispatch of its own unless told not to; the counts here are bounded by construction, so the validation is turned off. Where the rule keeps an empty neighbourhood empty at both parities, the kernel also skips the evaluation for a warp whose 32 words are all empty.

*Variants and epochs.* A tile is skipped while its surroundings repeat with a period that divides the dispatch's generations, and some circuits repeat with periods that divide 12 and not 16, so a kernel for $k = 12$ is compiled beside $k = 16$, together with the plain kernel restricted to the light cone, for content that is active everywhere. A run picks among them by trial: an epoch is now and then given to another variant, which takes over if it was 10 % faster; trials grow rarer while the best stays the best, and the plain kernel is tried only where nine tiles in ten changed. Algorithm 2 is one epoch. Epochs start at 512 generations, and at 128 in a race, so that a losing GPU stops soon. At the end of an epoch the GPU has kept its own record with atomics, the box of the tiles flagged in any dispatch and the changed and live tiles summed over them, and the host reads 32 bytes; the box is the next epoch's $B$. The grid is allocated with room for the rest of a short run or a few epochs (at most 256 MiB a buffer), zeroed by the device and never uploaded as a whole: the host packs the base tiles' words and a kernel scatters each row into its grid word, and tiles the cone has not reached are never dispatched, so room costs nothing per generation. A grid whose box comes within an epoch's reach of its edge is copied into a larger one on the GPU, and content whose box did not grow gets shorter epochs instead of a larger grid.

```
Algorithm 2  One epoch of the GPU's active tiles: n dispatches of k generations
Input: B, the box of the tiles flagged in the last epoch (every cell that may be live lies in it)

 1  for j = 0 .. n-1:  R_j <- the tiles within k(j+1) cells of B; write the record of dispatch j
    (origin of R_j, parity, force) into the uniform buffer                     # no GPU data is read
 2  record one compute pass per 1,024 dispatches and submit; for each j:
 3      if R_j has 256 tiles or more: scan R_j, list the tiles to wake, count an indirect dispatch
 4      for each tile t of R_j (of the list):
 5          wake(t) <- t changed in dispatch j-1, or a neighbour changed in the strip of k cells
                       facing t (both strips, for a neighbour at a corner)
 6          if not wake(t): keep the flag of t as unchanged; continue          # exact: D holds t already
 7          load t and its halo (k rows, one word) into workgroup memory; apply the network k times
 8          write t; flag(t) <- changed | live | changed per edge strip; add flag(t) to the record
 9  read the record (32 bytes): the box of flagged tiles is the next B; now and then try another variant
```

Section IX-B measures what each of these elements is worth.

## VII. The Race

Algorithm 1 races the engines. The recursion runs on its own thread; the CPU's tiles or events on the others; the GPU's active tiles on one more thread that records epochs, submits them and waits for each by polling, watching the cancel flag meanwhile, while the GPU computes. The first engine to finish raises the flag, and the others stop at their next check: the recursion between nodes, the tiles between batches of tiles, the GPU's thread while it waits for an epoch. The state of the winner is kept in its own form and converted to the quadtree only when something reads it.

Three rules keep the race cheap. First, plain cells take cache and memory traffic from the recursion, so they run in earnest only where they can win. The CPU's tiles remember the 16×16 blocks of two generations and look up those of the third: where at most half were seen before, as in a soup, they run at once on every thread but the recursion's; otherwise they wait until the time passed is an eighth of what they estimate they need for the rest, so that if the recursion finishes before, they never disturbed it, and if not, they lose an eighth of their time. Universes that go quiet within four generations are finished on the tiles before a second thread starts. Second, the GPU joins only runs of 64 to $2^{21}$ generations: shorter ones are over before an upload pays, and from $2^{21}$ generations on a dispatch's latency alone, about a microsecond per generation for a tile of Hutton32, loses to the memo. Third, the GPU joins after the recursion has run alone for a millisecond, unless the universe is wide content for plain cells, because many runs are over by then and the GPU then costs them nothing; and the CPU's tiles leave a core to the GPU's thread, without which that thread waits for a core between epochs and the GPU idles.

No engine is chosen by a model of its speed. The rules above decide only who may join and how eagerly, from facts that cost almost nothing to establish: the length of the run, the size of the universe, how many of its blocks are new.

![The race on one pattern, and every case against Golly](research/figures/fig_race.svg)

**Fig. 3.** The race on one pattern, and every case against Golly. Top: [`squares.rle`](research/patterns/misc/squares.rle) at each run length, its state taken from GHL's recursion, with Golly's time and the race's, the latter coloured by the engine that finished first; under it, on logarithmic scales, the time of each engine alone, of the race on the CPU alone (rings) and with the GPU in it (dots), and of Golly 5.1 at its best. At $2^{22}$ generations the cross marks the recursion running out of memory and the arrow Golly's time limit. Bottom left: time per generation of the GPU's two kernels on random soups of Hutton32 (Fig. 2 has both rules). Bottom right: Golly's time over GHL's for every case of the suite and every pattern of Golly's collection that both programs finished, one dot per case coloured by the engine that finished first, a bar at the median (Figs. 4 and 5 give the cases one by one). Drawn by [`fig_overview.py`](research/tools/fig_overview.py) from [`ghl-squares-runlength.tsv`](research/logs/2026-11-29/ghl-squares-runlength.tsv), [`ghl-gpubench.txt`](research/logs/2026-11-29/ghl-gpubench.txt) and the logs of Figs. 4 and 5; nothing in it is drawn by hand.

Fig. 3 shows a race at work on [`squares.rle`](research/patterns/misc/squares.rle), a Hutton32 circuit of 274,950 cells that computes the squares of the integers and shows them on a five-digit display, run for $2^{10}$ to $2^{22}$ generations. The circuit keeps computing new numbers, so HashLife has little to reuse: Golly's time grows with the run, from 11.6 ms for $2^{10}$ generations to 87 s for $2^{20}$. The GPU's active tiles are the fastest engine at every length and finish first in every race they join, so the race runs 2.0 to 30 times as fast as Golly. It takes 0.86 to 1.77 times as long as the GPU alone, the most in the shortest run, where the recursion first runs alone for a millisecond. On the CPU alone, the tiles overtake the recursion from $2^{18}$ generations on (5.9 s against 6.6 s, and 27 s against 39 s at $2^{20}$), yet the race keeps the recursion: most of the circuit's 16×16 blocks occurred in the generations before, so the tiles first wait for an eighth of their own estimate and then run beside the recursion on one core fewer. That is the price of admitting plain cells cautiously, paid here by up to a factor of 1.5. At $2^{22}$ generations the recursion runs out of memory: an allocation of 2 GiB fails and aborts the process, so neither race returns. This is a defect of the current build, which does not yet catch a failed allocation in the memo engine; the GPU's active tiles alone take 11.0 s and the CPU's tiles alone 128 s, while Golly did not finish within 150 s per configuration.

## VIII. Evaluation Methodology

*Machine.* All measurements were taken on one desktop computer: an Intel Core i5-6600K (four cores, no simultaneous multithreading) with 16 GB of memory and an NVIDIA GeForce RTX 5060 Ti, under Windows 11, with GHL's GPU code running on wgpu 30 over Vulkan.

*Baseline.* The baseline is Golly 5.1 [@golly], its command-line `bgolly` without rendering, at its best for each case: every algorithm that accepts the rule (HashLife and QuickLife for Life-like rules, the built-in algorithm for the von Neumann family, RuleLoader for rule files), each at two steps, $2^{10}$ generations and the largest power of two that divides the run, and the fastest of these configurations. Golly is timed without output, the time of loading alone subtracted, as the median of runs that add up to at least a second (at most five); a time under 30 ms is measured as the median of 30 runs minus the median of 30 loads, taken in turns. Golly runs on one core.

*GHL.* GHL runs in two configurations: the CPU alone (its default, in which the recursion races the CPU's tiles or events) and with the GPU in the race as a third engine. Each run starts from a fresh universe with a cold memo; making the universe and loading the pattern are not timed, as Golly's loading is not; the time of `Universe::step` is the median of runs that add up to a second (at most five). The recursion uses one core, the CPU's tiles the others.

*Correctness.* Every final state is compared with Golly's by fingerprint: population, bounding box and a hash of the cells.

*Benchmarks.* Table {T:sets} lists the four sets. The suite holds the patterns on which earlier versions of GHL were developed, at run lengths from 1,024 to $4.3 \cdot 10^{9}$ generations, and random soups of nine Life-like rules, five of them with B0; its eleven JvN29 cases were added after the others and measured in a separate session on the same day. The collection holds every pattern of Golly's own folders whose rule GHL reads, run for 65,536 generations each.

**TABLE {T:sets}.** The benchmark sets

| Set | Size | Rules | Generations per run | Shown in |
|---|---|---|---|---|
| the suite, [`vs_golly_suite.tsv`](ghl/tests/fixtures/vs_golly_suite.tsv) | 56 cases of 31 patterns and 7 random soups | Hutton32, Hutton32b, Nobili32, JvN29; Life and 8 other Life-like rules | 1,024 to 4,311,744,512 | Figs. 3, 4 |
| Golly's collection, [`golly_survey.py`](ghl/tests/fixtures/golly_survey.py) | 256 patterns, 247 finished by both programs | every rule of 9 of Golly's pattern folders that GHL reads | 65,536 | Figs. 3, 5 |
| rule files, [`rule_oracle.py`](ghl/tests/fixtures/rule_oracle.py) | 252 files: 36 for the specification, 150 random, Golly's 62, 4 of von Neumann's family | every neighbourhood and symmetry Golly offers | 40, from two soups | Section IV-D |
| GPU kernels, [`gpubench.rs`](ghl/examples/gpubench.rs) | random soups of 7 sides, $64^{2}$ to $8192^{2}$ cells, × 2 kernels | Life, Hutton32 | 256, the best of three runs after one warm-up | Fig. 2 |

## IX. Results

### A. Against Golly, case by case

![GHL against Golly 5.1 at its best, case by case](research/figures/fig_suite.svg)

**Fig. 4.** GHL against Golly 5.1 at its best on the 56 cases of the suite: for each case (pattern, rule, run length), the ratio of Golly's time to GHL's with the CPU alone (ring) and with the GPU in the race (dot), coloured by the engine that finished first, and Golly's own time. Drawn by [`fig_results.py`](research/tools/fig_results.py) from [`ghl-vs-golly-suite.tsv`](research/logs/2026-11-29/ghl-vs-golly-suite.tsv), [`ghl-gpu-vs-golly-suite.tsv`](research/logs/2026-11-29/ghl-gpu-vs-golly-suite.tsv) and [`ghl-jvn29-vs-golly.tsv`](research/logs/2026-11-29/ghl-jvn29-vs-golly.tsv), which also record every final-state comparison.

Fig. 4 gives every case. With the CPU alone GHL is faster than Golly on all 56, by a median factor of 2.3 and never less than 1.1; with the GPU in the race it is faster on all 56 as well, by a median factor of 3.3, and at least ten times faster on 18. With the GPU in the race its active tiles finished first in 24 cases, the recursion in 31, and the CPU's tiles in one, a B0/S soup that settles into period two at once and is finished on the tiles after four generations (Algorithm 1, line 4).

The 18 cases at ten times or more are of three kinds, and in all of them the GPU's active tiles finished first. Seven are random soups, where blocks rarely recur and Golly's best is QuickLife: 13 to 147 times. Nine are patterns of the 29- and 32-state rules (the Hutton32 replicator, the 32×32 movie, [`squares.rle`](research/patterns/misc/squares.rle) and [`chaotic.rle`](research/patterns/misc/chaotic.rle), and JvN29's small self-replicator and partial constructor), run for 4,096 to 262,144 generations: 12 to 29 times. Two are the dense ROMs of 2.3 and 9.5 million cells, whose content does not repeat within the run: 65 times with the CPU alone, and 1,024 and 2,042 times with the GPU. Long runs, of $2^{20}$ generations and more, go to the recursion, 1.4 to 6.3 times faster than Golly's HashLife or its built-in algorithm. Of the nine patterns run at several lengths, three were won by the GPU's tiles in short runs and by the recursion in long ones, and none went back to plain cells as the run grew.

![GHL against Golly 5.1 on the patterns that come with Golly](research/figures/fig_collection.svg)

**Fig. 5.** The patterns that come with Golly, 65,536 generations each, GHL on the CPU alone against Golly at its best: one dot per pattern, Golly's time across and the ratio up, coloured by the engine that finished first; the key names the losses. Drawn by [`fig_results.py`](research/tools/fig_results.py) from [`ghl-vs-golly-collection.tsv`](research/logs/2026-11-29/ghl-vs-golly-collection.tsv).

Fig. 5 widens the comparison to the patterns that come with Golly: every pattern of its folders whose rule GHL reads, 256 in all, each run for 65,536 generations with the CPU alone. Both programs finished 247, and GHL was faster on 234 of them, by a median factor of 2.1. The recursion finished first on 212, the CPU's tiles on 18 and the events on 17, the turmites among them. The largest gains are on two rules with B0 and without S8, which Golly's HashLife refuses and its QuickLife runs without memoization, while GHL's recursion memoizes them as alternating rules: 2,376 and 5,506 times. Of the 13 patterns GHL lost, eight take Golly under two milliseconds, where the fixed costs of a run decide (counting the universe, loading the tiles, starting a second thread); three are small patterns under other Life-like rules, a spaceship among them, whose few active cells the CPU's tiles step in strips 64 cells wide, where QuickLife's smaller units follow them more closely; and two are at parity, Langton's ant at 0.93 and the Hutton32 replicator at 0.97.

### B. What the GPU's design is worth

Table {T:ablation} isolates the elements of Section VI-C on the cases where each mattered: each row times the build before the element was added against the build with it, on the same day, with the GPU's engine alone unless the row says otherwise.

**TABLE {T:ablation}.** What each element of the GPU's engine is worth, on the case where it mattered: the build before the element against the build with it (from the measurements recorded in [`implementation.md`](implementation.md), Section 9)

| Element (Section VI-C) | Case | Without | With |
|---|---|---|---|
| the tile kernel with flags: 16 generations per dispatch, tiles whose surroundings repeat skipped, one rectangle per epoch | soup 2048×2048, B3/S23, 4,096 generations | 125.7 ms (the plain kernel: the whole grid, one generation per dispatch) | 86.5 ms |
| light-cone regions, and the grid uploaded directly | the same soup | 86.5 ms | 35.7 ms |
| lists of the tiles to step | soup 256×256, B3/S23, 65,536 generations | 2.52 s | 0.166 s |
| edge strips | [`squares.rle`](research/patterns/misc/squares.rle), the Hutton32 replicator, the 32×32 movie; 65,536 generations | 0.236, 0.794, 0.636 s | 0.175, 0.530, 0.447 s |
| narrow tiles, 64×48 cells instead of 192×32 | the Hutton32 replicator, 65,536 generations | 0.534 s | 0.331 s |
| a variant for $k = 12$ | the Hutton32 replicator, 65,536 generations | 0.331 s | 0.253 s |
| a record of 32 bytes per epoch | [`mosquito5.mc`](research/patterns/life/mosquito5.mc), $2^{20}$ generations, GPU in the race | 1.07 s | 0.45 s |
| base tiles scattered into the grid on the GPU | uploading [`lotr1.ANSI-1M.rle`](research/patterns/misc/extra/lotr1.ANSI-1M.rle), 148,221 base tiles | 48 ms | 11.8 ms |
| polling for the cancel flag | [`codon4-auto-retract.rle`](research/patterns/Self-Rep/JvN/codon4-auto-retract.rle), 65,536 generations, GPU in the race | 49 ms | 35 ms |

The flags removed the stepping of empty margin but still launched it; the light cone removed the launches. The lists matter where activity is scattered over a wide rectangle, as a soup's gliders spread over 33,000 cells across. Edge strips matter in circuits, whose changes are mostly signals running inside wires, far from a tile's edge. Narrow tiles spread a little activity over more of the GPU's 36 multiprocessors: a workgroup runs on one multiprocessor, so a wide tile puts sixteen warps' sixteen generations on one of them, one after another. Reading 32 bytes instead of every tile's flags matters because the host's recursion runs beside the GPU's thread in the race.

## X. Discussion

### A. Where ten times Golly is not reached

The cases in which GHL is less than ten times faster than Golly fall into four groups, and in none of them would faster plain cells help much. *Runs of $2^{20}$ generations and more* belong to HashLife: Golly's best configuration is its own HashLife or built-in algorithm, and the recursion beats it by 1.4 to 6.3 times; the GPU joins the runs of $2^{20}$ generations and loses them, and does not join longer ones. A memo engine faster than the host's recursion is what would move these. Running the recursion on four threads is no such engine yet: in the race on the CPU it made four cases of the suite faster, by up to 1.29 times, and fourteen slower, down to 0.44 times. *Runs that are short anyway*, a few milliseconds or less in Golly: a submission and a read-back alone take 0.16 ms, so ten times Golly would leave the GPU almost no time. *Small universes with little activity*: a few tiles step sixteen generations of a several-hundred-gate circuit one after another, with a scan, a launch and a wait between dispatches, about 2.5 µs per generation whatever the GPU's width; Golly needs 4.4 µs per generation on a 32-state counter of this kind. *A soup's gliders over a long run*: the light cone's rectangle spans every glider, 33,000 cells across, and every dispatch scans it; the recursion wins there. A list of active tiles carried from dispatch to dispatch, instead of a rectangle scanned, would serve that last group.

### B. A memo table on the GPU

GHL also contains a memo engine on the GPU: tables of tile IDs in GPU memory with a lock-free claim protocol, a hit path that advances a grid of tile IDs by one probe per tile, and a level-synchronous recursion that resolves misses in waves of dispatches with an atlas of windows advanced by the tile kernel. It is exact, and on content whose table it has already learned its hit path is very fast. In the race it never helped. Measured from a cold start, learning included, its misses resolved on the GPU were 4 to 32 times slower than the same misses resolved on the host; a run that needs new content at every level gets nothing from a memo, and one that recurs is served well by the recursion on the host. It is not part of the race, and Section VI-C's plain cells are the GPU's contribution.

### C. Threats to validity

*Fairness.* Golly runs on one core and GHL on four, and with the GPU on a device Golly does not use. The CPU alone already uses the four cores, since the CPU's tiles run on all but the recursion's; the recursion itself is single-threaded in every result reported. The comparison is with the program that users run, at its best configuration per case, not with a parallel HashLife, of which none faster than a single-threaded one is known [@rokicki18].

*One machine.* All figures come from one computer. GPU latencies varied between sessions on the same day: a chained dispatch took 3.1 µs in one and 3.8 µs in another, a submission 35 µs and 74 µs. The ratio of the CPU's speed to the GPU's decides which engine wins a race, so on another machine the cases the GPU wins may differ.

*What was compared.* GHL reads Golly's HashLife family: B/S rules, rule tables and rule trees. Rules of other Golly algorithms (Generations, Larger-than-Life, non-totalistic and Margolus rules) and patterns in MCell format are outside both comparisons. Of the 256 patterns of the collection, seven were finished by neither program within its limit (30 s per Golly configuration, 60 s for GHL): patterns that grow without bound, six of them under rules without a gate network, on which both programs run a HashLife on 2×2 leaves. Two were finished by GHL alone.

## XI. Conclusion

Whether memoization or plain cells advance a cellular automaton faster depends on the content and the length of the run, and is not worth predicting when engines can race: an exact engine's answer is the answer, and the first engine to finish ends the run. GHL races a HashLife recursion against plain cells on CPU tiles and on GPU active tiles, which step exactly the tiles whose surroundings changed, over light-cone regions that need no read-back inside an epoch, with rules compiled into small bit-sliced circuits. On one desktop computer it is faster than Golly 5.1 at its best on every case of a suite of 56, with the CPU alone and with the GPU, at least ten times faster in 18 of them with the GPU and over a thousand times faster on dense universes whose content never repeats, and faster on 234 of the 247 patterns of Golly's collection that both programs finished, with every final state equal to Golly's. Where it is not ten times faster, the run belongs to HashLife, is too short to amortise a submission, or is too small to fill a GPU; the next steps are a memo engine that beats the host's recursion on long runs and lists of active tiles carried from dispatch to dispatch.

## Acknowledgment

*[To be completed by the authors. Funding: not stated. IEEE requires disclosure of AI-generated content: the authors must state where and how an AI assistant was used for this text, its figures and the measurement harness, and confirm their review of it.]*

## References

{REFERENCES}

## Appendix A. Reproducing the Results

Every figure and table of results is rebuilt from the repository, with the commands of Table {T:reproduce}. The harness needs Rust, Python 3, a GPU with Vulkan or DX12 and, for Golly's side, Golly 5.1's `bgolly` (taken from `$BGOLLY` or Golly's Windows install path); Golly's times are cached in [`golly.tsv`](research/out/vs_golly/golly.tsv), and a row deleted there is measured again. Timings should be taken on an otherwise idle machine.

**TABLE {T:reproduce}.** One command per result (from the repository's root; `--out FILE` writes a log)

| Result | Commands |
|---|---|
| Fig. 1 | `cargo run --release -p ghl --example figdata`; `cargo run --release -p ghl --example overview -- --out research/out/overview_ghl.json`; in `research`, `cargo run --release -- gpu-mem` (its output is the log `gpu-mem.txt`); `python research/tools/fig_overview.py` |
| Fig. 2 | `cargo run --release -p ghl --example gpubench`; `python research/tools/fig_results.py` |
| Fig. 3 | `python ghl/tests/fixtures/vs_golly.py --suite ghl/tests/fixtures/vs_golly_runlength.tsv --ghl gpu,auto,host,tiles,shared --timeout 150`, the same with [`vs_golly_runlength_4m.tsv`](ghl/tests/fixtures/vs_golly_runlength_4m.tsv) and `--ghl tiles,shared`; `python research/tools/fig_overview.py` |
| Fig. 4 | `python ghl/tests/fixtures/vs_golly.py --ghl auto,auto4` and `--ghl gpu`; for the JvN29 cases `--only Self-Rep/JvN --ghl auto,gpu`; `python research/tools/fig_results.py` |
| Fig. 5 | `python ghl/tests/fixtures/golly_survey.py --out S.tsv`; `python ghl/tests/fixtures/vs_golly.py --suite S.tsv --ghl auto`; `python research/tools/fig_results.py` |
| Table I | the netlist files in [`generated/`](ghl/src/rule/generated/); `cargo run --release -p ruletable2netlist -- RULE --seconds S --out DIR` |
| Section IV-D | `python ghl/tests/fixtures/rule_oracle.py` |

The logs behind every number of this paper are in [`2026-11-29/`](research/logs/2026-11-29/), and the history of the implementation, with the measurements of its earlier designs, in [`implementation.md`](implementation.md).
