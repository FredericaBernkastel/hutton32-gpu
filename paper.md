# GHL: Racing HashLife Against Bit-Sliced Plain-Cell Engines for Exact Cellular Automata on the CPU and GPU

**Liserotte W.** <bernkastel.frederica@protonmail.com> (independent researcher) · **Claude Fable 5.2**

![GHL at a glance](research/figures/ghl_overview.svg)

**Fig. 1.** GHL at a glance. The top strip defines the terms: the universe as a quadtree of tiles; a run as a race of three exact engines, ended by the first finisher; the memo of the HashLife recursion; plain cells on CPU and GPU; the rule as a circuit. (1) Six universes of the evaluation, named by their files. (2) The rule as a circuit: a hand-written, optimised 367-gate network of Hutton32b, drawn in full while evaluating 32 cells of [`squares.rle`], above Life's adder tree (further optimisation yields the 317 gates of Table I). (3) The host recursion's memo, from an engine run: [`squares.rle`] as the quadtree held, with the tiles one 8-generation step had to compute; a node that step missed, as IDs and as memo entry; the memo tables, slot by slot; the missed windows, stepped in registers at the floor; and the light cone, which tells the host what each GPU dispatch must step, on five cells growing without end under the rule Life without death. (4) GPU active tiles on 2 × 2 Unit Life Cells in one epoch of 32 dispatches of 16 generations: the dispatches that stepped each tile; one workgroup's 16 generations, lane by lane; and the evaluation GPU as a block diagram with measured bandwidth on every link, the plain kernel at the memory-bus limit. (5) Why a floor: GPU-measured rates of brute force, table probe and insert price a probe in cell-updates and so fix the smallest window whose hit saves more than a probe costs, the floor of the GPU memo table of Section IX-B; beside them, GHL against Golly 5.1 on twelve cases, Golly in its fastest configuration except on one row timing its HashLife on the soup. Four cases lie outside the suite of Section VII: the ROM's first period, its second period alone, and two sparse universes of 2,304 copies. Golly wins only the ROM's second period, against CPU-only GHL (0.13×): its memo already holds the first period, which GHL's winning plain cells step again. All panels are computed from engine runs and measurement logs.

**Abstract**—HashLife, the algorithm behind Golly, advances cellular automata by memoizing the futures of recurring squares; on content without recurrence, engines that step every cell prevail. The faster kind depends on content and run length and may change mid-run. We present GHL, a simulator for the radius-1 rules of Golly's HashLife family that forgoes predicting the winner: it races a HashLife recursion against plain-cell engines started from one state and keeps the first to finish. All engines are exact, each shortcut being an instance of a single locality property of the rule, so whichever finishes first holds the answer. Rule tables are compiled into gate networks, verified on every neighbourhood and evaluated bit-sliced: 128 to 342 gates for four rules of 29 and 32 states. Plain cells run on sparse CPU tiles that step only changed strips, and on GPU active tiles that advance 16 generations per dispatch, skip exactly those tiles whose surroundings repeat, and follow precomputed light-cone regions, so no dispatch awaits a read-back. On one desktop computer GHL outruns Golly 5.1 in its best configuration on all 56 cases of a benchmark suite, by a median factor of 2.4 on the CPU alone and 2.9 with the GPU, by at least ten on 18 cases and by over 1,000 on large dense universes of non-repeating content. On 498 cases from every pattern at hand, under 79 rules, it is faster on 455 with the CPU alone. Every final state compared equals Golly's.

**Index Terms**—Cellular automata, HashLife, memoization, GPU computing, bit slicing, algorithm portfolios, logic synthesis, von Neumann neighbourhood.

---

## Formalization

*The whole algorithm in symbols, for reference. Sections III to VI add rationale, data structures and measurements, citing these equations by number; readers preferring prose may start at Section I.*

**Notation.** Cells are the points of $\mathbb{Z}^{2}$, with the distance $\lVert x \rVert = \max(\lvert x_{1} \rvert, \lvert x_{2} \rvert)$. For a set of cells $D$ and $r \ge 0$, $D^{+r}$ is the set of cells within distance $r$ of $D$, and $D^{-r}$ the set of cells $x$ with $\lbrace x \rbrace^{+r} \subseteq D$. The restriction of a map $c$ to $D$ is written $c[D]$.

### Rule, task and locality

A rule is a triple $(Q, N, f)$: states $Q = \lbrace 0, \ldots, q - 1 \rbrace$ with $q \le 256$; a neighbourhood $N \subseteq \lbrace -1, 0, 1 \rbrace^{2}$ of 9, 5, 7 or 3 cells (Moore, von Neumann, hexagonal, one-dimensional); and $f : Q^{N} \to Q$ with $f(0, \ldots, 0) = 0$. A configuration $c : \mathbb{Z}^{2} \to Q$ has finite support $\mathrm{supp}(c) = \lbrace x : c(x) \ne 0 \rbrace$. The task is to compute $c_{T}$ from $c_{0}$ and $T$:

$$F(c)(x) = f\left( c(x + n) : n \in N \right), \qquad c_{t+1} = F(c_{t}), \qquad c_{T} = F^{T}(c_{0}) \qquad (1)$$

Because $N$ has radius 1, the state of a cell after $g$ generations depends only on the cells within distance $g$ of it: for all configurations $c$ and $c'$, all sets $D$ and all $g \ge 0$,

$$c[D^{+g}] = c'[D^{+g}] \Rightarrow F^{g}(c)[D] = F^{g}(c')[D] \qquad (2)$$

and, with $c' = 0$, which $F$ leaves fixed,

$$\mathrm{supp}(F^{g}(c)) \subseteq \mathrm{supp}(c)^{+g} \qquad (3)$$

GHL uses no other property of $F$.

A two-state rule with $f(0, \ldots, 0) = 1$, B0 in Golly's notation, is replaced as Golly replaces it. Write $\bar u = 1 - u$, cell by cell. If $f(1, \ldots, 1) = 1$, the engines run $f'(u) = \overline{f(\bar u)}$ on $\bar c_{t}$. Otherwise they run $f_{0}(u) = \overline{f(u)}$ at even $t$ and $f_{1}(u) = f(\bar u)$ at odd $t$, on $c_{t}$ at even $t$ and on $\bar c_{t}$ at odd $t$; steps are then taken an even number of generations at a time, with single generations only to restore the parity, and every comparison below is between states an even number of generations apart. Each replacement keeps 0 quiescent.

### The rule as a circuit

Let $b = \lceil \log_{2} q \rceil$, and let $\beta : Q \to \lbrace 0, 1 \rbrace^{b}$ be the binary code of a state, applied to a neighbourhood cell by cell. A network $G$ of AND, OR, XOR and NOT gates with $b \lvert N \rvert$ inputs and $b$ outputs is the rule's *gate network* if

$$G(\beta(u)) = \beta(f(u)) \quad \text{for all } u \in Q^{N} \qquad (4)$$

which the compiler proves by comparing decision diagrams of both sides (Section III-C) and, where there are at most $2^{30}$ neighbourhoods, also by enumerating all $q^{\lvert N \rvert}$ of them. With the bit-planes $P_{i}(c)(x) = \beta_{i}(c(x))$ and the shifts $(\sigma_{n} c)(x) = c(x + n)$, one generation is

$$P_{i}(F(c)) = G_{i}\left( P_{j}(\sigma_{n} c) : j \lt b, n \in N \right), \qquad i \lt b \qquad (5)$$

with every gate applied to a machine word of $W$ lanes, one cell per lane: $W = 256$ on the CPU and $W = 32$ on the GPU, that is, $\lvert G \rvert / W$ gate operations per cell and generation. A rule without a gate network evaluates $f$ by its table or tree, cell by cell.

### State

A base tile is a square of side $2^{a}$: $a = 3$ for the rules of 29 and 32 states, $a = 4$ for Life-like rules, $a = 1$ for rules without a compiled gate network: a rule tree, or a table whose network only the GPU compiles. A node of level $a$ is a tile, held as $b$ planes of $2^{a} \times 2^{a}$ bits; a node of level $l \gt a$ is a quadruple of IDs of nodes of level $l - 1$ and covers a square of side $2^{l}$. Nodes are hash-consed level by level, so that for two nodes $n$ and $n'$ of one level

$$\mathrm{id}(n) = \mathrm{id}(n') \Leftrightarrow n \text{ and } n' \text{ hold the same cells} \qquad (6)$$

The state of a universe is the ID of a root node with its level and position, and the generation $t$. An engine that holds cells in another form converts from and to this one without loss.

### The memo engine

Fix a step of $2^{h}$ generations. The *result* of a node $n$ of level $l \gt a$ on the square $D$ is the centred square of half its side, $g$ generations later:

$$r(n) = F^{g}(c)[D^{-2^{l-2}}] \text{ for any } c \text{ with } c[D] = n, \qquad g = 2^{\min(l - 2, h)} \qquad (7)$$

which does not depend on $c$, by (2), since $g \le 2^{l-2}$. Let $\mathrm{mid}(n) = n[D^{-2^{l-2}}]$, the same square at the same generation. Let $n_{ij}$, for $i, j \in \lbrace 0, 1, 2 \rbrace$, be the nine squares of level $l - 1$ at the offsets $2^{l-2}(i, j)$ in $D$, and let $\langle x_{ij} \rangle$ be the node whose four children are $x_{00}$, $x_{01}$, $x_{10}$ and $x_{11}$. Then, with $i', j' \in \lbrace 0, 1 \rbrace$,

$$r(n) = \langle r(m_{ij}) \rangle, \qquad m_{ij} = \langle r(n_{i+i',j+j'}) \rangle \text{ if } l \le h + 2, \qquad m_{ij} = \langle \mathrm{mid}(n_{i+i',j+j'}) \rangle \text{ if } l \gt h + 2 \qquad (8)$$

In the first case each half advances $2^{l-3}$ generations; in the second only the second half advances, by $2^{h}$. At the floor, $l = a + 1$, and at $l = a + 2$ when $h \lt a$, a node is not decomposed: (5) is applied $g$ times to its cells in registers. A node stores $\mathrm{id}(r(n))$ once it is computed. By (6) and (7), nodes with one ID have one result, so a memo hit is exact; a table lookup compares child IDs or tile words, never hashes alone.

A run of $T$ generations takes steps of $2^{h}$ generations with $h = \min(\lfloor \log_{2} T' \rfloor, h_{\max})$, where $T'$ is what is left of $T$. For each step the root is padded with empty squares, by at least two levels and to a level of at least $\max(h, a) + 3$, so that by (3) its result holds every live cell, and is then replaced by its result. A step that has created more nodes than memory allows is abandoned: the nodes that the root does not reach are reclaimed, $h_{\max} \leftarrow \min(h, \max(h - 4, 10))$, and what the abandoned step memoized stays valid. A change of step from $h$ to $h'$ drops only the results of the levels above $\min(h, h') + 2$, whose $g$ changes.

### Plain cells on CPU tiles

A tile is a square of $64 \times 64$ cells held twice, as $c_{t}$ and as $c_{t-1}$; generation $t + 1$ is written over $c_{t-1}$. For a set of cells $D$ let

$$\chi_{t}(D) = 1 \Leftrightarrow c_{t}[D] \ne c_{t-2}[D] \qquad (9)$$

Then (2) with $g = 1$, applied to $c_{t}$ and $c_{t-2}$, gives

$$\chi_{t}(D^{+1}) = 0 \Rightarrow c_{t+1}[D] = c_{t-1}[D] \qquad (10)$$

and $c_{t-1}[D]$ is what the memory about to be written already holds. The engine applies (10) to strips $D$ of four rows of a tile, sixteen to a tile, and keeps $\chi_{t}$ per strip and per edge of a tile: a strip is computed, by (5), only if $\chi_{t} = 1$ for the strip, for a strip beside it or for the facing edge of a neighbouring tile. A tile is created where a live edge faces empty space.

### Plain cells by events

For a rule without a compiled gate network, let $A_{t} = \lbrace x : c_{t}(x) \ne c_{t-1}(x) \rbrace$ and $A_{t} - N = \lbrace x - n : x \in A_{t}, n \in N \rbrace$. By (2) with $g = 1$ and $D = \lbrace x \rbrace$,

$$x \notin A_{t} - N \Rightarrow c_{t+1}(x) = c_{t}(x) \qquad (11)$$

so that a generation evaluates $f$ on at most $\lvert N \rvert \lvert A_{t} \rvert$ cells, taken from a list that the generation before left.

### Plain cells on GPU active tiles

A tile $\tau$ is a rectangle $D_{\tau}$ of $64 \times 48$ cells, and a dispatch advances $k$ generations, $k = 16$ or 12. Two buffers alternate: dispatch $j = 0, 1, \ldots$ of an epoch that begins at generation $t_{0}$ reads $c_{t_{j}}$, where $t_{j} = t_{0} + jk$, and writes $c_{t_{j+1}}$ over $c_{t_{j-1}}$. To step a tile, a workgroup loads $c_{t_{j}}[H_{\tau}]$ for a block $H_{\tau} \supseteq D_{\tau}^{+k}$ ($k$ rows above and below, 32 columns on either side) and applies (5) $k$ times in its own memory; by (2) the outcome is $c_{t_{j+1}}$ on $D_{\tau}$. With $S_{\tau}^{d}$ the strip of the cells of $D_{\tau}$ within $k$ cells of its edge in direction $d$, one of $\pm e_{1}$ and $\pm e_{2}$, the workgroup also writes the flags

$$\chi_{j}(\tau) = 1 \Leftrightarrow c_{t_{j+1}}[D_{\tau}] \ne c_{t_{j}}[D_{\tau}], \qquad \chi_{j}^{d}(\tau) = 1 \Leftrightarrow c_{t_{j+1}}[S_{\tau}^{d}] \ne c_{t_{j}}[S_{\tau}^{d}] \qquad (12)$$

and whether the tile holds a live cell. Dispatch $j$ steps a tile only if it *wakes*. Writing $\tau + d$ for the tile beside $\tau$ in direction $d$,

$$w_{j}(\tau) = \chi_{j-1}(\tau) \lor \bigvee_{d} \chi_{j-1}^{-d}(\tau + d) \lor \bigvee_{d \perp d'} \left( \chi_{j-1}^{-d}(\tau + d + d') \land \chi_{j-1}^{-d'}(\tau + d + d') \right) \qquad (13)$$

over the four sides and the four corners. The strips and corner squares that (13) reads cover $D_{\tau}^{+k}$ outside $D_{\tau}$, and a change in a corner square is a change in both strips that meet there, so

$$w_{j}(\tau) = 0 \Rightarrow c_{t_{j}}[D_{\tau}^{+k}] = c_{t_{j-1}}[D_{\tau}^{+k}] \Rightarrow c_{t_{j+1}}[D_{\tau}] = c_{t_{j}}[D_{\tau}] = c_{t_{j-1}}[D_{\tau}] \qquad (14)$$

the second implication by (2). A tile that does not wake is already in the buffer to be written, and its workgroup writes nothing. A dispatch whose flags are not those of the dispatch before it, as after an upload, steps every tile it covers.

Let $B$ be a box of cells that holds $\mathrm{supp}(c_{t_{0}})$ and every tile flagged by the dispatch before the epoch. By (3), $c_{t_{j}}$ and $c_{t_{j-1}}$ are empty outside $B^{+jk}$, so the flags of dispatch $j - 1$ vanish there, and by (13)

$$w_{j}(\tau) = 1 \Rightarrow \tau \in R_{j} = \lbrace \tau : D_{\tau} \cap B^{+(j+1)k} \ne \varnothing \rbrace \qquad (15)$$

The host computes $R_{0}, \ldots, R_{m-1}$ from $B$ alone, without reading the GPU, and submits the $m$ dispatches of an epoch at once, dispatch $j$ over $R_{j}$. A tile outside $R_{j}$ has empty cells and zero flags in both buffers, an invariant that (3) preserves. Where $R_{j}$ has 256 tiles or more, a scan first lists $L_{j} = \lbrace \tau \in R_{j} : w_{j}(\tau) = 1 \rbrace$, and workgroups are launched for $L_{j}$ only. The GPU accumulates the box $B'$ of the tiles flagged by any dispatch of the epoch and counts of the changed and the live tiles; the host reads these 32 bytes when the epoch ends, and $B'$ is the next $B$. An epoch is 512 generations at first, 128 in a race.

Three kernels are compiled: (12) to (14) with $k = 16$ and with $k = 12$, and a plain kernel that advances all of $R_{j}$ by one generation per dispatch. With $\pi(v)$ the time per generation of the last epoch that ran kernel $v$, and $v_{0}$ the kernel in use, a trial epoch of $v$ sets $v_{0} \leftarrow v$ if $\pi(v) \lt 0.9 \pi(v_{0})$. The epochs between two trials double, from 2 to at most 64, while $v_{0}$ stays, and the plain kernel is tried only where at least nine tenths of the tiles changed.

### The race

Three engines compute $(c_{t}, T) \mapsto F^{T}(c_{t})$: $\mathrm{memo}$, the recursion (7) and (8); $\mathrm{cpu}$, plain cells on the CPU by (10) or, without a compiled gate network, by (11); and $\mathrm{gpu}$, plain cells on the GPU by (12) to (15). Let $p$ be the number of positions of the universe that hold a non-empty base tile, and $u \le p$ the number of distinct tiles among them. A run of $T \ge 2^{6}$ generations races the set $E$ of engines with

$$\mathrm{memo} \in E, \qquad \mathrm{cpu} \in E \Leftrightarrow p \le 2^{18} \land (p \le 2^{8} \lor 4u \ge p), \qquad \mathrm{gpu} \in E \Leftrightarrow T \le 2^{21} \land \gamma \qquad (16)$$

where $\gamma$ holds if a GPU is present and its buffers, of at most $2^{28}$ bytes each, hold the grid (for events, the condition in parentheses is replaced by a bounding box of at most $2^{24}$ cells). A run of $T \lt 2^{6}$ is not raced: it goes to $\mathrm{cpu}$ if (16) admits it and to $\mathrm{memo}$ otherwise.

Two shortcuts precede the race. If $\mathrm{cpu} \in E$ runs on tiles and $p \le 2^{12}$, the tiles first run $\min(T, 4)$ generations; if $\chi = 0$ on every strip after them, (10) leaves nothing to compute and the run ends on the tiles. If a GPU is present and $T \le 2^{21}$, and either $\mathrm{cpu} \notin E$ or $p \le 2^{8}$, then $\mathrm{memo}$ first runs alone for 1 ms, and the run ends if $\mathrm{memo}$ does.

Engine $e$ starts at the time $\delta_{e}$ after the race does. $\delta_{\mathrm{memo}} = \delta_{\mathrm{gpu}} = 0$, and $\mathrm{cpu}$ decides from the content. Let $\nu$ be the share of the $16 \times 16$ blocks of $c_{t+2}$ that occur among those of $c_{t}$ and $c_{t+1}$, and let $\hat\vartheta(s)$ be the time that $\mathrm{cpu}$ estimates, at the time $s$, for the rest of the run, from its own measured time per generation. Then

$$\delta_{\mathrm{cpu}} = 0 \text{ if } p \le 2^{8} \text{ or } \nu \lt 1/2, \qquad \delta_{\mathrm{cpu}} = \min \lbrace s : 8s \ge \hat\vartheta(s) \rbrace \text{ otherwise} \qquad (17)$$

(events do not measure $\nu$ and take the second case unless $p \le 2^{8}$). With $\tilde\vartheta_{e}$ the time that engine $e$ needs while the others run beside it, the run returns

$$F^{T}(c_{t}) \text{ as held by } e_{1} = \arg\min_{e \in E} \left( \delta_{e} + \tilde\vartheta_{e} \right), \qquad \text{after the time } \delta_{e_{1}} + \tilde\vartheta_{e_{1}} \qquad (18)$$

The first engine to finish sets a flag that the others poll: $\mathrm{memo}$ between nodes, $\mathrm{cpu}$ between batches of tiles, $\mathrm{gpu}$ while it waits for an epoch. Against the best engine alone, whose time is $\vartheta_{e}$, a race costs the factor $\tilde\vartheta_{e} / \vartheta_{e}$ and the delay $\delta_{e}$ of its winner. (16) and (17), which keep both small, read only $T$, $p$, $u$, $\nu$ and the pace of $\mathrm{cpu}$ itself: no rule compares the speeds of two engines.

### Exactness

For every set $E$ and every schedule of the threads, a run returns $F^{T}(c_{t})$. Each engine evaluates $F$ itself, through a network that satisfies (4) or through the rule's own table. Each result that an engine holds instead of computing is one that (2) or (3) proves equal to it: a memoized result by (6) and (7), a strip by (10), a cell by (11), a tile by (14), a region never dispatched by (15). No hash stands in for an equality, an ID being issued only after its content was compared. Every engine that finishes therefore holds the same state, of which (18) may keep whichever comes first.

## I. Introduction

Radius-1 cellular automata sustain a long engineering tradition. Life patterns range from logic gates to self-similar "metapixels" emulating Life itself; von Neumann's 29-state automaton [\[1\]], devised for self-reproduction, and its descendants Nobili32 [\[2\]], Hutton32 [\[3\]] (both catalogued in [\[4\]]) and Hutton32b [\[5\]] host replicators, memories and processors of millions of cells. Golly [\[6\]], where such patterns are built and run, owes its reach to HashLife [\[7\]]: a quadtree universe whose equal squares share one node, each node remembering its centre some generations ahead. Recurrence in space and time then eliminates almost all work: Golly advances a Nobili32 self-replicator, machine and tape within a box of $4.3 \cdot 10^{6}$ cells, by $4.3 \cdot 10^{9}$ generations in 48.7 s, $3.8 \cdot 10^{14}$ cell-updates/s.

Without recurrence the machinery degenerates into overhead, every node being new and its memo entry costlier than the cells it stands for. On every random soup of our suite Golly's fastest configuration is the non-memoizing QuickLife. On a 32-state ROM of $9.5 \cdot 10^{6}$ cells, 86 % live at the end of a run in which no content repeats, Golly's best configuration needs 266 s for 2,112 generations, $7.5 \cdot 10^{7}$ cell-updates/s: over six orders of magnitude below the replicator, same program, same rule family. Engines stepping every cell, here *plain-cell engines*, excel on such content, above all on a GPU, yet lose by orders of magnitude wherever HashLife wins.

The faster kind depends on content and run length and may change mid-run: a circuit computes new content before idling, a soup settles into still lifes and gliders, one pattern favours plain cells over short runs and HashLife over long ones. Predicting the winner from statistics of the universe failed us: predictors for the recursion's thread count and for a per-region engine priced from memo counters were not right often enough, a wrong guess costing more than a right one saves.

GHL *races* instead: engines start from one state on their own threads, and the first finisher's state is kept. A race pays under three conditions. Every engine must be *exact*, bit-identical to stepping every cell, so that the first finisher holds the answer with nothing to reconcile. GHL's exactness has one source: a radius-1 rule moves information at most one cell per generation, hence equal surroundings have equal futures, and every shortcut, memo hit or unstepped tile alike, instantiates that fact (equation (2) of the Formalization). Every engine must be *strong on its home ground*: the recursion is organised around memory latency; plain cells evaluate the rule as a circuit of a few hundred gates on 32 or 256 cells at once, and only where change can have arrived. Every engine must be *cheap to lose*, engines sharing cores, caches and memory bandwidth: CPU plain cells run in earnest only on new content, and the GPU engine never blocks on the GPU, stopping within a fraction of a millisecond of losing.

Our contributions:

1. **A race of exact engines** (Section VI): a depth-first HashLife recursion, CPU sparse tiles or events, and GPU active tiles, started from one state under rules governing who joins and how eagerly, with no prediction of the winner.
2. **GPU active tiles** (Section V-C): 64×48-cell tiles advanced 16 generations per dispatch in workgroup memory, skipped exactly while their surroundings repeat with a period dividing 16, woken only by changes in facing edge strips, and dispatched over host-precomputed light-cone regions, which makes an epoch of up to 1,024 dispatches one submission ending in a 32-byte read.
3. **Rules as bit-sliced gate networks** (Section III): a compiler from Golly rule tables to AND/OR/XOR/NOT networks proven equal to the table on every neighbourhood, yielding 128 to 342 gates for the four rules of von Neumann's family and networks for 44 of the 45 tables at hand, some of over $10^{11}$ neighbourhoods, evaluated on 256 cells per CPU instruction and 32 per GPU word; rule parsers agreeing with Golly's on all 252 rule files tested.
4. **A recursion organised around memory latency, and plain cells driven by change** (Sections IV and V): per-level open-addressing tables with hashes beside IDs, batched prefetch of a missed node's lookups, floor windows brute-forced in vector registers; CPU tiles stepping only changed four-row strips; events for rules without a network.
5. **An evaluation against Golly 5.1 at its best** (Sections VII and VIII): 56 cases under the four von Neumann-family rules and nine Life-like rules, plus bench-xl, 512 cases from every pattern at hand under 79 rules, every final state compared that a fingerprint can capture, losses reported with their causes.

The Formalization above states the algorithm in symbols; its equations are cited by number. Section II reviews related work; Sections III to V present rules, memo engine and plain-cell engines, Section VI the race; Sections VII and VIII describe and report the evaluation; Section IX discusses limitations.

## II. Background and Related Work

GHL joins separately developed lines of work: memoized simulation (Section II-A), plain cells with activity tracking (II-B), and bit slicing with logic synthesis (II-C); algorithm portfolios (II-D) let them share one simulator.

### A. Memoized simulation

Gosper's HashLife [\[7\]] hash-conses a quadtree and memoizes, per node of side $2s$, its centre of side $s$ advanced $s/2$ generations, assembled from nine overlapping sub-results of the level below and four more built from them. Golly [\[6\]] implements it generically for rule tables and trees (2×2-cell leaves) and for two-state rules (8×8 bit-square leaves advanced through a 65,536-entry table), beside QuickLife, a non-memoizing algorithm for Life-like rules, a built-in algorithm for von Neumann's 29-state rule and its 32-state extensions, and RuleLoader, which feeds rule tables and trees to the generic HashLife. lifelib [\[8\]] advances 16×16 bit-plane leaves with SIMD instructions on one thread.

Parallel variants are few. Rokicki sketched a level-by-level ("lockstep") recursion in 2014 [\[9\]] and noted in 2018 that no parallel HashLife had been seen to outperform a single-threaded one [\[10\]]. LaForest [\[11\]] reported 1.18× over plain Life from a 4×4 → 2×2 lookup table on a GPU. gol_engines [\[12\]], the only measured parallel HashLife we found, steals work among CPU threads, for Life only, ranging from below 1× to 31× across patterns. GPU hash tables reach some $10^{9}$ operations per second out of cache [\[13\]], [\[14\]], [\[15\]], [\[16\]]; Section IX-B reports our own GPU memo table.

### B. Plain cells and activity

Bit-sliced Life kernels on GPUs reach $10^{12}$ to $10^{13}$ cell-updates/s [\[17\]], [\[18\]]; multi-state rules have run on GPUs through WebGPU [\[19\]], von Neumann's automaton on a SIMD machine in 1989 [\[20\]]. Advancing a block several steps in fast memory from an equally wide halo, at the price of redundant halo work, is the ghost-zone or overlapped time tiling of GPU stencil codes [\[21\]], [\[22\]]; GHL's active tiles add an exact test of which blocks need stepping, and dispatch regions without read-back. Dispatch overheads of WebGPU, the API family GHL uses through wgpu, are characterised in [\[23\]]. FFT convolution, used for continuous automata of large radius [\[24\]], [\[25\]], loses to direct kernels at radius 1 [\[26\]], [\[27\]].

Simulating only what changes is old: event-driven ("selective trace") logic simulation evaluates only elements whose inputs changed [\[28\]], and QuickLife keeps two generations per block of Life, skipping blocks of period one or two [\[6\]]. GHL tracks activity per strip of rows and per tile on the CPU, per cell for rules without a network, and per tile and dispatch on the GPU, where the GPU itself must decide, from flags, without the host.

### C. Bit slicing and logic synthesis

Bit slicing evaluates a Boolean circuit on many independent inputs at once, one bit of each per lane of a machine word [\[29\]]. GHL's rule compiler draws on multiple-valued two-level minimisation [\[30\]], common-divisor extraction [\[31\]], resubstitution with don't-cares [\[32\]] guided by simulation [\[33\]], cut-based restructuring as in ABC [\[34\]], and, for proofs of equivalence, reduced ordered binary decision diagrams [\[35\]] with complemented edges [\[36\]].

### D. Algorithm portfolios

Running several algorithms on one instance and keeping the first answer is an *algorithm portfolio* [\[37\]], [\[38\]]: where run times vary widely across algorithms and instances, its expected time can fall far below any member's. GHL's engines fit that premise, their times on one universe differing by orders of magnitude either way while their answers coincide. Nor can prediction replace simulation in general: generations are skipped in closed form only for additive rules [\[39\]] and rules decomposing into linear ones [\[40\]], and predicting general automata is P-complete [\[41\]].

## III. Rules as Bit-Sliced Gate Networks

GHL runs every rule of Golly's HashLife family: a deterministic function of a radius-1 neighbourhood (Moore, von Neumann, hexagonal or one-dimensional) over at most 256 states, given in B/S notation, as a rule table (`@TABLE`) or as a rule tree (`@TREE`). As in Golly's HashLife, an empty neighbourhood must stay empty; a rule whose empty neighbourhood gives birth (B0) runs, as in Golly, as one or two B0-free rules alternating between even and odd generations.

### A. Circuits instead of branches and tables

As the inner loop of every engine, the rule decides by its cost whether plain cells merit racing at all, and its two customary implementations suit neither wide registers nor GPUs. A *branching kernel* writes the transition function as conditionals on states. GPU threads run in warps of 32 sharing one instruction stream: a branch that splits a warp executes its paths in turn while the lanes off the current path idle, so a two-way split doubles the time and nested splits compound [\[42\]]. A many-state rule branches on the states of a cell and its neighbours, diverging wherever the cells of one warp differ. A CPU core, with its own control, branch predictor and speculative execution, tolerates such code [\[42\]] yet advances one cell per pass, its vector registers idle.

A *lookup table* trades branches for a load addressed by the neighbourhood, fast only while the table stays cached. For a 32-state rule on the von Neumann neighbourhood it holds $2^{25}$ entries, 32 MiB as bytes: far beyond a CPU core's L1 and L2 caches and, on the evaluation GPU, beyond the 128 KB of L1 per multiprocessor and equal to the entire 32 MB of L2, which the cells share. Unless content keeps to a small part of the table, lookups miss the caches and the kernel becomes memory-bound, paced by memory latency whatever the arithmetic costs. Over the Moore neighbourhood a table outgrows memory itself beyond a few states, whence Golly's rule trees, at one dependent load per neighbour; a table factored to fit L1 escapes the bound only by chaining loads.

GHL instead evaluates a rule as a circuit, its *gate network* (4), bit-sliced (5), where Golly's generic HashLife evaluates one cell at a time (Section II-A). A cell occupies as many bit-planes as its states need bits, one for Life and five for the 32-state rules; each gate combines whole words of those planes, 32 cells per `u32` operation on the GPU and 256 per AVX2 register on the CPU. The code is straight-line, without branches or loads beyond the cells themselves, hence equally fast on any content. A cell costs the gate count divided by the lanes, 1.2 gate operations per generation for Hutton32b's 317 gates on the CPU, and moves five bits where a byte table moves a byte.

Measurements on the evaluation machine confirm this for Hutton32b (Fig. 2), taken with the first design's harness ([`implementation.md`], Section 10) running the 317-gate network of Table I. On the GPU, whole grids of $16384^{2}$ cells advancing one generation per dispatch, the byte table reached $1.57 \cdot 10^{10}$ cell-updates/s on random states, which address all of it, and 1.69 to $1.85 \cdot 10^{11}$ on grids tiled with circuits, which address far less; the network reached 2.94 to $2.97 \cdot 10^{11}$ on either, bound only by the traffic of the cells. On one CPU core the table reached 6.9 to $7.1 \cdot 10^{7}$ on random states and 5.5 to $6.0 \cdot 10^{8}$ on a tiled counter, a 15 KB factored table read by five chained loads 4.0 to $4.4 \cdot 10^{8}$ on either, the network 2.8 to $4.7 \cdot 10^{9}$ in AVX2 registers. The gain lies in the slicing, not the gates: evaluated one cell at a time, the same network managed $2.6 \cdot 10^{7}$, less than the table.

![One rule computed three ways, and what a table and a gate network cost](research/figures/fig_rule_cost.svg)

**Fig. 2.** One rule computed three ways, on one word of 32 cells of [`hutton32b_8bit_counter.rle`] under Hutton32b, shown with the rows around it and with its next generation, the cells drawn with the icons of the rule's file. (a) A kernel branching on a cell's own state runs twelve paths in turn for this word, each on the threads whose cells take it. (b) A lookup table: the word's 32 loads within the $2^{25}$ bytes, and the 2,907 entries that the tiled pattern addresses in 64 generations. (c) GHL's network of 317 gates: every gate's output for the 32 cells, a row per gate. Below: cell-updates/s of table and network against the bytes of table in use, counted in cache lines on the measured contents, on the GPU (left) and on one CPU core (right), with the sizes of their caches. The table's rate falls wherever the bytes in use outgrow a cache; the network's is the same on every content.

GPU kernels are generated as WGSL from the network, the rule substituted before compilation; on the CPU the canonical rules' circuits run as compiled code, other networks through a small interpreter. Life-like rules always have a network (Section III-B), the four von Neumann-family rules embed compiled ones, and 33 further tables of Golly's rule files embed networks that the GPU compiles and the CPU leaves to the GPU (Section III-C); other tables can be compiled at run time, and a rule left without a network is evaluated by table lookups or rule-tree walks.

### B. Life-like rules

An outer-totalistic two-state rule depends only on a cell and its live-neighbour count. Its network is an adder tree of 26 two-input operations summing the eight neighbour bits of 32 cells into four-bit counts, from which birth and survival sets are decoded. The CPU tiles of Section V-A sum each row's three cells once and reuse the sums for the rows above and below.

### C. Rule tables compiled to circuits

`ruletable2netlist`, a Rust crate with no dependencies outside the repository, compiles a Golly rule table into a netlist of NOT, AND, OR and XOR gates without manual steps. It reads the full table format [\[43\]]: the four neighbourhoods, up to 256 states, variables, bound variables (occurring more than once in a transition), variables as the new state, every symmetry Golly offers including `permute`, and the comma-free form. A transition with bound variables stands for one per combination of their values, each of those for its images under the symmetries; where two images match a neighbourhood yet copy different cells, the earlier applies, in Golly's order.

Transitions are first simplified as in multiple-valued two-level minimisation [\[30\]]: a transition is dropped if later ones yield the same state wherever it is first to match, and a cell's state set is widened where no result changes, each step verified on every neighbourhood it touches. The compiler then recovers the rule's rotational symmetry from the function itself, even where the table spells out every direction: centre states that rotate into one another share one table, read through the centre's orientation, so that "an excited input from any side but the one I point at" becomes one signal. The network holds one predicate per cell and state set, from a Shannon expansion over the state bits; transition conditions are sums of products of these predicates, divisors common to many products being extracted and built once [\[31\]]. The result is then proven equal to the table, however many neighbourhoods there are, by reduced ordered binary decision diagrams over the cells' bits [\[35\]], with complemented edges [\[36\]], so that equal functions are the same node. The table becomes one diagram per bit of the next state, its transitions chained so that the first to match applies and the centre keeps its state where none does; the network's outputs are built gate by gate over the same variables; codes that are no state of the rule are free. Where at most $2^{30}$ neighbourhoods exist, they are also enumerated (the $2^{25}$ of a 32-state von Neumann rule take a fraction of a second at 64 neighbourhoods per machine word).

Every network is then optimised for as long as allowed. Resubstitution with observability don't-cares, guided by simulation on sampled neighbourhoods [\[32\]], [\[33\]], replaces a node by a constant, another node or one or two new gates wherever these agree on the neighbourhoods that matter. Replacements that hold on the sample are proven in batches by the diagrams, a proof taking milliseconds; a failed proof adds neighbourhoods on which the network errs, drawn at random from all of them, to the sample and undoes the batch, so that only networks equal to the table everywhere are kept. When no replacement helps, the network is rederived from a cover by cuts [\[34\]] and the search resumes. Inverters are placed last, through the polarity of each XOR's inputs. Table I lists the embedded circuits, and Fig. 3 follows one table through these stages.

**TABLE I.** The circuits GHL embeds, read from their netlist files; each equals its rule's table on every neighbourhood

| Rule | States | Transitions | Built | Gates | AND, OR, XOR, NOT | Depth | Neighbourhoods checked |
|---|---|---|---|---|---|---|---|
| JvN29 [\[1\]] | 29 | 102 | compiled from its table | **128** | 52, 35, 25, 16 | 38 | all $29^{5}$ = 20,511,149 |
| Hutton32b [\[5\]] | 32 | 315 | optimised from a network written by hand | **317** | 133, 91, 60, 33 | 55 | all $2^{25}$ = 33,554,432 |
| Hutton32 [\[3\]] | 32 | 296 | compiled from its table | **342** | 154, 80, 69, 39 | 80 | all $2^{25}$ = 33,554,432 |
| Nobili32 [\[2\]] | 32 | 158 | compiled from its table | **176** | 72, 55, 26, 23 | 54 | all $2^{25}$ = 33,554,432 |

JvN29 needs under half of Hutton32b's gates, lacking its crossing state and its XNOR gate; its 102 transitions simplify to 68. A rule file whose table equals one of these rules receives the embedded circuit, recognised by the table's hash.

![A rule table on its way to a gate network, and embedded networks in full](research/figures/fig_circuits.svg)

**Fig. 3.** From a rule table to a gate network. Top: the 102 transitions of JvN29's table, a row each with the states that every cell may have, and the compiler's stages: simplification (68 transitions left, 239 sets of states widened), the five ways of building the network (253 to 992 two-input nodes) and the optimisation run behind the embedded circuit, the smallest network so far against time, with its size after each restructuring; a later run of the batch described below kept its nodes and placed its inverters in one gate fewer. Middle: the resulting 128 gates in full, wires shaded by the share of all $29^{5}$ neighbourhoods on which they carry a one. Bottom: four of the 33 networks GHL embeds for rules outside von Neumann's family, in full: a lattice gas of 34 states in 27 gates, WireWorld, WireWorldMarked (whose $1.2 \cdot 10^{12}$ neighbourhoods only a proof covers) and Langton's loops.

Beyond these four, the compiler was run on every rule table at hand: the 41 rule files with a table in the `Rules` folders of Golly 5.1 and Golly 3.2, of 2 to 256 states on von Neumann and Moore neighbourhoods, twelve of them with more than $2^{30}$ neighbourhoods, too many to enumerate. Each table was optimised for about an hour (61.5 hours of optimiser time in all), in parallel slices from different random seeds, most of them twice, the second time from the smallest network found the first time. Of the 45 tables, 44 yielded a network proven equal to the table; the 45th expands through its `permute` symmetry to more than the compiler's limit of 65,536 transitions. Two of the 44 leave every cell unchanged and need no gates. The other 42 shrank to a median of 57 % of their gates as built (quartiles 40 % and 67 %), 40,330 gates in all to 25,628, those of more than $2^{30}$ neighbourhoods as much as the rest (median 58 %): WireWorldMarked, with $1.2 \cdot 10^{12}$ neighbourhoods, from 331 gates to 110. Section 9 of [`implementation.md`] lists every network.

GHL embeds 33 of these networks, those of the tables that Golly runs as tables and that need gates; a rule file whose table section equals one of them, up to comments and spacing, receives it once it has computed the rule on 4,096 random neighbourhoods. Unlike the canonical circuits, such a network runs on the CPU through the interpreter, and there it seldom pays ([`table-networks-cpu.tsv`]): on the first pattern of each of 29 such rules in bench-xl, run for 65,536 generations, the recursion on 2×2 tiles with table lookups or tree walks beat the recursion on 8×8 tiles that interprets the network at its floor for 23 rules, by up to 35 times (Perrier's 1,895 gates), and lost for six, by at most 2.2 times (LifeHistory's 55). The CPU therefore keeps the table and its events (Section V-B), and the network serves the GPU, whose kernels compile it: the circle generator then runs 65,536 generations in 0.22 s with the GPU in the race against 5.2 s on the CPU alone, Evoloop-finite in 0.47 s against 17.4 s.

Optimisation trades depth for gates, the median depth rising from 27 to 51; depth itself costs a bit-sliced kernel nothing measurable ([`depth-report.txt`]). Synthetic networks of 320 to 384 gates and depths from 12 to 171 took no more time per gate as depth grew, on one CPU core in 64-bit words and in AVX2 registers or in the GPU's shared-tile kernel, which the gates bound (least-squares slopes negative); the GPU's plain kernel, bound by memory traffic or by dispatches, showed no trend with depth. Hutton32's 342 gates regrouped to depths 74 and 82 ran within 1.2 % of each other's throughput on the CPU and in the shared-tile kernel. What does cost, in AVX2 registers, is the number of values live at once: per gate, the larger optimised networks ran up to 38 % slower than as built, so that two of twelve measured pairs, `Langtons-Loops` and `Tempesti`, ran slower than their larger forms.

### D. Agreement with Golly

GHL's parsers for `.rule`, `.table` and `.tree` files were checked against the format specification [\[43\]] and, where it leaves a point open, against Golly's loader [\[6\]]: every file was run from random soups in Golly's RuleLoader and in GHL, final states compared, and every table compiled, its netlist checked against Golly. The files: 36 written for points of the specification (every pair of neighbourhood and symmetry, bound variables, outputs of every kind, the first of two sections, unknown sections, comments and whitespace), 150 random tables, the 62 rule files shipped with Golly and the four von Neumann-family tables. All 252 agree with Golly, as does the netlist of every table.

## IV. The Memo Engine

A universe's state is a hash-consed quadtree over *base tiles*, held as bit-planes: 8×8 cells for the 29- and 32-state rules, 16×16 for Life-like rules, 2×2 for rules without a compiled gate network. Every engine accepts and returns this state; engines with a cell format of their own (CPU or GPU tiles) convert only when the state is read.

The memo engine runs Gosper's recursion [\[7\]], (7) and (8), on that quadtree, depth-first on one thread, shaped by its dominant cost: memory latency, not instruction count. A hit is one node read. A miss is ten probes of the tables one level down (five nodes for the first half-step, four for the second, one for the result) and thirteen result reads, each a potential cache miss.

*Tables.* Each level owns an open-addressing table of node IDs, at most half full, with 32 bits of the node's hash beside each ID, so a probe reads one table line and touches a node only on a hash match. A node takes 32 bytes, its result beside its children; populations are counted on first use. On a miss the five nodes of the first half-step are mutually independent, as are the four of the second, so their hashes are computed and their table lines prefetched in one batch before any is read: this alone cut a 32-state counter's run time by a third.

*The floor.* Nothing is memoized below twice a base tile: a missed window of 16×16 cells of a 32-state rule, or 32×32 of a Life-like rule, is advanced by the gate network in registers, one row per lane, in five 256-bit registers for the 32-state window and four for the Life-like one, shifts supplying the neighbours. The base tile is the smallest square whose advance from a window of twice its side is worth more brute-force cell-updates than a table probe costs. On a dense grid this kernel sustains $3.9 \cdot 10^{9}$ cell-updates/s for Hutton32b and $1.7 \cdot 10^{10}$ for Life on one core. Rules without a network keep 2×2 base tiles, as in Golly's generic HashLife, a missed 4×4 window costing four table lookups or tree walks.

*Steps and memory.* A bulk run takes the largest fitting power of two as one HashLife step, as Golly's better configuration does on most patterns. The recursion cannot reclaim nodes mid-step: a step is abandoned once it has created as many nodes as the memory limit holds, or once a table would grow past the limit in bytes or fails to allocate, and retaken in shorter steps after the tables are rebuilt from the nodes reachable from the root.

*Threads.* The recursion also runs on several threads sharing the tables for a step, inserting by compare-and-swap on table slots and claiming result slots so that each result is computed once, cell for cell as on one thread. Four cores shorten wide universes (65,536 generations of the Hutton32 replicator from 2.84 s to 2.72 s, [`squares.rle`] from 1.03 s to 0.82 s, the 32×32 movie from 1.91 s to 1.54 s) and lengthen narrow ones, whose requests wait for one another (a self-replicator's tape from 0.73 s to 1.53 s). In the CPU race four threads made four suite cases faster, by up to 1.29 times, and fourteen slower, down to 0.48 times. None of three automatic choices we measured was right often enough to become the default; the caller decides.

## V. Plain-Cell Engines

A plain-cell engine stepping every cell every generation excels only where everything changes. GHL's three step less, each by one instance of (2): where a place's surroundings equal those of one period ago, its next state is what memory already holds. They differ in period and grain: strips of rows against two generations ago on the CPU (10), single cells against the previous generation for rules without a compiled network (11), tiles against $k$ generations ago on the GPU (14).

### A. Sparse tiles on the CPU

CPU plain cells keep the universe as bit-plane tiles of 64×64 cells. Like a QuickLife block, a tile holds two states, the even and the odd generation: each generation overwrites the state of two generations before, compared in passing. A tile whose state and inputs equal those of two generations ago reproduces what its other state already holds (10), so it is stepped only if it, or a neighbour's facing edge, changed against two generations ago. Still and period-two content thus costs nothing, unsought; the argument covers the alternating rules of a B0 rule, generation $t$ sharing its rule with generation $t - 2$. The same test applies within a stepped tile, per strip of four rows (sixteen per tile, one 256-bit register per plane): a strip is stepped only if it, an adjacent strip or the facing strip of a neighbouring tile changed, so a small moving or turning object costs its strips, not its tile. Tiles are created where a live edge reaches empty space, leaving the universe unbounded; many active tiles are stepped on every thread but one. Fig. 4 follows a soup of Life as it settles: in the end only its 17 escaping gliders are stepped, 72 strips among the 7,324 tiles held.

### B. Events for rules without a compiled network

A rule without a network, a rule tree for instance, gets plain cells by events, and so does a rule table whose network the CPU could only interpret (Section III-C): one state per cell in a rectangle growing along whatever moves, each generation evaluating, by table lookup or tree walk, only cells whose neighbourhood changed in the previous one (11). A turmite changes a cell or two per generation: on one from Golly's collection (`Highway2074575.rle`), 65,536 generations take the events 8.4 ms, the recursion 115 ms and Golly 92 ms.

![Plain cells on the CPU: the strips stepped as a soup settles, and events on a turmite](research/figures/fig_cpu_cells.svg)

**Fig. 4.** Plain cells on the CPU. Top: the suite's soup of Life, 256×256 cells, on CPU tiles at generations 4, 1,024 and 4,096, with the strips stepped to reach each of them, and the one tile in view still stepped at generation 4,096, enlarged: six strips around the last reaction are stepped, while blocks, beehives and blinkers rest. Below: the strips stepped in each of 65,536 generations, for the soup, which settles to 72 strips around 17 escaping gliders, and for [`squares.rle`], which stays busy; beside it, one glider's tile. Bottom: `Highway2074575.rle` on events, eight cells evaluated per generation in a grid grown to 47,089 cells. Every count is the engines' own.

### C. Active tiles on the GPU

![What the GPU costs: latencies and time per generation by grid side](research/figures/fig_gpu.svg)

**Fig. 5.** What the GPU costs. Random soups of growing side stepped on the GPU alone: time per generation of the plain kernel (whole grid, one generation per dispatch) and of the active tiles (64×48-cell tiles, 16 generations per dispatch), for Life (left) and Hutton32 (right), with the latency of one dispatch chained in a compute pass (dashed).

The GPU engine follows from Fig. 5: on the evaluation machine a dispatch chained after another in one compute pass costs about 3 µs whatever its size, a submission tens of microseconds, a dispatch with read-back 127 µs, while the kernels reach $2.0 \cdot 10^{12}$ cell-updates/s for Life and $7.6 \cdot 10^{11}$ for Hutton32. A plain kernel advancing the whole grid one generation per dispatch is thus latency-bound up to about $256^{2}$ cells for Hutton32 and $1024^{2}$ for Life, and an engine asking the GPU after every dispatch where the live cells lie would mostly await read-backs.

*The tile kernel.* A workgroup advances one tile of 64×48 cells (two 32-cell words by 48 rows, per bit-plane) by $k = 16$ generations in workgroup memory, from the tile plus a halo of $k$ rows above and below and one word on either side: after $g$ generations only cells $g$ or more from the loaded block's edge are correct, and the tile lies $k$ away. Beside each of the two cell buffers sits a flag word per tile: bit 0 records that the dispatch which wrote the buffer changed the tile's cells, bit 1 that the tile holds a live cell, bits 2 to 5 that a change occurred in the strip of $k$ cells along its top, bottom, left or right edge.

*Skipping exactly.* A workgroup first reads the previous dispatch's flags for its tile and eight neighbours; if none shows a change able to reach the tile (13), it writes nothing and returns, carrying its own flag over as unchanged. The skip is exact (14): a dispatch reads the buffer holding generation $t_{j}$ and writes the other, holding $t_{j} - k$; with no change between those generations in the tile and within $k$ cells around it, everything able to reach the tile in $k$ generations is as it was, so the tile at $t_{j} + k$ equals the tile at $t_{j}$ and at $t_{j} - k$, the very content of the buffer about to be written. A tile is therefore skipped exactly while its surroundings repeat with a period dividing $k$: empty space, still lifes, idle wires and clocks. Change travelling only $k$ cells in $k$ generations, a tile wakes for a neighbour's change only if it occurred in the facing strip, and for a corner neighbour only if both strips meeting at that corner changed, as any change in the corner square entails. After anything invalidating the flags, such as an upload, one dispatch steps every tile it covers.

*Light-cone regions.* A skipped tile still costs its launch, so a dispatch should cover no tile that nothing can have reached, and the host should know those tiles without asking the GPU where the cells lie. Locality suffices: whatever the rule, influence spreads one cell per generation (3). If every possibly live cell at the start of an epoch lies in a box $B$, then after $j$ dispatches of $k$ generations every live cell, and every cell differing from $k$ generations before, lies within $kj$ cells of $B$; dispatch $j$, counted from zero, can change only tiles within $k(j + 1)$ cells of $B$, exactly the set $R_{j}$ of (15) that it covers. The host computes an epoch's rectangles before recording the pass; each dispatch takes its rectangle's origin from its own record in one uniform buffer and its extent from its workgroup counts. Safety rests on one invariant: a tile outside the dispatched rectangle has both cell buffers empty and both flags zero. It holds after an upload, survives every dispatch because cells cannot leave the light cone, and lets a tile at the rectangle's edge read its outer neighbours' flags as unchanged.

*Lists.* From 256 tiles per rectangle, a dispatch splits in two. A scan, one invocation per tile, applies the wake test, carries idle tiles' flags over and appends each waking tile to a list while counting the workgroups of an indirect dispatch; the tile kernel then runs over the list alone. wgpu validates indirect dispatches with a dispatch of its own unless told otherwise; the counts being bounded by construction, validation is disabled. Where the rule keeps an empty neighbourhood empty at both parities, the kernel also skips evaluation for a warp whose 32 words are all empty.

*Variants and epochs.* Some circuits repeat with periods dividing 12 but not 16, so a kernel for $k = 12$ is compiled beside $k = 16$, as is the plain kernel restricted to the light cone, for content active everywhere. A run selects by trial: an occasional epoch goes to another variant, which takes over if 10 % faster; trials grow rarer while the incumbent prevails, and the plain kernel is tried only where nine tiles in ten changed. Algorithm 2 gives one epoch. Epochs start at 512 generations, 128 in a race, so that a losing GPU stops soon. During an epoch the GPU keeps its own record with atomics (the box of the tiles flagged in any dispatch, and the changed and live tiles summed over them); the host reads these 32 bytes at the epoch's end, and the box becomes the next $B$. The grid is allocated with room for the rest of a short run or a few epochs (at most 256 MiB a buffer), zeroed by the device and never uploaded whole: the host packs the base tiles' words, a kernel scatters each row into its grid word, and tiles outside the cone are never dispatched, so spare room costs nothing per generation. A grid whose box comes within an epoch's reach of its edge is copied into a larger one on the GPU; content whose box did not grow gets shorter epochs instead.

```
Algorithm 2  One epoch of the GPU's active tiles: m dispatches of k generations
Input: B, the box of the tiles flagged in the last epoch (every cell that may be live lies in it)

 1  for j = 0 .. m-1:  R_j <- the tiles within k(j+1) cells of B; write the record of dispatch j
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

Section VIII-B measures what each element is worth.

## VI. The Race

Algorithm 1 is a run of $T$ generations, the operation a caller requests: it admits the engines that may finish first (16), starts them (17) and keeps the first result (18).

```
Algorithm 1  Advance the universe by T generations (a bulk run)
Input: the state S, a quadtree root; the rule R; T

 1  E <- { the HashLife recursion }                                       (Section IV)
 2  if S suits plain cells (at most 2^18 places hold a base tile; at most 256 do, or a quarter of them or more are distinct):
 3      E <- E + { CPU tiles if R has a gate network, else events }       (Sections V-A, V-B)
 4  if T < 64: run the plain cells of E if it has them, else the recursion; return   (no race)
 5  if E has the CPU tiles and S has at most 4,096 base tiles: run them 4 generations;
        if no tile is active any more, finish on them and return
 6  if a GPU is configured and T <= 2^21:
 7      unless E has plain cells and S has more than 256 base tiles (wide content for plain cells):
            run the recursion alone for 1 ms; if it finished, return
 8      if S fits 256 MiB a buffer: E <- E + { the GPU's active tiles }    (Section V-C)
 9  start every engine of E from S, each on threads of its own:
10      plain cells on the CPU run at once where S has at most 256 base tiles or fewer than half of a
        generation's 16x16 blocks occurred in the two generations before it, else once the time passed
        is an eighth of their own estimate for the rest
11  the first engine to finish raises a cancel flag; its state is kept, the others stop
```

The recursion runs on its own thread, CPU tiles or events on the remaining ones, and the GPU's active tiles on one more, which records epochs, submits them and awaits each by polling, watching the cancel flag while the GPU computes. Once the first finisher raises that flag, the others stop at their next check: the recursion between nodes, the tiles between batches, the GPU thread while awaiting an epoch. The winner's state stays in its own form until read.

Any finisher's state may be kept, exactness resting on (4) and (2). Each engine computes the rule's own function, through a gate network verified against the rule table on every neighbourhood (Section III-C) or through the table itself. Each result held instead of computed, memo hit or unstepped tile, follows from an equality of states that implies equality of results; no hash is trusted without comparing what it stands for, and nothing is approximated.

A race is as fast as its first finisher slowed by what the others took from it: in (18) the winner needs $\tilde\vartheta_{e}$, not the $\vartheta_{e}$ it needs alone. Three rules of Algorithm 1 contain that price. First, plain cells divert cache and memory traffic from the recursion, hence run in earnest only where they can win (line 10). CPU tiles remember the 16×16 blocks of two generations and look up those of the third: where fewer than half were seen before, as in a soup, or the universe is small (at most 256 base tiles), they start at once on every thread but the recursion's; otherwise they wait until the time elapsed is an eighth of their own estimate for the rest, so a recursion finishing earlier was never disturbed and one finishing later costs them an eighth of their time. Universes falling quiet within four generations finish on the tiles before a second thread starts (line 5). Second, the GPU joins only runs of 64 to $2^{21}$ generations (line 6): shorter ones end before an upload pays, and from $2^{21}$ generations on dispatch latency alone, about a microsecond per generation for a tile of Hutton32, loses to the memo wherever content recurs (Fig. 6 shows the price where it does not). Third, the GPU joins only after the recursion has run alone for a millisecond, unless the universe is wide content for plain cells (line 7): the many runs over by then never pay for the GPU. CPU tiles moreover leave one core to the GPU thread, which would otherwise wait for a core between epochs, idling the GPU.

No rule models an engine's speed: they settle only who may join and how eagerly, from facts nearly free to establish (run length, universe size, share of new blocks).

![The race on one pattern](research/figures/fig_race.svg)

**Fig. 6.** The race on one pattern: [`squares.rle`] at each run length, its state taken from GHL's recursion, with Golly's time and the race's, the latter coloured by the first finisher; beneath, on logarithmic scales, the time of each engine alone, of the race on the CPU alone (rings) and with the GPU (dots), and of Golly 5.1 at its best. At $2^{22}$ generations the arrow marks Golly's time limit.

Fig. 6 follows the race on [`squares.rle`], a Hutton32 circuit of 274,950 cells computing the squares of the integers, over $2^{10}$ to $2^{22}$ generations. The circuit keeps producing new numbers, leaving HashLife little to reuse: Golly's time grows from 11.6 ms for $2^{10}$ generations to 87 s for $2^{20}$. The GPU's active tiles, fastest at every length, finish first in every race they join, making the race 2.0 to 30 times as fast as Golly, at 0.86 to 1.77 times the GPU's time alone, the upper figure in the shortest run, where the recursion first runs alone for a millisecond. On the CPU alone the tiles overtake the recursion from $2^{18}$ generations on (5.9 s against 6.6 s; 27 s against 39 s at $2^{20}$), yet the race keeps the recursion: most of the circuit's 16×16 blocks having occurred before, the tiles first wait for an eighth of their estimate, then run beside the recursion on one core fewer. Such caution costs up to a factor of 1.5 through $2^{20}$ generations. At $2^{22}$, which Golly did not finish within 150 s per configuration, the GPU does not join (line 6) and both races end with the recursion, after 227 s and 226 s; alone, the recursion takes 229 s, the CPU tiles 87 s and the GPU's active tiles 10.8 s. On a circuit computing new content throughout, the bound of line 6 thus costs a factor of 21 and the tiles' caution one of 2.6.

## VII. Evaluation Methodology

*Machine.* One desktop computer: an Intel Core i5-6600K (four cores, no simultaneous multithreading), 16 GB of memory and an NVIDIA GeForce RTX 5060 Ti under Windows 11, GHL's GPU code on wgpu 30 over Vulkan.

*Baseline.* Golly 5.1 [\[6\]], its command-line `bgolly` without rendering, in its best configuration per case: every algorithm accepting the rule (HashLife and QuickLife for Life-like rules, the built-in algorithm for the von Neumann family, RuleLoader for rule files), each at two steps, $2^{10}$ generations and the largest power of two dividing the run; the fastest configuration counts. Golly is timed without output, loading time subtracted, as the median of runs totalling at least a second (at most five); times under 30 ms as the median of 30 runs minus the median of 30 loads, taken in turns. Golly runs on one core.

*GHL.* Two configurations, timed one after the other for each case: the CPU alone (the default, in which the recursion races CPU tiles or events) and with the GPU as a third engine. The GPU's kernels of a rule given by a rule file are compiled once, untimed, before its cases are timed: the shader compiler needs up to a minute for a network of 4,210 gates. Each run starts from a fresh universe with a cold memo; creating the universe and loading the pattern are untimed, like Golly's loading; the time of `Universe::step` is the median of runs totalling a second (at most five). The recursion uses one core, CPU tiles the others.

*Correctness.* Every final state is compared with Golly's by fingerprint: population, bounding box and a hash of the cells. A fingerprint visits every live cell, which colonies of $10^{9}$ cells and more make too slow for either program; such a case is timed without it and its state is not compared.

*Benchmarks.* Table II lists the four sets. The suite holds the patterns on which earlier versions of GHL were developed, at run lengths from 1,024 to $4.3 \cdot 10^{9}$ generations, and random soups of nine Life-like rules, five with B0; bench-xl holds every pattern at hand whose rule both programs run unbounded: those of Golly 5.1's folders of its HashLife family, of this repository and of an older Golly (3.2), each counted once by content, each run for 65,536 generations and, taken from the rules in turn, 126 of them also for 4,096 or $2^{20}$ ($2^{20}$ where Golly's 65,536 took under half a second). Golly is cut off after 30 s per configuration there, GHL after 30 s.

**TABLE II.** The benchmark sets

| Set | Size | Rules | Generations per run | Shown in |
|---|---|---|---|---|
| the suite, [`vs_golly_suite.tsv`] | 56 cases of 31 patterns and 7 random soups | Hutton32, Hutton32b, Nobili32, JvN29; Life and 8 other Life-like rules | 1,024 to 4,311,744,512 | Fig. 7 |
| bench-xl, [`bench_xl_suite.py`] | 512 cases of 386 patterns: Golly 5.1's pattern folders, this repository's, an older Golly's | 79 rules: Life-like, von Neumann's family, 33 tables with an embedded network, rule trees | 65,536 each; 4,096 or $2^{20}$ for 126 | Figs. 7, 8 |
| rule files, [`rule_oracle.py`] | 252 files: 36 for the specification, 150 random, Golly's 62, 4 of von Neumann's family | every neighbourhood and symmetry Golly offers | 40, from two soups | Section III-D |
| GPU kernels, [`gpubench.rs`] | random soups of 7 sides, $64^{2}$ to $8192^{2}$ cells, × 2 kernels | Life, Hutton32 | 256, the best of three runs after one warm-up | Fig. 5 |

## VIII. Results

Three questions are answered: whether the race outruns Golly's best configuration case by case, on GHL's development patterns and on every pattern at hand; whether every engine earns its place (both Section VIII-A); and what each element of the GPU engine is worth (Section VIII-B).

### A. Against Golly, case by case

![GHL against Golly 5.1 at its best, case by case](research/figures/fig_suite.svg)

**Fig. 7.** GHL against Golly 5.1 at its best on 56 cases under 40 rules: the suite's cases of von Neumann's family and of Life, then cases of bench-xl, one per rule, under each rule the case that took Golly longest, for the rules where that took longest; per case (pattern, rule, run length) the ratio of Golly's time to GHL's with the CPU alone (ring) and with the GPU in the race (dot), coloured by the first finisher, and Golly's own time.

With the CPU alone GHL is faster than Golly on all 56 cases of the suite, by a median factor of 2.4 and never less than 1.08; with the GPU in the race, again on all 56, by a median factor of 2.9 and at least ten on 18. Fig. 7 shows its cases of von Neumann's family and of Life beside cases of every other kind of rule from bench-xl.

Those 18, all finished first by the GPU's active tiles, are of three kinds. Seven are random soups, where blocks rarely recur and Golly's best is QuickLife: 13 to 144 times. Nine are patterns of the 29- and 32-state rules (the Hutton32 replicator, the 32×32 movie, [`squares.rle`], [`chaotic.rle`], JvN29's small self-replicator and partial constructor) run for 4,096 to 262,144 generations: 12 to 29 times. Two are the dense ROMs of 2.3 and 9.5 million cells, whose content does not repeat within the run: 56 and 61 times with the CPU alone, 986 and 2,077 times with the GPU. Long runs, of $2^{20}$ generations and more, go to the recursion, 1.1 to 6.5 times faster than Golly's HashLife or built-in algorithm. Of nine patterns run at several lengths, three went to the GPU's tiles in short runs and to the recursion in long ones; none reverted to plain cells as the run grew.

![bench-xl: GHL against Golly 5.1 on every pattern at hand, with the CPU alone and with the GPU in the race, as ratios of times by Golly's time and as GHL's cell-updates per second by GHL's time](research/figures/fig_bench_xl.svg)

**Fig. 8.** bench-xl, 512 cases from 386 patterns under 79 rules, against Golly 5.1 at its best: two marks per case both programs finished, a ring for the CPU alone and a dot for the GPU in the race, joined by a line where they differ, coloured by the first finisher and shaped by the kind of rule; dashed circles mark the cases timed without comparing final states. Left: Golly's time across and the ratio of the two times up. Right: GHL's time across and GHL's cell-updates per second up, a case's cell-updates being the cells of its pattern's bounding box as loaded times the generations run; a case's two runs did the same work, so the line joining them has slope −1.

bench-xl (Fig. 8) widens the comparison to every pattern at hand. Both programs finished 498 of its 512 cases; with the CPU alone GHL was faster on 455, by a median factor of 2.1, and with the GPU in the race on 435, by a median factor of 2.0 but at least ten times on 47 cases against 23. In cell-updates per second (Fig. 8, right) the median case runs at $2.3 \cdot 10^{11}$ with the CPU alone and at $2.9 \cdot 10^{11}$ with the GPU, against $1.3 \cdot 10^{11}$ in Golly; GHL's rates span 17 orders of magnitude, up to $4.8 \cdot 10^{20}$, since a run the recursion leaps through counts every cell of every generation it stands for. By kind of rule, with the CPU alone: von Neumann's family 62 of 63, Life-like rules 244 of 254, rule trees 30 of 32, the other tables 119 of 149 at a median of 1.5, many of whose patterns take Golly under a millisecond. Those tables gain most from the GPU, which runs their embedded networks: `HPP-demo.rle`, a lattice gas, is 2,470 times faster than Golly, which needs 24 s for its 4,096 generations, Evoloop-finite 47 times and the circle generator 35 times, against 1.3 to 3.3 times with the CPU alone. The largest gains, 3,951 and 5,423 times on the CPU alone, occur on two rules with B0 and without S8, which Golly's HashLife refuses and its QuickLife runs unmemoized, whereas GHL's recursion memoizes them as alternating rules.

Of the 43 losses with the CPU alone, 31 take Golly under two milliseconds, where the fixed costs of a run decide (counting the universe, loading the tiles, starting a second thread); six are small objects that move or turn under Life-like rules, a spaceship among them, whose few active cells the CPU tiles step in strips 64 cells wide, where QuickLife's smaller units follow them more closely; six more are at most 2.1 times slower: two runs of a Codd constructor, two of Banks-III's demonstration, Langton's ant and a turmite over $2^{20}$ generations. With the GPU in the race 63 cases are lost: joining costs most where a run is shortest (on the 70 cases Golly finishes in under a millisecond the median ratio falls from 1.06 to 0.83), and 27 cases won by the CPU alone are lost, 13 of them under 2 ms in Golly; Banks-IV's constructor is the costliest, 3.7 times faster than Golly without the GPU and 0.99 times with it. Five self-replicating loops end their $2^{20}$ generations as colonies of $10^{9}$ cells and more, too many for the fingerprint in either program: they were timed without it, 1.5 to 3.0 times faster than Golly, and their states were not compared. Of the remaining cases, ten were finished by GHL alone, among them the two ROMs, which Golly did not run for 65,536 generations within 30 s per configuration, and four by neither.

Each engine finishes first on some cases, none on all. On the suite with the CPU alone the recursion finished first in 43 cases and the CPU tiles in 13; with the GPU its active tiles took 24, the recursion 31 and the CPU tiles one, a B0/S soup that settles into period two at once and finishes on the tiles after four generations (Algorithm 1, line 5). On bench-xl with the CPU alone the recursion took 422 cases, the CPU tiles 43 and the events 33, the turmites among them; with the GPU the recursion took 394, the GPU's tiles 66, the events 24 and the CPU tiles 14. Where engines differ, they differ widely: adding the GPU's tiles multiplies the race's speed by 34 on the larger ROM and by 21 to 28 on three soups, yet no plain-cell engine on this GPU can advance $2^{24}$ generations in under 3 s, at a chained dispatch per 16 generations, where the recursion advances a Unit Life Cell in 20 ms. The race separates such cases without a rule naming them.

A GPU that joins without winning taxes the race, most clearly on a 256×256 soup of Life run for 65,536 generations and won by the recursion in both configurations: 2.8 times faster than Golly without the GPU, 1.3 times with it. On the eleven other cases of at most $2^{21}$ generations not won by the GPU's tiles, the configurations differ by no more than on the 20 runs too long for the GPU to join, on which both execute the same code (Section IX-C).

### B. What the GPU's design is worth

Table III isolates the elements of Section V-C on the cases where each mattered: each row times the build preceding an element against the build containing it, on the same day, with the GPU engine alone unless stated.

**TABLE III.** What each element of the GPU's engine is worth, on the case where it mattered: the build before the element against the build with it (from the measurements recorded in [`implementation.md`], Section 9)

| Element (Section V-C) | Case | Without | With |
|---|---|---|---|
| the tile kernel with flags: 16 generations per dispatch, tiles whose surroundings repeat skipped, one rectangle per epoch | soup 2048×2048, B3/S23, 4,096 generations | 125.7 ms (the plain kernel: the whole grid, one generation per dispatch) | 86.5 ms |
| light-cone regions, and the grid uploaded directly | the same soup | 86.5 ms | 35.7 ms |
| lists of the tiles to step | soup 256×256, B3/S23, 65,536 generations | 2.52 s | 0.166 s |
| edge strips | [`squares.rle`], the Hutton32 replicator, the 32×32 movie; 65,536 generations | 0.236, 0.794, 0.636 s | 0.175, 0.530, 0.447 s |
| narrow tiles, 64×48 cells instead of 192×32 | the Hutton32 replicator, 65,536 generations | 0.534 s | 0.331 s |
| a variant for $k = 12$ | the Hutton32 replicator, 65,536 generations | 0.331 s | 0.253 s |
| a record of 32 bytes per epoch | [`mosquito5.mc`], $2^{20}$ generations, GPU in the race | 1.07 s | 0.45 s |
| base tiles scattered into the grid on the GPU | uploading [`lotr1.ANSI-1M.rle`], 148,221 base tiles | 48 ms | 11.8 ms |
| polling for the cancel flag | [`codon4-auto-retract.rle`], 65,536 generations, GPU in the race | 49 ms | 35 ms |

Flags ended the stepping of empty margin but still launched it; the light cone removed the launches. Lists matter where activity is scattered over a wide rectangle, as a soup's gliders spread over 33,000 cells across; edge strips matter in circuits, whose changes are mostly signals inside wires, far from a tile's edge. Narrow tiles spread sparse activity over more of the GPU's 36 multiprocessors: a workgroup runs on one multiprocessor, so a wide tile queues sixteen warps' sixteen generations there. Reading 32 bytes instead of every tile's flags matters because the host recursion runs beside the GPU thread in the race.

## IX. Discussion

### A. Where ten times Golly is not reached

Cases below ten times Golly form four groups, none of which faster plain cells would help much. *Runs of $2^{20}$ generations and more* belong to HashLife: Golly's best configuration there is its own HashLife or built-in algorithm, beaten by the recursion (Section VIII-A) but beyond plain cells; the GPU joins runs of $2^{20}$ generations, loses them, and stays out of longer ones. Only a memo engine faster than the host recursion would move these, which its multithreaded form is not yet (Section IV). *Runs short anyway*, a few milliseconds or less in Golly: a submission and a read-back alone take 0.16 ms, so ten times Golly would leave the GPU almost no time. *Small universes with little activity*: a few tiles step sixteen generations of a several-hundred-gate circuit one after another, with a scan, a launch and a wait between dispatches, about 2.5 µs per generation whatever the GPU's width; Golly needs 4.4 µs per generation on such a 32-state counter. *A soup's gliders over a long run*: the light-cone rectangle spans every glider, every dispatch scans it, and the recursion wins; a list of active tiles carried from dispatch to dispatch, replacing the scanned rectangle, would serve this group.

### B. A memo table on the GPU

GHL also contains a GPU memo engine: tables of tile IDs in GPU memory under a lock-free claim protocol, a hit path advancing a grid of tile IDs by one probe per tile, and a level-synchronous recursion resolving misses in waves of dispatches, with an atlas of windows advanced by the tile kernel. Though exact, and very fast on its hit path once its table has learned the content, it never helped in the race. From a cold start, learning included, its misses resolved on the GPU were 4 to 32 times slower than the same misses resolved on the host; a run needing new content at every level gains nothing from a memo, and a recurring one is served well by the host recursion. It is therefore excluded from the race, the plain cells of Section V-C being the GPU's contribution.

### C. Threats to validity

*Fairness.* Golly runs on one core, GHL on four and, with the GPU, on a device Golly does not use. The CPU-only configuration already occupies all four cores, CPU tiles running on all but the recursion's; the recursion is single-threaded in every result reported. The comparison is with the program users run, in its best configuration per case, not with a parallel HashLife, none of which is known to outrun a single-threaded one [\[10\]].

*One machine.* GPU latencies varied between sessions of one day: a chained dispatch took 3.1 µs in one and 3.8 µs in another, a submission 35 µs and 74 µs. The ratio of CPU to GPU speed deciding who wins a race, the cases won by the GPU may differ on another machine.

*Repeatability.* The two configurations were timed one after the other, and on the 20 suite cases of more than $2^{21}$ generations, which the GPU does not join, they execute the same code. There the speed-up over Golly measured for one configuration was 0.90 to 1.41 times that of the other, 1.00 at the median. Six of the 56 CPU-only wins (1.08 to 1.31 times Golly) and two with the GPU (1.28 and 1.34) are narrower than that spread and should be read as parity.

*Few held-out patterns.* The suite holds the patterns GHL was developed on, and the patterns of Golly 5.1's folders, 256 of bench-xl's 386, were measured at 65,536 generations while the engines and the race constants, (16) and (17), were being built. bench-xl's other patterns and its runs of 4,096 and $2^{20}$ generations were not, though the CPU's treatment of embedded table networks was chosen on ten of its patterns (Section III-C). The results describe the race on content of these kinds, not on content unlike all of it.

*What was compared.* GHL reads Golly's HashLife family: B/S rules, rule tables and rule trees. Rules of other Golly algorithms (Generations, Larger-than-Life, non-totalistic and Margolus rules) and patterns in MCell format lie outside both comparisons. Of bench-xl's 512 cases, four were finished by neither program within its limit (30 s per Golly configuration, 30 s for GHL), unboundedly growing patterns under three rule trees and a Life-like rule, and ten by GHL alone.

## X. Conclusion

Whether memoization or plain cells advance a cellular automaton faster depends on content and run length; racing exact engines makes the prediction unnecessary, the first finisher holding the answer. GHL derives exactness from one locality property of radius-1 rules and from rule circuits verified on every neighbourhood; speed from a recursion organised around memory latency, bit-sliced circuits of a few hundred gates, and GPU tiles advancing sixteen generations per dispatch while stepping exactly the tiles whose surroundings changed; cheap losses from holding CPU plain cells back where content recurs and sparing the GPU engine any read-back inside an epoch. On one desktop computer it outruns Golly 5.1 in its best configuration on all 56 cases of a suite, with the CPU alone and with the GPU, by at least ten on 18 of them with the GPU and by over a thousand on dense universes of non-repeating content, and on 455 of the 498 cases of bench-xl that both programs finished, drawn from every pattern at hand under 79 rules, every final state compared equalling Golly's. Where the factor of ten is missed, the run belongs to HashLife, is too short to amortise a submission, or is too small to fill a GPU; next come a memo engine outrunning the host recursion on long runs and lists of active tiles carried from dispatch to dispatch.

## Acknowledgment

*[To be completed by the authors. Funding: not stated. IEEE requires disclosure of AI-generated content: the authors must state where and how an AI assistant was used for this text, its figures and the measurement harness, and confirm their review of it.]*

## References

Sources marked † were read as abstract or secondary summary only.

[1] T. Hutton, "JvN29.table," Golly rule table repository. [Online]. Available: http://gollygang.github.io/ruletablerepository/downloads/JvN29.table  
[2] T. Hutton, "Nobili32.table," Golly rule table repository. [Online]. Available: http://gollygang.github.io/ruletablerepository/downloads/Nobili32.table  
[3] T. Hutton, "Hutton32.table," Golly rule table repository. [Online]. Available: http://gollygang.github.io/ruletablerepository/downloads/Hutton32.table  
[4] "TheRules," GollyGang/ruletablerepository wiki, GitHub. [Online]. Available: https://github.com/gollygang/ruletablerepository/wiki/TheRules  
[5] "Hutton32b.rule," Hutton32-Computer repository. [Online]. Available: https://github.com/FredericaBernkastel/Hutton32-Computer/blob/master/doc/Hutton32b.rule  
[6] The Golly Gang, Golly 5.1, branch `master`, commit 53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e (2026-11-15); source files [`ghashbase.h`], [`ghashbase.cpp`], [`hlifealgo.cpp`], [`ruletable_algo.cpp`], [`jvnalgo.cpp`]. [Online]. Available: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/  
[7] R. W. Gosper, "Exploiting regularities in large cellular spaces," *Physica D*, vol. 10, no. 1–2, pp. 75–80, 1984, doi: 10.1016/0167-2789(84)90251-3.  
[8] A. P. Goucher, "lifelib." [Online]. Available: https://gitlab.com/apgoucher/lifelib  
[9] T. Rokicki, "lockstep hashlife," golly-test mailing list, 2014. [Online]. Available: https://sourceforge.net/p/golly/mailman/message/32515364/  
[10] T. Rokicki, "Life algorithms," G4G13, 2018. [Online]. Available: https://www.gathering4gardner.org/g4g13gift/math/RokickiTomas-GiftExchange-LifeAlgorithms-G4G13.pdf  
[11] C. E. LaForest, "HashLife on GPU," 2010. [Online]. Available: https://fpgacpu.ca/writings/HashLife-GPU.pdf  
[12] das67333, "gol_engines," 2026. [Online]. Available: https://github.com/das67333/gol_engines  
[13] M. A. Awad, S. Ashkiani, S. D. Porumbescu, M. Farach-Colton, and J. D. Owens, "Better GPU hash tables," arXiv:2108.07232, 2021.  
[14] D. Jünger, R. Kobus, A. Müller, C. Hundt, K. Xu, W. Liu, and B. Schmidt, "WarpCore: A library for fast hash tables on GPUs," in *Proc. IEEE 27th Int. Conf. High Performance Computing, Data, and Analytics (HiPC)*, 2020, pp. 11–20, doi: 10.1109/HiPC50609.2020.00015.  
[15] H. McCoy and P. Pandey, "WarpSpeed: A high-performance library for concurrent GPU hash tables," arXiv:2509.16407, 2025.  
[16] M. S. H. Polak, D. Troendle, and B. Jang, "Hive hash table: A warp-cooperative, dynamically resizable hash table for GPUs," arXiv:2510.15095, 2025.  
[17] T. Fujita, K. Nakano, and Y. Ito, "Fast simulation of Conway's Game of Life using bitwise parallel bulk computation on a GPU," *Int. J. Found. Comput. Sci.*, vol. 27, no. 8, pp. 981–1003, 2016, doi: 10.1142/S0129054116500404.  
[18] J. Dijkstra and J. Brouwer, "Game of Life: How a nerdsnipe led to a fast implementation of game of life," Binary Banter, Jun. 29, 2023. [Online]. Available: https://binary-banter.github.io/game-of-life  
[19] ErikFrankling, "auto: How fast can cellular automata go on one gaming GPU?" 2026. [Online]. Available: https://erikfrankling.github.io/auto/  
[20] J. Signorini, "How a SIMD machine can implement a complex cellular automata? A case study: von Neumann's 29-state cellular automaton," in *Proc. 1989 ACM/IEEE Conf. Supercomputing (Supercomputing ’89)*, 1989, pp. 175–186, doi: 10.1145/76263.76282. †  
[21] J. Meng and K. Skadron, "Performance modeling and automatic ghost zone optimization for iterative stencil loops on GPUs," in *Proc. 23rd Int. Conf. Supercomputing (ICS ’09)*, 2009, pp. 256–265, doi: 10.1145/1542275.1542313.  
[22] J. Holewinski, L.-N. Pouchet, and P. Sadayappan, "High-performance code generation for stencil computations on GPU architectures," in *Proc. 26th ACM Int. Conf. Supercomputing (ICS ’12)*, 2012, pp. 311–320, doi: 10.1145/2304576.2304619.  
[23] J. Maczan, "Characterizing WebGPU dispatch overhead for LLM inference across four GPU vendors, three backends, and three browsers," arXiv:2604.02344, 2026.  
[24] S. Rafler, "Generalization of Conway's 'Game of Life' to a continuous domain – SmoothLife," arXiv:1111.1567, 2011.  
[25] B. W.-C. Chan, "Lenia: Biology of artificial life," *Complex Systems*, vol. 28, no. 3, pp. 251–286, 2019, doi: 10.25088/ComplexSystems.28.3.251.  
[26] rivesunder, "Faster convolutions and cellular automata in Julia with NNlib: 2.7X faster than PyTorch," SortaSota, Sep. 27, 2021. [Online]. Available: https://rivesunder.github.io/SortaSota/2021/09/27/faster_life_julia.html  
[27] Boris, "Accelerated Game of Life with CUDA / Triton," BorisTheBrave.Com, Sep. 11, 2025. [Online]. Available: https://www.boristhebrave.com/2025/09/11/accelerated-game-of-life-with-cuda-triton/  
[28] E. G. Ulrich, "Exclusive simulation of activity in digital networks," *Commun. ACM*, vol. 12, no. 2, pp. 102–110, 1969, doi: 10.1145/362848.362870.  
[29] E. Biham, "A fast new DES implementation in software," in *Fast Software Encryption (FSE 1997)*, Lecture Notes in Computer Science. Springer, 1997, pp. 260–272, doi: 10.1007/BFb0052352.  
[30] R. L. Rudell and A. Sangiovanni-Vincentelli, "Multiple-valued minimization for PLA optimization," *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 6, no. 5, pp. 727–750, Sep. 1987, doi: 10.1109/TCAD.1987.1270318.  
[31] J. Rajski and J. Vasudevamurthy, "The testability-preserving concurrent decomposition and factorization of Boolean expressions," *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 11, no. 6, pp. 778–793, Jun. 1992, doi: 10.1109/43.137523.  
[32] A. Mishchenko, R. Brayton, J.-H. R. Jiang, and S. Jang, "Scalable don't-care-based logic optimization and resynthesis," *ACM Trans. Reconfigurable Technol. Syst.*, vol. 4, no. 4, pp. 1–23, Dec. 2011, doi: 10.1145/2068716.2068720.  
[33] S.-Y. Lee, H. Riener, A. Mishchenko, R. K. Brayton, and G. De Micheli, "A simulation-guided paradigm for logic synthesis and verification," *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 41, no. 8, pp. 2573–2586, Aug. 2022, doi: 10.1109/TCAD.2021.3108704.  
[34] R. Brayton and A. Mishchenko, "ABC: An academic industrial-strength verification tool," in *Computer Aided Verification (CAV 2010)*, Lecture Notes in Computer Science. Springer, 2010, pp. 24–40, doi: 10.1007/978-3-642-14295-6_5.  
[35] R. E. Bryant, "Graph-based algorithms for Boolean function manipulation," *IEEE Trans. Comput.*, vol. C-35, no. 8, pp. 677–691, Aug. 1986, doi: 10.1109/TC.1986.1676819.  
[36] K. S. Brace, R. L. Rudell, and R. E. Bryant, "Efficient implementation of a BDD package," in *Proc. 27th ACM/IEEE Design Automation Conf. (DAC ’90)*, 1990, pp. 40–45, doi: 10.1145/123186.123222.  
[37] B. A. Huberman, R. M. Lukose, and T. Hogg, "An economics approach to hard computational problems," *Science*, vol. 275, no. 5296, pp. 51–54, 1997, doi: 10.1126/science.275.5296.51.  
[38] C. P. Gomes and B. Selman, "Algorithm portfolios," *Artificial Intelligence*, vol. 126, no. 1–2, pp. 43–62, 2001, doi: 10.1016/S0004-3702(00)00081-3.  
[39] A. D. Robison, "Fast computation of additive cellular automata," *Complex Systems*, vol. 1, 1987. [Online]. Available: https://content.wolfram.com/sites/13/2018/02/01-1-15.pdf  
[40] C. Moore, "Predicting nonlinear cellular automata quickly by decomposing them into linear ones," *Physica D*, vol. 111, no. 1–4, pp. 27–41, 1998, doi: 10.1016/S0167-2789(97)80003-6.  
[41] D. Griffeath and C. Moore, "Life without Death is P-complete," *Complex Systems*, vol. 10, 1996. [Online]. Available: https://content.wolfram.com/sites/13/2018/02/10-6-3.pdf  
[42] R. Yadav, "Why branching is bad on GPUs," *Before GPU Engineering*, part "Inside the Silicon," ch. 8, Jun. 22, 2026. [Online]. Available: https://before-gpu-engineering.github.io/BEFORE-GPU-ENGINEERING/inside-the-silicon/chapter-8.html  
[43] "TheFormat," GollyGang/ruletablerepository wiki, GitHub. [Online]. Available: https://github.com/gollygang/ruletablerepository/wiki/TheFormat

## Appendix A. Reproducing the Results

Every figure and table of results is rebuilt from the repository with the commands of Table IV. The harness needs Rust, Python 3, a GPU with Vulkan or DX12 and, for Golly's side, Golly 5.1's `bgolly` (taken from `$BGOLLY` or Golly's Windows install path); Golly's times are cached in [`golly.tsv`], where a deleted row is measured again. Timings need an otherwise idle machine.

**TABLE IV.** One command per result (from the repository's root; `--out FILE` writes a log)

| Result | Commands |
|---|---|
| Fig. 1 | `cargo run --release -p ghl --example figdata`; `cargo run --release -p ghl --example overview -- --out research/out/overview_ghl.json`; in `research`, `cargo run --release -- gpu-mem` (its output is the log `gpu-mem.txt`); `python research/tools/fig_overview.py` |
| Figs. 2, 3 | `cargo run --release -p ghl --example figparts`; in `research`, `python bitslice/emit.py ../ghl/src/rule/generated/hutton32b.netlist bitslice/current` and the same with `bitslice/scalar.py`; `bash research/reproduce.sh rule-forms-gpu rule-forms-cpu rule-compile`; `python research/tools/cpu_caches.py`; `python research/tools/fig_rule.py` |
| Fig. 4 | `cargo run --release -p ghl --example figparts`; `python research/tools/fig_cpu.py` |
| Fig. 5 | `cargo run --release -p ghl --example gpubench`; `python research/tools/fig_results.py` |
| Fig. 6 | `python ghl/tests/fixtures/vs_golly.py --suite ghl/tests/fixtures/vs_golly_runlength.tsv --ghl gpu,auto,host,tiles,shared --timeout 150`, the same with [`vs_golly_runlength_4m.tsv`] and `--timeout 600`; `python research/tools/fig_overview.py` |
| Fig. 7 | `python ghl/tests/fixtures/vs_golly.py --ghl auto,gpu`; bench-xl as for Fig. 8; `python research/tools/fig_results.py` |
| Fig. 8 | `bash research/tools/bench_xl.sh` (writes the suite with `research/tools/bench_xl_suite.py` if it is missing, then Golly's times, then GHL's in both configurations; about three hours, most of it Golly's long runs); `python research/tools/bench_xl_cells.py` (every pattern's bounding box, for the cell-updates); `python research/tools/fig_results.py` |
| Section III-C, networks on the CPU | `python research/tools/table_networks_cpu.py --out LOG` |
| Table I | the netlist files in [`generated/`]; `cargo run --release -p ruletable2netlist -- RULE --seconds S --out DIR` |
| Section III-C, every table | `python research/tools/make_circuit_bundle.py` packs the compiler, the tables and the smallest known networks; on a Linux machine, `python3 run_circuits.py` in the unpacked bundle ([`research/batch/`]); the results in [`circuits/`], each network proven again by `ruletable2netlist RULE --check NETLIST` (`proofs.txt`) |
| Section III-C, depth | in `research`, `python tools/depth_synth.py out/depth/nets --gates 342 --depths 8,16,24,32,48,64,80,96,128,171` and `python tools/depth_variants.py NETLIST out/depth/nets` write the networks beside the batch's, `bash tools/depth_series.sh ./target/release/ca-research` times them, `python tools/depth_report.py LOG` sums up ([`depth-series.txt`]) |
| Section III-D | `python ghl/tests/fixtures/rule_oracle.py` |

The logs behind every number of this paper are in [`2026-11-29/`] and [`2026-11-30/`], where the Nobili32 cases were timed again with the gate network of Table I (`vs_golly.py --only codon4`), and the history of the implementation, with the measurements of its earlier designs, in [`implementation.md`].

<!-- link targets -->
[`squares.rle`]: research/patterns/misc/squares.rle
[\[1\]]: #references
[\[2\]]: #references
[\[3\]]: #references
[\[4\]]: #references
[\[5\]]: #references
[\[6\]]: #references
[\[7\]]: #references
[\[8\]]: #references
[\[9\]]: #references
[\[10\]]: #references
[\[11\]]: #references
[\[12\]]: #references
[\[13\]]: #references
[\[14\]]: #references
[\[15\]]: #references
[\[16\]]: #references
[\[17\]]: #references
[\[18\]]: #references
[\[19\]]: #references
[\[20\]]: #references
[\[21\]]: #references
[\[22\]]: #references
[\[23\]]: #references
[\[24\]]: #references
[\[25\]]: #references
[\[26\]]: #references
[\[27\]]: #references
[\[28\]]: #references
[\[29\]]: #references
[\[30\]]: #references
[\[31\]]: #references
[\[32\]]: #references
[\[33\]]: #references
[\[34\]]: #references
[\[35\]]: #references
[\[36\]]: #references
[\[37\]]: #references
[\[38\]]: #references
[\[39\]]: #references
[\[40\]]: #references
[\[41\]]: #references
[\[42\]]: #references
[`implementation.md`]: implementation.md
[`hutton32b_8bit_counter.rle`]: research/patterns/presets/hutton32b_8bit_counter.rle
[\[43\]]: #references
[`table-networks-cpu.tsv`]: research/logs/2026-12-01/table-networks-cpu.tsv
[`depth-report.txt`]: research/logs/2026-11-30/depth-report.txt
[`vs_golly_suite.tsv`]: ghl/tests/fixtures/vs_golly_suite.tsv
[`bench_xl_suite.py`]: research/tools/bench_xl_suite.py
[`rule_oracle.py`]: ghl/tests/fixtures/rule_oracle.py
[`gpubench.rs`]: ghl/examples/gpubench.rs
[`chaotic.rle`]: research/patterns/misc/chaotic.rle
[`mosquito5.mc`]: research/patterns/life/mosquito5.mc
[`lotr1.ANSI-1M.rle`]: research/patterns/misc/extra/lotr1.ANSI-1M.rle
[`codon4-auto-retract.rle`]: research/patterns/Self-Rep/JvN/codon4-auto-retract.rle
[`ghashbase.h`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/ghashbase.h
[`ghashbase.cpp`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/ghashbase.cpp
[`hlifealgo.cpp`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/hlifealgo.cpp
[`ruletable_algo.cpp`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/ruletable_algo.cpp
[`jvnalgo.cpp`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/jvnalgo.cpp
[`golly.tsv`]: research/out/vs_golly/golly.tsv
[`vs_golly_runlength_4m.tsv`]: ghl/tests/fixtures/vs_golly_runlength_4m.tsv
[`generated/`]: ghl/src/rule/generated/
[`research/batch/`]: research/batch/README.md
[`circuits/`]: research/logs/2026-12-01/circuits/
[`depth-series.txt`]: research/logs/2026-11-30/depth-series.txt
[`2026-11-29/`]: research/logs/2026-11-29/
[`2026-11-30/`]: research/logs/2026-11-30/
