# paper.md rewrite: outline (IEEE, Markdown)

Title: GHL: Racing HashLife Against Bit-Sliced Active Tiles for Exact Cellular Automata on the CPU and GPU

Fig. 1 (headline, above abstract; data-driven): one pattern, the rule's gate network, the three
engines' own data on it (quadtree/memo levels; host 64x64 tiles with 4-row strips stepped; GPU
64x48 active tiles with flags and light-cone rectangles of one epoch), the race on a timeline,
and the result against Golly across the suite. Terms defined in the figure.

Abstract (<= 250 words, by universe class, no pattern names). Index Terms.

I. Introduction
  - exact simulation of radius-1 CAs; Golly = state of the art: HashLife wins on recurring content,
    QuickLife on small active content, nothing exploits a GPU; dense new content defeats memo.
  - winner depends on content and run length, changes in a run, cannot be predicted cheaply
    (choosers built and failed: threads, region controller) -> race instead.
  - contributions (5), roadmap.
II. Background and related work
  A. HashLife, Golly (HashLife, QuickLife, JvN, RuleLoader), lifelib
  B. Parallel HashLife and HashLife on GPUs (Rokicki, LaForest, gol_engines)
  C. Brute force on GPUs; bit slicing; temporal blocking of stencils (ghost zones)
  D. Activity: QuickLife's change detection, event-driven simulation
  E. Racing algorithms: algorithm portfolios
  F. Not pursued: FFT, closed forms (keep short)
III. Overview of GHL
  - rule model (Golly HashLife family; B0 conversion), representation (quadtree of base tiles on
    bit-planes), the engines, the race. Algorithm 1 (bulk run).
IV. Rules as bit-sliced gate networks
  - Life-like adder tree; tables compiled by ruletable2netlist (expansion as Golly, symmetry,
    simplification, fast extract, resubstitution, cut rederivation, exhaustive check).
  - TABLE I: the canonical circuits (read from the netlist files).
  - rules without a network: table / tree lookups (2x2 base tiles).
  - parser agreement with Golly: 252/252 rule files.
V. The memo engine: a HashLife recursion for memory latency
  - base tiles (8x8 for 5-plane rules, 16x16 for one plane, 2x2 without network), floor windows
    brute-forced in AVX2 registers, per-level open addressing, 32-byte nodes, batched hash +
    prefetch of the 5 and 4 lookups, largest power-of-two step, abandon on memory limit,
    threads on request.
VI. Plain-cell engines
  A. Sparse tiles on the CPU (64x64, two generations, change vs t-2, 16 strips of 4 rows).
  B. Events for rules without a network.
  C. Active tiles on the GPU: tile kernel (64x48 cells, k = 16 in workgroup memory), flags,
     exactness lemma, edge strips, light-cone regions + invariant, active lists (scan +
     indirect), variants by trial (k = 16, 12, plain over cone), epochs, room, upload, 32-byte
     record. Fig. 2 (real pattern: flags and cone per dispatch). Algorithm 2 (one epoch).
VII. The race
  - who joins when (prior on novelty, eighth rule, 1 ms lead, GPU window 64..2^21, a core for
    the GPU thread), cancellation, state hand-back, cost bound.
VIII. Evaluation methodology
  - machine; Golly 5.1 at its best (all algorithms x two steps, timing method); GHL config;
    fingerprints. TABLE II: the four benchmark sets.
IX. Results
  A. CPU engines vs Golly: Fig. 3 (suite, both configurations), Fig. 4 (collection).
  B. GPU in the race: where >= 10x; JvN29.
  C. What the GPU design is worth: TABLE III (ablation, small).
  D. GPU costs: Fig. 5 (latency + time per generation by grid side).
X. Discussion: limits (HashLife-length runs, sub-ms runs, latency-bound small universes,
   gliders over long runs, rules not read), the GPU memo engine (negative result), fairness
   (cores, GPU), one machine, threats.
XI. Conclusion
Acknowledgment (authors to complete; AI disclosure).
References.
Appendix A. Reproducing the results (commands).

Moved to implementation.md (new Section 10): the first paper's Sections III-VII, Appendices
A-C, its headline figure and references, with their numbering, because Sections 1-9 cite them.
