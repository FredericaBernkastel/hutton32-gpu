# GHL library: implementation roadmap

This document turns the algorithm of [`paper.md`](paper.md), GPU HashLife (GHL), into a library. It covers the whole method: the bit-sliced kernels, the hit path, the miss path, the choice of engine per region and per universe, for every rule of Golly's HashLife family.

The deliverable is a Rust library. Drawing, input, editing tools and everything else a user sees belong to a separate UI project that depends on it. Section 7 defines what that project gets, and Section 8 what it can look at: everything the overview figure at the head of the paper shows, read from the running engine.

Throughput targets are in cell-updates/s over the pattern's bounding box, with generations/s in parentheses, as in the paper. "Paper Table N" refers to the current `paper.md`; `reproduce.sh <target>` refers to `research/reproduce.sh`, whose harness commands serve as the reference implementation and the test oracle throughout.

## 1. Scope

**In the library**

* Rules: every rule of Golly's HashLife family. Life-like rules in B/S notation on the Moore, hexagonal and von Neumann neighbourhoods, with B0 rules through Golly's conversion into rules without B0 alternated between even and odd generations; Golly `@TABLE` and `@TREE` rules with up to 256 states on the Moore, von Neumann, hexagonal and one-dimensional neighbourhoods; Hutton32 and Hutton32b from the canonical tables in `research/rules`.
* Pattern I/O: RLE (extended states), macrocell, and the archived application's palette PNG.
* Simulation: the full GHL algorithm (paper Algorithms 1–3) on a GPU through wgpu, and the host recursion on the CPU, with results bit-identical to per-cell stepping on every path.
* Queries a front end needs: generation, population, bounding box, cells of a region, per-tile summaries for zoomed-out views, fingerprints.
* Introspection: the engine's own data structures and counters, read while it runs: tile IDs, memo tables, the outcome of a sweep, the waves of a step, the atlas of a floor wave, the engine per region, the calibrated rates (Section 8).
* Edits: setting cells and pasting patterns between steps.

**Not in the library**

* Windows, event loops, egui or any other GUI toolkit, rendering pipelines, colour schemes beyond the rule's palette, undo history, file dialogs.
* The measurement harness. `research/` stays as it is; the library copies what it needs and is tested against it.
* Golly's side of any comparison. The library reports its own rates; a UI that shows them against Golly ships recorded figures or runs `bgolly` itself.

## 2. What exists and what is reused

Paper Table IX lists where each component of GHL stands. In terms of code:

| Harness code (`research/`) | Status | In the library |
|---|---|---|
| `ca.rs` | a rule as a table over a radius-1 neighbourhood with its number of states; B/S notation | `rule`: the rule model, extended with rule trees for tables that do not fit |
| `rule.rs`, `rulespec.rs` | CPU rule implementations, Golly table loader (von Neumann, 32 states) | `rule`: keep the table loader, generalized to every neighbourhood and symmetry, and the canonical rules |
| `pattern.rs`, `mc.rs` | palette PNG, RLE reader and writer, macrocell reader (multistate and two-state) | `io`: add a macrocell writer (exists in `cmd_sparse.rs`, both flavours) |
| `sim.rs` | per-cell stepping | test oracle only |
| `hl.rs` | reference engine: hash-consed levels, memo floor, level-synchronous `solve`, root stepping, `result_at`, fingerprints | `cpu`: the host recursion; also the oracle for every GPU path |
| `flat.rs` | positional sweep on the CPU | test oracle for the GPU sweep |
| `bitslice/step_planes.wgsl`, `step_planes.rs`, `circuit.netlist` | the 367-gate circuit, verified on all $2^{25}$ neighbourhoods | `gpu::brute` and `cpu::leaf`, included as generated artifacts; the netlist also feeds `inspect` |
| `cmd_bitslice.rs` (`KERNEL`, `tile_kernel`) | plain bit-plane kernel; shared-tile kernel with $k$ generations per dispatch | `gpu::brute` |
| `cmd_life.rs` (`life_fn`, `PLAIN`, `tile_kernel`) | the Life-like adder tree, generated from the B and S sets; plain and shared-tile kernels on one plane | `gpu::brute` for Life-like rules |
| `cmd_gpu.rs` (`BRUTE_WGSL`) | byte-LUT kernel | `gpu::brute` fallback for rules without a circuit |
| `cmd_gpu.rs` (`SWEEP_WGSL`, `probe_wgsl`) | hit-path sweep; probe kernel sharded across bindings | `gpu::sweep`, `gpu::memo` |
| `cmd_insert.rs` | lock-free find-or-insert with 32-bit CAS (claim protocol) | `gpu::memo` |
| `cmd_sparse.rs` | active-block sweep, macrocell writer | `gpu::sweep`, `io` |
| `cmd_adapt.rs` | per-region floors and engines, cost model, controller (Algorithm 3), the region model: plain cells and the cheaper engine per region priced from a floor run (model only) | `sched`: the policy logic and the prices; the costs come from live counters instead of the model |
| `cmd_overview.rs` | the data of the overview figure, computed by the reference engine: cells, tile IDs and nodes per level, a memo table slot by slot, one sweep window by window, the waves of a step with the atlas of a floor wave, miss rates over time, the controller's regions | `inspect`: the same data from the running engine; `overview`'s JSON is its test oracle (Section 8) |
| `gpu.rs` (`Gpu::timed`, `pipeline_with`) | timing that submits pending uploads before the clock starts; shader modules with or without naga's runtime checks | `gpu::calibrate`, `gpu::context` |
| `cmd_gpu.rs` (`gpu-latency`) | dispatch, pass, submit and read-back costs; fixed-capacity wave | `gpu::calibrate` (Section 5.2) |
| `cmd_bitslice.rs` (`WINDOW_KERNEL`), `cmd_brute2.rs` | one thread per window; class-compressed table | not used: both lose to the kernels above (paper Section VI-C) |
| `cmd_life_cubecl.rs` | `gpu-life` ported to CubeCL 0.12.0-pre.2 | not used: kernels stay WGSL (Section 3) |
| `cmd_symmetry.rs` | memo entries shared up to rotation and mirroring | not used: Hutton32 and Hutton32b are not symmetric, and on Life the eight symmetries save 0–2 % of the memo entries at the floor, 20 % on the metapixel galaxy (`logs/2026-11-26/symmetry.txt`) |

Not built anywhere yet: the GPU miss path as one pipeline (expand, evaluate on an atlas, intern, publish), overflow and replay, plain cells stepped as blocks of regions, a controller that makes the region model's choice while the universe runs, the racing of executors, table rebuild and cycle detection.

## 3. Crate layout

A new crate `ghl/` next to `research/`, in a workspace at the repository root (`research/` joins it unchanged; `archive/` stays out, it builds against wgpu 0.14).

```
ghl/
  Cargo.toml            wgpu 30, bytemuck, rustc-hash; image behind the "png" feature
  src/
    lib.rs              Universe, Config, errors; re-exports
    rule/               Rule (neighbourhood, states, table or tree), loaders for B/S notation, @TABLE and @TREE,
                        B0 conversion, canonical tables (include_bytes!), palette, the rule's gate network
    io/                 rle, macrocell (read + write), png (feature "png")
    tile.rs             TileId, base tiles of the rule's size as b bit-planes, content hashing
    cpu/
      hl.rs             host recursion: hash-consed levels, solve(), root stepping, result_at()
      leaf.rs           bit-sliced evaluation of the rule's network on u64 words (AVX2 later)
      reclaim.rs        mark reachable nodes, rebuild
    gpu/
      context.rs        device, queue, limits; accepts an external Device/Queue
      shard.rs          buffers and tables larger than one 2 GiB binding
      brute.rs          per rule class: Life-like adder tree, synthesised circuits, table and tree fallbacks;
                        plain and shared-tile forms of each; plain cells over a mask of regions
      memo.rs           memo tables, claim protocol, probe, tile store
      sweep.rs          hit-path sweep over ID grids and active-block lists
      miss.rs           miss compaction, expand, atlas evaluation, intern, publish
      calibrate.rs      start-up micro-benchmarks for the scheduler's constants
      kernels/*.wgsl    one file per kernel; the circuit included from bitslice/
    sched/
      epoch.rs          Algorithm 1: epochs, regime choice, racing
      region.rs         the region grid (four steps wide), the step, the price of a stepped region (paper eq. 7)
      controller.rs     engine per region: Algorithm 3 and the price-based choice
      sweep_tile.rs     raising and lowering the sweep tile
      cost.rs           costs from live counters and calibrated constants
    inspect/            counters and their history, maps (IDs, outcomes, regions, memo), step traces (Section 8)
    query.rs            region read-back, tile summaries, fingerprint, stats
  tests/                oracles against research/ code, recorded Golly fingerprints, `overview` JSON
  benches/              throughput targets of Section 4
  examples/overview.rs  writes research/out/overview.json through the public API alone (Section 8.4)
```

Feature flags: `gpu` (default) and `png`. Without `gpu` the library runs the host recursion only, which runs at 0.26–0.97× Golly's speed (paper Table XXII); for idle universes and long runs of small ones that is the engine to use, so closing the gap to Golly is part of Stage 0.

**Kernels are WGSL.** Every kernel is WGSL source, generated or templated by Rust code and compiled by wgpu, as in the harness. What depends on the rule (the B and S sets, the circuit, the tile shape, $k$) is substituted before compilation, so changing the rule at run time is a new shader module, not a rebuild. Kernels that have passed their cell-exact tests may be compiled as trusted modules, without naga's index clamping and loop bounding: that is worth 18 % on the Life shared-tile kernel at $1024^{2}$ (714,984 to 841,863 gens/s) and nothing on the other kernels measured.

CubeCL is not used. `cmd_life_cubecl.rs` ports `gpu-life` to it kernel for kernel (`logs/2026-11-26/cubecl-life.txt`). On large grids it runs at the WGSL kernels' rate, and its SPIR-V path runs the shared tile 9–17 % faster than trusted WGSL. But where dispatch latency dominates it is 2.0–3.9× slower (the plain kernel at $256^{2}$ and $1024^{2}$), because every launch is a submission of its own and an epoch cannot be kept inside one compute pass (Section 5.1). It is also a pre-release, pinned to one exact version, with gaps met in the port: typed literals, no destructuring of tuples, a runtime trait that is not re-exported. The kernels are pure functions of words with the rule as a compile-time parameter, so they would port directly; the decision is to be revisited when CubeCL is stable and can chain launches in one pass.

## 4. Stages

Each stage ends in something a UI can use, in checks that already exist in `research/`, and in the introspection of what the stage adds (Section 8). Stage 1 depends only on Stage 0; Stages 2 to 4 build on each other; Stage 5 can start after Stage 2.

### Stage 0: foundation (CPU only)

* Workspace, crate skeleton, error type, `Config`.
* `rule`: parse B/S notation; load Golly `@TABLE` and `@TREE` rules on every neighbourhood into a table where it fits and a tree otherwise; convert B0 rules as Golly does; embed the two canonical Hutton tables; expose the palette and, where the rule has one, its gate network.
* `io`: RLE read and write, macrocell read and write, palette PNG behind `png`.
* `tile` and `cpu::hl`: port of `hl.rs` with base tiles stored as bit-planes (8×8 cells for Hutton32b, 16×16 for Life, from the rule's $\rho$), the level-synchronous `solve`, root stepping and `result_at`; per-level statistics.
* `cpu::leaf`: the rule's network on `u64` bit-planes (`bitslice/step_planes.rs` for Hutton32b, the adder tree for Life-like rules) as the host's brute-force step, replacing per-cell table lookups. On the CPU it is 2.0–3.5× the table on real content (paper Table XXXII); with it the host floor moves to 16×16 windows as well (paper Section VI-H), which is to be confirmed by measurement here.
* Public API for a CPU-only `Universe` (Section 7).
* `inspect` on the host recursion: IDs, tiles and nodes per level, per-level counters and their history, the trace of a step with its waves and the windows of a floor wave, the network and its signals on a chosen word.

Done when:

* the rule implementation equals both Hutton tables on all $2^{25}$ neighbourhoods (`reproduce.sh correctness`), and every Life-like rule's table equals its B/S definition on all $2^{9}$;
* the engine agrees with per-cell stepping on the 22 configurations of `ca-research selftest`;
* final states match Golly's fingerprints for the patterns of `reproduce.sh head2head`, `runlength` and `life-h2h` (Hutton32, Hutton32b and Life, $2^{20}$ to $2^{24}$ generations). The fingerprints are recorded once with `bgolly` and committed as test fixtures, so the library's tests do not need Golly;
* on one thread the host recursion is at least at the 0.26–0.97× of Golly's speed that the reference engine reaches (paper Table XXII), and closer to Golly on the idle displays, where the gap is widest;
* the inspector reproduces the keys `structures`, `structures_life` and `waves` of `ca-research overview` for the figure's universes (Section 8.4).

### Stage 1: plain cells on the GPU

The first GPU engine steps a dense grid without memoization. It replaces the archived kernel and is useful to a UI on its own.

* `gpu::context` with an optional external `wgpu::Device` and `Queue`, so the UI can share them.
* `gpu::brute`: for each rule class the plain kernel ($b$ `u32` per 32 cells, zero ring, 8×8 workgroups, ping-pong buffers, all generations of a submit in one compute pass) and the shared-tile kernel with $k = 16$ for small grids: the Life-like adder tree on one plane (WGSL generated from the B and S sets, as `cmd_life.rs` does), the synthesised circuit for Hutton32b, and the byte-LUT kernel for table rules without a circuit (Hutton32 today); a rule-tree kernel for tables that do not fit.
* `gpu::calibrate` measures the chosen kernel's rate at start-up; with the probe rate it gives the rule's $\rho$, which sets the floor and the base tile (paper Table II): 16×16 windows on 8×8 base tiles for Hutton32b, 32×32 on 16×16 for Life.
* Choice between shared tile and plain kernel: the crossover lies between $3 \cdot 10^{5}$ and $9.5 \cdot 10^{6}$ cells and was not located. Implement both and race them (Stage 4); until racing exists, use the shared tile below $3 \cdot 10^{5}$ cells.
* Grid growth: re-allocate with a margin when live cells reach the ring.
* `inspect`: the calibrated rates, the kernel in use with its tile shape and $k$, cell-updates and time per epoch.

Targets (paper Tables XIII and XVI), cell-exact against the CPU after every benchmark:

| Workload | Target |
|---|---|
| Large grids, any content (Hutton32b) | $3.0 \cdot 10^{11}$ |
| Counter, 37,627 cells | $3.0 \cdot 10^{10}$ (804,105 gens/s, shared tile) |
| `chaotic`, 19,932 cells | $1.8 \cdot 10^{10}$ (892,832 gens/s, shared tile) |
| `squares`, 274,950 cells | $1.57 \cdot 10^{11}$ (571,123 gens/s, shared tile) |
| ROM, $9.5 \cdot 10^{6}$ cells | $3.9 \cdot 10^{11}$ (40,859 gens/s) |
| Hutton32, byte-LUT kernel, large grids | $1.85 \cdot 10^{11}$ |
| Life, large grids, any content | $1.42 \cdot 10^{12}$ |
| Life, $256^{2}$ cells, shared tile | $1.37 \cdot 10^{11}$ (2,092,859 gens/s) |
| Life, 2048 × 2048 soup, 4096 generations | 50,018 gens/s; same final state as Golly |

Checks: `reproduce.sh bitplane-content bitplane-sizes tile life-kernels life-golly`.

### Stage 2: the hit path, learned by the host

ID grids and memo tables move to VRAM; misses are still resolved by the host recursion.

* `gpu::memo`: open-addressed tables of 32-byte entries (four key IDs, value, spare), linear probing, a node's ID is its slot index; the tile store holds the rule's base tiles as bit-planes; tables larger than one binding are sharded by their top hash bits, as `gpu-probe` does with 8 × 1 GiB.
* `gpu::sweep`: one dispatch per sweep, gather four IDs, probe, write one ID; no atomics. Sparse universes run over a list of active blocks; a block joins when a border tile of a neighbour becomes non-empty.
* Learning on the host: run bursts of sweeps from a snapshot; a missed tile writes a sentinel; on a miss, restore the snapshot, let the host learn the affected region, upload the new entries and replay. The host recursion is the same code as Stage 0.
* Sweep tile: start at 16×16 and raise it while the hit rate stays above 40 % (paper equation (5)); every level shares the tables, so a change of level is a parallel re-key of the ID grid.
* `cpu::reclaim` is needed from here on: the reference engine never reclaims and grew to 148 M nodes (about 7 GB) on the replicator. Mark what is reachable from the current grids, rebuild, re-key.
* `inspect`: the ID grid, the tile store and the memo tables as they lie in VRAM; the outcome of the last sweep per tile (the sentinel is the miss mask); windows, distinct windows and misses per sweep as a history.

Targets (paper Tables XVII, XVIII, XX and XXI), tile-exact against the host's prediction:

| Workload | Target |
|---|---|
| 32×32 phase-shifted ROMs, $1.02 \cdot 10^{10}$ cells, 16×16 tiles | $8.7 \cdot 10^{12}$ (857 gens/s) |
| The same, 32×32 to 256×256 tiles | $2.1 \cdot 10^{14}$ to $7.4 \cdot 10^{16}$ (20,908 to 7,259,759 gens/s) |
| One ROM, 32×32 tiles | $1.6 \cdot 10^{13}$ (1,647,369 gens/s) |
| Sparse universe of 2304 counters, $1.03 \cdot 10^{10}$ cells, active blocks | $2.9 \cdot 10^{15}$ effective (280,231 gens/s); same final state as Golly |
| 8×8 ROMs in 4 alignment classes, 16×16 tiles | $6.3 \cdot 10^{12}$ (9,949 gens/s), 9.85 M entries |
| Life: 32×32 phase-shifted Unit Life Cells, 32×32 to 256×256 tiles | $3.6 \cdot 10^{14}$ to $8.4 \cdot 10^{15}$ (851,582 to 20,024,161 gens/s) |
| Life: sparse universe of 2304 Unit Life Cells, active blocks | 418,939 gens/s, level with Golly's 414,457 over 16,384 generations; over $2^{20}$ Golly is 56× faster, so Stage 4's cycle detection decides this case |

Checks: `reproduce.sh sweep sweep-tiles unaligned sparse life-sweep life-sparse`; the inspector reproduces the keys `sweep`, `table`, `table_life` and `learning` of `overview`.

### Stage 3: the miss path on the GPU

The host leaves the per-wave path. This is the stage the paper has not measured as a whole.

* Miss compaction: missed positions append to a miss list.
* Deduplicate and claim (`cmd_insert.rs`): claim word 0 (empty), $j+1$ (claimed in this batch by element $j$) or bit 31 (committed); a thread that finds a slot claimed by element $t$ compares against $t$'s key in the immutable batch input; a second dispatch commits. Measured at $1.0\text{–}1.3 \cdot 10^{9}$ requests/s ($4.9 \cdot 10^{8}$ for the first batch into an empty table) with 0 unresolved, 0 wrong keys and 0 duplicate IDs over 67 M requests.
* Expand each distinct missing key into a $2s \times 2s$ window of an atlas; evaluate the atlas with the brute-force engine for $s/2$ generations; intern the central tile by content with the same claim protocol; publish the result ID and re-probe the missed positions.
* Level-synchronous recursion (paper Algorithm 2): the rule's base tiles and floor (F16 on 8×8 tiles for Hutton32b, F32 on 16×16 for Life), every level above memoized. While periodic content is new the step is one base tile's side, 8 generations for Hutton32b and 16 for Life (paper Table XXX): a step that does not divide a period multiplies the learning time, and the ROM takes 33 steps to recur whatever the step.
* Dispatch sizing: no indirect dispatch. Every stage is dispatched for a fixed capacity taken from asynchronously read, possibly stale miss counters; invocations beyond the live count return at once; a wave that overflows a capacity leaves a sentinel and is replayed from the last snapshot with a larger one.
* Atlas evaluation with the shared-tile kernel, since an atlas of missed windows is a small grid: a first generation costs a dispatch of 3.5 µs and each further one in the tile about 1.1 µs, which would take a wave from about 53 µs to about 37 µs (projected, not run).
* `inspect`: requests, distinct windows, misses and inserts per level and wave from the GPU's own counters; capacities and overflows; the atlas buffer of a wave with the positions of its windows.

Targets (projections, paper Table XXXIII and Section VII-A):

| Quantity | Target |
|---|---|
| Miss-path wave of 16 fixed-capacity dispatches | 50–55 µs (measured empty) |
| Learning one ROM period | 0.1–0.5 s (the host takes 84–88 s) |
| Non-repeating logic, $\mu \approx 1.7$ % at 16×16 | $1.8 \cdot 10^{12}$ |
| Displays, $\mu \approx 3.5$ % | $1.0 \cdot 10^{12}$ |
| Hutton replicator, 262,144 generations | 0.4 s of probes and 5–15 s of wave latency |

Checks: cell-exact against the host after every run; the GPU's own counters (requests, misses, inserts per level) equal the host recursion's for the same universe and steps, which is how `adapt` costs are validated and what makes a host trace a true picture of a GPU step (Section 8.2).

### Stage 4: adaptivity

* Universe-wide floor from the active area (paper Table XXXI): below $A_1$ no memo, plain cells; one level coarser than the rule's floor up to $A_2$; the rule's floor above. For Hutton32b $A_1 \approx 1.0 \cdot 10^{6}$ and $A_2 \approx 1.3 \cdot 10^{7}$ active cells; for another rule both follow from paper equation (6) with the calibrated rates. Regions may only go coarser than the universe's floor.
* Region and step from the region model (paper equations (7)–(9), Tables XXIX and XXX). The region is four steps wide, the smallest a step admits. The step is one base tile's side while periodic content is new (Hutton32b: 8 generations and 32×32 regions; Life: 16 and 64×64) and two to eight base tiles' sides where the memo engine carries the universe (Life's universes are cheapest at 64 generations and 256×256 regions). The step is universe-wide and changes at epoch boundaries. The rule for changing it is not in the paper: start at one base tile's side, lengthen while no region is in plain cells and the hashing above the floor dominates the epoch, shorten when plain cells are entered.
* Plain cells as blocks. Regions in plain cells are stepped together by the plain kernel over a mask of regions, so that neighbours share their halos, and are converted to tile IDs once per step. This is a requirement, not a refinement: stepped as isolated windows, which is all the reference engine can do, the choice per region costs 145.3 ms against 60.8 for uniform F16 on the Hutton32b universes (paper Section VI-G), and every gain below disappears.
* The price of both engines per region, from live counters. Requests and misses at and above the region level do not depend on the engine below it, so the floor's own region-level misses say which regions plain cells would step; at $q$ times their cell-updates (paper equation (7), with the calibrated rates) that is the price of plain cells without running them. The price of the floor is what the region's windows cost at and below the region level. `cmd_adapt.rs` computes both (`PlainModel`, `hindsight`) and asserts the first against every plain-cells run.
* The controller. Algorithm 3 is ported first (`cmd_adapt.rs`, `decide`): start at the floor; price coarser alternatives from the region's own statistics and switch when 15 % cheaper; price finer ones by subdividing one floor miss in sixteen; from plain cells, a two-step trial at most every 16 steps, the interval doubling up to 256 while trials fail. Its entry rule is its limit: it enters plain cells on bursts of misses that the floor would have learned, costs 49–55 % more than the engine per region chosen in hindsight on Hutton32b and loses to the uniform floor on Life (paper Table XXIX). Its replacement uses the two prices above, accumulated over the steps since a region's content last changed at the region level, and enters plain cells only when their price has stayed below the floor's over a span in which the floor could have learned; learning that other regions reuse is credited to the region that paid for it, because a price per region is 14–26 % too low for plain cells on a universe built from copies. This rule is a design, not a measured component.
* Racing in the latency-bound regime (paper Algorithm 1, line 4): host recursion, shared-tile kernel and plain kernel each time one epoch; keep the fastest; re-time the others with exponential back-off. Switching costs a read-back (0.1–2.4 ms), so it happens only at epoch boundaries.
* Cycle detection: IDs are canonical, so a hash of the ID grid per epoch detects a globally periodic universe; from then on any generation is a lookup. On recurring Life universes this is what lets GHL skip time as HashLife's doubling steps do; without it Golly is 9.2× faster on one Unit Life Cell and 56× on the sparse universe over $2^{20}$ generations (paper Table XI).
* `inspect`: the region grid with each region's engine, the steps spent in each, both prices and the time charged; the step; active area, $A_1$, $A_2$ and the floor chosen; the engines raced with their times; the period once a cycle is found.

Targets (model times, paper Tables XXVI, XXIX and XXX):

| Quantity | Target |
|---|---|
| Algorithm 3 as ported, mixed universe, 16-generation steps, 256×256 regions | 32.6 ms against 35.0 for uniform F16, with 43 % less memory; 1.9× faster on the ROM alone; never leaves F16 on logic |
| Engine per region in hindsight, Hutton32b universes, 16-generation steps, 64×64 regions | 32.1 ms (uniform F16: 65.8; Algorithm 3: 48.3) |
| The same at 8-generation steps, 32×32 regions | 25.1 ms |
| Engine per region in hindsight, Life universes, 64-generation steps, 256×256 regions | 3.16 ms (uniform F32 at 16-generation steps: 4.40) |
| The price-based controller | on no universe of paper Tables XXVII and XXVIII more than 5 % above the uniform floor; within 20 % of the hindsight sums above. Acceptance test, not a measurement; until it passes, the controller ships disabled and every region runs at the floor |

Checks: every policy ends in the same state (property test: random policy switches give the same fingerprint); `reproduce.sh floors engine-choice controller region-size region-size-life region-step region-model` give the model numbers the live counters must approach; the inspector reproduces the key `controller` of `overview`.

### Stage 5: scale and breadth

* Bit-plane grids beyond one 2 GiB binding: a $10^{5} \times 10^{5}$ universe as plain cells is 6.3 GB per buffer and fits a 16 GB card, but the kernel must span several bindings.
* Tables beyond one binding at full rate (`gpu-probe` runs 8 × 1 GiB).
* GPU table rebuild: mark entries reachable from the current grids, rebuild into a fresh table with the insert kernel, re-key the grids; all three are parallel passes. The memo is a cache: dropping it costs a relearning transient, never correctness.
* A circuit for Hutton32: edit the hand-written starting network in the blocks for an excited-STS, confluent or crossing centre, where the two rules differ (74,854 entries), then run the optimiser in `research/bitslice`, which works from any $2^{25}$-byte table.
* AVX2 for the host leaf: 6–8× the table on real content (paper Table XXXII).

## 5. Cross-cutting engineering

### 5.1 Rules from the measurements

* Keep a whole epoch inside one compute pass. A pass costs 15–30× a dispatch and a read-back 30–700× (paper Table I).
* No read-back in the per-wave path. The CPU reads counters without blocking and may act on values several waves old. Debug data obey the same rule (Section 8.1).
* No indirect dispatch: 230–490 µs per wave in wgpu against 50–55 µs at fixed capacity.
* Keep the width: one thread stepping a window alone is 22× slower than chained dispatches where latency matters (paper Table XV). Generations per dispatch only through a shared tile.
* One binding holds less than 2 GiB on both backends; shard by the top hash bits.
* A probe costs the same from 128 MiB to 8 GiB, so VRAM is memo capacity: insert while memory lasts. A policy that stops memoizing at high miss rates would never learn a ROM, which misses 96 % for one period and 0 % afterwards.
* Exactness everywhere: keys compared in full, tiles by content, no probabilistic hashing.
* An upload is not GPU work. `queue.write_buffer` runs at the next submit, so writes queued before a timed section are submitted before the clock starts (`Gpu::timed`); timed with the kernels, an upload of 100–240 MB made short runs look up to twice as slow.

### 5.2 Calibration

Every threshold in the paper comes from one RTX 5060 Ti. The library measures the constants it schedules with at start-up instead of hard-coding them: chained-dispatch time, fixed-capacity wave time, probe rate on a table larger than L2, insert rate, brute-force rate and read-back latency, with short runs of the kernels of `gpu-latency`, `gpu-probe` and `gpu-insert`. The rule's $\rho$, its floor and base tile, $A_1$, $A_2$, the price $q$ of a stepped region, the controller's prices and the racing intervals derive from them. The values of the paper are the defaults when calibration is disabled. The result is kept and exposed (Section 8), so a UI can show which constants a run is scheduled with. This is a proposal; the paper does not evaluate it.

### 5.3 Testing

* Oracles: per-cell stepping (`sim.rs`) for small cases, the host recursion for everything else, recorded Golly fingerprints for long runs, `ca-research overview` for the inspector.
* Exhaustive: rule tables and circuits on every neighbourhood where they can be enumerated ($2^{25}$ for the Hutton rules, $2^{9}$ for Life-like rules), on the CPU and on the GPU; random sampling against the rule tree beyond that.
* Kernels: cell-exact after random states (one step of $16384^{2}$ random cells samples 99.97 % of all $2^{25}$ neighbourhoods) and after full periods of the test patterns.
* Concurrency: the claim protocol under 4× duplication at $1.68 \cdot 10^{7}$ requests per batch, with 0 duplicate IDs.
* Determinism: the same universe and generation count give the same fingerprint under every engine, floor, tile size, step, region size and policy sequence, with every tap on and off.
* Benchmarks: the targets of each stage, on an otherwise idle machine. GPU rates repeat within a few percent; rates of the CPU and of Golly moved by up to 2× between two days of measurement (paper Appendix A), so a ratio compares runs of one day.

## 6. Risks

| Risk | Consequence | Mitigation |
|---|---|---|
| The GPU miss path is projected, not measured | Stage 3 may fall short of $\approx 10^{12}$ on non-repeating logic | Stage 2 already delivers the hit path; Stage 3's counters are checked against the host's, so the gap is visible per stage of the pipeline |
| Fixed capacities overflow often | replay cost dominates | capacities from the last epoch's counters with headroom; overflow counted and reported in `Stats` |
| Crossovers not located (shared tile against plain kernel; host against GPU for small batches) | wrong engine on mid-sized universes | racing (Stage 4) instead of fixed thresholds |
| The gains of plain cells per region exist only in the model | priced from the engine's counters, with regions as isolated windows, the choice per region loses to the uniform floor | plain cells stepped as blocks over a region mask (Stage 4); the uniform floor is the default until block stepping is measured |
| Algorithm 3 enters plain cells on bursts | 49–55 % above the choice in hindsight on Hutton32b, worse than the uniform floor on Life | the price-based controller; its acceptance test (Stage 4); disabled in `Config` until it passes |
| A price per region ignores that memo entries are shared | plain cells chosen where learning would have served other regions (metapixel galaxy: 1.25 ms against 1.22 for uniform F32) | credit shared learning to the region that paid; the acceptance test includes the galaxy |
| Host memory growth during learning | out of memory on long novel runs | `cpu::reclaim` in Stage 2, before the host learns large universes |
| Hutton32 has no circuit | Hutton32 runs at the byte-LUT rate ($1.85 \cdot 10^{11}$), content-dependent | Stage 5 circuit |
| Many-state Moore rules have neither a table that fits nor a circuit | they run on a rule-tree kernel, whose rate was not measured and sets their floor | calibration picks the floor from the measured rate; circuits synthesised per rule where the gate count is small |
| Recurring and sparse Life universes favour HashLife's doubling steps | the sweep is 9–56× slower than Golly there over $2^{20}$ generations | cycle detection (Stage 4); the host recursion as the racing candidate meanwhile |
| Constants differ on other GPUs | thresholds off | calibration at start-up |
| Introspection slows the engine or changes what it does | a UI that watches is not watching the real run | counters only in the fast path, maps at epoch boundaries, traces by replay; fingerprints equal with every tap on and off; overhead of the counters measured per stage (Section 8.1) |

## 7. Interface for the UI project

The UI depends on `ghl` and nothing in `ghl` depends on it.

```rust
pub struct Universe { /* engines, tables, scheduler */ }

impl Universe {
    pub fn new(rule: Rule, config: Config) -> Result<Self>;
    pub fn with_gpu(rule: Rule, config: Config, gpu: GpuContext) -> Result<Self>; // shared Device/Queue

    // content
    pub fn load(&mut self, pattern: &Pattern, origin: (i64, i64)) -> Result<()>;
    pub fn set_cells(&mut self, cells: &[((i64, i64), u8)]);
    pub fn clear(&mut self);
    pub fn save(&self, format: Format, out: &mut dyn std::io::Write) -> Result<()>;

    // time
    pub fn step(&mut self, generations: u64) -> StepReport;            // exactly this many
    pub fn step_for(&mut self, budget: std::time::Duration) -> StepReport; // as many as fit
    pub fn generation(&self) -> u64;

    // queries
    pub fn population(&self) -> u64;
    pub fn bounding_box(&self) -> Option<Rect>;
    pub fn read_region(&self, rect: Rect, out: &mut [u8]);              // one state per cell
    pub fn tile_summary(&self, rect: Rect, level: u32, out: &mut [TileSummary]); // zoomed-out views
    pub fn fingerprint(&self) -> Fingerprint;
    pub fn stats(&self) -> Stats;                                       // engines, hit rates, memory, overflows

    // introspection (Section 8)
    pub fn observer(&self) -> Observer;                                 // Clone + Send + Sync; reads while the engine steps
    pub fn set_taps(&mut self, taps: Taps);                             // which maps are kept current; none by default
    pub fn trace_step(&mut self) -> StepTrace;                          // the last step again, recorded wave by wave

    // zero-copy drawing (feature "gpu")
    pub fn gpu_view(&self) -> Option<GpuView>;                          // buffers and layouts, see Section 8.3
}
```

* **Stepping and responsiveness.** `step_for` runs whole epochs until the budget is spent and returns the generation reached; a UI calls it once per frame or from its own thread. `Universe` is `Send`.
* **Edits.** Keys are tile contents, so editing cells never invalidates the memo: the edited tiles are re-interned and the rest of the universe keeps its IDs. Edits apply between steps.
* **Drawing.** With `gpu_view` a fragment shader reads a pixel's tile ID from the ID grid and then the tile store, so drawing costs follow the screen, not the universe. Zoomed out, `TileSummary` gives a per-tile mean colour and population, computed when a tile is interned. Without a shared device, `read_region` and `tile_summary` read back only the visible area.
* **Palette.** `Rule::palette()` gives the 32 colours of the archived application; anything else about appearance is the UI's.
* **Reports.** `StepReport` carries the generations run, the cell-updates they stand for, the wall time and its split by engine, so a UI can show cell-updates/s and generations/s per engine without the inspector.

## 8. Introspection: the overview figure, live

The overview figure at the head of the paper (`research/figures/ghl_overview.svg`) explains GHL with data that the reference engine computes once, offline (`ca-research overview`, drawn by `tools/ghl_diagram.py`). A UI must be able to draw each of its panels from a universe that is running, at the user's viewport and at the current generation. The library therefore exposes the structures the engine already keeps, not a second computation of them.

### 8.1 Three kinds of data, three costs

| Kind | What | How it leaves the engine | Cost |
|---|---|---|---|
| Counters | requests, distinct windows, misses and inserts per level and wave; cell-updates and time per engine; overflows; the scheduler's choices | atomics that the kernels already maintain for dispatch sizing, read without blocking; published once per epoch as an immutable sample and kept in a ring as history | always on. No read-back in the per-wave path (Section 5.1); target below 1 % of an epoch, measured per stage |
| Maps | the ID grid, the outcome of the last sweep per tile, the engine per region, memo slots | buffers that exist in VRAM anyway. With a shared device the UI's shaders read them in place through `GpuView`; otherwise the visible rectangle is read back at an epoch boundary, when a tap is set and an observer has asked | nothing while no tap is set; one read-back (0.1–2.4 ms) and the bytes of the rectangle per request |
| Traces | one step wave by wave: every wave's windows, the atlas of a floor wave with its cells, the memo entry of a chosen window | `trace_step` replays the last step from its snapshot, the mechanism that overflow already needs, with recording on; exactness makes the replay the same step | one replay with a read-back per wave: milliseconds. For a paused or single-stepping UI; at full speed a UI shows counters and maps |

Three rules keep the picture honest. Debug data are read from the engine's own structures and never recomputed by a second implementation; the one exception is the signal trace of the rule's network, a pure function of the rule. Taps and traces must not change results: the determinism test of Section 5.3 runs with every tap on and off. And a CPU-only build returns the same types from the host recursion, whose counters equal the GPU's for the same universe and steps (Stage 3), so a UI written against the inspector works from Stage 0.

`Observer` is the handle for a UI thread. It is `Clone + Send + Sync`, holds the latest published sample behind an atomic pointer, and queues requests for maps that the engine answers at its next epoch boundary, so reading never blocks stepping and stepping never waits for the UI.

### 8.2 The panels and their data

The last column names the key of `research/out/overview.json` that holds the same data for the figure's universes; it is the test oracle of the row.

| Panel of the figure | What it draws | Library call | Kind | From stage | `overview.json` |
|---|---|---|---|---|---|
| Strip: the algorithm at a glance | which engine ran each step of Algorithm 1, on the GPU or the host | `Sample::regime`, `Sample::engines` | counters | 0 | — |
| 1. Universes | cells as pixels, colour by state | `read_region`, `tile_summary`, `GpuView` | map | 0; zero-copy from 2 | `patterns` |
| 1. Universes | how much is new: the share of probes that miss against the generations run | `Observer::history()`: per epoch the generation and, per level, windows, distinct windows, misses | counters | 0 (recursion), 2 (sweep) | `learning` |
| 2. Below the floor | the 32 cells of a word and their neighbours as bit-plane words | `read_planes(x, y)` | map | 0 | `patterns` |
| 2. Below the floor | the rule as a network of gates: 367 for Hutton32b, the adder tree for a Life-like rule | `Rule::network()`: inputs, gates, outputs, depth; `None` for a table or tree kernel | static | 0 | `bitslice/circuit.netlist`, `cmd_life.rs` |
| 2. Below the floor | on how many of the 32 cells each signal is 1, and that the outputs are the next generation | `Network::trace(&words)`: every signal as a word | pure function | 0 | checked by the figure itself |
| 2. Below the floor | brute force as measured | `Observer::calibration().r_b`, `Sample::engines` (kernel, tile shape, $k$, cell-updates, time) | counters | 1 | logs of `lut-kernel`, `bitplane-sizes`, `tile`, `life-kernels` |
| 3. Above the floor | the universe cut into tiles; cells become tile IDs | `ids(rect, level)`, `level_info(level)` (side, non-empty and distinct tiles) | map | 0 (host levels), 2 (ID grid in VRAM) | `structures`, `structures_life` |
| 3. Above the floor | a tile's content; a node's four children | `tile(level, id)` | map | 0 | `structures.levels[].tiles`, `.nodes` |
| 3. Above the floor | a memo entry: four IDs give one ID, and whether this sweep hit it | `memo_lookup(level, key)`, `outcomes(rect)` | map | 2 | `sweep` |
| 3. Above the floor | the memo table slot by slot: occupancy, probe lengths, load, bytes | `memo_stats(level)`, `memo_map(level, slots)` | counters, map | 0 (host tables), 2 | `table`, `table_life` |
| 4. A miss | one wave per level: windows asked for and missed, generations it stands for, dispatches | `StepTrace::waves`; totals per level in every `Sample` | trace, counters | 0 (host), 3 (GPU) | `waves.*.steps_logged[].waves`, `.totals` |
| 4. A miss | the atlas of a floor wave: the missed windows side by side, with their cells | `StepTrace::atlas(wave)` | trace | 0, 3 | `waves.*.steps_logged[].atlas` |
| 4. A miss | per universe: how deep the recursion may go | `Sample::depth`: active cells, $A_1$, $A_2$, the floor, the dispatch time, the engines raced with their times | counters | 4 | model: paper Table XXXI |
| 4. A miss | per region: memo or brute force | `regions(rect)`: engine, steps spent in each, both prices, time charged; `Sample::region_side`, `Sample::step`; the mode buffer in `GpuView` | counters, map | 4 | `controller` |
| 5. Why a floor | the measured rates, $\rho$, what a hit saves per window size, the floor | `Observer::calibration()`, `floor_table()` | static per run | 1 | logs through `tools/ghl_logs.py` |
| 5. Why a floor | GHL against Golly | the library's side only: `StepReport` rates by engine and run length | — | 0 | not library data (Section 1) |

### 8.3 Types

```rust
pub struct Observer { /* latest sample, request queue */ }

impl Observer {
    pub fn sample(&self) -> Arc<Sample>;                                // counters of the last finished epoch
    pub fn history(&self) -> Vec<Arc<Sample>>;                          // ring, thinned to log-spaced generations when full
    pub fn calibration(&self) -> Arc<Calibration>;                      // R_B per kernel, R_P by table size, R_I, latencies
    pub fn floor_table(&self) -> Vec<FloorRow>;                         // window, V, V / rho, memoized or not
    pub fn level_info(&self, level: u32) -> LevelInfo;

    // maps: filled at the next epoch boundary, or at once on a paused universe
    pub fn ids(&self, rect: Rect, level: u32) -> Pending<Vec<TileId>>;
    pub fn tile(&self, level: u32, id: TileId) -> Pending<Tile>;        // cells of a base tile, or four children
    pub fn outcomes(&self, rect: Rect) -> Pending<Vec<Outcome>>;        // Hit, Miss, Empty per tile of the last sweep
    pub fn regions(&self, rect: Rect) -> Pending<Vec<RegionInfo>>;
    pub fn memo_stats(&self, level: u32) -> MemoStats;                  // entries, slots, bytes, probe-length histogram
    pub fn memo_map(&self, level: u32, slots: Range<u64>) -> Pending<Vec<Slot>>; // empty, claimed or committed; displacement
    pub fn memo_lookup(&self, level: u32, key: [TileId; 4]) -> Pending<Option<MemoEntry>>;
    pub fn read_planes(&self, x: i64, y: i64) -> Pending<Planes>;       // a word of 32 cells and its neighbour words
}

bitflags! { pub struct Taps: u32 { const IDS; const OUTCOMES; const REGIONS; const MEMO; } }

pub struct Sample {                                                     // one epoch
    pub generation: u64, pub step: u32, pub region_side: u32,
    pub regime: Regime,                                                 // host recursion, plain cells, shared tile, memo
    pub engines: Vec<EngineUse>,                                        // kernel, tile shape, k, cell-updates, microseconds
    pub levels: Vec<LevelCounters>,                                     // requests, distinct, misses, inserts, entries
    pub depth: Depth,                                                   // active cells, A1, A2, floor, engines raced
    pub overflows: u32, pub memory: Memory,                             // bytes of grids, tables, tile store, atlas
}
pub struct RegionInfo { pub x: i64, pub y: i64, pub engine: Engine, pub steps: [u32; 2],
                        pub price_floor_ns: f64, pub price_cells_ns: f64, pub charged_ns: f64, pub switches: u32 }

pub struct StepTrace { pub generation: u64, pub step: u32, pub waves: Vec<Wave>, /* atlases */ }
pub struct Wave { pub level: u32, pub side: u32, pub generations: u32, pub requests: u64, pub distinct: u64,
                  pub misses: u64, pub inserts: u64, pub dispatches: u32, pub capacity: u64, pub micros: f32 }

impl Rule { pub fn network(&self) -> Option<&Network>; }
impl Network { pub fn trace(&self, words: &[u32]) -> Vec<u32>; }        // every signal, 32 cells at once
```

A `Pending<T>` resolves at the next epoch boundary (`poll`, or `wait` from another thread) and at once on a universe that is not stepping. Counters need none: they are in the sample.

`GpuView` grows with the stages: the ID grid and the tile store (Stage 2), then the sweep's outcome mask, the memo tables' claim words, the atlas, and the buffer of region engines, each with its layout and the lattice offset of the current phase. A UI on the shared device draws any of them as an overlay in its own shaders, at no cost to the engine.

### 8.4 Checks

* `examples/overview.rs` writes `overview.json` through the public API alone, for the universes of the figure. `tools/ghl_diagram.py` must draw the same figure from it as from the harness's file: key by key equal for `patterns`, `structures`, `sweep`, `table`, `learning`, `waves` and `controller`. This is the acceptance test of the inspector, and it grows with the stages as the last column of Section 8.2 says.
* Every map read from VRAM equals the host's for the same universe and generation: IDs after a re-key through the tile contents, outcomes against `flat.rs`, region engines against the scheduler's own table.
* A trace equals the counters: the waves of `trace_step` sum to the per-level totals of the sample for that step.
* Fingerprints and counters are equal with every tap on and off, and the overhead of the counters is reported next to each stage's throughput targets.

## 9. Status of the implementation

The crate `ghl/` implements every stage. What is verified is exactness: every engine ends in the state that per-cell stepping and the host recursion give, and the long runs in Golly's final states. The GPU tests pass on the Vulkan and DX12 backends of an RTX 5060 Ti. Throughput was measured once against the targets of Section 4; the results, which leave the shared-tile kernel and the memo engine short of them, close this section.

| Part | Built | Verified by |
|---|---|---|
| Stage 0 | rules (B/S with H, V and B0 as Golly converts it; `@TABLE` and `@TREE` on every neighbourhood and symmetry; both canonical tables), RLE, macrocell (both flavours, read and write), palette PNG; the host recursion on bit-plane base tiles, interning in the harness's order; the brute force on `u64` words; the CPU `Universe`; the inspector on the host | `tests/stage0.rs`: both Hutton networks on all $2^{25}$ neighbourhoods, every Life-like network on all of its own, the 22 configurations of `selftest`, the universe under every step and controller; `tests/golly.rs`: final states against fingerprints recorded with bgolly; all 29 patterns of `head2head`, `runlength` and `life-h2h`, $2^{20}$–$2^{24}$ generations among them, end in Golly's state, at Golly's step and at the scheduler's (the long runs with `--ignored`) |
| Stage 1 | WGSL generated from the rule: plain and shared-tile kernels for gate networks, the byte-LUT kernel, a rule-tree kernel; a start-up check of both kernels against the host; calibration of latencies, $R_B$, $R_P$ and $R_I$; grid growth on the GPU; an external `Device` and `Queue` | `tests/gpu.rs`: every rule class, both kernels, from both parities |
| Stage 2 | one node table for all levels (the level in the key, an ID its slot), a tile table and store; every insert, the host's included, through the claim protocol; the sweep over active blocks of 16×16 tiles; bursts from a snapshot with the host learning the misses; the sweep tile from equation (5), changed through the host; reclaiming | `tests/gpu.rs`: the memo engine with host learning on Hutton32b and Life, sparse universes |
| Stage 3 | the miss path inside the burst's compute pass: collect, claim and commit, the level-synchronous recursion with tag-deduplicated waves, the floor's atlas stepped by a shared-tile kernel in one dispatch, interning by content, publish and re-probe; fixed capacities with early exit, an overflow flag after which every stage stops, and replay with the miss path laid out again for twice the capacity; a table that fills within a burst rebuilt larger and the burst run again; probes bounded at 256 slots | `tests/gpu.rs`: the same universes with the GPU's miss path, checked not to fall back to the host; tables and waves started small enough to overflow while the grid is uploaded and within bursts, on both paths |
| Stage 4 | the regime from the active area with $A_1$ and $A_2$ from equation (6) (the work of plain cells scaled to the rule's calibrated $R_B$), racing with exponential back-off, the universe-wide floor; Algorithm 3, and the price-based controller, a rent rule on the floor's price against plain cells', which passes at the roadmap's three configurations and ships disabled (see below); plain cells stepped as one block over the mask of plain-cells regions, whose results the recursion takes at the region level; the step rule; cycle detection on the host's root and on the GPU's ID grid | `tests/stage0.rs` (controllers, blocks, cycles), `tests/gpu.rs` (racing, GPU cycles), `tests/api.rs` (observer, trace against counters, rule files), `tests/controller.rs` (the controller in model times: the acceptance test at the roadmap's three configurations passes; the floor criterion at every configuration of paper Tables XXVII and XXVIII fails on one universe; a report at the step rule's other steps) |
| Stage 5 | node tables in up to eight shards and dense grids in up to four, each kernel spanning them through accessors; the table rebuilt larger past 45 % load; the Hutton32 circuit (597 gates, compiled by `ruletable2netlist` and checked on all $2^{25}$ neighbourhoods); the host's brute force four words at a time with AVX2 | `tests/gpu.rs` (shards forced small), `cpu::leaf` tests (AVX2 against scalar and per-cell stepping) |
| Sections 7 and 8 | the interface of Section 7; `Observer`, `Sample` and its history, maps answered at once on a universe that is not stepping and at the next epoch boundary otherwise, `StepTrace` | `examples/overview.rs`: all ten keys of `overview.json` equal the harness's (`tests/fixtures/compare_overview.py`) |

Where the build differs from the text above, and why:

* **Workspace.** `ghl` sits next to `ca-rule` (neighbourhoods, Golly tables, netlists) and `ruletable2netlist`; `research/` stays outside with `archive/`. Cargo builds a workspace into one target directory, and the harness's scripts (`reproduce.sh`, `tools/*.py`) call `research/target/release/ca-research`, so joining the workspace would move the binary they run; `archive/` is a separate application on wgpu 0.14. The two crates exist because the rule compiler needed neighbourhoods, tables and netlists without wgpu: one bottom crate gives both it and `ghl` a single definition of each.
* **IDs.** On the GPU a node's ID is its slot, because the claim protocol creates IDs inside one dispatch, with no counter shared between threads. The host keeps the harness's IDs, one sequence per level in interning order, because they make the overview JSON equal to the harness's ID for ID, the acceptance test of Section 8.4. The two are translated through the tables' contents, which Section 8.4 prescribes for comparing VRAM maps with the host's anyway.
* **Plain cells as blocks on the host only.** Pricing a region needs its requests and misses at every level below it. The GPU's miss path deduplicates windows over the whole universe and keeps no position below the sweep level, so its counters cannot be charged to regions; the host's position-aware recursion (`result_at`) can, so the policy, its prices and the block stepping run there, and the GPU memo engine runs the uniform floor. The GPU follows once the miss path counts per region.
* **The price-based controller is a rent rule, without the credit.** The rule of Stage 4 as written (both prices summed since the region's content last changed at the region level, plain cells entered once their sum had stayed 15 % below the floor's over eight steps, the floor credited with what other regions saved by hitting its results) failed its acceptance test: 1.59 and 1.43 times the choice in hindsight on Hutton32b, 1.30 times on Life, and 1.22–1.38 times the floor on the Unit Life Cell, catacryst and gotts-dots. In plain cells only their own price can be observed, so the floor's sum stopped at its last value and the region left as soon as its own sum caught up with it; on the mixed universe the regions changed mode 2,072 times. Every region's two prices per step in the floor runs (`GHL_CONTROLLER_TRACES=1`) show what separates the cases at the roadmap's configurations: content that does not recur, the ROM's data or a soup, costs the floor four and a half to six times plain cells for as long as it lasts, while a floor that learns, as in Life's first steps or on the counter's bursts, costs two to three times for a few steps and less than plain cells afterwards. The rule built adds, at every step with a region-level miss in which the region has content, the floor's price minus three times that of plain cells to an excess bounded below; the region enters plain cells when the excess exceeds two plain-cells steps of a nominal region, and returns to the floor, its excess cleared, at the first step without a region-level miss. Steps without content count for nothing because a region at a growing pattern's front misses at the region level through its neighbours' cells while plain cells would cost it one insert: counted, those steps carried catacryst's front regions into plain cells just as content arrived. With it the controller costs 35.7 ms on the Hutton32b universes at 16-generation steps and 64×64 regions (the choice in hindsight: 31.9 as the floor run prices it, 32.1 as run; Algorithm 3: 48.3; uniform F16: 65.8), 28.5 ms at 8-generation steps and 32×32 regions (23.9; 25.1), and 3.26 ms on Life at 64-generation steps and 256×256 regions (3.19; 3.16), with no universe more than 0.1 % above the uniform floor. Its two constants were chosen by simulating the rule on those traces (`tests/fixtures/controller_sim.py`), so the test's universes do not test them independently; in that simulation the pairs around them pass as well (a premium of 2.5 with a threshold of 2 to 4, 3 with 1 to 3, 3.5 with 1 or 2). The credit changed nothing once the premium was in place (1.097 times the choice in hindsight on Hutton32b at 16-generation steps without it, 1.108 with it; 1.021 on Life either way), so it is not paid for: it costs a hash-map update per window.
* **The controller ships disabled.** It passes at the roadmap's three configurations but not at every configuration of Tables XXVII and XXVIII, whose universes the criterion names (`price_based_controller_tables_xxvii_xxviii`): at 16-generation steps with regions of 64×64 to 1024×1024 the sums stay within 1.17 times the choice in hindsight on both rules (Hutton32b 35.7–52.7 ms against 48.3–131.0 for Algorithm 3; Life 3.57–4.43 ms against 4.40–4.43 at the uniform floor and 4.41–7.23 for Algorithm 3), and every universe stays within 1.004 times the floor except the Unit Life Cell, at 1.11 times with 64×64 regions and 1.34 times with 128×128. At the step rule's other steps (`price_based_controller_step_rule_scales`) it costs 1.41 times the floor on the Unit Life Cell at 32-generation steps and 1.35 and 1.42 times on the mixed universe and the ROM at 64-generation steps with 256×256 regions, where the choice in hindsight is within 1 % of the floor. The failures share one shape. A region of the Unit Life Cell at 16-generation steps is new for 240 generations, one period, missing at every level and costing the floor up to 4.6 times plain cells, the price of a soup at that step; then its content recurs for the rest of the run, some 11,000 generations, over which the floor's learning pays. A 256×256 region of the ROM at 64-generation steps is new for 256 generations and then recurs to the end of the run. While the controller has to choose, both price exactly as content that never recurs, which the roadmap's configurations need it to put in plain cells (the soup at 64-generation steps, the ROM at 8 and 16): content that is new at every level costs the floor a fixed multiple of plain cells for a given step and region, 4.64 times for Hutton32b at 8-generation steps, 5.52 at 16 and 4.61 for Life at 16, and the Unit Life Cell's costliest region sits at it. A region in plain cells learns nothing below itself, so leaving them once the content recurs pays a period of learning again, which only regions that stay active for several periods repay. Telling those apart needs a sign of recurrence that plain cells can see, such as how many of a stepped region's nodes interning finds already present, and an estimate of how long a region stays active; neither is built. Waiting out a universe's first generations, when every pattern is new to the memo, does not separate them either: the ROM's regions are new from the first generation as well, and in simulation on the floor runs' traces no plain cells before generation 128 costs Hutton32b 1.65 times the choice in hindsight at 16-generation steps and 1.92 times at 8, where the Unit Life Cell needs 192 to 256 generations. Until a controller passes, `Config::controller` stays at the uniform floor, as the roadmap prescribes, and `Controller::Priced` enables this one. Two more reasons hold in this build whichever controller passes: a controller runs in host epochs and holds them to the step rule's steps, at most eight base tiles' sides, where the host recursion alone lengthens its step without bound, which long HashLife runs depend on; and it prices plain cells at the GPU's rate, the region model's and its tests', while this build steps them on the host at about a three-hundredth of it for the circuits (`Rates::paper`).
* **Table rebuild and sweep-tile changes through the host.** Both read the state back, replace the tables or the tile level, and upload again, through the batch claim per level that every upload already uses, so they are exact by construction. Both are rare: a rebuild doubles the table, and a change of sweep tile follows eight sweeps of evidence. A table is rebuilt past 45 % load, before a burst like the last one would take it past 90 %, and when one fills within a burst, which is then run again from the grid as it was before it. The parallel GPU passes (mark from the grids, reinsert, re-key) are not built, so a rebuild loses what the GPU learned: on the ROM each costs about 3 s of uploading and relearning.
* **Host learning writes the end state.** After a missed burst the host's positional sweep has computed every window of it, so its end state is known; the ID grid is written once instead of replaying the burst on the GPU, with the same result by exactness. The new entries are uploaded all the same, so the next burst hits.
* **Re-probe by a second sweep.** The GPU publishes results and then sweeps the active blocks again, instead of re-probing only the missed positions. A sweep is one dispatch either way; the second costs one more probe per active window in a sweep that missed, and needs no kernel of its own. Re-probing from the miss list is the cheaper alternative, not built.
* **Capacities.** Every wave starts at 4,096 windows per level and doubles after an overflow, the miss path's arena and atlas laid out again for the new capacity, then replays; capacities never shrink. Sizing them from the last burst's counters, as the roadmap has it, is not built: it would save dispatch width after quiet bursts and cost replays on learning bursts.
* **Traces and taps on the GPU.** `trace_step` gives the last burst's counters per level without the atlas's cells: the atlas buffer is overwritten by the next floor wave inside the same compute pass, and a copy cannot be recorded inside a pass, so keeping a wave's atlas needs a buffer per wave. On the host every wave and atlas is recorded at no cost. Taps are accepted but change nothing: maps are answered on request, at once when the universe is not stepping and at the next epoch boundary otherwise, so none has to be kept current between requests; a UI on the shared device reads them in place through `gpu_view`.
* **Cycles on the GPU.** Exact detection needs the earlier grid itself, not only its hash, so grids are kept on the host, which bounds them at $2^{16}$ tiles. A period with displacement shows on the GPU as a shifted grid, which a grid compared in place cannot see; the host's root is a node, free of position, which is why the host also catches displaced periods (gliders, spaceships).
* **The Hutton32 circuit was compiled from the table.** `ruletable2netlist` compiles and optimises any `@TABLE` rule instead of a hand-edited start; it works for every table rule, not only Hutton32, and its 597-gate result is checked on all $2^{25}$ neighbourhoods here and by the compiler.
* **Depth thresholds per rule.** $A_1$ and $A_2$ come from equation (6) with the plain cells' work per region scaled to the rule's $R_B$ and the memo engines' work kept at the counter's, because the latter is dominated by probes, whose rate does not depend on the rule.
* **The overview example writes `research/out/overview_ghl.json`.** `research/out/overview.json` is the harness's output and the oracle it is compared with; writing over it would compare the file with itself. `--out` writes elsewhere.
* **`Observer::tile` returns `Pending<Option<Tile>>`.** An observer can name any ID, and a `Pending<Tile>` for one that does not exist would never resolve.
* **AVX2 covers the adder tree and the two Hutton circuits.** These are the networks the paper measures; other networks are interpreted gate by gate, where the interpretation, not the lane width, bounds the rate.
* **Calibration's $R_P$** is measured with the claim kernel finding keys already committed, the same probe loop as the sweep's with one compare-exchange path untaken, rather than with a separate read-only kernel.

**Throughput, measured on 2026-11-29** (`benches/stages.rs` and `tests/golly.rs`; logs in `research/logs/2026-11-29/ghl-stage*.txt`; RTX 5060 Ti on wgpu's default backend, i5-6600K, a torrent client running in the background). Every timed run ended in the host recursion's state, or in Golly's, except the last two rows of Stage 1, which are not checked.

| Stage | Workload | Target | Measured | Against the target |
|---|---|---|---|---|
| 0 | The 22 runs of paper Table XXII, one thread, Golly timed the same day by the table's method | 0.26–0.97× Golly | 0.23–1.03× Golly | met overall (median 0.98 of the reference engine's ratio); lower on the ruler (0.29 against 0.55), squares (0.35/0.44) and the replicator (0.23/0.26); not closer to Golly on the idle displays (serial display 0.34/0.33) |
| 1 | Hutton32b, 8192 × 8192, plain kernel | $3.0 \cdot 10^{11}$ | $2.5 \cdot 10^{11}$ | 0.84× |
| 1 | Life soup, 8192 × 8192, plain kernel | $1.42 \cdot 10^{12}$ | $1.53 \cdot 10^{12}$ | 1.08× |
| 1 | ROM, $9.5 \cdot 10^{6}$ cells, plain kernel | $3.9 \cdot 10^{11}$ (40,859 gens/s) | $2.9 \cdot 10^{11}$ (30,838 gens/s) | 0.75× |
| 1 | Life, 2048 × 2048 soup, 4096 generations | 50,018 gens/s | 46,202 gens/s | 0.92× |
| 1 | Counter, `chaotic`, `squares`: shared tile | 804,105, 892,832 and 571,123 gens/s | 15,705, 15,981 and 30,361 gens/s | 51×, 56× and 19× short |
| 1 | Life, $256^{2}$ soup, shared tile | 2,092,859 gens/s | 2,002 gens/s | not comparable: on the unbounded plane the soup's gliders grow the grid the kernel steps |
| 2, 3 | ROM (PPMd), memo engine | $1.6 \cdot 10^{13}$ at 32×32 tiles, the hit path of a learned table | first run: none. After the fixes below: 641 gens/s with host learning, 325 with the GPU's miss path, both exact | another workload: one copy from its start, learning and table rebuilds included |
| 2, 3 | Unit Life Cell; `chaotic` | $3.6 \cdot 10^{14}$ for 32×32 phase-shifted copies; $1.8 \cdot 10^{12}$ projected for the miss path | host learning 80,601 and 20,159 gens/s; GPU miss path 2,542 and 4,927 gens/s | other workloads: one copy, learning included; the GPU's miss path is 4 to 32 times slower than the host's learning here |
| 4 | Counter, Algorithm 1 | the fastest of the three engines | 74,212 gens/s, against 114,596 for the host recursion alone | racing keeps re-timing the slow shared tile |
| 4 | Counter, host recursion with each controller | — | uniform floor 114,596 gens/s; price-based 55,373; Algorithm 3 6,814; plain cells 5,631 | the controllers hold the step to the step rule's and step plain cells on the host |

What the misses come from, as far as the code shows:

* **The shared tile.** `DenseGrid` is uploaded with a margin of at least 256 cells on every side and every generation steps the whole grid: for the counter's 191 × 197 cells that is 13 times the cells counted. The kernel's tile, 4 words by 8 rows for 16 generations, loads 6 by 40 words, so most of a workgroup's work is halo. An epoch takes about 4 ms, so the epoch never grows past 64 generations and its census read-back is paid every 64. Margins sized to the epoch, a grid cut to the active rectangle and taller tiles with several words per invocation are what the target needs.
* **The memo engine's overflows (fixed).** The tables grew only at the start of a burst past 45 % load, and one burst of new ROM content inserted more than the remaining half: `Memo::insert_tiles` refused past 90 %, which stopped the GPU engine, and on the GPU's miss path a claim that found no slot handed its sentinel to the stages after it, which built entries from it, so that a later read-back followed a "tile" past the store and wgpu panicked; with tables started small the same path ended silently in a wrong universe. Two more faults sat behind it: no stage read the overflow flag, so after any overflow the stages that followed consumed lists cut short and published results built from missing ones, which the replay kept; and the replay doubled the capacities without laying out the arena and atlas again, so the kernels, compiled without bounds checks, wrote past their regions. A claim into a full table also probed every slot, which on the ROM ran one submission past Windows' two-second GPU timeout and lost the device. Now every stage that consumes a list stops after an overflow (claims are still committed), a full table makes the burst return to the host, where the tables are rebuilt larger and the burst runs again from its snapshot, the miss path is laid out again for twice the capacity, probes are bounded at 256 slots, a burst that runs past 0.4 s halves the next one, and `Stats::gpu_error` reports the error after which the GPU stopped. `memo_overflows_are_recovered` starts tables and waves small enough to overflow on both paths.
* **The memo engine's targets** are rates of the hit path once a table has learned its universe, and the Unit Life Cell's is one of 32×32 phase-shifted copies; `benches/stages.rs` runs one copy of each pattern from its start, learning included. It needs a warm-up that learns the universe before the timed run, and the copies.

**Edge cases, measured on 2026-11-29** (`benches/stages.rs -- edge` and `-- codon`, Golly by Table XXII's method with `tests/fixtures/golly_edge.py`; logs `research/logs/2026-11-29/ghl-edge-*.txt`). Every final state equals Golly's.

*B0 rules on soups.* ghl runs them as Golly does: with S8, the complementary rule stored inverted; without it, two rules alternated with odd generations stored inverted, so that no engine steps a background that flashes. Golly's HashLife refuses the second kind ("B0-not-Smax rules are not allowed in HashLife"), so its times for them are QuickLife's.

| Rule, soup, generations | Golly | ghl host recursion | GPU plain kernel | GPU shared tile | Memo engine, host learning / GPU miss path | Algorithm 1 |
|---|---|---|---|---|---|---|
| B0/S8, 256², 1024 | 6.91 s (HashLife) | 2.27 s | 0.0083 s | 0.0147 s | 5.62 / 58.5 s | 12.2 s |
| B03/S23, 512², 4096 | 2.46 s (QuickLife) | 13.7 s | 0.134 s | 0.103 s | 38.9 / 195.9 s | 219.8 s; the memo engine filled its tables at their largest size and the GPU stopped |
| B0123478/S01234678, 512², 4096 | 1.04 s (HashLife) | 0.68 s | 0.105 s | 0.137 s | 1.16 / 4.89 s | 1.89 s |
| B0/S, 512², 4096 | 0.0007 s (QuickLife) | 0.026 s | 0.141 s | 0.080 s | 0.065 / 0.50 s | 0.31 s |
| B0125/S0135, 512², 1024 | 0.053 s (QuickLife) | 0.37 s | 0.035 s | 0.042 s | 0.77 / 1.59 s | 0.55 s |

On soups that stay new the dense kernels are what pays, 18 to 830 times Golly's speed; the memo engines learn nothing there, and Algorithm 1 kept choosing one of them, which on B03/S23 ended with the GPU stopped rather than with the plain kernel.

*A tape one cell tall.* `codon4-auto-retract` (Nobili32, `research/rules/Nobili32.table` from Golly's rule table repository, which Golly's RuleLoader runs to the same states as its built-in Nobili32) is a self-replicator whose tape is a line one cell tall across most of the pattern's 37,888-cell width; the copy is made after 4.31 × 10⁹ generations.

| Generations, step | Golly | ghl host recursion | Memo engine, host learning / GPU miss path | GPU plain kernel / shared tile |
|---|---|---|---|---|
| 2^16, 2^10 | 0.052 s | 1.45 s (28×) | 2.38 / 46.9 s | 19.5 / 73.9 s |
| 2^20, 2^10 | 0.209 s | 3.21 s (15×) | 7.52 / 779.8 s | |
| 2^24, 2^10 | 1.29 s | 14.5 s (11×) | | |
| 2^28, 2^20 | 6.04 s | 47.1 s (7.8×) | | |
| 4,311,744,512 (the copy made), 2^20 | 48.1 s | 302.7 s (6.3×) | | |

The tape is where ghl's base tile and floor cost most: a table rule of 32 states gets 8×8 base tiles and brute-forces 16×16 windows, each holding one row of tape, cell by cell through the table, where Golly's JvN algorithm works on far smaller leaves; the dense kernels step the whole 37,888-cell width with margins every generation.

**Against Golly at its best, measured on 2026-11-29 after the host's engines were rebuilt** (`tests/fixtures/vs_golly.py` with `examples/run.rs`; the suite is `tests/fixtures/vs_golly_suite.tsv`). The tables above describe the build as it was that morning; this is what replaced the host side of it, and why.

The comparison is per case (pattern, rule, generations). Golly 5.1's `bgolly` runs every algorithm that accepts the rule (HashLife and QuickLife for Life-like rules, its built-in JvN algorithm for Hutton32 and Nobili32, RuleLoader for rule files) at two steps, $2^{10}$ and the largest power of two that divides the run, timed by Table XXII's method (no output, the load-only time subtracted, the median of runs adding up to a second; a time under 30 ms is the difference of two process times of about 15 ms and is measured again as the median of 30 runs minus the median of 30 loads, taken in turns). Its fastest configuration is the baseline. GHL runs with `Config::default()`, timed around `Universe::step` alone, from a universe made for the run. Final states are compared by fingerprint. Golly runs on one core; GHL's recursion does too, its tiles use the machine's four, and a duel (below) uses two engines at once.

The default configuration is faster than Golly's best on all 45 cases, by a median factor of 2.3 and at least 1.10, and every final state equals Golly's:

| Pattern | Rule | Generations | Golly | Golly's best: algorithm, step | GHL | Engine that finished | Golly / GHL |
|---|---|---|---|---|---|---|---|
| `misc/Segmented ROM (256k).mc` | Hutton32b | 16,777,216 | 1.80 s | RuleLoader, 2^24 | 522.0 ms | recursion | 3.44 |
| `16x16 movie/16x16 movie.mc` | Hutton32 | 16,777,216 | 1.96 s | JvN, 2^24 | 1.14 s | recursion | 1.72 |
| `misc/serial display (32x32).mc` | Hutton32b | 16,777,216 | 231.2 ms | RuleLoader, 2^24 | 103.3 ms | recursion | 2.24 |
| `misc/BIN2BCD.rle` | Hutton32b | 16,777,216 | 67.2 ms | RuleLoader, 2^24 | 11.3 ms | recursion | 5.97 |
| `misc/parallel display (16x16).mc` | Hutton32 | 16,777,216 | 3.35 ms | JvN, 2^24 | 2.23 ms | recursion | 1.50 |
| `misc/efficient_demultiplexer.mc` | Hutton32 | 16,777,216 | 15.7 ms | JvN, 2^24 | 6.89 ms | recursion | 2.28 |
| `misc/weird designs/cpu.mc` | Hutton32 | 16,777,216 | 7.20 ms | JvN, 2^24 | 3.78 ms | recursion | 1.90 |
| `32x32 movie/32x32 movie.mc` | Hutton32b | 65,536 | 5.91 s | RuleLoader, 2^16 | 1.91 s | recursion | 3.09 |
| `misc/squares.rle` | Hutton32 | 65,536 | 2.29 s | JvN, 2^16 | 1.03 s | recursion | 2.22 |
| `replicators/Hutton-replicator.rle` | Hutton32 | 65,536 | 3.11 s | JvN, 2^10 | 2.84 s | recursion | 1.10 |
| `advanced counter v2.rle` | Hutton32b | 16,384 | 72.9 ms | RuleLoader, 2^10 | 26.5 ms | recursion | 2.75 |
| `advanced counter v2.rle` | Hutton32b | 1,048,576 | 2.30 s | RuleLoader, 2^10 | 559.9 ms | recursion | 4.11 |
| `advanced counter v2.rle` | Hutton32b | 16,777,216 | 2.41 s | RuleLoader, 2^24 | 434.6 ms | recursion | 5.54 |
| `misc/chaotic.rle` | Hutton32b | 16,384 | 443.2 ms | RuleLoader, 2^14 | 122.6 ms | recursion | 3.62 |
| `misc/chaotic.rle` | Hutton32b | 1,048,576 | 3.73 s | RuleLoader, 2^10 | 1.39 s | recursion | 2.69 |
| `misc/chaotic.rle` | Hutton32b | 16,777,216 | 6.22 s | RuleLoader, 2^10 | 2.52 s | recursion | 2.47 |
| `life/metapixel-galaxy.mc` | B3/S23 | 16,777,216 | 705.2 ms | HashLife, 2^24 | 199.6 ms | recursion | 3.53 |
| `life/Unit-Life-Cell-512x512.rle` | B3/S23 | 16,777,216 | 48.7 ms | HashLife, 2^24 | 20.9 ms | recursion | 2.33 |
| `life/ruler.mc` | B3/S23 | 16,777,216 | 58.3 ms | HashLife, 2^24 | 35.1 ms | recursion | 1.66 |
| `life/wedge-grow.mc` | B3/S23 | 16,777,216 | 565.3 ms | HashLife, 2^24 | 160.5 ms | recursion | 3.52 |
| `life/gotts-dots.mc` | B3/S23 | 16,777,216 | 1.02 s | HashLife, 2^24 | 292.2 ms | recursion | 3.49 |
| `life/metacatacryst.mc` | B3/S23 | 16,777,216 | 574.7 ms | HashLife, 2^24 | 155.7 ms | recursion | 3.69 |
| `life/catacryst.mc` | B3/S23 | 1,048,576 | 428.3 ms | HashLife, 2^20 | 115.3 ms | recursion | 3.72 |
| `life/mosquito5.mc` | B3/S23 | 1,048,576 | 1.31 s | HashLife, 2^20 | 385.3 ms | recursion | 3.39 |
| `life/jagged.mc` | B3/S23 | 1,048,576 | 623.0 ms | HashLife, 2^20 | 401.0 ms | recursion | 1.55 |
| `life/totalperiodic.mc` | B3/S23 | 1,048,576 | 1.64 s | HashLife, 2^20 | 1.14 s | recursion | 1.44 |
| `life/Unit-Life-Cell-512x512.rle` | B3/S23 | 4,096 | 41.9 ms | HashLife, 2^12 | 17.4 ms | recursion | 2.41 |
| `misc/squares.rle` | Hutton32 | 4,096 | 46.0 ms | JvN, 2^10 | 24.7 ms | recursion | 1.87 |
| `misc/chaotic.rle` | Hutton32b | 4,096 | 51.8 ms | RuleLoader, 2^12 | 23.8 ms | recursion | 2.17 |
| soup 512×512 (seed 1) | B3/S23 | 1,024 | 41.8 ms | QuickLife, 2^10 | 24.7 ms | tiles | 1.69 |
| soup 2048×2048 (seed 1) | B3/S23 | 4,096 | 1.12 s | QuickLife, 2^10 | 506.9 ms | tiles | 2.21 |
| soup 256×256 (seed 1) | B3/S23 | 65,536 | 163.7 ms | QuickLife, 2^10 | 58.3 ms | recursion | 2.81 |
| soup 256×256 (seed 2) | B0/S8 | 1,024 | 524.6 ms | QuickLife, 2^10 | 137.8 ms | tiles | 3.81 |
| soup 512×512 (seed 2) | B03/S23 | 4,096 | 2.52 s | QuickLife, 2^10 | 508.3 ms | tiles | 4.95 |
| soup 512×512 (seed 2) | B0123478/S01234678 | 4,096 | 76.6 ms | QuickLife, 2^10 | 64.8 ms | tiles | 1.18 |
| soup 512×512 (seed 2) | B0/S | 4,096 | 0.43 ms | QuickLife, 2^10 | 0.26 ms | tiles | 1.62 |
| soup 512×512 (seed 2) | B0125/S0135 | 1,024 | 48.6 ms | QuickLife, 2^10 | 24.4 ms | tiles | 1.99 |
| soup 512×512 (seed 3) | B36/S23 | 4,096 | 41.6 ms | QuickLife, 2^10 | 35.4 ms | tiles | 1.18 |
| soup 512×512 (seed 3) | B3678/S34678 | 4,096 | 110.1 ms | QuickLife, 2^10 | 79.4 ms | tiles | 1.39 |
| soup 256×256 (seed 3) | B1357/S1357 | 1,024 | 476.9 ms | QuickLife, 2^10 | 100.4 ms | tiles | 4.75 |
| `Self-Rep/JvN/codon4-auto-retract.rle` | Nobili32 | 65,536 | 53.1 ms | JvN, 2^16 | 33.6 ms | recursion | 1.58 |
| `Self-Rep/JvN/codon4-auto-retract.rle` | Nobili32 | 16,777,216 | 1.13 s | JvN, 2^24 | 763.5 ms | recursion | 1.48 |
| `Self-Rep/JvN/codon4-auto-retract.rle` | Nobili32 | 4,311,744,512 | 48.73 s | JvN, 2^24 | 33.23 s | recursion | 1.47 |
| `misc/extra/lotr1.PPMd-244K.rle` | Hutton32b | 2,112 | 44.19 s | RuleLoader, 2^6 | 683.0 ms | tiles | 64.69 |
| `misc/extra/lotr1.ANSI-1M.rle` | Hutton32b | 2,112 | 265.85 s | RuleLoader, 2^6 | 4.09 s | tiles | 64.99 |

What changed in the build:

* **The floor's brute force runs on whole AVX2 registers.** The four-lane word type the first build left to the compiler never became vector instructions: its "AVX2" path ran at the scalar path's speed ($7 \cdot 10^{8}$ cell-updates per second for Hutton32b). `cpu::simd::Y` names the instructions, and `cpu::win` steps one missed floor window in registers, one row per lane: a 16×16 window of a 32-state rule is five registers, a 32×32 window of a Life-like rule four, with shifts for the neighbours and no atlas to clear, blit into and extract from. The dense grid kernel (`cpu::leaf`) uses the same registers 256 cells at a time, split among threads on large grids: $3.9 \cdot 10^{9}$ cell-updates per second for Hutton32b on one thread, $1.7 \cdot 10^{10}$ for Life. Any gate network runs on registers through a small interpreter (`win::Prog`), not only the compiled circuits.
* **Smaller circuits, and Nobili32.** The embedded circuits are those `ruletable2netlist` had already found: 318 gates for Hutton32b (from the hand-made 367) and 344 for Hutton32 (from 597), each checked on all $2^{25}$ neighbourhoods. Nobili32 is a canonical rule now, with its table embedded and an 825-gate circuit compiled from it; a rule file whose table equals a canonical rule's gets that rule's circuit (`rule::hutton::embedded_network`), so a copy of `Nobili32.table` no longer runs cell by cell. That was the whole of the one-cell tape's gap: 91 % of `codon4`'s time was the per-cell table kernel.
* **The recursion is depth-first unless a trace is asked for.** `Engine::result_fast` is the classic recursion, one node at a time; the level-synchronous `solve` remains the oracle of the GPU's miss path and what `Config::trace` runs (the default is now `false`). A level's table is open addressing over node IDs with 32 bits of hash beside each ID, at most half full, so a probe reads one line of the table and a node's line only where the hash agrees; a node is 32 bytes with its result beside its children; populations are counted on first use. The five and four independent lookups of a miss are hashed once and their table lines prefetched together, which alone cut the counter's run by a third: the recursion is bound by memory latency, not by instructions.
* **A bulk run takes the largest power of two that fits as one HashLife step**, as Golly's better configuration does on most patterns. The recursion cannot reclaim midway, so a step is abandoned once it has created as many nodes as the memory limit holds and is taken in shorter steps after a reclaim.
* **Plain cells on sparse tiles** (`cpu::tiles`) replace the dense rectangle for content the memo cannot carry. The universe is tiles of 64×64 cells holding the even and the odd generation; a generation is written over the state of two generations before and compared with it on the way, and a tile is stepped again only if it or a neighbour's facing edge differs from two generations ago, so what is still or has period two costs nothing (QuickLife's scheme, on bit-planes, for any rule with a network, alternating B0 rules included). Tiles are created where a live edge reaches empty space. Many active tiles are stepped on every thread but one. A Life-like rule on the Moore neighbourhood sums each row's three cells once for the rows above and below.
* **A bulk run is a duel.** Where the universe is for the tiles (at most $2^{18}$ places hold a base tile, and those tiles are few or mostly distinct), the recursion and the tiles run at once on threads of their own and the state of the first to finish is kept; the other is cancelled. Nothing has to be guessed about the content, and the run costs what the better engine costs. The tiles take cache from the recursion, so they run in earnest only where they can win: the 16×16 blocks of two generations are remembered and those of the third looked up among them; where few were seen before (a soup) the tiles run at once, and where most were they wait until the time passed is an eighth of what they would need for the rest. A universe that goes quiet within four generations is finished on the tiles before a second thread is started. The state the tiles are ahead with comes back to the quadtree when something reads it.
* **Rules without a network** (a rule file as loaded) run on base tiles of 2×2 cells, as Golly's HashLife for rule tables does: a missed 4×4 window is four lookups in the table or walks of the rule tree (`cpu::cellwin`), and every larger square is memoized. Their second engine in the duel is plain cells by events (`cpu::sparse`): one state per cell in a rectangle that grows along what moves, and each generation only the cells are evaluated whose neighbourhood changed in the one before. A turmite changes a cell or two per generation: on `Turmites/Highway2074575.rle` of Golly's collection, 65,536 generations take the events 8.4 ms, the recursion 115 ms and Golly 92 ms; Langton's ant, 14.4 ms against Golly's 14.9.
* **The recursion on threads, on request** (`cpu::par`, `Config::threads`). The threads share the engine's tables for the length of a step: room is reserved beforehand so that nothing moves, a node or tile is inserted by claiming its table slot with a compare-and-swap and publishing the ID once it is written, and a node's result slot is claimed the same way, so that a result is computed once and the others wait for it. From sixteen base tiles' sides up (256 for a one-plane rule) the requests of a half-step go on a queue as a group; idle threads take from the oldest group, and a thread that waits for another's result takes requests from below the level it waits at, which keeps waits pointing down the levels and so free of cycles. The results are those of one thread, cell for cell (`threads_equal_one_thread`, and the suite's fingerprints). On four cores the replicator's 65,536 generations go from 2.84 s → 2.72 s, `squares` from 1.03 s → 816.1 ms and `32x32 movie` from 1.91 s → 1.54 s; a universe that is narrow or serial in time loses instead (`codon4`, a tape being read: 763.5 ms → 1.69 s), because its requests wait for one another and the shared tables cost more per operation. Three ways of deciding per run were built and measured (the node rate against one thread's, the number of threads computing at once, a trial of a tenth of a second each way); none was right often enough to leave on, and a wrong trial costs more than it saves, so the default is one thread and the choice is the caller's.
* **`Engines::Auto` opens no GPU.** The host's engines are what beats Golly on this suite; the GPU's engines run with `Engines::Gpu` or `Universe::with_gpu`, as measured above.

**The patterns that come with Golly** (`tests/fixtures/golly_survey.py` writes the suite: every RLE and macrocell file of the folders HashLife, Life, Life-Like, Loops, Other-Rules, Patersons-Worms, Self-Rep, Turmites, WireWorld whose rule GHL reads, for 65,536 generations each; same method, measured the same day). Of 256 patterns, 247 ran to the end in both programs within the limits (30 s per Golly configuration, 60 s for GHL): GHL's default configuration was faster on 234 of them, by a median factor of 2.1 over all 247, and every final state equals Golly's. Per folder: HashLife 18, Life 143, Life-Like 20, Loops 8, Other-Rules 12, Patersons-Worms 5, Self-Rep 29, Turmites 11, WireWorld 1.

The 13 it lost:

| Pattern | Rule | Golly | GHL | Golly / GHL |
|---|---|---|---|---|
| `Self-Rep/Codd/sheathing-demo.rle` | Codd | 0.22 ms (RuleLoader) | 0.56 ms (recursion) | 0.39 |
| `Life-Like/gems-c5648-spaceship.rle` | B3457/S4568 | 11.3 ms (QuickLife) | 24.3 ms (plain cells) | 0.47 |
| `Life/Still-Lifes/eaters-misc.rle` | B3/S23 | 0.10 ms (HashLife) | 0.22 ms (plain cells) | 0.47 |
| `Self-Rep/Codd/clocking-on-demo.rle` | Codd | 0.25 ms (RuleLoader) | 0.43 ms (recursion) | 0.58 |
| `Self-Rep/Banks/Banks-I-demo.rle` | Banks-I | 0.57 ms (RuleLoader) | 0.87 ms (recursion) | 0.66 |
| `Life-Like/spiral-growth.rle` | B34568/S15678 | 13.4 ms (QuickLife) | 19.7 ms (plain cells) | 0.68 |
| `Self-Rep/Codd/sensing-demo.rle` | Codd | 0.17 ms (RuleLoader) | 0.25 ms (plain cells) | 0.71 |
| `Other-Rules/replicator-neumann.rle` | B13/S13V | 0.16 ms (HashLife) | 0.19 ms (recursion) | 0.84 |
| `Self-Rep/Codd/construction-arm-demo.rle` | Codd | 0.70 ms (RuleLoader) | 0.77 ms (recursion) | 0.91 |
| `Other-Rules/Langtons-Ant.rle` | Langtons-Ant | 14.9 ms (RuleLoader) | 15.9 ms (plain cells) | 0.93 |
| `Life/Methuselahs/die-1120271.rle` | B3/S23 | 1.18 ms (HashLife) | 1.23 ms (recursion) | 0.95 |
| `Life-Like/white-whale.rle` | B345/S5 | 12.7 ms (QuickLife) | 13.2 ms (plain cells) | 0.96 |
| `Self-Rep/JvN/Hutton-replicator.rle` | Hutton32 | 2.84 s (JvN) | 2.94 s (recursion) | 0.96 |

Three kinds. Runs of under two milliseconds, where what is compared is the fixed cost of a run (the census, loading the tiles or the events' grid, starting the second thread) against a Golly time that is itself the difference of two process times of 15 ms. Small things that move or turn with a long period under Life-like rules (`gems-c5648-spaceship`, `spiral-growth`, `white-whale`): the tiles step whole 64×64 tiles, and QuickLife's 4×8 slices follow a small object more closely; in runs long enough to hold many periods the recursion takes over. And two at parity: Langton's ant, where the events alone take 14.4 ms and the duel's start costs the rest, and the Hutton replicator, 2.84 to 3.11 s in Golly over the day's measurements against 2.66 to 2.99 s (with the recursion alone on four threads, `Config::threads`: 1.55 s).

Not compared: 7 patterns that neither program finished within its limit (`Life-Like/b3578s23-failed-2d-replicator.rle`, `Loops/Evoloop.rle`, `Loops/SDSR-Loop.rle`, `Other-Rules/Ed-rep.rle`, `Other-Rules/HPP-demo.rle`, `Other-Rules/life-on-the-edge.rle`, `Other-Rules/life-on-the-slope.rle`), patterns that grow without bound, six of them under rules without a gate network, where both programs run a HashLife on 2×2 leaves; and 2 that only GHL finished (`Life-Like/coral.rle` in 54.43 s, `Life-Like/waffle-rake.rle` in 157.1 ms).

Rules GHL does not read are outside both comparisons: JvN29, Generations, Larger-than-Life, non-totalistic and Margolus rules, and patterns in MCell format.

**Plain cells on the GPU by active tiles and light-cone regions** (`gpu::brute`, `gpu::kernels::active_tile`, `examples/gpubench.rs`; built on 2026-11-29, replacing the shared-tile kernel of Stage 1 for dense grids).

What the first dense engine paid for. On this machine a dispatch chained after another in one compute pass costs 3.8 µs, a submit 74 µs and a dispatch with a read-back 126 µs; the kernels themselves reach $2 \cdot 10^{12}$ cell-updates per second on Life and $4 \cdot 10^{11}$ on Hutton32. A 512×512 soup therefore needs 3.8 µs a generation with one generation per dispatch and under a microsecond with sixteen. The universe measured 14 to 30 µs a generation, for two reasons that have nothing to do with the kernels: the grid was uploaded with a margin of four epochs on every side and every dispatch stepped all of it (for a 512×512 soup at epochs of 1,024 generations, 8,704×8,704 cells), and every epoch ended with a census read back from the GPU to learn where the live cells had gone.

*Active tiles.* The kernel steps a tile of 192×32 cells (six words by 32 rows; `brute::active_shape`) through $k = 16$ generations in workgroup memory, from the tile and a halo of $k$ rows and one word, as the shared-tile kernel did. What is new is a word of flags per tile, kept beside each of the two cell buffers: bit 0 says that the tile's cells after the dispatch differ from those before it, bit 1 that a cell in it is live. A workgroup first reads the flags that the dispatch before wrote for its own tile and its eight neighbours. If none shows a change it writes nothing and returns, its own flag carried over as "unchanged". This is exact, not a heuristic. Let the dispatch read buffer $S$ (generation $g$) and write buffer $D$, which holds generation $g - k$. No change in the tile and its neighbours between $g - k$ and $g$ means that the tile and everything within $k$ cells of it, which is all that can reach it in $k$ generations, are the same at $g$ as at $g - k$ (a tile is at least $k$ cells wide and tall, so its halo lies within the eight neighbours). The tile at $g + k$ is then the tile at $g$, which equals the tile at $g - k$, which is what $D$ already holds. So a tile is skipped exactly while its neighbourhood repeats with a period that divides sixteen: empty space, still lifes, blinkers, the idle wires and period-8 or period-16 clocks of a Hutton32 circuit. After anything that leaves the flags meaningless (an upload, a step by the plain kernel) one dispatch runs with a `force` bit and steps every tile it covers; the source buffer is the true state everywhere, so one such dispatch is enough.

*Light-cone regions.* A skipped tile still costs its launch (512 invocations that read nine flags and return: by the epochs' times about 18 ns a tile, against 70 to 120 ns for a tile that is stepped), so the dispatch should not cover tiles that nothing can have reached, and the engine should not have to ask the GPU where the cells are in order to know which those are. It does not need to: a cell influences its neighbours at one cell per generation, whatever the rule. If every cell that may be live at the start of an epoch lies in a box $B$, then after $j$ dispatches of $k$ generations every live cell, and every cell that differs from $k$ generations before, lies within $k \cdot j$ cells of $B$, and dispatch $j$ (counted from zero) can change only tiles within $k (j + 1)$ cells of $B$. Dispatch $j$ therefore covers exactly the tiles that meet $B$ grown by $k (j + 1)$ cells, a rectangle of tiles that widens by one tile row every two dispatches and by one tile column every twelve. The CPU computes all the rectangles of an epoch before it records the pass. Each dispatch takes its rectangle's origin (and its parity and `force` bit) from its own 32-byte record in one uniform buffer, selected by a dynamic offset on the bind group, and its extent from the dispatch's workgroup counts. No dispatch is sized from anything on the GPU, and no read-back happens inside an epoch: an epoch is a submit per 1,024 dispatches, sixteen thousand generations each.

The invariant that makes a rectangle safe: *a tile outside the dispatched rectangle has both cell buffers empty and both flags zero.* It holds after an upload (the grid is made empty and only the rows of the pattern's bounding box are written), it is kept by every dispatch (cells cannot leave the light cone, and a tile inside the rectangle gets its flag written whether it is stepped or skipped), and it is what allows a tile at the rectangle's edge to read its outer neighbours' flags as "unchanged" without their being written. At the end of an epoch the two flag buffers are read back, one word per tile and buffer in a single copy and map: the bounding rectangle of the tiles with any flag in either buffer is the next epoch's box $B$, to a tile's precision. It contains the live cells of the current buffer and those of the buffer before, which is needed because a tile whose cells died in the last dispatch still has its old cells in the other buffer; within two dispatches of the next epoch both are clean. A forced dispatch also covers the last rectangle of the epoch before, where stale flags may remain.

The grid itself is only memory. It is allocated with room for the rest of a short run or for a few epochs (`gpu::dense_room`: at most 256 MiB a buffer), zeroed by the device and never uploaded; tiles that the cone has not reached are never dispatched, so room costs nothing per generation. When the box comes within an epoch's generations of the ring the grid is copied into a larger one on the GPU. The upload writes the host's base tiles as the bit-planes they are, shifted into the grid's words (2,048×2,048 cells of Life in 5 ms; the first build read every cell through the quadtree into a byte per cell, 59 ms).

Measured on the suite's soups (`tests/fixtures/vs_golly.py --ghl shared`, Golly's fastest configuration as the baseline, times around `Universe::step`, upload included; every final state equals Golly's):

| Soup, rule, generations | Golly | First dense engine (plain kernel) | Active tiles, whole region per epoch | With light-cone regions | Golly / GHL |
|---|---|---|---|---|---|
| 512×512, B3/S23, 1,024 | 41.8 ms | 13.9 ms | 6.1 ms | 2.3 ms | 17.9 |
| 2,048×2,048, B3/S23, 4,096 | 1.12 s | 125.7 ms | 86.5 ms | 35.7 ms | 31.4 |
| 256×256, B0/S8, 1,024 | 524.6 ms | 11.0 ms | 5.7 ms | 3.3 ms | 161 |
| 512×512, B03/S23, 4,096 | 2.52 s | 126.0 ms | 24.1 ms | 16.3 ms | 155 |
| 512×512, B0123478/S01234678, 4,096 | 76.6 ms | 125.8 ms | 19.0 ms | 10.7 ms | 7.2 |
| 512×512, B0125/S0135, 1,024 | 48.6 ms | 14.2 ms | 6.1 ms | 2.3 ms | 21.3 |
| 512×512, B36/S23, 4,096 | 41.6 ms | 121.0 ms | 17.0 ms | 8.8 ms | 4.7 |
| 512×512, B3678/S34678, 4,096 | 110.1 ms | 36.7 ms | 14.0 ms | 6.8 ms | 16.3 |
| 256×256, B1357/S1357, 1,024 | 476.9 ms | 9.8 ms | 4.7 ms | 2.9 ms | 165 |
| 512×512, B0/S, 4,096 | 0.4 ms | 123.8 ms | 12.6 ms | 4.7 ms | 0.09 |
| 256×256, B3/S23, 65,536 | 163.7 ms | (over 60 s) | 2.58 s | 2.52 s | 0.07 |

The middle columns separate the two ideas: flags alone, with one rectangle per epoch grown by the whole epoch's reach, removed the stepping of empty margin but still launched it; the cone removed the launches, and the direct upload the rest. The last two rows are what plain cells cannot do on any hardware: a soup that dies in two generations, where Golly's 0.4 ms is less than one submit and one read-back, and a small soup run for 65,536 generations, whose ash and escaping gliders the cone follows out to a box 33,000 cells wide while a memoized engine steps each glider once.

Limits of the idea as built. The region is one rectangle per dispatch: past 256 tiles only the active ones are launched (below), but the scan still visits every tile between two objects far apart. The cone opens at the speed of light, one cell per generation, while Life's spaceships travel at half of that at most and a typical soup's edge far slower, so over a long epoch the rectangle outgrows the content; a shorter epoch tightens it at the price of a read-back, and the rule's own speed limit, where one is known, would tighten it for free. The box is kept to a tile's precision (192×32 cells as first built, 64×48 now). And activity is tested per period of a dispatch only (16 generations, or 12 where a run finds that faster): an oscillator of period 5 or 7, or a glider, keeps its tiles stepped.

**Lists, edges and the GPU in the duel** (the same day, after the measurements above).

*Lists of active tiles.* With the cone alone a 256×256 soup run for 65,536 generations took 2.5 s: its gliders spread the box to 33,000 cells across, and every dispatch launched every tile of it to find most of them idle. From 256 tiles in a dispatch's rectangle the dispatch now goes in two. A scan kernel, one invocation per tile of the rectangle, reads the nine flags that the tile would read, carries the flag of an idle tile over, and appends an active tile to a list while raising the counts of an indirect dispatch (atomically, in a record of 16 bytes per dispatch of the pass); the active-tile kernel is then dispatched indirectly over the list, 1,024 workgroups across, so that no workgroup is launched for an idle tile. wgpu checks the counts of every indirect dispatch with a dispatch of its own unless the instance is told not to; the counts here are bounded by construction, and `GpuContext` turns the check off. The soup's 65,536 generations went from 2.52 s to 0.166 s.

*Activity at the edges.* A tile was woken by any change anywhere in its eight neighbours. In a Hutton32 circuit most changes are signals running inside wires, mostly far from a tile's edge, and the tile beside them repeats. What reaches a tile within $k$ generations lies within $k$ cells of it, so the flag now also says in which of the four strips of $k$ cells along the tile's edges a change happened (bits 2 to 5), and a tile wakes for a neighbour's change only in the strip that faces it; for a neighbour at a corner, for a change in both of the strips that meet there, which every change in the corner square is. Exactness follows as before, with the halo in place of the neighbours. `squares`, the replicator and the 32×32 movie went from 0.236, 0.794 and 0.636 s to 0.175, 0.530 and 0.447 s.

*Nothing from nothing.* Where a rule keeps an empty neighbourhood empty at both parities (checked on the host when the kernels are made: B0 rules are stored that way, a rule table need not be), the kernel evaluates the rule only for words whose neighbourhood holds a live cell, and a warp whose 32 words are all empty skips it.

*Narrow tiles.* Wider and taller tiles than 6×32 words gained nothing on the sparse Hutton32 patterns (from 6×32 words for 16 generations to 14×48 for 8 the three patterns above stayed within 10 % of one another, `squares` excepted), because activity, not the halo, decides what is computed. Narrower ones did: with two words by 48 rows (64×48 cells) the replicator went from 0.534 to 0.331 s, the counter at 16,384 generations from 41.3 to 36.7 ms, and nothing measured got slower (`squares` 0.177 → 0.162 s, the 32×32 movie 0.447 → 0.424 s, the 2048² soup unchanged). In a sparse universe a few tiles are active at once, and a workgroup runs on one multiprocessor: a 192×32 tile puts 16 warps' sixteen generations on one of the GPU's 36 multiprocessors, one after another, where three 64×48 tiles share the same cells among three. The halo costs a larger share of a narrow tile's work (two of its four words), which on dense content the plain kernel below takes over.

*Twelve generations and sixteen.* A tile is skipped while its neighbourhood repeats with a period that divides the dispatch's generations. The replicator's signals repeat with periods that divide 12 and not 16: at 12 generations per dispatch it took 0.253 s against 0.331 s, while `squares`, the movie, the counter and the Life cases were 5 to 25 % slower at 12 than at 16. Both are compiled, and so is a third variant for content that is active everywhere, such as the ROMs during and after their first period of 528 generations: the plain kernel, one generation per dispatch, over the light cone (`kernels::plain_region`; on fully active 32-state content the active tile's halo makes it 2.2 times slower than plain cells, 56 against 25 µs a generation on the 9.5·10⁶-cell ROM). A run picks among them by trial (`GpuCore::dense_advance`): it starts with 16 generations, now and then gives an epoch to another variant, which takes over if it was 10 % faster, and waits twice as long before the next trial while the best stays the best. The plain kernel is tried only where nine tiles in ten changed in the last epoch of the active tile, and then first: on anything sparser its trial alone (95 µs a generation on the replicator, against 5.5) costs more than the choice can save. Switching is exact because each variant keeps the invariant of the light cone: a variant's first dispatch steps every tile of its rectangle, and after the plain kernel, which leaves no flags, both buffers are counted for the next box of live cells (a census of each, 0.1 ms), so that nothing the other buffer holds lies outside the next rectangles. The self-test steps a thin pattern through every variant and through switches between them, against the host.

*The upload.* Writing 148,221 base tiles of the larger ROM into a host array of rows took 48 ms of a 165 ms run: rows 6 KB apart, in the quadtree's order, so that nearly every write missed the processor's address translation. The host now packs the tiles' words in the store's own layout (8 ms) and a kernel ORs each row of each plane into its grid word on the GPU (2 ms; `kernels::scatter_tiles`): 11.8 ms in all.

*Reading less.* At the end of an epoch the host read both flag buffers in full, a word per tile, and looped over them: on a grid with room for a large universe, up to 0.7 million tiles and megabytes an epoch, which slowed the host's recursion running beside it (`mosquito5` for $2^{20}$ generations: 1.07 s with the GPU in the duel, 0.39 s without it). The kernels now keep the epoch's record themselves, eight words updated with atomics (`kernels::NOTE_FN`): the box of the tiles flagged in any dispatch of the epoch, which holds those flagged in either buffer at its end, and the changed and live tiles summed over its dispatches. After the plain kernel a reduction on the GPU bounds each buffer's live cells in four words (`kernels::bound`). An epoch ends with a read of 32 bytes; `mosquito5` in the duel took 0.45 s. And the epoch after a trial, which pays for switching back (a dispatch over every tile of the rectangle), no longer counts as the best variant's pace: with it, a slow switch-back once made `squares` settle on 12 generations and take 0.27 s instead of 0.17 s.

*Epochs and room.* The GPU's thread waits for an epoch by polling and watches the duel's cancel flag meanwhile, so that a side that lost stops at once: on `codon4`'s tape, where the GPU cannot win, joining its thread took 2.5 ms and the run 49 ms against the host's 34 ms alone; now 0.4 ms and 35 ms. Epochs then no longer need to be short for the duel's sake. They start at 512 generations; a run's tail shorter than half an epoch joins the epoch before it where the grid has room for it; and content whose box did not grow in the last epoch gets shorter epochs rather than a larger grid until it comes within 512 cells of the edge (a grid of $10^{8}$ cells of five planes costs about 6 ms to allocate, a read-back 0.1 ms; `squares` for 4,096 generations went from 18 to 12.6 ms by not growing). The replicator went to 0.257 s and `chaotic` for 16,384 generations to 30 ms.

*The GPU in the duel.* `Config { engines: Engines::Gpu, .. }` without a regime now runs the host's duel with the GPU as a third side (`examples/run.rs --config gpu`): the recursion, the host's tiles and the GPU's active tiles start from the same state, and the first to finish keeps its state (the GPU's goes to the quadtree when something reads it). The GPU joins runs of 64 to $2^{21}$ generations of universes that fit 256 MiB a buffer; from $2^{21}$ on, a dispatch's latency alone, about a microsecond a generation for a tile of Hutton32, loses to the memo. It joins after the recursion has run alone for a millisecond, so that a run the memo finishes at once pays nothing for the upload; its first epochs are 128 generations, so that a GPU side that lost stops within a fraction of a millisecond; and the host's tiles leave a core to the thread that records the GPU's epochs and waits for them (without it the replicator took 0.82 s instead of 0.48 s: the thread waited for a core between epochs, and the GPU idled).

The suite with the GPU in the duel (`tests/fixtures/vs_golly.py --ghl gpu`; Golly's times as above; every final state equals Golly's). GHL is faster than Golly on 45 of 45 cases, by a median factor of 3.5, and at least ten times as fast on 13; the GPU's active tiles finished first on 18:

| Pattern | Rule | Generations | Golly | GHL, GPU in the duel | Engine that finished | Golly / GHL |
|---|---|---|---|---|---|---|
| `misc/Segmented ROM (256k).mc` | Hutton32b | 16,777,216 | 1.80 s | 520.4 ms | recursion | 3.45 |
| `16x16 movie/16x16 movie.mc` | Hutton32 | 16,777,216 | 1.96 s | 1.11 s | recursion | 1.77 |
| `misc/serial display (32x32).mc` | Hutton32b | 16,777,216 | 231.2 ms | 104.8 ms | recursion | 2.21 |
| `misc/BIN2BCD.rle` | Hutton32b | 16,777,216 | 67.2 ms | 10.6 ms | recursion | 6.34 |
| `misc/parallel display (16x16).mc` | Hutton32 | 16,777,216 | 3.35 ms | 2.21 ms | recursion | 1.51 |
| `misc/efficient_demultiplexer.mc` | Hutton32 | 16,777,216 | 15.7 ms | 7.14 ms | recursion | 2.20 |
| `misc/weird designs/cpu.mc` | Hutton32 | 16,777,216 | 7.20 ms | 4.47 ms | recursion | 1.61 |
| `32x32 movie/32x32 movie.mc` | Hutton32b | 65,536 | 5.91 s | 423.1 ms | GPU active tiles | 13.97 |
| `misc/squares.rle` | Hutton32 | 65,536 | 2.29 s | 169.3 ms | GPU active tiles | 13.53 |
| `replicators/Hutton-replicator.rle` | Hutton32 | 65,536 | 3.11 s | 257.7 ms | GPU active tiles | 12.06 |
| `advanced counter v2.rle` | Hutton32b | 16,384 | 72.9 ms | 25.8 ms | recursion | 2.83 |
| `advanced counter v2.rle` | Hutton32b | 1,048,576 | 2.30 s | 446.1 ms | recursion | 5.16 |
| `advanced counter v2.rle` | Hutton32b | 16,777,216 | 2.41 s | 421.3 ms | recursion | 5.71 |
| `misc/chaotic.rle` | Hutton32b | 16,384 | 443.2 ms | 30.0 ms | GPU active tiles | 14.79 |
| `misc/chaotic.rle` | Hutton32b | 1,048,576 | 3.73 s | 1.41 s | recursion | 2.66 |
| `misc/chaotic.rle` | Hutton32b | 16,777,216 | 6.22 s | 2.84 s | recursion | 2.19 |
| `life/metapixel-galaxy.mc` | B3/S23 | 16,777,216 | 705.2 ms | 166.3 ms | recursion | 4.24 |
| `life/Unit-Life-Cell-512x512.rle` | B3/S23 | 16,777,216 | 48.7 ms | 16.6 ms | recursion | 2.93 |
| `life/ruler.mc` | B3/S23 | 16,777,216 | 58.3 ms | 31.0 ms | recursion | 1.88 |
| `life/wedge-grow.mc` | B3/S23 | 16,777,216 | 565.3 ms | 178.1 ms | recursion | 3.17 |
| `life/gotts-dots.mc` | B3/S23 | 16,777,216 | 1.02 s | 404.8 ms | recursion | 2.52 |
| `life/metacatacryst.mc` | B3/S23 | 16,777,216 | 574.7 ms | 192.0 ms | recursion | 2.99 |
| `life/catacryst.mc` | B3/S23 | 1,048,576 | 428.3 ms | 154.7 ms | recursion | 2.77 |
| `life/mosquito5.mc` | B3/S23 | 1,048,576 | 1.31 s | 432.9 ms | recursion | 3.02 |
| `life/jagged.mc` | B3/S23 | 1,048,576 | 623.0 ms | 395.9 ms | recursion | 1.57 |
| `life/totalperiodic.mc` | B3/S23 | 1,048,576 | 1.64 s | 1.15 s | recursion | 1.43 |
| `life/Unit-Life-Cell-512x512.rle` | B3/S23 | 4,096 | 41.9 ms | 8.13 ms | GPU active tiles | 5.16 |
| `misc/squares.rle` | Hutton32 | 4,096 | 46.0 ms | 12.2 ms | GPU active tiles | 3.77 |
| `misc/chaotic.rle` | Hutton32b | 4,096 | 51.8 ms | 8.85 ms | GPU active tiles | 5.85 |
| soup 512×512 (seed 1) | B3/S23 | 1,024 | 41.8 ms | 3.21 ms | GPU active tiles | 12.99 |
| soup 2048×2048 (seed 1) | B3/S23 | 4,096 | 1.12 s | 26.9 ms | GPU active tiles | 41.77 |
| soup 256×256 (seed 1) | B3/S23 | 65,536 | 163.7 ms | 120.8 ms | recursion | 1.36 |
| soup 256×256 (seed 2) | B0/S8 | 1,024 | 524.6 ms | 5.07 ms | GPU active tiles | 103.46 |
| soup 512×512 (seed 2) | B03/S23 | 4,096 | 2.52 s | 17.1 ms | GPU active tiles | 146.81 |
| soup 512×512 (seed 2) | B0123478/S01234678 | 4,096 | 76.6 ms | 8.02 ms | GPU active tiles | 9.54 |
| soup 512×512 (seed 2) | B0/S | 4,096 | 0.43 ms | 0.28 ms | host tiles | 1.51 |
| soup 512×512 (seed 2) | B0125/S0135 | 1,024 | 48.6 ms | 3.43 ms | GPU active tiles | 14.16 |
| soup 512×512 (seed 3) | B36/S23 | 4,096 | 41.6 ms | 7.47 ms | GPU active tiles | 5.57 |
| soup 512×512 (seed 3) | B3678/S34678 | 4,096 | 110.1 ms | 7.07 ms | GPU active tiles | 15.56 |
| soup 256×256 (seed 3) | B1357/S1357 | 1,024 | 476.9 ms | 4.40 ms | GPU active tiles | 108.41 |
| `Self-Rep/JvN/codon4-auto-retract.rle` | Nobili32 | 65,536 | 53.1 ms | 36.0 ms | recursion | 1.48 |
| `Self-Rep/JvN/codon4-auto-retract.rle` | Nobili32 | 16,777,216 | 1.13 s | 760.9 ms | recursion | 1.49 |
| `Self-Rep/JvN/codon4-auto-retract.rle` | Nobili32 | 4,311,744,512 | 48.73 s | 33.14 s | recursion | 1.47 |
| `misc/extra/lotr1.PPMd-244K.rle` | Hutton32b | 2,112 | 44.19 s | 43.2 ms | GPU active tiles | 1023.70 |
| `misc/extra/lotr1.ANSI-1M.rle` | Hutton32b | 2,112 | 265.85 s | 130.2 ms | GPU active tiles | 2042.34 |

Where ten times Golly is not reached, and why, as far as the measurements go. *Runs of $2^{20}$ generations and more* (the ROMs and displays at $2^{24}$, the Life metapatterns, the counter, `codon4`): HashLife's territory, where Golly's best is its own HashLife or JvN algorithm and the host's recursion is 1.3 to 6 times faster; plain cells on any hardware lose there, and the GPU's memo engine, as measured above, is slower than the host's. *Runs that are short on the host anyway* (`parallel display`, `cpu.mc`, the demultiplexer, a few milliseconds; the B0/S soup, a third of a millisecond): a submit and a read-back are 0.2 ms, so ten times Golly would leave the GPU less time than that. *Small universes with little activity* (the counter at 16,384 generations, Golly 4.4 µs a generation): a few tiles step sixteen generations of a 318-gate circuit one after another, with a scan, a launch and a wait between dispatches, about 2.5 µs a generation whatever the GPU's width. *Short runs on the GPU* (4,096 generations of the Unit Life Cell, `squares`, `chaotic`, a B36/S23 soup: 6 to 11 ms against Golly's 42 to 52): the upload, the first short epochs and their read-backs are a millisecond or more of a few. *A soup's gliders over a long run* (256×256, 65,536 generations): the cone's rectangle spans every glider, 33,000 cells across, and every dispatch scans it; the recursion wins there. What would move these: for long runs, a memo engine that beats the host's recursion (the four-thread recursion of `cpu::par` is 1.5 to 1.9 times faster on wide universes, not chosen automatically); for gliders, a list of active tiles carried from dispatch to dispatch instead of a rectangle scanned.

**Rule files against their specification and Golly; JvN29** (2026-11-29, after the measurements above).

*The specification.* The `@TABLE` format is specified on the Rule Table Repository's TheFormat page and in Golly's Help > File Formats, the `.rule` sections on its NewRuleFormat page and in the same help, the neighbourhoods and their symmetries on its RoadMap page; where the text leaves a point open (which of two images of one transition applies, the order in which bound variables are expanded, how fields are separated), Golly's `ruletable_algo.cpp` decides, as Golly is what the files are written for. Copies are in `sources/ruletablerepository/`.

*The oracle* (`tests/fixtures/rule_oracle.py`). Every rule file is run from two random soups of its states for 40 generations in Golly's RuleLoader and in GHL (`examples/run.rs --config cpu`), and the final states are compared by fingerprint; a `@TABLE` rule is also compiled by `ruletable2netlist --raw`, whose own `--golly` check runs the netlist, and with it the parser of `ca-rule`, against Golly. The files: one per point of the specification (the two examples of TheFormat, WireWorld with all its sections, bound variables, outputs of every kind, variables inside variables, comments and whitespace, the first match among general cases and exceptions, all 21 pairs of neighbourhood and symmetry that Golly supports, the comma-free form with ten states, a `.tree` file and a `@TREE` section, the first of a `@TREE` and a `@TABLE` section, the first of two `@TABLE` sections, unknown sections, `@` lines in the description, a 40-state table that GHL holds as a rule tree), 150 random tables over every pair of neighbourhood and symmetry with variables, bound variables, copied outputs and the comma-free form, Golly's 64 rule files and the four in research/rules. `bgolly` reads `.rule` files only; a bare `.table` or `.tree` is wrapped in one for it.

What the specification and Golly showed, and was fixed:

* **The first of `@TABLE` and `@TREE`.** Golly takes whichever section comes first; GHL took `@TABLE` always.
* **What starts a section.** A line with `@` and an upper-case letter at its start. GHL also took indented `@` lines, so that a description mentioning "  @TABLE" ended the `@RULE` section; `ca-rule` did the same and read a second `@TABLE` section into the first.
* **The rule's name** is the rest of the `@RULE` line; GHL took the next line of the description when that was empty.
* **`@COLORS`.** A line's leading numbers count: four set a state, six a gradient over the live states (from the first live state's colour to the last's, rounded), text after them is ignored. GHL counted every number on the line, so that "1 0 128 255 light blue 2" was dropped, ignored gradients, kept state 0 black whatever the file said and took an explicit black for "not given".
* **Fields.** Golly separates a transition's fields by commas, spaces or tabs and ignores fields after the last one it needs; the comma-free form, a digit a field, holds only with at most ten states, no comma and no variable declared yet. GHL split at commas only; variables' states may be separated by spaces as well.
* **Which image applies.** A transition with bound variables stands for one transition per combination of their values, and each of those for its images under the symmetries. Where two images of one transition match a neighbourhood and copy different cells, the one from the earlier combination applies, and Golly orders combinations by the variables' names, the first varying fastest, each through its states in the order declared. GHL took the variables in the order they appear; `ca-rule` kept bound variables symbolic and tried the images in the symmetry's order, which on one random table (a copied output under rotate4reflect) gave 4 where Golly gives 0 in 197 of 300,000 neighbourhoods. Both now expand as Golly does (`ca-rule` produces concrete cases, which the compiler handles unchanged).
* **`ca-rule`'s variables.** A single-state variable as the output (allowed since Golly 2.2) was refused; a name declared again could share an index with another variable, binding the two, and transitions read the last declaration instead of the one before them.
* **Capacity.** `ca-rule` refused tables of more than 20,000 cases after expanding `permute`; the limit is 65,536 now, and beyond it the compiler refuses cleanly (two random tables, each a few `permute` lines of distinct variables, which the 40,320 arrangements of eight neighbours exceed). GHL's parser has no such limit.

Kept, because they accept what Golly refuses and change nothing that Golly accepts: neighbourhood names in any case, a single state (GHL), `neighborhood:` and `symmetries:` in any order, defaults for missing descriptors (Moore for GHL, von Neumann for `ca-rule`, no symmetry), and in `ca-rule` symmetries Golly does not offer for a neighbourhood but whose meaning is clear (`reflect` for `reflect_horizontal`, rotations that divide the neighbours).

Result: 252 of 252 rule files agree with Golly, the compiler's check included. A soup's two-letter states must not be split across lines of an RLE file: Golly does not join them, GHL's reader did (the oracle's first soups did that, and are written correctly now).

*JvN29.* `JvN29.table` (Golly's rule table repository, made from Golly's built-in JvN29 by `make-ruletable.cpp`: 29 states, von Neumann, no symmetry, 102 transitions, no bound variables) is the fourth canonical rule (`Rule::named("JvN29")`, `rule::hutton::jvn29`), its table embedded with a circuit: `ruletable2netlist` builds it in 292 gates (the folded style, 253 nodes, depth 20) in 29 s and optimises it to **129 gates** (AND 55, OR 32, XOR 25, NOT 17; depth 40) in 430 s, checked on all $29^5 = 2.05 \cdot 10^7$ neighbourhoods by the compiler and again by `canonical_circuits_and_hashes` against GHL's own reading of the table. That is less than half of Hutton32b's 318 gates: von Neumann's rule has no crossing state and no XNOR gate, and its 102 transitions simplify to 68. A copy of the file loaded as a rule gets the circuit (`embedded_network`, by the table's hash), and the host's AVX2 kernels run it as `C5::JvN29`; the GPU's kernels are generated from it like any network.

The patterns are Golly 5.1's JvN29 patterns (`Patterns/Self-Rep/JvN`, copied to research/patterns/Self-Rep/JvN, the gzipped ones decompressed). Golly runs them with its built-in JvN29 (the JvN algorithm), GHL with the default configuration and with the GPU in the duel; every final state equals Golly's:

| Pattern | Generations | Golly (step) | GHL | Golly / GHL | GHL, GPU in the duel | Golly / GHL | Engine that finished | State |
|---|---|---|---|---|---|---|---|---|
| `counter-demo.rle` | 16,777,216 | 23.5 ms (2^24) | 15.4 ms | 1.53 | 14.2 ms | 1.65 | Host | same,same |
| `small-JvN-self-replicator.rle` | 4,096 | 337.2 ms (2^10) | 121.3 ms | 2.78 | 13.7 ms | 24.56 | GpuSharedTile | same,same |
| `small-JvN-self-replicator.rle` | 65,536 | 2.45 s (2^16) | 1.53 s | 1.60 | 187.9 ms | 13.03 | GpuSharedTile | same,same |
| `small-JvN-self-replicator.rle` | 262,144 | 10.94 s (2^18) | 8.66 s | 1.26 | 909.4 ms | 12.03 | GpuSharedTile | same,same |
| `JvN-loop-replicator.rle` | 4,096 | 2.06 s (2^10) | 1.02 s | 2.02 | 977.2 ms | 2.11 | GpuSharedTile | same,same |
| `JvN-loop-replicator.rle` | 65,536 | 10.30 s (2^10) | 4.81 s | 2.14 | 4.82 s | 2.14 | Host | same,same |
| `partial-constructor.mc` | 65,536 | 3.47 s (2^10) | 1.17 s | 2.97 | 121.5 ms | 28.55 | GpuSharedTile | same,same |
| `partial-constructor.mc` | 262,144 | 8.82 s (2^10) | 2.69 s | 3.27 | 470.1 ms | 18.77 | GpuSharedTile | same,same |
| `sphinx.mc` | 1,048,576 | 367.6 ms (2^20) | 141.3 ms | 2.60 | 182.5 ms | 2.01 | Host | same,same |
| `sphinx.mc` | 16,777,216 | 1.54 s (2^24) | 745.1 ms | 2.07 | 736.1 ms | 2.09 | Host | same,same |
| `sphinx-spark.mc` | 16,777,216 | 5.31 s (2^24) | 3.69 s | 1.44 | 3.76 s | 1.41 | Host | same,same |
