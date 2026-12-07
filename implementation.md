# GHL library: implementation roadmap

This document turned the first design of GPU HashLife (GHL), as the first version of [`paper.md`](paper.md) described it, into a library. It covers that whole method: the bit-sliced kernels, the hit path, the miss path, the choice of engine per region and per universe, for every rule of Golly's HashLife family. Section 9 records what was built, measured and changed, up to the algorithm that `paper.md` now describes (a race of the host's recursion, the CPU's tiles and events, and the GPU's active tiles); Section 10 keeps the first paper's cost model, algorithm and measurements, which Sections 1 to 9 cite.

The deliverable is a Rust library. Drawing, input, editing tools and everything else a user sees belong to a separate UI project that depends on it. Section 7 defines what that project gets, and Section 8 what it can look at: everything the first design's overview figure (Section 10) shows, read from the running engine.

Throughput targets are in cell-updates/s over the pattern's bounding box, with generations/s in parentheses, as in the paper. "Table N (§10)", "Section N (§10)", "Algorithm N (§10)" and "equation (N) (§10)" refer to the first paper's numbering, kept in Section 10; `reproduce.sh <target>` refers to `research/reproduce.sh`, whose harness commands serve as the reference implementation and the test oracle throughout.

## 1. Scope

**In the library**

* Rules: every rule of Golly's HashLife family. Life-like rules in B/S notation on the Moore, hexagonal and von Neumann neighbourhoods, with B0 rules through Golly's conversion into rules without B0 alternated between even and odd generations; Golly `@TABLE` and `@TREE` rules with up to 256 states on the Moore, von Neumann, hexagonal and one-dimensional neighbourhoods; Hutton32 and Hutton32b from the canonical tables in `research/rules`.
* Pattern I/O: RLE (extended states), macrocell, and the archived application's palette PNG.
* Simulation: the full GHL algorithm (Algorithms 1–3 (§10)) on a GPU through wgpu, and the host recursion on the CPU, with results bit-identical to per-cell stepping on every path.
* Queries a front end needs: generation, population, bounding box, cells of a region, per-tile summaries for zoomed-out views, fingerprints.
* Introspection: the engine's own data structures and counters, read while it runs: tile IDs, memo tables, the outcome of a sweep, the waves of a step, the atlas of a floor wave, the engine per region, the calibrated rates (Section 8).
* Edits: setting cells and pasting patterns between steps.

**Not in the library**

* Windows, event loops, egui or any other GUI toolkit, rendering pipelines, colour schemes beyond the rule's palette, undo history, file dialogs.
* The measurement harness. `research/` stays as it is; the library copies what it needs and is tested against it.
* Golly's side of any comparison. The library reports its own rates; a UI that shows them against Golly ships recorded figures or runs `bgolly` itself.

## 2. What exists and what is reused

Table IX (§10) lists where each component of GHL stands. In terms of code:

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
| `cmd_adapt.rs` | per-region floors and engines, cost model, controller (Algorithm 3 (§10)), the region model: plain cells and the cheaper engine per region priced from a floor run (model only) | `sched`: the policy logic and the prices; the costs come from live counters instead of the model |
| `cmd_overview.rs` | the data of the overview figure, computed by the reference engine: cells, tile IDs and nodes per level, a memo table slot by slot, one sweep window by window, the waves of a step with the atlas of a floor wave, miss rates over time, the controller's regions | `inspect`: the same data from the running engine; `overview`'s JSON is its test oracle (Section 8) |
| `gpu.rs` (`Gpu::timed`, `pipeline_with`) | timing that submits pending uploads before the clock starts; shader modules with or without naga's runtime checks | `gpu::calibrate`, `gpu::context` |
| `cmd_gpu.rs` (`gpu-latency`) | dispatch, pass, submit and read-back costs; fixed-capacity wave | `gpu::calibrate` (Section 5.2) |
| `cmd_bitslice.rs` (`WINDOW_KERNEL`), `cmd_brute2.rs` | one thread per window; class-compressed table | not used: both lose to the kernels above (Section VI-C (§10)) |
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
      epoch.rs          Algorithm 1 (§10): epochs, regime choice, racing
      region.rs         the region grid (four steps wide), the step, the price of a stepped region (equation (7) (§10))
      controller.rs     engine per region: Algorithm 3 (§10) and the price-based choice
      sweep_tile.rs     raising and lowering the sweep tile
      cost.rs           costs from live counters and calibrated constants
    inspect/            counters and their history, maps (IDs, outcomes, regions, memo), step traces (Section 8)
    query.rs            region read-back, tile summaries, fingerprint, stats
  tests/                oracles against research/ code, recorded Golly fingerprints, `overview` JSON
  benches/              throughput targets of Section 4
  examples/overview.rs  writes research/out/overview.json through the public API alone (Section 8.4)
```

Feature flags: `gpu` (default) and `png`. Without `gpu` the library runs the host recursion only, which runs at 0.26–0.97× Golly's speed (Table XXII (§10)); for idle universes and long runs of small ones that is the engine to use, so closing the gap to Golly is part of Stage 0.

**Kernels are WGSL.** Every kernel is WGSL source, generated or templated by Rust code and compiled by wgpu, as in the harness. What depends on the rule (the B and S sets, the circuit, the tile shape, $k$) is substituted before compilation, so changing the rule at run time is a new shader module, not a rebuild. Kernels that have passed their cell-exact tests may be compiled as trusted modules, without naga's index clamping and loop bounding: that is worth 18 % on the Life shared-tile kernel at $1024^{2}$ (714,984 to 841,863 gens/s) and nothing on the other kernels measured.

CubeCL is not used. `cmd_life_cubecl.rs` ports `gpu-life` to it kernel for kernel (`logs/2026-11-26/cubecl-life.txt`). On large grids it runs at the WGSL kernels' rate, and its SPIR-V path runs the shared tile 9–17 % faster than trusted WGSL. But where dispatch latency dominates it is 2.0–3.9× slower (the plain kernel at $256^{2}$ and $1024^{2}$), because every launch is a submission of its own and an epoch cannot be kept inside one compute pass (Section 5.1). It is also a pre-release, pinned to one exact version, with gaps met in the port: typed literals, no destructuring of tuples, a runtime trait that is not re-exported. The kernels are pure functions of words with the rule as a compile-time parameter, so they would port directly; the decision is to be revisited when CubeCL is stable and can chain launches in one pass.

## 4. Stages

Each stage ends in something a UI can use, in checks that already exist in `research/`, and in the introspection of what the stage adds (Section 8). Stage 1 depends only on Stage 0; Stages 2 to 4 build on each other; Stage 5 can start after Stage 2.

### Stage 0: foundation (CPU only)

* Workspace, crate skeleton, error type, `Config`.
* `rule`: parse B/S notation; load Golly `@TABLE` and `@TREE` rules on every neighbourhood into a table where it fits and a tree otherwise; convert B0 rules as Golly does; embed the two canonical Hutton tables; expose the palette and, where the rule has one, its gate network.
* `io`: RLE read and write, macrocell read and write, palette PNG behind `png`.
* `tile` and `cpu::hl`: port of `hl.rs` with base tiles stored as bit-planes (8×8 cells for Hutton32b, 16×16 for Life, from the rule's $\rho$), the level-synchronous `solve`, root stepping and `result_at`; per-level statistics.
* `cpu::leaf`: the rule's network on `u64` bit-planes (`bitslice/step_planes.rs` for Hutton32b, the adder tree for Life-like rules) as the host's brute-force step, replacing per-cell LUT lookups. On the CPU it is 2.0–3.5× the LUT on real content (Table XXXII (§10)); with it the host floor moves to 16×16 windows as well (Section VI-H (§10)), which is to be confirmed by measurement here.
* Public API for a CPU-only `Universe` (Section 7).
* `inspect` on the host recursion: IDs, tiles and nodes per level, per-level counters and their history, the trace of a step with its waves and the windows of a floor wave, the network and its signals on a chosen word.

Done when:

* the rule implementation equals both Hutton tables on all $2^{25}$ neighbourhoods (`reproduce.sh correctness`), and every Life-like rule's table equals its B/S definition on all $2^{9}$;
* the engine agrees with per-cell stepping on the 22 configurations of `ca-research selftest`;
* final states match Golly's fingerprints for the patterns of `reproduce.sh head2head`, `runlength` and `life-h2h` (Hutton32, Hutton32b and Life, $2^{20}$ to $2^{24}$ generations). The fingerprints are recorded once with `bgolly` and committed as test fixtures, so the library's tests do not need Golly;
* on one thread the host recursion is at least at the 0.26–0.97× of Golly's speed that the reference engine reaches (Table XXII (§10)), and closer to Golly on the idle displays, where the gap is widest;
* the inspector reproduces the keys `structures`, `structures_life` and `waves` of `ca-research overview` for the figure's universes (Section 8.4).

### Stage 1: plain cells on the GPU

The first GPU engine steps a dense grid without memoization. It replaces the archived kernel and is useful to a UI on its own.

* `gpu::context` with an optional external `wgpu::Device` and `Queue`, so the UI can share them.
* `gpu::brute`: for each rule class the plain kernel ($b$ `u32` per 32 cells, zero ring, 8×8 workgroups, ping-pong buffers, all generations of a submit in one compute pass) and the shared-tile kernel with $k = 16$ for small grids: the Life-like adder tree on one plane (WGSL generated from the B and S sets, as `cmd_life.rs` does), the synthesised circuit for Hutton32b, and the byte-LUT kernel for table rules without a circuit (Hutton32 today); a rule-tree kernel for tables that do not fit.
* `gpu::calibrate` measures the chosen kernel's rate at start-up; with the probe rate it gives the rule's $\rho$, which sets the floor and the base tile (Table II (§10)): 16×16 windows on 8×8 base tiles for Hutton32b, 32×32 on 16×16 for Life.
* Choice between shared tile and plain kernel: the crossover lies between $3 \cdot 10^{5}$ and $9.5 \cdot 10^{6}$ cells and was not located. Implement both and race them (Stage 4); until racing exists, use the shared tile below $3 \cdot 10^{5}$ cells.
* Grid growth: re-allocate with a margin when live cells reach the ring.
* `inspect`: the calibrated rates, the kernel in use with its tile shape and $k$, cell-updates and time per epoch.

Targets (Tables XIII and XVI (§10)), cell-exact against the CPU after every benchmark:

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
* Sweep tile: start at 16×16 and raise it while the hit rate stays above 40 % (equation (5) (§10)); every level shares the tables, so a change of level is a parallel re-key of the ID grid.
* `cpu::reclaim` is needed from here on: the reference engine never reclaims and grew to 148 M nodes (about 7 GB) on the replicator. Mark what is reachable from the current grids, rebuild, re-key.
* `inspect`: the ID grid, the tile store and the memo tables as they lie in VRAM; the outcome of the last sweep per tile (the sentinel is the miss mask); windows, distinct windows and misses per sweep as a history.

Targets (Tables XVII, XVIII, XX and XXI (§10)), tile-exact against the host's prediction:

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

The host leaves the per-wave path. This is the stage the first paper had not measured as a whole.

* Miss compaction: missed positions append to a miss list.
* Deduplicate and claim (`cmd_insert.rs`): claim word 0 (empty), $j+1$ (claimed in this batch by element $j$) or bit 31 (committed); a thread that finds a slot claimed by element $t$ compares against $t$'s key in the immutable batch input; a second dispatch commits. Measured at $1.0\text{–}1.3 \cdot 10^{9}$ requests/s ($4.9 \cdot 10^{8}$ for the first batch into an empty table) with 0 unresolved, 0 wrong keys and 0 duplicate IDs over 67 M requests.
* Expand each distinct missing key into a $2s \times 2s$ window of an atlas; evaluate the atlas with the brute-force engine for $s/2$ generations; intern the central tile by content with the same claim protocol; publish the result ID and re-probe the missed positions.
* Level-synchronous recursion (Algorithm 2 (§10)): the rule's base tiles and floor (F16 on 8×8 tiles for Hutton32b, F32 on 16×16 for Life), every level above memoized. While periodic content is new the step is one base tile's side, 8 generations for Hutton32b and 16 for Life (Table XXX (§10)): a step that does not divide a period multiplies the learning time, and the ROM takes 33 steps to recur whatever the step.
* Dispatch sizing: no indirect dispatch. Every stage is dispatched for a fixed capacity taken from asynchronously read, possibly stale miss counters; invocations beyond the live count return at once; a wave that overflows a capacity leaves a sentinel and is replayed from the last snapshot with a larger one.
* Atlas evaluation with the shared-tile kernel, since an atlas of missed windows is a small grid: a first generation costs a dispatch of 3.5 µs and each further one in the tile about 1.1 µs, which would take a wave from about 53 µs to about 37 µs (projected, not run).
* `inspect`: requests, distinct windows, misses and inserts per level and wave from the GPU's own counters; capacities and overflows; the atlas buffer of a wave with the positions of its windows.

Targets (projections, Table XXXIII (§10) and Section VII-A (§10)):

| Quantity | Target |
|---|---|
| Miss-path wave of 16 fixed-capacity dispatches | 50–55 µs (measured empty) |
| Learning one ROM period | 0.1–0.5 s (the host takes 84–88 s) |
| Non-repeating logic, $\mu \approx 1.7$ % at 16×16 | $1.8 \cdot 10^{12}$ |
| Displays, $\mu \approx 3.5$ % | $1.0 \cdot 10^{12}$ |
| Hutton replicator, 262,144 generations | 0.4 s of probes and 5–15 s of wave latency |

Checks: cell-exact against the host after every run; the GPU's own counters (requests, misses, inserts per level) equal the host recursion's for the same universe and steps, which is how `adapt` costs are validated and what makes a host trace a true picture of a GPU step (Section 8.2).

### Stage 4: adaptivity

* Universe-wide floor from the active area (Table XXXI (§10)): below $A_1$ no memo, plain cells; one level coarser than the rule's floor up to $A_2$; the rule's floor above. For Hutton32b $A_1 \approx 1.0 \cdot 10^{6}$ and $A_2 \approx 1.3 \cdot 10^{7}$ active cells; for another rule both follow from equation (6) (§10) with the calibrated rates. Regions may only go coarser than the universe's floor.
* Region and step from the region model (equations (7)–(9) (§10), Tables XXIX and XXX (§10)). The region is four steps wide, the smallest a step admits. The step is one base tile's side while periodic content is new (Hutton32b: 8 generations and 32×32 regions; Life: 16 and 64×64) and two to eight base tiles' sides where the memo engine carries the universe (Life's universes are cheapest at 64 generations and 256×256 regions). The step is universe-wide and changes at epoch boundaries. The rule for changing it is not in the first paper: start at one base tile's side, lengthen while no region is in plain cells and the hashing above the floor dominates the epoch, shorten when plain cells are entered.
* Plain cells as blocks. Regions in plain cells are stepped together by the plain kernel over a mask of regions, so that neighbours share their halos, and are converted to tile IDs once per step. This is a requirement, not a refinement: stepped as isolated windows, which is all the reference engine can do, the choice per region costs 145.3 ms against 60.8 for uniform F16 on the Hutton32b universes (Section VI-G (§10)), and every gain below disappears.
* The price of both engines per region, from live counters. Requests and misses at and above the region level do not depend on the engine below it, so the floor's own region-level misses say which regions plain cells would step; at $q$ times their cell-updates (equation (7) (§10), with the calibrated rates) that is the price of plain cells without running them. The price of the floor is what the region's windows cost at and below the region level. `cmd_adapt.rs` computes both (`PlainModel`, `hindsight`) and asserts the first against every plain-cells run.
* The controller. Algorithm 3 (§10) is ported first (`cmd_adapt.rs`, `decide`): start at the floor; price coarser alternatives from the region's own statistics and switch when 15 % cheaper; price finer ones by subdividing one floor miss in sixteen; from plain cells, a two-step trial at most every 16 steps, the interval doubling up to 256 while trials fail. Its entry rule is its limit: it enters plain cells on bursts of misses that the floor would have learned, costs 49–55 % more than the engine per region chosen in hindsight on Hutton32b and loses to the uniform floor on Life (Table XXIX (§10)). Its replacement uses the two prices above, accumulated over the steps since a region's content last changed at the region level, and enters plain cells only when their price has stayed below the floor's over a span in which the floor could have learned; learning that other regions reuse is credited to the region that paid for it, because a price per region is 14–26 % too low for plain cells on a universe built from copies. This rule is a design, not a measured component.
* Racing in the latency-bound regime (Algorithm 1 (§10), line 4): host recursion, shared-tile kernel and plain kernel each time one epoch; keep the fastest; re-time the others with exponential back-off. Switching costs a read-back (0.1–2.4 ms), so it happens only at epoch boundaries.
* Cycle detection: IDs are canonical, so a hash of the ID grid per epoch detects a globally periodic universe; from then on any generation is a lookup. On recurring Life universes this is what lets GHL skip time as HashLife's doubling steps do; without it Golly is 9.2× faster on one Unit Life Cell and 56× on the sparse universe over $2^{20}$ generations (Table XI (§10)).
* `inspect`: the region grid with each region's engine, the steps spent in each, both prices and the time charged; the step; active area, $A_1$, $A_2$ and the floor chosen; the engines raced with their times; the period once a cycle is found.

Targets (model times, Tables XXVI, XXIX and XXX (§10)):

| Quantity | Target |
|---|---|
| Algorithm 3 (§10) as ported, mixed universe, 16-generation steps, 256×256 regions | 32.6 ms against 35.0 for uniform F16, with 43 % less memory; 1.9× faster on the ROM alone; never leaves F16 on logic |
| Engine per region in hindsight, Hutton32b universes, 16-generation steps, 64×64 regions | 32.1 ms (uniform F16: 65.8; Algorithm 3 (§10): 48.3) |
| The same at 8-generation steps, 32×32 regions | 25.1 ms |
| Engine per region in hindsight, Life universes, 64-generation steps, 256×256 regions | 3.16 ms (uniform F32 at 16-generation steps: 4.40) |
| The price-based controller | on no universe of Tables XXVII and XXVIII (§10) more than 5 % above the uniform floor; within 20 % of the hindsight sums above. Acceptance test, not a measurement; until it passes, the controller ships disabled and every region runs at the floor |

Checks: every policy ends in the same state (property test: random policy switches give the same fingerprint); `reproduce.sh floors engine-choice controller region-size region-size-life region-step region-model` give the model numbers the live counters must approach; the inspector reproduces the key `controller` of `overview`.

### Stage 5: scale and breadth

* Bit-plane grids beyond one 2 GiB binding: a $10^{5} \times 10^{5}$ universe as plain cells is 6.3 GB per buffer and fits a 16 GB card, but the kernel must span several bindings.
* Tables beyond one binding at full rate (`gpu-probe` runs 8 × 1 GiB).
* GPU table rebuild: mark entries reachable from the current grids, rebuild into a fresh table with the insert kernel, re-key the grids; all three are parallel passes. The memo is a cache: dropping it costs a relearning transient, never correctness.
* A circuit for Hutton32: edit the hand-written starting network in the blocks for an excited-STS, confluent or crossing centre, where the two rules differ (74,854 entries), then run the optimiser in `research/bitslice`, which works from any $2^{25}$-byte LUT.
* AVX2 for the host leaf: 6–8× the table on real content (Table XXXII (§10)).

## 5. Cross-cutting engineering

### 5.1 Rules from the measurements

* Keep a whole epoch inside one compute pass. A pass costs 15–30× a dispatch and a read-back 30–700× (Table I (§10)).
* No read-back in the per-wave path. The CPU reads counters without blocking and may act on values several waves old. Debug data obey the same rule (Section 8.1).
* No indirect dispatch: 230–490 µs per wave in wgpu against 50–55 µs at fixed capacity.
* Keep the width: one thread stepping a window alone is 22× slower than chained dispatches where latency matters (Table XV (§10)). Generations per dispatch only through a shared tile.
* One binding holds less than 2 GiB on both backends; shard by the top hash bits.
* A probe costs the same from 128 MiB to 8 GiB, so VRAM is memo capacity: insert while memory lasts. A policy that stops memoizing at high miss rates would never learn a ROM, which misses 96 % for one period and 0 % afterwards.
* Exactness everywhere: keys compared in full, tiles by content, no probabilistic hashing.
* An upload is not GPU work. `queue.write_buffer` runs at the next submit, so writes queued before a timed section are submitted before the clock starts (`Gpu::timed`); timed with the kernels, an upload of 100–240 MB made short runs look up to twice as slow.

### 5.2 Calibration

Every threshold in the first paper (Section 10) comes from one RTX 5060 Ti. The library measures the constants it schedules with at start-up instead of hard-coding them: chained-dispatch time, fixed-capacity wave time, probe rate on a table larger than L2, insert rate, brute-force rate and read-back latency, with short runs of the kernels of `gpu-latency`, `gpu-probe` and `gpu-insert`. The rule's $\rho$, its floor and base tile, $A_1$, $A_2$, the price $q$ of a stepped region, the controller's prices and the racing intervals derive from them. The values of the paper are the defaults when calibration is disabled. The result is kept and exposed (Section 8), so a UI can show which constants a run is scheduled with. This is a proposal; the paper does not evaluate it.

### 5.3 Testing

* Oracles: per-cell stepping (`sim.rs`) for small cases, the host recursion for everything else, recorded Golly fingerprints for long runs, `ca-research overview` for the inspector.
* Exhaustive: rule tables and circuits on every neighbourhood where they can be enumerated ($2^{25}$ for the Hutton rules, $2^{9}$ for Life-like rules), on the CPU and on the GPU; random sampling against the rule tree beyond that.
* Kernels: cell-exact after random states (one step of $16384^{2}$ random cells samples 99.97 % of all $2^{25}$ neighbourhoods) and after full periods of the test patterns.
* Concurrency: the claim protocol under 4× duplication at $1.68 \cdot 10^{7}$ requests per batch, with 0 duplicate IDs.
* Determinism: the same universe and generation count give the same fingerprint under every engine, floor, tile size, step, region size and policy sequence, with every tap on and off.
* Benchmarks: the targets of each stage, on an otherwise idle machine. GPU rates repeat within a few percent; rates of the CPU and of Golly moved by up to 2× between two days of measurement (Appendix A (§10)), so a ratio compares runs of one day.

## 6. Risks

| Risk | Consequence | Mitigation |
|---|---|---|
| The GPU miss path is projected, not measured | Stage 3 may fall short of $\approx 10^{12}$ on non-repeating logic | Stage 2 already delivers the hit path; Stage 3's counters are checked against the host's, so the gap is visible per stage of the pipeline |
| Fixed capacities overflow often | replay cost dominates | capacities from the last epoch's counters with headroom; overflow counted and reported in `Stats` |
| Crossovers not located (shared tile against plain kernel; host against GPU for small batches) | wrong engine on mid-sized universes | racing (Stage 4) instead of fixed thresholds |
| The gains of plain cells per region exist only in the model | priced from the engine's counters, with regions as isolated windows, the choice per region loses to the uniform floor | plain cells stepped as blocks over a region mask (Stage 4); the uniform floor is the default until block stepping is measured |
| Algorithm 3 (§10) enters plain cells on bursts | 49–55 % above the choice in hindsight on Hutton32b, worse than the uniform floor on Life | the price-based controller; its acceptance test (Stage 4); disabled in `Config` until it passes |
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
    pub fn step(&mut self, generations: u64) -> StepReport;            // exactly this many, a duel per call
    pub fn advance(&mut self, generations: u64) -> StepReport;         // a stride: the last duel's engine goes on
    pub fn step_for(&mut self, budget: std::time::Duration) -> StepReport; // as many as fit
    pub fn step_within(&mut self, budget: std::time::Duration, generations: u64) -> StepReport;
    pub fn interrupt(&self) -> Interrupt;                               // ends the step in progress from another thread
    pub fn race_again(&mut self);                                       // the next stride races the engines again, whatever it takes
    pub fn race_soon(&mut self);                                        // ... in the background (a session calls it when the speed changes)
    pub fn set_race_pause(&mut self, pause: std::time::Duration);       // the longest a race held in a stride may hold it up
    pub fn races(&self) -> Races;                                       // held, chased, from the GPU's grid, won by another, not held, longest hold
    pub fn chasing(&self) -> bool;                                      // a race is held in the background
    pub fn generation(&self) -> u64;

    // kept states
    pub fn snapshot(&mut self) -> Snapshot;                             // a root kept through every reclaim
    pub fn restore(&mut self, snapshot: &Snapshot) -> Result<()>;       // the memo stays
    pub fn release(&mut self, snapshot: Snapshot);

    // queries
    pub fn population(&self) -> u64;
    pub fn bounding_box(&self) -> Option<Rect>;
    pub fn read_region(&self, rect: Rect, out: &mut [u8]);              // one state per cell, from whatever holds the state
    pub fn coverage(&mut self, bx0: i64, by0: i64, level: u32, nx: usize, ny: usize, out: &mut [u32]); // live cells per block
    pub fn tile_summary(&self, rect: Rect, level: u32, out: &mut [TileSummary]); // zoomed-out views with colours
    pub fn holder(&self) -> EngineKind;                                 // whose structures hold the state
    pub fn fingerprint(&self) -> Fingerprint;
    pub fn stats(&self) -> Stats;                                       // engines, hit rates, memory, overflows

    // introspection (Section 8)
    pub fn observer(&self) -> Observer;                                 // Clone + Send + Sync; reads while the engine steps
    pub fn set_taps(&mut self, taps: Taps);                             // which maps are kept current; none by default
    pub fn trace_step(&mut self) -> StepTrace;                          // the last step again, recorded wave by wave

    // zero-copy drawing (feature "gpu")
    pub fn gpu_view(&self) -> Option<GpuView>;                          // buffers and layouts, see Section 8.3
    pub fn device_frame(&mut self, rect: Rect, store: &mut FrameStore) -> Option<GpuFrame>; // a view's cells on the front end's device, from any holder
    pub fn attach_gpu(&mut self, gpu: GpuCore);                         // kernels compiled on another thread
    pub fn gpu_error(&self) -> Option<String>;                          // why the GPU's engines stopped (a lost device: where the universe went back to)
}

// a universe on a thread of its own, driven as a front end drives one (ghl::live)
impl Session {
    pub fn new(universe: Universe, config: SessionConfig) -> Self;
    pub fn play(&self); pub fn pause(&self); pub fn step(&self, generations: u64);
    pub fn set_speed(&self, speed: Speed);                              // PerSecond(r), Stride(k), Max
    pub fn edit(&self, cells: Vec<((i64, i64), u8)>); pub fn paste(&self, pattern: Pattern, origin: (i64, i64));
    pub fn rewind(&self); pub fn set_origin(&self);
    pub fn set_view(&self, view: View); pub fn set_overlays(&self, overlays: Vec<Overlay>);
    pub fn frame(&self) -> Arc<Frame>;                                  // the newest; never waits for the engine (Frame::gpu: on the device)
    pub fn set_frame_device(&self, ctx: Option<GpuContext>);            // frames of single cells made on the front end's device (SessionConfig::frame_device)
    pub fn status(&self) -> Status;
    pub fn attach_gpu(&self, ctx: Option<GpuContext>);                  // compiles in the background
    pub fn with<R>(&self, f: impl FnOnce(&mut Universe) -> R) -> R;     // anything else, between two strides
    pub fn close(self) -> Universe;
}
```

* **Stepping and responsiveness.** A front end either hands the universe to a `Session`, whose thread plays, paces, pauses and publishes a frame per refresh, or drives it from a thread of its own with the same pieces: `step` for a few generations, `advance` for a stride, `step_for` for a frame's time, `interrupt` to end any of them from the thread that takes the input. `Universe` is `Send`. What each of these costs, and what keeps a front end from waiting, is in Section 9 ("The library for a front end").
* **Edits.** Keys are tile contents, so editing cells never invalidates the memo: the edited tiles are re-interned and the rest of the universe keeps its IDs. Edits apply between steps.
* **Drawing.** A session given the front end's device (`SessionConfig::frame_device`, the universe's GPU on the same `GpuContext`) makes every frame of single cells there (`Frame::gpu`, `Universe::device_frame`): the buffers, their layout and the generation, which one shader draws whatever holds the state (`ghl::frame_wgsl`, `fn ghl_state(i, j) -> u32`). From the GPU's state the frame is a copy of the engine's grid made on the GPU; from the host's, the host's tiles of 64×64 cells in a tile store keyed by content, with a grid of their slots over the view, so that a tile already on the device is not sent again. The buffers a frame names are not written again while it is held: a front end that submits its draw on the device's queue before it lets the frame go draws that frame's generation, however far the session has played since. With `gpu_view` a fragment shader reads a pixel's tile ID from the ID grid and then the tile store, so drawing costs follow the screen, not the universe. Without a shared device, `read_region` (cells) and `coverage` (live cells per block of a zoomed-out view) read the visible area from whatever holds the state, the quadtree, the tiles of plain cells or the GPU's grid, and carry nothing between them; `TileSummary` adds a per-tile mean colour from the quadtree.
* **Palette.** `Rule::palette()` gives the 32 colours of the archived application; anything else about appearance is the UI's.
* **Reports.** `StepReport` carries the generations run, the cell-updates they stand for, the wall time and its split by engine, so a UI can show cell-updates/s and generations/s per engine without the inspector.
* **A lost device.** A driver reset, a submission past the operating system's timeout or `wgpu::Device::destroy` loses the GPU's device. No call panics then, and the universe's lock is not poisoned: the universe gives the GPU up for good and goes on on the host. Where the GPU held the state, none of it can be read back, so the universe goes back to the last state the host's quadtree held, and to its generation: the state synced or lent to the host last, which the universe keeps like a snapshot while a GPU is attached (it is at least as new as any snapshot taken since the GPU took the state). The step that meets the loss ends there, and `gpu_error()` says what happened and where the universe went back to ("the GPU device was lost; the universe went back from generation 816 to 544, the last state the host held"). Snapshots and `restore` work as before. A session plays on on the host, `Status::gpu` is `Failed` with that text, and `attach_gpu(None)` gives it a new device. The library learns of the loss at its next read-back, or at once from the lost callback of a device it made; a front end that made the device and set its lost callback calls `GpuContext::set_lost` from it. Once the library knows, whatever is asked of the universe first (`generation`, `has_gpu`, `gpu_error`, a read, a step) finds it on the host.

## 8. Introspection: the overview figure, live

The first design's overview figure (Section 10, `research/figures/ghl_overview_first_design.svg`) explains GHL with data that the reference engine computes once, offline (`ca-research overview`, drawn by `tools/ghl_diagram.py`). A UI must be able to draw each of its panels from a universe that is running, at the user's viewport and at the current generation. The library therefore exposes the structures the engine already keeps, not a second computation of them.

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
| Strip: the algorithm at a glance | which engine ran each step of Algorithm 1 (§10), on the GPU or the host | `Sample::regime`, `Sample::engines` | counters | 0 | — |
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
| 4. A miss | per universe: how deep the recursion may go | `Sample::depth`: active cells, $A_1$, $A_2$, the floor, the dispatch time, the engines raced with their times | counters | 4 | model: Table XXXI (§10) |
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
| Stage 2 | one node table for all levels (the level in the key, an ID its slot), a tile table and store; every insert, the host's included, through the claim protocol; the sweep over active blocks of 16×16 tiles; bursts from a snapshot with the host learning the misses; the sweep tile from equation (5) (§10), changed through the host; reclaiming | `tests/gpu.rs`: the memo engine with host learning on Hutton32b and Life, sparse universes |
| Stage 3 | the miss path inside the burst's compute pass: collect, claim and commit, the level-synchronous recursion with tag-deduplicated waves, the floor's atlas stepped by a shared-tile kernel in one dispatch, interning by content, publish and re-probe; fixed capacities with early exit, an overflow flag after which every stage stops, and replay with the miss path laid out again for twice the capacity; a table that fills within a burst rebuilt larger and the burst run again; probes bounded at 256 slots | `tests/gpu.rs`: the same universes with the GPU's miss path, checked not to fall back to the host; tables and waves started small enough to overflow while the grid is uploaded and within bursts, on both paths |
| Stage 4 | the regime from the active area with $A_1$ and $A_2$ from equation (6) (§10) (the work of plain cells scaled to the rule's calibrated $R_B$), racing with exponential back-off, the universe-wide floor; Algorithm 3 (§10), and the price-based controller, a rent rule on the floor's price against plain cells', which passes at the roadmap's three configurations and ships disabled (see below); plain cells stepped as one block over the mask of plain-cells regions, whose results the recursion takes at the region level; the step rule; cycle detection on the host's root and on the GPU's ID grid | `tests/stage0.rs` (controllers, blocks, cycles), `tests/gpu.rs` (racing, GPU cycles), `tests/api.rs` (observer, trace against counters, rule files), `tests/controller.rs` (the controller in model times: the acceptance test at the roadmap's three configurations passes; the floor criterion at every configuration of Tables XXVII and XXVIII (§10) fails on one universe; a report at the step rule's other steps) |
| Stage 5 | node tables in up to eight shards and dense grids in up to four, each kernel spanning them through accessors; the table rebuilt larger past 45 % load; the Hutton32 circuit (597 gates, compiled by `ruletable2netlist` and checked on all $2^{25}$ neighbourhoods); the host's brute force four words at a time with AVX2 | `tests/gpu.rs` (shards forced small), `cpu::leaf` tests (AVX2 against scalar and per-cell stepping) |
| Sections 7 and 8 | the interface of Section 7; `Observer`, `Sample` and its history, maps answered at once on a universe that is not stepping and at the next epoch boundary otherwise, `StepTrace` | `examples/overview.rs`: all ten keys of `overview.json` equal the harness's (`tests/fixtures/compare_overview.py`) |

Where the build differs from the text above, and why:

* **Workspace.** `ghl` sits next to `ca-rule` (neighbourhoods, Golly tables, netlists) and `ruletable2netlist`; `research/` stays outside with `archive/`. Cargo builds a workspace into one target directory, and the harness's scripts (`reproduce.sh`, `tools/*.py`) call `research/target/release/ca-research`, so joining the workspace would move the binary they run; `archive/` is a separate application on wgpu 0.14. The two crates exist because the rule compiler needed neighbourhoods, tables and netlists without wgpu: one bottom crate gives both it and `ghl` a single definition of each.
* **IDs.** On the GPU a node's ID is its slot, because the claim protocol creates IDs inside one dispatch, with no counter shared between threads. The host keeps the harness's IDs, one sequence per level in interning order, because they make the overview JSON equal to the harness's ID for ID, the acceptance test of Section 8.4. The two are translated through the tables' contents, which Section 8.4 prescribes for comparing VRAM maps with the host's anyway.
* **Plain cells as blocks on the host only.** Pricing a region needs its requests and misses at every level below it. The GPU's miss path deduplicates windows over the whole universe and keeps no position below the sweep level, so its counters cannot be charged to regions; the host's position-aware recursion (`result_at`) can, so the policy, its prices and the block stepping run there, and the GPU memo engine runs the uniform floor. The GPU follows once the miss path counts per region.
* **The price-based controller is a rent rule, without the credit.** The rule of Stage 4 as written (both prices summed since the region's content last changed at the region level, plain cells entered once their sum had stayed 15 % below the floor's over eight steps, the floor credited with what other regions saved by hitting its results) failed its acceptance test: 1.59 and 1.43 times the choice in hindsight on Hutton32b, 1.30 times on Life, and 1.22–1.38 times the floor on the Unit Life Cell, catacryst and gotts-dots. In plain cells only their own price can be observed, so the floor's sum stopped at its last value and the region left as soon as its own sum caught up with it; on the mixed universe the regions changed mode 2,072 times. Every region's two prices per step in the floor runs (`GHL_CONTROLLER_TRACES=1`) show what separates the cases at the roadmap's configurations: content that does not recur, the ROM's data or a soup, costs the floor four and a half to six times plain cells for as long as it lasts, while a floor that learns, as in Life's first steps or on the counter's bursts, costs two to three times for a few steps and less than plain cells afterwards. The rule built adds, at every step with a region-level miss in which the region has content, the floor's price minus three times that of plain cells to an excess bounded below; the region enters plain cells when the excess exceeds two plain-cells steps of a nominal region, and returns to the floor, its excess cleared, at the first step without a region-level miss. Steps without content count for nothing because a region at a growing pattern's front misses at the region level through its neighbours' cells while plain cells would cost it one insert: counted, those steps carried catacryst's front regions into plain cells just as content arrived. With it the controller costs 35.7 ms on the Hutton32b universes at 16-generation steps and 64×64 regions (the choice in hindsight: 31.9 as the floor run prices it, 32.1 as run; Algorithm 3 (§10): 48.3; uniform F16: 65.8), 28.5 ms at 8-generation steps and 32×32 regions (23.9; 25.1), and 3.26 ms on Life at 64-generation steps and 256×256 regions (3.19; 3.16), with no universe more than 0.1 % above the uniform floor. Its two constants were chosen by simulating the rule on those traces (`tests/fixtures/controller_sim.py`), so the test's universes do not test them independently; in that simulation the pairs around them pass as well (a premium of 2.5 with a threshold of 2 to 4, 3 with 1 to 3, 3.5 with 1 or 2). The credit changed nothing once the premium was in place (1.097 times the choice in hindsight on Hutton32b at 16-generation steps without it, 1.108 with it; 1.021 on Life either way), so it is not paid for: it costs a hash-map update per window.
* **The controller ships disabled.** It passes at the roadmap's three configurations but not at every configuration of Tables XXVII and XXVIII (§10), whose universes the criterion names (`price_based_controller_tables_xxvii_xxviii`): at 16-generation steps with regions of 64×64 to 1024×1024 the sums stay within 1.17 times the choice in hindsight on both rules (Hutton32b 35.7–52.7 ms against 48.3–131.0 for Algorithm 3 (§10); Life 3.57–4.43 ms against 4.40–4.43 at the uniform floor and 4.41–7.23 for Algorithm 3 (§10)), and every universe stays within 1.004 times the floor except the Unit Life Cell, at 1.11 times with 64×64 regions and 1.34 times with 128×128. At the step rule's other steps (`price_based_controller_step_rule_scales`) it costs 1.41 times the floor on the Unit Life Cell at 32-generation steps and 1.35 and 1.42 times on the mixed universe and the ROM at 64-generation steps with 256×256 regions, where the choice in hindsight is within 1 % of the floor. The failures share one shape. A region of the Unit Life Cell at 16-generation steps is new for 240 generations, one period, missing at every level and costing the floor up to 4.6 times plain cells, the price of a soup at that step; then its content recurs for the rest of the run, some 11,000 generations, over which the floor's learning pays. A 256×256 region of the ROM at 64-generation steps is new for 256 generations and then recurs to the end of the run. While the controller has to choose, both price exactly as content that never recurs, which the roadmap's configurations need it to put in plain cells (the soup at 64-generation steps, the ROM at 8 and 16): content that is new at every level costs the floor a fixed multiple of plain cells for a given step and region, 4.64 times for Hutton32b at 8-generation steps, 5.52 at 16 and 4.61 for Life at 16, and the Unit Life Cell's costliest region sits at it. A region in plain cells learns nothing below itself, so leaving them once the content recurs pays a period of learning again, which only regions that stay active for several periods repay. Telling those apart needs a sign of recurrence that plain cells can see, such as how many of a stepped region's nodes interning finds already present, and an estimate of how long a region stays active; neither is built. Waiting out a universe's first generations, when every pattern is new to the memo, does not separate them either: the ROM's regions are new from the first generation as well, and in simulation on the floor runs' traces no plain cells before generation 128 costs Hutton32b 1.65 times the choice in hindsight at 16-generation steps and 1.92 times at 8, where the Unit Life Cell needs 192 to 256 generations. Until a controller passes, `Config::controller` stays at the uniform floor, as the roadmap prescribes, and `Controller::Priced` enables this one. Two more reasons hold in this build whichever controller passes: a controller runs in host epochs and holds them to the step rule's steps, at most eight base tiles' sides, where the host recursion alone lengthens its step without bound, which long HashLife runs depend on; and it prices plain cells at the GPU's rate, the region model's and its tests', while this build steps them on the host at about a three-hundredth of it for the circuits (`Rates::paper`).
* **Table rebuild and sweep-tile changes through the host.** Both read the state back, replace the tables or the tile level, and upload again, through the batch claim per level that every upload already uses, so they are exact by construction. Both are rare: a rebuild doubles the table, and a change of sweep tile follows eight sweeps of evidence. A table is rebuilt past 45 % load, before a burst like the last one would take it past 90 %, and when one fills within a burst, which is then run again from the grid as it was before it. The parallel GPU passes (mark from the grids, reinsert, re-key) are not built, so a rebuild loses what the GPU learned: on the ROM each costs about 3 s of uploading and relearning.
* **Host learning writes the end state.** After a missed burst the host's positional sweep has computed every window of it, so its end state is known; the ID grid is written once instead of replaying the burst on the GPU, with the same result by exactness. The new entries are uploaded all the same, so the next burst hits.
* **Re-probe by a second sweep.** The GPU publishes results and then sweeps the active blocks again, instead of re-probing only the missed positions. A sweep is one dispatch either way; the second costs one more probe per active window in a sweep that missed, and needs no kernel of its own. Re-probing from the miss list is the cheaper alternative, not built.
* **Capacities.** Every wave starts at 4,096 windows per level and doubles after an overflow, the miss path's arena and atlas laid out again for the new capacity, then replays; capacities never shrink. The atlas is 1,024 cells across and grows downwards, until one dispatch would no longer cover its rows; from there it is laid out wider (`atlas_layout` in `miss.rs`). No dispatch of the library is larger than the device takes in a dimension (`GpuContext::max_groups`, 65,535 workgroups on a device as they come): kernels indexed along one axis are dispatched folded into rows (`GpuContext::grid64`), and a dense grid or a grid of tile IDs that one dispatch cannot cover is refused, so that another engine runs the universe. A universe of 30,720 cells a side reached this at waves of $2^{19}$ windows of 32 cells, an atlas 65,536 workgroups tall, which wgpu refused with a panic; `dispatches_keep_to_the_devices_limit` in `tests/gpu.rs` holds it on a device made to take 256. Sizing the capacities from the last burst's counters, as the roadmap has it, is not built: it would save dispatch width after quiet bursts and cost replays on learning bursts.
* **Traces and taps on the GPU.** `trace_step` gives the last burst's counters per level without the atlas's cells: the atlas buffer is overwritten by the next floor wave inside the same compute pass, and a copy cannot be recorded inside a pass, so keeping a wave's atlas needs a buffer per wave. On the host every wave and atlas is recorded at no cost. Taps are accepted but change nothing: maps are answered on request, at once when the universe is not stepping and at the next epoch boundary otherwise, so none has to be kept current between requests; a UI on the shared device reads them in place through `gpu_view`.
* **Cycles on the GPU.** Exact detection needs the earlier grid itself, not only its hash, so grids are kept on the host, which bounds them at $2^{16}$ tiles. A period with displacement shows on the GPU as a shifted grid, which a grid compared in place cannot see; the host's root is a node, free of position, which is why the host also catches displaced periods (gliders, spaceships).
* **The Hutton32 circuit was compiled from the table.** `ruletable2netlist` compiles and optimises any `@TABLE` rule instead of a hand-edited start; it works for every table rule, not only Hutton32, and its 597-gate result is checked on all $2^{25}$ neighbourhoods here and by the compiler.
* **Depth thresholds per rule.** $A_1$ and $A_2$ come from equation (6) (§10) with the plain cells' work per region scaled to the rule's $R_B$ and the memo engines' work kept at the counter's, because the latter is dominated by probes, whose rate does not depend on the rule.
* **The overview example writes `research/out/overview_ghl.json`.** `research/out/overview.json` is the harness's output and the oracle it is compared with; writing over it would compare the file with itself. `--out` writes elsewhere.
* **`Observer::tile` returns `Pending<Option<Tile>>`.** An observer can name any ID, and a `Pending<Tile>` for one that does not exist would never resolve.
* **AVX2 covers the adder tree and the two Hutton circuits.** These are the networks the first paper measured; other networks are interpreted gate by gate, where the interpretation, not the lane width, bounds the rate.
* **Calibration's $R_P$** is measured with the claim kernel finding keys already committed, the same probe loop as the sweep's with one compare-exchange path untaken, rather than with a separate read-only kernel.

**Throughput, measured on 2026-11-29** (`benches/stages.rs` and `tests/golly.rs`; logs in `research/logs/2026-11-29/ghl-stage*.txt`; RTX 5060 Ti on wgpu's default backend, i5-6600K, a torrent client running in the background). Every timed run ended in the host recursion's state, or in Golly's, except the last two rows of Stage 1, which are not checked.

| Stage | Workload | Target | Measured | Against the target |
|---|---|---|---|---|
| 0 | The 22 runs of Table XXII (§10), one thread, Golly timed the same day by the table's method | 0.26–0.97× Golly | 0.23–1.03× Golly | met overall (median 0.98 of the reference engine's ratio); lower on the ruler (0.29 against 0.55), squares (0.35/0.44) and the replicator (0.23/0.26); not closer to Golly on the idle displays (serial display 0.34/0.33) |
| 1 | Hutton32b, 8192 × 8192, plain kernel | $3.0 \cdot 10^{11}$ | $2.5 \cdot 10^{11}$ | 0.84× |
| 1 | Life soup, 8192 × 8192, plain kernel | $1.42 \cdot 10^{12}$ | $1.53 \cdot 10^{12}$ | 1.08× |
| 1 | ROM, $9.5 \cdot 10^{6}$ cells, plain kernel | $3.9 \cdot 10^{11}$ (40,859 gens/s) | $2.9 \cdot 10^{11}$ (30,838 gens/s) | 0.75× |
| 1 | Life, 2048 × 2048 soup, 4096 generations | 50,018 gens/s | 46,202 gens/s | 0.92× |
| 1 | Counter, `chaotic`, `squares`: shared tile | 804,105, 892,832 and 571,123 gens/s | 15,705, 15,981 and 30,361 gens/s | 51×, 56× and 19× short |
| 1 | Life, $256^{2}$ soup, shared tile | 2,092,859 gens/s | 2,002 gens/s | not comparable: on the unbounded plane the soup's gliders grow the grid the kernel steps |
| 2, 3 | ROM (PPMd), memo engine | $1.6 \cdot 10^{13}$ at 32×32 tiles, the hit path of a learned table | first run: none. After the fixes below: 641 gens/s with host learning, 325 with the GPU's miss path, both exact | another workload: one copy from its start, learning and table rebuilds included |
| 2, 3 | Unit Life Cell; `chaotic` | $3.6 \cdot 10^{14}$ for 32×32 phase-shifted copies; $1.8 \cdot 10^{12}$ projected for the miss path | host learning 80,601 and 20,159 gens/s; GPU miss path 2,542 and 4,927 gens/s | other workloads: one copy, learning included; the GPU's miss path is 4 to 32 times slower than the host's learning here |
| 4 | Counter, Algorithm 1 (§10) | the fastest of the three engines | 74,212 gens/s, against 114,596 for the host recursion alone | racing keeps re-timing the slow shared tile |
| 4 | Counter, host recursion with each controller | — | uniform floor 114,596 gens/s; price-based 55,373; Algorithm 3 (§10) 6,814; plain cells 5,631 | the controllers hold the step to the step rule's and step plain cells on the host |

What the misses come from, as far as the code shows:

* **The shared tile.** `DenseGrid` is uploaded with a margin of at least 256 cells on every side and every generation steps the whole grid: for the counter's 191 × 197 cells that is 13 times the cells counted. The kernel's tile, 4 words by 8 rows for 16 generations, loads 6 by 40 words, so most of a workgroup's work is halo. An epoch takes about 4 ms, so the epoch never grows past 64 generations and its census read-back is paid every 64. Margins sized to the epoch, a grid cut to the active rectangle and taller tiles with several words per invocation are what the target needs.
* **The memo engine's overflows (fixed).** The tables grew only at the start of a burst past 45 % load, and one burst of new ROM content inserted more than the remaining half: `Memo::insert_tiles` refused past 90 %, which stopped the GPU engine, and on the GPU's miss path a claim that found no slot handed its sentinel to the stages after it, which built entries from it, so that a later read-back followed a "tile" past the store and wgpu panicked; with tables started small the same path ended silently in a wrong universe. Two more faults sat behind it: no stage read the overflow flag, so after any overflow the stages that followed consumed lists cut short and published results built from missing ones, which the replay kept; and the replay doubled the capacities without laying out the arena and atlas again, so the kernels, compiled without bounds checks, wrote past their regions. A claim into a full table also probed every slot, which on the ROM ran one submission past Windows' two-second GPU timeout and lost the device. Now every stage that consumes a list stops after an overflow (claims are still committed), a full table makes the burst return to the host, where the tables are rebuilt larger and the burst runs again from its snapshot, the miss path is laid out again for twice the capacity, probes are bounded at 256 slots, a burst that runs past 0.4 s halves the next one, and `Stats::gpu_error` reports the error after which the GPU stopped. `memo_overflows_are_recovered` starts tables and waves small enough to overflow on both paths.
* **The memo engine's targets** are rates of the hit path once a table has learned its universe, and the Unit Life Cell's is one of 32×32 phase-shifted copies; `benches/stages.rs` runs one copy of each pattern from its start, learning included. It needs a warm-up that learns the universe before the timed run, and the copies.

**Edge cases, measured on 2026-11-29** (`benches/stages.rs -- edge` and `-- codon`, Golly by Table XXII (§10)'s method with `tests/fixtures/golly_edge.py`; logs `research/logs/2026-11-29/ghl-edge-*.txt`). Every final state equals Golly's.

*B0 rules on soups.* ghl runs them as Golly does: with S8, the complementary rule stored inverted; without it, two rules alternated with odd generations stored inverted, so that no engine steps a background that flashes. Golly's HashLife refuses the second kind ("B0-not-Smax rules are not allowed in HashLife"), so its times for them are QuickLife's.

| Rule, soup, generations | Golly | ghl host recursion | GPU plain kernel | GPU shared tile | Memo engine, host learning / GPU miss path | Algorithm 1 (§10) |
|---|---|---|---|---|---|---|
| B0/S8, 256², 1024 | 6.91 s (HashLife) | 2.27 s | 0.0083 s | 0.0147 s | 5.62 / 58.5 s | 12.2 s |
| B03/S23, 512², 4096 | 2.46 s (QuickLife) | 13.7 s | 0.134 s | 0.103 s | 38.9 / 195.9 s | 219.8 s; the memo engine filled its tables at their largest size and the GPU stopped |
| B0123478/S01234678, 512², 4096 | 1.04 s (HashLife) | 0.68 s | 0.105 s | 0.137 s | 1.16 / 4.89 s | 1.89 s |
| B0/S, 512², 4096 | 0.0007 s (QuickLife) | 0.026 s | 0.141 s | 0.080 s | 0.065 / 0.50 s | 0.31 s |
| B0125/S0135, 512², 1024 | 0.053 s (QuickLife) | 0.37 s | 0.035 s | 0.042 s | 0.77 / 1.59 s | 0.55 s |

On soups that stay new the dense kernels are what pays, 18 to 830 times Golly's speed; the memo engines learn nothing there, and Algorithm 1 (§10) kept choosing one of them, which on B03/S23 ended with the GPU stopped rather than with the plain kernel.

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

The comparison is per case (pattern, rule, generations). Golly 5.1's `bgolly` runs every algorithm that accepts the rule (HashLife and QuickLife for Life-like rules, its built-in JvN algorithm for Hutton32 and Nobili32, RuleLoader for rule files) at two steps, $2^{10}$ and the largest power of two that divides the run, timed by Table XXII (§10)'s method (no output, the load-only time subtracted, the median of runs adding up to a second; a time under 30 ms is the difference of two process times of about 15 ms and is measured again as the median of 30 runs minus the median of 30 loads, taken in turns). Its fastest configuration is the baseline. GHL runs with `Config::default()`, timed around `Universe::step` alone, from a universe made for the run. Final states are compared by fingerprint. Golly runs on one core; GHL's recursion does too, its tiles use the machine's four, and a duel (below) uses two engines at once.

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

*The oracle* (`tests/fixtures/rule_oracle.py`). Every rule file is run from two random soups of its states for 40 generations in Golly's RuleLoader and in GHL (`examples/run.rs --config cpu`), and the final states are compared by fingerprint; a `@TABLE` rule is also compiled by `ruletable2netlist --raw`, whose own `--golly` check runs the netlist, and with it the parser of `ca-rule`, against Golly. The files: one per point of the specification (the two examples of TheFormat, WireWorld with all its sections, bound variables, outputs of every kind, variables inside variables, comments and whitespace, the first match among general cases and exceptions, all 21 pairs of neighbourhood and symmetry that Golly supports, the comma-free form with ten states, a `.tree` file and a `@TREE` section, the first of a `@TREE` and a `@TABLE` section, the first of two `@TABLE` sections, unknown sections, `@` lines in the description, a 40-state table that GHL holds as a rule tree), 150 random tables over every pair of neighbourhood and symmetry with variables, bound variables, copied outputs and the comma-free form, Golly's 62 rule files and the four in research/rules. `bgolly` reads `.rule` files only; a bare `.table` or `.tree` is wrapped in one for it.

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

**Every rule table compiled, proven and optimised** (2026-11-30 to 2026-12-01; the batch kit in [`research/batch/`](research/batch/README.md), the results in [`research/logs/2026-12-01/circuits/`](research/logs/2026-12-01/circuits/)).

*A first round, and what it showed.* The 45 rule tables at hand (the four of von Neumann's family, the 33 tables among Golly 5.1's rule files and 8 more from a Golly 3.2 installation) were compiled and optimised on a separate Linux machine, in parallel slices of ten minutes from different seeds, up to an hour or so per table (`research/batch/run_circuits.py`; static binaries from `research/batch/build_linux.sh`, packed with the tables by `research/tools/make_circuit_bundle.py`). The compiler then checked a network on every neighbourhood only where at most $2^{30}$ exist, and the optimiser, which works on sampled neighbourhoods, only optimised such networks. Three of them ended as built: for Perrier, Tempesti and MarBlocks-7-rep every optimised network was right on the sample and wrong elsewhere, and three restarts from the network as built changed nothing. The twelve tables above $2^{30}$ were not optimised at all.

*Proofs by decision diagrams* ([`bdd.rs`](ruletable2netlist/src/bdd.rs)). The table and a network become reduced ordered binary decision diagrams over the cells' bits with complemented edges, so that two functions are equal exactly when their diagrams are one node. The table's diagrams (one per bit of the next state: its expanded transitions chained in reverse, the first match winning, the centre's state as the default) are built once, with the centre's cell on top of the order or, failing that, at the bottom, in a store of at most $2^{24}$ nodes (`--bdd-nodes`); codes that are no state are free. A proof builds the network's live gates over the same variables, compares, and where the two differ draws distinct neighbourhoods uniformly from all on which they do (up to 256 for the optimiser); then it truncates the store back to the table's diagrams. A proof takes milliseconds (WWEJ3's 4,210 gates against its 465 transitions over $2.0 \cdot 10^{11}$ neighbourhoods: 2.8 s for the whole `--check`, start-up included). The optimiser ([`resub.rs`](ruletable2netlist/src/resub.rs)) now proves its network within each sweep, at the points where it verified a batch of replacements on the sample, at most a quarter of its time and always at a sweep's end; a failed proof adds its neighbourhoods to the sample and undoes the batch back to the last proven network, and only proven networks are kept as the best so far. Every network is optimised, whatever its size; one with at most $2^{30}$ neighbourhoods is still enumerated at the end, and a disagreement after a proof is reported as an error in the code. Before the second round, all 45 networks of the first were proven, and 125 netlists mutated at random agreed with enumeration on every verdict.

*A second round* started each table from the smallest network known (the first round's; for Perrier, Tempesti, MarBlocks-7-rep and Worm-1040512 that of a run of the new compiler on this machine; or GHL's embedded one), with the new compiler, for 28.0 hours of optimiser time over 42 tables (33.5 over 32 in the first round). Every result was proven again on this machine by `ruletable2netlist RULE --check NETLIST` (Windows build of the same source; [`proofs.txt`](research/logs/2026-12-01/circuits/proofs.txt)). Built is the network compiled from the table before optimisation; the netlists are in [`netlists/`](research/logs/2026-12-01/circuits/netlists/):

| Rule | States | Neighbourhood | Neighbourhoods | Transitions | Built: gates, depth | Gates | AND, OR, XOR, NOT | Depth | Of built | Found in |
|---|---|---|---|---|---|---|---|---|---|---|
| Banks-I | 2 | vonNeumann | 32 | 3 | 16, 6 | **8** | 2, 3, 3, 0 | 4 | 50 % | round 1 |
| Banks-II | 3 | vonNeumann | 243 | 17 | 81, 12 | **43** | 13, 13, 14, 3 | 17 | 53 % | round 2 |
| Banks-III | 2 | Moore | 512 | 32 | 173, 17 | **92** | 39, 23, 19, 11 | 35 | 53 % | round 1 |
| Banks-IV | 4 | vonNeumann | 1,024 | 56 | 218, 17 | **121** | 43, 29, 37, 12 | 37 | 56 % | round 1 |
| Blocks_and_Walls | 21 | Moore | $7.9 \cdot 10^{11}$ | 31 | 598, 28 | **333** | 143, 77, 73, 40 | 51 | 56 % | round 2 |
| Byl-Loop | 6 | vonNeumann | 7,776 | 144 | 487, 21 | **318** | 155, 70, 72, 21 | 57 | 65 % | round 2 |
| Chou-Reggia-1 | 8 | vonNeumann | 32,768 | 174 | 761, 26 | **484** | 238, 103, 104, 39 | 82 | 64 % | round 2 |
| Chou-Reggia-2 | 8 | vonNeumann | 32,768 | 65 | 331, 19 | **244** | 124, 58, 44, 18 | 42 | 74 % | round 2 |
| Circle | 17 | Moore | $1.2 \cdot 10^{11}$ | 55 | 688, 25 | **394** | 184, 119, 51, 40 | 62 | 57 % | round 2 |
| Codd | 8 | vonNeumann | 32,768 | 286 | 1352, 45 | **540** | 263, 124, 109, 44 | 80 | 40 % | round 2 |
| Codd2 | 8 | vonNeumann | 32,768 | 289 | 1351, 47 | **548** | 264, 125, 104, 55 | 122 | 41 % | round 2 |
| CompParticles | 9 | Moore | $3.9 \cdot 10^{8}$ | 10 | 226, 22 | **130** | 60, 31, 25, 14 | 19 | 58 % | round 1 |
| Devore | 8 | vonNeumann | 32,768 | 461 | 1529, 43 | **1075** | 578, 260, 197, 40 | 97 | 70 % | round 2 |
| Display256 | 256 | Moore | $4.7 \cdot 10^{21}$ | 0 | 0, 0 | **0** | 0, 0, 0, 0 | 0 |  | as built |
| Evoloop | 9 | vonNeumann | 59,049 | 132 | 2069, 36 | **641** | 299, 172, 86, 84 | 137 | 31 % | round 1 |
| Evoloop-finite | 10 | vonNeumann | 100,000 | 132 | 2337, 88 | **674** | 303, 185, 101, 85 | 136 | 29 % | round 2 |
| HPP | 34 | vonNeumann | $4.5 \cdot 10^{7}$ | 32 | 78, 12 | **27** | 11, 2, 12, 2 | 14 | 35 % | round 1 |
| Hutton32 | 32 | vonNeumann | $3.4 \cdot 10^{7}$ | 296 | 1038, 32 | **342** | 154, 80, 69, 39 | 80 | 33 % | round 1 |
| Hutton32b | 32 | vonNeumann | $3.4 \cdot 10^{7}$ | 315 | 955, 31 | **317** | 133, 91, 60, 33 | 55 | 33 % | round 2 |
| JvN29 | 29 | vonNeumann | $2.1 \cdot 10^{7}$ | 102 | 292, 20 | **128** | 52, 35, 25, 16 | 38 | 44 % | round 1 |
| Langtons-Loops | 8 | vonNeumann | 32,768 | 219 | 979, 34 | **758** | 415, 176, 134, 33 | 109 | 77 % | round 2 |
| LifeHistory | 7 | Moore | $4.0 \cdot 10^{7}$ | 30 | 191, 23 | **55** | 18, 14, 20, 3 | 17 | 29 % | round 1 |
| MRM | 4 | Moore | 262,144 | 63 | 226, 19 | **130** | 49, 32, 30, 19 | 27 | 58 % | round 1 |
| MarBlocks-3-rep | 3 | Moore | 19,683 | 14 | 137, 15 | **102** | 50, 18, 23, 11 | 18 | 74 % | round 1 |
| MarBlocks-5-rep | 5 | Moore | $2.0 \cdot 10^{6}$ | 44 | 402, 29 | **232** | 105, 51, 63, 13 | 29 | 58 % | round 1 |
| MarBlocks-7-rep | 7 | Moore | $4.0 \cdot 10^{7}$ | 96 | 755, 42 | **448** | 229, 102, 93, 24 | 36 | 59 % | round 2 |
| MarBlocks3-OT-2x2-minimal | 3 | Moore | 19,683 | 14 | 316, 18 | **172** | 71, 31, 62, 8 | 24 | 54 % | round 2 |
| MarBlocks5-OT-2x2-minimal | 5 | Moore | $2.0 \cdot 10^{6}$ | 64 | 5375, 119 | **5184** | 2948, 1547, 8, 681 | 121 | 96 % | round 2 |
| MarBlocks7-OT-2x2-minimal | 7 | Moore | $4.0 \cdot 10^{7}$ | 64 | | | | | | none: more than 65,536 transitions after expanding `permute` |
| Nobili32 | 32 | vonNeumann | $3.4 \cdot 10^{7}$ | 158 | 623, 26 | **176** | 72, 55, 26, 23 | 54 | 28 % | round 1 |
| Particles | 10 | Moore | $1.0 \cdot 10^{9}$ | 19 | 353, 22 | **205** | 102, 52, 28, 23 | 35 | 58 % | round 2 |
| Perrier | 64 | vonNeumann | $1.1 \cdot 10^{9}$ | 637 | 2273, 50 | **1895** | 1205, 358, 233, 99 | 71 | 83 % | round 2 |
| SDSR-Loop | 9 | vonNeumann | 59,049 | 142 | 2337, 39 | **757** | 361, 189, 97, 110 | 162 | 32 % | round 2 |
| SimpleParticles | 6 | Moore | $1.0 \cdot 10^{7}$ | 4 | 79, 16 | **62** | 26, 19, 6, 11 | 17 | 78 % | round 1 |
| Tempesti | 10 | Moore | $1.0 \cdot 10^{9}$ | 1026 | 3869, 61 | **3287** | 2135, 861, 22, 269 | 137 | 85 % | round 2 |
| WWEJ3 | 18 | Moore | $2.0 \cdot 10^{11}$ | 465 | 5125, 76 | **4210** | 2444, 1138, 22, 606 | 193 | 82 % | round 2 |
| WireWorld | 4 | Moore | 262,144 | 6 | 85, 17 | **41** | 12, 8, 13, 8 | 14 | 48 % | round 1 |
| WireWorldMarked | 22 | Moore | $1.2 \cdot 10^{12}$ | 42 | 331, 26 | **110** | 29, 20, 56, 5 | 21 | 33 % | round 2 |
| Worm-1040512 | 17 | Moore | $1.2 \cdot 10^{11}$ | 85 | 451, 40 | **272** | 120, 77, 53, 22 | 50 | 60 % | round 2 |
| Worm-1042015 | 17 | Moore | $1.2 \cdot 10^{11}$ | 85 | 451, 40 | **259** | 122, 63, 53, 21 | 52 | 57 % | round 2 |
| Worm-1042020 | 17 | Moore | $1.2 \cdot 10^{11}$ | 85 | 438, 30 | **263** | 123, 56, 59, 25 | 60 | 60 % | round 2 |
| Worm-1252121 | 17 | Moore | $1.2 \cdot 10^{11}$ | 85 | 450, 40 | **265** | 123, 68, 51, 23 | 62 | 59 % | round 2 |
| Worm-1525115 | 17 | Moore | $1.2 \cdot 10^{11}$ | 85 | 451, 40 | **245** | 114, 61, 49, 21 | 48 | 54 % | round 2 |
| Worm-complement | 17 | Moore | $1.2 \cdot 10^{11}$ | 2 | 53, 10 | **41** | 24, 8, 3, 6 | 30 | 77 % | round 2 |
| Worm-shared | 17 | Moore | $1.2 \cdot 10^{11}$ | 0 | 0, 0 | **0** | 0, 0, 0, 0 | 0 |  | as built |

Over the 42 networks with gates, the median is 57 % of the network as built (quartiles 40 % and 67 %), and 40,330 gates in all became 25,628; the twelve tables above $2^{30}$ shrank as much as the rest (median 58 %). The second round improved 27 tables: by 18 to 67 % the nine it optimised for the first time, all above $2^{30}$ neighbourhoods, and by 0.1 to 30 % the 18 that started from an optimised network (MarBlocks-7-rep 640 to 448, Perrier 2,014 to 1,895, Tempesti 3,504 to 3,287); 15 kept the network they started from. MarBlocks5-OT spends about 1,700 s building its 35,621 transitions after `permute` and its optimiser removes 4 % of the gates; MarBlocks7-OT stops at the limit of 65,536 transitions. For the four embedded rules the batch held smaller networks than GHL embedded: 342 gates for Hutton32 (then 344), 317 for Hutton32b (318), 128 for JvN29 (129) and 176 for Nobili32 (186); they were embedded on 2026-12-01 (below).

*What depth costs* (logs [`depth-series.txt`](research/logs/2026-11-30/depth-series.txt) and [`depth-report.txt`](research/logs/2026-11-30/depth-report.txt); tools `research/tools/depth_synth.py`, `depth_variants.py`, `depth_series.sh`, `depth_report.py`, crate `research/bitslice/depthbench`). Optimisation trades depth for gates: the median depth of the 42 rose from 27 to 51, Hutton32's to 80 and WWEJ3's to 193. Three kinds of networks were timed. Synthetic networks of 320 to 384 gates with the interface of a 32-state von Neumann rule and depths from 12 to 171, built in layers of random gates; Hutton32's 342 gates regrouped, gate for gate, to depths 74 (smallest), 82 (largest) and 79; and pairs of built and optimised networks of twelve rules (the optimised ones from the first round or the reruns), Hutton32b's hand-made 367 gates of depth 25 beside them. On one CPU core (`depthbench`, every network compiled to straight-line code, 256 independent evaluations in the L2 cache, best of seven runs of 0.2 s), time per gate fell with depth on the synthetic networks (least-squares slopes of $-0.07$ ps per unit of depth on 53 ps per gate in 64-bit words, $-0.65$ on 164 in AVX2 registers), and Hutton32's regroupings to depths 74 and 82 ran within 0.8 % of each other, all four of its forms within 4 %. A chain of dependent evaluations, which exposes the critical path, cost 1.6 to 3.7 times as much as independent ones in 64-bit words, and 0.8 to 2.3 times in AVX2 registers (0.8 to 1.1 for networks of about 500 gates or more); the latency per gate of the synthetic networks did not grow with depth either (slopes of $-0.23$ and $-0.24$ ps per unit of depth). On the GPU the plain bit-plane kernel (`gpu-bitslice`, grids of $16384^2$, $1024^2$ and $64^2$) ran every network of up to about 400 gates at one rate per grid ($2.96$ to $2.99 \cdot 10^{11}$ cell-updates/s on $16384^2$; on $1024^2$ in two bands, 1.43 to 1.47 and 1.75 to $2.02 \cdot 10^{11}$, which track no property of the networks), and the shared-tile kernel, bound by the gates, showed negative slopes again (with $k = 4$ on $4096^2$ and $k = 16$ on $512^2$; the latter needs `--tw 6 --th 32`, since the harness's default tile divides by zero there). The gate count sets the cost wherever compute does: Hutton32b's 318 gates of depth 57 ran faster than its 367 of depth 25 on the CPU and in the shared-tile kernel, and level with them (within 3 %) in the plain kernel. One cost does show in AVX2 registers: per gate, optimised networks of 480 gates or more ran 11 to 38 % slower than as built (Devore 38 %, Langtons-Loops 35 %, Chou-Reggia-1 29 %), enough for Langtons-Loops (793 against 979 gates) and Tempesti (3,504 against 3,869) to run slower in all than their larger forms. The synthetic networks tie this to the number of values live at once, which 16 registers must hold, not to depth; an optimiser that counted live values might avoid it.

**Every table's network embedded, and bench-xl** (2026-12-01).

*The circuits.* The batch's networks of the four canonical rules replaced the embedded ones (`generated/*.netlist`, `circuits_generic.rs` emitted again; tests `canonical_circuits_and_hashes`, `canonical_networks_equal_their_tables`): Hutton32b 317 gates, Hutton32 342, Nobili32 176, JvN29 128. The networks of 33 more tables are embedded in `generated/tables/` with an index `generated/tables.rs`, both written by `generated/emit_tables.py` from the batch's netlists: every table of the batch whose rule file Golly runs as a table (the six MarBlocks files begin with an equivalent `@TREE`, which Golly and GHL run) and that needs gates (Display256 and Worm-shared change nothing). A rule file's `@TABLE` section is keyed by FNV-1a over its text with comments cut and white space normalised (`rule::hutton::table_key`); a matching network is attached after it computed the rule on 4,096 random neighbourhoods (`table_network`, `agrees`). The test `table_circuits` loads every rule file it finds (research/rules, research/rules/golly-3.2, Golly's Rules folder) and checks the network on every neighbourhood of tables of up to 2^26 entries and on 65,536 random ones otherwise: 33 of 33.

*Interpreted networks stay off the CPU.* Such a network is `Kind::Other`: the host interprets it gate by gate. With it the recursion took base tiles of 8×8 cells and interpreted the network at the floor, and the CPU's plain cells became tiles running the interpreter. On ten table rules of Golly's collection that lost to 2×2 tiles with lookups everywhere; on the first pattern in bench-xl of each of 29 rules with an embedded network, 65,536 generations ([`table-networks-cpu.tsv`](research/logs/2026-12-01/table-networks-cpu.tsv), `research/tools/table_networks_cpu.py`, events as the plain cells in both), the recursion with lookups won for 23 rules, by up to 35 times (Perrier, 1,895 gates; Tempesti 25, Codd 12, Langtons-Loops 9.4), and lost for six, by at most 2.2 times (LifeHistory, 55 gates; Banks-I 1.6, CompParticles 1.3; three at parity). No gate count separates the two (HPP's 27 gates lose 1.7 times). `Universe::assemble` therefore keeps base tiles of 2×2 cells (the table or tree looked up cell by cell) and plain cells by events for an interpreted network; the network serves the GPU, whose kernels compile it. The GPU's shader compiler takes up to a minute over a network of 4,210 gates (WWEJ3) the first time, seconds once the driver has cached it; `vs_golly.py` runs each rule with a rule file once, untimed, before it times any case. `examples/run.rs` gained `--base-tile A` and `--no-state`.

*bench-xl* (`research/tools/bench_xl_suite.py`, `research/tools/bench_xl.sh`; `research/logs/2026-12-01/bench-xl.tsv`, `.txt`). 512 cases of 386 patterns under 79 rules: the patterns of Golly 5.1's folders of its HashLife family, of research/patterns and of a Golly 3.2 installation (95 of them, copied to research/patterns/golly-3.2), each once by content, whose rule both programs run unbounded; every pattern for 65,536 generations and 126 also for 4,096 or 2^20 (2^20 where Golly's time for 65,536 was under half a second). Golly cut off after 30 s per configuration, GHL after 30 s; both configurations of GHL per case in one run. The whole run took three hours, most of it Golly's long runs.

*Results.* Both programs finished 498 of the 512 cases. With the CPU alone GHL was faster on 455 (median 2.06, ten times or more on 23); with the GPU in the race on 435 (median 2.03, ten times or more on 47). By kind of rule, with the CPU alone: von Neumann's family 62 of 63 (median 2.78), Life-like rules 244 of 254 (2.26), rule trees 30 of 32 (2.70), the other tables 119 of 149 (1.46); with the GPU 59, 244, 28 and 104, ten times or more on 11, 22, 9 and 5. The tables with an embedded network gain where their runs are long, now that the GPU compiles the network: `HPP-demo.rle` 4,096 generations 2,470 times faster than Golly (24.2 s; CPU alone 3.3 times), Evoloop-finite 47 times (1.3), the circle generator 35 times (1.5), the SDSR loop 16 times (2.1), Evoloop 6.4 times (1.6). No final state differed. The largest ratios are the B0 rules without S8 that Golly runs with QuickLife only: 5,423 times (`knightwise-linear-replicator.rle`) and 3,951 times (`binary-counter-and-iterated-log-gun.rle`) with the CPU alone.

*Where GHL loses.* CPU alone, 43 cases: 31 take Golly under 2 ms (most of them the older Golly's particle, Blocks_and_Walls and Banks demonstrations, 0.05 to 0.6 ms; the fixed costs of a run decide); six small objects moving or turning under Life-like rules (`gems-c5648-spaceship.rle` 0.64, `coral.rle` 0.77, `mortality.rle` 0.74, `spiral-growth.rle` 0.85 and 0.97, `breeder2.rle` 0.94), where QuickLife follows the object in smaller units than 64×64 tiles; and six more: `golly-constructor.rle` (Codd) at 4,096 and 65,536 generations 0.47 and 0.90, `Banks-III-demo.rle` 0.75 and 0.98, `Langtons-Ant.rle` over 2^20 generations 0.70, `FibonacciSpiral.rle` over 2^20 0.88. With the GPU in the race, 63: 42 under 2 ms, where starting the GPU's thread and its first epoch adds to the fixed cost (on the 70 cases under 1 ms the median ratio falls from 1.06 to 0.83); 27 cases won by the CPU alone are lost, 14 of them over 2 ms, the worst `Banks-IV-constructor.rle` (138 ms in Golly; 3.7 times faster without the GPU, 0.99 with it), then `Devore-body.rle` (1.46 to 0.85) and Hutton32's `parallel display (16x16).mc` (1.45 to 0.86). The GPU's tax on short runs of small universes is the next thing to fix: the race could hold the GPU back until the host has run for longer than an epoch costs.

*Colonies too large to fingerprint.* Five self-replicating loops (Byl, both Chou-Reggia loops, Langton's, Tempesti's) at 2^20 generations timed out in GHL at first: not the step (6 ms to 0.5 s) but the fingerprint, which visits every live cell of a colony of 10^9 cells and more (Golly's side, `ca-research fingerprint` on its output, failed the same way). `examples/run.rs --no-state` times the run without it, and `vs_golly.py` falls back to that after a timeout, the state marked not compared ([`bench-xl-nostate.tsv`](research/logs/2026-12-01/bench-xl-nostate.tsv): 1.5 to 3.0 times faster than Golly). A fingerprint memoized per quadtree node, with a hash that moves with a node (a sum of h(s)·a^x·b^y), would compare such states in both programs. Ten cases were finished by GHL alone (the two ROMs, `waffle-rake.rle`, Evoloop, the SDSR loop and `HPP-demo.rle` at 65,536 generations, `coral.rle`, `Ed-rep.rle` and the two LifeOnThe rules at 4,096), four by neither.

*The suite again* ([`ghl-vs-golly-suite.tsv`](research/logs/2026-12-01/ghl-vs-golly-suite.tsv), both configurations in one run, the new circuits): 56 of 56 with the CPU alone (median 2.38, least 1.08), 56 of 56 with the GPU (median 2.91, 18 cases ten times or more, 2,077 times on the larger ROM). The logs of Figs. 2, 3 and 5 were taken again with the new circuits the same day (`rule-forms-gpu.txt`, `rule-forms-cpu.txt`, `rule-compile.txt`, `ghl-gpubench.txt`); Fig. 6's runs of `squares.rle` and the headline figure's measurements were not retaken: they were made with the 318-gate network of Hutton32b.

**The library for a front end** (2026-12-01 and 02; `ghl::live`, `Universe::advance` and what it rests on, the races in `ghl/src/chase.rs`; `tests/interactive.rs`, `tests/session.rs`, `tests/latency.rs`, `examples/uibench.rs`, `examples/kernels.rs`; logs `research/logs/2026-12-01/ui-baseline.txt`, `ui-after-1.txt` and `research/logs/2026-12-02/uibench-cpu.tsv`, `uibench-gpu.tsv` with their `.txt`, `ui-latency.txt`, and with the races in the background `uibench-chase-cpu.tsv`, `uibench-chase-gpu.tsv` with their `.txt`, `ui-latency-chase.txt`, `ghl-vs-golly-chase.tsv`).

*What stood in the way.* A front end steps a universe a frame at a time, reads its viewport for every frame, edits it, rewinds it and changes its speed while it runs. Driven that way, the library as the bulk runs left it was slow in ways no benchmark of `step` shows (`examples/uiprobe.rs`, `ui-baseline.txt`): on `squares.rle` a read of the 512×512 viewport took 1.6 ms and a `step_for` of 2 ms up to 46 ms; on the larger ROM (8.2 million cells) a read took 55 ms, once 1.3 s, and a `step_for` up to 7.6 s. Every call held a duel of the engines, every duel and every read carried the whole state between the tiles of plain cells and the quadtree, and a universe in which nothing happened any more doubled its strides without end. After the changes below the reads take 0.11 and 0.18 ms and the `step_for` at most 3 and 15 ms (`ui-after-1.txt`).

*Strides.* `step` is a duel per call, which is right for a run and wrong for a frame. `advance(n)` is a stride: it goes to the engine that won the last duel, alone, from the state that engine holds, so that nothing moves between the engines' structures from frame to frame; `step_for` and `step_within` are strides within a time budget, powers of two that adapt to it (2^30 generations at most), with a watch thread that interrupts a stride still running when the budget is over by half. An interrupt is one flag (`Universe::interrupt`): the recursion gives its step up and keeps what it memoized, plain cells stop after the generation they are in and keep it. Reads come from whatever holds the state (`read_region`, `coverage`, `population_tracked`, `bounding_box` on the quadtree, the tiles, the events' grid or the GPU's grid), and an edit is made where the state is (`set_cells` on the tiles in place). The per-stride sample counted the population of the whole state where a count costs its size (up to 5.7 ms a stride on a gas that had spread); in a run of strides it is now counted four times a second.

*Two results per node.* The recursion's result of a node depends on the step. A node keeps two, the full one (`Node::res`: its centre 2^(l-2) generations on, the same under every step) and the slow one (`Node::slow`: its centre one step on), and the slow one carries the step it is for in its top six bits (`slow_pack`). A level up to k+2 asks for the first and a level above for the second, and a slow result of another step reads as none, so that a change of step is the assignment of the step and goes over no node, however large the memo (it used to swap or clear the results of every node of the levels concerned: 5 to 14 ms on a settled soup of Life at a million nodes and 68 ms once, more as the memo grew, in which a stride cannot be interrupted). A full result is never dropped and a slow one comes back into use when its step is the step again, so that a generation by a key between two long strides, or a change of speed, drops no full result. A rewind is a kept root (`snapshot`, `restore`; kept roots survive every reclaim) and touches no memo: on the counter the run after a rewind takes a small fraction of the first run's time (`a_rewind_and_single_steps_keep_the_memo`; `a_rewind_is_instant_and_keeps_what_was_learned` in `latency.rs`).

*The memo is reclaimed in parts.* A reclaim is one pass over every node of the memo: mark what the root and the kept states reach (with their results), rebuild the tile store and every level's table with those. At some 10 ns a node it is invisible on a small memo and a stall on a large one, and no interrupt reaches it, so that a run within a time budget (`Universe::step_for`) makes it a job (`cpu::reclaim::Job`) that goes on for what is left of a frame between two strides. The job builds the new tables beside the old, which stay in use until its last part swaps them in, so that frames are cut from the memo as it is; the old tables and the maps of the renumbering are freed on a thread of their own, since giving back gigabytes takes the allocator milliseconds. Nothing runs meanwhile (a stride would change the nodes the job has marked, and a job whose nodes, roots or reclaims changed since its first part is given up and begun again), so that the generation stands still for the frames the job takes: a few of them, for the memos of a soup of Life that a reclaim empties of all but some thousand nodes. A job begins when the memo passes an eighth of `Config::host_memory_limit`, or twice what the last reclaim left if that is more; past the limit itself the reclaim is made at once, as before, and the step abandoned for want of room reclaims at once too. On a memo of 1.4 million nodes (85 MB) a pass takes 14.7 ms at once and ten parts of a millisecond (1.01 ms at the longest, 9.8 ms in all) in parts (`a_reclaim_in_parts_keeps_to_its_slice`). With a memory limit of 64 MB, which makes a soup of Life reclaim 180 times in five seconds, the display of 500 frames a second gets its frames as it does without a reclaim (`a_reclaimed_memo_holds_no_frame_up`: 375 frames a second, gaps of 2.3 ms at the median, 6.0 at the 99th percentile and 10 at the longest), and `a_memo_reclaimed_in_parts_keeps_the_universe` plays such a session through edits and a rewind with every frame compared with the recursion alone.

*The session.* `live::Session` puts a universe on a thread of its own behind a queue of commands: play, pause, step, speed (generations a second by a clock of generations, a stride per frame, or as fast as the frames allow), view, edit, paste, rewind, overlays. A command raises the interrupt under the queue's lock, so a key, a stroke, a pause and a rewind are answered within a frame whatever the stride in progress. A frame is the view's cells (or live cells per block when zoomed out) with the overlays asked for: the bounding box, the tiles of plain cells with the strips last stepped, the events' cells, the quadtree's nodes by ID, the GPU's tile flags, or anything a closure computes. Paces are timed by sleeps of a millisecond and a spun last stretch, since a wait with a timeout wakes a timer tick late on Windows (60 generations a second came in gaps of 31 ms before, 16.7 ms after); a paced run that falls behind works on at once and carries a quarter of a second of debt at most.

*The engine follows the content.* A duel's winner is stayed with, but content changes as it runs, so it is raced again: when its time is over (a second, twice as long each time the same engine wins again, sixteen seconds at most), when its pace changed (four strides in a row twice as fast or half as fast as strides of their length had been, in either direction; not the recursion's, whose pace changes by itself from stride to stride with what the memo knows), when the strides became sixteen times longer than the one plain cells were chosen at or shorter than a duel's 64 generations for the recursion, and when the front end changes the speed. Every engine starts a race from the same state and takes it from whoever holds it. From the GPU: a kernel (`kernels::gather_blocks`) finds the grid's live blocks of 64×64 cells and copies them into a buffer as large as they are, plain cells take the blocks as their tiles, the recursion makes its quadtree of them, and the GPU runs on from the grid itself, which stays its own (`GpuCore::lend`, `take_back`). A soup of Life whose gliders had left for the horizon has a box of 56 million cells around 165 live blocks: read back as a box, the copy took 7 to 10 ms; gathered, 0.9 to 2.2 ms. From plain cells: the GPU gets their tiles' rows, or the events' cells, as its grid (`feed_dense`), without the quadtree in between.

*Who wins a race.* The duel's rules, which the measurements asked for, hold in a chase as well (below). A challenger takes the engine's place only if it is clearly faster: one that stands where the engine stands when a stride ends takes its place if a generation took it a quarter less time than the engine's strides took since the copied generation, or than the engine's best stride of its stay where that was faster (a busy machine's moment says nothing of the engine). Two engines of one pace took turns 37 times in twelve seconds on a soup of 2048×2048 cells, the state going to and fro, before this rule; the engine's slow strides (a grid made larger, a step given up), which one stride of a duel does not show, count against it. One that is done with a stride the engine is still running ends that stride once a quarter more of its time has passed, as the first to finish a duel did, and takes it over: a stride of 2^40 generations that plain cells would run for hours is ended by the recursion. The recursion shows its pace in long strides only (a settled universe, a circuit that counts: 2^30 generations in the time of 64), which plain cells and the GPU never reach by themselves; chasing them it covers what they ran in a few steps and stands at their stride's end long before them. Its pace at their strides says little of its pace at the longer ones it gets once it holds the state (a ROM whose steps it gives up at every deadline is no faster in leaps), so it takes their place only at half their time a generation. It chases them more often than their time would say, a quarter of a second after one of them was chosen and then twice as long after each such chase it did not win (four seconds at most), and in such a chase it leaps: sixteen times the stride of the engine stayed with from the copied generation, as the duel's long race ran, and four times as far again each time it lands not faster. A leap that landed faster is made once more, as far, from where it landed, and it counts only if that one is faster as well and its step took no more than eight frames' time (`LEAP_FRAMES`): a step of the recursion on content new to it gives up at a deadline only now and then, and the strides it would take over are of the leap's length. Then the universe's next stride is made to end where the recursion stands (within what the call asked for), and the recursion, standing at that stride's end, ends it at once and takes it over. Capped at the strides of plain cells, the recursion never took the counter from them in the two seconds of the benchmark's full speed (1.3×10^5 generations a second at the end); leaping, it took it a third of a second into the run, after leaps of 2^11 to 2^17 generations (17, 45, 148 and 144 ms; the confirming 2^17 in 0.19 ms, 1.4×10^-9 s a generation against plain cells' 6.6×10^-6), and held it at 2.8×10^12 generations a second with gaps of 2.7 ms at the 99th percentile. Without the confirming leap it took `squares.rle` from plain cells as well, where its leaps were twice as fast and its strides then held frames up for 100 to 450 ms in half the runs; with it, it takes `squares.rle` once in five runs or so (by a leap, or by catching up at single generations; below).

*The recursion's strides.* A stride of the recursion is a step: a shorter one is another step, of which it knows nothing, and a generation at a time costs it every cell (18 ms each on a soup of 2048×2048 cells, where it had been chosen at 64 generations by a look and was kept at single ones). So in a run within a time budget it takes a duel's 64 generations at the least, a stride it finished is not made shorter, and a stride it gave up at the deadline is taken up again in the next frame, where it gets further by what was memoized; frames come on time meanwhile, with the same generation. A stride not finished for a second is made half as long, and whoever else can take the state gets a race for it. `metapixel-galaxy.mc`, which is for the recursion alone, ran 600 generations a second at one or two generations a stride before, and 6.5×10^13 at 473 frames a second after; Langton's loops, handed to the recursion when the colony outgrows the events' grid, 3,200 generations a second before and 2.6×10^12 after.

*Races in the background.* A race held in a stride paused it while the state went to the engines that did not hold it, a frame's time at most (`set_race_pause`), and a state that could not get there in that time was not raced: the ROM of 9.5 million cells stayed with plain cells whatever came, a table rule's state, whose quadtree costs 60 ns a cell, was raced between plain cells and the GPU alone, and the races that were held cost the frame they paused. A race is now a chase (`ghl/src/chase.rs`), and the engine stayed with keeps every stride and every frame. The state of one generation G is copied without a wait. The quadtree's nodes of 64×64 cells are taken depth first in slices of a millisecond between strides (`CHASE_SLICE`; the root kept as a mark through the reclaims meanwhile, the copy in parts of 1,024 blocks that are never grown, since a buffer grown in a slice moved 16 MB in it, 6 ms, and the walk given up at 65,536 blocks, 2^28 cells, more than plain cells and the GPU's grids are for, its copy freed on another thread). The GPU's live blocks are gathered as before, submitted and copied into a buffer that is mapped when the GPU is done and looked at between strides (`DenseGrid::gather_submit`, `GpuCore::snap_poll`). Plain cells cannot wait, since their next generation overwrites G, and are copied at once, at memory speed, into a buffer written beforehand on a thread of the pool, which the challengers hand back when they have taken the state (a copy into fresh memory spent half its time in page faults, which threads of their own did not share: they made it slower): the rows of their tiles but those counted empty since they last changed, 6 MB in 1 to 3 ms for the ROM, and of the events, their live blocks of 64×64 cells, which they now count as cells change, not their grid, which a mover grows by half again at every border it nears (31 MB for Langton's ant, 11 ms; its live blocks hold some 100 kB). Each challenger is then taken out of the universe onto a thread of a pool at a priority below the universe's, so that where every core is busy the challenger waits, not the frames: the tiles or the events (whose `None` the strides already read as "no such engine"), the GPU's engines, and the recursion's engine with the kept states, whose place a stand-in engine takes meanwhile. There it takes the copy into its own structures and runs from G after the engine stayed with, up to the end of the stride in progress and no further (but for the recursion's leaps, above), so that a challenger that stands at the generation a stride ended at holds the same state as the engine stayed with, by exactness, and the hand-over carries nothing. The universe takes the winner's engine from a slot that the challenger's thread locks only while it runs, so the hand-over waits for no thread; a thread started for a challenger would cost a stride a millisecond and more where a GPU's driver is loaded, so the pool keeps them. A challenger is dropped when it caught up and is not faster, when a generation takes it twice the engine's time, when it is further behind after a quarter of a second than when it began, and after two seconds; the copy has a second, the load into a challenger's structures two. An edit and a rewind stop a chase without waiting for the challengers' threads (their engines come back holding nothing when they are done, and the universe runs without them meanwhile); a bulk `step`, a race asked for (`race_again`), the GPU's hand-over of an outgrown grid, and anything that needs the recursion's engine or the kept states while the recursion chases (a read of the quadtree, a snapshot, a rewind, a step change) wait for them, which they answer at once, since a challenger's step watches the same flag as an interrupt. The next chase rests as long as the last one took, and a look (the duel-sized stride a run of single generations makes now and then to find the recursion or the GPU) is a chase as well. `Status::races` counts the races held, those held in the background (`chased`), those another engine won, those the recursion won by a leap (`leapt`) and those not held, and the longest a race's own work held a stride up (`longest_hold`). So a race holds a stride up for a slice of `CHASE_SLICE` at most, but for the copy of plain cells, which is the memory's speed over what lives (`tests/latency.rs` holds the races of its universes to two slices; on the twelve patterns below the longest was the ROM's copy, 2.8 ms).

*The GPU's grid in a run of strides.* A dense grid is made, cleared and made larger at the cost of its box, whatever lives in it. With room for one stride only it was made anew every other stride of content that spreads; it now gets room for 4,096 generations more, and a quarter of its side when it is made larger. Beyond 16 MiB a buffer (a box of 11,000 cells a side under Life) making it larger alone takes longer than a frame (13 ms at 7×10^8 cells, for 222 live tiles of a soup whose gliders had flown), so there the GPU gives the state back, block by block, and the host's engines race among themselves. Its shortest stride is 16 generations instead of 64, so that a grid whose 64 generations take longer than a frame still gives every frame.

*What the measurements found on the way.* Three more costs that no test of a result could see. The events' grid went into the quadtree cell by cell, every cell of its box: 503 ms for Langton's ant, whose trail has a large and nearly empty box; blocks of 64×64 cells without a live one are now the empty node at once. A generation of plain cells on threads waited for every thread to report, also for one the system had not started or had put aside: one generation of 25 µs took 148 ms in a run that woke its threads sixty times a second, and plain cells lost a duel they should have won; a generation now waits for the batches that were taken, not for the threads (`Tiles::session`). And a paced run that fell behind its clock slept until the next tick of that clock before it worked on (190 generations a second where the universe could do 490).

*Kernels.* The driver's pipeline cache is kept in a file per adapter (`%LOCALAPPDATA%\ghl\kernels`, or `GHL_KERNEL_CACHE`; Vulkan only, where wgpu has it): Hutton32's kernels take 1.80 s compiled and 83 ms from the cache, WireWorld-EJ3's 4,210 gates 58.8 s and 1.05 s (`examples/kernels.rs`). A session starts on the host and gets its GPU when the kernels are ready (`Session::attach_gpu`), 0.3 to 1 s later here with a warm cache.

*A lost device* (2026-12-05; `ghl/src/gpu/context.rs`, `Core::gpu_failed`). The UI's spike (`ui/spike/lost`) shares its device with a universe that holds the counter on the GPU and destroys the device: the next step panicked in a read-back (`map failed: BufferAsyncError`, in the dense grid's read of its flags, and in the memo engine after wgpu had raised 281 validation errors for the miss path's buffers made after the loss), every later call on the universe panicked on its poisoned lock, and a session's thread died, its status standing at `Ready` and `attach_gpu` and `with` waiting for ever. Four changes keep a lost device from taking anything with it. Read-backs do not panic: a mapping that fails, or a buffer that went with a destroyed device, comes back as zeros, and the context knows from then on that its device is lost (`GpuContext::is_lost`; a device the library made also hears its lost callback, and a front end's calls `GpuContext::set_lost`); nothing asks a device known to be lost for anything. The GPU's work is watched in wgpu's error scopes on the thread that does it (an epoch, a download, a copy for a race, a grid made for a duel, every query of the GPU's state), so that the validation errors of buffers made after a loss are that work's error, and a probe (a buffer of four words mapped) tells a lost device from any other error; a query answers nothing then, and the universe asks it again of the host. A download that fails leaves the GPU's state where it is rather than dropping it. And the host's last state is kept: while a GPU is attached, every sync of the state to the host's quadtree, every edit, load and restore, every grid the GPU lends to the host and the root before a reclaim leave a mark like a snapshot's (reclaims renumber it and chases take it along), which the universe goes back to when the GPU held the state, and only then. The epoch that met the loss counts no generations, the step ends at the generation gone back to, and the next ones run on the host. `tests/gpu.rs` loses a device under the dense grid and under the memo engine, on a device of the test's own and on one the library made, with wgpu's own handler of uncaptured errors (it panics): no panic, the counter goes back from generation 816 to the snapshot's 544, where the GPU had taken it, equal to the recursion's state there, runs on on the host, restores both snapshots, and steps on a new device equal to the recursion again. A session at full speed plays on with frames from the host and attaches a new device in 0.15 s with the kernel cache. What it goes back to is a matter of when the host last held the state: the memo engine hands it to the host whenever its sweep tile changes (back from generation 2048 to 1280 in that test), but a session that plays on the dense grid at full speed cuts its frames from the grid and never syncs, so a loss there goes back to where the GPU took the state (generation 0 in that test, the whole run). Where plain cells held the state when the GPU took it from them (a race they lost to the GPU), the host's quadtree is older still, and an edit made in their tiles alone since then goes back with it. A copy of the grid now and then (the races' copy, which costs a frame nothing) would make all of this shorter; it is not made for this yet.

*Frames of the display's size* (2026-12-05; `ghl/src/gpu/frames.rs`, `Universe::device_frame`, `SessionConfig::frame_device`). The UI's measurements (`ui/docs/research.md`, `eng-view-full`) found that a frame of 2560×1440 cells cut cell by cell on the session's thread holds no display's rate (150 to 396 frames a second, the cut 0.3 to 2.4 ms at the median and the universe slowed by it), while the window's own shader draws the GPU's buffers in a twentieth of a millisecond. A frame is now made on the front end's device from every holder, in one of two layouts that one shader reads. Where the GPU holds the state, the frame is a copy of the rows of the dense grid, or of the memo's ID grid, that the view covers, made on the GPU in queue order after the epochs of the frame's generation (the memo's node table and tile store are named as they are: their entries are only ever added). Where the host holds it, its tiles of 64×64 cells go to a tile store of the frame store's own, keyed by what they are: a quadtree node of that size by its ID (for the quadtree's reclaim epoch), a tile of plain cells by the version of its rows (a number taken whenever the rows are written, kept where the step left them as they were), a block of the events by its stamp (taken whenever a cell in it changes); the frame is a grid of their slots, and the tiles new to the device go up in one write into the queue's staging memory and one dispatch that puts them in place. A slot is given to another tile only once no held frame uses it, and a store whose every slot a held frame uses is replaced by one twice as large, the held frames keeping the old one. `tests/frames.rs` decodes frames on the device (`FrameStore::decode`, a dispatch of the frame shader and a read-back) and compares them with `read_region` cell by cell for the recursion, plain cells' tiles, the events, the dense grid and the memo, a frame kept while the universe steps on and sixty later frames take the store's slots, and a session's frames decoded after it played on. `examples/framebench.rs` plays the six universes of the UI's `spike-view session` at full speed, frames every 2 ms at most, with a window thread that draws every new frame with the frame shader on the same queue, or, for a frame cut cell by cell, sends its cells to the device a byte a cell as the spike does ([`frames/framebench-quiet.tsv`](research/logs/2026-12-05/frames/framebench-quiet.tsv): two rounds on a quiet machine, four runs of each universe with frames on the device at each size and two cut; the window took every frame the session made in every run). At 2560×1440 every universe but the ROM runs at the rate of its own 512×512 view: the display's rate where the recursion or the GPU holds the state (the counter 509 to 511 frames a second, the galaxy 498 to 499, `squares.rle` 496 to 499 while the GPU holds it), the soup 463 to 480 with or without the GPU (456 to 487 at 512×512), `squares.rle` 441 and 448 where the races give it to plain cells (457 at 512×512). The ROM gives 324 to 327 against 394 to 396: plain cells step it a generation a frame, every one of its 984 tiles changes, and sending their 2.5 MB takes the session's thread 0.83 ms a frame against 0.34 ms for the 208 KB at 512×512; the engine holds it under 400 at any size. Against the cut at 2560×1440 the session makes 1.4 to 1.9 times the frames (the cut 170 to 334 a second) and spends 0.03 to 0.85 ms a frame on its thread at the median against 0.86 to 3.1 ms; where the recursion holds the state the cut also costs it generations, the counter 3.0 × 10^13 a second against 2.1 × 10^14 and the galaxy 3.1 × 10^12 against 6.2 × 10^13, and with it the races keep the soup on plain cells (255 generations a second against 2.5 to 2.9 × 10^13). A frame of the GPU's state costs 0.056 ms of the session's thread and 64 bytes from the host. What a frame sends follows the tiles that changed: 0.3 to 4 KB where the recursion leaps over still content, the whole view where plain cells step content that changes everywhere. Two of the rounds on the quiet machine looked for each tile of a frame of the recursion from the root, two divisions a level ([`framebench-quiet-before-descent.tsv`](research/logs/2026-12-05/frames/framebench-quiet-before-descent.tsv)): a soup whose gliders have flown far has its root tens of levels above the view, and its frames took 0.43 ms of the session's thread for nothing sent and came at 395 to 462 a second; the node over the whole view is now found once and each tile looked for from there (0.08 ms). The runs on a busy machine are in [`frames/framebench.txt`](research/logs/2026-12-05/frames/framebench.txt) (another session's tests kept the CPU near 100 %; their cut sent four bytes a cell and is understated there). On the way a read-back took a mapping's callback that another thread polling the same device was still running for a failed one, and so the shared device for lost, for every universe on it; a read-back now waits for its own callback, and only a mapping that fails is a loss.

*What a front end waits for* (`examples/uibench.rs`, a session with a view of 512×512 cells; the display of 500 frames a second asks for a frame every 2 ms; "full speed" is two seconds of `Speed::Max` from the start, "paced" is 1,000 generations a second on a display of 60).

| Pattern (cells of its box) | Frames/s at full speed: CPU, with GPU | Generations/s: CPU, with GPU (engine at the end) | Frame gaps p99 / max, ms: CPU | with GPU | Paced: CPU, with GPU | Races with GPU: held, won by another, not held |
|---|---|---|---|---|---|---|
| `soup:512` (262,144) | 345, 346 | 1.2×10^13 (recursion), 1.3×10^13 (recursion) | 17.0 / 30 | 19.1 / 30 | 1000, 1000 | 11, 5, 0 |
| `soup:2048` (4.2 M) | 461, 446 | 47,608 (plain cells), 57,528 (plain cells) | 6.7 / 14 | 9.4 / 13 | 991, 1000 | 11, 2, 3 |
| `soup:512:Hutton32b` (262,144) | 339, 387 | 8.4×10^13 (recursion), 1.0×10^14 (recursion) | 12.6 / 63 | 3.0 / 7 | 1000, 1000 | 5, 4, 0 |
| `hutton32b_8bit_counter.rle` (37,627) | 405, 446 | 1.4×10^14 (recursion), 1.3×10^14 (recursion) | 10.9 / 62 | 6.8 / 16 | 1000, 1000 | 10, 5, 0 |
| `squares.rle` (274,950) | 473, 356 | 34,314 (plain cells), 103,590 (GPU) | 2.7 / 4 | 3.7 / 11 | 1000, 1000 | 16, 9, 0 |
| `lotr1.ANSI-1M.rle` (9.5 M) | 418, 428 | 418 (plain cells), 428 (plain cells) | 4.4 / 11 | 4.3 / 21 | 573, 497 | 12, 5, 2 |
| `Unit-Life-Cell-512x512.rle` (261,121) | 278, 271 | 7.2×10^12 (recursion), 6.7×10^12 (recursion) | 8.8 / 12 | 7.8 / 9 | 1000, 1000 | 8, 3, 0 |
| `metapixel-galaxy.mc` (943.7 M) | 473, 472 | 6.5×10^13 (recursion), 6.9×10^13 (recursion) | 9.2 / 35 | 8.3 / 33 | 994, 994 | 0, 0, 0 |
| `Langtons-Loops.rle` (150) | 341, 330 | 2.6×10^12 (recursion), 2.8×10^12 (recursion) | 6.1 / 105 | 11.6 / 125 | 1006, 994 | 3, 1, 2 |
| `Langtons-Ant.rle` (1) | 249, 253 | 2.7×10^13 (recursion), 2.5×10^13 (recursion) | 10.4 / 78 | 11.7 / 81 | 1000, 1000 | 4, 0, 0 |
| `HPP-demo.rle` (65,536) | 481, 69 | 481 (plain cells), 1,321 (plain cells) | 3.2 / 10 | 118.6 / 1081 | 506, 205 | 9, 4, 0 |
| `primes.mc` (512,904) | 477, 427 | 486 (plain cells), 329,380 (GPU) | 2.6 / 10 | 3.2 / 15 | 708, 1000 | 15, 6, 0 |

The gaps are those of the first two seconds of a run, when the engines are tried against each other most often (a long race a quarter, a half, one and two seconds after an engine was chosen); "races" are those of the whole run of some twelve seconds. A key's generation and a stroke's cell are on the screen in 0.34 and 0.11 ms (medians over the twelve patterns and both configurations; a generation of the larger ROM takes 2 ms by itself). A pause out of a stride of 2^30 generations takes 1 ms (median; 20 ms at most, where plain cells or the GPU finish the generation or the epoch they are in), a rewind 0.2 ms (0.9 ms at most). A frame of 512×512 cells is cut in 0.01 to 0.5 ms from the host's structures and in 0.1 to 1 ms from the GPU's grid (3 ms from the events' grid of Langton's loops, read cell by cell). A view moved while the universe plays is shown after 3 to 4 ms (median; 13 to 16 ms on two patterns the recursion runs). Generations a second at full speed are HashLife's leaps where the recursion runs, 2^30 generations a stride and 10^5 strides a second: they say that a front end reaches those leaps at the display's rate, not how much was computed, and are no figure to set beside the timed runs (whose largest of the kind is 2^24 generations in 2.3 ms, 7.4×10^9 a second). The worst row is the HPP gas with the GPU: found by a look, the GPU runs it 440 times faster than the events while it is small (2×10^5 generations a second after a rewind, against 490), but the gas spreads by a cell a generation in every direction with every tile of it active, so the faster it is run the faster its box grows, the GPU's grid with it: 69 frames a second, one frame after 1.1 s, a pause of 154 ms. On the host alone the same two seconds cover 960 generations and stay fast.

*Races in the background, measured* (`uibench-chase-cpu.tsv`, `uibench-chase-gpu.tsv` with their `.txt`, the measures of the table above on its twelve patterns, against its logs; `ui-latency-chase.txt`; the machine in use, as before).

| Pattern | Frames/s at full speed, before → after: CPU; with GPU | Generations/s after: CPU; with GPU (engine at the end) | Frame gaps p99 / max, ms, before → after: CPU | with GPU | Longest hold, ms: CPU, with GPU | Races held, won by another, by a leap: CPU; with GPU |
|---|---|---|---|---|---|---|
| `soup:512` | 345 → 367; 346 → 426 | 8.0×10^12 (recursion); 2.1×10^13 (recursion) | 17 / 30 → 14 / 47 | 19 / 30 → 6.7 / 24 | 0.47, 0.28 | 4, 2, 2; 8, 4, 2 |
| `soup:2048` | 461 → 466; 446 → 467 | 41,179 (plain cells); 7.1×10^12 (plain cells) | 6.7 / 14 → 3.8 / 10 | 9.4 / 13 → 3.5 / 13 | 0.77, 0.62 | 11, 2, 1; 9, 3, 2 |
| `soup:512:Hutton32b` | 339 → 396; 387 → 394 | 9.8×10^13 (recursion); 9.2×10^13 (recursion) | 13 / 63 → 3.2 / 6.4 | 3.0 / 7.3 → 3.8 / 6.8 | 0.33, 0.34 | 11, 4, 2; 11, 4, 2 |
| `hutton32b_8bit_counter.rle` | 405 → 510; 446 → 507 | 1.4×10^14 (recursion); 1.2×10^14 (recursion) | 11 / 62 → 2.3 / 3.3 | 6.8 / 16 → 2.3 / 5.3 | 0.17, 1.77 | 10, 4, 2; 10, 5, 2 |
| `squares.rle` | 473 → 128; 356 → 337 | 1.2×10^5 (plain cells); 41,023 (GPU) | 2.7 / 4.0 → 106 / 370 | 3.7 / 11 → 4.3 / 11 | 0.31, 0.53 | 8, 3, 1; 5, 2, 0 |
| `lotr1.ANSI-1M.rle` | 418 → 394; 428 → 411 | 394 (plain cells); 411 (plain cells) | 4.4 / 11 → 5.4 / 8.1 | 4.3 / 21 → 4.6 / 8.6 | 2.83, 2.70 | 3, 0, 0; 4, 0, 0 |
| `Unit-Life-Cell-512x512.rle` | 278 → 468; 271 → 457 | 3.1×10^13 (recursion); 3.2×10^13 (recursion) | 8.8 / 12 → 5.3 / 27 | 7.8 / 9.3 → 8.9 / 25 | 0.05, 0.20 | 4, 2, 2; 6, 4, 1 |
| `metapixel-galaxy.mc` | 473 → 464; 472 → 459 | 6.4×10^13 (recursion); 5.5×10^13 (recursion) | 9.2 / 35 → 9.3 / 22 | 8.3 / 33 → 9.3 / 21 | 1.07, 1.02 | 0, 0, 0; 0, 0, 0 |
| `Langtons-Loops.rle` | 341 → 327; 330 → 324 | 4.2×10^12 (recursion); 5.6×10^12 (recursion) | 6.1 / 105 → 9.3 / 28 | 12 / 125 → 7.9 / 21 | 0.17, 0.16 | 3, 2, 1; 4, 4, 1 |
| `Langtons-Ant.rle` | 249 → 429; 253 → 438 | 8.4×10^13 (recursion); 8.8×10^13 (recursion) | 10 / 78 → 10 / 80 | 12 / 81 → 10 / 85 | 0.20, 0.10 | 3, 0, 0; 1, 0, 0 |
| `HPP-demo.rle` | 481 → 484; 69 → 475 | 484 (plain cells); 1,417 (plain cells) | 3.2 / 10 → 3.5 / 9.2 | 119 / 1081 → 3.3 / 45 | 0.22, 1.74 | 8, 0, 0; 7, 2, 0 |
| `primes.mc` | 477 → 480; 427 → 386 | 486 (plain cells); 3.3×10^13 (recursion) | 2.6 / 9.7 → 2.9 / 6.4 | 3.2 / 15 → 4.7 / 6.8 | 1.02, 1.04 | 7, 2, 1; 7, 4, 1 |

Over the twelve patterns the median of frames a second at full speed went from 412 to 447 with the CPU alone and from 371 to 432 with the GPU, and the median of the frame gaps at the 99th percentile from 7.7 to 5.3 ms and from 8.0 to 4.6 ms. A race held a stride up for 1.1 ms at most, but for the ROM's (2.8 ms with the CPU alone, 2.7 with the GPU: the 6 MB of its live tiles, copied at once; a race on it was not held at all before, its state reaching nobody within the pause) and two of 1.7 and 1.8 ms with the GPU. The recursion takes the counter from plain cells by its leaps within the first second, with the GPU as well, and holds it at 507 to 510 frames a second with gaps of 2.3 ms at the 99th percentile and 3 to 5 at the longest (405 to 446, 7 to 11 and 16 to 62 before); Unit-Life, Langton's ant and a soup of Hutton32b, which it held at the end before as well, get up to 1.7 times the frames; with the GPU it took `primes.mc` from the GPU (3.3×10^13 generations a second against 3.3×10^5), and a soup of 2048×2048 cells for a while. The HPP gas, which the GPU took by a look and held at 69 frames a second while its grid grew with the gas, stays with plain cells, the GPU not being faster over a chase: 475 frames a second, 45 ms at the longest against 1.1 s. Worse than before is `squares.rle` with the CPU alone in this run, 128 frames a second and gaps of 370 ms: the recursion took the place of plain cells by a confirmed leap (in a traced run of the same, by catching up at single generations), and its strides on content new to it held frames up until a race gave the state back (one run of five; the other four 418 to 491 frames a second and 5 to 68 ms at the longest). The longest gaps of the soups of Life and of Unit-Life (24 to 47 ms against 12 to 30) and Langton's ant's 80 ms, as before, are the recursion's own, below. A rewind of the HPP gas took 85 ms once, waiting for the recursion's thread to give up its step (0.9 ms before). `tests/latency.rs` run alone passes 8 of its 12 tests. The races of its universes held a stride up for 0.06 to 0.6 ms in seven runs, and once 5.3 ms (the counter, not seen again). What fails is the soup of Life of 512×512 cells under the recursion, in three tests, one of them without races (`the_recursion_alone_gets_its_frames`): after a few seconds a stride of 2^30 generations takes 30 to 90 ms now and then, in which the recursion makes a hundred nodes with the interrupt set; a level's table that grows is filled again at once with all of its nodes (3 to 12 million here), which no interrupt reaches, and is the likely cause (not timed apart); the bounds are those of the reclaim in parts (the longest gap within 60 ms), tighter than the races' test had (which let the same soup's 94 ms pass). And `a_pace_is_kept` misses one bound per run, another universe each time, and passes alone.

*Bulk runs.* `step` holds a duel per call as before, and none of the above is in its way: the suite again after these changes ([`ghl-vs-golly-suite.tsv`](research/logs/2026-12-02/ghl-vs-golly-suite.tsv), the machine in use) is faster than Golly on 56 of 56 cases in both configurations, medians 2.26 with the CPU alone (least 1.12) and 2.89 with the GPU (18 cases ten times or more), every final state Golly's; the day before, 2.38 and 2.91. After the races in the background ([`ghl-vs-golly-chase.tsv`](research/logs/2026-12-02/ghl-vs-golly-chase.tsv)) the GPU's configuration is faster on 56 of 56 (median 3.01, 17 cases ten times or more) and the CPU alone on 54 (median 2.24), every final state Golly's: the two others, a run of the small JvN replicator of 2^18 generations (13.0 s against Golly's 10.9) and a counter of 2^24 generations in 27 ms (Golly 24 ms), took 8.5 s and 15 ms when timed again alone, faster than Golly (`ghl-vs-golly-chase-rerun.tsv`); the machine was in use, and `step` runs no chase. The paper's figures stay with the logs of 2026-12-01.

*What is left.* The frame gaps above the pause are the open part, and they differ from run to run of the same pattern, since which engine holds the state when differs (and the machine was not idle: the measures of one pattern differ by a tenth or two between runs). The largest were the recursion's own, at strides of 2^30 generations: it went over the nodes of the levels concerned whenever its step changed (5 to 14 ms on a settled soup of Life at a million nodes, 68 ms at the worst, more as the memo grew) and reclaimed its memo in one pass when that was full, and no interrupt reaches either. The first is gone, since a step is assigned and a slow result carries its step, and the second is done in parts between strides, so that `tests/latency.rs` holds the recursion to the bounds of plain cells and the GPU (one frame in a hundred within 12 ms, the longest within 60 ms; `the_recursion_alone_gets_its_frames`, `a_reclaimed_memo_holds_no_frame_up`). Measured again on 2026-12-05 on an idle machine (`examples/reclaimbench.rs`, [`reclaim/reclaimbench.tsv`](research/logs/2026-12-05/reclaim/reclaimbench.tsv), each run timed once two strides of 2^30 generations have passed): at strides of 2^30 generations settled soups of Life (512×512 and 2560×1440) and of Hutton32b (256×256) get 437 to 489 frames a second with gaps of 2.0 to 2.2 ms at the median and 2.3 to 4.4 ms at the 99th percentile, the recursion alone or every engine raced, with the memo's limit as it is or one small enough that a run at full speed reclaims the memo every few hundred milliseconds (at 2^30 a settled soup makes no new nodes, and nothing is reclaimed); 15 of the 18 runs had no gap over 8.2 ms, the other three 1, 4 and 8 gaps of 12 to 37 ms that reruns of the same cases did not show. At full speed a reclaim in parts holds no frame itself (10 to 16 turns within the slice, 0.03 ms to end; [`reclaim/timelines.txt`](research/logs/2026-12-05/reclaim/timelines.txt)), and with a limit of 64 MB a soup of Life of 512×512 reclaimed 236 to 261 times in 8 s with its longest gap under 10 ms. Three things the recursion did at once held frames at full speed, and are now done otherwise (2026-12-06; [`memo/`](research/logs/2026-12-05/memo/README.txt), `tests/latency.rs` `a_growing_memo_holds_no_frame_up`). A level's node table that doubled was filled again in one pass and its node array copied, 13 + 5 ms at half a million nodes, 30 + 10 ms at a million, 65 + 22 ms at two million: now a large table a third full is doubled ahead of need in the time between strides (`cpu/ahead.rs`), its slots laid out and its nodes placed a part at a time while the strides go on with the old one, and a node array two thirds full has its pages touched in parts and its nodes copied at once on four threads (the strides write their results; 10 ms at two million nodes, 13 at four), the tile store likewise. A reclaim in parts walked every node, and nothing steps between its parts: at the default limit a memo of ten million nodes of which ten thousand were kept took 75 to 83 ms in some forty parts, and the frame waited for all of them. Its work is now that of what it keeps, marked from the roots down, and a bit per node it drops (2.5 ms for the same memo). And the strides after a reclaim made again what it dropped (40 to 50 ms on the soup of 2560×1440 with a limit of 1 GB): a reclaim that keeps results now keeps the windows through which the last eight steps made their slow results as well, which the next steps ask for again. On the way, a stride of the recursion that finished past its deadline made the pace four times shorter, a step of which the memo held nothing, given up at ten deadlines in a row (26 ms); the recursion now keeps its step after a stride it finished. With the display held on (it goes off after five minutes without input here, and runs while it was off are not alike), two minutes on each soup of Life at each limit went from 387 to 416 frames a second, gaps of 4.0 to 11.5 ms at the 99th percentile and 46 to 236 ms at the longest (60 to 67 a minute over 40 ms at the default limit) to 436 to 448 frames a second, 2.8 to 3.9 ms at the 99th percentile and 7.5 to 61 ms at the longest, none to two a minute over 40 ms. The UI's bound of 20 ms for every frame is not met in every minute: what is left is a stride that asks for what a reclaim dropped after all (10 to 34 ms, at most one a reclaim), and stretches of a third of a second in which every frame comes 30 to 40 ms after the one before while no stride is long, no grow turn, no reclaim, and one frame's cut of 512×512 cells took 37 ms where it takes 0.2 (the session's thread did not run; seen in some runs and not others on an idle machine, with Windows compressing memory). A limit below what one stride makes (64 MB for the soup of 2560×1440, whose first strides make some 14 million nodes) leaves the recursion unable to finish a stride of 2^30 generations: it reclaims whole and lowers its step, and a frame came once in 8 s. On an idle machine a settled soup of Life at full speed on a display of 500 frames a second gets 430 to 460 frames a second with gaps of 2.2 ms at the median, 3.0 to 4.0 at the 99th percentile and 6 to 20 at the longest. What is left of the recursion's gaps is its work on new content, a stride that finishes past its deadline holding its frame until it does (4 to 12 ms here), and the machine: with another build or test run beside it the frames of every engine come up to 90 ms late, one in a run, and a trace of the strides, all of them a fraction of a millisecond, shows a gap in which nothing of the library runs. With the GPU, a stride is not interrupted inside an epoch, and a grid made larger falls into a stride (a few milliseconds below the size at which the GPU gives the state back); a frame cut from a grid more than some 60,000 cells wide takes up to 8 ms (a copy per row). The first duel after a start, an edit or a rewind is not bounded, nor is the state's way to plain cells when the strides become single generations while the recursion holds it, nor the events' hand-over to the recursion when a colony outgrows their grid (430 ms once on Langton's loops). Races are held in the background on a state of any size up to 2^28 cells of live blocks, and hold a stride up for a slice at most but for the copy of plain cells, which is as long as what lives in them takes at memory speed (1 to 3 ms for the ROM's 6 MB). What a chase does not bound is the challengers' own use of the machine (where every core is busy, a challenger at its lower priority falls behind and is dropped, and the engine stayed with is raced again only after its time) and what the recursion does once it holds the state: a race gives it the state for its pace at strides it finished, and its strides on content new to it may then be given up at the deadline and hold frames up until a race gives the state back (`squares.rle` once in five runs; `primes.mc` after a rewind ran 1.8×10^6 generations a second at 146 frames, where plain cells had run 865 at 500: what a speed of `Max` asks for, not what every display wants). A rewind or a read of the quadtree while the recursion chases waits for its step to stop (85 ms once on the HPP gas). A universe that explodes (the HPP gas) makes every engine slow, the GPU first. With the GPU the counter no longer changes hands: the recursion keeps it (509 frames a second, 4.4 ms at the longest, in the races' test; the GPU held it there before at 349 and 32). Zoomed-out frames carry live cells per block, not colours, except from the quadtree (`tile_summary`).

**Gate order and pins** (2026-12-06 and 07; `ruletable2netlist/src/schedule.rs` with the command `netlist-schedule`; logs in [`research/logs/2026-12-07/gate-order/`](research/logs/2026-12-07/gate-order/): `schedule.tsv`, `asm.tsv`, `timing.tsv` with `summary.tsv`, `timing2.tsv` with `summary2.tsv`, `decision.tsv` (the harness's choice, with pins), `order.tsv` (the order GHL ships, without pins); the engine's timing of the pins in [`research/logs/2026-12-07/retime/ab/`](research/logs/2026-12-07/retime/ab/) (`fix-summary.tsv`); the timing scripts `timing.ps1` and `timing2.ps1` beside them as they were run; the bench and the scripts to run again in [`research/bitslice/schedbench`](research/bitslice/schedbench/README.md), a copy of `depthbench` that times throughput only, with the counting of the assembly, `asm.sh`).

*The order of the gates.* The depth study above found optimised networks of 480 gates or more slower per gate in AVX2 than as built and tied it to the values live at once, which 16 registers must hold. Straight-line code evaluates the gates in the netlist's order, and that order is free but for one rule: a gate comes after the gates it reads. `ruletable2netlist::schedule` looks for an order that needs few moves between registers and memory. Its model: a gate's value is live from the gate that makes it to its last reader (an output to the end), the inputs are read from their array as memory operands and need no register, and when no register is free the value needed furthest ahead goes to memory, once, and comes back for each later reader; the cost is spills plus reloads, with the summed lifetimes as a tie-break. The search starts from the best of the order as given, a depth-first order (Sethi and Ullman's rule, the operand that needs more registers first), a greedy top-down order and nine bottom-up list schedules, and improves it by simulated annealing over moves of one gate within the places its operands and readers allow and moves of a gate together with the gates only it reads. Every result is proven the same function as its netlist by decision diagrams of the outputs (or, where those do not fit, found to be the same gates in another order); only the order and the gates' names change. On the 42 embedded networks (effort 300, 16 registers) all 42 proofs went through decision diagrams, and the model's spills plus reloads fell from 20,539 to 15,975, by a median of 44 % on the 35 networks that had any (7 to 100 %).

*What the compiler does with it.* The code of both orders was compiled as GHL builds its circuits (no crate-wide target feature; each network a generic `#[inline(always)]` function inlined into an `#[target_feature(enable = "avx2")]` entry point), and the moves of ymm registers to and from the stack were counted in each network's AVX2 function (`asm.tsv`). They fell by 21 % on the 24 networks under 300 gates, by 7 % on the 13 of 300 to 900 gates and by 1 % on the 5 above that: in large functions LLVM's machine scheduler reorders the instructions itself and the order is lost (with `-C llvm-args=-enable-misched=false` the scheduled order keeps its gain there, but that flag holds for a whole crate). In the first timing run below, the change in time followed the change in stack traffic per gate (correlation 0.83 over 105 network-variant pairs; about 6 % of the time per 0.1 stack moves per gate removed), so the counts in the code, which need no clock, predict the timing. A never-taken branch after every 128 gates, which limits the machine scheduler to blocks of 128, recovered little.

*Pins.* An empty `asm!` statement with a gate's value as its in-and-out register operand emits no instruction, and the compiler keeps such statements in their order; with one after every gate but a NOT (which would otherwise not fold into `vpandn`), a gate stays between the pins of its operands and its own, and the machine scheduler can no longer move it far. A ymm register class needs the AVX feature in the function that holds the `asm!`, and a generic trait method has none, so `asm!` there is refused; the pin was a trait method that called an `#[target_feature(enable = "avx")] #[inline]` helper holding the `asm!`, which was inlined into the AVX2 entry points like the intrinsics. Over the 42 networks the stack moves were 23,676 in the embedded order without pins, 22,752 in the scheduled order without pins and 18,146 in the scheduled order with pins, 32, 22 and 23 % fewer than the first in the three classes. Writing the pins straight into non-generic entry points spills a little more.

*Timing* (two runs on a quiet machine, scheduled by the GHL session; six rounds, in each both orders of a network back to back, best of the rounds; changes are medians against the embedded order without pins, AVX2 words). The first run, scheduled order alone in the default build: −1.4 % under 300 gates, −5.5 % from 300 to 900 (12 of 13 faster), −0.5 % above. The second, in GHL's build mode: scheduled order alone −1.9, −5.9 and −0.4 %; pins on the embedded order +0.9, +0.8 and −6.0 %; pins with the scheduled order −1.6 % (16 of 24 faster), −17.4 % (13 of 13) and −15.1 % (5 of 5). The largest gains were MarBlocks-7-rep −34.6 %, Byl-Loop −27.0 %, Circle −25.1 %, Particles −24.4 % and Tempesti −20.7 %; Devore and Langtons-Loops, whose optimised forms ran 38 and 35 % slower per gate than as built in the depth study, gained 7.2 and 11.5 %. On 64-bit words the scheduled order alone helped (median −2.7 %) and pins cost 40 to 90 %: the u64 entry points without pins are vectorised by LLVM across evaluations into SSE2 registers, which a pin in a general register forbids. Pins therefore applied to the AVX2 word only (`pin` was the identity for `u64`). Per network the faster form on AVX2 was kept where it gained at least 2 % (`decision.tsv`): 27 networks scheduled and pinned, 3 scheduled without pins, 12 as they were.

*In the engine the pins did not pay, and were dropped.* The bench (`schedbench`) times a network alone, in a loop of its own. In the engine, an A/B of the shipped build against the same source with `Lanes::pin` the identity (`ab.py fix`, part B: seven interleaved rounds, the minimum per build, the CPU alone, on six cases of Hutton32b, Hutton32 and Nobili32 and on `circle-generator.rle`) ran 0.973× as long without pins on the circuits and 0.969× on Circle, faster on 6 of 7 cases. The stack traffic agrees: in the library's binary the pins moved the stack operands of the 36 compiled table networks by 1 % (6,049 without them, 5,975 with), where the bench, on the 33 of those it times, moved them by 16 % (6,181 and 5,193); Circle had 250 without pins and 261 with them. Building for the machine instead (`-C target-cpu=native`, Skylake) gained about as much as dropping the pins (0.966× and 0.969×) and left the stack traffic within 1 % with or without them, so it does not do what the pins did. GHL has no pins since: `Lanes::pin` and its helper are gone, with them the only `asm!` in the crate, and the emitters write no pins.

*The order that ships* (`order.tsv`) is taken from the bench's second run, in GHL's build mode without pins: a network gets the scheduled order where that was at least 2 % faster in AVX2 than its order as built (the threshold of `decision.tsv`), and keeps the order as built otherwise. That is 23 of the 42 networks, and 22 of the 37 that GHL embeds and the bench timed: 19 of the 22 that were scheduled and pinned keep the scheduled order without pins, the 3 that were scheduled without pins keep it as well, and Circle (+0.3 %), Blocks_and_Walls (−0.4 %) and Evoloop-finite (+1.6 %), which gained under 2 % without pins, return to the order they were built in. Those three have more stack operands in that order than in the scheduled one (289 against 250, 161 against 146, 617 against 576), and only the scheduled order of Circle was timed in the engine; the rule follows the bench's timing, not the counts. The three Life-like networks were not in the bench and keep the order they were built in. `ghl/src/rule/generated/emit.py` and `emit_tables.py` read `order.tsv`; regenerated, the code differs from the pinned code only by the pins and by the order of those three networks. In the shipped build the 36 table networks' AVX2 entry points have 14,419 instructions with 6,144 stack operands, the floor window's `Win::run_avx2` a frame of 0x8F8 bytes, and the kernels that inline the 32-state circuits are the instructions part B timed without pins.

**Default forms by measurement** (2026-12-07; `research/tools/circuits_vs_lut.py` driving `ghl/examples/formbench.rs` and the engine; logs in [`research/logs/2026-12-06/`](research/logs/2026-12-06/): `circuits-vs-lut.tsv`, a row per rule, `circuits-vs-lut-patterns.tsv`, a row per rule and pattern at engine level, `circuits-vs-lut-README.txt` with the commands, the raw output `circuits-vs-lut-{gpu,cpu,engine}.txt` and the per-second CPU load `circuits-vs-lut-load.csv`; the index of embedded networks is emitted from the TSV by `emit_tables.py`; the paper's Table I by `research/paper2/table_circuits.py`).

*What decides.* Each rule was measured on its real patterns, up to six of several sizes (four on the GPU and the CPU core), from bench-xl, `research/patterns` and Golly's `Patterns`, those Golly takes over 5 s for 65,536 generations left out unless a rule had no other: 105 patterns for 51 rules (the 4 canonical circuits, the 38 candidate table and tree networks, the 4 MarBlocks ones keyed by their `@TREE`, and the 9 Life-like rules of the suite). 51 of the engine runs read Golly's install folder; the 44 files not yet in the repository were then copied to `research/patterns/golly-5.1/`, which later runs read. Three parts: the GPU's plain and shared-tile kernels on $4096^{2}$ cells, each pattern repeated over the grid, and uniform random states as the worst case, reported and never deciding; one CPU core on $1024^{2}$ cells, the compiled network, the adder tree or the interpreted network against the LUT or the tree cell by cell; and the engine on the CPU alone, 65,536 generations of each pattern, lookups on 2×2 base tiles against the compiled network on 8×8 (Life-like rules: the CPU tiles of 16×16 with the adder tree). The form of least geometric mean over the rule's patterns becomes the default. An engine run under 10 ms in every form does not count (49 of 113: the engine's overhead, not the rule's cost); a rule with no longer run is a tie. A tie, within 5 % on the GPU's kernels (strides of 0.2 s, best of three) or 20 % for whole engine runs, keeps the form that ran before: lookups on the CPU and the network on the GPU for the table networks, the canonical circuits their own, Life-like rules the adder tree. The GPU decides on both kernels together: the plain kernel alone is bound by memory for Life-like rules (every form 1.44e12 cell-updates/s), and the largest networks lose the shared-tile kernel's occupancy (Devore 1.33× on the plain kernel and 0.59× on the shared-tile one, Perrier 1.19× and 0.44×). Timing: 800, 398, 148 and 1,069 s, the display held on, the timer at 1 ms, the other sessions holding their builds; the CPU load averaged 45 %, most of it the engine's own threads.

*Correctness.* Every form agreed with every other after 8 generations on the GPU and 4 on the CPU core, on every content; at engine level the final states of all forms were equal, and equal to Golly 5.1's (bench-xl's cache) wherever it had them. `rule::tests::table_circuits` checks every index entry, exhaustively up to $2^{26}$ neighbourhoods (MarBlocks-7-rep has $4.0 \cdot 10^{7}$) and on $2^{26}$ random ones beyond, Life-like networks on all 512. The suite found two old overflows, fixed: a node's side past level 31 (now `u32::MAX`) and `Rect::area` past $2^{64}$ (now saturating, `bbox_cells` in `f64`).

*Results.* On the GPU the network outran the LUT or tree kernel for 33 of the 38 candidates, up to 40× (Blocks_and_Walls; 1,279× on its shared-tile kernel alone), and lost for the five largest, Devore 0.88×, Perrier 0.72×, Tempesti 0.32×, WWEJ3 0.17× and MarBlocks5-OT-2x2-minimal 0.18×; the canonical circuits 4.2 to 7.6×; for Life-like rules the compiled networks tie the adder tree for B3/S23 (0.98) and outrun it by 6 to 16 % for B36/S23, B3678/S34678 and B1357/S1357. On the CPU, at engine level, the network outran the lookups beyond the noise for 5 of the 38 (MarBlocks-3-rep 13.5×, MarBlocks-5-rep 15.6×, HPP 9.1×, Circle 2.4×, LifeHistory 1.8×) and the canonical circuits by 1.2 to 1.9× (Hutton32 1.18×, a tie that keeps its circuit); it lost by 1.3 to 5.9× for 18 (Codd, Codd2, CompParticles, Devore, Evoloop-finite, Langtons-Loops, MarBlocks-7-rep, MarBlocks3-OT, MarBlocks5-OT, Perrier, Tempesti, WireWorldMarked, the five worms, WWEJ3), tied within 20 % for 4 (Banks-II, Banks-IV, Byl-Loop, WireWorld), ran under 10 ms only for 7 (Banks-I, Banks-III, Blocks_and_Walls, Chou-Reggia-1 and -2, Particles, SimpleParticles) and had no usable run for 4 (Evoloop and SDSR-Loop, both forms over 120 s; MRM and Worm-complement, no pattern). Life-like rules keep the adder tree on the CPU, 1.2 to 2.2× ahead of the compiled network: the adder is inlined into the tiles, a compiled network is called through a pointer. On one core the compiled networks ran 1.5 to 28× faster than interpreted and 2.4× (MarBlocks5-OT) to 64× (WireWorld) faster than the LUT or tree cell by cell; at engine level that gain mostly vanishes because the HashLife recursion won both configurations (the worms' network runs aside, which the CPU tiles won) and evaluates the rule only on the windows its memo misses, 4×4 cells on 2×2 base tiles, of which sparse, repeating content has few distinct ones, against 16×16 cells stepped four generations on 8×8 tiles; the share of a run spent there was not measured. Content moves the ratio far (HPP's patterns from 0.93 to over 89, B3/S23's network against its LUT from 0.64 to 1.78, both on runs of 10 ms or more). The runs from uniform random states are no worst case for the kernels: the per-core leaf kernel, like the engine's, skips every 64-cell word whose 3×3 neighbourhood of words is all zero, and the grid steps on through the timed strides without being reset. So soups that collapse run faster: MarBlocks5-OT falls from 52,000 cells to 1,206 after one generation and to none by generation 64 (16× faster than on its pattern), MarBlocks3-OT to none by generation 64 (2×), WWEJ3 to 40 cells (3×). Evoloop and SDSR-Loop keep about 1.4 % of their cells live, spread so that hardly a word escapes, where their repeated patterns leave empty margins to skip (3× slower). The other 36 of 44 networks ran within 15 % of their rate on real patterns (populations from `run.exe` at 1, 64 and 1,024 generations, noted in the README).

*Count.* 40 compiled networks are embedded: the 4 canonical circuits, 33 table and tree networks (the 4 MarBlocks ones among them) and 3 Life-like networks (B36/S23, B3678/S34678, B1357/S1357). Not embedded, having lost on both platforms: Devore, Perrier, Tempesti, WWEJ3, MarBlocks5-OT-2x2-minimal, B3/S23's network and the 7 halves of the suite's B0 rules. Defaults: the network on the CPU for 9 rules (the 4 canonical and 5 tables), on the GPU for 40; the adder tree for the other 6 Life-like rules on both.

*Overrides.* The measurements set defaults only. Per universe, and so per rule: the form on each platform (`Config::cpu_form`, `gpu_form`, of `FormChoice::{Network, AdderTree, Lookups, Lut, RuleTree}`; `Config::network_on`; `Rule::with_forms`, with `Rule::forms()` reporting `cpu_set_by` and `gpu_set_by` as `Measured`, `Default` or `Caller`); `base_tile_log2`, `host_step_log2`, `step_log2`, `epoch_target`, `threads`, `regime`, `controller`; and `Config::tuning`: the racers (host, plain, gpu), `race_min_generations` (64), `gpu_race_generations` (64 to $2^{21}$), `host_solo` (1 ms), `plain_start` (an eighth), `incumbent_margin` (1.25), `challenger_share` (0.8), `gpu_tile_shape` (which sets $k$), `gpu_variant_trials`, `gpu_epoch_start` and `plain_cells` (`Auto`, `Tiles`, `Events`, `Off`), beside calibration, the GPU memo and shard sizes, the memory limit, cycle detection and the session's race pause. Still fixed in code: the lookup size thresholds (forcing `Lut` or `RuleTree` overrides them), the bounds of the base tile and its rule, the GPU's $k = 12$ variant, miss-path tile, dispatch limits and the thresholds of its variant trials and epoch sizes, the rules for racing again and for pins, the budgets of `run_for`, the chase's constants, the conditions for plain cells, the rates of the cost model, the memory ratios and the limits of cycle detection.

**Re-timing against Golly** (2026-12-07; logs and scripts in [`research/logs/2026-12-07/retime/`](research/logs/2026-12-07/retime/), whose `README.md` holds the details). The suite and all 512 cases of bench-xl were timed again on the build with the default forms by measurement, the gate order and pins and the per-universe tuning (`retime.ps1`: display held on, timer at 1 ms, the other sessions holding; Golly's times from the caches). Every compared final state equals Golly's. The suite: 56 of 56 faster in both configurations, medians 2.34× with the CPU alone and 3.01× with the GPU, 18 cases at 10× or more with the GPU. bench-xl: both programs finished 498 cases; GHL faster on 447 with the CPU alone (median 1.95×) and on 431 with the GPU (1.91×), 44 at 10× or more with the GPU; eleven finished by GHL alone, three by neither. The tables whose network became the CPU's default ran 0.41× their former time as a geometric mean (`HPP-demo.rle`, 4,096 generations: 273× Golly with the CPU alone). Section VIII of the paper and `fig_suite.svg`, `fig_bench_xl.svg` are drawn from these logs (`research/tools/fig_results.py`, whose bench-xl figure now lists the losses under Life-like rules by name).

*Single measurements.* Rules whose form did not change ran 7 to 13 % slower by group than the bench-xl of 2026-12-01, and a few cases far slower (`roth.mc`, B3/S23, 65,536 generations: 3.8×). An A/B of three builds on the six slowest cases and two controls (`ab/ab.py`, five interleaved rounds, the minimum per build) showed most of it to be noise of a single measurement: the re-time's own binary ran `roth.mc` in 0.038 s, not 0.143 s, and the other outliers 1.06 to 1.71× faster than recorded, the controls matching to 1 %; the 2026-12-01 build reproduced its old times to 0.85–1.02×. What is real: against 2026-12-01, 1.10× (CPU alone) and 1.08× (GPU) on the five Life-like cases and Langton's ant, 1.03× on the controls; of that, the commits since 2026-12-01 1.07× and 1.09× (Langton's ant 1.23×), the uncommitted changes 1.03× with the CPU alone and nothing with the GPU. The engine session traced the latter to code generation: the compiled-network arms inlined into the Life kernels grew `Win::run_avx2`'s stack frame past 4 KB (a `__chkstk` probe per call) and changed `Tiles::run_until`; moving them out of line (`#[inline(never)]` on `step_compiled` and a new `Compiled::eval_avx2`) is the fix: the floor's frame is 0x918 bytes without the probe, and `ab.py fix` measured the fixed build at HEAD's speed (1.008× with the CPU alone, 1.004× with the recursion alone, 0.96× the re-time's binary). The same batch timed the gate pins and native code on six 32-state circuit cases and Circle: without pins 0.97×, with `-C target-cpu=native` 0.97×, native without pins as native on the circuits and 0.97× native on Circle. In the build of that day the pins cost about 3 % rather than gain, their stack traffic moving 1 % where the gate-order harness saw 16 %; they were then dropped, and the networks emitted in the order of `order.tsv` (gate-order entry above). The paper reports the re-time as measured and names the A/B in its threats to validity (Section IX-C).

## 10. The first design: cost model, algorithm and measurements

Until 2026-11-29 `paper.md` described the first design of GHL: a cost model of memoized stepping in four measured rates, a memo floor set by it, a positional sweep over tile IDs and a level-synchronous miss path on the GPU, and an engine chosen per region and per universe. Sections 1 to 8 turned that design into the library, and Section 9 records what was built and measured. The paper now describes the algorithm as it stands (a race of the host's recursion, the CPU's tiles and events, and the GPU's active tiles). The first paper's overview figure, its Sections III to VII, its references and its Appendices A to C follow here, unchanged and with their numbering: Sections 1 to 9 cite them as Table N (§10), Section N (§10), Algorithm N (§10) and equation (N) (§10). Its own references to the paper's sections, tables and figures stay within this section.

![GPU HashLife (GHL) at a glance](research/figures/ghl_overview_first_design.svg)

*GHL at a glance.* The strip on top is the algorithm, and it defines the terms that the panels use: a universe held as a grid of tile IDs advances by one table probe per tile; a miss is resolved by the HashLife recursion, run in waves down to a memo floor; below the floor the rule is evaluated as a bit-sliced circuit. (1) Universes of the evaluation as cells, named by their pattern files, each with the share of its probes that miss, by generations run. (2) Below the floor: Hutton32b as its 367 gates, drawn from the netlist while it evaluates 32 cells of [`squares.rle`], and the adder tree of the Life kernel (Section IV-C). (3) Above the floor: `squares.rle` cut into 16×16 tiles, one sweep of the hit path with the results that its memo table lacked, one memo entry and the table itself (Sections IV-B and IV-D). (4) The miss path: the waves of one 64-generation step, the windows that a floor wave brute-forces, the depth per universe (the thresholds of Table XXXI) and the engine per region (Sections IV-E and IV-F). (5) The measured rates that set the floor (Section III) and the components' rates against Golly's (Table XI). Nothing in it is drawn by hand: `overview` runs the CPU reference engine on the patterns and [`ghl_diagram.py`] draws its output, the logged rates and the two gate networks, checking the circuit against the rule table on every cell of the frame it shows. GHL's components were measured separately (Table IX), so a mark at the right of each heading says how far that panel's content is built: a filled circle for what was measured on the GPU, a diamond for what the CPU reference engine ran, a dashed circle for what the cost model computes.

### III. Measured Cost Model

#### III-A. Platform

All figures were taken on an NVIDIA RTX 5060 Ti with 16 GB (driver 591.59, 448 GB/s, 32 MB L2), through wgpu 30 on Vulkan under Windows 11, with an Intel i5-6600K and 16 GB of RAM as host. Throughput is given throughout in cell-updates per second, cells × generations / s, where the cells are the pattern's bounding box. A universe composed of copies counts as one pattern and is measured as built at 16×16 tiles; tiled and random test grids count every cell. Padding that an engine adds (zero rings, tile alignment) is not counted, so two engines on the same workload are credited with the same cells and their rates compare directly. Where a pattern's speed is of interest, generations per second follow in parentheses. The replicator grows during a run; its rates are counted over its final bounding box and are therefore upper bounds. Empty cells inside the bounding box count too, so on sparse and idle universes, where memoization skips most of them, the rate is an effective one and can exceed the brute-force ceiling of $3.0 \cdot 10^{11}$; every such row states the cells it counts. Latency figures are given as time per generation.

#### III-B. Four rates

Let a *tile* of level $L$ be a block of $s \times s$ cells, $s = 2^L$. A $2s \times 2s$ window determines its central tile $s/2$ generations later. Call that a *tile-step*; it is worth

$$V_L = s^2 \cdot \frac{s}{2} = 2^{3L-1} \text{ cell-updates} \qquad (1)$$

A tile-step can be obtained by brute force (cost $V_L / R_B$), by a memo hit (cost $1/R_P$), or by a miss (a probe plus the work to compute and store the result). Table I lists the four rates that price these options.

**TABLE I.** Cost constants measured on the RTX 5060 Ti

| Constant | Value | Measured with |
|---|---|---|
| $R_B$, brute-force evaluation, byte-LUT kernel | $1.85 \cdot 10^{11}$ cell-updates/s | `gpu-brute` |
| $R_B$, brute-force evaluation, bit-plane circuit | $3.0 \cdot 10^{11}$ cell-updates/s | `gpu-bitslice` |
| $R_B$, brute-force evaluation, Life (one bit per cell) | $1.42 \cdot 10^{12}$ cell-updates/s | `gpu-life` |
| $R_P$, random 32-byte fetch, table ≤ 16 MiB | $3.4\text{–}3.5 \cdot 10^{10}$/s | `gpu-probe` |
| $R_P$, table of 32 MiB | $1.3 \cdot 10^{10}$/s | `gpu-probe` |
| $R_P$, table of 128 MiB … 8 GiB | **$3.7\text{–}4.1 \cdot 10^{9}$/s, flat** (median $3.7 \cdot 10^{9}$) | `gpu-probe` |
| $R_I$, concurrent find-or-insert (32-bit CAS) | $1.0\text{–}1.3 \cdot 10^{9}$/s ($4.9 \cdot 10^{8}$/s for the first batch) | `gpu-insert` |
| Dispatch chained inside one compute pass | 3.2–4.2 µs (typically 3.4), of which 1.0 µs recording on the CPU | `gpu-latency` |
| New compute pass | 49–97 µs | `gpu-latency` |
| Separate `queue.submit` | 150–490 µs | `gpu-latency` |
| Dispatch and 16-byte read-back to the CPU | 0.1–2.4 ms | `gpu-latency` |
| Miss-path wave of 16 dispatches, indirect dispatch (three passes) | 230–490 µs | `gpu-latency` |
| The same with wgpu's indirect-call validation removed | 130–165 µs | `gpu-latency` |
| The same at fixed capacity with early exit (one pass) | **50–55 µs** | `gpu-latency` |

Ranges in the latency rows span separate runs on different days; the pass, submit and read-back costs varied most.

The byte-LUT kernel (`gpu-brute`) looks up each cell's next state in the $2^{25}$-byte rule table. It stores four cells per `u32`, runs 8×8 workgroups on ping-pong buffers with a zero ring, and advances all generations of a submit inside one compute pass. On a grid of $1.7 \cdot 10^{8}$ cells it reaches $1.85 \cdot 10^{11}$ (371 GB/s, 83 % of the bus's 448 GB/s); workgroup shape (8×8 to 64×4) changes this by less than 1 % and the DX12 backend by 2 %. The bit-plane kernel of Section IV-C reaches $3.0 \cdot 10^{11}$ at 1.25 bytes of traffic per cell-update instead of 2.

The probe rate is the same from 128 MiB to 8 GiB: there is no address-translation cliff, so VRAM converts directly into memo capacity. wgpu caps one binding below 2 GiB, so large tables are sharded across bindings; `gpu-probe` runs 8 × 1 GiB this way at full speed.

#### III-C. The exchange rate

The ratio

$$\rho = \frac{R_B}{R_P} \qquad (2)$$

is the number of cell-updates that cost as much as one probe. The probe rate does not depend on the rule; the brute-force rate does, through the number of states and the kernel. With the median out-of-cache probe rate, $\rho$ is about 50 for the 32-state byte-LUT kernel, 82 for the 32-state bit-plane kernel and 380 for the bit-sliced Life kernel, which moves one bit per cell instead of five (Section IV-C); it is 5.0 for the byte-LUT kernel when the table fits L2. A memo level can pay only if $V_L > \rho$, and pays well only if $V_L \gg \rho$; Table II gives the best possible gain of a hit over brute force. For the 32-state rule the result of an 8×8 window is worth less than the probe that finds it and that of a 16×16 window three to five probes; for Life, whose $\rho$ is five to eight times larger, the same holds one level up, for windows of 16×16 and 32×32. The memo floor of a rule follows its $\rho$ (Section IV-F).

**TABLE II.** Value of a tile-step and best possible gain of a memo hit, $V_L / \rho$

| Tile | Window that yields it | Generations | $V_L$ | $V_L / \rho$, 32 states, byte LUT ($\rho = 50$) | $V_L / \rho$, 32 states, bit-planes ($\rho = 82$) | $V_L / \rho$, Life ($\rho = 380$) |
|---|---|---|---|---|---|---|
| 4×4 | 8×8 | 2 | 32 | 0.64× | 0.39× | 0.084× |
| 8×8 | 16×16 | 4 | 256 | **5.1×** | **3.1×** | 0.67× |
| 16×16 | 32×32 | 8 | 2,048 | 41× | 25× | **5.4×** |
| 32×32 | 64×64 | 16 | 16,384 | 330× | 200× | 43× |
| 64×64 | 128×128 | 32 | 131,072 | 2,600× | 1,600× | 345× |

Bold: the smallest window whose result is worth more than a probe, which is the rule's memo floor (Section IV-A).

On a CPU core the ratio comes out similar ($R_B \approx 3\text{–}4 \cdot 10^{8}$ with a table, $R_P \approx 10^{7}$ out of cache, assumed from a memory latency of about 100 ns rather than measured, $\rho \approx 30\text{–}60$) and rises to a few hundred with bit-sliced evaluation (Section VI-H). Golly's bottom memo entry is worth $V = 4$, an order of magnitude below $\rho$. That costs nothing while everything hits and a great deal when content is new.

#### III-D. Memory per memoized cell-update

A Golly node is 48 B and covers four cell-updates at the bottom level; summed over levels, novel content costs about 13.7 B per cell-update. A tile-level memo entry is 32 B (four key IDs, a value, padding) and covers $V_L$ cell-updates; a new 16×16 tile adds 160 B of content at 5 bits per cell.

**TABLE III.** Memory per novel cell-update

| Scheme | Bytes per novel cell-update | One period of [`lotr1.ANSI-1M`] ($5 \cdot 10^{9}$ cell-updates) |
|---|---|---|
| Golly [`ghashbase`] | 13.7 | ≈ 70 GB |
| Memo at 16×16 tiles, entry only | 0.016 | 79 MB |
| Memo at 16×16 tiles, every result tile new | 0.094 | 473 MB |
| Memo at 32×32 tiles, entry only | 0.002 | 20 MB, over the two periods that 32×32 tiles take to learn |

By this model the ROM's period would need about 70 GB in Golly; measured, Golly fills 3.7 GiB within its first minute on the ROM and reaches its 8 GB limit just past the first period (Section VI-A). At a coarser grain the whole period fits a tenth of the GPU's memory. Tables are filled to at most 50 % (Table VI), so an entry occupies 64 B of VRAM. At 16×16 tiles a 16 GB card then holds about $2.5 \cdot 10^{8}$ entries ($5 \cdot 10^{11}$ cell-updates) when result tiles recur, or $7 \cdot 10^{7}$ ($1.5 \cdot 10^{11}$ cell-updates) when every result tile is new.

#### III-E. The speedup law

With miss rate $\mu_L$ (fraction of tile-steps not found) and a miss costing $\kappa$ times the brute-force price of a tile-step, the speedup of memoized stepping over brute force is

$$S_L = \frac{1}{\rho / V_L + \kappa \mu_L} \qquad (3)$$

Memoization at level $L$ wins while $\mu_L < (1 - \rho/V_L)/\kappa$. For a miss that evaluates the whole $2s \times 2s$ window plus two inserts, $\kappa \approx 4.5$ at $L = 4$ and the break-even miss rate is about 22 %; evaluating contiguous misses as one region with a halo approaches $\kappa \approx 1.1$ and break-even near 89 %.

Table IV gives $\mu_L$ for the flat tile automaton of Section IV-D on the 32-state patterns, measured over the second half of each run so that start-up transients are excluded.

**TABLE IV.** Miss rate $\mu_L$ of the flat tile automaton by tile size

| Pattern | 8×8 | 16×16 | 32×32 | 64×64 | 128×128 |
|---|---|---|---|---|---|
| [`advanced counter v2`] (262 k gens; period 513,024) | 0.41 % | 1.70 % | 5.4 % | 9.4 % | 12.2 % |
| [`32x32 movie`], playing | | 0.16 % | | | |
| [`16x16 movie`] | | 0.12 % | 0.56 % | | |
| [`Segmented ROM (256k)`] | | 0.07 % | 0.59 % | | |
| [`component-basis`] | | 0.09 % | 0.64 % | | |
| [`squares`] | | 3.5 % | 7.0 % | | |
| [`chaotic`] | 10.5 % | 25.5 % | 34.9 % | | |
| [`lotr1.*`] ROMs | | 96 % for 528 gens, then 0 | 0 after 1,056 gens | | |
| [serial] and [parallel] displays, [demultiplexer], [`cpu`], [`BIN2BCD`] (idle) | | 0 | 0 | | |

The counter never repeats a global state within the run, yet 98.3 % of its 16×16 tile-steps are repeats. Inside the recursion a window is requested only when its parent missed. Table V gives the conditional miss rate per window size: of the windows requested because their parent missed, the fraction that missed too.

**TABLE V.** Conditional miss rate per window size (32-state patterns, 8×8 base tiles)

| Window | [ROM][lotr1.PPMd-244K.rle], first 512 gens | [counter] | [`chaotic`] | [`32x32 movie`] | [`squares`] |
|---|---|---|---|---|---|
| 16×16 | 51 % | 21 % | 31 % | 33 % | 29 % |
| 32×32 | 99.7 % | 29 % | 57 % | 38 % | 35 % |
| 64×64 | 99.8 % | 36 % | 90 % | 45 % | 36 % |
| 128×128 | 99.9 % | 39 % | 93 % | 65 % | 51 % |
| 256×256 | 99.5 % | 45 % | 89 % | 74 % | 55 % |
| Live cells in bounding box | 86 % | 64 % | 80 % | 77 % | 35 % |

Four of the five patterns are equally dense and want opposite treatment. The counter and `squares` miss 21–55 % at every scale, so every level earns its keep; `chaotic` and the movie climb to 57–93 % and 65–74 % at the largest windows. The ROM, while it is new, misses everything above 16×16: no tile size helps until the whole period has been seen, after which the largest tiles hit too. **The signal that selects an engine is novelty, not density.**

### IV. The GHL Algorithm

#### IV-A. Overview

GHL applies to every rule that Golly's HashLife family runs [\[2\]]: a deterministic transition function of a radius-1 neighbourhood (Moore, von Neumann, hexagonal or one-dimensional) over at most 256 states, given in B/S notation, as a rule table or as a rule tree. Two properties make HashLife's recursion independent of the rule, and GHL keeps both: for every radius-1 neighbourhood a $2s \times 2s$ window determines its central $s \times s$ tile $s/2$ generations later, and above the base tiles every memo key is a tuple of tile IDs. What depends on the rule is the brute-force engine below the floor and, through its rate, the floor itself. A cell occupies as many bit-planes as its states need bits: one for Life, five for Hutton32b. As in Golly's HashLife, a block of state 0 must stay state 0; Golly runs a rule in which an empty neighbourhood gives birth (B0) as one or two rules without B0, alternated between even and odd generations [\[2\]], and GHL inherits that conversion.

GHL is HashLife with five changes, each forced by a measurement of Section III:

1. **A memo floor set by the rule.** Windows below the floor are never memoized; a missed floor window is brute-forced. The floor is the smallest window whose result is worth more than the probe that finds it (Table II): the 16×16 window for Hutton32b, worth 3.2 probes at the bit-plane rate where the 8×8 window is worth 0.40, and the 32×32 window for Life, worth 5.4 where the 16×16 window is worth 0.67. The sweep on top starts at tiles of the floor's side, where a hit is worth 26 and 43 probes. The operation-count model confirms both floors (Section VI-G).
2. **A bit-sliced brute-force engine.** Below the floor, cells are stepped as bit-planes by a network of the rule's logic, at the same rate on any content (Section IV-C).
3. **A level-synchronous schedule.** The recursion runs level by level, one data-parallel wave per level, so that every stage is a GPU dispatch over a batch (Section IV-E).
4. **A positional sweep on top.** The top level is a flat array of tile IDs stepped as a tile automaton: one gather and one probe per tile (Section IV-D).
5. **Choice by novelty and active area.** Per region, the engine follows novelty (Table V); per universe, the depth follows the active area, because dispatch latency is paid once per generation by the whole universe (Section IV-F).

Algorithm 1 is the whole method; Algorithms 2 and 3 are its two non-trivial steps.

```
Algorithm 1  GHL: advance a universe          [B] built and measured on the GPU  [C] on the CPU only
                                              [M] model only  [-] specified, not built
Input: a rule R; the universe as hash-consed base tiles (8x8 cells for Hutton32b, 16x16 for Life); tables in VRAM
 0  K <- the bit-sliced engine of R [B]; f_R <- the floor that rho of K sets (Table II) [M]
 1  for each epoch (a fixed number of waves, all inside one compute pass per frame):
 2      A <- live cells in active blocks
 3      if A < A1:                                    # dispatch latency dominates
 4          run the fastest of {host HashLife recursion [C], shared-tile kernel (k = 16) [B],
            plain bit-plane kernel [B]}; time the others again with exponential back-off [-]
 5      else:                                         # throughput dominates
 6          f <- f_R one level coarser if A < A2, else f_R        # universe-wide floor [M]
 7          for each wave of the epoch:
 8              HitSweep(top level s, active blocks)  # one gather + one probe per tile [B]
 9              Solve(misses of the sweep, floor f)   # Algorithm 2 [C]
10              step regions in plain-cells mode as cells under a region-level memo [M]
11          Controller(regions)                       # Algorithm 3 [M]
12          raise s while its hit rate stays above 40 %; lower it when it stops paying [M]
13      hash the ID grid (global cycles); rebuild tables past their load limit [-]
```

```
Algorithm 2  Solve(l, Q): level-synchronous HashLife with a memo floor
Input: level l, batch Q of distinct windows; every step is one dispatch at fixed capacity
 1  M <- windows of Q whose probe misses
 2  if l is the floor f:
 3      expand M into an atlas; step it by brute force on bit-planes; intern the centres
 4  else:
 5      S1 <- distinct nine overlapping sub-windows of each m in M;      Solve(l-1, S1)
 6      S2 <- distinct four windows built from those nine results;       Solve(l-1, S2)
 7      result(m) <- the node of the four results
 8  insert (M, results) with the claim protocol; commit; re-probe the missed positions
    on overflow of a fixed capacity: leave a sentinel, replay the wave with a larger one
```

```
Algorithm 3  Controller: engine per region (run at 16-generation steps, regions of 64x64 to 1024x1024)
 1  start every region at the floor f
 2  coarser alternatives: price them from the region's own statistics (requests and misses
    above a level do not depend on what happens below it); switch when 15 % cheaper
 3  finer alternatives: subdivide one floor miss in sixteen and price the result
 4  from plain cells: a two-step trial of f at most every 16 steps, the interval doubling
    up to 256 steps while trials fail
```

Fig. 1 shows the tile automaton that the sweep steps; Table VI the data it keeps on the GPU; Table VIII every parameter and the measurement that sets it.

```
phase A (tiles at k*s)          phase B (tiles at k*s + s/2)        phase A
+----+----+----+                    +----+----+                 +----+----+----+
| a  | b  | c  |   R(a,b,d,e) ->    | p  | q  |                 |    |    |    |
+----+----+----+   R(b,c,e,f) ->    +----+----+  R(p,q,r,t) ->  |    | e' |    |   e' = e after s generations
| d  | e  | f  |   ...              | r  | t  |                 |    |    |    |
+----+----+----+                    +----+----+                 +----+----+----+
| g  | h  | i  |
+----+----+----+
```

**Fig. 1.** The positional sweep. Each tile-step maps four tile IDs to the ID of the centred tile $s/2$ generations later; two alternating phases bring the lattice back.

#### IV-B. Data in VRAM

**TABLE VI.** Data structures in VRAM

| Structure | Layout | Size |
|---|---|---|
| ID grids A, B | one `u32` per tile of the sweep level, two phases | 4 B per 256 cells at 16×16 tiles |
| Memo table per level | open addressing, linear probing; 32 B entries: four key IDs, value, spare | $2 \cdot 10^{8}$ slots in 6.4 GB, filled to at most 50 % |
| Claim words | one `atomic<u32>` per slot | 4 B per slot |
| Tile store | base tiles as bit-planes, indexed by tile ID | 40 B per distinct 8×8 Hutton32b tile, 32 B per 16×16 Life tile |
| Active-block list | origins of blocks that are not known to be empty | a few words per block |
| Atlas | scratch bit-plane grid for windows being brute-forced | sized to the miss batch |

A node's ID is its slot index, so there is no separate allocator and the children of an ID are a direct read. Entries never move; reclaiming space is a rebuild. A 100k × 100k universe is 151 MiB per ID buffer at 16×16 tiles, where a byte per cell would need 10 GB.

#### IV-C. Brute-force engine: the rule as a bit-sliced network

The engine is the fastest of three forms, each equal to the rule on every neighbourhood. *Outer-totalistic two-state rules* (Life-like, in B/S notation) depend only on the centre and the number of live neighbours: a carry-save adder tree of 26 two-input operations adds the eight neighbour bits of 32 cells into a four-bit count, and the B and S sets are decoded from it. *A rule given as a table* becomes a bit-sliced circuit [\[28\]]: one started by hand from the rule's structure has 367 gates for Hutton32b, and Section VI-I compiles circuits from tables without that start, the one of Hutton32b with fewer gates. *Where no circuit is available*, a kernel looks the table up directly when its entries fit in memory ($2^{25}$ bytes for 32 states on the von Neumann neighbourhood), or walks Golly's rule tree with one dependent load per neighbour; the byte-LUT kernel of Section III-B is this form for the Hutton32 rules, and a tree kernel was not built.

For Life the network needs one plane. An invocation loads the word of 32 cells and the eight words around it, forms the eight neighbour words with shifts, and evaluates the adder tree and the decode, about 60 operations for 32 cells. It moves 2 bits per cell-update instead of 10 and reaches $1.42 \cdot 10^{12}$ cell-updates/s on large grids (Section VI-C).

For Hutton32b the rule tells apart 15 classes of states per neighbour and 29 for the centre. Starting from a network written by hand from the rule's structure (473 gates), global resubstitution with observability don't-cares, ABC rewriting scripts [\[29\]] run through Yosys, and an inverter placement solved as MaxSAT reduce canonical Hutton32b to **367 gates** (165 AND, 137 OR and 14 XOR gates with two inputs, and 51 NOT; depth 25), reached after 24 minutes of a 25-minute optimisation budget. Every intermediate network was kept only if it agreed with the table on all $2^{25}$ entries; the final netlist, its WGSL emission and its Rust emission were each checked exhaustively, after a deliberately corrupted gate was confirmed to be caught. The network is not proven minimal.

Applied to bit-planes, the gates update 32 cells per operation. A cell is five bits in five `u32` words, one per bit; an invocation loads its group and the groups above and below, forms the east and west neighbours of each plane with two shifts and an OR, evaluates the network and stores five words. Table VII compares this form with the alternatives.

**TABLE VII.** Three ways to evaluate the rule without the $2^{25}$-byte LUT

| Form | What it is | Cost per cell-update | Measured |
|---|---|---|---|
| A. Scalar | the 25-bit neighbourhood in one register; a straight-line program yields the 5 output bits | 364 32-bit operations | CPU: $1.5\text{–}2.5 \cdot 10^{7}$/s; the LUT does $3.3\text{–}6.0 \cdot 10^{8}$ on a real pattern |
| B. Bit-sliced | the same network; every operand holds one bit of 32, 64 or 256 cells | 12.4 operations per cell at 32 bits | GPU: $3.0 \cdot 10^{11}$/s; CPU: $0.9\text{–}4.5 \cdot 10^{9}$/s |
| C. Small tables | the table factored through class codes, `T5[Tn[c,n] + Te[c,e] + Ts[c,s] + Tw[c,w]]` | 5 loads from 14,971 B | CPU: $2.6\text{–}4.5 \cdot 10^{8}$/s |

Form A loses to the table by 2.5–34×; it pays only when the other bits of every register carry other cells, which is form B. Form C fits an L1 cache but is still 3–10× slower than bit-planes on the CPU. A one-table variant with a 21-bit class index (2 MiB) was measured on the GPU at $4.2 \cdot 10^{10}\text{–}1.3 \cdot 10^{11}$/s, and a four-load chain of 10,592 B was sized but not built.

GHL uses the network of either rule in two kernels. The **plain kernel** steps the grid once per dispatch with 8×8 workgroups. The **shared-tile kernel** gives a workgroup a tile of bit-plane words plus a halo of $k$ rows, loads it into workgroup-shared memory and steps it $k$ generations with one evaluation per thread per generation and a barrier between generations; $k$ is limited to 32 by the one-word halo.

#### IV-D. Hit path: the positional sweep

Hash-consing gives every distinct tile a small integer ID. The memoized map

$$R_L : (\mathrm{ID}_{nw}, \mathrm{ID}_{ne}, \mathrm{ID}_{sw}, \mathrm{ID}_{se}) \mapsto \mathrm{ID}_{c} \qquad (4)$$

where $\mathrm{ID}_{c}$ is the centred tile $s/2$ generations later, is itself a cellular automaton over tile IDs with a 2×2 neighbourhood on a lattice that shifts by half a tile each step (Fig. 1). Simulating the original automaton for $s/2$ generations is one gather of four IDs and one probe per tile, independent of $L$. Every window is evaluated once per sweep, so the overlap that costs HashLife thirteen sub-calls for eight results' worth of work is shared for free, and nothing above the sweep level is hashed.

The hit path is one dispatch per sweep with no atomics, because inserts happen in separate dispatches. A sweep of $n_d$ chained dispatches advancing $2^{L-1}$ generations costs at least $n_d \cdot 3.4\ \mu\text{s} / 2^{L-1}$ per generation, however small the universe: 0.42 µs for a hit-only sweep at 16×16 tiles.

For sparse universes the sweep runs over a list of active blocks. The key of four empty tiles maps to the empty tile, so a block that is empty with an empty one-block border stays empty and is skipped exactly; a block joins the list when a border tile of a neighbour becomes non-empty.

#### IV-E. Miss path: level-synchronous recursion

Algorithm 2 is HashLife's recursion in breadth-first order: instead of descending depth-first, each level processes one batch of distinct nodes per wave. With floor $a$ the bottom result advances $2^{a-1}$ generations, so $T$ generations need $T / 2^{a-1}$ dependent waves unless a higher level hits; batches inside a wave are parallel and waves are not. Fixed cost per wave therefore bounds every pattern whose misses are few but constant, and a handful of nodes per wave is cheaper on the host CPU, where a wave costs microseconds and no dispatch. Algorithm 1 accounts for both: it runs the recursion on the host when that is faster (line 4).

A missed window is resolved entirely on the GPU:

* **Deduplicate and claim.** WGSL has only 32-bit compare-exchange, so a 128-bit key cannot be installed atomically. Each slot has a claim word that is 0 (empty), $j+1$ (claimed in this batch by element $j$) or has bit 31 set (committed earlier). A thread that finds a slot claimed by element $t$ compares against element $t$'s key read from the immutable batch input, never from the table; committed slots are immutable and compared in place; a second dispatch marks the batch's claims committed. One dispatch resolves a whole batch without locks.
* **Expand, evaluate, intern.** Each distinct missing key copies its four tiles into a $2s \times 2s$ window of the atlas, the brute-force engine advances the atlas $s/2$ generations (garbage from a neighbouring window travels one cell per generation and cannot reach the central tile), and the central tile is hash-consed by content with the same claim protocol.
* **Publish.** The result ID is written into the memo entry and the missed positions are re-probed.

The number of misses, and then of distinct misses, is known only on the GPU. GHL does not size dispatches indirectly, which costs 260–490 µs per wave in wgpu (Table I). Every stage is dispatched for a fixed capacity taken from stale, asynchronously read miss counters, and invocations beyond the live count return at once: a wave of 16 dispatches then costs 51–55 µs, and an idle 64-thread workgroup costs about 1 ns once the 3.2 µs fixed cost of a dispatch is paid. A wave that overflows its capacity leaves a sentinel in the affected tiles and is replayed from the last snapshot with a larger capacity. The CPU never sits in the per-wave path.

#### IV-F. Choosing tile size, floor and engine

*Sweep tile.* A level that never hits adds one failed probe and one insert per eight tile-steps below it, at most $1/7$ over all higher levels together. With $p$ and $\iota$ the prices of a probe and an insert, a level pays for itself once its hit rate exceeds

$$h^{*} = \frac{p + \iota}{8p + \iota} \qquad (5)$$

about 40 %. GHL raises the sweep tile while its hit rate stays above that. Each level takes twice as long to learn as the one below: a tile of side $2^L$ sees the same content again only after $\mathrm{lcm}(528, 2^L)$ generations on the ROM.

*Floor.* Brute-forcing large isolated windows is the worst choice everywhere: each carries its own halo and the recursion asks for thirteen of them where eight would tile the result. Below 16×16 windows hashing costs more than the cells: an 8×8 window is 0.7 ns of brute force and 3.5 ns of bookkeeping. For Hutton32b GHL therefore stores 8×8 base tiles and brute-forces missed 16×16 windows (F16); Table XXIII gives the measurements. The floor of a rule follows its $\rho$. For Life, with $\rho$ about 380, GHL stores 16×16 base tiles and brute-forces missed 32×32 windows (F32): priced at the Life kernel's rate, a Life soup runs fastest at F64 and the recurring Unit Life Cell at F16, and F32 is within 15 % of the best on both (Table XXIV).

*Engine per region.* The recursion is already a per-window switch between memo and brute force: a window that hits costs a probe, one that misses at the floor is brute-forced. A second engine pays only where content is new at every scale below the region: plain cells stepped per region, with memo only above the region. A region must be at least four times the step, because a window yields its centre a quarter of its side later. The region model of Section VI-G gives the rest for any rule of the family. A stepped region costs $q$ times its cell-updates (7), and $q$ depends on the rule through $\rho$ alone and is the same for every rule once region and step are counted in base tiles. The cells that plain cells step grow with the region (8), so at a given step the region is the smallest the step admits, four steps wide. The step follows (9): one base tile's side, 8 generations for Hutton32b and 16 for Life, while periodic content is new, because a step that does not divide a period multiplies the learning time, and two to eight base tiles' sides where the memo engine carries the universe (Table XXX). Plain cells belong in the regions where a floor run prices them lower. Algorithm 3, the controller that was built and run at 16-generation steps, does not choose that well yet: it enters plain cells on sustained novelty at 32×32 windows and above and leaves them lazily, and against the choice per region made in hindsight it is 49–55 % dearer on Hutton32b and loses to the uniform floor on Life, where it is switched off (Tables XXVII, XXVIII, XXIX); the engine per universe (Algorithm 1) is unaffected. Two simpler controllers failed and shaped it (Section VI-G): experiments must jump to a depth where being wrong is cheap, and the evidence for finer depths must be sampled, not obtained by whole-step trials.

*Depth per universe.* A missed floor window needs about seven dispatches plus one per brute-forced generation, and the levels above add about five per floor wave. Latency is global: one region at a shallow floor makes the whole universe pay that floor's dispatches. GHL therefore chooses the universe-wide floor $f$ that minimises

$$C(f) = L(f) + \sum_{r} w_r(f) \qquad (6)$$

with $L(f)$ the dispatch latency per generation at floor $f$ and $w_r(f)$ the work of region $r$; regions may only go coarser than $f$. With the counter's measured work per region this gives the thresholds $A_1$ and $A_2$ of Algorithm 1 (Table XXXI).

**TABLE VIII.** Parameters of GHL and the measurements that set them

| Parameter | Value | Set by |
|---|---|---|
| Base tile | half the floor: 8×8 cells in five bit-planes (Hutton32b), 16×16 cells in one (Life) | floors (Tables XXIII, XXIV) |
| Memo floor | Hutton32b: 16×16 windows (F16), 32×32 (F32) for mid-sized active areas; Life: F32 | $V_L / \rho$ (Table II), floors (Table XXIII), depth (Table XXXI) |
| Brute-force engine | Hutton32b: 367-gate circuit on five bit-planes; Life: adder tree on one plane | Tables XIII, XIV, XVI |
| Generations per dispatch on small grids | $k = 16$ in a shared tile | Tables XIII, XVI |
| Sweep tile | start at 16×16; raise while the hit rate exceeds 40 % | (5), Tables XVII, XIX |
| Step | one base tile's side while periodic content is new: 8 generations (Hutton32b), 16 (Life); two to eight where the memo engine carries the universe | (9), Tables XXV, XXX |
| Engine region | four steps wide, the smallest a step admits: 32×32 cells at 8-generation steps (Hutton32b), 64×64 at 16 (Life); plain cells where a floor run prices them lower. Algorithm 3 as built: 16-generation steps, entry on sustained novelty at ≥ 32×32 windows; switched off for Life | region ≥ 4 × step; (7)–(9); Tables V, XXV, XXVI, XXVII, XXVIII, XXIX, XXX |
| $A_1$: below it, no memo | Hutton32b: $\approx 1.0 \cdot 10^{6}$ active cells | Table XXXI |
| $A_2$: F32 between $A_1$ and $A_2$, F16 above | Hutton32b: $\approx 1.3 \cdot 10^{7}$ active cells; for another rule both follow from (6) and its work per region | Table XXXI |
| Miss-path dispatch | fixed capacity with early exit, one pass, ≈ 54 µs per 16-dispatch wave | Table I |
| Memo entries | 32 B, open addressing; tables sharded across bindings below 2 GiB | Table I |

#### IV-G. Exactness

Keys are compared in full and tiles by content. There is no probabilistic hashing anywhere, and the result of every engine is bit-identical to per-cell stepping. IDs are canonical, so two ID grids are equal exactly when the universes are; a hash of the grid taken every epoch detects a globally periodic universe. The memo is a cache: dropping it, for instance when a table is rebuilt from the entries reachable from the current grids, costs a relearning transient and never correctness.

### V. Evaluation Methodology

#### V-A. Baseline

The state-of-the-art baseline is Golly 5.1's command-line `bgolly` without rendering, with an 8 GB memory limit (`-M 8000`) on a 16 GB host. Each pattern is run at one to seven step sizes, and the step size with the best median rate is reported; every ratio uses that figure. Golly 5.1 is the official 64-bit Windows release of November 2026, built from branch `master` of Golly's repository [\[2\]]. The release is not tagged and its build commit is not recorded, but Golly's source is the same in every commit from 9a7079a8 ("updated version to 5.1", 2026-11-06) to 53bdb74e (2026-11-15), the head of `master`; the commits in between change only patterns and the change log. All references to Golly's source are to commit 53bdb74e. Life patterns run under Golly's two-state HashLife (`-a HashLife`) and, as a non-memoizing baseline, its QuickLife. Hutton32b patterns run under RuleLoader with the published [`Hutton32b.rule`][Hutton32b.rule] [\[4\]] and Hutton32 patterns under Golly's native JvN algorithm, which is equal to [`Hutton32.table`] [\[3\]] on all $2^{25}$ neighbourhoods (Appendix B). The published Hutton32b rule is an `@TABLE`; Section VI-A also reports Golly with the same rule as an `@TREE`. Load time is subtracted. The brute-force baselines are, for the 32-state rule, the byte-LUT GPU kernel of Section III-B and the bit-sliced circuit on all four cores of the host CPU (Section VI-H), and for Life Golly's QuickLife.

#### V-B. Patterns

*Life.* Ten patterns from Golly's pattern collection and random soups. The [Unit Life Cell] (511 × 511, period 5760) is a metacell that simulates one Life cell; it plays the part of the ROM as a large periodic pattern that is mostly empty space and signal paths. The [metapixel galaxy] is an array of OTCA metapixels, and [`ruler`], [`wedge-grow`], [`gotts-dots`], [`metacatacryst`], [`catacryst`], [`mosquito5`], [`jagged`] and [`totalperiodic`] are the growing, eventful patterns of Golly's HashLife folder. A soup is a square in which every cell is alive with probability ½, drawn from a fixed hash (`life-soup`); it is the dense chaotic case. All are listed in [`README.md`].

*Hutton32 and Hutton32b.* Fifteen patterns of the Hutton32-Computer collection and two further 8-bit counters, a [Hutton32b counter] of the same size as `advanced counter v2` (191×197) and a [Hutton32 counter] (633×449) that is tiled into the large brute-force grids, all listed with their rules and bounding boxes in [`README.md`]: an 8-bit counter ([`advanced counter v2`], 191×197, period 513,024), an active display ([`squares`], 650×423), a chaotic circuit ([`chaotic`], 151×132), two circulating ROMs ([`lotr1.ANSI-1M`], 3095×3059, and [`lotr1.PPMd-244K`], 1548×1461, period 528), circuits that are idle most of the time ([serial] and [parallel] displays, a [segmented ROM], a [demultiplexer], two movies, [16×16] and [32×32], a [CPU], a [BCD converter], a [component sheet]) and Tim Hutton's [replicator], which grows to 6813×6691. Large universes are built from phase-shifted copies, so that no two large blocks are equal at the same moment. Copies are placed at whole-tile offsets, so one learned period of a pattern covers every copy; Section VI-D measures copies at arbitrary cell offsets. The sparse universe's list of active blocks is fixed when the universe is built, so the activation of new blocks described in Section IV-D is not exercised.

#### V-C. Verification

Every GPU throughput figure was followed by a read-back and a cell-exact or tile-exact comparison with the CPU. The CPU reference engine agrees with per-cell stepping in 22 configurations and with Golly (same population, bounding box and content hash) on 12 Hutton32 and Hutton32b patterns and 10 Life patterns after 16,384 to $2^{24}$ generations, and on two sparse universes after 16,384 generations. The Life kernel on the GPU ends a 2048 × 2048 soup in Golly's state after 4096 generations. The harness's CPU rule implementation and the circuit equal the canonical rule tables on all $2^{25}$ neighbourhoods (Appendix B).

#### V-D. Repetitions and timing

Every GPU rate in Section VI is the median of five timed runs that follow one untimed warm-up run in the same process, with the five runs' range given where it matters; each run restarts from the same initial state, and the verification checks the last one. Golly rates are medians of three runs per step size, with Golly's load time subtracted, and its peak working set is recorded. In the head-to-head of Section VI-F both programs are run, without writing output, until the runs add up to at least a second (at most five runs), and the median is reported; the final states come from a separate untimed run. All runs were made one at a time on an otherwise idle machine. The timed region of a GPU run covers recording, submission and execution of its commands; for a chained dispatch, recording takes 1.0 µs of the 3.2 µs it costs. Golly's runs on the ROM are bounded at 60 s per step size and report the generations reached; a longer run is reported separately. Raw logs of every run are in [`logs/`].

#### V-E. Implementation status and evidence classes

GHL is not yet one program. Table IX lists where each component runs in this evaluation. Results are labelled accordingly: **GPU** (measured on the GPU and verified), **CPU** (the same algorithm measured on the CPU reference engine) and **model** (operation counts of the reference engine priced with the constants of Table I).

**TABLE IX.** Implementation status of GHL's components

| Component | Status | Evidence |
|---|---|---|
| Plain and shared-tile bit-sliced kernels, Hutton32b and Life | built, GPU | GPU |
| Compiler from rule tables to circuits ([`ruletable2netlist`]) | built; its circuits of Hutton32b and Hutton32 run on the plain kernel | GPU |
| Positional hit-path sweep (dense) and active-block sweep (sparse) | built, GPU; table learned on the CPU; active-block list fixed, block activation not built | GPU |
| Claim protocol for find-or-insert | built, GPU benchmark | GPU |
| Fixed-capacity 16-dispatch wave | built as a benchmark of empty waves | GPU |
| Level-synchronous recursion with memo floor | built, CPU reference engine ([`hl.rs`]) | CPU |
| Per-region floors, plain-cells mode, controller, the engine per region chosen in hindsight, depth choice | operation counts on the CPU, priced with measured constants (`adapt`) | model |
| GPU miss path (expand, evaluate on atlas, intern) as one pipeline | specified, not built | model |
| Racing of executors, table rebuild, cycle detection | specified, not built | none |

### VI. Results

#### VI-A. The baseline

**TABLE X.** Golly 5.1 on the evaluated patterns at the best step size (HashLife; for Life also QuickLife); medians of three runs

| Pattern | Size | Generations | Best step | Golly, cell-updates/s (gens/s) | Other step sizes, gens/s | Peak working set |
|---|---|---|---|---|---|---|
| [`advanced counter v2`] | 191 × 197 | $2^{20}$ | 32,768 | $2.2 \cdot 10^{10}$ (574,902) | 49,826 at 1; 314,458 at 8; 530,813–549,426 at 64 to 4096 and at 262,144 | 119 MiB; 235 MiB at step 8, 1.8 GiB at step 1 |
| [`squares`] | 650 × 423 | 65,536 | 1024 | $8.0 \cdot 10^{9}$ (29,150) | 23,477 at 8; 28,033 at 64; 28,873 at 16,384 | 235 MiB |
| [`chaotic`], active phase | 151 × 132 | 16,384 | 1024 | $9.3 \cdot 10^{8}$ (46,808) | 31,416 at 8; 44,703 at 64 | 36–41 MiB; 22 collections |
| [`lotr1.ANSI-1M`], first minute | 3095 × 3059 | 74–160 | 16 | **$2.6 \cdot 10^{7}$** (2.7) | 1.3 at 1; 2.6 at 8; 2.2 at 64 | 2.5–3.6 GiB after a minute; 8 GB, its limit, at generation 538 |
| [`32x32 movie`], playing | 928 × 1513 | 65,536 | 1024ᵃ | $1.7 \cdot 10^{10}$ (12,389) | | |
| [Hutton replicator] | grows to 4564 × 3187 | 65,536 | 4096ᵃ | at most $3.4 \cdot 10^{11}$ (23,304) | | |
| Seven idle circuits ([serial] and [parallel] displays, [segmented ROM], [demultiplexer], [`16x16 movie`], [`cpu`], [`BIN2BCD`]) | $1.2 \cdot 10^{5}\text{–}5.7 \cdot 10^{6}$ cells | $2^{24}$ | 1024ᵃ | $5.0 \cdot 10^{12}\text{–}1.5 \cdot 10^{15}$ ($4.7 \cdot 10^{6}\text{–}2.4 \cdot 10^{9}$) | | fully memoized; the rate grows with the run |
| *Life:* a random soup (`life-soup`), dense and chaotic | 2048 × 2048 | 4096 | 64 | HashLife $9.8 \cdot 10^{8}$ (234); QuickLife **$1.52 \cdot 10^{10}$** (3,635) | HashLife 213 at 1024; QuickLife 3,526 at 1 | HashLife 1.8 GiB; QuickLife 5 MiB |
| [Unit Life Cell] | 511 × 511 | $2^{20}$ | $2^{20}$ | HashLife $6.7 \cdot 10^{12}$ ($2.6 \cdot 10^{7}$); QuickLife $1.37 \cdot 10^{10}$ (52,518) over 23,040 gens | HashLife $1.9 \cdot 10^{7}$ at 1024, $2.4 \cdot 10^{7}$ at 65,536 | 11–13 MiB; QuickLife 4 MiB |
| [Metapixel galaxy] and eight eventful patterns of Golly's HashLife folder | 56 × 60 to 59,739 × 14,663 | $2^{20}$ or $2^{24}$ | 1024ᵃ | $4.5 \cdot 10^{5}\text{–}2.1 \cdot 10^{7}$ gens/s | | |

ᵃ One step size, from the head-to-head runs of Section VI-F. The ROM's runs stop after 60 s; its rate is the generations reached over that time.

On the ROM Golly is bounded by memory, not by its step size. Every step size holds 2.5–3.6 GiB after a minute, and a run at step 1 with a ten-minute limit reached Golly's 8 GB limit at generation 538, just past the first period, and stopped with an error after 431 s (1.25 gens/s). With Hutton32b converted to an `@TREE` rule (6,582 nodes, written by the harness's `ruletree`), Golly is 5–6 % faster than with the published `@TABLE`, each at its best measured step and on the same day: 603,123 against 574,902 gens/s on the counter, 49,399 against 46,808 on `chaotic` and 2.9 against 2.7 gens/s on the ROM. The ratios below use the `@TABLE` rule; with `@TREE` they shrink by at most 6 %. On the ROM one CPU core stepping cells through the LUT does $2.7 \cdot 10^{8}$ cell-updates/s (28 gens/s), 10× Golly; four cores running the bit-sliced circuit do $6.2 \cdot 10^{9}$ (Section VI-H), and the byte-LUT GPU kernel does $1.85 \cdot 10^{11}$ (19,561 gens/s).

On Life, Golly's two algorithms divide the work between them. On a random soup its HashLife holds 1.8 GiB and runs at 234 generations/s, 16× slower than its non-memoizing QuickLife, which needs 5 MiB. On the Unit Life Cell, which repeats every 5760 generations, HashLife is 490× faster than QuickLife (25.7 M against 52,518 generations/s) at its best step, $2^{20}$ generations.

#### VI-B. Overall comparison

Table XI places GHL's components against Golly and the brute-force baselines on every workload class. GHL has not run as one program (Table IX), so each row names the component that ran; where Algorithm 1 would race candidates, the component was chosen by hand. Ratios are against Golly's fastest measured run at the run length given.

**TABLE XI.** GHL's components against Golly 5.1 HashLife and the brute-force baselines, in cell-updates/s (generations/s)

| Workload | Generations | Golly 5.1, fastest run | CPU brute force, 4 cores | GPU byte LUT | GHL component that ran | Its rate | vs Golly | Evidence |
|---|---|---|---|---|---|---|---|---|
| ***Hutton32 and Hutton32b (32 states)*** | | | | | | | | |
| [Counter], 37,627 cells | $2^{20}$ | $2.4 \cdot 10^{10}$ (625,306)ᵃ | | $1.06 \cdot 10^{10}$ (280,955) | shared-tile kernel, $k = 16$ | $3.0 \cdot 10^{10}$ (804,105) | 1.3× | GPU, cell-exact |
| the same | $2^{24}$ | $3.7 \cdot 10^{11}$ (9,731,133)ᵃ | | | recursion, one CPU thread | $3.1 \cdot 10^{11}$ (8,329,469) | 0.86× | CPU, same final state as Golly |
| [`squares`], 274,950 cells | 65,536 | $8.5 \cdot 10^{9}$ (30,767)ᵃ | | $4.91 \cdot 10^{10}$ (178,436) | shared-tile kernel, $k = 16$ | $1.57 \cdot 10^{11}$ (571,123) | 19× | GPU, cell-exact against Hutton32 |
| [`chaotic`], 19,932 cells, active phase | 16,384 | $9.9 \cdot 10^{8}$ (49,703)ᵃ | | | shared-tile kernel, $k = 16$ | $1.78 \cdot 10^{10}$ (892,832) | 18× | GPU, cell-exact |
| the same | $2^{24}$ | $6.2 \cdot 10^{10}$ (3,115,677)ᵃ | | | recursion, one CPU thread | $3.7 \cdot 10^{10}$ (1,866,998) | 0.60× | CPU, same final state as Golly |
| [ROM][lotr1.ANSI-1M.rle], $9.5 \cdot 10^{6}$ cells, first period | 528 | $2.6 \cdot 10^{7}$ (2.7)ᵇ | $6.2 \cdot 10^{9}$ | $1.85 \cdot 10^{11}$ (19,561) | plain bit-plane kernel | $3.9 \cdot 10^{11}$ (40,859) | $1.5 \cdot 10^{4}$× (62× the CPU) | GPU, cell-exact over a period |
| [ROM][lotr1.ANSI-1M.rle], after its first period | from 1,056 | stops at its 8 GB limit at generation 538 | $6.2 \cdot 10^{9}$ | $1.85 \cdot 10^{11}$ (19,561) | hit path, 32×32 tiles, table learned on the CPU in 85 s | $1.6 \cdot 10^{13}$ (1,647,369) | $6.0 \cdot 10^{5}$×; at least 4.5× with learningᶜ | GPU hit path, tile-exact |
| 32×32 phase-shifted [ROMs], $1.0 \cdot 10^{10}$ cells | | not attempted | | does not fit | hit path, 16×16 to 256×256 tiles, tables learned on the CPU in 49–86 s | $8.7 \cdot 10^{12}$ (857) to $7.4 \cdot 10^{16}$ (7,259,759) | — | GPU hit path, tile-exact |
| 2304 [counters], sparse, $1.03 \cdot 10^{10}$ cells (0.79 % of tiles non-empty) | 16,384 | $4.5 \cdot 10^{13}$ (4,429) | | does not fit | active-block sweep, the counter's cycle learned on the CPU in 3.0 s | $2.9 \cdot 10^{15}$ (280,231) | 63×; 1.21× with learning | GPU hit path, same final state as Golly |
| the same | $2^{20}$ | $1.3 \cdot 10^{15}$ (126,922) | | does not fit | the same | the same | 2.2×; 1.23× with learning | GPU hit path |
| Seven idle circuits | $2^{24}$ | $5.0 \cdot 10^{12}\text{–}1.5 \cdot 10^{15}$ ($4.7 \cdot 10^{6}\text{–}2.4 \cdot 10^{9}$) | | | recursion, one CPU thread | $4.8 \cdot 10^{12}\text{–}6.3 \cdot 10^{14}$ ($4.0 \cdot 10^{6}\text{–}1.0 \cdot 10^{9}$) | 0.33–0.97× | CPU, same final states |
| [Hutton replicator] | 65,536 | at most $3.4 \cdot 10^{11}$ (23,304) | | | recursion, one CPU thread | at most $8.8 \cdot 10^{10}$ (6,038) | 0.26× | CPU, same final state |
| ***Life (two states)*** | | | | | | | | |
| Random soup, 2048 × 2048 cells, dense and chaotic | 4096 | QuickLife $1.52 \cdot 10^{10}$ (3,635); HashLife $9.8 \cdot 10^{8}$ (234) | | | plain Life kernel | $2.1 \cdot 10^{11}$ (50,018)ᵈ | 14× QuickLife; 214× HashLife | GPU, same final state as Golly |
| [Unit Life Cell], 261,121 cells | $2^{20}$ | $6.7 \cdot 10^{12}$ ($2.6 \cdot 10^{7}$) | | | hit path, 32×32 tiles, period learned on the CPU in 0.7 s | $7.3 \cdot 10^{11}$ (2,803,002) | 0.11× | GPU hit path, tile-exact |
| the same | $2^{24}$ | $1.5 \cdot 10^{13}$ ($5.8 \cdot 10^{7}$)ᵃ | | | recursion, one CPU thread | $8.2 \cdot 10^{12}$ ($3.1 \cdot 10^{7}$) | 0.54× | CPU, same final state as Golly |
| 32×32 phase-shifted [Unit Life Cells], $4.2 \cdot 10^{8}$ cells | | not attempted | | | hit path, 32×32 to 256×256 tiles, period learned on the CPU in 0.7 s | $3.6 \cdot 10^{14}$ (851,582) to $8.4 \cdot 10^{15}$ (20,024,161) | — | GPU hit path, tile-exact |
| 2304 [Unit Life Cells], sparse, $6.0 \cdot 10^{10}$ cells (0.60 % of tiles non-empty) | 16,384 | $2.5 \cdot 10^{16}$ (414,457) | | | active-block sweep, period learned on the CPU in 0.7 s | $2.5 \cdot 10^{16}$ (418,939) | 1.01×; 0.053× with learning | GPU hit path, same final state as Golly |
| the same | $2^{20}$ | $1.4 \cdot 10^{18}$ ($2.4 \cdot 10^{7}$) | | | the same | the same | 0.018× | GPU hit path |
| [Metapixel galaxy] and eight eventful patterns | $2^{20}$ or $2^{24}$ | $4.5 \cdot 10^{5}\text{–}2.1 \cdot 10^{7}$ gens/sᵃ | | | recursion, one CPU thread | $2.8 \cdot 10^{5}\text{–}1.8 \cdot 10^{7}$ gens/s | 0.39–0.88× | CPU, same final states |

ᵃ Step 1024 without progress output (Tables XII and XXII), up to 9 % faster than the best step of Table X, which prints a line per step. ᵇ Over the first minute; Golly is memory-bound on this pattern (Section VI-A). ᶜ At its first-minute rate Golly would need at least 386 s for 1,056 generations; GHL needs 85 s of learning on the CPU and 0.6 ms on the GPU. Rates count every cell of the bounding box (for the replicator, the final one), empty ones included; the sparse universe and the idle circuits are therefore credited far above the brute-force ceiling of $3.0 \cdot 10^{11}$, and their rows compare engines on the same cells, not work done. The CPU column is the bit-sliced circuit on the four cores of the i5-6600K (Section VI-H) on a $4096^{2}$ grid that holds the ROM, counting the grid's cells (372 gens/s). The byte LUT needs 1 B per cell in each of two buffers, which does not fit $10^{10}$ cells in 16 GB. "With learning" adds the CPU's learning time to GHL's side and compares whole runs. For Life the CPU column is empty because Golly's QuickLife, the best CPU brute force at hand, is in the Golly column. ᵈ Counted over the soup's 2048 × 2048 cells, as Golly's rates are; the kernel steps a 6656 × 6656 grid that keeps every glider and spaceship of the run, at $2.2 \cdot 10^{12}$ cell-updates/s on the grid's cells.

Two things decide which component wins: the content and the length of the run. On dense content that does not repeat, the GPU's brute-force engine is $1.5 \cdot 10^{4}$× Golly on the ROM; most of that factor reflects HashLife being the wrong method for such content, and a factor of 62 remains against the best brute-force loop on four CPU cores. On small universes the brute-force engine leads Golly by 1.3× on the counter and by 18–19× on `squares` and on `chaotic`'s active phase, over runs of $10^{4}\text{–}10^{6}$ generations. With a table learned beforehand, the hit path is $6.0 \cdot 10^{5}$× Golly on the ROM and 2.2–63× on the sparse universe; counted with the learning, which ran on the CPU, the margins shrink to at least 4.5× and to 1.21–1.23×. Those rows therefore measure the steady state of a memo table, not GHL's learning, which Section VII-A projects. Where Golly is at its best, on idle circuits and on small universes run long enough to repeat, the GPU engines lose and HashLife is the engine to use; GHL's recursion runs at 0.26–0.97× Golly's speed on one CPU thread.

For Life the picture is reversed. A soup is dense, chaotic content, HashLife's weak case, and GHL's Life kernel is 14× Golly's QuickLife and 214× its HashLife there, ending in Golly's state. On recurring and sparse Life universes Golly's two-state HashLife wins the long runs. It is 9.2× GHL's hit path on one Unit Life Cell over $2^{20}$ generations. On the sparse universe GHL's active-block sweep matches it over 16,384 generations (1.01× without counting GHL's learning, 0.053× with it), but Golly is 56× faster over $2^{20}$ generations, by which time its step has grown to 65,536 generations. GHL's sweep advances a fixed number of generations per sweep, half the tile side; HashLife doubles its step and skips the time the sweep walks through. For such universes GHL's engine is its recursion, at 0.39–0.88× Golly's speed on one CPU thread; matching Golly there needs the cycle detection of Algorithm 1 (line 13), which is not built.

Table XII and Fig. 2 locate the crossover for the two small 32-state universes. Golly's and the recursion's average rates grow with the run as their memos fill; the shared-tile kernel's rate does not depend on it.

**TABLE XII.** Average rate over the whole run by run length, in generations/s. Golly and the recursion (8×8 base tiles, one CPU thread) at step 1024, same final states in every row; GPU: the shared-tile kernel (Table XIII)

| Generations | Counter: Golly | Counter: recursion | Counter: GPU | `chaotic`: Golly | `chaotic`: recursion | `chaotic`: GPU |
|---|---|---|---|---|---|---|
| 16,384 | 276,339 | 117,955 | **804,105** | 49,703 | 25,712 | **892,832** |
| 65,536 | 356,837 | 178,135 | **804,105** | 29,450 | 19,117 | **892,832** |
| 262,144 | 468,158 | 234,329 | **804,105** | 89,459 | 48,768 | **892,832** |
| $2^{20}$ | 625,306 | 521,394 | **804,105** | 322,752 | 163,396 | **892,832** |
| $2^{22}$ | **2,433,158** | 2,093,593 | 804,105 | **1,092,750** | 543,691 | 892,832 |
| $2^{24}$ | **9,731,133** | 8,329,469 | 804,105 | **3,115,677** | 1,866,998 | 892,832 |

![Average rate against run length](research/figures/runlength.svg)

**Fig. 2.** The data of Table XII. The GPU kernel's rate is flat; Golly's and the recursion's grow once their memos hold a period.

Both universes cross over between $2^{20}$ and $2^{22}$ generations. The counter's period is 513,024 generations; once it is memoized, further generations cost HashLife almost nothing, and the average rate grows with the run. `chaotic`'s rates dip at 65,536 generations and then grow in the same way, which suggests that it settles into a cycle after its active phase. For small universes Algorithm 1 races exactly these engines (line 4); the racing is not built, so for each run length the faster one was picked by hand. In long runs that is the recursion, at 0.86× Golly's speed on the counter and 0.60× on `chaotic` after $2^{24}$ generations.

#### VI-C. Brute-force engines

**TABLE XIII.** Brute-force kernels, in cell-updates/s (generations/s for single patterns); medians of five runs, range in generations/s where given

| Grid | Byte-LUT kernel | Bit-plane, plain | Bit-plane, shared tile |
|---|---|---|---|
| One [counter], 37,627 cells | $1.06 \cdot 10^{10}$ (280,955; 277,000–282,000) | $1.08 \cdot 10^{10}$ (288,118; 287,000–289,000) | **$3.03 \cdot 10^{10}$** (804,105; 788,000–806,000; $k = 16$, tiles of 224 × 16 cells) |
| [`chaotic`], 19,932 cells | | | **$1.78 \cdot 10^{10}$** (892,832; 891,000–900,000; $k = 16$, tiles of 160 × 16) |
| [`squares`], 274,950 cells | $4.91 \cdot 10^{10}$ (178,436; 177,400–179,200) | $5.00 \cdot 10^{10}$ (181,864; 181,300–182,200) | **$1.57 \cdot 10^{11}$** (571,123; 566,700–572,500; $k = 16$, tiles of 192 × 48) |
| One [ROM][lotr1.ANSI-1M.rle], $9.5 \cdot 10^{6}$ cells, a full period | $1.85 \cdot 10^{11}$ (19,561; 19,500–19,600) | **$3.87 \cdot 10^{11}$** (40,859; 40,500–41,500) | $2.22 \cdot 10^{11}$ (23,465; $k = 4$) |
| Tiled, 18.7 M cells | $1.77 \cdot 10^{11}$ | | |
| Tiled, 169 M cells | $1.85 \cdot 10^{11}$ | | |
| Random states, $16384^{2}$ cells | $1.48 \cdot 10^{10}$ | **$3.03 \cdot 10^{11}$** | $2.45 \cdot 10^{11}$ ($k = 3$) |
| Random states, $5.4 \cdot 10^{8}$ cells | | $3.05 \cdot 10^{11}$ | |
| Random states, $1.07 \cdot 10^{9}$ cells | | $3.06 \cdot 10^{11}$ | |

The tiled grids are copies of the [Hutton32 counter]. Each kernel pads a single pattern differently (the counter is stepped as 199×205 cells by the byte-LUT kernel and 224×205 by the bit-plane kernels); only the pattern's bounding box is counted. On the [Hutton32b counter] of the same size the byte-LUT kernel runs at 278,868 gens/s. After a warm-up run the largest grids run at the same rate as $16384^{2}$.

On small grids every kernel waits for the dispatch: 3.5 µs, whatever it does. A further generation inside a shared tile costs about 1.1 µs, so sixteen take 20 µs instead of 56, which makes the shared-tile kernel 2.8× the plain kernel on the counter and 3.2× on [`squares`]. Tile shape matters by up to 1.7×: [`squares`] at $k = 16$ runs at $9.4 \cdot 10^{10}$, $1.03 \cdot 10^{11}$ and $1.57 \cdot 10^{11}$ cell-updates/s (342,695, 376,016 and 571,123 gens/s) with tiles 16, 32 and 48 rows high, [`chaotic`] at $1.78 \cdot 10^{10}$, $1.45 \cdot 10^{10}$ and $1.22 \cdot 10^{10}$ (892,832, 727,809 and 613,689 gens/s). On large grids the same kernel loses: at $k = 1$ it reaches 56 % of the plain kernel, so the detour through shared memory costs more than the traffic it saves; at $16384^{2}$ it does $1.66 \cdot 10^{11}$ at $k = 1$, $2.45 \cdot 10^{11}$ at $k = 3$ and $1.81 \cdot 10^{11}$ at $k = 8$, and on the ROM $2.22 \cdot 10^{11}$ (23,465 gens/s, $k = 4$). The crossover lies between $3 \cdot 10^{5}$ and $9.5 \cdot 10^{6}$ cells and was not located, which is why Algorithm 1 races the two kernels. Fig. 3 plots the three kernels against grid size.

![Brute-force rate against grid size](research/figures/brute_by_size.svg)

**Fig. 3.** Brute-force kernels by grid size (medians of Tables XIII and XVI and Section VI-C; the plain bit-plane points from $2^{20}$ cells up, except the ROM, are random states). Below about $10^{6}$ cells every kernel is bound by dispatch latency and the shared tile leads; above it the plain bit-plane kernel is bound by memory bandwidth at $3.0 \cdot 10^{11}$ cell-updates/s, with a cache-resident peak near $1.7 \cdot 10^{7}$ cells. The Life kernel (Table XVI), with one bit per cell instead of five, reaches $1.4 \cdot 10^{12}$ at the same bus limit.

**TABLE XIV.** Large grids ($16384^{2}$ cells), same content for every kernel; byte-LUT columns from the content kernel `gpu-brute2`; 0 mismatching cells in every row

| Content | Byte LUT, 32 MiB | Byte LUT, 2 MiB | Bit-planes | Gain over the 32 MiB LUT |
|---|---|---|---|---|
| uniform random states, held constant | $1.48 \cdot 10^{10}$ | $3.62 \cdot 10^{10}$ | **$2.97 \cdot 10^{11}$** | 20× |
| tiled [counter] | $1.24 \cdot 10^{11}$ | $9.55 \cdot 10^{10}$ | **$2.96 \cdot 10^{11}$** | 2.4× |
| tiled [`chaotic`] | $1.10 \cdot 10^{11}$ | $8.57 \cdot 10^{10}$ | **$2.97 \cdot 10^{11}$** | 2.7× |
| tiled [`lotr1.ANSI-1M`] | $1.13 \cdot 10^{11}$ | $9.24 \cdot 10^{10}$ | **$2.97 \cdot 10^{11}$** | 2.6× |

At this size the content kernel reaches only $1.1\text{–}1.24 \cdot 10^{11}$ on real content, below the $1.85 \cdot 10^{11}$ of `gpu-brute` on $1.7 \cdot 10^{8}$ cells; the cause was not investigated. It depends on content because random states touch the whole $2^{25}$-byte LUT and miss L2. At $8192^{2}$ it does $1.80 \cdot 10^{11}$ on tiled [`chaotic`], $3.78 \cdot 10^{10}$ on decaying random states and $1.55 \cdot 10^{10}$ on random states held constant; the 2 MiB class-compressed table, which always fits L2, gives $1.26 \cdot 10^{11}$, $1.05 \cdot 10^{11}$ and $4.20 \cdot 10^{10}$. The bit-plane kernel has no table and no such dependence.

It is memory-bound. A cell-update reads and writes five bits (1.25 B); $3.03 \cdot 10^{11}$ × 1.25 B is 379 GB/s (85 % of the bus), close to the byte kernel's $1.85 \cdot 10^{11}$ × 2 B = 371 GB/s, so its gain over `gpu-brute` on real content, 1.6×, is the saving in bytes. A circuit that returns its input unchanged gives the same rate, measured alongside the real one: $2.96 \cdot 10^{11}$ against $2.95\text{–}2.98 \cdot 10^{11}$ at $16384^{2}$, $3.04 \cdot 10^{11}$ against $3.06 \cdot 10^{11}$ at $32768^{2}$; cache-resident grids reach $4.6 \cdot 10^{11}$ at $4096^{2}$ (identity circuit: $3.7\text{–}3.8 \cdot 10^{11}$). Chaining $k$ dependent evaluations per invocation gives pass rates of 3.0, 2.4, 1.4 and $0.77 \cdot 10^{11}$ for $k = 1, 2, 4, 8$, so the gates alone sustain $4.8\text{–}6.1 \cdot 10^{11}$ evaluations/s, up to twice what memory lets through. Synthesis was stopped at 367 gates for that reason.

A negative result constrains the miss path. Stepping a missed window through all its generations inside one dispatch with one thread per window (Table XV) is slower at every batch size than eight chained dispatches of the plain kernel on an atlas, by 22× where latency matters and by 5.6× where throughput does. One thread performs 240 circuit evaluations in sequence: on a 64×64 grid a dispatch with $k$ dependent evaluations takes 3.67, 3.51, 5.52, 5.55, 7.60 and 17.9 µs for $k = 1, 2, 4, 8, 16, 32$, about half a microsecond per evaluation even with all state in registers, and 2.6 µs with state in private arrays. Generations per dispatch pay only when a workgroup shares the work.

**TABLE XV.** One thread per 32×32 window, 8 generations per dispatch, against 8 chained dispatches of the plain kernel

| Windows per dispatch | Window kernel, time per dispatch | Plain kernel, 8 chained dispatches |
|---|---|---|
| 1 | 616 µs | 28 µs |
| 64 | 622 µs | 26 µs |
| 1,024 | 626 µs | 56 µs |
| 4,096 | 638 µs | 98 µs |
| 16,384 | 2.80 ms | 0.29 ms |
| 65,536 | 10.6 ms | 1.86 ms |
| 262,144 | 40.2 ms (153 ns per window) | 7.2 ms (27 ns per window) |

The right column is eight times the plain kernel's measured time per generation on a grid that holds as many cells as the windows: $64^{2}$, $256^{2}$, $1024^{2}$, $2048^{2}$, $4096^{2}$, $8192^{2}$ and $16384^{2}$.

**TABLE XVI.** The Life kernel (one bit per cell, Moore neighbourhood), in cell-updates/s (generations/s); medians of five runs; random soups fill the square grids

| Grid | Plain kernel | Shared tile, $k = 16$ |
|---|---|---|
| $256^{2}$ | $3.1 \cdot 10^{10}$ (465,571) | **$1.37 \cdot 10^{11}$** (2,092,859) |
| $1024^{2}$ | $3.8 \cdot 10^{11}$ (359,977) | **$7.6 \cdot 10^{11}$** (721,412) |
| $4096^{2}$ | **$1.42 \cdot 10^{12}$** (84,933) | |
| $16384^{2}$ | **$1.42 \cdot 10^{12}$** (5,279) | |
| $32768^{2}$ | **$1.46 \cdot 10^{12}$** (1,360) | |
| [Unit Life Cell] with a margin of 64 cells, 640 × 639 | $1.6 \cdot 10^{11}$ (384,518) | **$4.7 \cdot 10^{11}$** (1,146,166) |
| 2048 × 2048 soup in a 6656 × 6656 grid, 4096 gens | **$2.2 \cdot 10^{12}$** (50,018) | $1.3 \cdot 10^{12}$ (30,089; $k = 8$) |

The Life kernel is 4.7× the 32-state bit-plane kernel on large grids, close to the fivefold saving in bits: at $1.42 \cdot 10^{12}$ it moves 354 GB/s at 2 bits per cell-update, the same bus limit. It holds that rate at $32768^{2}$ ($1.46 \cdot 10^{12}$); the soup grid's two buffers of 5.3 MiB fit in L2, hence its $2.2 \cdot 10^{12}$. As for the 32-state rule, the shared tile wins only where the dispatch dominates: 4.5× the plain kernel on $256^{2}$ cells, 2.0× on $1024^{2}$ and 3.0× on one Unit Life Cell, and it loses on large grids. Both kernels equal the table on every cell of $512^{2}$ soups after 1024 generations (plain and $k = 16$) and of the Unit Life Cell after 11,520 generations (shared tile); the soup ends in Golly's state.

#### VI-D. Recurring content: the hit path

Universe: $N \times N$ copies of [`lotr1.ANSI-1M`], each started at a different phase of its 528-generation period. The CPU reference engine learned the table over one period; the GPU ran sweeps; every tile was then compared with the CPU's prediction.

**TABLE XVII.** Memo hit path on phase-shifted ROMs (`gpu-sweep`); every tile checked against the CPU, 0 wrong in every row

| Tile | Universe | Cells counted | Table | Memo entries | Learning on the CPU | cell-updates/s (gens/s) | Generations to learn |
|---|---|---|---|---|---|---|---|
| 16×16 | 1 ROM | $9.5 \cdot 10^{6}$ | 256 MiB | 2,462,688 | 88 s | $4.5 \cdot 10^{12}$ (**473,559**) | 528 |
| 32×32 | 1 ROM | $9.5 \cdot 10^{6}$ | 64 MiB | 628,903 | 85 s | $1.6 \cdot 10^{13}$ (**1,647,369**) | 1,056 |
| 16×16 | 8×8 ROMs, 25,344 × 25,088 | $6.4 \cdot 10^{8}$ | 256 MiB | 2,462,688 | 88 s | $6.9 \cdot 10^{12}$ (10,781) | 528 |
| 16×16 | 32×32 ROMs, 101,376 × 100,352 | $1.02 \cdot 10^{10}$ | 256 MiB | 2,462,688 | 85 s | $8.7 \cdot 10^{12}$ (857) | 528 |
| 32×32 | 32×32 ROMs | $1.02 \cdot 10^{10}$ | 64 MiB | 628,903 | 86 s | $2.1 \cdot 10^{14}$ (20,908) | 1,056 |
| 64×64 | 32×32 ROMs | $1.02 \cdot 10^{10}$ | 16 MiB | 162,691 | 52 s | $1.9 \cdot 10^{15}$ (190,267) | 2,112 |
| 128×128 | 32×32 ROMs | $1.02 \cdot 10^{10}$ | 4 MiB | 43,759 | 50 s | $1.3 \cdot 10^{16}$ (1,316,642) | 4,224 |
| 256×256 | 32×32 ROMs | $1.02 \cdot 10^{10}$ | 1 MiB | 12,475 | 49 s | **$7.4 \cdot 10^{16}$** (7,259,759) | 8,448 |

Larger tiles pad every copy to a multiple of the tile, so the universe they step grows to $1.06 \cdot 10^{10}$, $1.16 \cdot 10^{10}$, $1.36 \cdot 10^{10}$ and $1.83 \cdot 10^{10}$ cells; only the $1.02 \cdot 10^{10}$ cells of the 16×16-tile universe are counted, and the single ROM is counted over its bounding box. The three largest tiles learn with 16×16 base tiles, hence the shorter learning. Probe rates were $2.3 \cdot 10^{9}$/s and $1.05 \cdot 10^{9}$/s for the single ROM at 16×16 and 32×32 tiles, $3.3 \cdot 10^{9}$/s and $4.3 \cdot 10^{9}$/s for the 8×8 and 32×32 universes at 16×16, and $1.3\text{–}1.7 \cdot 10^{10}$/s for the 32×32 universe at 32×32 and above. The single ROM probes more slowly than the large universes: a sweep over its 38,808 tiles takes about 17 µs, which suggests that so few tiles do not fill the GPU (not investigated further). At $10^{10}$ cells the gain over the byte-LUT brute kernel is 47× at 16×16 and 1,150× at 32×32; $V_L R_P / R_B$ predicts 47× and 1,190×. Each further level is worth 5.5–24×. A level cuts the probes per generation by 8; the first step also shrinks the table from 256 MiB to 64 MiB, and at the largest tiles the gain falls below 8×. The ID buffer shrinks from 151 MiB at 16×16 tiles to 1 MiB at 256×256. Fig. 4 plots the hit path against the tile.

![Hit path against sweep tile](research/figures/hitpath_by_tile.svg)

**Fig. 4.** Generations per second of the hit path by sweep tile (Tables XVII and XX), on the universe of 32×32 ROMs and on one ROM, against the plain bit-plane kernel on one ROM, and on 32×32 and one Unit Life Cells (Life). Each doubling of the tile divides the probes per generation by eight.

These universes are a best case: every copy sits at a whole-tile offset, so one period of one ROM covers them all. Table XVIII shifts copies by sub-tile cell offsets.

**TABLE XVIII.** 8×8 copies of the ROM at 16×16 tiles in $k$ alignment classes (copy $(c_x, c_y)$ in class $(c_x + 8 c_y)$ mod $k$, each class at its own cell offset inside a tile)

| Alignment classes | Memo entries | Table | Learning on the CPU | cell-updates/s (gens/s) |
|---|---|---|---|---|
| 1 (whole-tile offsets) | 2,462,688 | 256 MiB | 86 s | $6.9 \cdot 10^{12}$ (10,774) |
| 2 | 4,925,643 | 512 MiB | 261 s | $6.2 \cdot 10^{12}$ (9,826) |
| 4 | 9,851,385 | 1,024 MiB | 297 s | $6.3 \cdot 10^{12}$ (9,949) |

Entries grow in proportion to the number of alignment classes, and learning grows with them; the hit path slows by 9 % at two classes and 8 % at four, as the table grows to 1 GiB. Copies at arbitrary cell offsets fall into up to 256 classes at 16×16 tiles: about $6.3 \cdot 10^{8}$ entries, or 40 GB at the 50 % load limit, more than the card holds.

When content does not recur, larger sweep tiles cost little. Table XIX counts hash operations per generation for a flat sweep at the given tile with the recursion below it.

**TABLE XIX.** Hash operations per generation by sweep tile (`flat`, model)

| Pattern | 8×8 | 16×16 | 32×32 | 64×64 | 128×128 | 256×256 |
|---|---|---|---|---|---|---|
| [`advanced counter v2`] | 227 | 63 | 40 | 36 | 36 | 36 |
| [`serial display`], idle | 66,781 | 8,634 | 1,277 | 336 | 212 | 196 |
| [`32x32 movie`], playing | 67,149 | 9,171 | 1,907 | 1,002 | 887 | 872 |
| [`chaotic`] | 272 | 232 | 233 | 234 | 234 | 234 |
| [ROM][lotr1.PPMd-244K.rle], first 528 gens | 88,837 | 92,164 | 92,590 | 95,132 | 95,139 | 95,140 |

Empty and idle regions collapse, active logic saturates near 32–64 cells, and novel content gains nothing but loses little.

**TABLE XX.** Memo hit path on Life: phase-shifted Unit Life Cells (period 5760, learned on the CPU in 0.7 s with 16×16 base tiles), every tile checked against the CPU, 0 wrong in every row; the universe of 32×32 copies is counted as $4.2 \cdot 10^{8}$ cells at every tile size

| Tile | Universe | Memo entries | cell-updates/s (gens/s) | Against the Life kernel |
|---|---|---|---|---|
| 32×32 | one cell, 640 × 640 | 13,144 | $7.3 \cdot 10^{11}$ (2,803,002) | 2.4× its shared tile |
| 32×32 | 32×32 cells, 20,480 × 20,480 | 13,144 | $3.6 \cdot 10^{14}$ (851,582) | 252× |
| 64×64 | the same | 5,880 | $1.27 \cdot 10^{15}$ (3,037,102) | 900× |
| 128×128 | the same | 2,459 | $3.2 \cdot 10^{15}$ (7,557,567) | 2,240× |
| 256×256 | the same | 1,354 | **$8.4 \cdot 10^{15}$** (20,024,161) | 5,930× |

The last column divides by the plain Life kernel's $1.42 \cdot 10^{12}$ on 39×39 tiled copies of the cell ($4.1 \cdot 10^{8}$ cells, 3,452 gens/s). Life's memo tables are small: the Unit Life Cell's whole period takes 13,144 entries at 32×32 tiles, 1 MiB, against 628,903 for the 32-state ROM, so they stay in L2 and the sweep probes at $1.4\text{–}2.2 \cdot 10^{10}$/s. Each further tile level is worth 2.5–3.6×, less than the eightfold cut in probes, because a sweep at 256×256 tiles takes 6.4 µs, about two dispatches.

#### VI-E. Sparse universes

Universe: 2304 copies of [`advanced counter v2`], one per 2048 × 2176-cell block, each at a different phase of its period: 98,304 × 104,448 cells, $5.5 \cdot 10^{7}$ live cells, 0.79 % of tiles non-empty. The same universe was exported as a macrocell file and run by Golly and by the CPU engine.

**TABLE XXI.** Sparse universes, 16,384 generations

| Engine | Time | cell-updates/s (gens/s) | Final state |
|---|---|---|---|
| ***Hutton32b: 2304 counters, 98,304 × 104,448 cells, 0.79 % of tiles non-empty*** | | | |
| Golly HashLife, step 16 | 7.93 s | $2.1 \cdot 10^{13}$ (2,067) | |
| Golly HashLife, step 1024 | 3.70 s | $4.5 \cdot 10^{13}$ (4,429) | population 55,478,381, hash `144be5c0cde9cb81` |
| Golly HashLife, step 16,384 | 3.73 s | $4.5 \cdot 10^{13}$ (4,397) | |
| CPU reference engine, step 1024 | 2.79 s | $6.0 \cdot 10^{13}$ (5,864) | identical |
| GPU, flat sweep (all 40 M tiles) | 1.79 s | $9.4 \cdot 10^{13}$ (9,153) | 0 of 40.1 M tiles wrong |
| **GHL, GPU active-block sweep** | 0.058 s, after 3.0 s of learning on the CPU | **$2.9 \cdot 10^{15}$** (280,231) | identical to Golly's |
| ***Life: 2304 Unit Life Cells, 245,760 × 245,760 cells, 0.60 % of tiles non-empty*** | | | |
| Golly HashLife, step 1024 | 0.041 s | $2.4 \cdot 10^{16}$ (397,331) | |
| Golly HashLife, step 16,384 | 0.040 s | $2.5 \cdot 10^{16}$ (414,457) | population 11,045,033, hash `6303834f3464e1b7` |
| CPU reference engine, step 1024, 8×8 base tiles | 0.16 s | $6.1 \cdot 10^{15}$ (100,900) | identical |
| GPU, flat sweep (all 59 M tiles) | 1.31 s | $7.6 \cdot 10^{14}$ (12,528) | 0 of 59.0 M tiles wrong |
| **GHL, GPU active-block sweep** | 0.039 s, after 0.7 s of learning on the CPU | **$2.5 \cdot 10^{16}$** (418,939) | identical to Golly's |

Rates count all $1.03 \cdot 10^{10}$ cells of the universe, of which $5.5 \cdot 10^{7}$ are live; they are effective rates, not work done. Over $2^{20}$ generations Golly averages $1.3 \cdot 10^{15}$ (126,922 gens/s at step 1024, 122,875 at step 65,536), with a peak working set of 235–551 MiB across all runs. The GPU's hit path starts with the counter's whole 513,024-generation cycle learned on the CPU in 3.0 s. Counted with that learning, GHL takes 3.06 s for 16,384 generations against Golly's 3.70 s (1.21×) and 6.74 s for $2^{20}$ against 8.26 s (1.23×). Against Golly's best average over $2^{20}$ generations (step 1024) the hit path alone is 2.2× faster; against Golly's first 16,384 generations (step 1024), 63×.

The Life universe is built the same way, from copies of the Unit Life Cell at different phases, one per 5120 × 5120-cell block, and its rates count all $6.0 \cdot 10^{10}$ cells. There the long run goes the other way. GHL's active-block sweep finishes 16,384 generations in 39 ms, against 40 ms for Golly's two-state HashLife, but Golly is 19× faster once GHL's learning is counted, and over $2^{20}$ generations it averages $2.4 \cdot 10^{7}$ generations/s, 56× the sweep. Every copy runs through the same 5760 states, which HashLife memoizes at every level of its tree and then skips with doubling steps, while the sweep advances 16 generations per sweep at 32×32 tiles.

#### VI-F. The recursion against Golly on the CPU

Table XXII runs GHL's recursion (Algorithm 2 with 8×8 base tiles, as in GHL; a missed 16×16 window is stepped cell by cell through the LUT) on one CPU thread against Golly at step 1024 (4096 for the replicator). The engine is unoptimized: a general-purpose `HashMap` per level and a sort per wave, against Golly's hand-rolled chained table with prefetching.

**TABLE XXII.** Same pattern, same rule, same step, one thread; median times of the runs that add up to at least a second

| Pattern | Gens | Golly (s) | Engine (s) | Engine speed / Golly's | Same final state |
|---|---|---|---|---|---|
| ***Hutton32 and Hutton32b*** | | | | | |
| [Segmented ROM (256k)] | $2^{24}$ | 1.81 | 1.86 | 0.97 | yes |
| [16×16 movie] | $2^{24}$ | 3.55 | 4.16 | 0.85 | yes |
| [serial display (32×32)] | $2^{24}$ | 0.160 | 0.488 | 0.33 | yes |
| [BIN2BCD] | $2^{24}$ | 0.0435 | 0.0691 | 0.63 | yes |
| [parallel display (16×16)] | $2^{24}$ | 0.0071 | 0.0162 | 0.44 | yes |
| [efficient demultiplexer] | $2^{24}$ | 0.0201 | 0.0414 | 0.49 | yes |
| [cpu] | $2^{24}$ | 0.0136 | 0.0260 | 0.52 | yes |
| [advanced counter v2] | $2^{24}$ | 1.72 | 2.01 | 0.86 | yes |
| [chaotic] | $2^{24}$ | 5.38 | 8.99 | 0.60 | yes |
| [32×32 movie] | 65,536 | 5.29 | 7.75 | 0.68 | yes |
| [squares] | 65,536 | 2.13 | 4.81 | 0.44 | yes |
| [Hutton replicator] (step 4096) | 65,536 | 2.81 | 10.9 | 0.26 | yes |
| ***Life, against Golly's two-state HashLife*** | | | | | |
| [metapixel galaxy] | $2^{24}$ | 0.813 | 0.926 | 0.88 | yes |
| [Unit Life Cell] | $2^{24}$ | 0.291 | 0.534 | 0.54 | yes |
| [ruler] | $2^{24}$ | 0.977 | 1.78 | 0.55 | yes |
| [wedge-grow] | $2^{24}$ | 3.00 | 4.63 | 0.65 | yes |
| [gotts-dots] | $2^{24}$ | 2.50 | 5.47 | 0.46 | yes |
| [metacatacryst] | $2^{24}$ | 3.20 | 6.04 | 0.53 | yes |
| [catacryst] | $2^{20}$ | 0.573 | 1.46 | 0.39 | yes |
| [mosquito5] | $2^{20}$ | 1.37 | 3.30 | 0.41 | yes |
| [jagged] | $2^{20}$ | 0.826 | 1.39 | 0.59 | yes |
| [totalperiodic] | $2^{20}$ | 2.31 | 3.74 | 0.62 | yes |

Golly's times exclude loading (a run of zero generations is subtracted); the engine reports its own high-resolution timer, which also excludes loading. Each side was repeated until its runs added up to a second, at most five times; neither program wrote output in a timed run. The counter and `chaotic` rows are the last row of Table XII.

On the 32-state patterns the engine runs at 0.26–0.97× Golly's speed and comes closest on the segmented ROM. On Life it runs at 0.39–0.88× Golly's two-state HashLife, which steps 4×4 squares through a 65,536-entry table and keeps 8×8 leaves in four 16-bit words, while the engine steps cells through its generic 512-entry table. It is the same algorithm with a different schedule; Golly's node counts were not recorded, so the gap is attributed to table engineering without being measured. The gap is widest on the idle displays, which both programs finish in milliseconds, and on the replicator, which keeps creating new nodes as it grows. Over 262,144 generations of the replicator at step 16,384 with 4×4 base tiles (`batches`), the engine counts $1.45 \cdot 10^{9}$ node probes and 262 k waves and creates 148 M nodes, an estimated 7 GB, because it never reclaims.

#### VI-G. Choosing floor, engine and depth

These results count the reference engine's operations and price them with the constants of Table I: 0.27 ns per find, 1 ns per insert, 5.4 ps per cell evaluation, every brute-forced window stepped whole. Every policy was checked to produce the same universe.

**TABLE XXIII.** Model time for fixed floors ("F16": missed 16×16 windows brute-forced, everything above memoized) and for plain cells per region under a memo of region-sized windows

| Content, horizon | Plain cells, ideal | F8 | F16 | F32 | F64 | F128 | F256 | Plain cells + coarse memo |
|---|---|---|---|---|---|---|---|---|
| [counter], 16,384 gens (4×4 base tiles) | 5.8 ms | **0.77** | 0.89 | 1.91 | 4.68 | 11.4 | 33.9 | 10.5 |
| [counter] (8×8 base tiles) | 5.8 | — | **0.62** | 1.33 | | | | 9.4 |
| 8 perturbed [`chaotic`], 8,192 gens (4×4) | 23.1 | **5.98** | 7.29 | 20.2 | 47.6 | 86.2 | 148 | 41.8 |
| same (8×8) | 23.1 | — | **5.21** | 14.0 | | | | |
| [ROM][lotr1.PPMd-244K.rle], first 512 gens, all new (4×4) | 7.6 | 86.9 | 39.4 | 46.5 | | | | **10.0** |
| same (8×8) | 7.6 | — | 24.5 | 31.7 | | | | **8.6** |

"Ideal" is every non-empty region stepped as cells with no halo; the last column includes the halo and the conversion to IDs. With 4×4 base tiles F8 is 15 % ahead of F16 on the counter, 22 % on `chaotic` and 2.2× behind on new content; 8×8 base tiles with F16 beat both.

**TABLE XXIV.** Life: model time (ms) of fixed floors on 8×8 base tiles, priced at the Life kernel's rate ($1.39 \cdot 10^{12}$, $\rho \approx 380$) and at the byte-LUT rate of the other tables ($1.86 \cdot 10^{11}$, $\rho \approx 50$); every policy ends in the same universe

| Content, horizon, pricing | F16 | F32 | F64 | Best floor against plain cells |
|---|---|---|---|---|
| 512 × 512 soup, 1024 gens, Life rate | 3.35 | 2.15 | **1.93** | 0.36× |
| the same, byte-LUT rate | **6.36** | 7.09 | 9.01 | 0.82× |
| [Unit Life Cell], 11,520 gens, Life rate | **0.47** | 0.54 | 1.16 | 10.8× |

The same soup moves its best floor from F16 to F64 when the brute-force engine becomes 7.5× faster: the exchange-rate argument of Section III-C, in operation counts. On the soup every floor still loses to plain cells, by 2.8× at the Life rate; on the recurring Unit Life Cell every floor wins, by 10.8× at F16. F32 is within 11 % and 15 % of the best floor on the two, which is why GHL uses it for Life.

**TABLE XXV.** Engine per content: model time (ms) and memory (MiB) over 4,096 generations, 8×8 base tiles. F = memoize everything, brute-force missed 16×16 or 32×32 windows; C = plain cells per 256×256 region with memo only above it, at 64- or 16-generation steps

| Content | F16 | F32 | C64 | C16 | Best F against best C |
|---|---|---|---|---|---|
| ROM [`lotr1.PPMd`] | 25.5 ms, 201 MiB | 33.5, 94 | 35.6, 63 | **9.8, 63** | C16 2.6× ahead of F16 |
| [`chaotic`] (perturbed) | **0.60**, 3.0 | 1.29, 1.6 | 2.36, 0.3 | 1.97, 0.7 | F16 3.3× |
| [counter] | **0.25**, 1.3 | 0.44, 0.6 | 4.24, 0.1 | 3.84, 0.3 | F16 15× |
| [`32x32 movie`] | **4.56**, 24.6 | 8.34, 12.8 | 30.1, 4.9 | 30.5, 6.1 | F16 6.6× |
| [`squares`] | **0.56**, 2.8 | 1.13, 1.5 | 10.7, 0.3 | 10.0, 0.7 | F16 18× |
| [`serial display`] | **2.37**, 10.5 | 6.14, 6.9 | 35.0, 1.3 | 36.7, 2.7 | F16 15× |
| [`Segmented ROM`] | **0.75**, 3.4 | 1.84, 2.6 | 21.0, 0.9 | 21.4, 1.3 | F16 28× |
| [`16x16 movie`] | **0.52**, 2.5 | 1.12, 1.5 | 38.4, 0.3 | 39.9, 0.9 | F16 74× |
| All eight | 35.1 | 53.8 | 177 | 154 | best per content: **19.4** |

F16 is the safe default: its worst case is 2.6× behind, while plain cells are up to 74× behind because one moving signal forces a whole 256×256 region to be stepped. The step matters as much as the engine: the ROM learned through 64-generation steps needs 2,112 generations (35.6 ms), through 16-generation steps 528 (9.8 ms); Table XXX follows the step down to 8 generations. Choosing per content is worth 1.8× on this mix, all of it from the ROM. At the bit-plane kernel's rate ($2.9 \cdot 10^{11}$) the best engine per content stays the same, although two lower places swap (F32 and C64 on the ROM, C64 and C16 on `squares`): uniform F16 costs 29.1 ms instead of 35.1 and the best engine per content 15.2 instead of 19.4.

**TABLE XXVI.** Algorithm 3 against uniform F16 (8×8 base tiles, 16-generation steps; model)

| Universe | Uniform F16 | GHL controller |
|---|---|---|
| [Mixed]: ROM, 6 [`chaotic`], 6 counters, movie, [`squares`], display; 4.9 M live cells, 4,096 gens | 35.0 ms, 257 MiB | **32.6 ms, 147 MiB** |
| [ROM][lotr1.PPMd-244K.rle] alone, 2,112 gens | 24.7 ms, 200 MiB | **13.2 ms, 97 MiB** |
| [counter], 16,384 gens | 0.67 ms | 0.67 ms (never leaves F16) |
| 8 perturbed [`chaotic`], 8,192 gens | 5.42 ms | 5.42 ms (never leaves F16) |

Uniform F16 costs 0.67 and 5.42 ms here against 0.62 and 5.21 ms in Table XXIII because this table steps 16 generations at a time and Table XXIII 64.

These are model times, and every gain from plain cells in Tables XXV to XXVIII rests on how the model steps them: as contiguous blocks of regions that share their halos, as GHL's plain kernel would, which is not built. The reference engine that supplies the operation counts steps each plain-cells region instead as an isolated window twice its side. Priced from its counters directly, the controller loses: 68.8 ms against 32.2 ms for uniform F16 on the mixed universe and 32.4 against 23.5 ms on the ROM, with the counter and `chaotic` unchanged.

**TABLE XXVII.** Algorithm 3 on Hutton32b by region size at 16-generation steps: model time (ms) on the universes of Table XXVI, the controller's mode changes on the mixed universe, and plain cells per region (C16 of Table XXV) on the ROM and the counter

| Region | Mixed | ROM | Counter | 8 perturbed `chaotic` | Sum | Mode changes, mixed | Plain cells, ROM | Plain cells, counter |
|---|---|---|---|---|---|---|---|---|
| 64×64 | **28.7** | **13.0** | 0.92 | 5.71 | **48.3** | 2,651 | **8.5** | **1.3** |
| 128×128 | 30.4 | 13.2 | 0.78 | 5.42 | 49.8 | 621 | 9.1 | 2.5 |
| 256×256 | 32.6 | 13.2 | **0.67** | 5.42 | 51.9 | 157 | 9.8 | 3.8 |
| 512×512 | 46.2 | 13.2 | 0.69 | 5.42 | 65.6 | 36 | 11.2 | 7.5 |
| 1024×1024 | 106.4 | 18.5 | 0.70 | 5.42 | 131.0 | 11 | 14.9 | 29.2 |
| Uniform F16, for reference | 35.0 | 24.7 | 0.67 | 5.42 | 65.8 | | | |

The region of 256×256 is not the model's optimum. A smaller region confines plain cells to where content is new: they cost less at every size down, 8.5 ms on the ROM at 64×64 against 9.8 ms at 256×256 and 14.9 ms at 1024×1024, and the controller is 7 % cheaper on the mixed universe at 128×128 and 12 % at 64×64. A smaller region also gives each decision fewer samples: on the mixed universe the controller changes mode 2,651 times at 64×64 against 157 at 256×256, and on the counter, where it should stay at F16, the switching costs 16 % at 128×128 and 37 % at 64×64. Its prices for plain cells assume a fixed halo of 30 %, whatever the region (the time charged counts the exact halo), so plain cells look cheaper to it than they are in small regions. Over the four universes 64×64 and 128×128 come out 7 % and 4 % below 256×256, and every larger region is worse. Priced from the engine's counters instead, the controller costs 54–69 ms on the mixed universe at every region size against 32.2 ms for uniform F16, so the ranking of region sizes is the model's. What the region should be once the choice of engine is right, and at which step, is the subject of the region model below.

**TABLE XXVIII.** Algorithm 3 on Life by region size: 16×16 base tiles, floor F32 with F64 and plain cells as its alternatives, 16-generation steps, priced at the Life kernel's rate as in Table XXIV; model time (ms) per universe, the controller's mode changes over all five, and plain cells per region alone on the soup and the Unit Life Cell (not run above 256×256)

| Region | Random soup (`life-soup`), 512 × 512, 1,024 gens | [Unit Life Cell], 11,520 gens | [Metapixel galaxy], 4,096 gens | [catacryst], 4,096 gens | [gotts-dots], 4,096 gens | Sum | Mode changes | Plain cells, soup | Plain cells, Unit Life Cell |
|---|---|---|---|---|---|---|---|---|---|
| 64×64 | **0.61** | 1.19 | 1.44 | **0.84** | 0.54 | 4.62 | 2,114 | **0.54** | **1.43** |
| 128×128 | 0.66 | 2.28 | 1.91 | 0.96 | 0.60 | 6.41 | 663 | 0.73 | 2.75 |
| 256×256 | 0.67 | 2.84 | 2.35 | 0.88 | **0.49** | 7.23 | 177 | 1.07 | 4.50 |
| 512×512 | 0.67 | 2.90 | 1.38 | 0.85 | **0.49** | 6.29 | 24 | | |
| 1024×1024 | 1.34 | 0.51 | **1.22** | 0.85 | **0.49** | 4.41 | 1 | | |
| Uniform F32, for reference | 1.35 | **0.49** | **1.22** | 0.85 | **0.49** | **4.40** | | | |

On Life the controller, with the thresholds set on Hutton32b, does not pay. On the soup it halves the time at every region up to 512×512 (0.61–0.67 ms against 1.35 ms for uniform F32), as plain cells alone would (0.54 ms at 64×64). On recurring content it loses: the Unit Life Cell costs 1.19–2.90 ms against 0.49 ms, because a region in plain cells is stepped whole, while F32 brute-forces only the windows that miss: at 256×256 the controller makes fewer memo inserts than F32 (84,379 against 109,550) but 36 times its cell evaluations ($7.3 \cdot 10^{9}$ against $2.0 \cdot 10^{8}$), on a universe of 4,668 live cells in 511 × 511; the metapixel galaxy costs up to 1.9× uniform F32. At 1024×1024 the controller hardly switches and matches F32. Summed over the five universes no region beats uniform F32 (4.40 ms; 4.41 at 1024×1024, 4.62 at 64×64, 7.23 at 256×256). As built, the controller is therefore switched off for Life, and the memo engine runs at F32 in every region; Algorithm 1 still chooses the engine per universe, the plain kernel for the soup. Priced from the engine's counters, the controller gains nothing on the soup either (1.25–1.45 ms against 1.32 ms for F32). A controller with thresholds set for Life is not built.

*The region model.* In both sweeps the best region lies at an end of the range and moves with the universe, because every row answers two questions at once: what an engine costs in a region of that size, and how well Algorithm 3 chooses between the engines. A model of the first question, in three parts, separates the two and gives the region for any rule.

First, requests and misses at and above a level do not depend on the engine below it. A floor run therefore knows which regions plain cells would step: a region with content is stepped when a region-level window misses in it or next to it. Priced in this way from the floor run, plain cells cost what the plain-cells runs of Tables XXVII and XXVIII charged, to within $10^{-4}$ ms on all 16 pairs of universe and region, and the price also exists where plain cells were not run.

Second, a region of side $s$ stepped for $T$ generations costs $q$ times its $s^{2} T$ cell-updates:

$$q = 1 + \eta + \gamma + \varepsilon, \qquad \eta \le \frac{2(T-1)}{s} \left( 1 + \frac{2T-1}{3s} \right), \qquad \gamma = \frac{c_v \rho}{b^{2} T}, \qquad \varepsilon = \frac{c_m \rho}{s^{2} T} \qquad (7)$$

Here $\eta$ is the halo, zero inside a block of stepped regions and at its bound for a region stepped alone; $\gamma$ is the conversion of the region to tile IDs once per step, with $c_v = 4.8$ probes per base tile of side $b$; and $\varepsilon$ is the memo at and above the region, with $c_m$ between 13 and 68 probes per stepped region, more where more of the tree above the regions misses. The rule enters through $\rho$ alone, and because the floor ties the base tile to $\rho$ ($b^{3} \approx 10 \rho$ for both rules), $\gamma$ and $\varepsilon$ are the same for every rule once step and region are counted in base tiles: a step of one base tile's side adds 47 % of conversion for Hutton32b ($b = T = 8$) and 44 % for Life ($b = T = 16$). At 16-generation steps and 64×64 regions $q$ is 1.27–1.49 on the Hutton32b universes and 1.62–1.99 on those of Life, where the memo alone adds 10–39 % against 1–3 %.

Third, the cells that plain cells step grow with the region, because a region is stepped whole. With $\Omega(s)$ the cell-updates of the stepped regions, $s^{2} T$ times their number, and $c$ the time of one cell evaluation,

$$C_\text{cells}(s) = c \cdot q(s) \cdot \Omega(s), \qquad \alpha = \frac{\partial \ln \Omega}{\partial \ln s} \qquad (8)$$

Between neighbouring sizes $\alpha$ is 0.11–0.42 for the ROM, a rectangle of new content of which only the rim grows; 0.5–1.1 for the soup; and 0.5–2.3 elsewhere, in the mixed universe and in patterns whose new content is a few moving signals or lies inside one region, so that the number of stepped regions hardly falls as they grow. At a fixed step $q$ falls with the region only through the halo and the memo, $\partial \ln q / \partial \ln s = -(\eta + 2\varepsilon)/q$, which is 0.03–0.19 for Hutton32b and 0.18–0.47 for Life at 64×64 and less above. $\alpha$ exceeds it between all neighbouring sizes but three, pairs of sizes at which a small pattern fills the same cells, so that the two prices differ by less than 1 %. **At a fixed step the cheapest region is therefore the smallest, four steps wide**: plain cells in every region cost 8.46 ms at 64×64 and 14.9 at 1024×1024 on the ROM, and 0.54 and 4.00 on the soup.

**TABLE XXIX.** The engine per region chosen in hindsight: per region, plain cells or the floor, whichever the floor run prices lower over the whole run, assigned and then run. Model time (ms) at 16-generation steps on the universes of Tables XXVII and XXVIII, with Algorithm 3 from those tables and plain cells in every region as the floor run prices them

| Region | | | | | | Sum | Algorithm 3, sum | Plain cells in every region, sum |
|---|---|---|---|---|---|---|---|---|
| ***Hutton32b*** | *Mixed* | *ROM* | *Counter* | *8 perturbed `chaotic`* |  | | | |
| 64×64 | **18.0** | **8.47** | **0.63** | **4.97** |  | **32.1** | **48.3** | **81.5** |
| 128×128 | 18.7 | 8.78 | **0.63** | 5.40 |  | 33.5 | 49.8 | 133.8 |
| 256×256 | 18.7 | 8.76 | **0.63** | 5.34 |  | 33.5 | 51.9 | 165.0 |
| 512×512 | 23.4ᵃ | 8.75ᵃ | 0.64ᵃ | 5.39ᵃ |  | 38.1ᵃ | 65.5 | 422.7 |
| 1024×1024 | 35.0ᵃ | 13.7ᵃ | 0.65ᵃ | 5.37ᵃ |  | 54.7ᵃ | 131.0 | 740.3 |
| Uniform F16, for reference | 35.0 | 24.7 | 0.67 | 5.42 |  | 65.8 | | |
| ***Life*** | *Random soup* | *Unit Life Cell* | *Metapixel galaxy* | *catacryst* | *gotts-dots* | | | |
| 64×64 | **0.50** | **0.49** | 1.25 | **0.74** | **0.46** | **3.44** | 4.62 | **6.24** |
| 128×128 | 0.57 | **0.49** | 1.40 | 0.80 | 0.47 | 3.73 | 6.41 | 15.6 |
| 256×256 | 0.58 | **0.49** | 1.34 | 0.84 | 0.49 | 3.74 | 7.23 | 51.8 |
| 512×512 | 0.58ᵃ | 0.50ᵃ | **1.20**ᵃ | 0.84ᵃ | 0.49ᵃ | 3.61ᵃ | 6.29 | 207.0 |
| 1024×1024 | 1.31ᵃ | 0.50ᵃ | **1.20**ᵃ | 0.84ᵃ | 0.49ᵃ | 4.34ᵃ | **4.41** | 601.2 |
| Uniform F32, for reference | 1.35 | 0.49 | 1.22 | 0.85 | 0.49 | 4.40 | | |

ᵃ The choice as the floor run prices it. It is run for regions up to 256×256; above that the reference engine steps plain-cells regions cell by cell for minutes.

Table XXIX takes the choice of engine out of the controller's hands: per region, the engine that the floor run prices lower over the whole run is assigned in hindsight, and the assignment is run. On Hutton32b it costs 32.1 ms at 64×64 against 48.3 for Algorithm 3 and 65.8 for uniform F16, and it grows with the region as the model says, to a priced 54.7 ms at 1024×1024; Algorithm 3 is 49–55 % above it up to 256×256 and further above in larger regions. On Life, where Algorithm 3 never beats uniform F32, the choice costs 3.44 ms at 64×64 against 4.40: plain cells in the soup (0.50 ms against 1.35) and in part of catacryst and gotts-dots (65 of 207 and 23 of 132 regions), and on the Unit Life Cell the floor's 0.49 ms. What Algorithm 3 loses, it loses on entry. It enters plain cells when a region's floor misses outweigh its cells for two or three steps; such bursts end as the floor learns, a region in plain cells learns nothing below itself, and the controller leaves it lazily. The smaller the region, the more easily one burst fills it, which is why the counter costs 0.92 ms at 64×64 where the choice in hindsight costs 0.63. **The limit of Algorithm 3 is its entry rule, not the region.**

The price per region has a blind spot of its own. Memo entries are shared, so a region that pays to learn content which other regions then reuse looks dear when it is priced alone. At 16-generation steps the price is within 1.2 % of the run on the Hutton32b universes, the soup and the Unit Life Cell; it is up to 8 % low on catacryst and gotts-dots and 14–26 % low on the metapixel galaxy, which is built from copies of one cell, so that the choice costs 1.25 ms there at 64×64, above the 1.22 ms of uniform F32. The eight `chaotic` copies show the same at 8-generation steps (13 % low). And like every gain from plain cells in this section, that of the choice exists only for regions stepped as blocks: priced from the engine's counters, with each plain-cells region an isolated window twice its side, it costs 145.3 ms on Hutton32b at 64×64 against 60.8 for uniform F16.

*The step.* A region is at least four steps wide, so the smallest region is tied to the step: $s = 4T$. Along that line $\gamma$ falls as $1/T$ and $\varepsilon$ as $1/T^{3}$, while $\Omega$ grows with the region and with the time that content takes to recur, $\mathrm{lcm}(P, T)$ generations for content of period $P$. With $\lambda = \partial \ln \Omega / \partial \ln T$ at a fixed region, plain cells are cheapest where

$$\frac{\gamma + 3\varepsilon}{q} = \alpha + \lambda \qquad (9)$$

The left side is nearly one function of $T/b$ for both rules: 0.44–0.56 for Hutton32b and 0.47–0.81 for Life at a step of one base tile's side, where their memos differ most, and 0.20–0.25 at two, 0.09–0.10 at four and 0.04–0.05 at eight for both. The right side belongs to the content. The ROM recurs after 33 steps at every step from 8 to 64 generations, so $\lambda = 1$ and the shortest step wins: plain cells in every region cost 5.08, 8.46, 16.8 and 35.5 ms at steps of 8, 16, 32 and 64 generations. The soup never recurs ($\lambda = 0$), and its $\alpha$ of about 0.5 meets the left side at one base tile's side: 0.54 ms at 16 generations, 0.64 at 32, 0.88 at 64. Where the memo engine carries a universe, the step works through the floor instead: the hashing above the floor is paid once per step, and the Unit Life Cell's falls from step to step, 0.35, 0.27, 0.24, 0.23 and 0.22 ms at 16 to 256 generations.

**TABLE XXX.** Region and step together: regions four steps wide, uniform floor / engine per region chosen in hindsight (model ms), on the universes and at the floors of Table XXIX

| Step, region | | | | | | Sum: uniform floor | Sum: engine per region |
|---|---|---|---|---|---|---|---|
| ***Hutton32b***, 8×8 base tiles | *Mixed* | *ROM* | *Counter* | *8 perturbed `chaotic`* |  | | |
| 8, 32×32 | 32.8 / **14.3** | 22.4 / **5.08** | 0.71 / 0.70 | 5.52 / 4.99 |  | **61.4** | **25.1** |
| 16, 64×64 | 35.0 / 18.0 | 24.7 / 8.47 | 0.65 / 0.63 | 5.42 / **4.97** |  | 65.8 | 32.1 |
| 32, 128×128 | 35.5 / 25.6 | 25.3 / 15.7 | 0.63 / **0.61** | 5.28 / 5.27 |  | 66.7 | 47.1 |
| 64, 256×256 | 35.6 / 35.4 | 25.5 / 25.3 | 0.62 / **0.61** | 5.21 / 5.17 |  | 66.9 | 66.5 |
| ***Life***, 16×16 base tiles | *Random soup* | *Unit Life Cell* | *Metapixel galaxy* | *catacryst* | *gotts-dots* | | |
| 16, 64×64 | 1.35 / **0.50** | 0.49 / 0.49 | 1.22 / 1.25 | 0.85 / 0.74 | 0.49 / 0.46 | 4.40 | 3.44 |
| 32, 128×128 | 1.33 / **0.50** | 0.42 / 0.42 | 1.18 / 1.33 | 0.74 / 0.70 | 0.43 / 0.42 | 4.10 | 3.37 |
| 64, 256×256 | 1.33 / 0.51 | 0.39 / 0.38 | 1.18 / **1.16** | 0.70 / 0.70 | 0.41 / **0.41** | 4.01 | **3.16** |
| 128, 512×512 | 1.33 / 0.58ᵃ | 0.37 / **0.37**ᵃ | 1.19 / 1.17ᵃ | 0.69 / **0.69**ᵃ | 0.41 / **0.41**ᵃ | 3.99 | 3.22ᵃ |
| 256, 1024×1024 | 1.33 / 1.33ᵃ | 0.37 / **0.37**ᵃ | 1.18 / **1.16**ᵃ | 0.69 / **0.69**ᵃ | 0.41 / **0.41**ᵃ | **3.98** | 3.96ᵃ |

ᵃ Priced, not run, as in Table XXIX.

![The engine per region by region size](research/figures/region_model.svg)

**Fig. 5.** Model time of the engine per region over the uniform floor of each rule at 16-generation steps, summed over the universes of Table XXIX: Algorithm 3; the engine per region chosen in hindsight, both at 16-generation steps; and the same choice with regions four steps wide (dashed: the step is a quarter of the side). Above 256×256 the choice is priced, not run.

Table XXX and Fig. 5 give the answer for both rules. Hutton32b's universes are carried by the ROM, and their best region is the smallest that 8×8 base tiles admit: at 8-generation steps and 32×32 regions the engine per region costs 25.1 ms, against 32.1 at 16 generations and 64×64 and 65.8 for uniform F16; the uniform floor alone gains 7 % from the shorter step (61.4 ms). At the bit-plane kernel's rate the order stands (the ROM in plain cells: 3.82, 5.88, 11.1 and 22.8 ms). Life's universes are carried by the memo, and the engine per region is cheapest at 64-generation steps and 256×256 regions, 3.16 ms against 3.44 at 16 generations, within 2 % of that at 128 generations; at 256 generations the soup's plain cells no longer pay and the choice returns to the uniform floor (3.96 against 3.98 ms). The two rules differ here because their universes do, not because (7)–(9) do: counted in base tiles the price of a stepped region is the same, periodic new content wants the shortest step under either rule, and content that the memo carries wants a longer one. Priced from the engine's counters, the choice again gains nothing (69.7 ms against 61.2 for uniform F16 at 8-generation steps).

For a rule of Golly's family GHL therefore sets the region from the step, four steps wide, and the step from the base tile: one base tile's side while periodic content is new, two to eight where the memo engine carries the universe, with plain cells in the regions that a floor run prices lower. A controller that makes that choice while the universe runs is not built: Algorithm 3 is the closest that was, and its entry rule is where it falls short.

Three earlier controllers did not work (64-generation steps, 4×4 base tiles). Walking down one level at a time from plain cells cost 97.8 ms on the ROM's learning phase against 38.6 ms for plain cells and 40.4 ms for F16 throughout: the first step down is a 256×256 brute window, the most expensive mode there is, so the experiment always failed. Whole-step trials of the next finer level cost 64.1 ms on the mixed universe against 55.1 ms for uniform F16 and 46.8 ms for the best fixed mode per region. Sampled evidence with 64-generation steps cost 78.5 ms, because plain cells learn the ROM four times slower at that step and mode boundaries cost a halo that a contiguous block would not.

**TABLE XXXI.** Dispatch time per generation of each engine (fixed-capacity dispatches at 3.4 µs), independent of the universe's size, and the active area at which each becomes the best engine

| Engine | Generations per floor wave | Dispatches per generation | Dispatch time per generation | Best for, byte-LUT pricing | Best for, bit-plane pricing |
|---|---|---|---|---|---|
| Flat sweep, hits only, 16×16 tiles | 8 | 0.125 | 0.42 µs | | |
| Plain cells | 1 | ≈1.1 | 3.7 µs | below ≈ 0.7 M active cells | below ≈ 1.0 M |
| F32 | 8 | ≈2.5 | 8.5 µs | 0.7–8 M | 1.0–13 M |
| F16 | 4 | ≈4 | 13.6 µs | above ≈ 8 M | above ≈ 13 M |
| F8 | 2 | ≈7 | 23.8 µs | | |

The thresholds use the counter's measured work per region and generation: 38 ns at F16, 81 ns at F32 and 575 ns as isolated plain cells, or 33, 59 and 377 ns at the bit-plane rate. The shared-tile kernel cuts the plain-cells dispatch time from 3.7 µs to 1.3–1.8 µs per generation on small grids (sixteen generations in one dispatch of about 20 µs); the other rows and the thresholds were not recomputed for it. The recursion itself has not run on the GPU; its rows are dispatch counts priced at the measured 3.4 µs.

#### VI-H. CPU kernels

The circuit also changes the host side. Table XXXII gives one i5-6600K thread ([`bench/`]; all engines compared cell by cell before timing; ranges span two sets of runs, which differed by up to 30 %).

**TABLE XXXII.** Cell-updates per second on one CPU thread

| Engine | Uniform random states | Tiled counter |
|---|---|---|
| byte LUT, 32 MiB | $4.8\text{–}7.2 \cdot 10^{7}$ | $3.3\text{–}6.0 \cdot 10^{8}$ |
| form A, scalar circuit | $1.5\text{–}2.5 \cdot 10^{7}$ | $1.4\text{–}2.5 \cdot 10^{7}$ |
| form C, five loads from 15 KB | $3.2\text{–}4.5 \cdot 10^{8}$ | $2.6\text{–}4.4 \cdot 10^{8}$ |
| form B, `u64` | $0.9\text{–}1.7 \cdot 10^{9}$ ($2.3\text{–}2.8 \cdot 10^{9}$ on long rows with `target-cpu=native`) | $0.9\text{–}1.7 \cdot 10^{9}$ ($2.2\text{–}2.8 \cdot 10^{9}$) |
| form B, 256-bit AVX2 | $3.0\text{–}4.5 \cdot 10^{9}$ | $2.7\text{–}4.4 \cdot 10^{9}$ |

Bit-planes are 2.0–3.5× the table on real content in portable `u64` code and 6–8× with AVX2, and 17–73× on random states. A core's brute-force rate rises to $0.9\text{–}4.5 \cdot 10^{9}$ while an out-of-cache probe stays near $10^{7}$/s (assumed, as in Section III-C), so the host's $\rho$ moves from 30–60 to a few hundred. By (3) the host recursion's floor then belongs at 16×16 tiles as well. That is an inference: the engine of Table XXII steps its 16×16 floor windows through the LUT and was not rebuilt with the circuit.

On all four cores, with one band of rows per thread, the bit-sliced forms reach $6.3\text{–}6.7 \cdot 10^{9}$ cell-updates/s on random states and $6.1\text{–}6.2 \cdot 10^{9}$ on a $4096^{2}$ grid that holds the ROM (372 gens/s), 1.8× one AVX2 thread, and the 256-bit form gains nothing over `u64`; that suggests the host's memory bandwidth as the limit, which was not measured. This is the CPU column of Table XI; the GPU's bit-plane kernel is 62× it.

#### VI-I. Circuits compiled from rule tables

The circuit of Section IV-C began as a network written by hand from the meaning of the states. For a rule given as a Golly table that step can be left out. [`ruletable2netlist`], a Rust crate with no dependency outside the repository, compiles the table to a netlist of the form the bit-plane kernels evaluate, checks the netlist against the table and makes it smaller, without a manual step. It reads the table format of Golly's loader [\[2\]] in full: the four neighbourhoods, up to 256 states, variables, bound variables and variables as the new state, and every symmetry, `permute` included.

*From the table to a network.* Each line of the table, under each symmetry, is a transition: a set of states per cell, the groups of cells bound to one variable, and the new state, which is a state or a copy of a cell. The first transition that matches a neighbourhood applies, and a neighbourhood that matches none keeps its state. The transitions are first simplified in the manner of multiple-valued two-level minimisation [\[30\]]: a transition is removed if the later ones give the same state wherever it is the first to match, and a cell's set of states is widened, to every state where that is possible, if no result changes. Each such step is checked on all the neighbourhoods it touches. The same is done once per bit of the state, where only that bit has to stay the same. The network then has one predicate per cell and set (a Shannon expansion over the bits of the state, the codes that are no state being free). The conditions of the transitions are sums of products of these predicates and of the centre's bits, and the divisors that many products share are extracted and built once [\[31\]]: a condition such as "an excited arrow from the west, or from the south, or from another side" becomes one signal for all the transitions that test it. A chain gives earlier groups of transitions priority over later ones, for the whole state or for each bit. The network is compared with the table on every neighbourhood of the rule, 64 per machine word, which for the $2^{25}$ neighbourhoods of a 32-state rule on the von Neumann neighbourhood is a fraction of a second.

*The rule's own symmetry.* A rule may look the same after a quarter turn of the grid if the states are relabelled with it, an arrow that points east becoming one that points north, although its table spells out every direction. The compiler finds the relabelling from the function: it pairs each state with the one that does the same things one turn on, as a centre and as a neighbour, improves the pairing by exchanges on the neighbourhoods with one cell that is not state 0, and then checks every centre state on all neighbourhoods, because a table may keep the symmetry for some centre states and break it for others (a fixed priority among inputs that arrive together breaks it). The centre states that turn into one another have an orientation, and one table serves them all: the transitions of orientation 0, their conditions read through the centre's orientation and their results turned back. A cell that many of these transitions test for sets the turn does not change, such as the cell an arrow points at, is selected once by the orientation, bit by bit, and tested there. A test that all the neighbours share, each for the set as it sees it, or all but the one at a fixed place for the orientation, is one signal ("an excited input from any side but the one I point at"), and a set that the function allows to grow to the set with all its turned images is grown, so that it reads the same whichever way the centre points. The transitions then decide which result applies, one signal per result, and the bits of the next state follow from those signals.

*Optimisation.* The network is reduced by resubstitution with observability don't-cares, guided by simulation [\[32\]], [\[33\]]. Every node is simulated on some thousands of neighbourhoods. Where a node's value does not reach an output it is free; if a constant, another node, one or two new gates over other nodes, or a selection between two nodes by a third agree with it everywhere else, it is replaced, and the nodes that only it used disappear. A replacement is kept only if the network becomes smaller and still equals the table on every neighbourhood; a neighbourhood that refutes a replacement joins the simulated ones. When no replacement makes the network smaller it is changed and the sweeps resume, for as long as the time allowed lasts. The change is one of two. Replacements that leave the size unchanged are applied to a third of the nodes; or the whole network is derived again through a cover by cuts, the way synthesis tools restructure a network [\[29\]]: every node is a function of at most four to six nodes below it, cuts that cover the outputs with little logic are chosen, and each chosen node is built from its truth table alone, by decomposition over one variable at a time. One time in three, the trees of AND nodes and of XOR nodes are taken apart and paired again instead, the pairs that most trees share first. The network that results computes the same function on every neighbourhood with other signals for the sweeps to work with. Fewest nodes is not fewest gates, since a node that is read in both polarities costs an inverter, so the last sweeps keep a replacement only if nodes and inverters together go down. At the end AND nodes become AND or OR gates and XOR nodes choose the polarity of their inputs so that the fewest inverters are needed. The search is bounded by time, so two runs give different circuits; what is reported here are the circuits kept in [`compiled/`], and every figure about them is read off those files.

**TABLE XXXIII.** Circuits of the two 32-state rules; nodes are two-input AND and XOR nodes with complemented edges, gates are what a kernel evaluates. Each was read back from its file and found equal to its rule table on all $2^{25}$ neighbourhoods and to the table of next states that the harness computes on its own, and a 40×40 soup of uniform random states run for 16 generations by the table, by the netlist and by Golly ends in the same cells

| Circuit | Rule | Nodes | Gates | AND, OR, XOR, NOT | Depth |
|---|---|---|---|---|---|
| compiled from [`Hutton32b.rule`][Hutton32b.rule] | Hutton32b | 316 | **353** | 155, 97, 64, 37 | 69 |
| compiled from [`Hutton32.table`] | Hutton32 | 303 | **344** | 157, 77, 69, 41 | 81 |
| the optimiser started from the 367-gate circuit | Hutton32b | 287 | **318** | 133, 98, 56, 31 | 57 |
| the 367-gate circuit of Section IV-C | Hutton32b | 316 | **367** | 165, 137, 14, 51 | 25 |

*The two 32-state rules.* Hutton32b's 315 transitions are 226 after simplification and Hutton32's 296 are 218. For Hutton32b the compiler finds a quarter turn under which 26 of the 32 centre states are symmetric; 16 of them, the transmission states, have an orientation, and 36 transitions of orientation 0 serve them all. The networks as built have 838 and 914 nodes (955 and 1,038 gates). The compiled circuits (Table XXXIII) have 353 and 344 gates. The circuit of Hutton32b that was started by hand from the meaning of its states and then optimised by resubstitution and ABC has 367; Hutton32 had no circuit before. Started from the 367-gate circuit itself, the compiler's optimiser reaches 318 gates. Counted by the cells a gate depends on, the compiled circuit of Hutton32b spends 97 gates on single cells and 256 on several, the 367-gate circuit 110 and 257. The compiled circuits are deeper (depth 69 and 81 against 25); a kernel that evaluates the gates of a thread in sequence pays for their number, not for their depth.

*On the GPU.* The plain bit-plane kernel takes a compiled circuit as it takes the 367-gate one, as one WGSL function. With each of the two compiled circuits it stepped 2048×2048 cells of uniform random states for eight generations and ended in the cells that the rule's table gives on the CPU (0 of 4,194,304 differ); for Hutton32 this is the first bit-plane run of that rule. Its rate with a compiled circuit was not measured. The chained evaluations of Section VI-C say what to expect: two evaluations of the 367-gate circuit in sequence, 734 gates, pass $2.4 \cdot 10^{11}$ cell-updates/s against $3.0 \cdot 10^{11}$ for one, so circuits of 344 and 353 gates should run at about the rate of the 367-gate one. That is an expectation from gate counts, not a measurement.

**TABLE XXXIV.** The rule tables Golly 5.1 ships, compiled to the network as built from the transitions as written, without simplification or optimisation; a soup is as in Table XXXIII

| Rule | States | Neighbourhood, symmetries | Transitions: written, with symmetries | Nodes as built | Compared on | Soup against Golly |
|---|---|---|---|---|---|---|
| Banks-I | 2 | vonNeumann, rotate4reflect | 3, 9 | 17 | all $2^{5}$ | agrees |
| Banks-II | 3 | vonNeumann, rotate4reflect | 17, 70 | 90 | all 243 | agrees |
| Banks-III | 2 | Moore, rotate4reflect | 32, 144 | 172 | all $2^{9}$ | agrees |
| Banks-IV | 4 | vonNeumann, rotate4reflect | 56, 220 | 263 | all $2^{10}$ | agrees |
| Byl-Loop | 6 | vonNeumann, rotate4 | 144, 561 | 1,241 | all 7,776 | agrees |
| Chou-Reggia-1 | 8 | vonNeumann, rotate4 | 174, 667 | 1,413 | all $2^{15}$ | agrees |
| Chou-Reggia-2 | 8 | vonNeumann, rotate4 | 65, 248 | 538 | all $2^{15}$ | agrees |
| Circle | 17 | Moore, rotate4reflect | 55, 237 | 606 | 4,201,244, a sample | agrees |
| Codd | 8 | vonNeumann, rotate4 | 286, 1,113 | 1,594 | all $2^{15}$ | agrees |
| Codd2 | 8 | vonNeumann, rotate4 | 289, 1,125 | 1,593 | all $2^{15}$ | agrees |
| Devore | 8 | vonNeumann, rotate4 | 461, 1,824 | 2,842 | all $2^{15}$ | agrees |
| Display256 | 256 | Moore, none | 0, 0 | 0 | 4,198,400, a sample | agrees |
| Evoloop-finite | 10 | vonNeumann, rotate4 | 132, 515 | 2,243 | all 100,000 | agrees |
| Evoloop | 9 | vonNeumann, rotate4 | 132, 515 | 2,208 | all 59,049 | agrees |
| HPP | 34 | vonNeumann, none | 32, 32 | 75 | all 45,435,424 | agrees |
| Langtons-Loops | 8 | vonNeumann, rotate4 | 219, 857 | 1,651 | all $2^{15}$ | agrees |
| MarBlocks-3-rep | 3 | Moore, rotate4reflect | 14, 46 | 144 | all 19,683 | agrees |
| MarBlocks-5-rep | 5 | Moore, rotate4reflect | 44, 188 | 530 | all 1,953,125 | agrees |
| MarBlocks-7-rep | 7 | Moore, rotate4reflect | 96, 474 | 908 | all 40,353,607 | agrees |
| MarBlocks3-OT-2x2-minimal | 3 | Moore, permute | 14, 2,188 | 302 | all 19,683 | agrees |
| MarBlocks5-OT-2x2-minimal | | permute | more than 20,000 with symmetries | not compiled | | |
| MarBlocks7-OT-2x2-minimal | | permute | more than 20,000 with symmetries | not compiled | | |
| Perrier | 64 | vonNeumann, none | 637, 637 | 2,321 | all $2^{30}$ | agrees |
| SDSR-Loop | 9 | vonNeumann, rotate4 | 142, 547 | 2,367 | all 59,049 | agrees |
| Tempesti | 10 | Moore, none | 1,026, 1,026 | 3,154 | all 1,000,000,000 | agrees |
| WireWorld | 4 | Moore, rotate8 | 6, 30 | 96 | all $2^{18}$ | agrees |
| Worm-1040512 | 17 | Moore, none | 85, 85 | 401 | 4,199,420, a sample | agrees |
| Worm-1042015 | 17 | Moore, none | 85, 85 | 398 | 4,199,420, a sample | agrees |
| Worm-1042020 | 17 | Moore, none | 85, 85 | 401 | 4,199,420, a sample | agrees |
| Worm-1252121 | 17 | Moore, none | 85, 85 | 397 | 4,199,420, a sample | agrees |
| Worm-1525115 | 17 | Moore, none | 85, 85 | 401 | 4,199,420, a sample | agrees |
| Worm-complement | 17 | Moore, none | 2, 2 | 42 | 4,198,424, a sample | agrees |
| Worm-shared | 17 | Moore, none | 0, 0 | 0 | 4,198,400, a sample | agrees |

*Other rules.* Golly 5.1 ships 33 rule tables (Table XXXIV). 31 compile. 22 of them have at most $2^{30}$ neighbourhoods, and their networks equal the tables on every one. The other nine have 17 states or more on the Moore neighbourhood; their networks are compared with the tables on 4.2 million neighbourhoods (four million drawn at random, and for every transition some that match it and some that just miss it), and are tested, not proven. For all 31 the soup ends in the same cells by the table, by the network and by Golly. The two tables that do not compile state rules by counts of neighbours through the `permute` symmetry, which the compiler expands into more than 20,000 transitions each; such rules call for counting the neighbours of each state, as the adder tree of Section IV-C does for two states, and that form was not built. The optimisation is applied only where every neighbourhood can be enumerated, because a replacement that is right on a sample of neighbourhoods can be wrong on others; a network that cannot be proven stays as built, where it follows the transitions of the table one to one. Table XXXIV lists the networks as built for all rules; optimising them is the procedure of Table XXXIII and was not part of this evaluation.

### VII. Discussion

#### VII-A. Projected miss path

The on-GPU miss path is a composition of measured parts. Per tile-step at 16×16 tiles,

$$t = \frac{1}{R_P} + \mu \left( \frac{4 V_L}{R_B} + \frac{2}{R_I} + t_\text{gather} \right) \approx 0.27\ \text{ns} + \mu \cdot 50\ \text{ns} \qquad (10)$$

Here $1/R_P$ is one probe out of cache, $4 V_L / R_B$ = 44 ns brute-forces the $2s \times 2s$ window with the byte-LUT kernel, $2/R_I$ = 1.5–2 ns pays two inserts, and $t_\text{gather}$, copying the four tiles of a missed window into the atlas, is taken as about 4 ns; that last term is an estimate, not a measurement.

**TABLE XXXV.** Projected rates of memoized stepping with the miss path on the GPU, against GHL's own brute-force engine

| Workload | $\mu$ at 16×16 | Projected cell-updates/s | vs bit-plane brute force ($3.0 \cdot 10^{11}$) |
|---|---|---|---|
| [ROM][lotr1.ANSI-1M.rle] after its first period | 0 | $8.7 \cdot 10^{12}$ (measured, Table XVII) | 29× |
| [Segmented ROM], movies, component sheet | 0.07–0.16 % | $5.9\text{–}6.7 \cdot 10^{12}$ | 20–22× |
| Counter array, non-repeating | 1.7 % | $1.8 \cdot 10^{12}$ | 6.1× |
| [`squares`]-like displays | 3.5 % | $1.0 \cdot 10^{12}$ | 3.4× |
| [`chaotic`]-like | 25 % | $1.6 \cdot 10^{11}$, so brute force: $3.0 \cdot 10^{11}$ | 1× |
| [ROM][lotr1.ANSI-1M.rle] during its first period | 96 % | $4 \cdot 10^{10}$, so plain cells | 0.14× as memo; 1× as plain cells |

The projections assume a universe of $10^{10}$ cells; Golly was not run at that size, so the table compares with GHL's own fallback rather than with Golly. They hold when a sweep contains enough tiles to hide dispatch latency, roughly $10^{5}$ tiles or $2.6 \cdot 10^{7}$ cells. Below that a sweep with misses costs about 53 µs per 8 generations, 6.6 µs per generation against 3.5 µs for one dispatch of the plain kernel, which is why Algorithm 1 does not memoize small universes. A shared tile on the atlas would take a wave from about 53 µs to about 37 µs; that was not run. On the GPU, learning one ROM period would take 0.1–0.5 s instead of the CPU's 84–88 s, and the replicator's 262,144 generations would take 0.4 s of probes plus 5–15 s of wave latency. Batches that overflow the atlas, table rebuilds and the cost of activating blocks are not modelled.

#### VII-B. Where the margin is thin

The closest case is a small universe with constant novelty. On the single counter over $2^{20}$ generations Golly does $2.4 \cdot 10^{10}$ cell-updates/s (625,306 gens/s), the recursion on one CPU thread $2.0 \cdot 10^{10}$ (521,394) and the shared-tile kernel $3.0 \cdot 10^{10}$ (804,105): a 1.3× lead that rests on one machine and on the length of the run. Four times longer, Golly is ahead, and at $2^{24}$ generations the best GHL engine is the recursion, at 0.86× Golly's speed. Below about $10^{6}$ active cells every GPU engine waits for the dispatch, and the host recursion stays in Algorithm 1 for that reason.

#### VII-C. Limitations

* **Not one program.** The GPU results for memoized stepping are hit-path measurements on tables learned by the CPU, on periodic patterns replicated with phase offsets. They establish steady-state rates and correctness, not learning speed on the GPU. The fixed-capacity wave was measured empty; overflow and replay are designed, not built. The racing of executors, table rebuild and cycle detection are specified only.
* **Workloads favour the hit path.** Copies in the composed universes sit at whole-tile offsets; Table XVIII shows that table size and learning grow with every additional alignment class. The sparse universe's active-block list is fixed, so block activation was not exercised.
* **Section VI-G is simulation.** Floors, engines and depth are costed from the reference engine's operation counts; the plain-cells mode is costed, not executed as cells, and the controller was tuned on the same composite it is reported on. The engine per region of Tables XXIX and XXX is chosen in hindsight from a finished run: it measures what the choice is worth and is not a controller.
* **One machine, three rules.** All constants come from one RTX 5060 Ti under wgpu on Windows. Pass, submit and read-back costs varied by up to 5× between runs on different days. Within a set of five runs most figures varied by a few percent; the largest spread, 30 %, was one run of the byte-LUT kernel on 18.7 M cells. GPU timings include the CPU's recording of commands (1.0 µs of a 3.2 µs chained dispatch); GPU timestamp queries were not used. On an 8 GB card of the same bus the brute and out-of-cache probe rates should be similar and memo capacity halves; this was not measured.
* **Miss rates are pattern statistics** measured on fourteen patterns over $10^{4}\text{–}10^{6}$ generations. A circuit whose state space is explored more slowly would keep missing longer.
* **The circuits** are not proven minimal. The kernels of Sections VI-C to VI-H evaluate the 367-gate circuit of Hutton32b. Hutton32 differs from Hutton32b in 74,854 neighbourhoods and has only the compiled circuit of Section VI-I, which ran on the plain kernel alone, so every other bit-plane measurement computes Hutton32b. On the Hutton32 pattern [`squares`] those kernels agree cell for cell with Hutton32 over the 65,536 generations checked, because it never reaches a neighbourhood in which the two rules differ; that does not hold for Hutton32 patterns in general. The compiler's search is local and bounded by time, so that two runs give different circuits, and for a rule with more than $2^{30}$ neighbourhoods its netlist is tested on a sample, not proven. The bit-plane kernel was measured up to $1.07 \cdot 10^{9}$ cells; one binding holds 2 GiB, so a $10^{10}$-cell universe as plain cells (6.3 GB per buffer) would need a kernel spanning several bindings.
* **Life.** Golly's HashLife for Life is specialised (8×8 bit leaves, a 65,536-entry step table) and GHL's reference engine is generic. The Life soups are random fills at density ½; B0, isotropic non-totalistic and many-state Moore rules were not run, and the hexagonal and one-dimensional neighbourhoods have CPU table stepping but no GPU kernel.
* **Baselines.** Golly figures are `bgolly` without rendering at the best of one to seven step sizes, with the published `@TABLE` rule (an `@TREE` is 5–6 % faster) and an 8 GB memory limit on a 16 GB host, which the ROM exhausts; Golly's ROM rate covers the first minute of each run. Interactive figures will be lower. Golly's and the CPU's rates moved by up to 2× between two days of measurement (Appendix A); every ratio divides runs of the same day. No multi-threaded HashLife was compared; the four-core CPU baseline is brute force. The reference engine is unoptimized and never reclaims nodes.
* **Literature.** Sections II and VII rest on a survey run for this paper; sources marked † were read only as abstracts.

#### VII-D. Generality

GHL ran on two rules from opposite ends of Golly's HashLife family with the same code above the brute-force engine: the sweep, the recursion and the claim protocol see only tile IDs, and the reference engine, the hit path and the active-block sweep took Life without change. What the rule changes is the engine and, through its $\rho$, the floor (16×16 windows for Hutton32b, 32×32 for Life) and the thresholds $A_1$ and $A_2$. A rule given as a Golly table gets a circuit from the compiler of Section VI-I, and which of the circuit and a table kernel is its engine is settled by their measured rates. A rule given only as a rule tree, or one whose compiled circuit is too large to pay, would run on a table kernel, as Hutton32 does at $1.85 \cdot 10^{11}$ in the measurements of this paper, or, for many-state Moore rules whose tables do not fit, on a rule-tree kernel; its measured rate would set its floor. Which engine wins is decided by the content more than by the rule: dense new content favours the GPU's brute force in both rules, and small or sparse recurring content favours HashLife's doubling steps in both. The 32-state patterns measured here are dense more often than the Life patterns.

### References of the first design

Sources marked † were read as abstract or secondary summary only. Text in square brackets describes a source whose exact title was not recorded; those entries must be checked against the source before submission.

[1] R. W. Gosper, "Exploiting regularities in large cellular spaces," *Physica D*, vol. 10, no. 1–2, pp. 75–80, 1984, doi: 10.1016/0167-2789(84)90251-3.  
[2] The Golly Gang, Golly 5.1, branch `master`, commit 53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e (2026-11-15); source files [`ghashbase.h`], [`ghashbase.cpp`], [`hlifealgo.cpp`], [`ruletable_algo.cpp`], [`jvnalgo.cpp`]. [Online]. Available: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/  
[3] T. Hutton, "Hutton32.table," Golly rule table repository. [Online]. Available: http://gollygang.github.io/ruletablerepository/downloads/Hutton32.table  
[4] "Hutton32b.rule," Hutton32-Computer repository. [Online]. Available: https://github.com/FredericaBernkastel/Hutton32-Computer/blob/master/doc/Hutton32b.rule  
[5] A. P. Goucher, "lifelib." [Online]. Available: https://gitlab.com/apgoucher/lifelib  
[6] T. Rokicki, "lockstep hashlife," golly-test mailing list, 2014. [Online]. Available: https://sourceforge.net/p/golly/mailman/message/32515364/  
[7] T. Rokicki, "Life algorithms," G4G13, 2018. [Online]. Available: https://www.gathering4gardner.org/g4g13gift/math/RokickiTomas-GiftExchange-LifeAlgorithms-G4G13.pdf  
[8] C. E. LaForest, "HashLife on GPU," 2010. [Online]. Available: https://fpgacpu.ca/writings/HashLife-GPU.pdf  
[9] das67333, "gol_engines," 2026. [Online]. Available: https://github.com/das67333/gol_engines  
[10] T. Fujita, K. Nakano, and Y. Ito, "Fast simulation of Conway's Game of Life using bitwise parallel bulk computation on a GPU," *Int. J. Found. Comput. Sci.*, vol. 27, no. 8, pp. 981–1003, 2016, doi: 10.1142/S0129054116500404.  
[11] J. Dijkstra and J. Brouwer, "Game of Life: How a nerdsnipe led to a fast implementation of game of life," Binary Banter, Jun. 29, 2023. [Online]. Available: https://binary-banter.github.io/game-of-life  
[12] ErikFrankling, "auto: How fast can cellular automata go on one gaming GPU?" 2026. [Online]. Available: https://erikfrankling.github.io/auto/  
[13] J. Signorini, "How a SIMD machine can implement a complex cellular automata? A case study: von Neumann's 29-state cellular automaton," in *Proc. 1989 ACM/IEEE Conf. Supercomputing (Supercomputing ’89)*, 1989, pp. 175–186, doi: 10.1145/76263.76282. †  
[14] M. A. Awad, S. Ashkiani, S. D. Porumbescu, M. Farach-Colton, and J. D. Owens, "Better GPU hash tables," arXiv:2108.07232, 2021.  
[15] D. Jünger, R. Kobus, A. Müller, C. Hundt, K. Xu, W. Liu, and B. Schmidt, "WarpCore: A library for fast hash tables on GPUs," in *Proc. IEEE 27th Int. Conf. High Performance Computing, Data, and Analytics (HiPC)*, 2020, pp. 11–20, doi: 10.1109/HiPC50609.2020.00015.  
[16] H. McCoy and P. Pandey, "WarpSpeed: A high-performance library for concurrent GPU hash tables," arXiv:2509.16407, 2025.  
[17] M. S. H. Polak, D. Troendle, and B. Jang, "Hive hash table: A warp-cooperative, dynamically resizable hash table for GPUs," arXiv:2510.15095, 2025.  
[18] Z. Jia, M. Maggioni, J. Smith, and D. P. Scarpazza, "Dissecting the NVidia Turing T4 GPU via microbenchmarking," arXiv:1903.07486, 2019.  
[19] J. Maczan, "Characterizing WebGPU dispatch overhead for LLM inference across four GPU vendors, three backends, and three browsers," arXiv:2604.02344, 2026.  
[20] S. Rafler, "Generalization of Conway's 'Game of Life' to a continuous domain – SmoothLife," arXiv:1111.1567, 2011.  
[21] B. W.-C. Chan, "Lenia: Biology of artificial life," *Complex Systems*, vol. 28, no. 3, pp. 251–286, 2019, doi: 10.25088/ComplexSystems.28.3.251.  
[22] rivesunder, "Faster convolutions and cellular automata in Julia with NNlib: 2.7X faster than PyTorch," SortaSota, Sep. 27, 2021. [Online]. Available: https://rivesunder.github.io/SortaSota/2021/09/27/faster_life_julia.html  
[23] Boris, "Accelerated Game of Life with CUDA / Triton," BorisTheBrave.Com, Sep. 11, 2025. [Online]. Available: https://www.boristhebrave.com/2025/09/11/accelerated-game-of-life-with-cuda-triton/  
[24] A. D. Robison, "Fast computation of additive cellular automata," *Complex Systems*, vol. 1, 1987. [Online]. Available: https://content.wolfram.com/sites/13/2018/02/01-1-15.pdf  
[25] C. Moore, "Predicting nonlinear cellular automata quickly by decomposing them into linear ones," *Physica D*, vol. 111, no. 1–4, pp. 27–41, 1998, doi: 10.1016/S0167-2789(97)80003-6.  
[26] D. Griffeath and C. Moore, "Life without Death is P-complete," *Complex Systems*, vol. 10, 1996. [Online]. Available: https://content.wolfram.com/sites/13/2018/02/10-6-3.pdf  
[27] N. Israeli and N. Goldenfeld, "Coarse-graining of cellular automata, emergence, and the predictability of complex systems," *Phys. Rev. E*, vol. 73, no. 2, Art. no. 026203, 2006, doi: 10.1103/PhysRevE.73.026203.  
[28] E. Biham, "A fast new DES implementation in software," in *Fast Software Encryption (FSE 1997)*, Lecture Notes in Computer Science. Springer, 1997, pp. 260–272, doi: 10.1007/BFb0052352.  
[29] R. Brayton and A. Mishchenko, "ABC: An academic industrial-strength verification tool," in *Computer Aided Verification (CAV 2010)*, Lecture Notes in Computer Science. Springer, 2010, pp. 24–40, doi: 10.1007/978-3-642-14295-6_5.  
[30] R. L. Rudell and A. Sangiovanni-Vincentelli, "Multiple-valued minimization for PLA optimization," *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 6, no. 5, pp. 727–750, Sep. 1987, doi: 10.1109/TCAD.1987.1270318.  
[31] J. Rajski and J. Vasudevamurthy, "The testability-preserving concurrent decomposition and factorization of Boolean expressions," *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 11, no. 6, pp. 778–793, Jun. 1992, doi: 10.1109/43.137523.  
[32] A. Mishchenko, R. Brayton, J.-H. R. Jiang, and S. Jang, "Scalable don't-care-based logic optimization and resynthesis," *ACM Trans. Reconfigurable Technol. Syst.*, vol. 4, no. 4, pp. 1–23, Dec. 2011, doi: 10.1145/2068716.2068720.  
[33] S.-Y. Lee, H. Riener, A. Mishchenko, R. K. Brayton, and G. De Micheli, "A simulation-guided paradigm for logic synthesis and verification," *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 41, no. 8, pp. 2573–2586, Aug. 2022, doi: 10.1109/TCAD.2021.3108704.

### Appendix A. Reproducing the Results

Everything the tables need is in the repository: the harness in [`research/`], every pattern in [`patterns/`] (sources and rules in its README) and the two canonical tables in [`rules/`]. Each table is one command, run in bash (git-bash on Windows, WSL or Linux) from [`research/`]. [`reproduce.sh`] builds the harness first; run with no argument it lists the targets, and its source holds the exact harness commands behind each one. It needs Rust, Python 3 and a GPU with Vulkan or DX12. The Golly targets also need `bgolly`, which is taken from `$BGOLLY`, from Golly 5.1's Windows install path or from `PATH`, with [`rules/`] as its rule folder. GPU figures should be taken on an otherwise idle machine.

**TABLE XXXVI.** One command per table

| Table or claim | Command | Needs |
|---|---|---|
| Table I: $R_B$ (byte LUT), workgroup shapes, DX12 | `bash reproduce.sh lut-kernel` | |
| Table I: $R_P$, $R_I$ | `bash reproduce.sh probe` | |
| Table I: latency and the miss-path wave | `bash reproduce.sh latency` | |
| Table IV | `bash reproduce.sh miss-rates` | |
| Table V | `bash reproduce.sh cond-miss` | |
| Table VII: forms A and C | `bash reproduce.sh forms` | network (numpy) |
| Table VII, Section IV-C: the circuit against the table | `bash reproduce.sh circuit` | network (numpy) |
| Section V-C, Table XXXVII: reference engine against per-cell stepping; CPU rules against both tables; Hutton32 and Hutton32b compared | `bash reproduce.sh correctness` | |
| Table X | `bash reproduce.sh golly` | Golly |
| Table X: the ROM at step 1 past one period, until Golly's memory limit | `bash reproduce.sh golly-rom-long` | Golly |
| Table X: Golly with Hutton32b as an `@TREE` rule | `bash reproduce.sh golly-tree` | Golly |
| Table XII | `bash reproduce.sh runlength` | Golly |
| Table X: the ROM on one CPU core and the byte-LUT kernel | `bash reproduce.sh rom-kernels` | |
| Table XIII: byte-LUT kernel | `bash reproduce.sh lut-kernel rom-kernels` | |
| Table XIII: bit-plane kernel; Section VI-C: identity circuit at $32768^{2}$ | `bash reproduce.sh bitplane-sizes` | |
| Table XIII: shared tile | `bash reproduce.sh tile` | |
| Table XIV | `bash reproduce.sh bitplane-content` | |
| Section VI-C: the byte LUT at $8192^{2}$ | `bash reproduce.sh lut-content` | |
| Section VI-C: chained evaluations on large grids | `bash reproduce.sh bitplane-limit` | |
| Table XV and the serial cost; Section VI-C: identity circuit up to $16384^{2}$ | `bash reproduce.sh window` | |
| Table XVII: 16×16 and 32×32 tiles | `bash reproduce.sh sweep` | |
| Table XVII: 64×64 to 256×256 tiles | `bash reproduce.sh sweep-tiles` | |
| Table XVIII | `bash reproduce.sh unaligned` | |
| Table XIX | `bash reproduce.sh sweep-ops` | |
| Table XXI | `bash reproduce.sh sparse` | Golly |
| Table XXII | `bash reproduce.sh head2head runlength` | Golly |
| Section VI-F: batch statistics of the replicator | `bash reproduce.sh batches` | |
| Table XXIII | `bash reproduce.sh floors` | |
| Table XXV | `bash reproduce.sh engine-choice` | |
| Table XXVI | `bash reproduce.sh controller` | |
| Table XXVII | `bash reproduce.sh region-size` | |
| Table XXVIII | `bash reproduce.sh region-size-life` | |
| Table XXX | `bash reproduce.sh region-step` | |
| Tables XXIX and XXX, Fig. 5 and the checks of the region model, from the logs of the three targets above | `bash reproduce.sh region-model` | |
| Table XXXI: work per generation of the counter | `bash reproduce.sh counter-work` | |
| Tables XXV and XXXI at the bit-plane rate | `bash reproduce.sh reprice` | |
| Table XXXII: one thread | `bash reproduce.sh cpu-bench` | |
| Table XXXII: four threads; the CPU column of Table XI | `bash reproduce.sh cpu-parallel` | |
| Table XXXIII; the networks of the two tables as built | `bash reproduce.sh rule-circuits` | Golly, for the soups |
| Table XXXIV | `bash reproduce.sh rule-tables` | Golly: its rule tables and the soups |
| Section VI-I: the bit-plane kernel with the compiled circuits, every cell compared with the rule | `bash reproduce.sh circuit-kernels-verify` | |
| Not behind a table: the bit-plane kernel timed with the compiled circuits, which Section VI-I leaves unmeasured | `bash reproduce.sh circuit-kernels` | |
| Circuits like those of Table XXXIII, made anew; the search is bounded by time, so they differ by run | `bash reproduce.sh rule-circuits-optimise` | |
| Appendix B: the committed tables are the published files | `bash reproduce.sh rules-upstream` | network |
| Table XVI | `bash reproduce.sh life-kernels` | |
| Table X: Life soup and Unit Life Cell; Table XI: the soup on the GPU against Golly's final state | `bash reproduce.sh life-golly` | Golly |
| Table XXII: Life | `bash reproduce.sh life-h2h` | Golly |
| Table XX | `bash reproduce.sh life-sweep` | |
| Table XXI: Life | `bash reproduce.sh life-sparse` | Golly |
| Table XXIV | `bash reproduce.sh life-floors` | |
| The overview diagram (its data: `overview`, about a minute on the CPU) and Figs. 2–4 | `bash reproduce.sh figures` | |

`sweep`, `sweep-tiles` and `unaligned` learn the ROM's table on the CPU before each GPU run, 84–88 s per period at 16×16 tiles, and 261 s and 297 s with two and four alignment classes. The raw output of every run behind the tables is in [`logs/`], one file per target, written by [`run_batch.sh`] into a dated folder. Every figure of a target comes from the newest folder that holds the target, and a ratio divides runs from one folder: all targets on either side of a ratio in Tables X, XI, XII, XXI and XXII and Section VI-H (`golly`, `golly-tree`, `runlength`, `head2head`, `rom-kernels`, `cpu-parallel`, `sparse`, `life-golly`, `life-sparse` and the GPU targets they are set against) were run on 2026-11-26. The one quantity that combines the two days is $\rho$ of Table I, a ratio of GPU rates: $R_B$ from 2026-11-26, $R_P$ from 2026-11-25. The folder of 2026-11-28 holds the three region sweeps (`region-size`, `region-size-life`, `region-step`); their figures are model times, operation counts priced with fixed constants, and do not depend on the day or the machine's load. Where a target was run on both of the earlier days the later folder supersedes the earlier, whose GPU timings of large grids and of the active-block sweep still included the upload of the grid. Tables II, III, VIII, IX, XI and XXXV derive from or restate the others; Table VI and Algorithms 1–3 come from the design and the code. The circuit is regenerated in [`bitslice/`] with [`rule_circuit.py`], [`optimize.py`] `25 1` (a 25-minute budget), [`optimize_more.py`] `6.5 7` and [`emit.py`], which also need `pip install yowasp-yosys python-sat`; the optimiser runs on a wall-clock budget, so a rerun does not reproduce the netlist gate for gate, and [`circuit.netlist`] is the artifact. The mixed universe of Table XXVI is the `--compose` string in [`composite_spec.txt`] (items `file@x,y[+pre-run gens][~perturbation seed]`). The three controllers that Section VI-G reports as failed were replaced in [`cmd_adapt.rs`] and cannot be rerun.

CPU and Golly timings differ between the two days by more than between runs of one day, in both directions: Golly with the Hutton32 rules ran up to 17 % slower on the later day (the `32x32 movie` 26 % faster), its Life runs 4–18 % faster (up to 47 % on runs shorter than 0.1 s), and its runs of the sparse universe at step 16, and over $2^{20}$ generations at step 1024, twice as fast; the CPU reference engine ran between 6 % faster and 16 % slower, and the single-thread LUT loops of `rom-kernels` and `lut-kernel` 20–40 % slower. The clock (3.5 GHz) and the power plan were the same on both days; on the later day other programs kept about one of the host's four cores busy. The cause was not isolated, so CPU and Golly rates carry an uncertainty of this order across days, and ratios near 1, those of Table XXII and the recursion rows of Table XI, lie within it.

### Appendix B. The Rule Tables

Each rule has one authoritative definition (Table XXXVII). The harness's CPU rule implementation and the circuit of Section IV-C equal the Hutton32 and Hutton32b tables on all $2^{25}$ neighbourhoods; the circuit was built and checked against the Hutton32b table. Hutton32 and Hutton32b differ in 74,854 neighbourhoods, all with an excited special transmission state, a confluent state or a crossing in the centre.

**TABLE XXXVII.** Canonical rule tables

| Rule | Canonical table | Verified identical to it: 0 of $2^{25}$ neighbourhoods differ |
|---|---|---|
| **Hutton32** | [`Hutton32.table`] in Golly's rule table repository [\[3\]] | Golly's built-in Hutton32: the harness's transcription of [`jvnalgo.cpp`] [\[2\]] with C integer semantics, which also reproduces `bgolly` on [`squares`] and on the Hutton replicator |
| **Life** (B3/S23, Moore neighbourhood) | Golly's B/S notation, from which the harness builds its 512-entry table ([`ca.rs`]) | Golly's two-state HashLife: the reference engine ends in Golly's state on ten Life patterns (Table XXII), the Life kernel on a soup (Section VI-B); the kernel equals the table on every cell of verified runs |
| **Hutton32b** (a 3×3 XNOR gate and two added rule sets) | [`Hutton32b.rule`][Hutton32b.rule 2] in the Hutton32-Computer repository [\[4\]] | the copy in Golly's `Rules` folder, which differs from it only by one blank line and its line endings and was the copy `bgolly` loaded for the measurements; [`rules/`] holds the published file |

### Appendix C. Harness Map

| File | Contents |
|---|---|
| [`reproduce.sh`] | Appendix A: one target per table, with the exact harness commands behind it |
| [`ca.rs`] | a rule as a table over a radius-1 neighbourhood (von Neumann, hexagonal, Moore) with its number of states; Life-like rules from B/S notation |
| [`rule.rs`], [`rulespec.rs`] | CPU implementations of Hutton32 and Hutton32b; loader for Golly tables; rule selection |
| [`pattern.rs`], [`mc.rs`] | palette PNG, extended RLE, both macrocell flavours (multistate and two-state) |
| [`sim.rs`] | per-cell table stepping for any of the neighbourhoods (reference semantics) |
| [`cmd_life.rs`] | the bit-sliced Life kernels, plain and shared tile (`gpu-life`); random soups (`life-soup`) |
| [`hl.rs`] | the reference engine: hash-consed levels, memo floor, level-synchronous `solve`, root stepping, fingerprints |
| [`flat.rs`] | positional sweep of the tile automaton on the CPU |
| [`cmd_stats.rs`] | `selftest`, `flat`, `root`, `fingerprint`, `rulediff`, `ruletree` |
| [`cmd_overview.rs`] | `overview`: the data of the overview diagram, computed by the reference engine: patterns as cells, tile IDs, a memo table, one sweep, the waves of a step with the windows of a floor wave, miss rates over time, the controller's regions |
| [`cmd_gpu.rs`] | `gpu-brute`, `gpu-sweep`, `gpu-probe`, `gpu-latency` |
| [`cmd_brute2.rs`] | hostile content; class-compressed table |
| [`cmd_insert.rs`] | lock-free find-or-insert with 32-bit CAS |
| [`cmd_sparse.rs`] | sparse universe, active-block sweep, macrocell writer |
| [`cmd_adapt.rs`] | per-region floors and engines on the position-aware recursion ([`hl.rs: result_at`]), cost model, controller, the region model (plain cells and the cheaper engine per region priced from a floor run; `--policies hindsight` runs that choice), `--compose` universes |
| [`cmd_bitslice.rs`] | the plain bit-plane kernel (`gpu-bitslice`), the shared-tile kernel (`gpu-tile`) and the one-thread-per-window kernel (`gpu-window`) |
| [`bitslice/`] | the rule as a gate network: [`rule_circuit.py`], [`resub.py`], [`abc_flow.py`], [`xag.py`], [`optimize.py`], [`emit.py`]; artifacts [`circuit.netlist`], [`step_planes.wgsl`], [`step_planes.rs`]; [`verify.py`]; [`scalar.py`] and [`tables.py`] (forms A and C); [`bench/`] (CPU benchmark on one or more threads) |
| [`bitslice_series.sh`] | every GPU measurement of the bit-plane, window and shared-tile kernels |
| [`ruletable2netlist/`], [`ca-rule/`] | the compiler of Section VI-I, outside the harness: the network built from the transitions ([`build.rs`]) after their simplification ([`simplify.rs`]), the check on every neighbourhood ([`check.rs`]), the rule's symmetry ([`symmetry.rs`]), the optimiser ([`resub.rs`]) and its restructuring of the network ([`recut.rs`]), gates and inverters ([`map.rs`]) and a command line; the table parser, its interpreter and the netlist type it shares with other crates ([`ca-rule/`]) |
| [`compiled/`] | the compiled circuits of Hutton32b and Hutton32 that Section VI-I reports, as netlist, WGSL and Rust |
| [`rule_circuits.sh`], [`rule_circuits_optimise.sh`], [`rule_circuits.py`] | those circuits read back and compared with their tables, and Golly's rule tables compiled as built; the time-bounded runs that make such circuits; the tables of Section VI-I from the log |
| [`time_golly.py`] | `bgolly` timing: median of repeats per step size, peak working set, rate over the second half of the run |
| [`head2head.py`] | `bgolly` against the CPU engine, both timed the same way and without output, final states compared in a separate run |
| [`engine_choice.sh`] | engine-per-content table |
| [`region_sweep.sh`], [`region_sweep_life.sh`], [`region_step_sweep.sh`], [`region_model.py`] | the region sweeps of both rules, the sweep along region = 4 × step, and the region model's checks, tables and Fig. 5 from their logs |
| [`figures.py`], [`svgplot.py`] | Figs. 2–4 from the logged medians, as SVG without plotting libraries |
| [`ghl_diagram.py`], [`ghl_logs.py`], [`ghl_netlist.py`] | the overview diagram, drawn from the output of `overview`, from the rates and ratios that `ghl_logs.py` reads out of [`logs/`], and from the two gate networks, which `ghl_netlist.py` parses, lays out and evaluates on the cells shown |
| [`logs/`] | raw output of every target behind the tables; [`run_batch.sh`] runs targets one at a time into a dated folder |
| [`patterns/`] | every pattern the paper uses, with its source, rule and the targets that use it |
| [`rules/`] | [`Hutton32.table`] and [`Hutton32b.rule`][Hutton32b.rule], byte for byte as published; also `bgolly`'s rule folder |

<!-- link targets of Section 10 -->
[`ghl_diagram.py`]: research/tools/ghl_diagram.py
[\[2\]]: #references-of-the-first-design
[\[3\]]: #references-of-the-first-design
[\[4\]]: #references-of-the-first-design
[`ghashbase`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/ghashbase.h
[`lotr1.ANSI-1M`]: research/patterns/misc/extra/lotr1.ANSI-1M.rle
[`advanced counter v2`]: research/patterns/advanced%20counter%20v2.rle
[`32x32 movie`]: research/patterns/32x32%20movie/32x32%20movie.mc
[`16x16 movie`]: research/patterns/16x16%20movie/16x16%20movie.mc
[`Segmented ROM (256k)`]: research/patterns/misc/Segmented%20ROM%20%28256k%29.mc
[`component-basis`]: research/patterns/component-basis.rle
[`squares`]: research/patterns/misc/squares.rle
[`chaotic`]: research/patterns/misc/chaotic.rle
[`lotr1.*`]: research/patterns/misc/extra/
[serial]: research/patterns/misc/serial%20display%20%2832x32%29.mc
[parallel]: research/patterns/misc/parallel%20display%20%2816x16%29.mc
[demultiplexer]: research/patterns/misc/efficient_demultiplexer.mc
[`cpu`]: research/patterns/misc/weird%20designs/cpu.mc
[`BIN2BCD`]: research/patterns/misc/BIN2BCD.rle
[lotr1.PPMd-244K.rle]: research/patterns/misc/extra/lotr1.PPMd-244K.rle
[counter]: research/patterns/advanced%20counter%20v2.rle
[\[29\]]: #references-of-the-first-design
[Hutton32b.rule]: research/rules/Hutton32b.rule
[`Hutton32.table`]: research/rules/Hutton32.table
[Unit Life Cell]: research/patterns/life/Unit-Life-Cell-512x512.rle
[metapixel galaxy]: research/patterns/life/metapixel-galaxy.mc
[`ruler`]: research/patterns/life/ruler.mc
[`wedge-grow`]: research/patterns/life/wedge-grow.mc
[`gotts-dots`]: research/patterns/life/gotts-dots.mc
[`metacatacryst`]: research/patterns/life/metacatacryst.mc
[`catacryst`]: research/patterns/life/catacryst.mc
[`mosquito5`]: research/patterns/life/mosquito5.mc
[`jagged`]: research/patterns/life/jagged.mc
[`totalperiodic`]: research/patterns/life/totalperiodic.mc
[`README.md`]: research/patterns/README.md
[Hutton32b counter]: research/patterns/presets/hutton32b_8bit_counter.rle
[Hutton32 counter]: research/patterns/presets/hutton32_8bit_counter_old.rle
[`lotr1.PPMd-244K`]: research/patterns/misc/extra/lotr1.PPMd-244K.rle
[segmented ROM]: research/patterns/misc/Segmented%20ROM%20%28256k%29.mc
[16×16]: research/patterns/16x16%20movie/16x16%20movie.mc
[32×32]: research/patterns/32x32%20movie/32x32%20movie.mc
[CPU]: research/patterns/misc/weird%20designs/cpu.mc
[BCD converter]: research/patterns/misc/BIN2BCD.rle
[component sheet]: research/patterns/component-basis.rle
[replicator]: research/patterns/replicators/Hutton-replicator.rle
[`logs/`]: research/logs/
[`ruletable2netlist`]: ruletable2netlist/
[`hl.rs`]: research/src/hl.rs
[Hutton replicator]: research/patterns/replicators/Hutton-replicator.rle
[lotr1.ANSI-1M.rle]: research/patterns/misc/extra/lotr1.ANSI-1M.rle
[ROMs]: research/patterns/misc/extra/lotr1.ANSI-1M.rle
[counters]: research/patterns/advanced%20counter%20v2.rle
[Unit Life Cells]: research/patterns/life/Unit-Life-Cell-512x512.rle
[`serial display`]: research/patterns/misc/serial%20display%20%2832x32%29.mc
[Segmented ROM (256k)]: research/patterns/misc/Segmented%20ROM%20%28256k%29.mc
[16×16 movie]: research/patterns/16x16%20movie/16x16%20movie.mc
[serial display (32×32)]: research/patterns/misc/serial%20display%20%2832x32%29.mc
[BIN2BCD]: research/patterns/misc/BIN2BCD.rle
[parallel display (16×16)]: research/patterns/misc/parallel%20display%20%2816x16%29.mc
[efficient demultiplexer]: research/patterns/misc/efficient_demultiplexer.mc
[advanced counter v2]: research/patterns/advanced%20counter%20v2.rle
[chaotic]: research/patterns/misc/chaotic.rle
[32×32 movie]: research/patterns/32x32%20movie/32x32%20movie.mc
[squares]: research/patterns/misc/squares.rle
[ruler]: research/patterns/life/ruler.mc
[wedge-grow]: research/patterns/life/wedge-grow.mc
[gotts-dots]: research/patterns/life/gotts-dots.mc
[metacatacryst]: research/patterns/life/metacatacryst.mc
[catacryst]: research/patterns/life/catacryst.mc
[mosquito5]: research/patterns/life/mosquito5.mc
[jagged]: research/patterns/life/jagged.mc
[totalperiodic]: research/patterns/life/totalperiodic.mc
[`lotr1.PPMd`]: research/patterns/misc/extra/lotr1.PPMd-244K.rle
[`Segmented ROM`]: research/patterns/misc/Segmented%20ROM%20%28256k%29.mc
[`bench/`]: research/bitslice/bench/
[\[32\]]: #references-of-the-first-design
[\[33\]]: #references-of-the-first-design
[`compiled/`]: research/bitslice/compiled/
[`ghashbase.h`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/ghashbase.h
[`ghashbase.cpp`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/ghashbase.cpp
[`hlifealgo.cpp`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/hlifealgo.cpp
[`ruletable_algo.cpp`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/ruletable_algo.cpp
[`jvnalgo.cpp`]: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/jvnalgo.cpp
[`research/`]: research/
[`patterns/`]: research/patterns/
[`rules/`]: research/rules/
[`reproduce.sh`]: research/reproduce.sh
[`run_batch.sh`]: research/logs/run_batch.sh
[`bitslice/`]: research/bitslice/
[`rule_circuit.py`]: research/bitslice/rule_circuit.py
[`optimize.py`]: research/bitslice/optimize.py
[`optimize_more.py`]: research/bitslice/optimize_more.py
[`emit.py`]: research/bitslice/emit.py
[`circuit.netlist`]: research/bitslice/circuit.netlist
[`composite_spec.txt`]: research/tools/composite_spec.txt
[`cmd_adapt.rs`]: research/src/cmd_adapt.rs
[`ca.rs`]: research/src/ca.rs
[Hutton32b.rule 2]: https://github.com/FredericaBernkastel/Hutton32-Computer/blob/master/doc/Hutton32b.rule
[`rule.rs`]: research/src/rule.rs
[`rulespec.rs`]: research/src/rulespec.rs
[`pattern.rs`]: research/src/pattern.rs
[`mc.rs`]: research/src/mc.rs
[`sim.rs`]: research/src/sim.rs
[`cmd_life.rs`]: research/src/cmd_life.rs
[`flat.rs`]: research/src/flat.rs
[`cmd_stats.rs`]: research/src/cmd_stats.rs
[`cmd_overview.rs`]: research/src/cmd_overview.rs
[`cmd_gpu.rs`]: research/src/cmd_gpu.rs
[`cmd_brute2.rs`]: research/src/cmd_brute2.rs
[`cmd_insert.rs`]: research/src/cmd_insert.rs
[`cmd_sparse.rs`]: research/src/cmd_sparse.rs
[`hl.rs: result_at`]: research/src/hl.rs
[`cmd_bitslice.rs`]: research/src/cmd_bitslice.rs
[`resub.py`]: research/bitslice/resub.py
[`abc_flow.py`]: research/bitslice/abc_flow.py
[`xag.py`]: research/bitslice/xag.py
[`step_planes.wgsl`]: research/bitslice/step_planes.wgsl
[`step_planes.rs`]: research/bitslice/step_planes.rs
[`verify.py`]: research/bitslice/verify.py
[`scalar.py`]: research/bitslice/scalar.py
[`tables.py`]: research/bitslice/tables.py
[`bitslice_series.sh`]: research/tools/bitslice_series.sh
[`ruletable2netlist/`]: ruletable2netlist/
[`ca-rule/`]: ca-rule/
[`build.rs`]: ruletable2netlist/src/build.rs
[`simplify.rs`]: ruletable2netlist/src/simplify.rs
[`check.rs`]: ruletable2netlist/src/check.rs
[`symmetry.rs`]: ruletable2netlist/src/symmetry.rs
[`resub.rs`]: ruletable2netlist/src/resub.rs
[`recut.rs`]: ruletable2netlist/src/recut.rs
[`map.rs`]: ruletable2netlist/src/map.rs
[`rule_circuits.sh`]: research/tools/rule_circuits.sh
[`rule_circuits_optimise.sh`]: research/tools/rule_circuits_optimise.sh
[`rule_circuits.py`]: research/tools/rule_circuits.py
[`time_golly.py`]: research/tools/time_golly.py
[`head2head.py`]: research/tools/head2head.py
[`engine_choice.sh`]: research/tools/engine_choice.sh
[`region_sweep.sh`]: research/tools/region_sweep.sh
[`region_sweep_life.sh`]: research/tools/region_sweep_life.sh
[`region_step_sweep.sh`]: research/tools/region_step_sweep.sh
[`region_model.py`]: research/tools/region_model.py
[`figures.py`]: research/tools/figures.py
[`svgplot.py`]: research/tools/svgplot.py
[`ghl_logs.py`]: research/tools/ghl_logs.py
[`ghl_netlist.py`]: research/tools/ghl_netlist.py
