# ghl — GPU HashLife

A Rust library that runs every rule of Golly's HashLife family with the method of
[`paper.md`](../paper.md): bit-sliced brute force below a memo floor set by the rule's exchange rate
`rho`, a positional sweep of tile IDs as the hit path, and the level-synchronous recursion as the miss
path, on a GPU through wgpu and on the host. Every engine is bit-identical to per-cell stepping.

The roadmap is [`implementation.md`](../implementation.md); this crate implements it. Drawing, input
and everything else a user sees belong to a UI crate that depends on this one.

## Using it

```rust
use ghl::{Config, Pattern, Rule, Universe};

let rule = Rule::named("Hutton32b")?;                 // or "B3/S23", Rule::load("x.rule"), ...
let mut u = Universe::new(rule, Config::default())?;  // the host's engines; Engines::Gpu for the GPU's
let loaded = Pattern::load("counter.rle")?;
u.load(&loaded.pattern, (0, 0))?;
let report = u.step(1 << 20);                          // or u.step_for(frame_budget)
println!("{:.3e} cell-updates/s", report.cell_updates_per_s());

let obs = u.observer();                                // Clone + Send + Sync, for a UI thread
let sample = obs.sample();                             // the counters of the last epoch
let ids = obs.ids(ghl::Rect::new(0, 0, 256, 256), 3).wait();
# Ok::<(), ghl::Error>(())
```

The default configuration runs on the host: a bulk `step` is a duel of the HashLife recursion and
plain cells on sparse tiles (or, for a rule the CPU runs on its LUT or rule tree, plain cells by events), each on
threads of its own, and the state of the first to finish is kept. `Config { regime:
Some(Regime::HostRecursion), .. }` or `Some(Regime::PlainCells)` runs one of the two alone,
`Config { threads: Some(4), .. }` puts the recursion itself on threads, and `Config { trace: true, .. }`
runs it level-synchronously and records every step wave by wave. `Engines::Gpu` opens a GPU, where
Algorithm 1 chooses per epoch and `Config { regime: Some(Regime::Memo), .. }` pins an engine;
`Universe::with_gpu` shares a UI's `wgpu::Device` and `Queue`, and `gpu_view` hands it the engine's
buffers (the dense grid, or the ID grid, node table and tile store) to draw from in place.

Every choice the engine takes from a measurement or a threshold is a default that a caller can set
otherwise for a universe, and so for its rule. `Config::cpu_form` and `gpu_form` choose the form
per platform (`FormChoice::Network`, `AdderTree`, `Lookups`, `Lut`, `RuleTree`; `Rule::forms` says
which one runs and whether it is the measured default, the engine's default or the caller's).
`base_tile_log2`, `host_step_log2`, `step_log2` and `epoch_target` set the recursion's tiles and
steps. `Config::tuning` (`Tuning`, module `tuning`) holds every other threshold and heuristic the
engine decides by, in groups: `racers` and `plain_cells` (which engines race, tiles or events),
`race` (the duels: the shortest run that races, the runs the GPU joins, the recursion's solo
lead, when plain cells join, the incumbent's margins), `pin` (when the engine stayed with is raced
again), `budget` (runs within a time budget: looks, holds, stride bands), `chase` (the races in the
background), `gpu` (tile shape and k, variants and their trials, epochs, dispatches), `plain` (what
content plain cells take), `lookups` (LUT or tree), `tiles` (the base-tile rule), `memory` (node
budgets, threads, reclaims) and `costs` (the cost model's rates, cycle detection, the racer's
back-off). The defaults are the values measured on this machine (`research/tools/circuits_vs_lut.py`
for the forms, the paper's equations (16) and (17) for the races); `Tuning::validate`, run when a
universe is made, refuses values out of the bounds of correctness (base tiles of 2x2 to 64x64
cells, shares within (0, 1], margins of at least one, ranges in order).

wgpu's `WGPU_BACKEND` variable (`vulkan`, `dx12`, `metal`) restricts the backends a universe tries; a
backend whose driver or layers fail while the instance is created takes the process with it, and this
is how to avoid it.

## Driving it from a front end

A front end does not call `step` in a loop: it plays, pauses, steps by a key, draws cells, rewinds,
changes the speed while the universe runs, and wants a frame of its viewport for every refresh of
the display. `ghl::live::Session` is a universe on a thread of its own that does exactly this:

```rust
use ghl::live::{Overlay, Session, SessionConfig, Speed, View};

let s = Session::new(universe, SessionConfig {
    view: View::cells(-256, -256, 512, 512),          // level 0: a pixel is a cell
    frame_interval: std::time::Duration::from_millis(2), // a 500 Hz display
    ..Default::default()
});
s.attach_gpu(None);                    // kernels compile on their own thread; play on meanwhile
s.set_speed(Speed::PerSecond(60.0));   // or Speed::Stride(10): 2^10 generations a frame; or Speed::Max
s.play();
let frame = s.frame();                 // the newest frame: generation, cells of the view, overlays
s.pause();                             // interrupts the stride in progress
s.step(1);                             // a keypress
s.edit(vec![((3, 4), 1)]);             // shows at once
s.rewind();                            // the state it was started with; the memo stays
s.set_view(View { x: -8, y: -8, w: 512, h: 512, level: 3 }); // zoomed out: live cells per 8×8 block
s.set_overlays(vec![Overlay::CellTiles, Overlay::Nodes { level: 6 }]);
let u = s.close();                     // the universe back
```

Every call queues a command and returns at once. What the session promises, and what keeps each
promise:

* **A key, a stroke, a pause and a rewind are answered within a frame.** They interrupt the stride
  in progress (`Universe::interrupt`): the recursion gives its step up and keeps what it memoized
  and the whole steps it had made (a run that its memory limit cut into shorter steps stops
  between two of them), plain cells stop after the generation they are in. A rewind sets the root
  back to a kept one (`Universe::snapshot`, `restore`), which costs nothing and drops nothing.
* **A long step is no mode.** A `step` runs in strides that fill a frame, as at full speed
  (`Universe::step_within`, capped at what is left; its strides grow beyond full speed's 2^30
  generations up to that, so a step far ahead is crossed in strides the recursion makes as long as
  it can), with a frame and a status after each: the frames show how far it is, a moved view is
  shown as while it plays, and a pause stops it where it is and drops the rest. A key's single
  generation is one stride, on the screen at once.
* **Nothing is carried between engines for a frame.** A frame is cut from whatever holds the state
  (the quadtree, the tiles of plain cells, the GPU's grid) at the cost of the cells in view
  (`read_region`, `coverage`). An edit is made where the state is. Strides stay with the engine
  that won the last duel (`Universe::advance`).
* **The engine follows the content.** A pattern changes while it runs, and with it the engine
  that runs it fastest, so whoever is stayed with is raced again: when its time is over (a second
  at first, twice as long each time the same engine wins again, sixteen seconds at most), at once
  when its pace changed (four strides in a row twice as fast or half as fast as strides of their
  length had been), and when the front end changes the speed. Every engine starts such a race
  from the same state, one generation's, and takes it from whoever holds it, without a detour:
  where the GPU holds it, a kernel gathers the grid's live blocks of 64×64 cells (a copy as large
  as the content, not as the box around it); where plain cells hold it, their live tiles' rows;
  where the quadtree holds it, its nodes of 64×64 cells.
* **A race holds no frame up.** It is a chase, in the background (`Universe::advance`): the
  engine stayed with goes on with every stride and every frame while the copy is made (plain
  cells' rows at memory speed, the GPU's blocks by a read-back that nobody waits for, the
  quadtree in slices of a millisecond between strides, `ghl::CHASE_SLICE`), and each challenger
  takes it into its own structures on a thread of its own, at a lower priority, and runs from that
  generation after the engine stayed with, up to the end of the stride in progress and no further.
  One that stands at the generation a stride ended at takes the engine's place if a generation
  took it a quarter less time (the same state, by exactness, so nothing is carried over); one that
  is done with a stride the engine stayed with is still running ends that stride, a quarter more
  of its time later, and takes it over, as the first to finish a duel would; one that is not
  faster, falls behind or has not caught up within two seconds is dropped. The recursion shows
  its pace in long strides only, which plain cells and the GPU never reach by themselves, so it
  chases them more often (a quarter of a second after one of them was chosen, then twice as long
  after each chase it did not win, four seconds at most) and leaps ahead of them there: sixteen
  times their stride from the copied generation, four times as far again while it is not
  faster, and once more as far where it landed faster, which has to be faster as well and take
  no more than eight frames' time (a step of the recursion on content new to it gives up at a
  deadline only now and then, and its strides would be of that length); then the next stride is
  made to end where it stands, and it ends that stride at once and takes it over. A state of
  any size is raced, up to 2^28 cells of live blocks from the quadtree: the ROM of 9.5 million
  cells as well as a table rule's state whose quadtree costs 60 ns a cell. What a race does on
  the universe's thread is cut into slices of `CHASE_SLICE`, but for the copy of plain cells,
  which is one copy at memory speed into a buffer written beforehand on another thread: their
  live tiles' rows (6 MB in 1 to 3 ms for that ROM), or the events' live blocks of 64×64 cells (not their grid,
  which a mover grows by half again at every border it nears: 31 MB for Langton's ant). An edit or
  a rewind ends a chase at once (the challengers' engines come back holding nothing), and so does
  a read of the quadtree while the recursion chases. `Status::races` counts the races held, those
  held in the background, those another engine won, and the longest a race's own work held a
  stride up. `Universe::race_again` asks for a duel in the stride, whatever it takes; the first
  duel after a start, an edit or a rewind takes the time it takes. The GPU's grid costs what its
  box is, not what lives in it: beyond 16 MiB a buffer (content that spreads) the GPU gives the
  state back.
* **What was learned stays learned.** A node keeps two results, the full one and the one of the
  current step, so that a generation by key between two long runs, or a change of speed, drops no
  full result; a rewind keeps the whole memo.
* **A pace is kept to the generation.** `Speed::PerSecond(r)` runs single generations up to the
  frame rate and strides of a power of two above it, timed by short sleeps and a spun last stretch
  (a wait with a timeout wakes a timer tick late on Windows). `Speed::Max` fills each frame's time
  with strides that adapt (`Universe::step_for`); a stride that is still running when the frame is
  over by half is interrupted by a watch.
* **A relaunch loads its kernels.** The driver's pipeline cache is written to a file per adapter
  (`GpuContext::kernel_cache`; `GHL_KERNEL_CACHE` names another directory or `off`). The largest
  network here (4,210 gates) takes the driver 58 s to compile and 1 s to load. A session that
  starts without a GPU gets one when its kernels are ready (`Session::attach_gpu`,
  `Universe::attach_gpu`), so that nothing waits for a compiler.
* **A frame of the display's size costs what changed.** Given the front end's device
  (`SessionConfig::frame_device`, the universe's GPU on the same `GpuContext`), a session makes
  its frames of single cells there (`Frame::gpu`, `Universe::device_frame`): a copy of the GPU's
  grid made on the GPU, or the host's tiles of 64×64 cells in a tile store keyed by content with a
  grid of their slots over the view, a tile already there not sent again. One shader draws every
  holder (`ghl::frame_wgsl`), and a frame's buffers hold its generation for as long as it is held
  (draw it on the device's queue before letting it go).
* **A lost device costs the GPU, not the session.** A driver reset or a destroyed device makes no
  call panic: the universe gives the GPU up and goes on on the host, from the last state the
  host held where the GPU held a newer one (`Universe::gpu_error` says which generation it went
  back to), `Status::gpu` says `Failed`, frames keep coming, and `attach_gpu(None)` brings a new
  device. A front end that made the device tells the library from its lost callback
  (`GpuContext::set_lost`); otherwise the library finds out at its next read-back.
* **Zoomed out, the colours stay.** Given a palette in linear light (`Session::set_palette`), a
  zoomed-out frame of a rule of more than two states carries for each block its live cells and the
  mean of their colours, RGB9E5 (`Pixels::Colours`, `Universe::colours`), from the quadtree (each
  node's colour sum kept for the palette until a reclaim), the tiles of plain cells (each tile's
  sums kept while it does not change) or the GPU's grid (by way of the quadtree, as the counts).
* **A frame can show the generations within it.** Asked for (`Session::set_blend`), a frame of
  single cells carries, for the cells of the view that changed since the frame before, the
  generations they were live (two states) or the colours of the states they held weighed by the
  square roots of their shares (`Frame::blend`, `crate::blend`), up to 64 generations a frame, as
  plain cells step them: after each generation they note what changed in view. A frame the
  recursion or the GPU leapt to, one of more generations, a zoomed-out one and one after an edit
  say why they have none.
* **A rule's icons and names come with it.** `Rule::icons` gives a `.rule` file's `@ICONS` (XPM
  images at 7, 15 and 31 pixels a side, or Golly's built-in shapes) as RGBA per state, to draw over
  state 0's colour; `Rule::state_names` its `@NAMES`. Hutton32 and Hutton32b by name have
  Hutton32b.rule's icons.
* **The engines show themselves.** `Overlay` puts into every frame, for the cells in view: the
  tiles of plain cells with the strips the last generation stepped, the cells the events evaluate
  next, the quadtree's nodes by ID, the GPU's grid with the flags of its active tiles, the
  bounding box, or anything a closure computes on the session's thread (`Overlay::Custom`).
  `Status` carries the pace, the engine of the last stride, what holds the state, the population.

A front end that owns the thread itself uses the same pieces on `Universe`: `step` for a few
generations, `advance` for a stride, `step_for` for a frame's time, `interrupt`, `set_cells`,
`snapshot` and `restore`, `read_region`, `coverage`, `colours`, `blend_begin` and `blend_take`,
`holder`.

`cargo run --release -p ghl --example uibench -- <pattern>` times all of this for a pattern the way
a front end would see it; `examples/kernels.rs` times a rule's kernels with and without the cache.

Features: `gpu` (default; wgpu 30), `png` (the archived application's palette PNG), `compile`
(`Rule::load_compiled`: a `@TABLE` rule compiled into a gate network by the workspace's
`ruletable2netlist`).

## What is where

| Module | What it holds | Roadmap |
|---|---|---|
| `rule` | B/S notation (H, V, B0 conversion as Golly does), `@TABLE` and `@TREE` on every neighbourhood and symmetry, the canonical Hutton32, Hutton32b, Nobili32 and JvN29 tables, gate networks (the Life-like adder tree; circuits of 317, 342, 176 and 128 gates for Hutton32b, Hutton32, Nobili32 and JvN29, made by `ruletable2netlist`, their gates put in an order that keeps fewer values live by `netlist-schedule`, and compiled from `rule/generated/*.netlist` by `emit.py`; the networks of other rule tables and trees, keyed by the rule file's first `@TABLE` or `@TREE` section, compiled from `rule/generated/tables/*.netlist` by `emit_tables.py` (in the reordered gate order where that measured 2 % faster or more, `research/logs/2026-12-07/gate-order`) with the platforms each was measured to win on, `research/tools/circuits_vs_lut.py`; and the compiled networks of Life-like rules on the Moore neighbourhood, keyed by their B and S sets, where they outran the adder tree or the LUT on a platform); `Rule::forms`: what computes a generation on the CPU and on the GPU (`Form::Network { gates }`, `Lut`, `RuleTree`) and the measurement behind it | Stage 0, Stage 5 |
| `io` | RLE (extended states), macrocell read and write (both flavours), palette PNG | Stage 0 |
| `cpu` | the host recursion on bit-plane base tiles, depth-first or level-synchronous (`hl`), and on threads (`par`); a floor window in AVX2 registers (`win`) or cell by cell for rules without a network (`cellwin`); plain cells on sparse tiles (`tiles`) and by events (`sparse`); the dense grid kernel (`leaf`, `simd`); the positional sweep (`flat`); reclaiming (`reclaim`) | Stages 0, 2, 5 |
| `gpu` | device and calibration, WGSL generated from the rule (`kernels`): plain and shared-tile kernels for networks, LUTs and rule trees (`brute`); memo tables with the claim protocol (`memo`); the sweep with active blocks (`sweep`); the miss path (`miss`); grids and tables beyond one binding (`shard`) | Stages 1–3, 5 |
| `sched` | Algorithm 1 (regime from the active area, racing), Algorithm 3 and the price-based controller, the region model's prices (eq. 7), the step rule, the sweep tile (eq. 5), cycle detection | Stage 4 |
| `inspect` | `Observer`, `Sample` per epoch with its history, maps answered at once or at the next epoch boundary (`Pending`), `StepTrace` | Section 8 |
| `query`, `universe` | the interface of roadmap Section 7 | Section 7 |

## Checks

```
python ghl/tests/fixtures/vs_golly.py              # speed and final states against Golly's best configuration, case by case
cargo test -p ghl --release                        # everything below except the long Golly runs
cargo test -p ghl --release --test golly -- --ignored   # final states of 2^20..2^24 generations against Golly 5.1
cargo test -p ghl --release --test controller -- --ignored --nocapture   # the controller's gates (model times)
cargo test -p ghl --release --test latency -- --ignored --test-threads=1 --nocapture   # what a front end waits for (idle machine)
cargo run  -p ghl --release --example uibench -- soup:512 <pattern> ...  # the same measures for any pattern (--config gpu)
cargo run  -p ghl --release --example kernels -- Hutton32          # a rule's GPU kernels with and without the kernel cache
cargo run  -p ghl --release --example overview     # the overview figure's data through the public API
python ghl/tests/fixtures/compare_overview.py      # ... key by key against the harness's overview.json
cargo bench -p ghl --bench stages                  # the stages' throughput targets (idle machine)
cargo bench -p ghl --bench stages -- edge codon     # edge cases: B0 rules, a one-cell tape (Nobili32)
python ghl/tests/fixtures/golly_edge.py <gens>:<step log2>:<file> ...   # Golly on the same files
```

* `tests/stage0.rs`: the canonical networks on all 2^25 neighbourhoods, every Life-like network on all
  of its neighbourhoods, the harness's 22 self-test configurations, the universe against per-cell
  stepping under every step size and controller, B0 rules, edits, files, cycles, plain-cells blocks.
* `tests/golly.rs`: final states against fingerprints recorded once with bgolly
  (`fixtures/record_golly.py`, `fixtures/golly.tsv`).
* `tests/controller.rs`: the price-based controller in model times. `price_based_controller_acceptance`
  (the roadmap's three configurations: no universe more than 5 % above the uniform floor, the sums
  within 20 % of the engine per region chosen in hindsight) passes;
  `price_based_controller_tables_xxvii_xxviii` (the floor criterion at every configuration of those
  tables) fails on the Unit Life Cell, which is why the controller ships disabled;
  `price_based_controller_step_rule_scales` reports the other steps. `GHL_CONTROLLER_TRACES=1` writes
  every region's two prices per step to `research/out/controller_traces/`, on which
  `fixtures/controller_sim.py` simulates the rule for other constants; `GHL_CONTROLLER_CONFIGS`
  selects configurations.
* `tests/interactive.rs`: scripts of a front end's calls (single generations, strides, time
  budgets, edits, reads) on every kind of rule against the recursion's plain run, cell for cell
  after every call, with and without the GPU; live cells per block from every holder of the
  state; kept states through reclaims; the memo after a rewind and after single generations;
  interrupts; the engine stayed with raced again, the GPU from its own grid; plain cells and the
  GPU racing without the quadtree, in long strides and in single generations; chases that end in
  the plain run's state, stride by stride, whoever takes over (the recursion taking over a gun
  from plain cells, and the counter by its leaps, nobody taking over soups, the GPU's grid read back while it runs on), and
  chases cut short by an edit, a rewind, a read of the quadtree and a `step`.
* `tests/session.rs`: a `Session` played, paused, stepped, edited, rewound and run at changing
  speeds, every frame against the recursion at the frame's generation; a stride that never ends
  cut short by a pause and by a new view; a step of 2^40 generations that shows how far it is
  (frames of rising generations, the status adding up to the step, a new view meanwhile), stopped
  where it is by a pause with nothing of it left to run, and a step to 2^44 + 12345 that ends
  there exactly; zoomed-out frames with the colours of a palette given, from the recursion and
  plain cells, playing and zooming; overlays; the GPU attached while the session plays.
* `tests/latency.rs` (ignored by default; an idle machine): keys and strokes within a frame of a
  500 Hz display, a frame every 2 ms at full speed (every other frame from any engine; the late
  ones within 12 ms one in a hundred and 60 ms at the worst from plain cells, the GPU and the
  recursion alike: its step changes without a pass over its memo, and its memo is reclaimed in
  parts between strides, which a second test plays with a memory limit far below what the strides
  create), races of the
  engines while it plays, with and without the GPU, none holding a stride up beyond two slices
  of `CHASE_SLICE`, paces kept to 3 %, a change of speed in force
  within 40 ms, a pause within 60 ms whatever the stride or step, a long step's frames as those
  of full speed and a moved view during it as while it plays, a rewind within 10 ms and the run after
  it twice as fast as the first, a moved view within 15 ms, kernels from the cache four times as
  fast as compiled.
* `tests/gpu.rs`: every rule class's kernels, the memo engine with the host learning and with the
  GPU's miss path, sparse universes on active blocks, sharded tables and grids, cycles, racing; all
  against the host recursion. A device that takes fewer workgroups a dispatch; a device lost under
  the dense grid and the memo engine, for a universe and for a session, with wgpu's own handler of
  uncaptured errors.
* `tests/frames.rs`: frames on the device from every holder (the recursion, plain cells' tiles,
  the events, the dense grid, the memo) decoded by the frame shader on the device and compared with
  `read_region` cell by cell, a frame kept while the universe steps on and later frames take the
  store's slots, a session's frames decoded after it played on.
  `examples/framebench.rs` times a session's frames at 512×512 and 2560×1440 cells, on the device
  and cut cell by cell, with a window thread drawing every frame.
* `tests/blocks.rs`: zoomed-out blocks of rules of many states from the recursion, plain cells'
  tiles, the grid of bytes and the GPU, at levels from 1 to 12 and views from any corner (a root
  off the blocks' lattice included), against the cells counted one by one; `examples/blockbench.rs`
  times `coverage` and `colours` at 2560×1440 blocks per holder and level.
* `tests/blend.rs`: the generations within a frame from plain cells' tiles and the grid of bytes,
  runs of 1 to 64 generations one after another, against a reference read a generation at a time;
  more generations, an edit, the recursion's leap; a session's frames while it steps and plays.
  `examples/blendbench.rs` times a stride with and without the counting, and the take.
* `examples/reclaimbench.rs`: the recursion's frame gaps on settled soups at full speed and at
  strides of 2^30 generations, with the memo's limit as it is and one that forces reclaims (it
  holds the display on while it runs). `tests/latency.rs` `a_growing_memo_holds_no_frame_up`: a soup
  of Life at full speed, its memo growing and reclaimed, gets no frame more than 20 ms after the one
  before; `cpu::ahead`'s unit test grows a level and the tile store in parts while nodes are added.
* `rule::tests::table_circuits`: every embedded network of a rule table or tree is attached to its
  rule file, keyed by the right section, on the platforms measured for it, and its compiled code
  equals the rule on every neighbourhood of valid states where there are at most 2^26 of them
  (MarBlocks-7-rep's 4.0e7) and on 2^26 random ones otherwise; `cpu::leaf`, `cpu::win` and
  `cpu::tiles` step the compiled networks of three repository rule files against per-cell stepping.
  `examples/formbench.rs` times a rule's forms on the same contents (the GPU's network and LUT or
  tree kernels; one core's compiled network, interpreted network, LUT and tree), and
  `examples/run.rs --network-on` puts a network on the platforms named (`Config::network_on`, `Rule::with_network_on`) and `--adder` a Life-like rule on its adder tree (`Rule::with_adder_tree`):
  `research/tools/circuits_vs_lut.py` runs both into `research/logs/2026-12-06/circuits-vs-lut.tsv`,
  from which `emit_tables.py` takes the decisions.
* `tests/overrides.rs`: the forms, the racers, tiles against events and the tuning set by the
  caller: reported as the caller's, the engines left out do not run, and with every value of the
  tuning set otherwise at once the final state is the default configuration's, in long runs and
  in runs within a time budget; values out of their bounds are refused.
* `examples/overview.rs`: the keys `palette`, `patterns`, `structures`, `structures_life`, `sweep`,
  `table`, `table_life`, `learning`, `waves` and `controller` equal the harness's.

## Status

See the last section of [`implementation.md`](../implementation.md).
