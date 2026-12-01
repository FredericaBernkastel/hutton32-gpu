//! The universe: a rule, its cells and the engines that advance them, behind the interface of
//! Section 7 of the roadmap. The state lives either in the host recursion's quadtree or on the
//! GPU; every epoch the scheduler chooses the engine (paper Algorithm 1), counters are published
//! to the observers, and queued map requests are answered.

use std::{
  ops::Range,
  sync::{Arc, RwLock},
  time::{Duration, Instant},
};

use rustc_hash::FxHashSet;

use crate::{
  cpu::{self, reclaim, BruteWave, Engine, LevelStats},
  inspect::{self, Calibration, Depth, EngineUse, Hub, LevelCounters, LevelInfo, MemoEntry, MemoStats, Observer, Planes, RegionEngine, RegionInfo, Sample, Slot, SlotState, StepTrace, Taps, Tile, Wave},
  io::{write_rle, Format, Grid, Pattern},
  query::{EngineKind, EngineTime, Fingerprint, Memory, Rect, Stats, StepReport, TileSummary},
  rule::Rule,
  sched::{cost, Controller, KernelClass, Mode, Policy, PolicyKind, Rates, Regime, Scheduler},
  tile::{self, TileId, NONE},
  Error, Result,
};

/// Which engines a universe may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Engines {
  /// the host's engines: the recursion, and plain cells on sparse tiles where the memo carries
  /// nothing; a bulk run races the two and keeps the state of the first to finish. No GPU is
  /// opened: the GPU's engines run on request ([`Engines::Gpu`], [`Universe::with_gpu`])
  #[default]
  Auto,
  /// the same as `Auto`
  Cpu,
  /// require a GPU: Algorithm 1 chooses among its engines and the host recursion per epoch
  Gpu,
}

/// Settings of a universe. The defaults are the paper's choices; every threshold the scheduler
/// uses is calibrated at start-up when `calibrate` is set.
#[derive(Clone, Debug)]
pub struct Config {
  /// log2 of the base tile's side; `None`: from the rule's `rho` (8×8 cells for Hutton32b and
  /// Hutton32, 16×16 for Life-like rules)
  pub base_tile_log2: Option<u32>,
  pub engines: Engines,
  /// run one regime only; `None`: Algorithm 1 chooses per epoch
  pub regime: Option<Regime>,
  /// the memo engine's step, log2 of generations; `None`: the step rule (one base tile's side
  /// while content is new, longer where the memo carries the universe)
  pub step_log2: Option<u32>,
  /// the host recursion's step when it runs alone, log2; `None`: adapted to `epoch_target`
  pub host_step_log2: Option<u32>,
  /// the engine per region; the uniform floor by default (see [`Controller::Uniform`])
  pub controller: Controller,
  /// measure the scheduler's constants at start-up (GPU)
  pub calibrate: bool,
  /// race the host recursion and the dense kernels in the latency-bound regime
  pub race: bool,
  pub detect_cycles: bool,
  /// reclaim the host's nodes above this many bytes
  pub host_memory_limit: u64,
  /// samples kept in the observers' history
  pub history: usize,
  /// compile kernels that passed their cell-exact tests without naga's runtime checks
  pub trusted_kernels: bool,
  /// the wall time an epoch aims at
  pub epoch_target: Duration,
  /// run the host recursion level-synchronously and record every step wave by wave for
  /// `trace_step` (the batches the GPU's miss path dispatches); off, the host runs the faster
  /// depth-first recursion, which interns nodes in another order
  pub trace: bool,
  /// log2 of the lattice the root stays aligned to (tile IDs, regions and sweep tiles up to this
  /// size sit on the absolute lattice)
  pub align_log2: u32,
  /// threads of the host recursion: with two or more, a HashLife step that has outgrown one
  /// thread's first 200,000 nodes goes on on that many (shared tables, results exactly those of
  /// one thread). `None`: one thread. Threads pay on universes that spread wide (measured on four
  /// cores: 1.7 to 1.9 times with the recursion alone, 1.1 to 1.4 beside the tiles of a duel) and
  /// cost on narrow ones and on ones that are serial in time, such as a tape being read (0.5
  /// times); nothing built so far tells the two apart reliably beforehand, so the choice is the
  /// caller's. The tiles use the machine's threads on their own (`GHL_THREADS`)
  pub threads: Option<usize>,
  /// resolve the memo engine's misses on the GPU (Stage 3); off: the host learns them (Stage 2)
  pub gpu_miss_path: bool,
  /// split the GPU's node table into shards of this many entries (log2); `None`: as large as one
  /// binding allows
  pub gpu_table_shard_log2: Option<u32>,
  /// split dense GPU grids above this many words into shards; `None`: as large as one binding
  pub gpu_grid_shard_words: Option<u64>,
  /// the GPU memo tables' first sizes, log2 of node and tile slots; `None`: 2^20 and 2^18. They
  /// are rebuilt twice as large as they fill
  pub gpu_table_log2: Option<(u32, u32)>,
  /// windows per level and wave of the GPU's miss path at first; `None`: 4096. They double after
  /// an overflow
  pub gpu_wave_capacity: Option<u32>,
}

impl Default for Config {
  fn default() -> Self {
    Config {
      base_tile_log2: None,
      engines: Engines::Auto,
      regime: None,
      step_log2: None,
      host_step_log2: None,
      controller: Controller::Uniform,
      calibrate: true,
      race: true,
      detect_cycles: true,
      host_memory_limit: 8 << 30,
      history: 4096,
      trusted_kernels: true,
      epoch_target: Duration::from_millis(8),
      trace: false,
      align_log2: 10,
      threads: None,
      gpu_miss_path: true,
      gpu_table_shard_log2: None,
      gpu_grid_shard_words: None,
      gpu_table_log2: None,
      gpu_wave_capacity: None,
    }
  }
}

impl Config {
  /// The host recursion only.
  pub fn cpu() -> Config {
    Config { engines: Engines::Cpu, calibrate: false, ..Config::default() }
  }
  /// The host recursion with a fixed step of `2^k` generations.
  pub fn cpu_step(k: u32) -> Config {
    Config { host_step_log2: Some(k), ..Config::cpu() }
  }
}

/// The root of the host's quadtree: the node, its level and its top-left cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Root {
  pub id: u32,
  pub level: usize,
  pub x: i64,
  pub y: i64,
}

/// The last host step, as recorded (waves and the windows of every brute-force wave).
#[derive(Clone, Debug)]
struct HostTrace {
  generation: u64,
  k: usize,
  waves: Vec<[u32; 4]>,
  brute: Vec<BruteWave>,
  inserts: Vec<u64>,
}

/// Everything behind the universe's lock.
pub struct Core {
  pub(crate) rule: Rule,
  pub(crate) config: Config,
  pub(crate) host: Engine,
  pub(crate) root: Root,
  pub(crate) generation: u64,
  pub(crate) sched: Scheduler,
  pub(crate) policy: Option<Policy>,
  pub(crate) taps: Taps,
  trace: Option<HostTrace>,
  gpu_trace: Option<StepTrace>,
  totals: Vec<(EngineKind, EngineTime)>,
  epoch: u64,
  reclaims: u64,
  overflows: u64,
  /// the error after which the GPU's engines stopped
  gpu_error: Option<String>,
  last_engine: Option<EngineKind>,
  policy_switches: u64,
  /// the current call steps a fixed number of generations (no time budget)
  bulk: bool,
  /// active cells when Algorithm 1 last looked
  active: f64,
  /// plain cells on sparse tiles, where the rule and the CPU have that engine
  #[cfg(target_arch = "x86_64")]
  tiles: Option<cpu::tiles::Tiles>,
  /// plain cells by events, for a rule without a network (which has no tiles)
  sparse: Option<cpu::sparse::Sparse>,
  /// the tiles (or the events' grid) hold the state of `generation`, newer than the host's quadtree
  tiles_ahead: bool,
  /// the host root and generation whose state the tiles hold as well, while they do
  tiles_at: Option<(Root, u64)>,
  /// whether the content under a root is for the tiles, and the places that hold a base tile:
  /// `(root ID, level, answer, places)`
  census: (u32, usize, bool, u64),
  /// the longest step (log2) a bulk run of the host takes: lowered when a step outgrew the memory
  host_step_cap: u32,
  /// the bounding box's cells, for the cell-updates of the reports: `(root, level, epoch, cells)`
  bbox_cache: (u32, usize, u64, f64),
  #[cfg(feature = "gpu")]
  pub(crate) gpu: Option<crate::gpu::GpuCore>,
}

/// A universe of one rule.
pub struct Universe {
  core: Arc<RwLock<Core>>,
  hub: Arc<Hub>,
}

fn kernel_class(rule: &Rule) -> KernelClass {
  if rule.life_like_masks().is_some() && rule.network().is_some() {
    KernelClass::LifeLike
  } else if rule.network().is_some() {
    KernelClass::Circuit
  } else if rule.table().is_some() {
    KernelClass::ByteLut
  } else {
    KernelClass::Tree
  }
}

impl Universe {
  /// A universe of `rule`, with a GPU of its own when `config` allows and one is available.
  pub fn new(rule: Rule, config: Config) -> Result<Universe> {
    #[cfg(feature = "gpu")]
    {
      if config.engines == Engines::Gpu {
        return Universe::with_gpu(rule, config, crate::gpu::GpuContext::new()?);
      }
    }
    if config.engines == Engines::Gpu {
      return Err(Error::Gpu("this build has no GPU support (feature \"gpu\")".into()));
    }
    Universe::build(rule, config, None)
  }

  /// A universe on a GPU the caller owns (a shared `Device` and `Queue`).
  #[cfg(feature = "gpu")]
  pub fn with_gpu(rule: Rule, config: Config, gpu: crate::gpu::GpuContext) -> Result<Universe> {
    Universe::build(rule, config, Some(gpu))
  }

  #[cfg(feature = "gpu")]
  fn build(rule: Rule, config: Config, gpu: Option<crate::gpu::GpuContext>) -> Result<Universe> {
    let class = kernel_class(&rule);
    let mut rates = Rates::paper(class);
    let mut calib_extra = (Vec::new(), Vec::new(), String::new());
    let gpu = match gpu {
      Some(ctx) => {
        let g = crate::gpu::GpuCore::new(ctx, &rule, &config)?;
        if config.calibrate {
          let c = g.calibrate()?;
          rates = c.rates.clone();
          calib_extra = (c.r_b.clone(), c.r_p.clone(), c.kernel.clone());
        } else {
          calib_extra.2 = g.kernel_name();
        }
        Some(g)
      }
      None => None,
    };
    let u = Universe::assemble(rule, config, rates, calib_extra, gpu.is_some())?;
    if let Some(mut g) = gpu {
      let mut core = u.core.write().unwrap();
      g.set_base_tile(core.host.a as u32);
      core.gpu = Some(g);
    }
    Ok(u)
  }

  #[cfg(not(feature = "gpu"))]
  fn build(rule: Rule, config: Config, _gpu: Option<()>) -> Result<Universe> {
    let rates = Rates::paper(kernel_class(&rule));
    Universe::assemble(rule, config, rates, (Vec::new(), Vec::new(), String::new()), false)
  }

  fn assemble(rule: Rule, config: Config, rates: Rates, extra: (Vec<(String, f64)>, Vec<(u64, f64)>, String), has_gpu: bool) -> Result<Universe> {
    let class = kernel_class(&rule);
    // a rule without a gate network is stepped cell by cell through its table or tree: on base
    // tiles of 2×2 cells (Golly's choice for such rules), so that the table is asked once per
    // distinct 4×4 window and everything larger is memoized. So is a rule whose network the host
    // can only interpret gate by gate (an embedded table network, one compiled at run time): on
    // every table measured, lookups on 2×2 tiles outran the interpreted network on 8×8 tiles, from
    // 27 gates up; its network serves the plain-cell engines (CPU tiles, the GPU's kernels)
    let interpreted = rule.network().is_some_and(|n| n.kind() == crate::rule::NetworkKind::Other);
    let mut a = config.base_tile_log2.unwrap_or_else(|| if rule.network().is_none() || interpreted { 1 } else { rates.base_tile_log2().clamp(3, 6) });
    if rule.alternates() {
      a = a.max(2);
    }
    if !(1..=6).contains(&a) {
      return Err(Error::Config(format!("base tiles of 2x2 to 64x64 cells, not 2^{a}")));
    }
    let racing: Vec<Regime> = if has_gpu { vec![Regime::HostRecursion, Regime::SharedTile, Regime::PlainCells] } else { vec![Regime::HostRecursion] };
    let mut sched = Scheduler::new(rates.clone(), class, a, &racing, config.controller);
    if let Some(k) = config.host_step_log2 {
      sched.host_step_log2 = k;
    }
    if let Some(k) = config.step_log2 {
      sched.step.step_log2 = k;
    }
    let k0 = sched.host_step_log2 as usize;
    let host = Engine::new(&rule, a as usize, k0);
    // the empty tile as the root: nothing is interned before the first pattern, so that a pattern
    // loaded into a fresh universe gets the IDs the harness's engine gives it
    let root = Root { id: 0, level: a as usize, x: 0, y: 0 };
    let rho = rates.rho();
    let calibration = Calibration {
      kernel: if extra.2.is_empty() { format!("{class:?}") } else { extra.2.clone() },
      r_b: extra.0,
      r_p: extra.1,
      rho,
      base_tile: 1 << a,
      floor_window: 2 << a,
      a1: sched.thresholds.a1,
      a2: sched.thresholds.a2,
      rates,
    };
    let hub = Arc::new(Hub::new(calibration, cost::floor_table(rho, a), config.history));
    let policy = make_policy(&config, &sched, a as usize);
    #[cfg(target_arch = "x86_64")]
    // an interpreted network does not pay on the CPU's tiles either: its plain cells are events
    let tiles = if a <= 6 && config.align_log2 >= a && !interpreted { cpu::tiles::Tiles::new(&rule) } else { None };
    let core = Core {
      rule,
      config,
      host,
      root,
      generation: 0,
      sched,
      policy,
      taps: Taps::empty(),
      trace: None,
      gpu_trace: None,
      totals: Vec::new(),
      epoch: 0,
      reclaims: 0,
      overflows: 0,
      gpu_error: None,
      last_engine: None,
      policy_switches: 0,
      bulk: true,
      active: 0.0,
      #[cfg(target_arch = "x86_64")]
      tiles: None,
      sparse: None,
      tiles_ahead: false,
      tiles_at: None,
      census: (NONE, 0, false, 0),
      host_step_cap: 62,
      bbox_cache: (NONE, 0, 0, 0.0),
      #[cfg(feature = "gpu")]
      gpu: None,
    };
    #[cfg(target_arch = "x86_64")]
    let core = Core { sparse: if tiles.is_none() && (core.rule.network().is_none() || interpreted) { cpu::sparse::Sparse::new(&core.rule) } else { None }, tiles, ..core };
    Ok(Universe { core: Arc::new(RwLock::new(core)), hub })
  }

  /// The core to read from, its quadtree current: a state the tiles are ahead with is brought
  /// over first.
  fn core(&self) -> std::sync::RwLockReadGuard<'_, Core> {
    {
      let c = self.core.read().unwrap();
      if !c.tiles_ahead {
        return c;
      }
    }
    self.core.write().unwrap().sync_host();
    self.core.read().unwrap()
  }
  fn core_mut(&mut self) -> std::sync::RwLockWriteGuard<'_, Core> {
    self.core.write().unwrap()
  }

  pub fn rule(&self) -> Rule {
    self.core().rule.clone()
  }
  pub fn config(&self) -> Config {
    self.core().config.clone()
  }
  /// The base tile's side, log2.
  pub fn base_tile_log2(&self) -> u32 {
    self.core().host.a as u32
  }
  pub fn has_gpu(&self) -> bool {
    #[cfg(feature = "gpu")]
    {
      self.core().gpu.is_some()
    }
    #[cfg(not(feature = "gpu"))]
    {
      false
    }
  }

  // ---- content ------------------------------------------------------------------------------

  /// Paste a pattern with its top-left cell at `origin`; its live cells replace those under them.
  pub fn load(&mut self, pattern: &Pattern, origin: (i64, i64)) -> Result<()> {
    let hub = self.hub.clone();
    let mut c = self.core_mut();
    c.sync_host();
    c.load(pattern, origin)?;
    c.after_edit(&hub);
    Ok(())
  }

  /// Set cells: `((x, y), state)`.
  pub fn set_cells(&mut self, cells: &[((i64, i64), u8)]) {
    let hub = self.hub.clone();
    let mut c = self.core_mut();
    c.sync_host();
    c.set_cells(cells);
    c.after_edit(&hub);
  }

  /// Remove every cell and start again at generation 0.
  pub fn clear(&mut self) {
    let hub = self.hub.clone();
    let mut c = self.core_mut();
    c.sync_host();
    c.root = Root { id: 0, level: c.host.a, x: 0, y: 0 };
    c.generation = 0;
    c.after_edit(&hub);
    hub.clear_history();
  }

  /// Write the universe as RLE or macrocell.
  pub fn save(&self, format: Format, out: &mut dyn std::io::Write) -> Result<()> {
    let text = self.core().save(format)?;
    out.write_all(text.as_bytes())?;
    Ok(())
  }

  // ---- time -----------------------------------------------------------------------------------

  /// Advance exactly `generations` generations.
  pub fn step(&mut self, generations: u64) -> StepReport {
    let hub = self.hub.clone();
    let mut c = self.core_mut();
    c.run(generations, None, &hub)
  }

  /// Advance by whole epochs until `budget` is spent; returns the generation reached.
  pub fn step_for(&mut self, budget: Duration) -> StepReport {
    let hub = self.hub.clone();
    let mut c = self.core_mut();
    c.run(u64::MAX, Some(budget), &hub)
  }

  pub fn generation(&self) -> u64 {
    self.core().generation
  }

  // ---- queries --------------------------------------------------------------------------------

  pub fn population(&self) -> u64 {
    self.core().population()
  }
  /// The bounding box of the live cells, `None` for an empty universe.
  pub fn bounding_box(&self) -> Option<Rect> {
    self.core().bounding_box()
  }
  /// One state per cell of `rect`, row-major, into `out` (`rect.w * rect.h`).
  pub fn read_region(&self, rect: Rect, out: &mut [u8]) {
    self.core().read_region(rect, out)
  }
  /// A summary per tile of side `2^level` on the absolute lattice, row-major over
  /// [`Rect::tiles`].
  pub fn tile_summary(&self, rect: Rect, level: u32, out: &mut [TileSummary]) {
    self.core().tile_summary(rect, level, out)
  }
  pub fn fingerprint(&self) -> Fingerprint {
    self.core().fingerprint()
  }
  pub fn stats(&self) -> Stats {
    self.core().stats()
  }

  // ---- introspection --------------------------------------------------------------------------

  pub fn observer(&self) -> Observer {
    self.hub.observers.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    self.core.write().unwrap().sync_host();
    Observer { hub: self.hub.clone(), core: Arc::downgrade(&self.core) }
  }
  /// Which maps are kept current at epoch boundaries; none by default.
  pub fn set_taps(&mut self, taps: Taps) {
    self.core_mut().taps = taps;
  }
  /// Answer the observers' queued map requests now (a paused UI calls this once per frame).
  pub fn serve(&self) {
    let c = self.core();
    self.hub.serve(&c);
  }
  /// The last step, wave by wave.
  pub fn trace_step(&mut self) -> StepTrace {
    self.core_mut().trace_step()
  }

  /// The GPU buffers a UI on the same device can draw from (feature `gpu`).
  #[cfg(feature = "gpu")]
  pub fn gpu_view(&self) -> Option<crate::gpu::GpuView> {
    self.core().gpu.as_ref().and_then(|g| g.view())
  }

  /// Run `f` with the host recursion and the root (read-only), syncing the state to the host first.
  pub fn with_host<R>(&mut self, f: impl FnOnce(&Engine, Root) -> R) -> R {
    let mut c = self.core_mut();
    c.sync_host();
    f(&c.host, c.root)
  }
}

fn make_policy(config: &Config, sched: &Scheduler, a: usize) -> Option<Policy> {
  let kind = match config.controller {
    Controller::Uniform => return None,
    Controller::Algorithm3 => PolicyKind::Adaptive,
    Controller::Priced => PolicyKind::Priced,
    Controller::PlainCells => PolicyKind::Fixed(Mode::Cells),
  };
  let rl = sched.step.region_log2() as usize;
  let k = sched.step.step_log2 as usize;
  let maxf = 4usize.clamp(a, rl.saturating_sub(1).max(a));
  Some(Policy::new(kind, rl, a, k, Mode::Floor(a), sched.model, maxf))
}

/// `floor(log2(n))` for `n >= 1`.
fn log2_floor(n: u64) -> u32 {
  63 - n.leading_zeros()
}

impl Core {
  fn min_level(&self) -> usize {
    (self.config.align_log2 as usize + 2).max(self.host.a + 2)
  }

  fn is_empty(&self) -> bool {
    self.host.is_empty(self.root.level, self.root.id)
  }

  /// Make the host's quadtree hold the state (the GPU's state is read back).
  pub(crate) fn sync_host(&mut self) {
    #[cfg(target_arch = "x86_64")]
    if self.tiles_ahead {
      self.tiles_sync();
    }
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_mut() {
      if g.holds_state() {
        let r = g.download(&mut self.host, self.config.align_log2 as usize);
        self.root = self.normalise(r);
      }
    }
  }

  /// Grow a root to at least the minimum level, keeping its corner.
  fn normalise(&mut self, mut r: Root) -> Root {
    let min = self.min_level();
    while r.level < min {
      let z = self.host.empty(r.level);
      r.id = self.host.intern(r.level + 1, [r.id, z, z, z]);
      r.level += 1;
    }
    r
  }

  fn after_edit(&mut self, hub: &Hub) {
    self.tiles_at = None;
    self.census = (NONE, 0, false, 0);
    self.bbox_cache = (NONE, 0, 0, 0.0);
    self.sched.cycles.reset();
    self.sched.racer.reset();
    if let Some(p) = self.policy.as_mut() {
      p.reset();
    }
    self.trace = None;
    self.gpu_trace = None;
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_mut() {
      g.invalidate();
    }
    hub.serve(self);
  }

  // ---- edits --------------------------------------------------------------------------------

  /// Grow the root until it covers the rectangle `[x0, x1) x [y0, y1)`.
  fn cover(&mut self, x0: i64, y0: i64, x1: i64, y1: i64) {
    if self.root.level < self.min_level() {
      self.root = self.normalise(self.root);
    }
    loop {
      let side = 1i64 << self.root.level;
      if x0 >= self.root.x && y0 >= self.root.y && x1 <= self.root.x + side && y1 <= self.root.y + side {
        return;
      }
      let h = side / 2;
      let r = self.root;
      let id = self.host.pushroot(r.id, r.level);
      self.root = Root { id, level: r.level + 1, x: r.x - h, y: r.y - h };
    }
  }

  fn set_cells(&mut self, cells: &[((i64, i64), u8)]) {
    if cells.is_empty() {
      return;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for &((x, y), _) in cells {
      x0 = x0.min(x);
      y0 = y0.min(y);
      x1 = x1.max(x + 1);
      y1 = y1.max(y + 1);
    }
    let states = self.rule.states();
    self.cover(x0, y0, x1, y1);
    let r = self.root;
    let rel: Vec<((u64, u64), u8)> = cells.iter().map(|&((x, y), v)| (((x - r.x) as u64, (y - r.y) as u64), if (v as u32) < states { v } else { 0 })).collect();
    let id = self.host.set_cells(r.id, r.level, &rel);
    self.root.id = id;
  }

  fn load(&mut self, pattern: &Pattern, origin: (i64, i64)) -> Result<()> {
    let states = self.rule.states();
    match pattern {
      Pattern::Cells(g) => {
        if let Some(&bad) = g.cells.iter().find(|&&c| c as u32 >= states) {
          return Err(Error::Pattern(format!("the pattern has state {bad}, the rule {}", states)));
        }
        if self.is_empty() {
          // build the quadtree directly, the corner on the aligned lattice
          let al = 1i64 << self.config.align_log2;
          let (ax, ay) = (origin.0.div_euclid(al) * al, origin.1.div_euclid(al) * al);
          let (px, py) = ((origin.0 - ax) as usize, (origin.1 - ay) as usize);
          let padded = if px == 0 && py == 0 { g.clone() } else { g.padded(px, py, g.w + px, g.h + py) };
          let (id, level) = self.host.from_grid(&padded);
          self.root = self.normalise(Root { id, level, x: ax, y: ay });
        } else {
          let mut cells = Vec::new();
          for y in 0..g.h {
            for x in 0..g.w {
              let c = g.get(x, y);
              if c != 0 {
                cells.push(((origin.0 + x as i64, origin.1 + y as i64), c));
              }
            }
          }
          self.set_cells(&cells);
        }
      }
      Pattern::Sparse(list) => {
        if let Some(bad) = list.iter().find(|c| c.1 as u32 >= states) {
          return Err(Error::Pattern(format!("the pattern has state {}, the rule {}", bad.1, states)));
        }
        let cells: Vec<((i64, i64), u8)> = list.iter().map(|&((x, y), s)| ((origin.0 + x, origin.1 + y), s)).collect();
        self.set_cells(&cells);
      }
      Pattern::Macrocell(m) => {
        let (id, level) = self.host.from_mc(m);
        let al = 1i64 << self.config.align_log2;
        if self.is_empty() && origin.0 % al == 0 && origin.1 % al == 0 {
          self.root = self.normalise(Root { id, level, x: origin.0, y: origin.1 });
        } else {
          let mut cells = Vec::new();
          self.host.for_each_cell(id, level, origin.0, origin.1, &mut |x, y, s| cells.push(((x, y), s)));
          if cells.iter().any(|c| c.1 as u32 >= states) {
            return Err(Error::Pattern(format!("the macrocell has states beyond the rule's {states}")));
          }
          self.set_cells(&cells);
        }
      }
    }
    Ok(())
  }

  fn save(&self, format: Format) -> Result<String> {
    let host = self.host_view();
    let (e, r) = (host.engine(), host.root());
    match format {
      Format::Macrocell => {
        let (id, level, _, _) = (r.id, r.level, r.x, r.y);
        Ok(e.write_macrocell(id, level, self.rule.name(), Some(self.generation)))
      }
      Format::Rle => {
        let Some((x0, y0, x1, y1)) = e.bbox(r.id, r.level, r.x, r.y) else {
          return Ok(write_rle(&Grid::new(0, 0), self.rule.name(), self.rule.states() == 2));
        };
        let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
        if (w as u64) * (h as u64) > 1 << 30 {
          return Err(Error::Pattern(format!("{w}x{h} cells are too many for RLE; save as macrocell")));
        }
        let mut g = Grid::new(w, h);
        e.read_rect(r.id, r.level, r.x, r.y, x0, y0, w, h, &mut g.cells);
        Ok(write_rle(&g, self.rule.name(), self.rule.states() == 2))
      }
    }
  }

  /// The host quadtree to read from: the host's own, or (while the GPU holds the state) a copy
  /// built from the GPU's.
  fn host_view(&self) -> HostView<'_> {
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      if g.holds_state() {
        let mut e = Engine::new(&self.rule, self.host.a, 1);
        let r = g.download_copy(&mut e, self.config.align_log2 as usize);
        return HostView::Owned(Box::new(e), r);
      }
    }
    HostView::Borrowed(&self.host, self.root)
  }

  // ---- stepping -------------------------------------------------------------------------------

  fn run(&mut self, generations: u64, budget: Option<Duration>, hub: &Hub) -> StepReport {
    #[cfg(target_arch = "x86_64")]
    if budget.is_none() && self.cpu_bulk() {
      return self.run_cpu(generations, hub);
    }
    let t0 = Instant::now();
    self.bulk = budget.is_none();
    if self.root.level < self.min_level() {
      self.root = self.normalise(self.root);
    }
    let mut rep = StepReport::default();
    let mut left = generations;
    while left > 0 {
      if let Some(b) = budget {
        if t0.elapsed() >= b {
          break;
        }
      }
      let epoch_budget = budget.map(|b| b.saturating_sub(t0.elapsed()));
      let (gens, engine, cu, wall) = self.epoch(left, epoch_budget, hub);
      if gens == 0 {
        break;
      }
      left -= gens;
      rep.add(engine, gens, cu, wall);
      rep.epochs += 1;
    }
    rep.wall = t0.elapsed();
    rep.generation = self.generation;
    hub.serve(self);
    rep
  }

  /// Whether the next memo step must first reach an even generation (alternating B0 rules).
  fn needs_parity_step(&self) -> bool {
    self.rule.alternates() && self.generation % 2 == 1
  }

  /// One epoch of at most `left` generations. Returns the generations run, the engine, the
  /// cell-updates they stand for and the wall time.
  fn epoch(&mut self, left: u64, budget: Option<Duration>, hub: &Hub) -> (u64, EngineKind, f64, Duration) {
    let t = Instant::now();
    // a known cycle: skip whole periods
    if let Some((p, dx, dy)) = self.sched.cycles.found {
      if left >= p && !self.needs_parity_step() {
        self.sync_host();
        let n = left / p;
        self.root.x += dx * n as i64;
        self.root.y += dy * n as i64;
        self.generation += n * p;
        let cu = self.bbox_cells() * (n * p) as f64;
        let wall = t.elapsed();
        self.account(EngineKind::Cycle, n * p, cu, wall);
        self.publish_simple(hub, Regime::HostRecursion, n * p, EngineKind::Cycle, cu, wall);
        return (n * p, EngineKind::Cycle, cu, wall);
      }
    }
    if self.needs_parity_step() || (left == 1 && self.rule.alternates()) {
      self.sync_host();
      let cu = self.cells_step(1);
      let wall = t.elapsed();
      self.account(EngineKind::HostCells, 1, cu, wall);
      self.publish_simple(hub, Regime::HostRecursion, 1, EngineKind::HostCells, cu, wall);
      return (1, EngineKind::HostCells, cu, wall);
    }
    #[allow(unused_variables)]
    let regime = self.choose_regime();
    #[cfg(feature = "gpu")]
    if regime != Regime::HostRecursion && self.gpu.is_some() {
      match self.gpu_epoch(regime, left, budget, hub) {
        Ok(Some(out)) => return out,
        Ok(None) => {}
        Err(e) => {
          // a GPU failure: fall back to the host for good
          eprintln!("ghl: GPU engine disabled after an error: {e}");
          self.gpu_error = Some(e.to_string());
          self.sync_host();
          self.gpu = None;
          self.sched.racer = crate::sched::Racer::new(&[Regime::HostRecursion]);
        }
      }
    }
    let _ = budget;
    self.host_epoch(left, hub)
  }

  fn choose_regime(&mut self) -> Regime {
    if let Some(r) = self.config.regime {
      return r;
    }
    #[cfg(feature = "gpu")]
    {
      if self.gpu.is_none() {
        return Regime::HostRecursion;
      }
      let active = self.active_cells();
      self.active = active;
      match crate::sched::epoch::floor_for(active, &self.sched.thresholds, self.host.a + 1) {
        None if self.config.race => self.sched.racer.choose(),
        None => Regime::SharedTile,
        Some(f) => {
          // the universe-wide floor: one level coarser than the rule's between A1 and A2
          if f != self.host.floor() {
            self.host.set_floor(f);
            if let Some(g) = self.gpu.as_mut() {
              g.set_floor(f);
            }
          }
          Regime::Memo
        }
      }
    }
    #[cfg(not(feature = "gpu"))]
    {
      Regime::HostRecursion
    }
  }

  /// Live cells in active blocks: the cells of the non-empty base tiles' 64×64 blocks.
  fn active_cells(&self) -> f64 {
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      if g.holds_state() {
        return g.active_cells();
      }
    }
    let bl = 6.max(self.host.a);
    self.host.count_nonempty(self.root.id, self.root.level, bl) as f64 * (1u64 << (2 * bl)) as f64
  }

  fn bbox_cells(&self) -> f64 {
    self.bounding_box().map(|r| r.area() as f64).unwrap_or(0.0)
  }

  /// [`Core::bbox_cells`] for the reports of a run of many short epochs: measured again when the
  /// root's level changes, and every 64 epochs.
  fn bbox_cells_cached(&mut self) -> f64 {
    let c = self.bbox_cache;
    if c.0 == self.root.id && c.1 == self.root.level {
      return c.3;
    }
    if c.0 != NONE && c.1 == self.root.level && self.epoch < c.2 + 64 {
      return c.3;
    }
    let cells = self.bbox_cells();
    self.bbox_cache = (self.root.id, self.root.level, self.epoch, cells);
    cells
  }

  /// Step the whole universe `gens` generations on the host's bit-planes (odd generations of
  /// alternating rules). Returns the cell-updates.
  fn cells_step(&mut self, gens: u64) -> f64 {
    let r = self.root;
    let Some((x0, y0, x1, y1)) = self.host.bbox(r.id, r.level, r.x, r.y) else {
      self.generation += gens;
      return 0.0;
    };
    let m = gens as i64 + 1;
    let al = 1i64 << self.config.align_log2;
    let (gx0, gy0) = ((x0 - m).div_euclid(al) * al, (y0 - m).div_euclid(al) * al);
    let (w, h) = ((x1 + m - gx0) as usize, (y1 + m - gy0) as usize);
    let mut g = Grid::new(w, h);
    self.host.read_rect(r.id, r.level, r.x, r.y, gx0, gy0, w, h, &mut g.cells);
    let mut pg = cpu::PlaneGrid::from_cells(self.rule.planes() as usize, w, h, &g.cells);
    let mut tmp = pg.clone();
    let leaf = cpu::Leaf::new(&self.rule);
    leaf.step(&mut pg, &mut tmp, gens as usize, self.generation);
    let out = Grid { w, h, cells: pg.to_cells(w, h) };
    let (id, level) = self.host.from_grid(&out);
    self.root = self.normalise(Root { id, level, x: gx0, y: gy0 });
    self.generation += gens;
    (w * h) as f64 * gens as f64
  }

  /// One epoch of the host recursion: a step of `2^k` generations from the root.
  fn host_epoch(&mut self, left: u64, hub: &Hub) -> (u64, EngineKind, f64, Duration) {
    self.sync_host();
    let t = Instant::now();
    let with_policy = self.policy.is_some();
    // a bulk run takes the largest power of two that fits what is left, as one HashLife step (capped
    // after a step that outgrew the memory); within a time budget the step follows the epochs' time
    let free_step = self.bulk && self.config.host_step_log2.is_none() && !with_policy && !self.config.trace;
    let k = if with_policy {
      self.sched.step.step_log2
    } else if free_step {
      self.host_step_cap.min(62)
    } else if self.bulk && self.config.host_step_log2.is_none() {
      self.sched.host_step_log2.max(10)
    } else {
      self.sched.host_step_log2
    };
    let mut k = k.min(log2_floor(left)) as usize;
    let mut gens = 1u64 << k;
    let mut mem_limit = self.config.host_memory_limit;
    self.host.set_step(k);
    let before: Vec<LevelStats> = self.host.levels.iter().map(|l| l.stats).collect();
    let tiles_before = self.host.stats.tile_inserts;
    if self.config.trace {
      self.host.wave_log = Some(Vec::new());
      self.host.brute_waves.clear();
    }
    let bbox_cells = self.bbox_cells_cached();
    let gen0 = self.generation;
    let r = self.root;
    let min_level = self.min_level();
    let mut nonempty: FxHashSet<(i64, i64)> = Default::default();
    let (id, level, x, y) = match self.policy.as_mut() {
      Some(p) => {
        let rl = p.rl;
        let mut cells = Vec::new();
        self.host.nonempty_at(r.id, r.level, r.x, r.y, rl, &mut cells);
        nonempty = cells.iter().map(|&(x, y)| (x >> rl, y >> rl)).collect();
        // the regions in plain cells are stepped together as one block, sharing their halos
        let regions: FxHashSet<(i64, i64)> = nonempty.iter().copied().filter(|&(x, y)| p.mode_at(x << rl, y << rl) == Mode::Cells).collect();
        let block = if regions.is_empty() || rl != k + 2 {
          None
        } else {
          let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
          for &(x, y) in &regions {
            x0 = x0.min(x << rl);
            y0 = y0.min(y << rl);
            x1 = x1.max((x + 1) << rl);
            y1 = y1.max((y + 1) << rl);
          }
          let t = gens as i64;
          let (gx0, gy0) = (x0 - t, y0 - t);
          let (w, h) = ((x1 - x0 + 2 * t) as usize, (y1 - y0 + 2 * t) as usize);
          let mut g = Grid::new(w, h);
          self.host.read_rect(r.id, r.level, r.x, r.y, gx0, gy0, w, h, &mut g.cells);
          let mut pg = cpu::PlaneGrid::from_cells(self.rule.planes() as usize, w, h, &g.cells);
          let mut tmp = pg.clone();
          cpu::Leaf::new(&self.rule).step(&mut pg, &mut tmp, gens as usize, gen0);
          Some(cpu::Block { grid: pg, x0: gx0, y0: gy0, level: rl + 1, rl, regions })
        };
        let mut wb = WithBlock { p, block };
        self.host.step_root_at(r.id, r.level, r.x, r.y, min_level.max(rl + 1), &mut wb)
      }
      None if self.config.trace => self.host.step_root_abs(r.id, r.level, r.x, r.y, min_level),
      None => loop {
        // the recursion cannot reclaim midway: a step is abandoned once it has created as many
        // nodes as the memory limit holds, or once a table may not or cannot grow, and taken in
        // shorter steps after a reclaim
        let room = (self.config.host_memory_limit / 48).saturating_sub(self.host.nodes_created());
        self.host.set_node_budget(if k <= 10 { u64::MAX } else { room.max(1 << 20) });
        self.host.set_memory_limit(mem_limit);
        let r = self.root;
        match self.host.step_root_fast(r.id, r.level, r.x, r.y, min_level) {
          Some(out) => break out,
          None => {
            if self.host.memory_short() && k <= 10 {
              mem_limit = u64::MAX; // the shortest step does not fit: only the allocator limits it
            }
            self.reclaim();
            k = k.saturating_sub(4).max(10).min(k);
            gens = 1u64 << k;
            self.host_step_cap = k as u32;
            self.host.set_step(k);
          }
        }
      },
    };
    if let Some(p) = self.policy.as_mut() {
      p.end_step(&nonempty);
    }
    self.root = Root { id, level, x, y };
    self.generation += gens;
    let wall = t.elapsed();
    if self.config.trace {
      let waves = self.host.wave_log.take().unwrap_or_default();
      let inserts: Vec<u64> = self.host.levels.iter().enumerate().map(|(l, lv)| lv.stats.inserts - before.get(l).map(|b| b.inserts).unwrap_or(0)).collect();
      self.trace = Some(HostTrace { generation: gen0, k, waves, brute: std::mem::take(&mut self.host.brute_waves), inserts });
      self.gpu_trace = None;
    }
    // the step and the region (equations (7)-(9)): lengthened while no region is in plain cells and
    // the hashing above the floor dominates, shortened when plain cells are entered
    if self.config.step_log2.is_none() {
      if let Some(p) = self.policy.as_ref() {
        let cells = p.regions_in(i64::MIN / 4, i64::MIN / 4, i64::MAX / 4, i64::MAX / 4).iter().filter(|r| r.mode == Mode::Cells).count();
        let entered = p.switches > self.policy_switches;
        self.policy_switches = p.switches;
        let fl = self.host.floor();
        let (mut above, mut all) = (0u64, 0u64);
        for (l, lv) in self.host.levels.iter().enumerate() {
          let d = lv.stats.since(before.get(l).unwrap_or(&LevelStats::default()));
          all += d.requests;
          if l > fl {
            above += d.requests;
          }
        }
        let share = if all == 0 { 0.0 } else { above as f64 / all as f64 };
        if self.sched.step.update(cells, entered, share) {
          self.policy = make_policy(&self.config, &self.sched, self.host.a);
          self.policy_switches = 0;
        }
      }
    }
    let cu = bbox_cells * gens as f64;
    self.account(EngineKind::Host, gens, cu, wall);
    if self.config.host_step_log2.is_none() && !with_policy {
      // within a time budget the step shrinks to fit it; a bulk run only lengthens it, since a
      // longer HashLife step costs less per generation
      let target = self.config.epoch_target.as_secs_f64();
      let floor = if self.bulk { self.sched.host_step_log2 } else { 0 };
      self.sched.adapt_host_step(wall.as_secs_f64(), target, floor);
    }
    if self.sched.racer.current == Some(Regime::HostRecursion) {
      self.sched.racer.report(Regime::HostRecursion, gens as f64 / wall.as_secs_f64().max(1e-9));
    }
    self.after_host_step();
    // counters of the epoch
    let levels: Vec<LevelCounters> = self
      .host
      .levels
      .iter()
      .enumerate()
      .skip(self.host.a + 1)
      .filter_map(|(l, lv)| {
        let d = lv.stats.since(before.get(l).unwrap_or(&LevelStats::default()));
        (d.requests > 0 || d.inserts > 0).then(|| LevelCounters {
          level: l as u32,
          side: 1 << l,
          windows: d.windows,
          distinct: d.requests,
          misses: d.misses,
          inserts: d.inserts,
          entries: lv.nodes.len() as u64,
          waves: d.waves,
        })
      })
      .collect();
    let a = self.host.a;
    let engines = vec![EngineUse {
      engine: EngineKind::Host,
      kernel: format!("host {}", leaf_name(&self.rule)),
      tile: (1 << a, 1 << a),
      k: 1 << (a - 1),
      generations: gens,
      cell_updates: cu,
      micros: wall.as_secs_f64() * 1e6,
    }];
    let _ = tiles_before;
    let s = self.sample(Regime::HostRecursion, gens, engines, levels, wall);
    hub.publish(s);
    hub.serve(self);
    (gens, EngineKind::Host, cu, wall)
  }

  /// Bookkeeping after a host step: cycle detection and reclaiming.
  fn after_host_step(&mut self) {
    if self.config.detect_cycles {
      let parity = if self.rule.alternates() { self.generation & 1 } else { 0 };
      let key = (self.root.id as u64) << 9 | (self.root.level as u64) << 1 | parity;
      let (g, x, y) = (self.generation, self.root.x, self.root.y);
      self.sched.cycles.record(key, g, x, y);
    }
    if self.host.memory_bytes() > self.config.host_memory_limit {
      self.reclaim();
    }
  }

  /// Drop the host's unreachable nodes.
  pub(crate) fn reclaim(&mut self) {
    let r = self.root;
    let (map, _) = reclaim::reclaim(&mut self.host, &[(r.level, r.id)], true);
    self.root.id = map.node(r.level, r.id);
    if self.host.memory_bytes() > self.config.host_memory_limit / 2 {
      // results kept too much alive: drop them as well
      let r = self.root;
      let (map, _) = reclaim::reclaim(&mut self.host, &[(r.level, r.id)], false);
      self.root.id = map.node(r.level, r.id);
    }
    self.reclaims += 1;
    // IDs were renumbered: what was remembered by ID is forgotten
    self.tiles_at = None;
    self.census = (NONE, 0, false, 0);
    self.bbox_cache = (NONE, 0, 0, 0.0);
    if let Some(p) = self.policy.as_mut() {
      p.forget_nodes();
    }
    self.sched.cycles.reset();
    self.trace = None;
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_mut() {
      g.host_reclaimed();
    }
  }

  pub(crate) fn account(&mut self, e: EngineKind, gens: u64, cu: f64, wall: Duration) {
    self.last_engine = Some(e);
    self.epoch += 1;
    match self.totals.iter_mut().find(|x| x.0 == e) {
      Some(x) => {
        x.1.generations += gens;
        x.1.cell_updates += cu;
        x.1.wall += wall;
      }
      None => self.totals.push((e, EngineTime { generations: gens, cell_updates: cu, wall })),
    }
  }

  fn publish_simple(&self, hub: &Hub, regime: Regime, gens: u64, e: EngineKind, cu: f64, wall: Duration) {
    let engines = vec![EngineUse { engine: e, kernel: e.name().into(), tile: (1, 1), k: 1, generations: gens, cell_updates: cu, micros: wall.as_secs_f64() * 1e6 }];
    hub.publish(self.sample(regime, gens, engines, Vec::new(), wall));
  }

  pub(crate) fn sample(&self, regime: Regime, gens: u64, engines: Vec<EngineUse>, levels: Vec<LevelCounters>, wall: Duration) -> Sample {
    Sample {
      epoch: self.epoch,
      generation: self.generation,
      generations: gens,
      step: self.sched.step.step() as u32,
      region_side: 1 << self.sched.step.region_log2(),
      regime,
      engines,
      levels,
      depth: Depth {
        active_cells: self.active as u64,
        a1: self.sched.thresholds.a1,
        a2: self.sched.thresholds.a2,
        floor: 2 << self.host.floor().saturating_sub(1),
        dispatch_us: self.sched.rates.dispatch_s * 1e6,
        raced: self.sched.racer.rates(),
      },
      overflows: self.overflows as u32,
      memory: self.memory(),
      population: self.population(),
      micros: wall.as_secs_f64() * 1e6,
    }
  }

  fn memory(&self) -> Memory {
    #[allow(unused_mut)]
    let mut m = Memory { host: self.host.memory_bytes(), ..Default::default() };
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      let gm = g.memory();
      m.grids = gm.grids;
      m.tables = gm.tables;
      m.tile_store = gm.tile_store;
      m.atlas = gm.atlas;
    }
    m
  }

  // ---- queries --------------------------------------------------------------------------------

  pub(crate) fn population(&self) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if self.tiles_ahead {
      return match (&self.tiles, &self.sparse) {
        (Some(t), _) => t.population(),
        (None, Some(e)) => e.population(),
        (None, None) => 0,
      };
    }
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      if g.holds_state() {
        return g.population();
      }
    }
    self.host.population(self.root.level, self.root.id)
  }

  pub(crate) fn bounding_box(&self) -> Option<Rect> {
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      if g.holds_state() {
        return g.bounding_box();
      }
    }
    let r = self.root;
    self.host.bbox(r.id, r.level, r.x, r.y).map(|(x0, y0, x1, y1)| Rect::from_corners(x0, y0, x1, y1))
  }

  pub(crate) fn read_region(&self, rect: Rect, out: &mut [u8]) {
    let n = (rect.w * rect.h) as usize;
    out[..n].fill(0);
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      if g.holds_state() {
        g.read_region(rect, out);
        return;
      }
    }
    let r = self.root;
    self.host.read_rect(r.id, r.level, r.x, r.y, rect.x, rect.y, rect.w as usize, rect.h as usize, out);
  }

  pub(crate) fn tile_summary(&self, rect: Rect, level: u32, out: &mut [TileSummary]) {
    let (tx0, ty0, nx, ny) = rect.tiles(level);
    let palette = self.rule.palette().to_vec();
    let s = 1i64 << level;
    let view = self.host_view();
    let (e, r) = (view.engine(), view.root());
    let mut memo: rustc_hash::FxHashMap<(usize, u32), (u64, [u64; 3])> = Default::default();
    let dead = palette.first().copied().unwrap_or([0, 0, 0]);
    for j in 0..ny {
      for i in 0..nx {
        let (x, y) = ((tx0 + i as i64) * s, (ty0 + j as i64) * s);
        let (pop, sum) = sum_rect(e, r, x, y, s, &palette, &mut memo);
        let cells = (s * s) as u64;
        let mut color = [0u8; 3];
        for ch in 0..3 {
          let total = sum[ch] + (cells - pop) * dead[ch] as u64;
          color[ch] = ((total + cells / 2) / cells) as u8;
        }
        out[j * nx + i] = TileSummary { population: pop, color };
      }
    }
  }

  pub(crate) fn fingerprint(&self) -> Fingerprint {
    let view = self.host_view();
    let r = view.root();
    view.engine().fingerprint(r.id, r.level)
  }

  pub(crate) fn stats(&self) -> Stats {
    let levels: Vec<(u32, u64, u64)> = self.host.levels.iter().enumerate().skip(self.host.a + 1).filter(|(_, l)| l.stats.requests > 0).map(|(l, lv)| (l as u32, lv.stats.requests, lv.stats.misses)).collect();
    #[allow(unused_mut)]
    let mut s = Stats {
      generation: self.generation,
      population: self.population(),
      engine: self.last_engine,
      engines: self.totals.clone(),
      levels,
      host_nodes: self.host.total_nodes() as u64,
      host_tiles: self.host.num_tiles() as u64,
      gpu_entries: 0,
      memory: self.memory(),
      overflows: self.overflows,
      reclaims: self.reclaims,
      step: 1 << self.host.step_log2(),
      base_tile: 1 << self.host.a,
      cycle: self.sched.cycles.found,
      gpu_error: self.gpu_error.clone(),
    };
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      s.gpu_entries = g.entries();
      s.overflows += g.overflows();
    }
    s
  }

  // ---- maps for the inspector ---------------------------------------------------------------

  /// IDs of the level-`level` nodes covering `rect` on the absolute lattice (`NONE` outside the
  /// universe's root).
  pub(crate) fn ids(&self, rect: Rect, level: u32) -> Vec<TileId> {
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      if g.holds_state() {
        if let Some(v) = g.ids(rect, level) {
          return v;
        }
      }
    }
    let (tx0, ty0, nx, ny) = rect.tiles(level);
    let mut out = vec![NONE; nx * ny];
    let l = level as usize;
    if l < self.host.a || l > self.root.level {
      return out;
    }
    let s = 1i64 << level;
    for j in 0..ny {
      for i in 0..nx {
        let (x, y) = ((tx0 + i as i64) * s, (ty0 + j as i64) * s);
        out[j * nx + i] = self.node_at(x, y, l).unwrap_or(NONE);
      }
    }
    out
  }

  /// The level-`l` node with its corner at absolute `(x, y)`, if it is on the root's lattice.
  fn node_at(&self, x: i64, y: i64, l: usize) -> Option<u32> {
    let r = self.root;
    let side = 1i64 << r.level;
    let (dx, dy) = (x - r.x, y - r.y);
    if dx < 0 || dy < 0 || dx >= side || dy >= side || dx % (1 << l) != 0 || dy % (1 << l) != 0 {
      return None;
    }
    let (mut id, mut lv) = (r.id, r.level);
    let (mut px, mut py) = (dx as u64, dy as u64);
    while lv > l {
      let h = 1u64 << (lv - 1);
      let q = (px >= h) as usize | ((py >= h) as usize) << 1;
      id = self.host.ch(lv, id)[q];
      px &= h - 1;
      py &= h - 1;
      lv -= 1;
    }
    Some(id)
  }

  pub(crate) fn tile(&self, level: u32, id: TileId) -> Option<Tile> {
    #[cfg(feature = "gpu")]
    if let Some(t) = self.gpu.as_ref().and_then(|g| g.tile(level, id)) {
      return t;
    }
    let l = level as usize;
    if l == self.host.a {
      return ((id as usize) < self.host.num_tiles()).then(|| Tile::Cells { side: 1 << level, cells: self.host.tile_cells(id) });
    }
    let lv = self.host.levels.get(l)?;
    let ch = lv.nodes.get(id as usize)?.ch;
    Some(Tile::Node { level, children: ch, population: self.host.population(l, id) })
  }

  /// Per tile of the sweep level touched by `rect`: whether the window of the 2×2 tiles that ends
  /// at it (the harness's phase-A key) is memoized.
  pub(crate) fn outcomes(&self, rect: Rect) -> Vec<inspect::Outcome> {
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      if let Some(v) = g.outcomes(rect) {
        return v;
      }
    }
    let lt = self.sched.sweep.lt as usize;
    let (tx0, ty0, nx, ny) = rect.tiles(lt as u32);
    let s = 1i64 << lt;
    let z = self.host.empty_ids().get(lt).copied().unwrap_or(NONE);
    let mut out = Vec::with_capacity(nx * ny);
    for j in 0..ny {
      for i in 0..nx {
        let (x, y) = ((tx0 + i as i64) * s, (ty0 + j as i64) * s);
        let at = |dx: i64, dy: i64| self.node_at(x + dx * s, y + dy * s, lt).unwrap_or(z);
        let key = [at(-1, -1), at(0, -1), at(-1, 0), at(0, 0)];
        out.push(if key.iter().all(|&k| k == z) {
          inspect::Outcome::Empty
        } else {
          match self.host.find(lt + 1, key) {
            Some(n) if self.host.result(lt + 1, n) != NONE => inspect::Outcome::Hit,
            _ => inspect::Outcome::Miss,
          }
        });
      }
    }
    out
  }

  pub(crate) fn regions(&self, rect: Rect) -> Vec<RegionInfo> {
    let rl = self.sched.step.region_log2();
    match self.policy.as_ref() {
      Some(p) => p
        .regions_in(rect.x, rect.y, rect.x1(), rect.y1())
        .into_iter()
        .map(|r| RegionInfo {
          x: r.x,
          y: r.y,
          side: 1 << p.rl,
          engine: match r.mode {
            Mode::Floor(f) => RegionEngine::Floor(2 << f),
            Mode::Cells => RegionEngine::Cells,
          },
          steps: r.steps,
          price_floor_ns: r.price_floor_ns,
          price_cells_ns: r.price_cells_ns,
          charged_ns: r.charged_ns,
          switches: r.switches,
        })
        .collect(),
      None => {
        let mut cells = Vec::new();
        let mut host_regions = Vec::new();
        let r = self.root;
        // the uniform floor: every region with content, at the floor
        let l = rl as usize;
        if l <= r.level {
          let mut e_cells = Vec::new();
          collect_nonempty(&self.host, r.id, r.level, r.x, r.y, l, &mut e_cells);
          cells = e_cells;
        }
        for (x, y) in cells {
          if Rect::new(x, y, 1 << rl, 1 << rl).intersect(&rect).is_empty() {
            continue;
          }
          host_regions.push(RegionInfo {
            x,
            y,
            side: 1 << rl,
            engine: RegionEngine::Floor(2 << self.host.a),
            steps: [0, 0],
            price_floor_ns: 0.0,
            price_cells_ns: 0.0,
            charged_ns: 0.0,
            switches: 0,
          });
        }
        host_regions
      }
    }
  }

  /// The level's table in the GPU's layout (entries with a memoized result).
  fn level_table(&self, level: u32) -> Option<(Vec<u32>, u32, f64, u64)> {
    let lv = self.host.levels.get(level as usize)?;
    let n = lv.results();
    let (t, mask, avg) = tile::build_table(lv.nodes.iter().filter(|n| n.res != NONE).map(|n| (n.ch, n.res)), n, 10);
    Some((t, mask, avg, n as u64))
  }

  pub(crate) fn memo_stats(&self, level: u32) -> MemoStats {
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      if let Some(m) = g.memo_stats(level) {
        return m;
      }
    }
    let Some((t, mask, avg, n)) = self.level_table(level) else {
      return MemoStats { level, ..Default::default() };
    };
    let mut hist = vec![0u64; 32];
    for d in tile::displacements(&t, mask).flatten() {
      hist[(d as usize).min(31)] += 1;
    }
    let slots = mask as u64 + 1;
    MemoStats { level, entries: n, slots, bytes: slots * 32, load: n as f64 / slots as f64, avg_probes: avg, displacement: hist }
  }

  pub(crate) fn memo_map(&self, level: u32, slots: Range<u64>) -> Vec<Slot> {
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      if let Some(m) = g.memo_map(level, slots.clone()) {
        return m;
      }
    }
    let Some((t, mask, _, _)) = self.level_table(level) else { return Vec::new() };
    let disp: Vec<Option<u32>> = tile::displacements(&t, mask).collect();
    (slots.start..slots.end.min(mask as u64 + 1))
      .map(|s| {
        let b = s as usize * 8;
        match disp[s as usize] {
          None => Slot { state: SlotState::Empty, key: [NONE; 4], value: NONE, displacement: 0 },
          Some(d) => Slot { state: SlotState::Committed, key: [t[b], t[b + 1], t[b + 2], t[b + 3]], value: t[b + 4], displacement: d },
        }
      })
      .collect()
  }

  pub(crate) fn memo_lookup(&self, level: u32, key: [TileId; 4]) -> Option<MemoEntry> {
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_ref() {
      if let Some(m) = g.memo_lookup(level, key) {
        return m;
      }
    }
    let id = self.host.find(level as usize, key)?;
    let r = self.host.result(level as usize, id);
    Some(MemoEntry { level, key, id, result: (r != NONE).then_some(r), slot: id as u64 })
  }

  pub(crate) fn read_planes(&self, x: i64, y: i64) -> Planes {
    let x0 = x.div_euclid(32) * 32;
    let mut rows = vec![0u8; 34 * 3];
    let rect = Rect::new(x0 - 1, y - 1, 34, 3);
    self.read_region(rect, &mut rows);
    let planes = self.rule.planes() as usize;
    let cell = |dx: i64, dy: i64| rows[((dy + 1) * 34 + dx + 1) as usize];
    let mut words = vec![[0u32; 9]; planes];
    for (k, w) in words.iter_mut().enumerate() {
      for (p, pos) in crate::rule::Pos::ALL.iter().enumerate() {
        let (ox, oy) = pos.offset();
        let mut v = 0u32;
        for i in 0..32i64 {
          v |= (((cell(i + ox as i64, oy as i64) >> k) & 1) as u32) << i;
        }
        w[p] = v;
      }
    }
    Planes { x: x0, y, words, cells: (0..32).map(|i| cell(i, 0)).collect() }
  }

  pub(crate) fn level_info(&self, level: u32) -> LevelInfo {
    let l = level as usize;
    let r = self.root;
    let mut info = LevelInfo { level, side: 1u64 << level, ..Default::default() };
    info.empty = self.host.empty_ids().get(l).copied().filter(|&z| z != NONE);
    if l < self.host.a || l > r.level {
      return info;
    }
    info.nonempty = self.host.count_nonempty(r.id, r.level, l);
    let mut seen: FxHashSet<u32> = Default::default();
    distinct_at(&self.host, r.id, r.level, l, &mut seen, &mut FxHashSet::default());
    info.distinct = seen.len() as u64;
    if l == self.host.a {
      info.entries = self.host.num_tiles() as u64;
    } else if let Some(lv) = self.host.levels.get(l) {
      info.entries = lv.nodes.len() as u64;
      info.results = lv.results() as u64;
    }
    info
  }

  fn trace_step(&mut self) -> StepTrace {
    #[cfg(feature = "gpu")]
    if matches!(self.last_engine, Some(EngineKind::GpuMemo)) {
      if let Some(t) = self.gpu.as_ref().and_then(|g| g.last_trace()) {
        return t;
      }
    }
    if let Some(t) = self.gpu_trace.clone() {
      return t;
    }
    let Some(t) = self.trace.as_ref() else { return StepTrace::default() };
    let a = self.host.a;
    let waves: Vec<Wave> = t
      .waves
      .iter()
      .map(|w| {
        let l = w[0];
        Wave {
          level: l,
          side: 1 << l,
          generations: 1 << (l as usize - 2).min(t.k),
          requests: w[1] as u64,
          distinct: w[1] as u64,
          misses: w[2] as u64,
          inserts: 0,
          dispatches: if w[2] > 0 { 1 } else { 0 },
          capacity: w[1] as u64,
          micros: 0.0,
          parent: (w[3] != NONE).then_some(w[3]),
        }
      })
      .collect();
    let mut atlases = Vec::new();
    for b in &t.brute {
      let l = b.level as usize;
      let side = 1usize << l;
      let windows = b
        .ids
        .iter()
        .take(4096)
        .map(|&id| {
          let r = self.host.result(l, id);
          let result = if r == NONE { Vec::new() } else if l - 1 == a { self.host.tile_cells(r) } else { self.host.expand(r, l - 1).cells };
          inspect::AtlasWindow { id, cells: self.host.expand(id, l).cells, result }
        })
        .collect();
      atlases.push(inspect::Atlas { wave: b.wave, level: b.level, side: side as u32, generations: 1 << (l - 2).min(t.k), windows });
    }
    let _ = &t.inserts;
    StepTrace { generation: t.generation, step: 1 << t.k, engine: Some(EngineKind::Host), waves, atlases }
  }
}

/// The controller's policy with the block of plain-cells regions of the current step.
/// Nodes a step may create on one thread before it goes on on several: a step that is done
/// sooner (most are, once the memo knows the universe) never starts a thread.
const THREADS_AFTER: u64 = 200_000;

/// Advance `left` generations by HashLife steps, the largest power of two first (`cap`: the longest
/// step, lowered when one outgrew the memory). `None` when `cancel` was set meanwhile.
///
/// With `threads` of two or more (`Config::threads`), a step goes on on that many once it has
/// created [`THREADS_AFTER`] nodes on one, if the universe spreads far enough to share (sixteen
/// squares of the fork level) and `busy` is not set (the tiles are running beside it and need the
/// cores).
#[allow(clippy::too_many_arguments)]
fn host_run(e: &mut Engine, mut root: Root, mut left: u64, min_level: usize, cap: &mut u32, memory_limit: u64, threads: usize, busy: Option<&std::sync::atomic::AtomicBool>, cancel: Option<&std::sync::atomic::AtomicBool>) -> Option<Root> {
  use std::sync::atomic::Ordering::Relaxed;
  let mut mem_limit = memory_limit;
  while left > 0 {
    let mut k = log2_floor(left).min(*cap).min(62) as usize;
    loop {
      e.set_step(k);
      e.set_memory_limit(mem_limit);
      // the recursion cannot reclaim midway: a step is abandoned once it has created as many
      // nodes as the memory limit holds, or once a table may not or cannot grow, and taken in
      // shorter steps after a reclaim
      let room = (memory_limit / 48).saturating_sub(e.nodes_created());
      let on_threads = threads >= 2 && e.can_step_on_threads() && room > 4 * THREADS_AFTER && !busy.is_some_and(|b| b.load(Relaxed)) && e.spread(root.id, root.level, e.fork_level(), 16) >= 16;
      e.set_node_budget(if on_threads { THREADS_AFTER } else if k <= 10 { u64::MAX } else { room.max(1 << 20) });
      if let Some((id, level, x, y)) = e.step_root_fast(root.id, root.level, root.x, root.y, min_level) {
        root = Root { id, level, x, y };
        break;
      }
      if cancel.is_some_and(|c| c.load(Relaxed)) {
        return None;
      }
      if on_threads {
        // the rest of the step on threads; what the one thread memoized stays. Room that runs
        // out is reserved again, larger, for as long as the memory limit allows
        let mut stepped = false;
        while e.memory_bytes() <= memory_limit {
          match e.step_root_par(root.id, root.level, root.x, root.y, min_level, threads, cancel, None) {
            cpu::par::ParStep::Done(id, level, x, y) => {
              root = Root { id, level, x, y };
              stepped = true;
              break;
            }
            cpu::par::ParStep::Cancelled => return None,
            cpu::par::ParStep::Full | cpu::par::ParStep::Paused => {}
          }
          if e.memory_short() {
            break;
          }
        }
        if stepped {
          break;
        }
      }
      if e.memory_short() && k <= 10 {
        mem_limit = u64::MAX; // the shortest step does not fit: only the allocator limits it
      }
      let (map, _) = reclaim::reclaim(e, &[(root.level, root.id)], true);
      root.id = map.node(root.level, root.id);
      if e.memory_bytes() > memory_limit / 2 {
        let (map, _) = reclaim::reclaim(e, &[(root.level, root.id)], false);
        root.id = map.node(root.level, root.id);
      }
      k = k.saturating_sub(4).max(10).min(k);
      *cap = k as u32;
    }
    left -= 1u64 << k;
  }
  Some(root)
}

/// The recursion alone for at most `lead`: the new root when it finished in time. A step it gave up
/// leaves what it memoized for the next.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "gpu")]
fn host_lead(e: &mut Engine, root: Root, gens: u64, min_level: usize, cap: &mut u32, memory_limit: u64, threads: usize, lead: Duration) -> Option<Root> {
  use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
  let cancel = Arc::new(AtomicBool::new(false));
  let done = AtomicBool::new(false);
  e.set_cancel(Some(cancel.clone()));
  let t0 = Instant::now();
  let out = std::thread::scope(|sc| {
    let (flag, finished) = (&cancel, &done);
    sc.spawn(move || {
      while !finished.load(Relaxed) {
        if t0.elapsed() >= lead {
          flag.store(true, Relaxed);
          return;
        }
        std::hint::spin_loop();
        std::thread::yield_now();
      }
    });
    let out = host_run(e, root, gens, min_level, cap, memory_limit, threads, None, Some(flag));
    finished.store(true, Relaxed);
    out
  });
  e.set_cancel(None);
  out
}

/// The tiles' side of a duel: `gens` generations beside the recursion, `true` when they finished
/// (`false`: cancelled, or the tiles outgrew a quarter of the memory limit).
///
/// The tiles take cache and memory traffic from the recursion, so they run in earnest only where
/// they can win. A prior decides how eager they are: the 16×16 blocks of two generations are
/// remembered and those of the third looked up among them. Where few were seen before (a soup:
/// nothing is still or repeats, and the recursion would brute-force and hash every window for
/// nothing), the tiles run at once, on every thread but the recursion's. Where most were, the
/// tiles wait until the time passed is an eighth of what they would need for the rest: if the
/// recursion finishes before, they never disturbed it; if not, they lose an eighth.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn tiles_side(t: &mut cpu::tiles::Tiles, gens: u64, generation: u64, memory_limit: u64, cancel: &std::sync::atomic::AtomicBool, busy: &std::sync::atomic::AtomicBool, few: bool, threads: usize, t0: Instant) -> bool {
  use std::sync::atomic::Ordering::Relaxed;
  let mut done = 0u64;
  let mut eager = few;
  let mut per_gen = 0.0f64;
  if !few && gens > 2 {
    let c0 = Instant::now();
    let mut seen: FxHashSet<u64> = FxHashSet::default();
    let mut blocks: Vec<u64> = Vec::new();
    for _ in 0..2 {
      blocks.clear();
      t.block_hashes(&mut blocks);
      seen.extend(blocks.iter().copied());
      done += t.run(1, generation + done, 1, Some(cancel));
    }
    blocks.clear();
    t.block_hashes(&mut blocks);
    let known = if blocks.is_empty() { 1.0 } else { blocks.iter().filter(|h| seen.contains(h)).count() as f64 / blocks.len() as f64 };
    eager = known < 0.5;
    per_gen = c0.elapsed().as_secs_f64() / 2.0;
  }
  // many tiles stepped at once take every core: the recursion stays on its one thread then
  busy.store(eager && t.active() >= 64, Relaxed);
  while done < gens {
    if cancel.load(Relaxed) || t.memory_bytes() > memory_limit / 4 {
      return false;
    }
    if t.active() == 0 {
      // nothing can change any more
      t.run(gens - done, generation + done, 1, None);
      return true;
    }
    if !eager && t0.elapsed().as_secs_f64() * 8.0 < per_gen * (gens - done) as f64 {
      std::thread::sleep(Duration::from_micros(500));
      continue;
    }
    if !eager {
      busy.store(t.active() >= 64, Relaxed);
    }
    let c0 = Instant::now();
    let ran = t.run((gens - done).min(64), generation + done, threads, Some(cancel));
    if ran > 0 {
      let s = c0.elapsed().as_secs_f64() / ran as f64;
      per_gen = if per_gen == 0.0 { s } else { 0.5 * (per_gen + s) };
    }
    done += ran;
  }
  !cancel.load(Relaxed)
}

/// The events' side of a duel (a rule without a network): `gens` generations beside the
/// recursion, `true` when they finished. A generation costs what changed in the one before, so
/// the events run at once on a small universe and otherwise once the time passed is an eighth of
/// what they would need for the rest, measured on chunks that start at one generation.
#[cfg(target_arch = "x86_64")]
fn sparse_side(e: &mut cpu::sparse::Sparse, gens: u64, memory_limit: u64, cancel: &std::sync::atomic::AtomicBool, few: bool, t0: Instant) -> bool {
  use std::sync::atomic::Ordering::Relaxed;
  let mut done = 0u64;
  let mut per_gen = 0.0f64;
  let mut chunk = 1u64;
  while done < gens {
    if cancel.load(Relaxed) || e.memory_bytes() > memory_limit / 4 {
      return false;
    }
    if e.active() == 0 {
      e.run(gens - done, None);
      return true;
    }
    if !few && per_gen > 0.0 && t0.elapsed().as_secs_f64() * 8.0 < per_gen * (gens - done) as f64 {
      std::thread::sleep(Duration::from_micros(500));
      continue;
    }
    let c0 = Instant::now();
    let ran = e.run((gens - done).min(chunk), Some(cancel));
    let dt = c0.elapsed().as_secs_f64();
    if ran > 0 {
      per_gen = if per_gen == 0.0 { dt / ran as f64 } else { 0.5 * (per_gen + dt / ran as f64) };
    }
    // chunks of about a millisecond, so that a cancel is seen soon
    if dt < 0.5e-3 && chunk < 4096 {
      chunk *= 2;
    }
    done += ran;
  }
  !cancel.load(Relaxed)
}

/// Bulk runs on the host: the recursion against plain cells on tiles.
#[cfg(target_arch = "x86_64")]
impl Core {
  /// Whether a run without a time budget goes through [`Core::run_cpu`]: no GPU, no controller,
  /// no trace, no fixed step.
  fn cpu_bulk(&self) -> bool {
    #[cfg(feature = "gpu")]
    if self.gpu.is_some() && self.config.regime.is_some_and(|r| r != Regime::HostRecursion) {
      return false;
    }
    self.policy.is_none() && !self.config.trace && self.config.host_step_log2.is_none() && !matches!(self.config.regime, Some(Regime::Memo) | Some(Regime::SharedTile))
  }

  /// Whether the host's content is for the tiles: at most 2^18 places hold a base tile, and those
  /// tiles are mostly distinct (where a quarter of the places or fewer hold distinct tiles the
  /// universe repeats in space and the memo carries it) or few.
  fn tiles_eligible(&mut self) -> bool {
    if self.tiles.is_none() && self.sparse.is_none() {
      return false;
    }
    let r = self.root;
    if self.census.0 == r.id && self.census.1 == r.level {
      return self.census.2;
    }
    let fits = r.level <= 36 && r.x.abs() < 1 << 36 && r.y.abs() < 1 << 36;
    // with the empty node of every level at hand, an empty node is told by its ID
    self.host.empty(r.level);
    let (mut ok, places) = match self.host.census(r.id, r.level, 1 << 18) {
      Some((places, distinct)) if fits => (places <= 256 || distinct * 4 >= places, places),
      _ => (false, 0),
    };
    if self.tiles.is_none() && fits {
      // the events keep one state per cell of the bounding box: at most 2^24 cells, whatever
      // repeats in them
      ok = places > 0 && self.host.bbox(r.id, r.level, r.x, r.y).is_some_and(|(x0, y0, x1, y1)| (x1 - x0 + 16).saturating_mul(y1 - y0 + 16) <= 1 << 24);
    }
    self.census = (r.id, r.level, ok, places);
    ok
  }

  /// Bring the host's state into the tiles, unless they hold it already.
  fn tiles_load(&mut self) {
    if self.tiles_ahead || self.tiles_at == Some((self.root, self.generation)) {
      return;
    }
    if self.tiles.is_none() {
      let (host, e) = (&self.host, self.sparse.as_mut().expect("an event engine"));
      let r = self.root;
      let bbox = host.bbox(r.id, r.level, r.x, r.y).unwrap_or((0, 0, 1, 1));
      e.load(bbox, &mut |f| host.for_each_cell(r.id, r.level, r.x, r.y, &mut |x, y, s| f(x, y, s)));
      self.tiles_at = Some((self.root, self.generation));
      return;
    }
    let (host, tiles) = (&self.host, self.tiles.as_mut().expect("a tile engine"));
    tiles.clear();
    let geom = host.geom;
    let (side, planes) = (geom.side, geom.planes as usize);
    let r = self.root;
    // node by node of 64×64 cells: one tile each, filled from its base tiles
    host.for_each_node(r.id, r.level, r.x, r.y, 6.max(host.a), &mut |nx, ny, node| {
      let t = tiles.tile_at((nx >> 6) as i32, (ny >> 6) as i32);
      host.for_each_tile(node, 6.max(host.a), nx, ny, &mut |x, y, id| {
        let words = host.tile_words(id);
        let (ox, oy) = ((x & 63) as usize, (y & 63) as usize);
        for k in 0..planes {
          let p = &mut tiles.plane_mut(t, k)[oy..oy + side];
          let w = &words[k * geom.wpp..(k + 1) * geom.wpp];
          match side {
            // rows of 8 and 16 cells lie four and two to a word
            8 => {
              for (yy, r) in p.iter_mut().enumerate() {
                *r |= ((w[yy / 4] >> (8 * (yy % 4))) as u64 & 0xFF) << ox;
              }
            }
            16 => {
              for (i, &v) in w.iter().enumerate() {
                p[2 * i] |= (v as u64 & 0xFFFF) << ox;
                p[2 * i + 1] |= (v as u64 >> 16) << ox;
              }
            }
            _ => {
              for (yy, r) in p.iter_mut().enumerate() {
                *r |= geom.row(words, k, yy) << ox;
              }
            }
          }
        }
      });
    });
    tiles.prepare();
    self.tiles_at = Some((self.root, self.generation));
  }

  /// Build the host's quadtree from the tiles' state.
  fn tiles_sync(&mut self) {
    if self.tiles.is_none() {
      // the events' grid, cut to its live cells, on the aligned lattice
      let e = self.sparse.as_ref().expect("an event engine");
      let (gx, gy, w, h, cells) = e.grid();
      let whole = Grid { w, h, cells: cells.to_vec() };
      let root = match whole.bbox() {
        None => Root { id: 0, level: self.host.a, x: 0, y: 0 },
        Some((x0, y0, x1, y1)) => {
          let al = 1i64 << self.config.align_log2;
          let (ox, oy) = (gx + x0 as i64, gy + y0 as i64);
          let (ax, ay) = (ox.div_euclid(al) * al, oy.div_euclid(al) * al);
          let (px, py) = ((ox - ax) as usize, (oy - ay) as usize);
          let mut g = Grid::new(px + x1 - x0, py + y1 - y0);
          for y in y0..y1 {
            g.cells[(py + y - y0) * g.w + px..(py + y - y0) * g.w + px + (x1 - x0)].copy_from_slice(&whole.cells[y * w + x0..y * w + x1]);
          }
          let (id, level) = self.host.from_grid(&g);
          Root { id, level, x: ax, y: ay }
        }
      };
      self.root = self.normalise(root);
      self.tiles_ahead = false;
      self.tiles_at = Some((self.root, self.generation));
      return;
    }
    let tiles = self.tiles.as_ref().expect("a tile engine");
    let planes = self.host.geom.planes as usize;
    let a = self.host.a;
    let mut rows = vec![0u64; planes * 64];
    let mut nodes: Vec<((i32, i32), u32)> = Vec::new();
    for t in 0..tiles.len() as u32 {
      if !tiles.is_live(t) {
        continue;
      }
      for k in 0..planes {
        rows[k * 64..(k + 1) * 64].copy_from_slice(tiles.plane(t, k));
      }
      nodes.push((tiles.position(t), self.host.node_from_rows(&rows)));
    }
    let root = if nodes.is_empty() {
      Root { id: 0, level: a, x: 0, y: 0 }
    } else {
      // the square of tiles on the aligned lattice that holds them all
      let al = (self.config.align_log2 as usize).max(6) - 6;
      let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
      for &((x, y), _) in &nodes {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
      }
      let (ox, oy) = ((x0 >> al) << al, (y0 >> al) << al);
      let n = (x1 - ox + 1).max(y1 - oy + 1) as u32;
      let levels = n.next_power_of_two().trailing_zeros() as usize;
      let mut cur: rustc_hash::FxHashMap<(i32, i32), u32> = nodes.into_iter().map(|((x, y), id)| ((x - ox, y - oy), id)).collect();
      let mut l = 6;
      for _ in 0..levels {
        let z = if l == a { 0 } else { self.host.empty(l) };
        let mut next: rustc_hash::FxHashMap<(i32, i32), [u32; 4]> = Default::default();
        for (&(x, y), &id) in &cur {
          next.entry((x >> 1, y >> 1)).or_insert([z; 4])[((y & 1) * 2 + (x & 1)) as usize] = id;
        }
        l += 1;
        cur = next.into_iter().map(|(k, ch)| (k, self.host.intern(l, ch))).collect();
      }
      Root { id: cur[&(0, 0)], level: l, x: (ox as i64) << 6, y: (oy as i64) << 6 }
    };
    self.root = self.normalise(root);
    self.tiles_ahead = false;
    self.tiles_at = Some((self.root, self.generation));
  }

  /// One generation (the odd one of an alternating rule): on the tiles where the content is for
  /// them, else on a dense grid.
  fn one_generation(&mut self) -> (EngineKind, f64, Duration) {
    let t = Instant::now();
    if self.tiles.is_some() && (self.tiles_ahead || self.tiles_eligible()) {
      self.tiles_load();
      let g = self.generation;
      let tiles = self.tiles.as_mut().expect("a tile engine");
      tiles.step(1, g);
      let cu = tiles.len() as f64 * 4096.0;
      self.generation += 1;
      self.tiles_ahead = true;
      self.tiles_at = None;
      return (EngineKind::HostCells, cu, t.elapsed());
    }
    self.sync_host();
    let cu = self.cells_step(1);
    (EngineKind::HostCells, cu, t.elapsed())
  }

  /// `gens` generations: the recursion, the tiles (which have run `tiles_done` of them already)
  /// and, with a GPU, its active tiles, at once, and the state of the first to finish; or one of
  /// them.
  fn duel(&mut self, gens: u64, host: bool, tiles: bool, tiles_done: u64) -> EngineKind {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    debug_assert!(host || tiles);
    let t0 = Instant::now();
    let limit = self.config.host_memory_limit;
    let (root, generation, min_level) = (self.root, self.generation, self.min_level());
    let mut cap = self.host_step_cap;
    let all = cpu::leaf::threads();
    let few = self.census.3 <= 256;
    // the GPU joins a run long enough to pay for its upload and short enough for plain cells to
    // finish it (from 2^21 generations on, a dispatch's latency alone, a microsecond a generation,
    // loses to the memo), from the host's state (the tiles' lead does not move it). The recursion
    // runs alone for a millisecond first, unless the content is a wide one for plain cells (many
    // mostly distinct tiles, where the memo seldom finishes at once): many runs are over by then,
    // and the GPU costs them nothing.
    #[cfg(feature = "gpu")]
    let gpu_wanted = host && (64..=1 << 21).contains(&gens) && self.config.regime.is_none() && self.gpu.is_some();
    #[cfg(feature = "gpu")]
    if gpu_wanted && (!tiles || few) {
      let tl = Instant::now();
      let lead = host_lead(&mut self.host, root, gens, min_level, &mut cap, limit, self.config.threads.unwrap_or(1), Duration::from_millis(1));
      if std::env::var("GHL_GPU_TRACE").is_ok() {
        eprintln!("duel: host lead {:.3} ms, finished: {}", tl.elapsed().as_secs_f64() * 1e3, lead.is_some());
      }
      if let Some(r) = lead {
        self.host_step_cap = cap;
        self.generation += gens;
        self.root = r;
        self.tiles_ahead = false;
        self.tiles_at = None;
        if let Some(g) = self.gpu.as_mut() {
          g.invalidate();
        }
        return EngineKind::Host;
      }
    }
    let tp = Instant::now();
    #[cfg(feature = "gpu")]
    let gpu_side = gpu_wanted && {
      let (h, r) = (&self.host, self.root);
      match self.gpu.as_mut().map(|g| g.prepare_dense(h, r, gens)) {
        Some(Ok(ok)) => ok,
        Some(Err(e)) => {
          eprintln!("ghl: GPU engine disabled after an error: {e}");
          self.gpu_error = Some(e.to_string());
          self.gpu = None;
          false
        }
        None => false,
      }
    };
    #[cfg(not(feature = "gpu"))]
    let gpu_side = false;
    if std::env::var("GHL_GPU_TRACE").is_ok() {
      eprintln!("duel: GPU side prepared ({}) {:.3} ms", gpu_side, tp.elapsed().as_secs_f64() * 1e3);
    }
    let tr = Instant::now();
    // who finished first: 1 the recursion, 2 the plain cells, 3 the GPU
    let winner = AtomicUsize::new(0);
    let host_out = match (host, tiles, gpu_side) {
      (true, false, false) => {
        winner.store(1, SeqCst);
        host_run(&mut self.host, root, gens, min_level, &mut cap, limit, self.config.threads.unwrap_or(1), None, None)
      }
      (false, _, _) => {
        match (self.tiles.as_mut(), self.sparse.as_mut()) {
          (Some(tl), _) => {
            let done = tl.run(gens - tiles_done, generation + tiles_done, all, None);
            debug_assert_eq!(done, gens - tiles_done);
          }
          (None, Some(ev)) => {
            ev.run(gens - tiles_done, None);
          }
          (None, None) => unreachable!("no engine of plain cells"),
        }
        winner.store(2, SeqCst);
        None
      }
      (true, _, _) => {
        let cancel = Arc::new(AtomicBool::new(false));
        let tiles_busy = AtomicBool::new(false);
        let host_threads = self.config.threads.unwrap_or(1);
        let e = &mut self.host;
        let (mut tl, mut ev) = if tiles { (self.tiles.as_mut(), self.sparse.as_mut()) } else { (None, None) };
        #[cfg(feature = "gpu")]
        let mut gpu = if gpu_side { self.gpu.as_mut() } else { None };
        let gpu_error: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        e.set_cancel(Some(cancel.clone()));
        let out = std::thread::scope(|sc| {
          let (flag, busy, win, gerr) = (&cancel, &tiles_busy, &winner, &gpu_error);
          let finish = move |who: usize| {
            if win.compare_exchange(0, who, SeqCst, SeqCst).is_ok() {
              flag.store(true, SeqCst);
            }
          };
          let other = tiles.then(|| {
            sc.spawn(move || {
              let done = match (tl.as_mut(), ev.as_mut()) {
                // a core for the recursion, and one for the GPU's thread when it runs: a thread
                // that records and waits for the GPU's epochs loses whole epochs when it waits
                // for a core
                (Some(tl), _) => tiles_side(tl, gens - tiles_done, generation + tiles_done, limit, flag, busy, few, all.saturating_sub(1 + gpu_side as usize).max(1), t0),
                (None, Some(ev)) => sparse_side(ev, gens - tiles_done, limit, flag, few, t0),
                (None, None) => false,
              };
              if done {
                finish(2);
              }
            })
          });
          #[cfg(feature = "gpu")]
          let device = gpu.take().map(|g| {
            sc.spawn(move || match g.dense_side(gens, generation, flag) {
              Ok(true) => finish(3),
              Ok(false) => {}
              Err(err) => *gerr.lock().unwrap() = Some(err.to_string()),
            })
          });
          let out = host_run(e, root, gens, min_level, &mut cap, limit, host_threads, Some(busy), Some(flag));
          if out.is_some() {
            finish(1);
          }
          let tj = Instant::now();
          if std::env::var("GHL_GPU_TRACE").is_ok() {
            eprintln!("duel: recursion done ({}) after {:.3} ms", out.is_some(), tr.elapsed().as_secs_f64() * 1e3);
          }
          if let Some(h) = other {
            h.join().expect("the tiles' thread");
          }
          #[cfg(feature = "gpu")]
          if let Some(h) = device {
            h.join().expect("the GPU's thread");
          }
          if std::env::var("GHL_GPU_TRACE").is_ok() {
            eprintln!("duel: joined the other sides {:.3} ms", tj.elapsed().as_secs_f64() * 1e3);
          }
          let _ = gerr;
          out
        });
        e.set_cancel(None);
        if let Some(err) = gpu_error.into_inner().unwrap() {
          eprintln!("ghl: GPU engine disabled after an error: {err}");
          self.gpu_error = Some(err);
          #[cfg(feature = "gpu")]
          {
            self.gpu = None;
          }
        }
        out
      }
    };
    self.host_step_cap = cap;
    self.generation += gens;
    let who = winner.load(SeqCst);
    // what lost holds no state any more
    #[cfg(feature = "gpu")]
    if who != 3 {
      if let Some(g) = self.gpu.as_mut() {
        g.invalidate();
      }
    }
    match (who, host_out) {
      (1, Some(r)) => {
        self.root = r;
        self.tiles_ahead = false;
        self.tiles_at = None;
        EngineKind::Host
      }
      (3, _) => {
        // the GPU holds the state: the host takes it when it is read
        self.tiles_ahead = false;
        self.tiles_at = None;
        EngineKind::GpuSharedTile
      }
      _ => {
        self.tiles_ahead = true;
        self.tiles_at = None;
        EngineKind::HostCells
      }
    }
  }

  /// `gens` generations on the host's engines: a duel of the recursion and the tiles
  /// ([`Core::duel`]), or one of them. Returns what ran: engine, generations, cell-updates, time.
  fn race(&mut self, gens: u64, host: bool, tiles: bool) -> Vec<(EngineKind, u64, f64, Duration)> {
    let t = Instant::now();
    if host {
      self.sync_host();
    }
    let mut tiles_done = 0u64;
    if tiles {
      self.tiles_load();
      if let (true, true, Some(tl)) = (host, self.census.3 <= 4096, self.tiles.as_mut()) {
        // a small universe that goes quiet at once needs no second thread (four generations: in
        // the first two every tile counts as changed, the next two tell)
        let g = self.generation;
        tiles_done = tl.run(gens.min(4), g, 1, None);
        self.tiles_at = None;
        if tl.active() == 0 {
          tl.run(gens - tiles_done, g + tiles_done, 1, None);
          tiles_done = gens;
        }
      }
    }
    let kind = if tiles_done == gens {
      self.generation += gens;
      self.tiles_ahead = true;
      self.tiles_at = None;
      EngineKind::HostCells
    } else {
      self.duel(gens, host, tiles, tiles_done)
    };
    #[cfg(feature = "gpu")]
    if kind == EngineKind::GpuSharedTile {
      let cu = self.gpu.as_ref().map_or(0.0, |g| g.active_cells()) * gens as f64;
      self.sched.cycles.reset();
      self.trace = None;
      return vec![(kind, gens, cu, t.elapsed())];
    }
    let cells = if self.tiles_ahead { self.tiles.as_ref().map_or_else(|| self.sparse.as_ref().map_or(0.0, |e| e.area() as f64), |t| t.len() as f64 * 4096.0) } else { self.bbox_cells() };
    self.sched.cycles.reset();
    self.trace = None;
    if self.host.memory_bytes() > self.config.host_memory_limit {
      self.sync_host();
      self.reclaim();
    }
    vec![(kind, gens, cells * gens as f64, t.elapsed())]
  }

  /// A run of `generations` generations without a time budget.
  fn run_cpu(&mut self, generations: u64, hub: &Hub) -> StepReport {
    let t0 = Instant::now();
    self.bulk = true;
    let mut rep = StepReport::default();
    let note = |core: &mut Core, rep: &mut StepReport, gens: u64, out: (EngineKind, f64, Duration)| {
      core.account(out.0, gens, out.1, out.2);
      rep.add(out.0, gens, out.1, out.2);
      rep.epochs += 1;
    };
    let mut left = generations;
    let only = self.config.regime;
    // a few generations at a time (a UI stepping): no race, and tiles that hold the state keep it
    let small = generations < 64;
    if !(small && self.tiles_ahead) {
      self.sync_host();
      if self.root.level < self.min_level() {
        self.root = self.normalise(self.root);
      }
    }
    if left > 0 && self.needs_parity_step() {
      let out = self.one_generation();
      note(self, &mut rep, 1, out);
      left -= 1;
    }
    let body = if self.rule.alternates() { left & !1 } else { left };
    if body > 0 {
      let for_tiles = only != Some(Regime::HostRecursion) && (self.tiles_ahead || self.tiles_eligible());
      let (host, tiles) = if only == Some(Regime::PlainCells) && for_tiles {
        (false, true)
      } else if small {
        (!for_tiles, for_tiles)
      } else {
        (true, for_tiles)
      };
      for (kind, gens, cu, wall) in self.race(body, host, tiles) {
        note(self, &mut rep, gens, (kind, cu, wall));
      }
    }
    if left > body {
      let out = self.one_generation();
      note(self, &mut rep, 1, out);
    }
    // observers read the quadtree between steps
    if hub.observers.load(std::sync::atomic::Ordering::Relaxed) > 0 {
      self.sync_host();
    }
    rep.wall = t0.elapsed();
    rep.generation = self.generation;
    if let Some(e) = self.last_engine {
      self.publish_simple(hub, Regime::HostRecursion, generations, e, rep.cell_updates, rep.wall);
    }
    if !self.tiles_ahead {
      hub.serve(self);
    }
    rep
  }
}

struct WithBlock<'a> {
  p: &'a mut Policy,
  block: Option<cpu::Block>,
}

impl cpu::FloorPolicy for WithBlock<'_> {
  fn floor(&mut self, cx: i64, cy: i64, l: usize) -> usize {
    cpu::FloorPolicy::floor(self.p, cx, cy, l)
  }
  fn record(&mut self, cx: i64, cy: i64, l: usize, o: cpu::Outcome) {
    cpu::FloorPolicy::record(self.p, cx, cy, l, o)
  }
  fn record_node(&mut self, l: usize, id: u32, cx: i64, cy: i64, o: cpu::Outcome) {
    cpu::FloorPolicy::record_node(self.p, l, id, cx, cy, o)
  }
  fn block(&self) -> Option<&cpu::Block> {
    self.block.as_ref()
  }
}

/// The host quadtree to read from: the host's own, or a copy built from the GPU's state.
enum HostView<'a> {
  Borrowed(&'a Engine, Root),
  #[allow(dead_code)]
  Owned(Box<Engine>, Root),
}

impl HostView<'_> {
  fn engine(&self) -> &Engine {
    match self {
      HostView::Borrowed(e, _) => e,
      HostView::Owned(e, _) => e,
    }
  }
  fn root(&self) -> Root {
    match self {
      HostView::Borrowed(_, r) | HostView::Owned(_, r) => *r,
    }
  }
}

fn leaf_name(rule: &Rule) -> String {
  match kernel_class(rule) {
    KernelClass::LifeLike => "adder tree".into(),
    KernelClass::Circuit => format!("circuit ({} gates)", rule.network().map(|n| n.gates().len()).unwrap_or(0)),
    KernelClass::ByteLut => "table".into(),
    KernelClass::Tree => "rule tree".into(),
  }
}

/// Population and summed palette colours of the live cells in the square `[x, x + s)²`.
fn sum_rect(e: &Engine, r: Root, x: i64, y: i64, s: i64, palette: &[[u8; 3]], memo: &mut rustc_hash::FxHashMap<(usize, u32), (u64, [u64; 3])>) -> (u64, [u64; 3]) {
  fn node_sum(e: &Engine, l: usize, id: u32, palette: &[[u8; 3]], memo: &mut rustc_hash::FxHashMap<(usize, u32), (u64, [u64; 3])>) -> (u64, [u64; 3]) {
    if e.is_empty(l, id) {
      return (0, [0; 3]);
    }
    if let Some(&v) = memo.get(&(l, id)) {
      return v;
    }
    let v = if l == e.a {
      let (mut pop, mut sum) = (0u64, [0u64; 3]);
      e.for_each_tile_cell(id, 0, 0, &mut |_, _, st| {
        pop += 1;
        let c = palette.get(st as usize).copied().unwrap_or([255, 0, 255]);
        for i in 0..3 {
          sum[i] += c[i] as u64;
        }
      });
      (pop, sum)
    } else {
      let mut acc = (0u64, [0u64; 3]);
      for c in e.ch(l, id) {
        let (p, s) = node_sum(e, l - 1, c, palette, memo);
        acc.0 += p;
        for i in 0..3 {
          acc.1[i] += s[i];
        }
      }
      acc
    };
    memo.insert((l, id), v);
    v
  }
  // a whole node on the root's lattice: from the memo; otherwise cell by cell
  let lvl = s.trailing_zeros() as usize;
  let (dx, dy) = (x - r.x, y - r.y);
  if dx >= 0 && dy >= 0 && dx % s == 0 && dy % s == 0 && lvl >= e.a && lvl <= r.level && dx < (1i64 << r.level) && dy < (1i64 << r.level) {
    let (mut id, mut lv) = (r.id, r.level);
    let (mut px, mut py) = (dx as u64, dy as u64);
    while lv > lvl {
      let h = 1u64 << (lv - 1);
      let q = (px >= h) as usize | ((py >= h) as usize) << 1;
      id = e.ch(lv, id)[q];
      px &= h - 1;
      py &= h - 1;
      lv -= 1;
    }
    return node_sum(e, lvl, id, palette, memo);
  }
  let (w, h) = (s as usize, s as usize);
  if w * h > 1 << 24 {
    return (0, [0; 3]);
  }
  let mut cells = vec![0u8; w * h];
  e.read_rect(r.id, r.level, r.x, r.y, x, y, w, h, &mut cells);
  let (mut pop, mut sum) = (0u64, [0u64; 3]);
  for &st in &cells {
    if st != 0 {
      pop += 1;
      let c = palette.get(st as usize).copied().unwrap_or([255, 0, 255]);
      for i in 0..3 {
        sum[i] += c[i] as u64;
      }
    }
  }
  (pop, sum)
}

fn collect_nonempty(e: &Engine, id: u32, l: usize, x: i64, y: i64, lt: usize, out: &mut Vec<(i64, i64)>) {
  if e.is_empty(l, id) {
    return;
  }
  if l <= lt {
    out.push((x, y));
    return;
  }
  let h = 1i64 << (l - 1);
  let c = e.ch(l, id);
  collect_nonempty(e, c[0], l - 1, x, y, lt, out);
  collect_nonempty(e, c[1], l - 1, x + h, y, lt, out);
  collect_nonempty(e, c[2], l - 1, x, y + h, lt, out);
  collect_nonempty(e, c[3], l - 1, x + h, y + h, lt, out);
}

fn distinct_at(e: &Engine, id: u32, l: usize, lt: usize, seen: &mut FxHashSet<u32>, visited: &mut FxHashSet<(usize, u32)>) {
  if e.is_empty(l, id) || !visited.insert((l, id)) {
    return;
  }
  if l == lt {
    seen.insert(id);
    return;
  }
  for c in e.ch(l, id) {
    distinct_at(e, c, l - 1, lt, seen, visited);
  }
}
