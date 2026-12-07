//! The GPU engines (feature `gpu`): the plain and shared-tile kernels over dense grids
//! ([`brute`], Stage 1), the memo tables in VRAM ([`memo`]) with the hit-path sweep over ID grids
//! ([`sweep`], Stage 2) and the miss path ([`miss`], Stage 3), start-up calibration
//! ([`calibrate`]), and grids beyond one binding ([`shard`], Stage 5). Every kernel is WGSL
//! generated from the rule ([`kernels`]).

pub mod brute;
pub mod calibrate;
pub mod context;
pub mod frames;
pub mod kernels;
pub mod memo;
pub mod miss;
pub mod shard;
pub mod sweep;

use std::time::{Duration, Instant};

pub use context::{GpuContext, KernelCache};
use rustc_hash::FxHashMap;

use crate::{
  cpu::{Engine, PlaneGrid},
  inspect::{EngineUse, Hub, LevelCounters, MemoEntry, MemoStats, Slot, SlotState},
  io::Grid,
  query::{EngineKind, Memory, Rect},
  rule::Rule,
  sched::Regime,
  tile::{TileGeom, NONE},
  universe::{Config, Core, Root},
  Error, Result,
};

use brute::{DenseGrid, DenseKernels};
use memo::Memo;
use sweep::IdGrid;

/// Where the GPU holds the universe.
pub(crate) enum State {
  None,
  Dense(DenseGrid),
  /// a dense grid beyond one binding (Stage 5)
  Sharded(shard::ShardedGrid),
  Ids(IdGrid),
}

/// The GPU's part of a universe.
pub struct GpuCore {
  pub ctx: GpuContext,
  rule: Rule,
  a: u32,
  kernels: DenseKernels,
  pub(crate) state: State,
  /// the dense grid is a twin of the state the host holds at this generation ([`GpuCore::lend`])
  lent: Option<u64>,
  /// the buffers the grid's live blocks are gathered into, and the seconds a block cost on its
  /// way into the quadtree in the copies so far
  gather: Option<brute::Gather>,
  copy_per_block: f64,
  /// a copy of the grid's live blocks on its way to the host without anybody waiting for it
  /// ([`GpuCore::snap_start`]), and the blocks the next one makes room for
  snap: Option<Snap>,
  snap_cap: u64,
  /// generations a dense grid is given room for beyond the run it is made for: a run of strides
  /// goes on after each of them, and a grid with room for one stride only is made anew, larger,
  /// every other stride of content that spreads
  horizon: u64,
  memo: Option<Memo>,
  miss: Option<miss::MissPath>,
  /// generations per dense epoch, adapted to the epoch's time
  dense_gens: u64,
  /// the kernels' epochs, trials and bursts ([`crate::Tuning::gpu`])
  tuning: crate::tuning::Gpu,
  /// sweeps per memo burst
  burst: u32,
  overflows: u64,
  /// use the GPU's miss path (Stage 3); off: the host learns (Stage 2)
  pub gpu_miss: bool,
  epoch_target: Duration,
  last_active: f64,
  /// the last burst of the GPU's miss path, as a trace
  last_trace: Option<crate::inspect::StepTrace>,
  /// dense grids above this many words are sharded (default: one binding)
  grid_shard_words: Option<u64>,
  /// ID grids seen at epoch boundaries, by hash, for cycle detection (small grids only)
  cycle_grids: FxHashMap<u64, (u64, Vec<u32>)>,
  /// the memo tables' sizes, log2 of node and tile slots, for the next tables made
  table_log2: (u32, u32),
  /// entries the last burst inserted (nodes, tiles): tables grow before a burst like it fills them
  last_inserts: (u64, u64),
  /// times the tables were rebuilt larger
  table_growths: u64,
  /// windows per level and wave of the miss path: doubled after a wave overflows, kept across
  /// rebuilds of the miss path
  wave_cap: u32,
  /// the dense grid's variant (`DenseKernels::variants`): the best so far, its time per generation
  /// in the last epoch it ran, epochs since a trial of another and the epochs to wait before the
  /// next, trials made, and the share of tiles that changed in the last epoch of the active tile
  variant_best: usize,
  variant_per_gen: f64,
  since_trial: u32,
  trial_gap: u32,
  trials: u32,
  changed_share: f64,
  /// the box of live cells grew in the last epoch: the grid is made larger as soon as an epoch
  /// does not fit, rather than the epochs shorter
  expanding: bool,
}

/// The buffers a UI on the same device draws from, with their layouts.
#[derive(Clone, Debug)]
pub enum GpuView {
  /// a dense grid: groups of `planes` words per 32 cells, rows of `ww` groups, `h` rows, a ring of
  /// zero groups and rows; the first interior cell at `(x0, y0)`
  Cells { buffer: wgpu::Buffer, ww: u32, h: u32, planes: u32, x0: i64, y0: i64 },
  /// an ID grid of `nx * ny` tiles of side `2^lt` at `(x0, y0)` (phase A), the node table
  /// (eight words per entry) and the tile store (`tile_words` per tile, bit-planes)
  /// The node table may be split into shards of `2^shard_log2` entries (a slot's shard is its top bits).
  Ids { ids: wgpu::Buffer, nx: u32, ny: u32, lt: u32, x0: i64, y0: i64, nodes: Vec<wgpu::Buffer>, shard_log2: u32, tile_slots: wgpu::Buffer, tile_store: wgpu::Buffer, base_tile: u32, tile_words: u32 },
}

/// Free cells to leave around a universe of `bw × bh` cells in a dense grid: room for the rest of a
/// short run or for a few epochs of `gens` generations, within 256 MiB a buffer (and one
/// binding), and 64 cells at the least. A tile that nothing reaches is never dispatched, so room
/// costs memory and its clearing, not steps.
///
/// `least`: room to leave whatever the run (while memory allows). A run of strides goes on
/// after each of them, and a grid of spreading content that is made larger by a thousand cells
/// at a time is made larger every few strides, at the cost of its whole area each time (13 ms
/// for 7×10^8 cells): there the room is a share of the box's side.
fn dense_room(left: u64, gens: u64, bw: u64, bh: u64, planes: u64, max_binding: u64, least: u64) -> i64 {
  let budget = max_binding.min(256 << 20);
  // the last epoch of a run needs room for itself only
  let mut room = if left <= gens { left + 32 } else { left.clamp(256, (2 * gens).max(1024)) + gens }.max(least);
  while room > 64 && ((bw + 2 * room).div_ceil(32) + 2) * (bh + 2 * room + 2) * planes * 4 > budget {
    room = (room / 2).max(64);
  }
  room as i64
}

fn random_grid(w: usize, h: usize, states: u32, seed: u32) -> Grid {
  let mut g = Grid::new(w, h);
  let mut s = seed | 1;
  for c in g.cells.iter_mut() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *c = if s % 3 == 0 { 0 } else { (s >> 8) as u8 % states.max(1) as u8 };
  }
  g
}

impl GpuCore {
  /// Compile the rule's kernels and check them cell-exact against the host's brute force.
  pub fn new(ctx: GpuContext, rule: &Rule, config: &Config) -> Result<GpuCore> {
    let mut ctx = ctx;
    ctx.trusted = config.trusted_kernels;
    let kernels = DenseKernels::with_tuning(&ctx, rule, &config.tuning.gpu)?;
    let core = GpuCore {
      ctx,
      rule: rule.clone(),
      a: 3,
      kernels,
      state: State::None,
      lent: None,
      gather: None,
      copy_per_block: 10e-6,
      snap: None,
      snap_cap: 1024,
      horizon: 0,
      memo: None,
      miss: None,
      dense_gens: config.tuning.gpu.epoch_start.unwrap_or(1024).max(1),
      tuning: config.tuning.gpu,
      burst: config.tuning.gpu.memo_burst,
      overflows: 0,
      gpu_miss: config.gpu_miss_path,
      epoch_target: config.epoch_target,
      last_active: 0.0,
      cycle_grids: FxHashMap::default(),
      last_trace: None,
      grid_shard_words: config.gpu_grid_shard_words,
      table_log2: config.gpu_table_log2.unwrap_or((20, 18)),
      last_inserts: (0, 0),
      table_growths: 0,
      wave_cap: config.gpu_wave_capacity.unwrap_or(4096).max(1),
      variant_best: 0,
      variant_per_gen: f64::INFINITY,
      since_trial: 0,
      trial_gap: config.tuning.gpu.trial_gap.0,
      trials: 0,
      changed_share: 0.0,
      expanding: true,
    };
    core.self_test()?;
    // what the driver compiled is kept for the next run from here on (a run that ends without
    // dropping its universe would lose it otherwise)
    if let Err(e) = core.ctx.save_kernels() {
      eprintln!("ghl: the compiled kernels were not saved: {e}");
    }
    Ok(core)
  }

  /// The kernels of `rule` on a GPU of their own: [`GpuContext::new`] and [`GpuCore::new`]. Slow
  /// the first time a rule is seen (the driver compiles its network), so a front end runs this on
  /// a thread and gives the result to [`crate::Universe::attach_gpu`].
  pub fn compile(rule: &Rule, config: &Config) -> Result<GpuCore> {
    GpuCore::new(GpuContext::new()?, rule, config)
  }

  /// The plain and shared-tile kernels against `cpu::leaf` on a random grid, from both parities.
  fn self_test(&self) -> Result<()> {
    let g = random_grid(150, 70, self.rule.states(), 0x1234_5678);
    let k = &self.kernels;
    for (shared, gens, gen0) in [(false, 9u64, 0u64), (true, 2 * k.tile_shape.2 as u64 + 3, 1)] {
      let m = gens as usize + 2;
      let padded = g.padded(m, m, g.w + 2 * m, g.h + 2 * m);
      let mut dg = DenseGrid::new(&self.ctx, k, padded.w as u64, padded.h as u64, 0, 0, Some(&padded))?;
      dg.step(&self.ctx, k, gens, gen0, shared);
      let got = dg.download(&self.ctx);
      // (a lost device reads back zeros: that is no kernel's fault)
      self.ctx.check()?;
      let mut pg = PlaneGrid::from_cells(self.rule.planes() as usize, padded.w, padded.h, &padded.cells);
      let mut tmp = pg.clone();
      crate::cpu::Leaf::new(&self.rule).step(&mut pg, &mut tmp, gens as usize, gen0);
      let want = pg.to_cells(padded.w, padded.h);
      let got = got.crop(0, 0, padded.w, padded.h);
      if got.cells != want {
        let bad = got.cells.iter().zip(&want).filter(|(a, b)| a != b).count();
        return Err(Error::Gpu(format!("the {} kernel differs from the host on {bad} cells ({})", if shared { "active-tile" } else { "plain" }, k.name())));
      }
    }
    // the active-tile kernel where most tiles are left alone: a thin pattern, three epochs with
    // the flags read and the region laid out again between them, the last ending on the plain
    // kernel
    let kk = k.tile_shape.2 as u64;
    let (tw, th) = (k.tile_shape.0 as usize * 32, k.tile_shape.1 as usize);
    let mut g = Grid::new(2 * tw + 40, 3 * th + 9);
    let mut seed = 0x2545_F491u32;
    for c in g.cells.iter_mut() {
      seed ^= seed << 13;
      seed ^= seed >> 17;
      seed ^= seed << 5;
      *c = if seed % 23 == 0 { 1 + (seed >> 8) as u8 % (self.rule.states().max(2) - 1) as u8 } else { 0 };
    }
    let epochs = [3 * kk, 2 * kk, kk + 5];
    let total: u64 = epochs.iter().sum();
    let m = total as usize + 2;
    let padded = g.padded(m, m, g.w + 2 * m, g.h + 2 * m);
    let mut pg = PlaneGrid::from_cells(self.rule.planes() as usize, padded.w, padded.h, &padded.cells);
    let mut tmp = pg.clone();
    crate::cpu::Leaf::new(&self.rule).step(&mut pg, &mut tmp, total as usize, 0);
    let want = pg.to_cells(padded.w, padded.h);
    // over rectangles, over lists of the active tiles, and switching between the variants from
    // epoch to epoch (the light cone's plain kernel among them)
    let nvar = k.variants();
    let last = nvar - 1;
    let plans: Vec<(&str, u32, Vec<usize>)> = vec![
      ("rectangles", u32::MAX, vec![0, 0, 0]),
      ("lists", 1, vec![0, 0, 0]),
      ("variants, plain kernel in the middle", 1, vec![(1).min(last), last, 0]),
      ("variants, plain kernel around", 1, vec![last, 0, last]),
    ];
    for (way, list_from, plan) in plans {
      let mut dg = DenseGrid::new(&self.ctx, k, padded.w as u64, padded.h as u64, 0, 0, Some(&padded))?;
      dg.list_from = list_from;
      let mut gen0 = 0u64;
      for (gens, v) in epochs.iter().zip(plan) {
        dg.set_variant(v);
        dg.step(&self.ctx, k, *gens, gen0, true);
        dg.refresh(&self.ctx, k);
        gen0 += gens;
      }
      let got = dg.download(&self.ctx).crop(0, 0, padded.w, padded.h);
      self.ctx.check()?;
      if got.cells != want {
        let bad = got.cells.iter().zip(&want).filter(|(a, b)| a != b).count();
        return Err(Error::Gpu(format!("the dense grid over {way} differs from the host on {bad} cells of a thin pattern ({})", k.name())));
      }
    }
    Ok(())
  }

  pub fn calibrate(&self) -> Result<calibrate::Calibrated> {
    calibrate::calibrate(&self.ctx, &self.kernels, self.rule.states(), crate::sched::Rates::paper(self.kernels.src.class))
  }
  pub fn kernel_name(&self) -> String {
    self.kernels.name()
  }
  /// The universe-wide floor changed: the miss path is rebuilt for it at the next burst.
  pub fn set_floor(&mut self, f: usize) {
    if self.miss.as_ref().map(|m| m.floor != f).unwrap_or(false) {
      self.miss = None;
    }
  }
  /// The last burst of the miss path, wave by level, from the GPU's counters.
  pub fn last_trace(&self) -> Option<crate::inspect::StepTrace> {
    self.last_trace.clone()
  }
  pub fn set_base_tile(&mut self, a: u32) {
    self.a = a;
  }
  pub fn holds_state(&self) -> bool {
    !matches!(self.state, State::None) && self.lent.is_none()
  }
  /// Room in the dense grids made from here on for so many generations beyond the run asked for
  /// (see `horizon`).
  pub(crate) fn set_horizon(&mut self, generations: u64) {
    self.horizon = generations;
  }
  /// The dense grid has grown beyond what a run of strides keeps on the GPU ([`STRIDE_WORDS`]).
  pub(crate) fn outgrown(&self) -> bool {
    match &self.state {
      State::Dense(d) => self.horizon > 0 && d.ww as u64 * d.h as u64 * d.b as u64 > STRIDE_WORDS,
      _ => false,
    }
  }
  /// Whether the GPU holds the universe as one dense grid (what the winner of a duel leaves).
  pub fn holds_dense(&self) -> bool {
    matches!(self.state, State::Dense(_)) && self.lent.is_none()
  }
  /// The dense grid's live blocks of 64×64 cells, for the host to take, the grid staying as it
  /// is: from here on the host holds the state of `generation` (in whatever it makes of the
  /// blocks: plain cells' tiles, the quadtree by [`GpuCore::lend_root`]), and the grid is its
  /// twin, of which nobody reads, until [`GpuCore::take_back`] makes the GPU the holder again
  /// (nothing changed the state meanwhile) or anything drops it.
  ///
  /// With a `pause`, the blocks come down within it or not at all: they are gathered on the GPU
  /// and counted first, and more of them than plain cells take in the time left (two
  /// microseconds a block or so) are not read back.
  pub(crate) fn lend(&mut self, host: &Engine, generation: u64, pause: Option<Duration>) -> Lent {
    if self.lent.is_some() {
      return Lent::No;
    }
    let State::Dense(d) = &self.state else { return Lent::No };
    if !gathers(d, host) {
      return Lent::No;
    }
    let t0 = Instant::now();
    // a round trip to the GPU comes first whatever the content
    let most = pause.map_or(usize::MAX, |p| (p.saturating_sub(Duration::from_micros(400)).as_secs_f64() / 2e-6) as usize);
    if self.ctx.is_lost() {
      return Lent::No;
    }
    let w = self.ctx.watch();
    let got = dense_blocks(&self.ctx, &self.kernels, &mut self.gather, d, most);
    if w.end().is_err() {
      // a lost device (or wgpu's error) lends nothing: the GPU's next work says what happened
      return Lent::No;
    }
    match got {
      Ok(blocks) => {
        if std::env::var("GHL_GPU_TRACE").is_ok() {
          eprintln!("gpu: grid lent to the host: {} live blocks of 64x64 gathered in {:.3} ms", blocks.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
        self.lent = Some(generation);
        Lent::Yes(blocks)
      }
      Err(n) => Lent::TooLarge(n),
    }
  }
  /// The quadtree over the blocks of a grid that was lent, where its nodes are made by `until`
  /// (by what a block cost in the copies before, and then by the clock).
  pub(crate) fn lend_root(&mut self, host: &mut Engine, blocks: &Blocks, align: usize, until: Option<Instant>) -> Option<Root> {
    let t = Instant::now();
    if until.is_some_and(|u| t + Duration::from_secs_f64(blocks.len() as f64 * self.copy_per_block) > u) {
      return None;
    }
    let root = blocks_root(host, blocks, align, until);
    if root.is_none() {
      // slower than the copies before: the next one counts with that
      self.copy_per_block *= 2.0;
    } else if blocks.len() >= 16 {
      self.copy_per_block = 0.5 * (self.copy_per_block + t.elapsed().as_secs_f64() / blocks.len() as f64);
    }
    root
  }
  /// Whether the grid is the twin of the host's state of `generation`.
  pub(crate) fn lent_at(&self, generation: u64) -> bool {
    self.lent == Some(generation) && matches!(self.state, State::Dense(_))
  }
  pub(crate) fn is_lent(&self) -> bool {
    self.lent.is_some()
  }
  /// The GPU holds the state again, in the grid it lent.
  pub(crate) fn take_back(&mut self) {
    self.lent = None;
  }
  /// One epoch of the active tiles on the dense grid the GPU holds, with nobody racing it: the
  /// generations run, the cell-updates they stand for and the time.
  pub(crate) fn dense_epoch_alone(&mut self, left: u64, gen0: u64) -> Result<(u64, f64, Duration)> {
    self.ctx.check()?;
    let w = self.ctx.watch();
    let out = self.dense_advance(left, gen0, None).map(|r| {
      let (ran, b0, b1, wall) = r.expect("an epoch without a cancel");
      let area = b0.or(b1).map(|b| ((b.2 - b.0) * (b.3 - b.1)) as f64).unwrap_or(0.0);
      (ran, area * ran as f64, wall)
    });
    w.end().and(out)
  }
  /// The state of the dense grid the GPU holds, on its way to the host without anybody waiting
  /// for it: the live blocks of 64×64 cells are gathered and copied into a buffer that is mapped
  /// when the GPU is done ([`GpuCore::snap_poll`]), and the epochs submitted after it step the grid
  /// on meanwhile, the queue keeping them in order. `false` where the GPU holds no dense grid the
  /// host can take block by block.
  pub(crate) fn snap_start(&mut self) -> bool {
    self.snap = None;
    if self.lent.is_some() || self.ctx.is_lost() {
      return false;
    }
    let State::Dense(d) = &self.state else { return false };
    if !(self.a <= 6 && d.x0.rem_euclid(32) == 0) {
      return false;
    }
    let (cw, ch) = d.cells();
    let inner = d.live_box().map(|(x0, y0, x1, y1)| Rect::new(d.x0, d.y0, cw, ch).intersect(&Rect::from_corners(x0, y0, x1, y1)));
    let w = self.ctx.watch();
    let snap = match inner {
      Some(inner) if !inner.is_empty() => Snap::Gathering(d.gather_submit(&self.ctx, &self.kernels, &mut self.gather, &inner, self.snap_cap)),
      _ => Snap::Empty,
    };
    if w.end().is_err() {
      return false;
    }
    self.snap = Some(snap);
    true
  }
  /// What became of [`GpuCore::snap_start`], without a wait.
  pub(crate) fn snap_poll(&mut self) -> Snapped {
    let planes = self.rule.planes() as usize;
    let out = match &self.snap {
      None => Snapped::Failed,
      Some(Snap::Empty) => Snapped::Ready(Blocks { planes, pos: Vec::new(), words: Vec::new() }),
      Some(Snap::Gathering(p)) => match self.ctx.quietly(Some(Err(0)), || p.poll(&self.ctx)) {
        None => return Snapped::Waiting,
        Some(Ok((pos, words))) => Snapped::Ready(Blocks { planes, pos, words }),
        Some(Err(0)) => Snapped::Failed,
        Some(Err(n)) => {
          // more live blocks than the copy had room for: the next one has room for them
          self.snap_cap = n + n / 4;
          Snapped::Again
        }
      },
    };
    self.snap = None;
    out
  }
  /// A dense grid of the blocks of 64×64 cells given as rows (block `s` at `pos[s]` on the
  /// lattice of 64 cells, its rows at `rows[s * planes * 64..]`, 64 per plane, bit `x` of a row
  /// the cell at `x`), as the state of `generation`: the GPU holds it from here on. `false` where
  /// the grid would not fit what a run of strides keeps on the GPU.
  pub(crate) fn load_rows(&mut self, pos: &[(i32, i32)], rows: &[u64], generation: u64) -> Result<bool> {
    let mut bbox = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for &(bx, by) in pos {
      bbox = (bbox.0.min(bx as i64 * 64), bbox.1.min(by as i64 * 64), bbox.2.max(bx as i64 * 64 + 64), bbox.3.max(by as i64 * 64 + 64));
    }
    if pos.is_empty() {
      bbox = (0, 0, 64, 64);
    }
    let ok = self.feed_dense(bbox, 4096, generation, None, &mut |data, ww, planes, gx0| {
      for (s, &(bx, by)) in pos.iter().enumerate() {
        let (cx, cy) = (bx as i64 * 64, by as i64 * 64);
        let group = 1 + ((cx - gx0) / 32) as usize;
        for k in 0..planes {
          for (y, &v) in rows[(s * planes + k) * 64..(s * planes + k + 1) * 64].iter().enumerate() {
            if v != 0 {
              let at = (((cy - bbox.1) as usize + y) * ww + group) * planes + k;
              data[at] = v as u32;
              data[at + planes] = (v >> 32) as u32;
            }
          }
        }
      }
    })?;
    self.lent = None;
    Ok(ok)
  }

  /// The host's state is the truth again (an edit): forget the GPU's grid, keep the memo.
  pub fn invalidate(&mut self) {
    self.state = State::None;
    self.lent = None;
    self.cycle_grids.clear();
  }
  /// The host renumbered its nodes: the translation is stale (the GPU's tables stay valid).
  pub fn host_reclaimed(&mut self) {
    if let Some(m) = self.memo.as_mut() {
      m.forget_host();
    }
  }
  pub fn active_cells(&self) -> f64 {
    self.last_active
  }
  pub fn memory(&self) -> Memory {
    let mut m = Memory::default();
    match &self.state {
      State::Dense(d) => m.grids = d.bytes(),
      State::Sharded(s) => m.grids = s.bytes(),
      State::Ids(g) => m.grids = g.bytes(),
      State::None => {}
    }
    if let Some(memo) = &self.memo {
      let (t, s) = memo.bytes();
      m.tables = t;
      m.tile_store = s;
    }
    if let Some(mp) = &self.miss {
      m.atlas = mp.bytes();
    }
    m
  }
  pub fn entries(&self) -> u64 {
    self.memo.as_ref().map(|m| m.node_count).unwrap_or(0)
  }
  pub fn overflows(&self) -> u64 {
    self.overflows + self.miss.as_ref().map(|m| m.overflows).unwrap_or(0)
  }

  /// Epochs aim at the target time: the read-back at an epoch's end is paid once per epoch.
  fn adapt_epoch(&mut self, wall: Duration) {
    let kk = self.kernels.tile_shape.2 as u64;
    let target = self.epoch_target.as_secs_f64();
    let band = self.tuning.epoch_band;
    if wall.as_secs_f64() < target / band && self.dense_gens < self.tuning.epoch_max {
      self.dense_gens *= 2;
    } else if wall.as_secs_f64() > band * target && self.dense_gens > kk.max(1) {
      self.dense_gens /= 2;
    }
  }

  /// One epoch of the active tiles on the dense grid the GPU holds, at most `left` generations from
  /// generation `gen0`: the generations run, where cells may have been live before and after, and
  /// the time.
  ///
  /// The variant (`DenseKernels::variants`) is the one that stepped fastest per generation. Now and
  /// then an epoch of at least 64 generations tries another in turn, which takes over if it was
  /// at least 10 % faster; the epochs between two trials double while the best stays the best.
  /// Which is fastest depends on the content: the period with which its activity repeats (the
  /// active tile's generations per dispatch), and how much of it is active at once. The plain
  /// kernel is tried only where nine tiles in ten changed in the last epoch of the active tile: on
  /// anything sparser it steps far more than the active tiles do, and its trial alone would cost
  /// more than any choice saves.
  ///
  /// With `cancel`, the epoch is waited for by polling, and `Ok(None)` comes back as soon as the
  /// flag is set: the grid then holds no state any more (an epoch may still run on the GPU).
  #[allow(clippy::type_complexity)]
  fn dense_advance(&mut self, left: u64, gen0: u64, cancel: Option<&std::sync::atomic::AtomicBool>) -> Result<Option<(u64, Option<(i64, i64, i64, i64)>, Option<(i64, i64, i64, i64)>, Duration)>> {
    let nvar = self.kernels.variants();
    let plain = nvar - 1;
    let dense = self.changed_share >= self.tuning.plain_share;
    let mut others: Vec<usize> = (0..nvar).filter(|&v| v != self.variant_best && (v != plain || dense)).collect();
    if dense {
      // the plain kernel first where it can win
      others.sort_by_key(|&v| v != plain);
    }
    let trial = self.tuning.variant_trials && !others.is_empty() && self.dense_gens >= self.tuning.trial_min_generations && left >= 2 * self.dense_gens && self.since_trial >= self.trial_gap;
    let variant = if trial { others[self.trials as usize % others.len()] } else { self.variant_best };
    let kk = self.kernels.k_of(variant);
    let mut gens = self.dense_gens.min(left).max(1);
    let State::Dense(d) = &mut self.state else { unreachable!("a dense grid") };
    // a tail shorter than half an epoch joins this one where the grid has room for it: an epoch
    // costs a read-back at its end, a larger grid an allocation
    if left - gens < gens / 2 && (left as i64) < d.margin() {
      gens = left;
    }
    // the first epoch of a variant pays for a dispatch over every tile of its rectangle: the
    // epoch after a trial does not measure the best variant's pace
    let switched = d.variant() != variant;
    d.set_variant(variant);
    // whole dispatches of the active-tile kernel; what is left of a run below one dispatch goes to
    // the plain kernel over the light cone, within the run's last epoch
    if gens >= kk && gens < left {
      gens -= gens % kk;
    }
    // cells move a cell per generation at most, and the step dispatches the tiles they can have
    // reached: the grid has to hold them. An epoch is never longer than the room there is. Content
    // that spreads gets a larger grid as soon as an epoch does not fit; content that stays where it
    // is only when it comes within 512 cells of the edge: a larger grid is an allocation (about
    // 6 ms for 10^8 cells of five planes), a shorter epoch a read-back.
    let grow_at = if self.expanding { gens } else { gens.min(self.tuning.grow_at) };
    if d.margin() <= grow_at as i64 {
      let side = |a: i64, b: i64| (b - a).max(1) as u64;
      let (bw, bh) = d.live_box().map(|b| (side(b.0, b.2), side(b.1, b.3))).unwrap_or((64, 64));
      let least = if self.horizon > 0 { bw.max(bh) / 4 } else { 0 };
      let room = dense_room(left.max(self.horizon), gens, bw, bh, d.b as u64, self.ctx.max_binding(), least);
      let t = Instant::now();
      let nd = d.grown(&self.ctx, &self.kernels, room)?;
      *d = nd;
      if std::env::var("GHL_GPU_TRACE").is_ok() {
        self.ctx.wait();
        eprintln!("gpu: grown to {:?} cells, room {room}: {:.3} ms", d.cells(), t.elapsed().as_secs_f64() * 1e3);
      }
    }
    if d.margin() <= gens as i64 {
      gens = (d.margin() - 1).max(1) as u64;
      if gens >= kk {
        gens -= gens % kk;
      }
    }
    let bbox0 = d.live_box();
    let t = Instant::now();
    d.step(&self.ctx, &self.kernels, gens, gen0, true);
    if let Some(c) = cancel {
      // a duel's side: the run may be over elsewhere before this epoch is
      let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
      let flag = done.clone();
      self.ctx.queue.on_submitted_work_done(move || flag.store(true, std::sync::atomic::Ordering::Release));
      loop {
        let _ = self.ctx.device.poll(wgpu::PollType::Poll);
        if done.load(std::sync::atomic::Ordering::Acquire) {
          break;
        }
        if c.load(std::sync::atomic::Ordering::Relaxed) {
          self.state = State::None;
          return Ok(None);
        }
        std::thread::yield_now();
      }
    }
    let t1 = Instant::now();
    d.refresh(&self.ctx, &self.kernels);
    if std::env::var("GHL_GPU_TRACE").is_ok() {
      eprintln!("gpu: {gens} generations, last region {:?} of {}x{} tiles: record {:.3} ms, wait and flags {:.3} ms; {:?}", d.region(), d.ntx, d.nty, (t1 - t).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3, d.activity);
    }
    let out = (bbox0, d.live_box(), t.elapsed());
    let (d_tiles, changed) = (d.activity.tiles, d.activity.changed);
    self.expanding = match (out.0, out.1) {
      (Some(a), Some(b)) => b.0 < a.0 || b.1 < a.1 || b.2 > a.2 || b.3 > a.3,
      _ => false,
    };
    if std::env::var("GHL_GPU_TRACE").is_ok() {
      eprintln!("gpu: variant {} ({}){}: {:.3} us a generation", variant, self.kernels.variant_name(variant), if trial { ", a trial" } else { "" }, out.2.as_secs_f64() * 1e6 / gens as f64);
    }
    self.last_active = out.1.map(|b| ((b.2 - b.0) * (b.3 - b.1)) as f64).unwrap_or(0.0);
    let per = out.2.as_secs_f64() / gens as f64;
    if variant < plain {
      self.changed_share = d_tiles.map_or(0.0, |(a, b, c, e)| changed as f64 / (((c - a) * (e - b)) as f64).max(1.0));
    }
    if trial {
      if per < self.tuning.trial_win * self.variant_per_gen {
        self.variant_best = variant;
        self.variant_per_gen = per;
        self.trial_gap = self.tuning.trial_gap.0;
      } else {
        self.trial_gap = (self.trial_gap * 2).min(self.tuning.trial_gap.1);
      }
      self.since_trial = 0;
      self.trials += 1;
    } else {
      if !switched || !self.variant_per_gen.is_finite() {
        self.variant_per_gen = per;
      }
      self.since_trial += 1;
    }
    self.adapt_epoch(out.2);
    Ok(Some((gens, out.0, out.1, out.2)))
  }

  /// The host's root as a dense grid for a run of `gens` generations on the active tiles: `false`
  /// where it would not fit one binding (the GPU then sits the run out, holding nothing).
  ///
  /// With `until`, also where the grid would not be made by then (a few nanoseconds a word of the
  /// box: a grid is cleared whatever it holds).
  pub(crate) fn prepare_dense(&mut self, host: &Engine, root: Root, gens: u64, until: Option<Instant>) -> Result<bool> {
    self.ctx.check()?;
    let w = self.ctx.watch();
    let out = self.prepare_dense_in(host, root, gens, until);
    w.end().and(out)
  }

  fn prepare_dense_in(&mut self, host: &Engine, root: Root, gens: u64, until: Option<Instant>) -> Result<bool> {
    // a universe beyond one binding is not taken (its upload alone would cost more than the host's
    // run)
    let Some((x0, y0, x1, y1)) = host.bbox(root.id, root.level, root.x, root.y) else { return Ok(false) };
    let words = (((x1 - x0) as u64 + 128).div_ceil(32) + 2) * ((y1 - y0) as u64 + 130) * self.rule.planes() as u64;
    if words * 4 > self.ctx.max_binding().min(256 << 20) {
      return Ok(false);
    }
    if until.is_some_and(|t| Instant::now() + Duration::from_secs_f64(words as f64 * 4e-9) > t) || (self.horizon > 0 && words > STRIDE_WORDS) {
      return Ok(false);
    }
    // the first epochs are not long: an epoch's light cone grows with it, and trials of the
    // variants need a few (the GPU's thread sees a cancel while it waits for an epoch)
    let kk = self.kernels.tile_shape.2 as u64;
    self.dense_gens = self.tuning.epoch_start.unwrap_or(32 * kk).max(1);
    (self.variant_best, self.variant_per_gen, self.since_trial, self.trial_gap, self.trials, self.changed_share, self.expanding) = (0, f64::INFINITY, 0, self.tuning.trial_gap.0, 0, 0.0, true);
    self.upload_dense(host, root, gens, self.dense_gens.min(gens).max(1))?;
    if matches!(self.state, State::Dense(_)) {
      return Ok(true);
    }
    self.state = State::None;
    Ok(false)
  }

  /// A dense grid for a run of `gens` generations from rows the caller writes, without the
  /// quadtree's part: what plain cells hold goes to the GPU as they hold it. `bbox` is the box of
  /// the live cells; `fill(data, ww, planes, gx0)` sets the words of its rows `bbox.1..bbox.3`,
  /// row after row of `ww` groups of `planes` words, the cell at `x` in group `1 + (x - gx0) / 32`
  /// at bit `(x - gx0) % 32` (`gx0` a multiple of 32, 64 cells or more left of the box). The grid
  /// is then the twin of the state of `generation`, as a grid that was lent is
  /// ([`GpuCore::lend`]): a duel takes it from there. `false` where the grid would not fit one
  /// binding, or its words would not be written by `until`.
  pub(crate) fn feed_dense(&mut self, bbox: (i64, i64, i64, i64), gens: u64, generation: u64, until: Option<Instant>, fill: &mut dyn FnMut(&mut [u32], usize, usize, i64)) -> Result<bool> {
    self.ctx.check()?;
    let w = self.ctx.watch();
    let out = self.feed_dense_in(bbox, gens, generation, until, fill);
    w.end().and(out)
  }

  fn feed_dense_in(&mut self, bbox: (i64, i64, i64, i64), gens: u64, generation: u64, until: Option<Instant>, fill: &mut dyn FnMut(&mut [u32], usize, usize, i64)) -> Result<bool> {
    let (x0, y0, x1, y1) = bbox;
    let planes = self.rule.planes() as usize;
    let (bw, bh) = ((x1 - x0) as u64, (y1 - y0) as u64);
    let least = ((bw + 128).div_ceil(32) + 2) * (bh + 130) * planes as u64;
    if least * 4 > self.ctx.max_binding().min(256 << 20) {
      return Ok(false);
    }
    // a few nanoseconds a word: the rows made, written and cleared around
    if until.is_some_and(|t| Instant::now() + Duration::from_secs_f64(least as f64 * 4e-9) > t) || (self.horizon > 0 && least > STRIDE_WORDS) {
      return Ok(false);
    }
    let kk = self.kernels.tile_shape.2 as u64;
    self.dense_gens = self.tuning.epoch_start.unwrap_or(32 * kk).max(1);
    (self.variant_best, self.variant_per_gen, self.since_trial, self.trial_gap, self.trials, self.changed_share, self.expanding) = (0, f64::INFINITY, 0, self.tuning.trial_gap.0, 0, 0.0, true);
    let room = dense_room(gens.max(self.horizon), self.dense_gens.min(gens).max(1), bw, bh, planes as u64, self.ctx.max_binding(), 0);
    let (gx0, gy0) = ((x0 - room).div_euclid(32) * 32, y0 - room);
    let (w, h) = ((x1 + room - gx0) as u64, (y1 + room - gy0) as u64);
    let mut d = DenseGrid::new(&self.ctx, &self.kernels, w, h, gx0, gy0, None)?;
    let ww = d.ww as usize;
    let mut data = vec![0u32; bh as usize * ww * planes];
    fill(&mut data, ww, planes, gx0);
    d.write_rows(&self.ctx, (y0 - gy0) as u32 + 1, &data, Some((x0, y0, x1, y1)));
    self.last_active = (bw * bh) as f64;
    self.state = State::Dense(d);
    self.lent = Some(generation);
    Ok(true)
  }

  /// `gens` generations from generation `gen0` on the active tiles of the grid that
  /// [`GpuCore::prepare_dense`] made, epoch by epoch, until they are done (`true`) or `cancel` is
  /// set: between two epochs, where the grid keeps the state of the generations in `ran`, or
  /// within one, where it holds none any more.
  pub(crate) fn dense_side(&mut self, gens: u64, gen0: u64, cancel: &std::sync::atomic::AtomicBool, ran: &std::sync::atomic::AtomicU64) -> Result<bool> {
    // (on the duel's thread: its errors are watched there)
    self.ctx.check()?;
    let w = self.ctx.watch();
    let out = self.dense_side_in(gens, gen0, cancel, ran);
    w.end().and(out)
  }

  fn dense_side_in(&mut self, gens: u64, gen0: u64, cancel: &std::sync::atomic::AtomicBool, ran: &std::sync::atomic::AtomicU64) -> Result<bool> {
    let mut done = 0u64;
    while done < gens {
      if cancel.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(false);
      }
      match self.dense_advance(gens - done, gen0 + done, Some(cancel))? {
        Some((r, _, _, _)) => {
          done += r;
          ran.store(done, std::sync::atomic::Ordering::SeqCst);
        }
        None => return Ok(false),
      }
    }
    Ok(true)
  }

  // ---- conversions --------------------------------------------------------------------------------

  /// The dense grid of the host's root, with room for `gens` generations of a run of `left`. The
  /// grid is made empty on the GPU and only the rows of the bounding box are uploaded, written
  /// from the host's base tiles as the bit-planes they are; a grid beyond one binding goes in
  /// shards, from cells.
  fn upload_dense(&mut self, host: &Engine, root: Root, left: u64, gens: u64) -> Result<()> {
    self.lent = None;
    let trace = std::env::var("GHL_GPU_TRACE").is_ok();
    let t0 = Instant::now();
    let (x0, y0, x1, y1) = host.bbox(root.id, root.level, root.x, root.y).unwrap_or((root.x, root.y, root.x + 1, root.y + 1));
    if trace {
      eprintln!("gpu: upload: bounding box {:.3} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
    let planes = self.rule.planes() as usize;
    let (bw, bh) = ((x1 - x0) as u64, (y1 - y0) as u64);
    let least = ((bw + 128).div_ceil(32) + 2) * (bh + 130) * planes as u64;
    let shard_words = self.grid_shard_words.unwrap_or((self.ctx.max_binding() / 4) & !1023).max(least.div_ceil(4));
    if least > shard_words {
      // beyond one binding: the grid in shards, one kernel spanning them
      let margin = 64i64;
      let (gx0, gy0) = (x0 - margin, y0 - margin);
      let (w, h) = (((x1 + margin - gx0) as usize).div_ceil(32) * 32, (y1 + margin - gy0) as usize);
      let mut g = Grid::new(w, h);
      host.read_rect(root.id, root.level, root.x, root.y, gx0, gy0, w, h, &mut g.cells);
      let s = shard::ShardedGrid::new(&self.ctx, &self.kernels.src, self.kernels.extra.as_ref(), w as u64, h as u64, gx0, gy0, Some(&g), shard_words)?;
      self.last_active = s.last.bbox.map(|b| ((b.2 - b.0) * (b.3 - b.1)) as f64).unwrap_or(0.0);
      self.state = State::Sharded(s);
      return Ok(());
    }
    let room = dense_room(left.max(self.horizon), gens, bw, bh, planes as u64, self.ctx.max_binding(), 0);
    // the box's left edge on a group boundary
    // the grid's first group on a multiple of 32 cells: a base tile of up to 32 cells, which lies
    // on a multiple of its side, then never straddles two groups
    let (gx0, gy0) = ((x0 - room).div_euclid(32) * 32, y0 - room);
    let (w, h) = ((x1 + room - gx0) as u64, (y1 + room - gy0) as u64);
    let t1 = Instant::now();
    let mut d = DenseGrid::new(&self.ctx, &self.kernels, w, h, gx0, gy0, None)?;
    if trace {
      eprintln!("gpu: upload: grid of {w}x{h} cells {:.3} ms", t1.elapsed().as_secs_f64() * 1e3);
    }
    let t2 = Instant::now();
    let geom = host.geom;
    let (side, wpp) = (geom.side, geom.wpp);
    if side <= 32 {
      // the tiles as the store holds them, and where each goes: the GPU puts their rows into the
      // grid (a host loop over 10^5 tiles writing rows 10^4 bytes apart is bound by the misses of
      // the address translation, not by the bytes)
      let (mut words, mut pos) = (Vec::new(), Vec::new());
      let mut aligned = true;
      host.for_each_tile(root.id, root.level, root.x, root.y, &mut |tx, ty, id| {
        let cx = (tx - gx0) as u64;
        aligned &= cx % side as u64 == 0;
        words.extend_from_slice(host.tile_words(id));
        pos.extend_from_slice(&[(1 + cx / 32) as u32, (cx % 32) as u32, (ty - gy0 + 1) as u32]);
      });
      if aligned {
        if trace {
          eprintln!("gpu: upload: {} tiles packed {:.3} ms", pos.len() / 3, t2.elapsed().as_secs_f64() * 1e3);
        }
        let t3 = Instant::now();
        d.scatter_tiles(&self.ctx, &self.kernels, side as u32, wpp as u32, &words, &pos, Some((x0, y0, x1, y1)));
        if trace {
          self.ctx.wait();
          eprintln!("gpu: upload: scatter {:.3} ms", t3.elapsed().as_secs_f64() * 1e3);
        }
        self.last_active = (bw * bh) as f64;
        self.state = State::Dense(d);
        return Ok(());
      }
    }
    let ww = d.ww as usize;
    let mut data = vec![0u32; bh as usize * ww * planes];
    let geom = host.geom;
    if trace {
      let (t, mut n) = (Instant::now(), 0u64);
      host.for_each_tile(root.id, root.level, root.x, root.y, &mut |_, _, _| n += 1);
      eprintln!("gpu: upload: walking {n} tiles {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    let (side, wpp) = (geom.side, geom.wpp);
    let rows_per_word = (32 / side).max(1);
    let mask = if side >= 32 { u32::MAX } else { (1u32 << side) - 1 };
    host.for_each_tile(root.id, root.level, root.x, root.y, &mut |tx, ty, id| {
      let words = host.tile_words(id);
      let cx = (tx - gx0) as usize;
      let (group, shift) = (1 + cx / 32, cx % 32);
      let row0 = (ty - y0) as usize * ww;
      if side <= 32 && shift % side == 0 {
        // a row of the tile is `side` bits of a word, and lands in one group
        for k in 0..planes {
          for (i, &w) in words[k * wpp..(k + 1) * wpp].iter().enumerate() {
            if w == 0 {
              continue;
            }
            for j in 0..rows_per_word {
              let yy = i * rows_per_word + j;
              if yy >= side {
                break;
              }
              let r = (w >> (j * side % 32)) & mask;
              if r != 0 {
                data[((row0 + yy * ww) + group) * planes + k] |= r << shift;
              }
            }
          }
        }
        return;
      }
      for k in 0..planes {
        for yy in 0..side {
          let row = geom.row(words, k, yy);
          if row == 0 {
            continue;
          }
          // a live cell lies inside the bounding box: so does its row
          let at = ((row0 + yy * ww) + group) * planes + k;
          let v = (row as u128) << shift;
          data[at] |= v as u32;
          if (v >> 32) as u32 != 0 {
            data[at + planes] |= (v >> 32) as u32;
          }
          if (v >> 64) as u32 != 0 {
            data[at + 2 * planes] |= (v >> 64) as u32;
          }
        }
      }
    });
    if trace {
      eprintln!("gpu: upload: tiles into rows {:.3} ms", t2.elapsed().as_secs_f64() * 1e3);
    }
    let t3 = Instant::now();
    d.write_rows(&self.ctx, (y0 - gy0) as u32 + 1, &data, Some((x0, y0, x1, y1)));
    if trace {
      self.ctx.wait();
      eprintln!("gpu: upload: write {:.3} ms", t3.elapsed().as_secs_f64() * 1e3);
    }
    self.last_active = (bw * bh) as f64;
    self.state = State::Dense(d);
    Ok(())
  }

  /// The GPU's state into the host's quadtree; the GPU holds nothing afterwards. `Err` where the
  /// device is lost (or wgpu raised an error): the GPU keeps what it held, and the host's quadtree
  /// holds what it did (the nodes made of what came back are of no harm until the next reclaim).
  pub fn download(&mut self, host: &mut Engine, align: usize) -> Result<Root> {
    self.ctx.check()?;
    let w = self.ctx.watch();
    let state = std::mem::replace(&mut self.state, State::None);
    let root = match &state {
      State::None => Root { id: host.empty(align + 2), level: align + 2, x: 0, y: 0 },
      State::Dense(d) => dense_to_host(&self.ctx, &self.kernels, &mut self.gather, d, host, align),
      State::Sharded(s) => sharded_to_host(&self.ctx, s, host, align),
      State::Ids(g) => {
        let memo = self.memo.as_mut().expect("an ID grid has tables");
        let gpu = g.read_a(&self.ctx);
        let ids = memo.download(&self.ctx, host, g.lt as usize, &gpu);
        let (id, level) = sweep::build_from_ids(host, &ids, g.nx as usize, g.ny as usize, g.lt as usize);
        Root { id, level, x: g.x0, y: g.y0 }
      }
    };
    match w.end() {
      Ok(()) => Ok(root),
      Err(e) => {
        self.state = state;
        Err(e)
      }
    }
  }

  /// A copy of the GPU's state in a fresh host engine `e`; `Err` where the device is lost (or
  /// wgpu raised an error).
  pub fn download_copy(&self, e: &mut Engine, align: usize) -> Result<Root> {
    self.ctx.watched(|| {
      Ok(match &self.state {
        State::None => Root { id: e.empty(align + 2), level: align + 2, x: 0, y: 0 },
        State::Dense(d) => dense_to_host(&self.ctx, &self.kernels, &mut None, d, e, align),
        State::Sharded(s) => sharded_to_host(&self.ctx, s, e, align),
        State::Ids(g) => {
          let memo = self.memo.as_ref().expect("an ID grid has tables");
          let gpu = g.read_a(&self.ctx);
          let ids = fresh_download(&self.ctx, memo, e, g.lt as usize, &gpu);
          let (id, level) = sweep::build_from_ids(e, &ids, g.nx as usize, g.ny as usize, g.lt as usize);
          Root { id, level, x: g.x0, y: g.y0 }
        }
      })
    })
  }

  // ---- queries while the GPU holds the state ------------------------------------------------------
  //
  // On a lost device (or after wgpu's error) a query answers nothing: zero, `None`, cells left as
  // they were. A universe asks again once it went on on the host.

  pub fn population(&self) -> u64 {
    self.ctx.quietly(0, || self.population_in())
  }

  fn population_in(&self) -> u64 {
    match &self.state {
      State::Dense(d) => d.census(&self.ctx, &self.kernels).population,
      State::Sharded(s) => s.last.population,
      State::Ids(g) => {
        let memo = self.memo.as_ref().unwrap();
        let ids = g.read_a(&self.ctx);
        let mut count: FxHashMap<u32, u64> = FxHashMap::default();
        for &i in &ids {
          if i != g.empty {
            *count.entry(i).or_default() += 1;
          }
        }
        let keys: Vec<u32> = count.keys().copied().collect();
        let pops = node_pops(&self.ctx, memo, g.lt as usize, &keys);
        keys.iter().zip(pops).map(|(k, p)| count[k] * p).sum()
      }
      State::None => 0,
    }
  }

  pub fn bounding_box(&self) -> Option<Rect> {
    self.ctx.quietly(None, || match &self.state {
      State::Dense(d) => d.census(&self.ctx, &self.kernels).bbox.map(|(a, b, c, e)| Rect::from_corners(a, b, c, e)),
      State::Sharded(s) => s.last.bbox.map(|(a, b, c, e)| Rect::from_corners(a, b, c, e)),
      State::Ids(_) => {
        let mut e = Engine::new(&self.rule, self.a as usize, 1);
        let r = self.download_copy(&mut e, 10).ok()?;
        e.bbox(r.id, r.level, r.x, r.y).map(|(a, b, c, d)| Rect::from_corners(a, b, c, d))
      }
      State::None => None,
    })
  }

  pub fn read_region(&self, rect: Rect, out: &mut [u8]) {
    self.ctx.quietly((), || match &self.state {
      State::Dense(d) => d.read_rect(&self.ctx, rect, out),
      State::Sharded(_) | State::Ids(_) => {
        let mut e = Engine::new(&self.rule, self.a as usize, 1);
        if let Ok(r) = self.download_copy(&mut e, 10) {
          e.read_rect(r.id, r.level, r.x, r.y, rect.x, rect.y, rect.w as usize, rect.h as usize, out);
        }
      }
      State::None => {}
    })
  }

  /// IDs at the sweep level, read from VRAM (`None` for other levels or a dense state).
  pub fn ids(&self, rect: Rect, level: u32) -> Option<Vec<u32>> {
    self.ctx.quietly(None, || self.ids_in(rect, level))
  }

  fn ids_in(&self, rect: Rect, level: u32) -> Option<Vec<u32>> {
    let State::Ids(g) = &self.state else { return None };
    if level != g.lt {
      return None;
    }
    let all = g.read_a(&self.ctx);
    let (tx0, ty0, nx, ny) = rect.tiles(level);
    let s = 1i64 << level;
    let mut out = vec![NONE; nx * ny];
    for j in 0..ny {
      for i in 0..nx {
        let (gx, gy) = (((tx0 + i as i64) * s - g.x0) / s, ((ty0 + j as i64) * s - g.y0) / s);
        if gx >= 0 && gy >= 0 && gx < g.nx as i64 && gy < g.ny as i64 {
          out[j * nx + i] = all[(gy * g.nx as i64 + gx) as usize];
        }
      }
    }
    Some(out)
  }

  /// A tile of the GPU's tables: the cells of a base tile (a slot of the tile store) or the four
  /// children of a node (a slot of the node table). `None` while the GPU holds no ID grid.
  pub fn tile(&self, level: u32, id: u32) -> Option<Option<crate::inspect::Tile>> {
    self.ctx.quietly(None, || self.tile_in(level, id))
  }

  fn tile_in(&self, level: u32, id: u32) -> Option<Option<crate::inspect::Tile>> {
    let State::Ids(_) = &self.state else { return None };
    let memo = self.memo.as_ref()?;
    if level as usize == memo.a {
      if id as u64 >= 1u64 << memo.tile_log2 {
        return Some(None);
      }
      let slot = self.ctx.read_u32(&memo.tile_slots, id as u64 * memo::TILE_SLOT, memo::TILE_SLOT);
      if slot[0] & memo::COMMITTED == 0 {
        return Some(None);
      }
      let words = self.ctx.read_u32(&memo.store, id as u64 * memo.w as u64, memo.w as u64);
      let geom = TileGeom::new(memo.a as u32, self.rule.planes());
      return Some(Some(crate::inspect::Tile::Cells { side: geom.side as u32, cells: geom.unpack(&words) }));
    }
    if id as u64 >= 1u64 << memo.node_log2 {
      return Some(None);
    }
    let e = memo.read_slots(&self.ctx, id as u64, 1);
    if e[5] & memo::COMMITTED == 0 || e[6] & 0xFF != level {
      return Some(None);
    }
    Some(Some(crate::inspect::Tile::Node { level, children: [e[0], e[1], e[2], e[3]], population: e[7] as u64 }))
  }

  /// The outcome of the windows of the sweep that would run now, from the GPU's tables.
  pub fn outcomes(&self, rect: Rect) -> Option<Vec<crate::inspect::Outcome>> {
    self.ctx.quietly(None, || self.outcomes_in(rect))
  }

  fn outcomes_in(&self, rect: Rect) -> Option<Vec<crate::inspect::Outcome>> {
    let State::Ids(g) = &self.state else { return None };
    let memo = self.memo.as_ref()?;
    let all = g.read_a(&self.ctx);
    let (tx0, ty0, nx, ny) = rect.tiles(g.lt);
    let s = 1i64 << g.lt;
    let at = |gx: i64, gy: i64| if gx >= 0 && gy >= 0 && gx < g.nx as i64 && gy < g.ny as i64 { all[(gy * g.nx as i64 + gx) as usize] } else { g.empty };
    let mut keys = Vec::new();
    for j in 0..ny {
      for i in 0..nx {
        let (gx, gy) = (((tx0 + i as i64) * s - g.x0) / s, ((ty0 + j as i64) * s - g.y0) / s);
        keys.push([at(gx - 1, gy - 1), at(gx, gy - 1), at(gx - 1, gy), at(gx, gy)]);
      }
    }
    let table = memo.read_slots(&self.ctx, 0, 1u64 << memo.node_log2);
    let mask = (1u32 << memo.node_log2) - 1;
    Some(
      keys
        .iter()
        .map(|k| {
          if k.iter().all(|&x| x == g.empty) {
            return crate::inspect::Outcome::Empty;
          }
          match probe_host(&table, *k, g.lt + 1, mask) {
            Some(s) if table[s as usize * 8 + 4] != NONE => crate::inspect::Outcome::Hit,
            _ => crate::inspect::Outcome::Miss,
          }
        })
        .collect(),
    )
  }

  /// Occupancy and probe lengths of the GPU table's entries of `level`.
  pub fn memo_stats(&self, level: u32) -> Option<MemoStats> {
    self.ctx.quietly(None, || self.memo_stats_in(level))
  }

  fn memo_stats_in(&self, level: u32) -> Option<MemoStats> {
    let memo = self.memo.as_ref()?;
    let table = memo.read_slots(&self.ctx, 0, 1u64 << memo.node_log2);
    let mask = (1u32 << memo.node_log2) - 1;
    let mut hist = vec![0u64; 32];
    let (mut entries, mut probes) = (0u64, 0u64);
    for s in 0..=mask {
      let b = s as usize * 8;
      if table[b + 5] & memo::COMMITTED != 0 && table[b + 6] & 0xFF == level {
        let home = memo::node_home([table[b], table[b + 1], table[b + 2], table[b + 3]], level, mask);
        let d = s.wrapping_sub(home) & mask;
        hist[(d as usize).min(31)] += 1;
        entries += 1;
        probes += d as u64 + 1;
      }
    }
    let slots = mask as u64 + 1;
    Some(MemoStats { level, entries, slots, bytes: slots * 32, load: entries as f64 / slots as f64, avg_probes: probes as f64 / entries.max(1) as f64, displacement: hist })
  }

  pub fn memo_map(&self, level: u32, slots: std::ops::Range<u64>) -> Option<Vec<Slot>> {
    self.ctx.quietly(None, || self.memo_map_in(level, slots))
  }

  fn memo_map_in(&self, level: u32, slots: std::ops::Range<u64>) -> Option<Vec<Slot>> {
    let memo = self.memo.as_ref()?;
    let n = (1u64 << memo.node_log2).min(slots.end).saturating_sub(slots.start);
    let words = memo.read_slots(&self.ctx, slots.start, n);
    let mask = (1u32 << memo.node_log2) - 1;
    Some(
      words
        .chunks(8)
        .enumerate()
        .map(|(i, e)| {
          let s = slots.start as u32 + i as u32;
          let key = [e[0], e[1], e[2], e[3]];
          let state = if e[5] == 0 {
            SlotState::Empty
          } else if e[5] & memo::COMMITTED != 0 {
            SlotState::Committed
          } else {
            SlotState::Claimed(e[5] - 1)
          };
          let disp = if state == SlotState::Empty || e[6] & 0xFF != level { 0 } else { s.wrapping_sub(memo::node_home(key, level, mask)) & mask };
          Slot { state, key, value: e[4], displacement: disp }
        })
        .collect(),
    )
  }

  pub fn memo_lookup(&self, level: u32, key: [u32; 4]) -> Option<Option<MemoEntry>> {
    self.ctx.quietly(None, || self.memo_lookup_in(level, key))
  }

  fn memo_lookup_in(&self, level: u32, key: [u32; 4]) -> Option<Option<MemoEntry>> {
    let memo = self.memo.as_ref()?;
    let mask = (1u32 << memo.node_log2) - 1;
    let mut slot = memo::node_home(key, level, mask);
    for _ in 0..=mask {
      let e = memo.read_slots(&self.ctx, slot as u64, 1);
      if e[5] == 0 {
        return Some(None);
      }
      if [e[0], e[1], e[2], e[3]] == key && e[6] & 0xFF == level {
        return Some(Some(MemoEntry { level, key, id: slot, result: (e[4] != NONE).then_some(e[4]), slot: slot as u64 }));
      }
      slot = (slot + 1) & mask;
    }
    Some(None)
  }

  /// The dense grid's tiles with their flags, for introspection (a read-back of a word per tile).
  pub fn tiles(&self) -> Option<crate::inspect::GpuTiles> {
    self.ctx.quietly(None, || self.tiles_in())
  }

  fn tiles_in(&self) -> Option<crate::inspect::GpuTiles> {
    let State::Dense(d) = &self.state else { return None };
    let (w, h) = d.cells();
    let (tw, th) = d.tile_cells();
    Some(crate::inspect::GpuTiles {
      x: d.x0,
      y: d.y0,
      w,
      h,
      tile: (tw as u32, th as u32),
      k: self.kernels.tile_shape.2,
      nx: d.ntx,
      ny: d.nty,
      flags: d.tile_flags(&self.ctx),
      dispatched: d.region(),
      live: d.live_box(),
      kernel: self.kernels.variant_name(d.variant()).to_string(),
    })
  }

  pub fn view(&self) -> Option<GpuView> {
    match &self.state {
      State::Dense(d) => Some(GpuView::Cells { buffer: d.bufs[d.cur].clone(), ww: d.ww, h: d.h, planes: d.b, x0: d.x0, y0: d.y0 }),
      State::Sharded(_) => None,
      State::Ids(g) => {
        let m = self.memo.as_ref()?;
        Some(GpuView::Ids { ids: g.a.clone(), nx: g.nx, ny: g.ny, lt: g.lt, x0: g.x0, y0: g.y0, nodes: m.nodes.clone(), shard_log2: m.shard_log2, tile_slots: m.tile_slots.clone(), tile_store: m.store.clone(), base_tile: self.a, tile_words: m.w as u32 })
      }
      State::None => None,
    }
  }
}

fn sharded_to_host(ctx: &GpuContext, s: &shard::ShardedGrid, host: &mut Engine, align: usize) -> Root {
  let g = s.download(ctx);
  let al = 1i64 << align;
  let (ax, ay) = (s.x0.div_euclid(al) * al, s.y0.div_euclid(al) * al);
  let (px, py) = ((s.x0 - ax) as usize, (s.y0 - ay) as usize);
  let (id, level) = host.from_grid(&g.padded(px, py, g.w + px, g.h + py));
  Root { id, level, x: ax, y: ay }
}

/// Words of a dense grid's buffer up to which the GPU takes part in a run of strides (16 MiB: a
/// box of 11,000 cells a side under Life, of 5,000 under a rule of five planes). A grid is made,
/// cleared and made larger at the cost of its box, whatever lives in it: beyond this size that
/// alone takes longer than a frame of a fast display, and content that spreads (a soup's
/// gliders) makes the box as large as it has had time to.
const STRIDE_WORDS: u64 = 4 << 20;

/// The live blocks of 64×64 cells of a dense grid, as the host takes them: each one's place on
/// the lattice of 64 cells and its words, 64 rows of two groups of `planes` planes.
pub(crate) struct Blocks {
  pub planes: usize,
  pub pos: Vec<(i32, i32)>,
  pub words: Vec<u32>,
}

impl Blocks {
  pub fn len(&self) -> usize {
    self.pos.len()
  }
  /// The rows of block `s`: 64 rows per plane, plane after plane, bit `x` of a row the cell at
  /// `x` (what the tiles of plain cells hold, and what [`Engine::node_from_rows`] takes).
  pub fn rows(&self, s: usize, rows: &mut [u64]) {
    let b = self.planes;
    let w = &self.words[s * 128 * b..(s + 1) * 128 * b];
    for y in 0..64 {
      for k in 0..b {
        rows[k * 64 + y] = w[y * 2 * b + k] as u64 | (w[(y * 2 + 1) * b + k] as u64) << 32;
      }
    }
  }
}

/// Whether a dense grid's blocks can be gathered for this host: base tiles within a block, and
/// the grid's groups on the lattice.
fn gathers(d: &DenseGrid, host: &Engine) -> bool {
  host.a <= 6 && d.x0.rem_euclid(32) == 0
}

/// The live blocks of a dense grid ([`DenseGrid::gather_blocks`]), row by row of the lattice;
/// `Err` with their number where they are more than `most`.
fn dense_blocks(ctx: &GpuContext, k: &DenseKernels, bufs: &mut Option<brute::Gather>, d: &DenseGrid, most: usize) -> std::result::Result<Blocks, usize> {
  let planes = d.b as usize;
  let none = Blocks { planes, pos: Vec::new(), words: Vec::new() };
  let Some((x0, y0, x1, y1)) = d.live_box() else { return Ok(none) };
  let (cw, ch) = d.cells();
  let inner = Rect::new(d.x0, d.y0, cw, ch).intersect(&Rect::from_corners(x0, y0, x1, y1));
  if inner.is_empty() {
    return Ok(none);
  }
  let (pos, words) = d.gather_blocks(ctx, k, bufs, &inner, most)?;
  // the slots are taken in the order the GPU's threads came by: sorted, the host's nodes are
  // made in the same order on every run
  let mut order: Vec<usize> = (0..pos.len()).collect();
  order.sort_unstable_by_key(|&s| (pos[s].1, pos[s].0));
  let bw = 128 * planes;
  let mut sorted = Vec::with_capacity(words.len());
  for &s in &order {
    sorted.extend_from_slice(&words[s * bw..(s + 1) * bw]);
  }
  Ok(Blocks { planes, pos: order.iter().map(|&s| pos[s]).collect(), words: sorted })
}

/// The quadtree over blocks: `None` when `until` passes meanwhile (the nodes made stay in the
/// tables, of no harm, until the next reclaim).
fn blocks_root(host: &mut Engine, blocks: &Blocks, align: usize, until: Option<Instant>) -> Option<Root> {
  if blocks.len() == 0 {
    return Some(Root { id: host.empty(align + 2), level: align + 2, x: 0, y: 0 });
  }
  let mut rows = vec![0u64; blocks.planes * 64];
  let mut nodes: Vec<((i32, i32), u32)> = Vec::with_capacity(blocks.len());
  for (s, &p) in blocks.pos.iter().enumerate() {
    if s % 32 == 0 && until.is_some_and(|t| Instant::now() >= t) {
      return None;
    }
    blocks.rows(s, &mut rows);
    nodes.push((p, host.node_from_rows(&rows)));
  }
  let (id, level, x, y) = host.root_from_blocks(nodes, align);
  Some(Root { id, level, x, y })
}

/// A copy of the GPU's grid on its way ([`GpuCore::snap_start`]).
enum Snap {
  Gathering(brute::PendingGather),
  /// the grid held no live cell
  Empty,
}

/// What became of a copy of the GPU's grid ([`GpuCore::snap_poll`]).
pub(crate) enum Snapped {
  /// the GPU is not done yet
  Waiting,
  Ready(Blocks),
  /// the live blocks were more than the copy had room for: another copy has room for them
  Again,
  Failed,
}

/// What [`GpuCore::lend`] came to.
pub(crate) enum Lent {
  /// the blocks the state came down as
  Yes(Blocks),
  /// the copy would not have been made within the time given (so many live blocks)
  TooLarge(usize),
  /// the GPU holds no dense grid, or one the host cannot take block by block
  No,
}

fn dense_to_host(ctx: &GpuContext, k: &DenseKernels, bufs: &mut Option<brute::Gather>, d: &DenseGrid, host: &mut Engine, align: usize) -> Root {
  // the rectangle where cells may be live, not the grid with the room around it
  let Some((x0, y0, x1, y1)) = d.live_box() else {
    return Root { id: host.empty(align + 2), level: align + 2, x: 0, y: 0 };
  };
  if gathers(d, host) {
    let t0 = Instant::now();
    if let Ok(blocks) = dense_blocks(ctx, k, bufs, d, usize::MAX) {
      let t1 = Instant::now();
      let root = blocks_root(host, &blocks, align, None).expect("no time limit");
      if std::env::var("GHL_GPU_TRACE").is_ok() {
        eprintln!("gpu: grid to the host: {} live blocks of 64x64 gathered in {:.3} ms, their nodes in {:.3} ms", blocks.len(), (t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
      }
      return root;
    }
  }
  if host.a <= 6 && d.x0.rem_euclid(32) == 0 {
    // the planes' words as the grid has them, cut into nodes of 64×64 cells: no cell is taken
    // apart on the way (a grid of 10^7 cells in the time its words take to come back)
    let (gw_cells, gh_cells) = d.cells();
    let inner = Rect::new(d.x0, d.y0, gw_cells, gh_cells).intersect(&Rect::from_corners(x0, y0, x1, y1));
    if inner.is_empty() {
      return Root { id: host.empty(align + 2), level: align + 2, x: 0, y: 0 };
    }
    let t0 = Instant::now();
    let (words, stride, gx0, gw) = d.read_groups(ctx, &inner);
    let t1 = Instant::now();
    let b = d.b as usize;
    let (bx0, bx1) = (inner.x.div_euclid(64), (inner.x1() - 1).div_euclid(64) + 1);
    let (by0, by1) = (inner.y.div_euclid(64), (inner.y1() - 1).div_euclid(64) + 1);
    let mut rows = vec![0u64; b * 64];
    let mut nodes: Vec<((i32, i32), u32)> = Vec::new();
    for by in by0..by1 {
      for bx in bx0..bx1 {
        // the block's two groups among those read (one may lie beyond them: no live cell there)
        let gl = (bx * 64 - d.x0).div_euclid(32) - gx0 as i64;
        let lo = (gl >= 0 && (gl as usize) < gw).then_some(gl as usize * b);
        let hi = (gl + 1 >= 0 && ((gl + 1) as usize) < gw).then_some((gl + 1) as usize * b);
        let mut any = 0u64;
        for yy in 0..64usize {
          let r = by * 64 + yy as i64 - inner.y;
          if r < 0 || r >= inner.h as i64 {
            for k in 0..b {
              rows[k * 64 + yy] = 0;
            }
            continue;
          }
          let at = r as usize * stride;
          for k in 0..b {
            let v = lo.map_or(0, |g| words[at + g + k] as u64) | hi.map_or(0, |g| (words[at + g + k] as u64) << 32);
            rows[k * 64 + yy] = v;
            any |= v;
          }
        }
        if any != 0 {
          nodes.push(((bx as i32, by as i32), host.node_from_rows(&rows)));
        }
      }
    }
    if nodes.is_empty() {
      return Root { id: host.empty(align + 2), level: align + 2, x: 0, y: 0 };
    }
    let (n, t2) = (nodes.len(), Instant::now());
    let (id, level, x, y) = host.root_from_blocks(nodes, align);
    if std::env::var("GHL_GPU_TRACE").is_ok() {
      eprintln!("gpu: grid to the host: {} words read in {:.3} ms, {n} nodes of 64x64 in {:.3} ms, the root in {:.3} ms", words.len(), (t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3, t2.elapsed().as_secs_f64() * 1e3);
    }
    return Root { id, level, x, y };
  }
  let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
  let mut g = Grid::new(w, h);
  d.read_rect(ctx, Rect::new(x0, y0, w as u64, h as u64), &mut g.cells);
  let al = 1i64 << align;
  let (ax, ay) = (x0.div_euclid(al) * al, y0.div_euclid(al) * al);
  let (px, py) = ((x0 - ax) as usize, (y0 - ay) as usize);
  let padded = if px == 0 && py == 0 { g } else { g.padded(px, py, w + px, h + py) };
  let (id, level) = host.from_grid(&padded);
  Root { id, level, x: ax, y: ay }
}

/// Probe a host copy of the node table.
fn probe_host(table: &[u32], key: [u32; 4], level: u32, mask: u32) -> Option<u32> {
  let mut s = memo::node_home(key, level, mask);
  for _ in 0..=mask {
    let b = s as usize * 8;
    if table[b + 5] == 0 {
      return None;
    }
    if [table[b], table[b + 1], table[b + 2], table[b + 3]] == key && table[b + 6] & 0xFF == level {
      return Some(s);
    }
    s = (s + 1) & mask;
  }
  None
}

/// Populations of GPU nodes of level `l` (tiles at the base level).
fn node_pops(ctx: &GpuContext, memo: &Memo, l: usize, ids: &[u32]) -> Vec<u64> {
  if l == memo.a {
    return ids.iter().map(|&t| ctx.read_u32(&memo.tile_slots, t as u64 * memo::TILE_SLOT + 2, 1)[0] as u64).collect();
  }
  let entries = memo.read_entries(ctx, ids);
  // a saturated population is recounted from the children
  entries.iter().map(|e| e[7] as u64).collect()
}

/// GPU IDs to IDs of a fresh host engine, reading every entry below them.
fn fresh_download(ctx: &GpuContext, memo: &Memo, e: &mut Engine, l: usize, ids: &[u32]) -> Vec<u32> {
  let a = memo.a;
  let mut maps: Vec<FxHashMap<u32, u32>> = vec![FxHashMap::default(); l + 1];
  let mut unknown: Vec<Vec<u32>> = vec![Vec::new(); l + 1];
  let mut keys: Vec<FxHashMap<u32, [u32; 4]>> = vec![FxHashMap::default(); l + 1];
  unknown[l] = ids.to_vec();
  for lv in (a + 1..=l).rev() {
    let mut list = std::mem::take(&mut unknown[lv]);
    list.sort_unstable();
    list.dedup();
    let entries = memo.read_entries(ctx, &list);
    for (&id, en) in list.iter().zip(&entries) {
      let k = [en[0], en[1], en[2], en[3]];
      keys[lv].insert(id, k);
      unknown[lv - 1].extend_from_slice(&k);
    }
    unknown[lv] = list;
  }
  unknown[a].sort_unstable();
  unknown[a].dedup();
  for &t in &unknown[a] {
    let words = ctx.read_u32(&memo.store, t as u64 * memo.w as u64, memo.w as u64);
    let h = e.tile(&words);
    maps[a].insert(t, h);
  }
  for lv in a + 1..=l {
    for &id in &unknown[lv] {
      let ch = keys[lv][&id].map(|c| maps[lv - 1][&c]);
      let h = e.intern(lv, ch);
      maps[lv].insert(id, h);
    }
  }
  ids.iter().map(|i| maps[l][i]).collect()
}

// ---- the GPU's epochs -----------------------------------------------------------------------------

impl Core {
  /// One epoch on the GPU, or `None` when the regime does not run there.
  ///
  /// Its GPU work is watched ([`super::context::Watch`]): a lost device, and any error wgpu raises
  /// meanwhile, is this call's `Err`, whatever the epoch made of the zeros it read back (its
  /// generations do not count: [`Core::gpu_failed`] sets the generation the host's state is at).
  pub(crate) fn gpu_epoch(&mut self, regime: Regime, left: u64, budget: Option<Duration>, hub: &Hub) -> Result<Option<(u64, EngineKind, f64, Duration)>> {
    let _ = budget;
    let w = {
      let ctx = &self.gpu.as_ref().expect("a GPU").ctx;
      ctx.check()?;
      ctx.watch()
    };
    let gen0 = self.generation;
    let out = match regime {
      Regime::PlainCells | Regime::SharedTile => self.dense_epoch(regime, left, hub).map(Some),
      Regime::Memo => self.memo_epoch(left, hub),
      Regime::HostRecursion => Ok(None),
    };
    let out = w.end().and(out);
    if out.is_err() {
      // (generations counted of what came back as zeros are none)
      self.generation = gen0;
    }
    out
  }

  fn dense_epoch(&mut self, regime: Regime, left: u64, hub: &Hub) -> Result<(u64, EngineKind, f64, Duration)> {
    // a sharded grid grows through the host, which keeps the state if the new upload fails
    let gens_next = self.gpu.as_ref().unwrap().dense_gens.min(left).max(1) as i64;
    if matches!(&self.gpu.as_ref().unwrap().state, State::Sharded(s) if s.margin() <= gens_next + 1) {
      self.try_sync_host()?;
    }
    let needs_upload = !matches!(self.gpu.as_ref().unwrap().state, State::Dense(_) | State::Sharded(_));
    if needs_upload {
      self.try_sync_host()?;
      let (root, gens) = (self.root, self.gpu.as_ref().unwrap().dense_gens);
      let g = self.gpu.as_mut().unwrap();
      let t = Instant::now();
      g.upload_dense(&self.host, root, left, gens.min(left).max(1))?;
      if std::env::var("GHL_GPU_TRACE").is_ok() {
        g.ctx.wait();
        eprintln!("gpu: upload {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
      }
    }
    let gen0 = self.generation;
    let g = self.gpu.as_mut().unwrap();
    let mut gens = g.dense_gens.min(left).max(1);
    let mut shared = regime == Regime::SharedTile;
    let kk = g.kernels.tile_shape.2 as u64;
    let active = shared && matches!(g.state, State::Dense(_));
    let (bbox0, bbox1, wall) = match &mut g.state {
      State::Dense(_) if active => {
        let (ran, b0, b1, wall) = g.dense_advance(left, gen0, None)?.expect("an epoch without a cancel");
        gens = ran;
        (b0, b1, wall)
      }
      State::Dense(d) => {
        if d.margin() <= gens as i64 + 1 {
          let nd = d.grown(&g.ctx, &g.kernels, (4 * gens as i64).max(256))?;
          *d = nd;
        }
        let bbox0 = d.live_box();
        let t = Instant::now();
        d.step(&g.ctx, &g.kernels, gens, gen0, false);
        d.refresh(&g.ctx, &g.kernels);
        (bbox0, d.live_box(), t.elapsed())
      }
      State::Sharded(s) => {
        // the plain kernel only (the grid grew through the host above)
        shared = false;
        let bbox0 = s.last.bbox;
        let t = Instant::now();
        s.step(&g.ctx, gens, gen0);
        let census = s.census(&g.ctx);
        (bbox0, census.bbox, t.elapsed())
      }
      _ => unreachable!(),
    };
    g.last_active = bbox1.map(|b| ((b.2 - b.0) * (b.3 - b.1)) as f64).unwrap_or(0.0);
    let area = bbox0.or(bbox1).map(|b| ((b.2 - b.0) * (b.3 - b.1)) as f64).unwrap_or(0.0);
    let cu = area * gens as f64;
    // epochs aim at the target time; the read-back is paid once per epoch
    if !active {
      g.adapt_epoch(wall);
    }
    let (tw, th, k) = g.kernels.tile_shape;
    let kernel = format!("{} {}", g.kernels.name(), if shared && gens >= kk { "active tile" } else { "plain" });
    self.generation += gens;
    let shared = shared && gens >= kk;
    let engine = if shared { EngineKind::GpuSharedTile } else { EngineKind::GpuPlain };
    self.account(engine, gens, cu, wall);
    if self.sched.racer.current == Some(regime) {
      self.sched.racer.report(regime, gens as f64 / wall.as_secs_f64().max(1e-9));
    }
    let eu = EngineUse { engine, kernel, tile: if shared { (tw * 32, th) } else { (32, 1) }, k: if shared { k } else { 1 }, generations: gens, cell_updates: cu, micros: wall.as_secs_f64() * 1e6 };
    let s = self.sample(regime, gens, vec![eu], Vec::new(), wall);
    hub.publish(s);
    hub.serve(self);
    Ok((gens, engine, cu, wall))
  }

  /// One burst of the memo engine: sweeps at the sweep tile, misses resolved on the GPU (or by the
  /// host). `None` when fewer generations are left than one burst covers. A burst that fills a
  /// table is not lost: the grid as it was before the burst goes to the host, the tables are made
  /// twice as large, and the burst runs again.
  fn memo_epoch(&mut self, left: u64, hub: &Hub) -> Result<Option<(u64, EngineKind, f64, Duration)>> {
    loop {
      match self.memo_burst(left, hub) {
        Err(e) if e.is_table_full() => {
          let (nodes, tiles) = e.full_tables();
          self.grow_tables(nodes, tiles)?;
        }
        out => return out,
      }
    }
  }

  /// The largest tables, log2 of node and tile slots: up to eight shards of one binding each for
  /// the nodes, one binding for the tile store.
  fn max_table_log2(&self) -> (u32, u32) {
    let g = self.gpu.as_ref().unwrap();
    let geom = TileGeom::new(self.host.a as u32, self.rule.planes());
    let n = 63 - (8 * (g.ctx.max_binding() / (memo::ENTRY * 4))).min(1 << 29).leading_zeros();
    let t = 63 - (g.ctx.max_binding() / ((geom.words() as u64 + memo::TILE_SLOT) * 4)).min(1 << 24).leading_zeros();
    (n, t)
  }

  /// Rebuild the memo tables larger: the state goes to the host (an ID grid through the old tables),
  /// the tables are dropped, and the next burst makes them with twice the slots of each table asked
  /// for. The memo is a cache: what the grid reaches is uploaded again, the rest learned again.
  fn grow_tables(&mut self, nodes: bool, tiles: bool) -> Result<()> {
    let (max_n, max_t) = self.max_table_log2();
    let (nl, tl) = self.gpu.as_ref().unwrap().table_log2;
    let (grow_n, grow_t) = (nodes && nl < max_n, tiles && tl < max_t);
    if !grow_n && !grow_t {
      return Err(Error::Gpu(format!("the memo tables are full at their largest size (2^{nl} nodes, 2^{tl} tiles)")));
    }
    self.try_sync_host()?;
    let g = self.gpu.as_mut().unwrap();
    g.memo = None;
    g.miss = None;
    g.table_log2 = (nl + grow_n as u32, tl + grow_t as u32);
    g.table_growths += 1;
    Ok(())
  }

  fn memo_burst(&mut self, left: u64, hub: &Hub) -> Result<Option<(u64, EngineKind, f64, Duration)>> {
    let a = self.host.a;
    let lt = (self.sched.sweep.lt as usize).max(a);
    let per_sweep = 1u64 << (lt - 1);
    let mut n = self.gpu.as_ref().unwrap().burst;
    while n > 2 && (n as u64) * per_sweep > left {
      n -= 2;
    }
    if (n as u64) * per_sweep > left {
      return Ok(None);
    }
    // the tables: made small and rebuilt twice as large past 45 % load, or before a burst like the
    // last one would take them past 90 % (a table that fills within a burst: `memo_epoch`). A
    // rebuild loses what the GPU learned, so it is not made earlier
    let (max_node_log2, max_tile_log2) = self.max_table_log2();
    let grow = {
      let g = self.gpu.as_ref().unwrap();
      let (dn, dt) = g.last_inserts;
      g.memo.as_ref().map(|m| {
        let past = |count: u64, last: u64, log2: u32| count as f64 > 0.45 * (1u64 << log2) as f64 || (count + last) as f64 > 0.9 * (1u64 << log2) as f64;
        let nodes = past(m.node_count, dn, m.node_log2) && m.node_log2 < max_node_log2;
        let tiles = past(m.tile_count, dt, m.tile_log2) && m.tile_log2 < max_tile_log2;
        (nodes, tiles)
      })
    };
    if let Some((nodes, tiles)) = grow {
      if nodes || tiles {
        self.grow_tables(nodes, tiles)?;
      }
    }
    if self.gpu.as_ref().unwrap().memo.is_none() {
      let g = self.gpu.as_ref().unwrap();
      let (nl, tl) = (g.table_log2.0.min(max_node_log2), g.table_log2.1.min(max_tile_log2));
      let m = match self.config.gpu_table_shard_log2 {
        Some(s) => Memo::with_shards(&g.ctx, a, self.rule.planes(), nl, tl, s)?,
        None => Memo::new(&g.ctx, a, self.rule.planes(), nl, tl)?,
      };
      let g = self.gpu.as_mut().unwrap();
      g.table_log2 = (nl, tl);
      g.memo = Some(m);
    }
    // the ID grid
    let need_grid = !matches!(&self.gpu.as_ref().unwrap().state, State::Ids(gr) if gr.lt as usize == lt);
    if need_grid {
      self.try_sync_host()?;
      // the host's results at the sweep's windows must be natural for the sweep's step
      if self.host.step_log2() < lt - 1 {
        self.host.set_step(lt - 1);
      }
      let r = self.root;
      let s = 1i64 << lt;
      let Some((x0, y0, x1, y1)) = self.host.bbox(r.id, r.level, r.x, r.y) else {
        return Ok(None);
      };
      let al = 1i64 << self.config.align_log2;
      // ten tiles: the rings that must stay clear (six) and the movement of one burst (four)
      let margin = 10 * s;
      let (gx0, gy0) = ((x0 - margin).div_euclid(al) * al, (y0 - margin).div_euclid(al) * al);
      let nx = ((x1 + margin - gx0) as u64).div_ceil(s as u64) as usize;
      let ny = ((y1 + margin - gy0) as u64).div_ceil(s as u64) as usize;
      let host_ids = sweep::host_ids(&mut self.host, (r.id, r.level, r.x, r.y), lt, gx0, gy0, nx, ny);
      let g = self.gpu.as_mut().unwrap();
      let memo = g.memo.as_mut().unwrap();
      memo.empties(&g.ctx, &mut self.host, lt + 1)?;
      // the empty windows' results, so that the sweep finds them
      let z = self.host.empty(lt + 1);
      let mut q = vec![z];
      self.host.solve(lt + 1, &mut q);
      memo.upload_results(&g.ctx, &self.host, lt + 1, &[z])?;
      let gpu_ids = memo.upload(&g.ctx, &self.host, lt, &host_ids)?;
      let empty = memo.empty[lt];
      let grid = IdGrid::new(&g.ctx, memo, lt as u32, nx as u32, ny as u32, gx0, gy0, &gpu_ids, empty)?;
      g.last_active = (nx * ny) as f64 * (s * s) as f64;
      g.state = State::Ids(grid);
      g.lent = None;
    }
    // the miss path for this sweep level and the universe-wide floor
    {
      let floor = self.host.floor().min(lt + 1);
      let g = self.gpu.as_mut().unwrap();
      if g.gpu_miss && g.miss.as_ref().map(|m| m.top != lt + 1 || m.floor != floor.max(a + 1)).unwrap_or(true) {
        let geom = TileGeom::new(a as u32, self.rule.planes());
        g.miss = miss::MissPath::new(&g.ctx, g.memo.as_ref().unwrap(), &g.kernels, geom, lt, floor, g.wave_cap).ok();
      }
    }
    let t = Instant::now();
    let gens = n as u64 * per_sweep;
    let g = self.gpu.as_mut().unwrap();
    let State::Ids(grid) = &mut g.state else { unreachable!() };
    let memo = g.memo.as_mut().unwrap();
    let before = (memo.node_count, memo.tile_count);
    let mut levels: Vec<LevelCounters> = Vec::new();
    let mut engine = EngineKind::GpuMemo;
    let mut resolved = false;
    if g.miss.is_some() {
      // replays: after a wave overflowed, with a miss path made for twice the capacity (while its
      // arena and atlas fit one binding); with windows left unresolved, three times at most
      let mut stuck = 0u32;
      loop {
        let mp = g.miss.as_mut().unwrap();
        let tb = Instant::now();
        let b = mp.burst(&g.ctx, memo, grid, &g.kernels, n, (lt - 1) as u32)?;
        // one burst is one submission: keep it well inside the operating system's GPU timeout (two
        // seconds on Windows) by halving the sweeps of later bursts when one runs long
        if tb.elapsed().as_secs_f64() > 0.4 && g.burst > 2 {
          g.burst /= 2;
        }
        // what it committed stays in the tables, whatever the burst's outcome
        for &(l, _, inserts, _) in &b.levels {
          if l as usize == a {
            memo.tile_count += inserts;
          } else {
            memo.node_count += inserts;
          }
        }
        if b.table_full {
          // the grid as it was before the burst, which reaches only complete entries
          grid.restore(&g.ctx);
          g.overflows += 1;
          return Err(Error::table_full(if b.overflow == Some(30) { "tiles" } else { "nodes" }));
        }
        if b.overflow.is_none() && b.unresolved == 0 {
          // the burst as a trace: the GPU's own counters per level
          let waves = b.levels.iter().filter(|x| x.3 > 0 || x.1 > 0).map(|&(l, misses, inserts, distinct)| crate::inspect::Wave { level: l, side: crate::inspect::side_of(l), generations: 1 << (l.saturating_sub(2)).min(lt as u32 - 1), requests: distinct, distinct, misses, inserts, dispatches: b.dispatches, capacity: mp.cap.get(l as usize).copied().unwrap_or(0) as u64, micros: 0.0, parent: None }).collect();
          g.last_trace = Some(crate::inspect::StepTrace { generation: self.generation, step: n as u64 * per_sweep, engine: Some(EngineKind::GpuMemo), waves, atlases: Vec::new() });
          for (l, misses, inserts, distinct) in b.levels {
            if distinct > 0 || misses > 0 {
              levels.push(LevelCounters { level: l, side: crate::inspect::side_of(l), windows: distinct, distinct, misses, inserts, entries: 0, waves: 0 });
            }
          }
          resolved = true;
          break;
        }
        grid.restore(&g.ctx);
        g.overflows += 1;
        if b.overflow.is_some() {
          let (geom, floor) = (mp.geom, mp.floor);
          let cap = g.wave_cap.saturating_mul(2);
          match miss::MissPath::new(&g.ctx, memo, &g.kernels, geom, lt, floor, cap) {
            Ok(m) => {
              g.miss = Some(m);
              g.wave_cap = cap;
            }
            Err(_) => break,
          }
        } else {
          stuck += 1;
          if stuck >= 3 {
            break;
          }
        }
      }
    }
    if !resolved {
      // the hit path with the host learning the misses (Stage 2)
      engine = EngineKind::GpuMemoHost;
      let b = grid.burst(&g.ctx, n);
      if b.misses > 0 {
        grid.restore(&g.ctx);
        let st = grid.learn_on_host(&g.ctx, memo, &mut self.host, n)?;
        let (w, d, m): (u64, u64, u64) = st.iter().fold((0, 0, 0), |a, s| (a.0 + s.0, a.1 + s.1, a.2 + s.2));
        levels.push(LevelCounters { level: lt as u32 + 1, side: 1 << (lt + 1), windows: w, distinct: d, misses: m, inserts: 0, entries: 0, waves: n as u64 });
      } else {
        levels.push(LevelCounters { level: lt as u32 + 1, side: 1 << (lt + 1), windows: b.windows, distinct: b.windows, misses: 0, inserts: 0, entries: 0, waves: n as u64 });
      }
    }
    let wall = t.elapsed();
    g.last_inserts = (memo.node_count.saturating_sub(before.0), memo.tile_count.saturating_sub(before.1));
    let windows = levels.iter().find(|l| l.level == lt as u32 + 1).map(|l| (l.windows, l.misses)).unwrap_or((0, 0));
    let area = g.last_active;
    // the outer rings must stay empty: grow through the host when they are not
    let ring = grid.ring_check(&g.ctx) > 0;
    // a globally periodic universe: IDs are canonical, so equal grids are equal universes
    if self.config.detect_cycles && (grid.nx as u64 * grid.ny as u64) <= self.config.tuning.costs.gpu_cycle_tiles.unwrap_or(1 << 16) && self.sched.cycles.found.is_none() {
      let ids = grid.read_a(&g.ctx);
      let mut h = rustc_hash::FxHasher::default();
      std::hash::Hash::hash(&ids, &mut h);
      std::hash::Hash::hash(&(grid.x0, grid.y0, grid.lt), &mut h);
      let key = std::hash::Hasher::finish(&h);
      let now = self.generation + gens;
      match g.cycle_grids.get(&key) {
        Some((g0, old)) if *old == ids && now > *g0 => {
          self.sched.cycles.found = Some((now - g0, 0, 0));
          self.sched.cycles.at = now;
        }
        _ => {
          if g.cycle_grids.len() > 4096 {
            g.cycle_grids.clear();
          }
          g.cycle_grids.insert(key, (now, ids));
        }
      }
    }
    self.generation += gens;
    let cu = area * gens as f64;
    self.account(engine, gens, cu, wall);
    if let Some(new_lt) = self.sched.sweep.report(windows.0, windows.1) {
      let _ = new_lt;
      self.try_sync_host()?;
    } else if ring {
      self.try_sync_host()?;
    }
    let eu = EngineUse { engine, kernel: format!("sweep {0}x{0}", 1u32 << lt), tile: (1 << lt, 1 << lt), k: (1 << (lt - 1)) as u32, generations: gens, cell_updates: cu, micros: wall.as_secs_f64() * 1e6 };
    let s = self.sample(Regime::Memo, gens, vec![eu], levels, wall);
    hub.publish(s);
    hub.serve(self);
    Ok(Some((gens, engine, cu, wall)))
  }
}
