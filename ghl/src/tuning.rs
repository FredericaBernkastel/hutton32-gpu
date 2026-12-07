//! Every choice the engine takes from a threshold, a table or a heuristic, as values a caller can
//! set per universe, and so per rule ([`crate::Config::tuning`]). The defaults are the values the
//! engine was measured and run with on this machine; setting none of them changes nothing.
//!
//! What is fixed, and why: the sizes of the data structures (tiles of 64×64 cells, nodes of
//! quadtrees, the GPU's word layout), which are what the code is written for, not choices; and
//! the bounds of correctness, which [`Tuning::validate`] checks instead of letting them go: a
//! base tile of 2×2 cells at least and 64×64 at most, of 4×4 at least for a rule whose generations
//! alternate (its two rules meet on even generations), shares within (0, 1], margins of at least
//! one, ranges in order.

use std::time::Duration;

use crate::{sched::Rates, Error, Result};

/// Which engines may race for a run ([`Tuning::racers`]). An engine left out does not run a
/// duel or a chase; with none left the recursion runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Racers {
  /// the host's recursion (HashLife)
  pub host: bool,
  /// the host's plain cells (tiles or events)
  pub plain: bool,
  /// the GPU's engines
  pub gpu: bool,
}

impl Racers {
  pub const ALL: Racers = Racers { host: true, plain: true, gpu: true };
}

/// The engine that holds plain cells on the CPU ([`Tuning::plain_cells`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlainCells {
  /// tiles stepped by the rule's network where the CPU runs it, events where it runs lookups
  Auto,
  /// tiles (a rule whose form on the CPU is a network); a rule they cannot run gets events
  Tiles,
  /// events: only the cells whose neighbourhood changed, through the rule's LUT or tree
  Events,
  /// none: the recursion alone
  Off,
}

/// The engines' races and the GPU's kernels ([`crate::Config::tuning`]): every value a default
/// measured on this machine (the paper's equations (16) and (17) for the races), which a caller
/// can set otherwise for a universe, and so for its rule.
#[derive(Clone, Debug, PartialEq)]
pub struct Tuning {
  /// which engines race
  pub racers: Racers,
  /// which engine holds plain cells on the CPU: `Auto`
  pub plain_cells: PlainCells,
  /// the duels of a run
  pub race: Race,
  /// when an engine stayed with is raced again
  pub pin: Pin,
  /// runs within a time budget (`Universe::step_for`, `step_within`)
  pub budget: Budget,
  /// the races held in the background between strides
  pub chase: Chase,
  /// the GPU's kernels and epochs
  pub gpu: Gpu,
  /// what content plain cells take
  pub plain: Plain,
  /// where the CPU's lookups use the LUT and where the rule's tree
  pub lookups: Lookups,
  /// the base tile
  pub tiles: Tiles,
  /// the host's memory and threads
  pub memory: Memory,
  /// the cost model's rates and the cycle detection
  pub costs: Costs,
}

/// The duels of a run (the paper's equation (16)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Race {
  /// runs shorter than this many generations do not race (a UI stepping): 64
  pub min_generations: u64,
  /// the GPU joins a duel, or is fed by plain cells, for runs of this many generations (first to
  /// last): 64 to 2^21 (from 2^21 on, a dispatch's latency alone loses to the memo)
  pub gpu_generations: (u64, u64),
  /// the recursion runs alone this long before the GPU joins a duel: 1 ms
  pub host_solo: Duration,
  /// plain cells join a duel once the time passed is this share of what they would need for the
  /// rest of it ("the eighth"): 1/8
  pub plain_start: f64,
  /// how often waiting plain cells look at the time: 500 µs
  pub plain_poll: Duration,
  /// the CPU's tiles start at once where at least this share of their blocks repeat after two
  /// generations: 1/2
  pub eager_known: f64,
  /// content of at most this many tiles is small: plain cells start at once and the recursion
  /// has no solo lead: 256
  pub few_tiles: u64,
  /// the engine stayed with keeps its place if it is done within this much more time than the
  /// winner: 1.25
  pub incumbent_margin: f64,
  /// a challenger takes the place of the engine stayed with if it is done within this share of
  /// that engine's par time: 0.8
  pub challenger_share: f64,
  /// the par time is taken once the engine stayed with ran this many generations in this much
  /// busy time: 256, 50 ms
  pub par_after: (u64, Duration),
}

impl Default for Race {
  fn default() -> Self {
    Race {
      min_generations: 64,
      gpu_generations: (64, 1 << 21),
      host_solo: Duration::from_millis(1),
      plain_start: 1.0 / 8.0,
      plain_poll: Duration::from_micros(500),
      eager_known: 0.5,
      few_tiles: 256,
      incumbent_margin: 1.25,
      challenger_share: 0.8,
      par_after: (256, Duration::from_millis(50)),
    }
  }
}

/// When the engine a run of strides stays with is raced again (the paper's equation (17)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pin {
  /// the first hold of an engine stayed with: 500 ms
  pub first_hold: Duration,
  /// its later holds, doubled each time it wins again, within: 1 s to 16 s
  pub hold: (Duration, Duration),
  /// strides off its pace in a row that end its hold: 4
  pub strikes: u32,
  /// a stride off its pace: this far from the pace seen at that length (a share): 2 (half or
  /// twice)
  pub off_pace: f64,
  /// the pace's smoothing, the weight of a new stride: 1/8
  pub pace_weight: f64,
  /// strides shorter than this are not timed: 50 µs
  pub min_timed: Duration,
  /// plain cells are raced again when the stride grows by this many powers of two: 4
  pub rerace_k_step: u32,
  /// a hold ends no sooner than this many times the last race's cost: 50
  pub rerace_age: u32,
  /// plain cells are not raced again past this share of the size at which they were given up:
  /// 0.7
  pub too_large: f64,
}

impl Default for Pin {
  fn default() -> Self {
    Pin {
      first_hold: Duration::from_millis(500),
      hold: (Duration::from_secs(1), Duration::from_secs(16)),
      strikes: 4,
      off_pace: 2.0,
      pace_weight: 1.0 / 8.0,
      min_timed: Duration::from_micros(50),
      rerace_k_step: 4,
      rerace_age: 50,
      too_large: 0.7,
    }
  }
}

/// Runs within a time budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Budget {
  /// the first look for a faster engine: 250 ms into a run
  pub first_look: Duration,
  /// the wait between looks, doubled each time a look finds nothing, within: 1 s to 16 s
  pub look_hold: (Duration, Duration),
  /// a look waits at least this many times the last look's cost: 50
  pub look_wait: u32,
  /// the hold of a long stride of the recursion, doubled, within: 250 ms to 4 s
  pub long_hold: (Duration, Duration),
  /// what a look found is let go after this many strides slower than this share of what it
  /// replaced: 3, 0.7
  pub look_strikes: (u32, f64),
  /// a stride grows below the first share of the budget and shrinks above the second: 0.3, 0.75
  pub stride_band: (f64, f64),
  /// the same on the GPU, whose strides carry a dispatch's latency: 0.45, 0.8
  pub stride_band_gpu: (f64, f64),
  /// the last stride fills this share of what is left of the budget: 0.9
  pub fill: f64,
  /// the recursion stalled this long hands the run to plain cells: 1 s
  pub stall: Duration,
  /// the longest stride of a run without an end of its own (`Universe::step_for`), log2
  /// generations: 30 (a universe in which nothing happens any more would double its strides
  /// without end)
  pub max_pace_log2: u32,
  /// the shortest stride on the GPU and on the recursion, log2: 4 (a stride has a dispatch's
  /// latency in it whatever its length), 6
  pub min_pace_log2: (u32, u32),
}

impl Default for Budget {
  fn default() -> Self {
    Budget {
      first_look: Duration::from_millis(250),
      look_hold: (Duration::from_secs(1), Duration::from_secs(16)),
      look_wait: 50,
      long_hold: (Duration::from_millis(250), Duration::from_secs(4)),
      look_strikes: (3, 0.7),
      stride_band: (0.3, 0.75),
      stride_band_gpu: (0.45, 0.8),
      fill: 0.9,
      stall: Duration::from_secs(1),
      max_pace_log2: 30,
      min_pace_log2: (4, 6),
    }
  }
}

/// The races held in the background between strides (`chase`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chase {
  /// the most a chase's own work takes of a stride: 1 ms ([`crate::CHASE_SLICE`])
  pub slice: Duration,
  /// how long the state of the engine stayed with may take to reach the challengers (the
  /// quadtree's slices, the GPU's read-back) before the chase is given up: 1 s
  pub copy_time: Duration,
  /// how long a challenger may take to bring the state into its structures on its thread: 2 s
  pub load_time: Duration,
  /// how long a challenger may run without taking the place of the engine stayed with: 2 s
  pub run_time: Duration,
  /// a challenger that has run this long and is further behind than when it began is dropped:
  /// 250 ms
  pub losing_after: Duration,
  /// blocks of 64×64 cells beyond which the quadtree's state is not copied for the others: 2^16
  /// (2^28 cells, more than plain cells and the GPU's grids are for in a run of strides)
  pub max_blocks: usize,
  /// the buffers of a copy of plain cells kept for the next one, bytes: 64 MiB (a copy into fresh
  /// memory spends half its time in page faults, which more threads do not share)
  pub keep_bytes: usize,
  /// a challenger that caught up takes the place of the engine stayed with if a generation took
  /// it less than that engine's time by this factor: 1.25 (two engines of one pace would else take
  /// turns); the recursion over plain cells or the GPU: 2 (its pace at their strides says little
  /// of its pace at the longer ones it gets once it holds the state)
  pub margin: (f64, f64),
  /// a leap of the recursion that landed faster is made once more, as far, from where it landed,
  /// and takes the place of plain cells or the GPU only if it is faster again and its step took
  /// no more than this many frames' time: 8
  pub leap_frames: u32,
  /// the recursion's leap over plain cells or the GPU on a long run: 2^this times the stride at
  /// first (4), growing this many times (4) at each leap it wins
  pub leap: (u32, u64),
  /// a challenger that has run `losing_after` is dropped when it is this many times further
  /// behind than when it began, counted from at least this many generations: 2, 64
  pub behind: (u64, u64),
}

impl Default for Chase {
  fn default() -> Self {
    Chase {
      slice: crate::CHASE_SLICE,
      copy_time: Duration::from_secs(1),
      load_time: Duration::from_secs(2),
      run_time: Duration::from_secs(2),
      losing_after: Duration::from_millis(250),
      max_blocks: 1 << 16,
      keep_bytes: 64 << 20,
      margin: (1.25, 2.0),
      leap_frames: 8,
      leap: (4, 4),
      behind: (2, 64),
    }
  }
}

/// The GPU's kernels and epochs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gpu {
  /// the active tile, `(groups, rows, generations per dispatch k)`, in place of the first of the
  /// measured shapes the device fits; `None`: those (or `GHL_TILE_SHAPE`)
  pub tile_shape: Option<(u32, u32, u32)>,
  /// a second active-tile kernel of 12 generations where the first runs 16 (signals of period 6
  /// or 12): true
  pub k12: bool,
  /// the GPU tries its other kernel variants on long runs: true
  pub variant_trials: bool,
  /// the plain kernel is among them once this share of the active tiles changes: 0.9
  pub plain_share: f64,
  /// a trial needs epochs of this many generations: 64
  pub trial_min_generations: u64,
  /// a variant wins its trial at this share of the best one's time: 0.9
  pub trial_win: f64,
  /// epochs between trials, doubled after each lost one, within: 2 to 64
  pub trial_gap: (u32, u32),
  /// the first epoch in generations, after each upload as well; `None`: 1,024 at first and 32 k
  /// after an upload
  pub epoch_start: Option<u64>,
  /// the grid grows when a cell is this many generations from its edge: 512
  pub grow_at: u64,
  /// an epoch doubles when it took less than the target (`Config::epoch_target`) divided by this,
  /// and halves when it took more than the target times this: 2
  pub epoch_band: f64,
  /// the longest epoch in generations: 2^16
  pub epoch_max: u64,
  /// dispatches of the active-tile kernel recorded in one compute pass (as many uniform records):
  /// 1,024
  pub max_dispatches: u64,
  /// active tiles from which the scan lists them for an indirect dispatch: 256 (or
  /// `GHL_LIST_FROM`)
  pub list_from: Option<u32>,
  /// sweeps per memo burst at first: 8
  pub memo_burst: u32,
}

impl Default for Gpu {
  fn default() -> Self {
    Gpu {
      tile_shape: None,
      k12: true,
      variant_trials: true,
      plain_share: 0.9,
      trial_min_generations: 64,
      trial_win: 0.9,
      trial_gap: (2, 64),
      epoch_start: None,
      grow_at: 512,
      epoch_band: 2.0,
      epoch_max: 1 << 16,
      max_dispatches: 1024,
      list_from: None,
      memo_burst: 8,
    }
  }
}

/// What content plain cells take.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plain {
  /// the census of the content counts up to this many places: 2^18
  pub census_places: u64,
  /// content is the tiles' where it has at most this many places or this share of distinct ones:
  /// 256, 1/4
  pub distinct: (u64, f64),
  /// plain cells take content that starts at this share of the memory limit or less: 1/8
  pub start_share: f64,
  /// and give it up at this share: 1/4
  pub give_up_share: f64,
  /// the events' cells (a rectangle) at most: 2^24 at the start, 2^25 at most
  pub events_cells: (u64, u64),
  /// active tiles times bit-planes from which a generation of the tiles is split among threads:
  /// 128
  pub par_min: usize,
}

impl Default for Plain {
  fn default() -> Self {
    Plain { census_places: 1 << 18, distinct: (256, 0.25), start_share: 1.0 / 8.0, give_up_share: 0.25, events_cells: (1 << 24, 1 << 25), par_min: 128 }
  }
}

/// Where the CPU's lookups use the LUT and where the rule's tree (`FormChoice::Lut` and
/// `RuleTree` set one of them whatever its size).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lookups {
  /// the recursion's floor windows use the LUT up to this many entries: 2^16 (one in the cache)
  pub floor_lut: usize,
  /// the events use it up to: 2^22
  pub events_lut: usize,
}

impl Default for Lookups {
  fn default() -> Self {
    Lookups { floor_lut: 1 << 16, events_lut: 1 << 22 }
  }
}

/// The base tile, log2 of its side, where `Config::base_tile_log2` does not set it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tiles {
  /// a rule the CPU runs on a network: from the cost model's rho (Table II), within: 3 to 6
  pub network: (u32, u32),
  /// a rule the CPU runs on lookups: 1 (Golly's choice for rule tables; 2 for a rule whose
  /// generations alternate)
  pub lookups: u32,
}

impl Default for Tiles {
  fn default() -> Self {
    Tiles { network: (3, 6), lookups: 1 }
  }
}

/// The host's memory and threads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Memory {
  /// a step of the recursion may create nodes up to this share of the memory limit (bytes of a
  /// node, about): 1/48
  pub node_share: f64,
  /// steps of more generations than 2^this are budgeted: 10
  pub unbudgeted_k: u32,
  /// nodes a step may create on one thread before it goes on on several: 200,000 (a step that is
  /// done sooner, as most are once the memo knows the universe, never starts a thread)
  pub threads_after: u64,
  /// and only where the universe spreads over this many nodes at the fork level: 16
  pub threads_spread: u64,
  /// a reclaim keeps the memory under this share of the limit at least: 1/8
  pub reclaim_share: f64,
}

impl Default for Memory {
  fn default() -> Self {
    Memory { node_share: 1.0 / 48.0, unbudgeted_k: 10, threads_after: 200_000, threads_spread: 16, reclaim_share: 1.0 / 8.0 }
  }
}

/// The cost model's rates and the cycle detection.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Costs {
  /// the scheduler's rates in place of the paper's or the calibrated ones (`Rates::paper`,
  /// `Config::calibrate`); `None`: those
  pub rates: Option<Rates>,
  /// the GPU looks for cycles on grids of at most this many tiles: 2^16
  pub gpu_cycle_tiles: Option<u64>,
  /// the cycle detector forgets the states it saw past this many: 2^16
  pub cycle_states: Option<usize>,
  /// an engine that lost a timed epoch is timed again after this many epochs, doubled each time,
  /// within: 2 to 256 (Algorithm 1's racer)
  pub racer_backoff: Option<(u64, u64)>,
}

impl Default for Tuning {
  fn default() -> Self {
    Tuning {
      racers: Racers::ALL,
      plain_cells: PlainCells::Auto,
      race: Race::default(),
      pin: Pin::default(),
      budget: Budget::default(),
      chase: Chase::default(),
      gpu: Gpu::default(),
      plain: Plain::default(),
      lookups: Lookups::default(),
      tiles: Tiles::default(),
      memory: Memory::default(),
      costs: Costs::default(),
    }
  }
}

impl Tuning {
  /// The values checked against the bounds of correctness and sense.
  ///
  /// # Errors
  ///
  /// `Error::Config` naming the first value out of its bounds.
  pub fn validate(&self) -> Result<()> {
    let bad = |what: &str| Err(Error::Config(format!("tuning: {what}")));
    let share = |x: f64| x > 0.0 && x <= 1.0;
    let r = &self.race;
    if r.gpu_generations.0 > r.gpu_generations.1 {
      return bad("race.gpu_generations: first above last");
    }
    if r.plain_start.is_nan() || r.plain_start <= 0.0 || !share(r.eager_known) || r.incumbent_margin < 1.0 || !share(r.challenger_share) {
      return bad("race: plain_start > 0, eager_known and challenger_share within (0, 1], incumbent_margin >= 1");
    }
    let p = &self.pin;
    if p.hold.0 > p.hold.1 || p.strikes == 0 || p.off_pace <= 1.0 || !share(p.pace_weight) || !share(p.too_large) {
      return bad("pin: hold in order, strikes >= 1, off_pace > 1, pace_weight and too_large within (0, 1]");
    }
    let b = &self.budget;
    let band = |x: (f64, f64)| share(x.0) && share(x.1) && x.0 < x.1;
    if b.look_hold.0 > b.look_hold.1 || b.long_hold.0 > b.long_hold.1 || !band(b.stride_band) || !band(b.stride_band_gpu) || !share(b.fill) || !share(b.look_strikes.1) || b.max_pace_log2 > 62 {
      return bad("budget: holds in order, stride bands within (0, 1] and in order, fill within (0, 1], max_pace_log2 <= 62");
    }
    let c = &self.chase;
    if c.margin.0 < 1.0 || c.margin.1 < 1.0 || c.leap_frames == 0 {
      return bad("chase: margins >= 1, leap_frames >= 1");
    }
    let g = &self.gpu;
    if g.tile_shape.is_some_and(|s| s.0 == 0 || s.1 == 0 || s.2 == 0) || !share(g.plain_share) || !share(g.trial_win) || g.trial_gap.0 == 0 || g.trial_gap.0 > g.trial_gap.1 || g.max_dispatches == 0 || g.memo_burst == 0 || g.epoch_band <= 1.0 || g.epoch_max == 0 {
      return bad("gpu: tile shape nonzero, shares within (0, 1], trial_gap from 1 and in order, max_dispatches, memo_burst and epoch_max >= 1, epoch_band > 1");
    }
    if c.leap.1 == 0 || c.behind.0 == 0 {
      return bad("chase: leap growth and behind factor >= 1");
    }
    if self.costs.racer_backoff.is_some_and(|b| b.0 == 0 || b.0 > b.1) || self.costs.cycle_states == Some(0) {
      return bad("costs: racer_backoff from 1 and in order, cycle_states >= 1");
    }
    let pl = &self.plain;
    if !share(pl.start_share) || !share(pl.give_up_share) || pl.start_share > pl.give_up_share || !share(pl.distinct.1) || pl.events_cells.0 > pl.events_cells.1 || pl.par_min == 0 {
      return bad("plain: shares within (0, 1], start_share <= give_up_share, events_cells in order, par_min >= 1");
    }
    let t = &self.tiles;
    if !(1..=6).contains(&t.lookups) || !(1..=6).contains(&t.network.0) || !(1..=6).contains(&t.network.1) || t.network.0 > t.network.1 {
      return bad("tiles: base tiles of 2x2 to 64x64 cells (log2 1 to 6), network range in order");
    }
    let m = &self.memory;
    if !share(m.node_share) || !share(m.reclaim_share) {
      return bad("memory: shares within (0, 1]");
    }
    Ok(())
  }
}
