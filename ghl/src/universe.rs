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
  tuning::{PlainCells, Tuning},
  Error, Result,
};

/// Races in the background ([`chase::Chases`]): a child of this module, for the engines' fields.
#[path = "chase.rs"]
mod chase;
pub use chase::CHASE_SLICE;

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
  /// where the rule's gate network computes it, on the CPU and on the GPU; `None`: where it was
  /// measured to outrun the platform's lookups ([`crate::rule::Network::platforms`],
  /// [`Rule::forms`]). A rule without a network ignores it; `cpu_form` and `gpu_form` take
  /// precedence
  pub network_on: Option<crate::rule::Platforms>,
  /// the form that computes the rule on the CPU (network, adder tree, LUT, rule tree), in place of
  /// the default measured for it ([`Rule::forms`] says which it is and who chose it); a form the
  /// rule does not have is an error when the universe is made
  pub cpu_form: Option<crate::rule::FormChoice>,
  /// the same on the GPU
  pub gpu_form: Option<crate::rule::FormChoice>,
  /// every threshold and heuristic the engine decides by ([`crate::tuning`]): which engines race
  /// and the races' thresholds, the pins, the runs within a time budget, the chases, the GPU's
  /// kernels and epochs, what plain cells take, the lookups, the base tile, the host's memory and
  /// threads, the cost model's rates; the defaults are the values measured on this machine, and
  /// the universe checks them against the bounds of correctness when it is made
  pub tuning: Tuning,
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
      network_on: None,
      cpu_form: None,
      gpu_form: None,
      tuning: Tuning::default(),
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

/// A state kept for a rewind: the root of its quadtree and its generation. The nodes under it are
/// kept through every reclaim.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mark {
  root: Root,
  generation: u64,
  serial: u64,
}

/// The serial of the mark that keeps the host's last state while a GPU is attached
/// ([`Core::note_host`]); the snapshots' serials begin at 1.
const ANCHOR: u64 = 0;

/// A kept state of a universe ([`Universe::snapshot`]): a handle, cheap to copy. The state itself
/// stays in the universe's quadtree, where it shares every node with the states around it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Snapshot {
  slot: u32,
  serial: u64,
  /// the generation of the kept state
  pub generation: u64,
}

/// Ends the step a universe is in from another thread ([`Universe::interrupt`]): the recursion
/// gives up its step and the universe stays at the generation before it, plain cells stop after
/// the generation they are in. What was memoized stays. The flag is taken down when the call
/// returns, so raising it while nothing runs ends the next call at once.
#[derive(Clone, Debug)]
pub struct Interrupt(Arc<std::sync::atomic::AtomicBool>);

impl Interrupt {
  pub fn raise(&self) {
    self.0.store(true, std::sync::atomic::Ordering::SeqCst);
  }
  pub fn clear(&self) {
    self.0.store(false, std::sync::atomic::Ordering::SeqCst);
  }
  pub fn is_raised(&self) -> bool {
    self.0.load(std::sync::atomic::Ordering::SeqCst)
  }
}

/// A thread that raises a universe's interrupt at a deadline: what keeps a run within a time
/// budget when a stride turns out long. It sleeps in slices of a millisecond while a deadline is
/// set and is parked otherwise.
struct Watch {
  /// the deadline, and whether it passed and the interrupt was raised for it
  state: std::sync::Mutex<(Option<Instant>, bool)>,
  quit: std::sync::atomic::AtomicBool,
  thread: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Watch {
  fn new(flag: Arc<std::sync::atomic::AtomicBool>) -> Arc<Watch> {
    use std::sync::atomic::Ordering::SeqCst;
    let w = Arc::new(Watch { state: std::sync::Mutex::new((None, false)), quit: std::sync::atomic::AtomicBool::new(false), thread: std::sync::Mutex::new(None) });
    let me = w.clone();
    let handle = std::thread::Builder::new().name("ghl-watch".into()).spawn(move || loop {
      if me.quit.load(SeqCst) {
        return;
      }
      let wait = {
        let mut st = me.state.lock().unwrap();
        match st.0 {
          None => None,
          Some(d) => {
            let now = Instant::now();
            if now >= d {
              flag.store(true, SeqCst);
              *st = (None, true);
              None
            } else {
              Some((d - now).min(Duration::from_millis(1)))
            }
          }
        }
      };
      match wait {
        Some(d) => std::thread::sleep(d),
        None => std::thread::park(),
      }
    });
    *w.thread.lock().unwrap() = handle.ok();
    w
  }
  /// Raise the interrupt at `deadline`, unless [`Watch::disarm`] comes first.
  fn arm(&self, deadline: Instant) {
    *self.state.lock().unwrap() = (Some(deadline), false);
    if let Some(t) = self.thread.lock().unwrap().as_ref() {
      t.thread().unpark();
    }
  }
  /// No deadline any more; `true` when the last one passed and the interrupt was raised for it.
  fn disarm(&self) -> bool {
    let mut st = self.state.lock().unwrap();
    let fired = st.1;
    *st = (None, false);
    fired
  }
}

impl Drop for Universe {
  fn drop(&mut self) {
    // the challengers of a chase stop, and their threads with them
    if let Ok(mut c) = self.core.write() {
      c.chase_end();
    }
    if let Some(w) = self.watch.take() {
      w.quit.store(true, std::sync::atomic::Ordering::SeqCst);
      if let Some(t) = w.thread.lock().unwrap().take() {
        t.thread().unpark();
        let _ = t.join();
      }
    }
  }
}

/// `GHL_TRACE` is set: the strides of a run and the parts of a race say on stderr how long they took.
pub(crate) fn tracing() -> bool {
  static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
  *ON.get_or_init(|| std::env::var_os("GHL_TRACE").is_some())
}

/// Milliseconds since the first traced line, for the traces' lines.
pub(crate) fn trace_ms() -> f64 {
  static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
  T0.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
}


/// The generations a run within a time budget that has no end of its own is given
/// ([`Universe::step_for`]): more than any run reaches.
const UNENDING: u64 = u64::MAX >> 2;


/// The engine a run of many strides stays with ([`Universe::advance`]), so that the state is not
/// carried from one engine's structures to another's between two strides.
#[derive(Clone, Copy, Debug)]
struct Pin {
  engine: EngineKind,
  /// the stride (log2) the engine was chosen at
  k: u32,
  /// when it was chosen, and for how long it stays without another duel
  since: Instant,
  hold: Duration,
  /// its generations per second in strides of each length (log2): the first such stride's,
  /// followed slowly since (0: none yet)
  seen: [f32; 32],
  /// strides in a row that ran twice as fast, or half as fast, as strides of their length had
  /// (`Tuning::pin.strikes` of them: its pace changed; one stride's time says little on a busy
  /// machine)
  strikes: u32,
  /// the generations it ran since it was chosen and the time its strides took, the slow ones
  /// with the others (a grid made larger, a step given up): what a race measures it against
  ran: u64,
  busy: Duration,
  /// the fewest seconds a generation took it in a stride of its stay that was long enough to
  /// time (infinite: none yet): what it can do, which a busy machine's moments do not change
  best: f64,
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

/// A reclaim of the host's memo done in parts, between the strides of a run within a time budget.
struct ReclaimJob {
  job: cpu::reclaim::Job,
  /// the results of the nodes that are kept are kept as well (a second pass drops them)
  keep_results: bool,
  began: Instant,
  spent: Duration,
  turns: u32,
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
  /// what [`Universe::colours`] keeps from frame to frame
  blocks: crate::blocks::Scratch,
  /// the view whose generations are counted, since when, and whether an edit came between
  /// ([`Universe::blend_begin`])
  blend: Option<(Rect, u64, bool)>,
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
  /// the states kept for a rewind, by the slot of their handle
  marks: Vec<Option<Mark>>,
  mark_serial: u64,
  /// set from another thread to end the step in progress (the hub's flag)
  interrupt: Arc<std::sync::atomic::AtomicBool>,
  /// the engine a run of strides stays with, and the stride (log2) of a run within a time budget
  pin: Option<Pin>,
  pace_k: u32,
  /// how long the last duel's winner stays chosen; doubles while the same engine wins again
  pin_hold: Duration,
  last_pin: Option<EngineKind>,
  /// what the last duel of a stride cost before anybody ran (the state's way to the engines that
  /// did not hold it), and when the stride that holds one began
  race_cost: Duration,
  race_began: Option<Instant>,
  /// the next stride that can hold a duel holds one ([`Universe::race_again`])
  race_now: bool,
  /// the longest a race of the engine stayed with may hold a stride up before anybody runs
  /// ([`Universe::set_race_pause`]); while such a race is prepared, when that time is over; and
  /// whether the state's way to another engine was given up for it
  race_pause: Duration,
  race_until: Option<Instant>,
  race_gave_up: bool,
  /// the engines that ran in the last duel
  race_sides: u32,
  /// the engine a race in progress is held against ([`Core::stride`]), and the seconds the
  /// race's stride takes at the pace of that engine's whole time (0: no such pace yet)
  race_incumbent: Option<EngineKind>,
  race_par: f64,
  /// the size of plain cells' state ([`Core::plain_size`]) when its way to the quadtree was last
  /// given up for the pause: no race is tried from a state as large
  gave_up_at: Option<usize>,
  /// the stride in progress is a look of a run within a time budget ([`Core::run_for`])
  looking: bool,
  /// the last race was the recursion's alone (the content is not for plain cells); since when
  /// the recursion's strides end at their deadline with nothing run; and whether the next race
  /// of a linear engine is held at sixteen times its stride ([`Core::run_for`])
  host_alone: bool,
  host_stalled: Option<Instant>,
  /// when a linear engine is next raced at sixteen times its stride, how long that waits after
  /// a long race the recursion did not win, and whether the stride in progress is such a race
  long_at: Option<Instant>,
  long_hold: Duration,
  long_now: bool,
  /// a stride is in progress ([`Core::stride`]), and the population its samples carry: the last
  /// count and when it was made
  striding: bool,
  /// a run within a time budget is in progress ([`Core::run_for`]): the memo is reclaimed in parts
  slicing: bool,
  /// some table of the host's memo is to be made larger ahead of need, in parts between strides
  /// ([`crate::cpu::Engine::grow_turn`])
  grow_due: bool,
  /// the reclaim in parts under way ([`Core::reclaim_turn`]), and the bytes the host held after
  /// the last reclaim
  reclaim_job: Option<ReclaimJob>,
  held_after_reclaim: u64,
  reclaims_in_parts: u64,
  sample_pop: std::sync::Mutex<(u64, Option<Instant>)>,
  races: crate::query::Races,
  /// plain cells that ran alone stopped because they outgrew what they are for
  plain_outgrown: bool,
  /// seconds a generation took in the last strides of a run within a time budget (0: unknown)
  pace_gen: f64,
  /// when such a run next looks for a faster engine with a duel-sized stride (`None`: when no
  /// engine is stayed with), and how long it waits after a look that found none
  look_at: Option<Instant>,
  look_hold: Duration,
  /// the seconds a generation took before a look found the engine now stayed with (0: it was not
  /// found by a look), and strides in a row in which it was no faster
  look_base: f64,
  look_strikes: u32,
  /// the race in the background in progress, and the engines of its challengers that are still
  /// on their way back ([`chase`])
  chase: chase::Chases,
  #[cfg(feature = "gpu")]
  pub(crate) gpu: Option<crate::gpu::GpuCore>,
}

/// A universe of one rule.
pub struct Universe {
  core: Arc<RwLock<Core>>,
  hub: Arc<Hub>,
  /// the deadline of runs within a time budget, once one was made
  watch: Option<Arc<Watch>>,
}

/// The class of the kernel that computes `rule` on the GPU (`gpu`) or on the CPU, by its form
/// there ([`Rule::forms`]; without the count of gates, which builds an adder tree: the step
/// reports ask it every epoch).
fn kernel_class(rule: &Rule, gpu: bool) -> KernelClass {
  let p = if gpu { crate::rule::Platform::Gpu } else { crate::rule::Platform::Cpu };
  match (rule.form_on(p, |_| 0), rule.life_like_masks()) {
    (crate::rule::Form::Network { .. }, Some(_)) => KernelClass::LifeLike,
    (crate::rule::Form::Network { .. }, None) => KernelClass::Circuit,
    (crate::rule::Form::Lut, _) => KernelClass::Lut,
    (crate::rule::Form::RuleTree, _) => KernelClass::Tree,
  }
}

/// The paper's rates for `rule`: the GPU's by its form on the GPU, the host's by its form on the
/// CPU.
fn paper_rates(rule: &Rule) -> Rates {
  Rates { host_r_b: Rates::paper(kernel_class(rule, false)).host_r_b, ..Rates::paper(kernel_class(rule, true)) }
}

/// `rule` with its network on the platforms `config` names, where it names them.
fn rule_for(rule: Rule, config: &Config) -> Result<Rule> {
  let rule = match config.network_on {
    Some(on) => rule.with_network_on(on),
    None => rule,
  };
  if config.cpu_form.is_some() || config.gpu_form.is_some() {
    return rule.with_forms(config.cpu_form, config.gpu_form);
  }
  Ok(rule)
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
    config.tuning.validate()?;
    let rule = rule_for(rule, &config)?;
    let mut rates = paper_rates(&rule);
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
    // the caller's rates over the paper's and the calibrated ones
    if let Some(r) = &config.tuning.costs.rates {
      rates = r.clone();
    }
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
    config.tuning.validate()?;
    let rule = rule_for(rule, &config)?;
    let rates = config.tuning.costs.rates.clone().unwrap_or_else(|| paper_rates(&rule));
    Universe::assemble(rule, config, rates, (Vec::new(), Vec::new(), String::new()), false)
  }

  fn assemble(rule: Rule, config: Config, rates: Rates, extra: (Vec<(String, f64)>, Vec<(u64, f64)>, String), has_gpu: bool) -> Result<Universe> {
    let class = kernel_class(&rule, has_gpu);
    // a rule the CPU runs on its LUT or tree is stepped cell by cell: on base tiles of 2×2 cells
    // (Golly's choice for such rules), so that the LUT is asked once per distinct 4×4 window and
    // everything larger is memoized. That is a rule without a gate network, and one whose network
    // lost to those lookups on the CPU (`Network::platforms`: a network compiled at run time, which
    // the CPU interprets, and the embedded networks measured slower there); a network that won
    // runs compiled on 8×8 tiles and up and on the CPU's tiles of plain cells
    let cpu_network = matches!(rule.cpu_use(), crate::rule::Use::Network | crate::rule::Use::Adder);
    let tt = config.tuning.tiles;
    let mut a = config.base_tile_log2.unwrap_or_else(|| if cpu_network { rates.base_tile_log2().clamp(tt.network.0, tt.network.1) } else { tt.lookups });
    if rule.alternates() {
      a = a.max(2);
    }
    if !(1..=6).contains(&a) {
      return Err(Error::Config(format!("base tiles of 2x2 to 64x64 cells, not 2^{a}")));
    }
    let racing: Vec<Regime> = if has_gpu && config.tuning.racers.gpu { vec![Regime::HostRecursion, Regime::SharedTile, Regime::PlainCells] } else { vec![Regime::HostRecursion] };
    let mut sched = Scheduler::new(rates.clone(), class, a, &racing, config.controller);
    if let Some(b) = config.tuning.costs.racer_backoff {
      sched.racer = crate::sched::Racer::with_backoff(&racing, b);
    }
    if let Some(n) = config.tuning.costs.cycle_states {
      sched.cycles.cap = n;
    }
    if let Some(k) = config.host_step_log2 {
      sched.host_step_log2 = k;
    }
    if let Some(k) = config.step_log2 {
      sched.step.step_log2 = k;
    }
    let k0 = sched.host_step_log2 as usize;
    let mut host = Engine::new(&rule, a as usize, k0);
    host.set_floor_lut(config.tuning.lookups.floor_lut);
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
    // nor do lookups pay on the CPU's tiles: their plain cells are events
    let plain = config.tuning.plain_cells;
    let pin_hold = config.tuning.pin.hold.0;
    let (look_hold, long_hold) = (config.tuning.budget.look_hold.0, config.tuning.budget.long_hold.0);
    #[cfg(target_arch = "x86_64")]
    let tiles = if a <= 6 && config.align_log2 >= a && (cpu_network || plain == PlainCells::Tiles) && matches!(plain, PlainCells::Auto | PlainCells::Tiles) { cpu::tiles::Tiles::new(&rule) } else { None };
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
      blocks: Default::default(),
      blend: None,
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
      marks: Vec::new(),
      mark_serial: 0,
      interrupt: hub.interrupt.clone(),
      pin: None,
      pace_k: 0,
      pin_hold,
      last_pin: None,
      race_cost: Duration::ZERO,
      race_began: None,
      race_now: false,
      race_pause: Duration::from_millis(8),
      race_until: None,
      race_gave_up: false,
      race_sides: 0,
      race_incumbent: None,
      race_par: 0.0,
      gave_up_at: None,
      looking: false,
      host_alone: false,
      host_stalled: None,
      long_at: None,
      long_hold,
      long_now: false,
      striding: false,
      slicing: false,
      grow_due: false,
      reclaim_job: None,
      held_after_reclaim: 0,
      reclaims_in_parts: 0,
      sample_pop: std::sync::Mutex::new((0, None)),
      races: Default::default(),
      plain_outgrown: false,
      pace_gen: 0.0,
      look_at: None,
      look_hold,
      look_base: 0.0,
      look_strikes: 0,
      chase: Default::default(),
      #[cfg(feature = "gpu")]
      gpu: None,
    };
    #[cfg(target_arch = "x86_64")]
    let events = match plain {
      PlainCells::Auto => tiles.is_none() && !cpu_network,
      PlainCells::Tiles => tiles.is_none(),
      PlainCells::Events => true,
      PlainCells::Off => false,
    };
    #[cfg(target_arch = "x86_64")]
    let tiles = tiles.map(|mut t| {
      t.set_par_min(core.config.tuning.plain.par_min);
      t
    });
    #[cfg(target_arch = "x86_64")]
    let sparse = if events { cpu::sparse::Sparse::new(&core.rule) } else { None }.map(|mut e| {
      e.set_lut_max(core.config.tuning.lookups.events_lut);
      e
    });
    #[cfg(target_arch = "x86_64")]
    let core = Core { sparse, tiles, ..core };
    Ok(Universe { core: Arc::new(RwLock::new(core)), hub, watch: None })
  }

  /// The core to read from, its quadtree current: a state the tiles are ahead with is brought
  /// over first (and a GPU whose device is known to be lost is given up, [`Core::settle_gpu`]).
  fn core(&self) -> std::sync::RwLockReadGuard<'_, Core> {
    {
      let c = self.core.read().unwrap();
      if !c.tiles_ahead && !c.gpu_lost() {
        return c;
      }
    }
    {
      let mut c = self.core.write().unwrap();
      c.settle_gpu();
      c.sync_host();
    }
    self.core.read().unwrap()
  }
  fn core_mut(&mut self) -> std::sync::RwLockWriteGuard<'_, Core> {
    let mut c = self.core.write().unwrap();
    c.settle_gpu();
    c
  }

  /// The core as it is, for what does not depend on where the state lies.
  fn peek(&self) -> std::sync::RwLockReadGuard<'_, Core> {
    self.core.read().unwrap()
  }

  /// The core as it is, a GPU whose device is known to be lost given up first.
  fn settled(&self) -> std::sync::RwLockReadGuard<'_, Core> {
    {
      let c = self.core.read().unwrap();
      if !c.gpu_lost() {
        return c;
      }
    }
    self.core.write().unwrap().settle_gpu();
    self.core.read().unwrap()
  }

  /// `f` of the core, `sync`: with its quadtree current ([`Universe::core`]), else as it is. A
  /// read that finds the GPU's device lost (its read-backs failed) is made again by the host,
  /// once the universe went on there.
  fn ask<R>(&self, sync: bool, mut f: impl FnMut(&Core) -> R) -> R {
    {
      let c = if sync { self.core() } else { self.settled() };
      let r = f(&c);
      if !c.gpu_lost() {
        return r;
      }
    }
    self.core.write().unwrap().settle_gpu();
    let c = if sync { self.core() } else { self.settled() };
    f(&c)
  }

  pub fn rule(&self) -> Rule {
    self.peek().rule.clone()
  }
  pub fn config(&self) -> Config {
    self.peek().config.clone()
  }
  /// The base tile's side, log2.
  pub fn base_tile_log2(&self) -> u32 {
    self.peek().host.a as u32
  }
  pub fn has_gpu(&self) -> bool {
    #[cfg(feature = "gpu")]
    {
      // (its engines may be out on a chase; a lost device's are given up)
      let c = self.settled();
      c.gpu.is_some() || c.gpu_out()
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
    c.chase_end();
    c.sync_host();
    c.load(pattern, origin)?;
    c.after_edit(&hub);
    Ok(())
  }

  /// Set cells: `((x, y), state)`. An edit costs the cells it sets: where plain cells hold the
  /// state it is made in their tiles (the ones around it are stepped in full for two generations,
  /// no other), else in the quadtree, whose untouched nodes keep their IDs and their results.
  pub fn set_cells(&mut self, cells: &[((i64, i64), u8)]) {
    let hub = self.hub.clone();
    let mut c = self.core_mut();
    c.edit(cells, &hub);
  }

  /// Empty the rectangle.
  pub fn clear_rect(&mut self, rect: Rect) {
    let mut live = vec![0u8; rect.area() as usize];
    self.read_region(rect, &mut live);
    let cells: Vec<((i64, i64), u8)> = live.iter().enumerate().filter(|(_, &s)| s != 0).map(|(i, _)| ((rect.x + (i as u64 % rect.w) as i64, rect.y + (i as u64 / rect.w) as i64), 0)).collect();
    self.set_cells(&cells);
  }

  /// Remove every cell and start again at generation 0.
  pub fn clear(&mut self) {
    let hub = self.hub.clone();
    let mut c = self.core_mut();
    c.chase_end();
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

  /// Advance exactly `generations` generations, unless the universe's [`Interrupt`] is raised
  /// meanwhile (the report then says how far it came).
  pub fn step(&mut self, generations: u64) -> StepReport {
    let hub = self.hub.clone();
    let mut c = self.core_mut();
    // (a duel per call: every engine at home)
    c.chase_end();
    let mut rep = c.run(generations, None, &hub);
    rep.interrupted = rep.generations < generations;
    hub.interrupt.store(false, std::sync::atomic::Ordering::SeqCst);
    rep
  }

  /// Advance `generations` generations as one stride of a run of many: a frame of a session, a
  /// slice of a time budget. Unlike [`Universe::step`], which holds a duel of the engines on every
  /// call of 64 generations and more, a stride goes to the engine that won the last duel, alone
  /// and from the state it holds. Since content changes as it runs, that engine is raced again
  /// when its time is over (a second at first, twice as long each time the same engine wins
  /// again, sixteen seconds at most) and when its pace changed (four strides in a row twice as
  /// fast or half as fast as strides of their length had been). Such a race holds no stride up:
  /// it is a chase in the background, the engine stayed with running on while the state of one
  /// generation goes to the others and they run after it on threads of their own, one of them
  /// taking its place when it stands at the generation a stride ended at, faster
  /// ([`CHASE_SLICE`] is the most a chase's own work takes of a stride). A power of two serves the
  /// recursion best. The result is the same cell for cell; an [`Interrupt`] ends it early.
  pub fn advance(&mut self, generations: u64) -> StepReport {
    let hub = self.hub.clone();
    let mut c = self.core_mut();
    c.chase_tend();
    let mut rep = StepReport::default();
    let t0 = Instant::now();
    let mut left = generations;
    while left > 0 {
      // powers of two, the largest first
      let r = c.stride(1u64 << log2_floor(left), &hub);
      for (e, et) in &r.by_engine {
        rep.add(*e, et.generations, et.cell_updates, et.wall);
      }
      rep.epochs += r.epochs;
      if r.interrupted || r.generations == 0 {
        break;
      }
      left -= r.generations.min(left);
    }
    rep.wall = t0.elapsed();
    rep.generation = c.generation;
    rep.interrupted = rep.generations < generations;
    hub.interrupt.store(false, std::sync::atomic::Ordering::SeqCst);
    rep
  }

  /// Advance by strides until `budget` is spent; the report says how far. The strides are powers
  /// of two of generations (2^30 at most) that adapt to the budget from call to call, and they
  /// stay with the engine of the last duel as those of [`Universe::advance`] do; where the pace
  /// is below a duel's 64 generations, a stride of 64 is run as a duel now and then all the same,
  /// so that the recursion and the GPU are found where they are the faster. A stride still
  /// running when the budget is over by half is interrupted: plain cells stop after the generation
  /// they are in, the recursion gives its step up (what it memoized stays, and the next strides
  /// are shorter); only a stride of a single generation always runs to its end, so that a universe
  /// too large for the budget still advances. A cycle that was detected is not skipped here:
  /// within a time budget it would be skipped without end.
  pub fn step_for(&mut self, budget: Duration) -> StepReport {
    self.step_within(budget, UNENDING)
  }

  /// [`Universe::step_for`] that stops after `generations` at the latest: what a paced run that
  /// fell behind uses to catch up, and a session's step to show how far it is, a frame's time at a
  /// time. Its strides grow up to what is left, beyond the 2^30 generations of `step_for`'s.
  pub fn step_within(&mut self, budget: Duration, generations: u64) -> StepReport {
    let hub = self.hub.clone();
    let watch = self.watch.get_or_insert_with(|| Watch::new(hub.interrupt.clone())).clone();
    let mut c = self.core.write().unwrap();
    #[cfg(target_arch = "x86_64")]
    let rep = if c.cpu_bulk() {
      c.chase_tend();
      c.run_for(budget, generations, &hub, &watch)
    } else {
      c.run(generations, Some(budget), &hub)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let rep = c.run(generations, Some(budget), &hub);
    watch.disarm();
    hub.interrupt.store(false, std::sync::atomic::Ordering::SeqCst);
    rep
  }

  /// The longest a race held in a stride may hold it up before anybody runs (8 ms unless set; a
  /// session sets a frame of its display, 8 ms at the least). The races of an engine stayed with
  /// are chases, held in the background, and hold no stride up for longer than [`CHASE_SLICE`]
  /// whatever this says; what is left for it is the state's way to the engines of a race held in
  /// a stride with a fixed regime. `Duration::MAX`: no limit.
  pub fn set_race_pause(&mut self, pause: Duration) {
    let mut c = self.core_mut();
    c.race_pause = pause.min(Duration::from_secs(3600));
    c.gave_up_at = None;
  }

  /// Have the engine stayed with raced at the next stride, as if its time were over: in the
  /// background, unlike [`Universe::race_again`] (once the last race rested as long as it took).
  /// What a front end calls when the
  /// strides' length changes at once (another speed): the engine for long strides is seldom the
  /// one for single generations.
  pub fn race_soon(&mut self) {
    if let Some(p) = self.core_mut().pin.as_mut() {
      p.hold = Duration::ZERO;
    }
  }

  /// The races held so far among the engines of a run of strides.
  pub fn races(&self) -> crate::query::Races {
    self.peek().races
  }

  /// A race is being held in the background: the engine stayed with runs on while others chase it
  /// ([`Universe::advance`]).
  pub fn chasing(&self) -> bool {
    self.peek().chasing()
  }

  /// Have the next stride of 64 generations or more hold a duel of the engines, whoever is
  /// stayed with and however lately it won. Strides do so by themselves as the content changes
  /// (see [`Universe::advance`]); this is for a front end that knows better, and for tests.
  pub fn race_again(&mut self) {
    self.core_mut().race_now = true;
  }

  /// Get ready for single generations: where the content is for plain cells, bring the state
  /// into their tiles now, which the first small step would otherwise do (at the cost of the
  /// universe, once). A front end calls this while nothing else is asked of the universe: after a
  /// load, after a rewind.
  pub fn warm(&mut self) {
    #[cfg(target_arch = "x86_64")]
    {
      let mut c = self.core_mut();
      if !c.cpu_bulk() || c.config.regime == Some(Regime::HostRecursion) || c.tiles_ahead {
        return;
      }
      #[cfg(feature = "gpu")]
      if c.gpu.as_ref().is_some_and(|g| g.holds_state()) {
        return;
      }
      if c.root.level < c.min_level() {
        let root = c.root;
        c.root = c.normalise(root);
      }
      if c.tiles_eligible() {
        c.tiles_load();
      }
    }
  }

  /// The handle that ends a step from another thread.
  pub fn interrupt(&self) -> Interrupt {
    Interrupt(self.hub.interrupt.clone())
  }

  // ---- kept states ----------------------------------------------------------------------------

  /// Keep the current state for a later [`Universe::restore`]. The state stays in the quadtree,
  /// sharing its nodes with what comes after it, and through every reclaim; what the engines
  /// memoized is untouched by keeping and by restoring.
  pub fn snapshot(&mut self) -> Snapshot {
    let mut c = self.core_mut();
    c.sync_host();
    c.mark_serial += 1;
    let mark = Mark { root: c.root, generation: c.generation, serial: c.mark_serial };
    let slot = match c.marks.iter().position(|m| m.is_none()) {
      Some(i) => {
        c.marks[i] = Some(mark);
        i
      }
      None => {
        c.marks.push(Some(mark));
        c.marks.len() - 1
      }
    };
    Snapshot { slot: slot as u32, serial: mark.serial, generation: mark.generation }
  }

  /// Go back (or forward) to a kept state and its generation. The memo stays: a run from there
  /// finds every result it learned before.
  pub fn restore(&mut self, snapshot: &Snapshot) -> Result<()> {
    let hub = self.hub.clone();
    let mut c = self.core_mut();
    // (the kept states go along with the recursion's engine when it chases)
    if c.host_out() {
      c.chase_end();
    } else {
      c.chase_stop();
    }
    let Some(mark) = c.marks.get(snapshot.slot as usize).copied().flatten().filter(|m| m.serial == snapshot.serial) else {
      return Err(Error::Config("the snapshot was released, or is another universe's".into()));
    };
    // whatever holds a newer state drops it
    c.tiles_ahead = false;
    c.root = mark.root;
    c.generation = mark.generation;
    c.after_edit(&hub);
    Ok(())
  }

  /// Let go of a kept state: its nodes are reclaimed with the next reclaim, unless the universe
  /// still reaches them.
  pub fn release(&mut self, snapshot: Snapshot) {
    let mut c = self.core_mut();
    if c.host_out() {
      c.chase_end();
    }
    if c.marks.get(snapshot.slot as usize).copied().flatten().is_some_and(|m| m.serial == snapshot.serial) {
      c.marks[snapshot.slot as usize] = None;
    }
  }

  /// The generation of the state (where the GPU's device is known to be lost, of the state the
  /// universe went back to: [`Universe::gpu_error`]).
  pub fn generation(&self) -> u64 {
    self.settled().generation
  }

  // ---- queries --------------------------------------------------------------------------------

  pub fn population(&self) -> u64 {
    self.ask(false, |c| c.population())
  }
  /// The bounding box of the live cells, `None` for an empty universe.
  pub fn bounding_box(&self) -> Option<Rect> {
    self.ask(false, |c| c.bounding_box())
  }
  /// One state per cell of `rect`, row-major, into `out` (`rect.w * rect.h`). Read from whatever
  /// holds the state (the quadtree, the tiles of plain cells, the GPU's grid) at the cost of the
  /// rectangle: nothing is carried over to the quadtree for it.
  pub fn read_region(&self, rect: Rect, out: &mut [u8]) {
    self.ask(false, |c| c.read_region(rect, out))
  }
  /// Live cells per block of `2^level` cells a side, for a zoomed-out view: block `(i, j)` of
  /// `nx × ny`, row-major in `out`, starts at cell `((bx0 + i) << level, (by0 + j) << level)`.
  /// From the tiles of plain cells while they hold the state (their counts are kept from frame to
  /// frame), else from the quadtree, whose nodes know their populations.
  pub fn coverage(&mut self, bx0: i64, by0: i64, level: u32, nx: usize, ny: usize, out: &mut [u32]) {
    self.core_mut().coverage(bx0, by0, level, nx, ny, out)
  }
  /// [`Universe::coverage`] with colours, for a zoomed-out view of a rule of many states: per block,
  /// its live cells into `live` and the mean of their colours into `mean`, RGB9E5 ([`crate::blocks`]),
  /// the colours `palette`'s, one per state in linear light (black for states it does not give). A
  /// block without live cells keeps its `mean`. From whatever holds the state, as `coverage`: the
  /// tiles of plain cells, which keep each tile's colour sum while it does not change, or the
  /// quadtree, which keeps each node's for the palette until it reclaims.
  #[allow(clippy::too_many_arguments)]
  pub fn colours(&mut self, bx0: i64, by0: i64, level: u32, nx: usize, ny: usize, palette: &[[f32; 3]], live: &mut [u32], mean: &mut [u32]) {
    self.core_mut().colours(bx0, by0, level, nx, ny, &crate::blocks::Palette::new(palette), live, mean)
  }
  /// Count the generations of `rect`'s cells from here on ([`crate::blend`]): while plain cells hold
  /// the state, each generation they step notes the cells of `rect` that changed, and
  /// [`Universe::blend_take`] turns these into counts per cell. Edits, loads and a rewind start the
  /// counting again (the take after says [`crate::blend::NoBlend::Edited`]); [`Universe::blend_end`]
  /// ends it.
  pub fn blend_begin(&mut self, rect: Rect) {
    self.core_mut().blend_begin(rect)
  }
  /// The counts of the generations since [`Universe::blend_begin`] or the last take, and the
  /// counting of the next ones from here: for a rule of two states the generations each cell was
  /// live, for more the colours of its states each weighed by the square root of its share, in
  /// `palette` (linear light; the rule's own colours where `None`). `Err` says why there are none:
  /// no generation since, more than [`crate::blend::MAX_BLEND`], or generations that the recursion
  /// or the GPU ran, leaping over the ones between (the counting starts again from here).
  pub fn blend_take(&mut self, palette: Option<&[[f32; 3]]>) -> std::result::Result<crate::blend::Blend, crate::blend::NoBlend> {
    self.core_mut().blend_take(palette)
  }
  /// Stop counting generations.
  pub fn blend_end(&mut self) {
    self.core_mut().blend_end()
  }
  /// The view whose generations are counted ([`Universe::blend_begin`]).
  pub fn blend_rect(&self) -> Option<Rect> {
    self.peek().blend.map(|b| b.0)
  }
  /// [`Universe::population`] from the counts the tiles of plain cells keep, where they hold the
  /// state: only what was stepped since the last call is counted again.
  pub fn population_tracked(&mut self) -> u64 {
    let mut c = self.core_mut();
    #[cfg(target_arch = "x86_64")]
    if c.tiles_ahead {
      if let Some(t) = c.tiles.as_mut() {
        return t.population_cached();
      }
    }
    let n = c.population();
    if !c.gpu_lost() {
      return n;
    }
    c.settle_gpu();
    c.population()
  }
  /// What holds the state now: the engine whose structures a read comes from.
  pub fn holder(&self) -> EngineKind {
    let c = self.settled();
    #[cfg(feature = "gpu")]
    if c.gpu.as_ref().is_some_and(|g| g.holds_state()) {
      return c.last_engine.filter(|e| e.on_gpu()).unwrap_or(EngineKind::GpuSharedTile);
    }
    if c.tiles_ahead {
      EngineKind::HostCells
    } else {
      EngineKind::Host
    }
  }
  /// A summary per tile of side `2^level` on the absolute lattice, row-major over
  /// [`Rect::tiles`].
  pub fn tile_summary(&self, rect: Rect, level: u32, out: &mut [TileSummary]) {
    self.ask(true, |c| c.tile_summary(rect, level, out))
  }
  pub fn fingerprint(&self) -> Fingerprint {
    self.ask(true, |c| c.fingerprint())
  }
  pub fn stats(&self) -> Stats {
    self.ask(true, |c| c.stats())
  }

  // ---- introspection --------------------------------------------------------------------------

  /// The tiles of plain cells that touch `rect`, as the host's engine keeps them: which exist,
  /// which the last generation stepped (and how many of their strips), which the next one steps.
  /// Empty while the recursion or the GPU holds the state alone.
  pub fn cell_tiles(&self, rect: Rect) -> Vec<inspect::CellTile> {
    let c = self.core.read().unwrap();
    #[cfg(target_arch = "x86_64")]
    if let (true, Some(t)) = (c.tiles_ahead || c.tiles_at == Some((c.root, c.generation)), c.tiles.as_ref()) {
      let (tx0, ty0, nx, ny) = rect.tiles(6);
      return t.tiles_in(tx0, ty0, tx0 + nx as i64, ty0 + ny as i64).into_iter().map(|(p, stepped, active)| inspect::CellTile { x: p.0 as i64 * 64, y: p.1 as i64 * 64, stepped, active }).collect();
    }
    let _ = (&c, rect);
    Vec::new()
  }

  /// The cells in `rect` that the events evaluate in the next generation (a rule without a gate
  /// network, while its plain cells hold the state).
  pub fn events(&self, rect: Rect) -> Vec<(i64, i64)> {
    let c = self.core.read().unwrap();
    #[cfg(target_arch = "x86_64")]
    if let (true, None, Some(e)) = (c.tiles_ahead || c.tiles_at == Some((c.root, c.generation)), c.tiles.as_ref(), c.sparse.as_ref()) {
      return e.active_in(rect.x, rect.y, rect.x1(), rect.y1());
    }
    let _ = (&c, rect);
    Vec::new()
  }

  /// IDs of the quadtree's nodes of side `2^level` that `rect` touches, row-major over
  /// [`Rect::tiles`]: equal IDs are equal content. The state is brought into the quadtree for it
  /// (at the cost of the universe while plain cells or the GPU hold it).
  pub fn node_ids(&mut self, rect: Rect, level: u32) -> Vec<TileId> {
    let mut c = self.core_mut();
    c.sync_host();
    c.ids(rect, level)
  }

  /// Hit, miss or empty per window of the last sweep in `rect` ([`Observer::outcomes`]), now.
  pub fn outcomes(&mut self, rect: Rect) -> Vec<inspect::Outcome> {
    let mut c = self.core_mut();
    c.sync_host();
    c.outcomes(rect)
  }

  /// The controller's regions in `rect` ([`Observer::regions`]), now.
  pub fn regions(&mut self, rect: Rect) -> Vec<RegionInfo> {
    let mut c = self.core_mut();
    c.sync_host();
    c.regions(rect)
  }

  /// The GPU's dense grid with the flags of its active tiles, while it holds the state.
  #[cfg(feature = "gpu")]
  pub fn gpu_tiles(&self) -> Option<inspect::GpuTiles> {
    self.ask(false, |c| c.gpu.as_ref().and_then(|g| g.tiles()))
  }

  /// The ID of the empty node of side `2^level`, where the quadtree has made one.
  pub(crate) fn observer_empty(&self, level: u32) -> Option<TileId> {
    let c = self.core.read().unwrap();
    if level as usize == c.host.a {
      return Some(0);
    }
    c.host.empty_ids().get(level as usize).copied().filter(|&z| z != NONE)
  }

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
    let mut c = self.core_mut();
    c.chase_end();
    c.trace_step()
  }

  /// Give the universe the GPU's engines: the kernels of its rule, compiled elsewhere
  /// ([`crate::gpu::GpuCore::compile`], on any thread). The duels of its runs have the GPU's
  /// active tiles in them from the next stride on. A universe made with [`Engines::Auto`] thus
  /// starts at once on the host and gets its GPU when the kernels are ready, which the first time
  /// a rule is seen can be a minute later.
  #[cfg(feature = "gpu")]
  pub fn attach_gpu(&mut self, mut gpu: crate::gpu::GpuCore) {
    let mut c = self.core_mut();
    c.chase_end();
    gpu.set_base_tile(c.host.a as u32);
    c.sched.racer = crate::sched::Racer::with_backoff(&[Regime::HostRecursion, Regime::SharedTile, Regime::PlainCells], c.config.tuning.costs.racer_backoff.unwrap_or((2, 256)));
    c.gpu = Some(gpu);
    c.gpu_error = None;
    c.pin = None;
    // (the host's state, kept from here on: where plain cells are ahead, from their next sync)
    if !c.tiles_ahead {
      c.note_host();
    }
  }

  /// The error after which the GPU's engines stopped and the host's took over, if that happened.
  pub fn gpu_error(&self) -> Option<String> {
    self.settled().gpu_error.clone()
  }

  /// Take the GPU's engines away again; the state comes to the host first.
  #[cfg(feature = "gpu")]
  pub fn detach_gpu(&mut self) -> Option<crate::gpu::GpuCore> {
    let mut c = self.core_mut();
    c.chase_end();
    c.sync_host();
    c.pin = None;
    c.sched.racer = crate::sched::Racer::with_backoff(&[Regime::HostRecursion], c.config.tuning.costs.racer_backoff.unwrap_or((2, 256)));
    let gpu = c.gpu.take();
    c.note_host();
    gpu
  }

  /// The cells of `rect` at the current generation in buffers on `store`'s device, which one
  /// shader draws whatever holds the state ([`crate::gpu::frames`]): a copy of the GPU's grid
  /// where the GPU holds the state (on the same device), else the host's tiles of 64×64 cells,
  /// those not on the device yet sent to it. `None` where no frame can be made there: a GPU on
  /// another device (the universe's context and the store's are one [`crate::GpuContext`] or
  /// clones of it), its grid in shards, a lost device, the recursion out on a chase; a front end
  /// then reads the cells ([`Universe::read_region`]).
  #[cfg(feature = "gpu")]
  pub fn device_frame(&mut self, rect: Rect, store: &mut crate::gpu::frames::FrameStore) -> Option<crate::gpu::frames::GpuFrame> {
    self.core_mut().device_frame(rect, store)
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

  /// Make the host's quadtree hold the state (the GPU's state is read back). Where the GPU's
  /// read-back fails, its engines stop and the host takes over ([`Core::gpu_failed`]: on a lost
  /// device, at the last state the host held).
  pub(crate) fn sync_host(&mut self) {
    #[allow(unused_variables)]
    if let Err(e) = self.try_sync_host() {
      #[cfg(feature = "gpu")]
      self.gpu_failed(&e);
    }
  }

  /// [`Core::sync_host`], a failed read-back its `Err`: the GPU keeps its engines and its state
  /// (within the GPU's own epochs, whose caller gives it up).
  pub(crate) fn try_sync_host(&mut self) -> Result<()> {
    // (the recursion's engine comes back from a chase first)
    if self.host_out() {
      self.chase_end();
    }
    #[cfg(target_arch = "x86_64")]
    if self.tiles_ahead {
      self.tiles_sync();
    }
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_mut() {
      if g.holds_state() {
        let r = g.download(&mut self.host, self.config.align_log2 as usize)?;
        self.root = self.normalise(r);
      }
    }
    self.note_host();
    Ok(())
  }

  /// Whether a GPU's engines are the universe's (here, or out on a chase).
  fn gpu_attached(&self) -> bool {
    #[cfg(feature = "gpu")]
    {
      self.gpu.is_some() || self.gpu_out()
    }
    #[cfg(not(feature = "gpu"))]
    {
      false
    }
  }

  /// The host's quadtree holds the state of the generation: kept as the state to go back to,
  /// should the GPU's device be lost while the GPU holds a newer one ([`Core::gpu_failed`]). A
  /// mark like a snapshot's, so that reclaims and chases keep it, and replaced by the next (it
  /// holds the nodes the root holds when it is made, nothing more); none while no GPU is
  /// attached.
  fn note_host(&mut self) {
    // (the marks are out on a chase with the recursion's engine)
    if self.host_out() {
      return;
    }
    let slot = self.marks.iter().position(|m| m.is_some_and(|m| m.serial == ANCHOR));
    if !self.gpu_attached() {
      if let Some(i) = slot {
        self.marks[i] = None;
      }
      return;
    }
    let mark = Mark { root: self.root, generation: self.generation, serial: ANCHOR };
    match slot.or_else(|| self.marks.iter().position(|m| m.is_none())) {
      Some(i) => self.marks[i] = Some(mark),
      None => self.marks.push(Some(mark)),
    }
  }

  /// The host's state as [`Core::note_host`] kept it last.
  #[cfg(feature = "gpu")]
  fn anchor(&self) -> Option<Mark> {
    self.marks.iter().flatten().find(|m| m.serial == ANCHOR).copied()
  }

  /// Whether the GPU's device is known to be lost while its engines are the universe's.
  pub(crate) fn gpu_lost(&self) -> bool {
    #[cfg(feature = "gpu")]
    {
      self.gpu.as_ref().is_some_and(|g| g.ctx.is_lost())
    }
    #[cfg(not(feature = "gpu"))]
    {
      false
    }
  }

  /// A GPU whose device is known to be lost is given up ([`Core::gpu_failed`]).
  pub(crate) fn settle_gpu(&mut self) {
    #[cfg(feature = "gpu")]
    if self.gpu_lost() {
      self.gpu_failed(&Error::Gpu(crate::gpu::context::LOST.into()));
    }
  }

  /// The GPU's engines stop for good after `e`, and the host takes the universe over. Where the
  /// GPU held the state and its device still answers, the state is read back, as after any
  /// error. Where the device is lost (or the read-back fails), nothing comes back: the universe
  /// goes back to the last state the host's quadtree held and its generation, the state synced or
  /// lent to the host last ([`Core::note_host`]; at least as new as any snapshot taken since the
  /// GPU took the state). [`Universe::gpu_error`] says what happened and where the universe went
  /// back to; snapshots stay. `true` where the universe went back to an earlier generation.
  #[cfg(feature = "gpu")]
  pub(crate) fn gpu_failed(&mut self, e: &Error) -> bool {
    if self.host_out() {
      self.chase_end();
    }
    let Some(g) = self.gpu.as_mut() else { return false };
    let mut lost = g.ctx.probe_lost();
    let from = self.generation;
    let mut kept = !g.holds_state();
    if !kept && !lost {
      match g.download(&mut self.host, self.config.align_log2 as usize) {
        Ok(r) => {
          self.root = self.normalise(r);
          kept = true;
        }
        Err(_) => lost = g.ctx.is_lost(),
      }
    }
    let cause = if lost { crate::gpu::context::LOST.to_string() } else { e.to_string() };
    let mut back = false;
    let what = if kept {
      if lost {
        format!("{cause}; the host held the state (generation {from}): nothing was lost")
      } else {
        cause
      }
    } else {
      // the host's own last state: the anchor, else the newest snapshot not past the generation
      let newest = || self.marks.iter().flatten().filter(|m| m.serial != ANCHOR && m.serial != u64::MAX && m.generation <= from).max_by_key(|m| (m.generation, m.serial)).copied();
      match self.anchor().filter(|m| m.generation <= from).or_else(newest) {
        Some(m) => {
          self.root = m.root;
          self.generation = m.generation;
          self.tiles_ahead = false;
          self.forget_course();
          back = m.generation < from;
          if back {
            format!("{cause}; the universe went back from generation {from} to {}, the last state the host held", m.generation)
          } else {
            format!("{cause}; the host held the state (generation {from}): nothing was lost")
          }
        }
        None => format!("{cause}; the host held no state of the universe since the GPU took it: the universe is what the host held last (generation {from} is not its own)"),
      }
    };
    eprintln!("ghl: GPU engine disabled after an error: {what}");
    self.gpu_error = Some(what);
    self.gpu = None;
    self.pin = None;
    self.sched.racer = crate::sched::Racer::with_backoff(&[Regime::HostRecursion], self.config.tuning.costs.racer_backoff.unwrap_or((2, 256)));
    self.note_host();
    back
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

  /// Set cells where the state is. Plain cells that hold the state alone take the edit in their
  /// tiles; the quadtree takes it otherwise, and plain cells that hold the same state take it as
  /// well, so that neither is loaded again from the other.
  fn edit(&mut self, cells: &[((i64, i64), u8)], hub: &Hub) {
    if cells.is_empty() {
      return;
    }
    self.blend_edited();
    // the challengers of a chase run after a state the edit changes (they stop, and their
    // engines come back when they are done; the quadtree's way waits for the recursion's)
    self.chase_stop();
    let states = self.rule.states();
    let clean: Vec<((i64, i64), u8)>;
    let cells = if cells.iter().any(|c| c.1 as u32 >= states) {
      clean = cells.iter().map(|&(p, v)| (p, if (v as u32) < states { v } else { 0 })).collect();
      &clean[..]
    } else {
      cells
    };
    #[cfg(target_arch = "x86_64")]
    {
      let small = cells.len() <= 1 << 16;
      if self.tiles_ahead && small && self.plain_takes(cells) {
        self.plain_edit(cells);
        self.after_small_edit();
        return;
      }
      self.sync_host();
      let before = (self.root, self.generation);
      let (was, level) = (self.census, self.root.level);
      self.set_cells(cells);
      if small && self.tiles_at == Some(before) && self.plain_takes(cells) {
        self.plain_edit(cells);
        self.tiles_at = Some((self.root, self.generation));
        // whether the content is for plain cells does not turn on a few cells
        if was.0 == before.0.id && was.1 == level && self.root.level == level {
          self.census = (self.root.id, level, was.2, was.3);
        }
        self.after_small_edit();
        #[cfg(feature = "gpu")]
        if let Some(g) = self.gpu.as_mut() {
          g.invalidate();
        }
        // (the quadtree took the edit as well)
        self.note_host();
        return;
      }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
      self.sync_host();
      self.set_cells(cells);
    }
    self.after_edit(hub);
  }

  /// Whether the engine of plain cells can hold these cells: the tiles always can; the events'
  /// grid as long as it stays within what the events are chosen for.
  #[cfg(target_arch = "x86_64")]
  fn plain_takes(&self, cells: &[((i64, i64), u8)]) -> bool {
    if self.tiles.is_some() {
      return cells.iter().all(|&((x, y), _)| x.abs() < 1 << 36 && y.abs() < 1 << 36);
    }
    let Some(e) = self.sparse.as_ref() else { return false };
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for &((x, y), _) in cells {
      x0 = x0.min(x);
      y0 = y0.min(y);
      x1 = x1.max(x + 1);
      y1 = y1.max(y + 1);
    }
    e.takes(x0, y0, x1, y1, self.config.tuning.plain.events_cells.0 as usize)
  }

  #[cfg(target_arch = "x86_64")]
  fn plain_edit(&mut self, cells: &[((i64, i64), u8)]) {
    match (self.tiles.as_mut(), self.sparse.as_mut()) {
      (Some(t), _) => t.set_cells(cells),
      (None, Some(e)) => e.set_cells(cells),
      (None, None) => {}
    }
  }

  /// What an edit that left the engines' states in place still resets: what was recorded about the
  /// course of the run.
  fn after_small_edit(&mut self) {
    self.pace_k = 0;
    self.pace_gen = 0.0;
    self.bbox_cache = (NONE, 0, 0, 0.0);
    self.sched.cycles.reset();
    self.trace = None;
    self.gpu_trace = None;
  }

  fn after_edit(&mut self, hub: &Hub) {
    self.blend_edited();
    self.forget_course();
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_mut() {
      g.invalidate();
    }
    // (the quadtree holds the state: the edit's, the pattern's, the snapshot's)
    if !self.tiles_ahead {
      self.note_host();
    }
    hub.serve(self);
  }

  /// What the course of the run taught, forgotten: an edit's, and a lost GPU's way back to the
  /// host's last state.
  fn forget_course(&mut self) {
    self.chase_stop();
    self.chase.rest_until = None;
    self.tiles_at = None;
    self.pin = None;
    self.pace_k = 0;
    self.pace_gen = 0.0;
    self.look_at = None;
    self.look_hold = self.config.tuning.budget.look_hold.0;
    self.look_base = 0.0;
    self.look_strikes = 0;
    self.gave_up_at = None;
    self.host_alone = false;
    self.host_stalled = None;
    self.long_at = None;
    self.long_hold = self.config.tuning.budget.long_hold.0;
    self.census = (NONE, 0, false, 0);
    self.bbox_cache = (NONE, 0, 0, 0.0);
    self.sched.cycles.reset();
    self.sched.racer.reset();
    if let Some(p) = self.policy.as_mut() {
      p.reset();
    }
    self.trace = None;
    self.gpu_trace = None;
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
        e.set_floor_lut(self.config.tuning.lookups.floor_lut);
        // (a lost device copies nothing: the universe asks again from the host, [`Universe::ask`])
        if let Ok(r) = g.download_copy(&mut e, self.config.align_log2 as usize) {
          return HostView::Owned(Box::new(e), r);
        }
      }
    }
    HostView::Borrowed(&self.host, self.root)
  }

  // ---- stepping -------------------------------------------------------------------------------

  fn run(&mut self, generations: u64, budget: Option<Duration>, hub: &Hub) -> StepReport {
    #[cfg(target_arch = "x86_64")]
    if budget.is_none() && self.cpu_bulk() {
      return self.run_cpu(generations, self.config.regime, hub);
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
      if self.interrupt.load(std::sync::atomic::Ordering::SeqCst) {
        rep.interrupted = true;
        break;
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
    // a known cycle: skip whole periods (of a run of so many generations: a run within a time
    // budget would skip without end)
    if let Some((p, dx, dy)) = self.sched.cycles.found.filter(|_| self.bulk) {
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
          // a GPU failure: fall back to the host for good. A lost device takes the universe back
          // to the host's last state, and the step ends there
          if self.gpu_failed(&e) {
            return (0, EngineKind::Host, 0.0, t.elapsed());
          }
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
    // (in floating point: a universe run far grows a box of more than 2^64 cells)
    self.bounding_box().map(|r| r.w as f64 * r.h as f64).unwrap_or(0.0)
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
        let mem = &self.config.tuning.memory;
        let room = ((self.config.host_memory_limit as f64 * mem.node_share) as u64).saturating_sub(self.host.nodes_created());
        self.host.set_node_budget(if k <= mem.unbudgeted_k as usize { u64::MAX } else { room.max(1 << 20) });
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
          side: crate::inspect::side_of(l as u32),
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
    self.memory_check(false);
  }

  /// The bytes the host's memo holds at which a reclaim in parts begins: an eighth of the limit,
  /// or twice what the last reclaim left if that is more. (A pass over the memo is as long as the
  /// memo, so it is begun while the memo is short of the limit, and each pass is a part of what
  /// the limit would make it.)
  fn reclaim_mark(&self) -> u64 {
    let limit = self.config.host_memory_limit;
    ((limit as f64 * self.config.tuning.memory.reclaim_share) as u64).max(self.held_after_reclaim.saturating_mul(2)).min(limit)
  }

  /// After a stride: past the limit the memo is reclaimed at once, whoever waits (`sync`: the
  /// quadtree is brought up to date first); in a run within a time budget a reclaim in parts begins
  /// at the mark ([`Core::reclaim_mark`]) and goes on in the time between strides.
  fn memory_check(&mut self, sync: bool) {
    let used = self.host.memory_bytes();
    if used > self.config.host_memory_limit {
      if sync {
        self.sync_host();
      }
      self.reclaim();
    } else if self.slicing && self.reclaim_job.is_none() && used > self.reclaim_mark() {
      self.begin_reclaim(true);
    }
    if self.slicing {
      self.grow_due = self.host.growth_due();
    }
  }

  /// A reclaim in parts begins: what it keeps is marked within the turns it gets.
  fn begin_reclaim(&mut self, keep_results: bool) {
    // (the recursion's engine is out on a chase: a stand-in holds its place, and the kept states
    // went with it)
    if self.host_out() {
      return;
    }
    self.anchor_to_root();
    let roots = reclaim_roots(&self.root, &self.marks);
    let job = cpu::reclaim::Job::new(&self.host, &roots, keep_results, false);
    if tracing() {
      eprintln!("{:10.3} reclaim in parts begins (results {}): {} bytes held, {} nodes", trace_ms(), if keep_results { "kept" } else { "dropped" }, self.host.memory_bytes(), self.host.total_nodes());
    }
    self.reclaim_job = Some(ReclaimJob { job, keep_results, began: Instant::now(), spent: Duration::ZERO, turns: 0 });
  }

  /// A turn of the reclaim in parts, if there is one: it goes on for `slice`, and when it is done
  /// the nodes are renumbered as by [`Core::reclaim`]. `true` if a turn was given (the recursion
  /// does not run meanwhile: it would change the nodes the job has marked). A job whose
  /// universe changed since its first turn is given up.
  fn reclaim_turn(&mut self, slice: Duration) -> bool {
    if self.host_out() {
      return false;
    }
    let Some(rj) = self.reclaim_job.as_mut() else { return false };
    let roots = reclaim_roots(&self.root, &self.marks);
    if rj.job.stale(&self.host, &roots) {
      if tracing() {
        eprintln!("{:10.3} reclaim in parts given up: the universe changed", trace_ms());
      }
      self.reclaim_job = None;
      return false;
    }
    let t = Instant::now();
    let done = rj.job.run(&mut self.host, Some(t + slice));
    rj.spent += t.elapsed();
    rj.turns += 1;
    let Some((map, stats)) = done else { return true };
    let rj = self.reclaim_job.take().unwrap();
    self.root.id = map.node(self.root.level, self.root.id);
    for m in self.marks.iter_mut().flatten() {
      m.root.id = map.node(m.root.level, m.root.id);
    }
    let map_bytes = map.bytes();
    reclaim::drop_later(map, map_bytes);
    if tracing() {
      eprintln!("{:10.3} reclaim in parts done (results {}): {} turns, {:.3} ms of them in {:.3} ms, nodes {} -> {}, tiles {} -> {}", trace_ms(), if rj.keep_results { "kept" } else { "dropped" }, rj.turns, rj.spent.as_secs_f64() * 1e3, rj.began.elapsed().as_secs_f64() * 1e3, stats.nodes_before, stats.nodes_after, stats.tiles_before, stats.tiles_after);
    }
    self.renumbered();
    if rj.keep_results && self.host.memory_bytes() > self.config.host_memory_limit / 2 {
      // results kept too much alive: a pass that drops them as well
      self.begin_reclaim(false);
    } else {
      self.held_after_reclaim = self.host.memory_bytes();
      self.reclaims += 1;
      self.reclaims_in_parts += 1;
    }
    true
  }

  /// Drop the host's unreachable nodes.
  pub(crate) fn reclaim(&mut self) {
    self.reclaim_job = None;
    self.anchor_to_root();
    reclaim_keeping(&mut self.host, &mut [&mut self.root], &mut self.marks, true);
    if self.host.memory_bytes() > self.config.host_memory_limit / 2 {
      // results kept too much alive: drop them as well
      reclaim_keeping(&mut self.host, &mut [&mut self.root], &mut self.marks, false);
    }
    self.held_after_reclaim = self.host.memory_bytes();
    self.reclaims += 1;
    self.renumbered();
  }

  /// The host's state kept for a lost GPU ([`Core::note_host`]) moves up to the root where the
  /// root holds the state, so that a reclaim keeps no older one.
  fn anchor_to_root(&mut self) {
    #[cfg(feature = "gpu")]
    let gpu_holds = self.gpu.as_ref().is_some_and(|g| g.holds_state());
    #[cfg(not(feature = "gpu"))]
    let gpu_holds = false;
    if !self.tiles_ahead && !gpu_holds {
      self.note_host();
    }
  }

  /// After a run of the recursion ([`host_run`]) that began at `start` when the engine had
  /// reclaimed `epoch` times: where a step reclaimed since, the nodes were renumbered, `start`
  /// with them, and the universe's root is read back from it (the caller then sets the root the
  /// run reached, if it takes it).
  fn host_renumbered(&mut self, start: Root, epoch: &mut u64) {
    let now = self.host.reclaim_epoch();
    if now != *epoch {
      *epoch = now;
      self.root = start;
      self.reclaims += 1;
      self.held_after_reclaim = self.host.memory_bytes();
      self.renumbered();
    }
  }

  /// The host's nodes were renumbered by a reclaim.
  fn renumbered(&mut self) {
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
      population: self.sample_population(),
      micros: wall.as_secs_f64() * 1e6,
    }
  }

  /// The population a sample carries. Counted for every step; in a run of strides, which
  /// publishes a sample per stride, counted four times a second at most where a count costs the
  /// state's size or a trip to the GPU (plain cells, the GPU's grid), and the last count else.
  fn sample_population(&self) -> u64 {
    #[allow(unused_mut)]
    let mut costly = self.tiles_ahead;
    #[cfg(feature = "gpu")]
    {
      costly |= self.gpu.as_ref().is_some_and(|g| g.holds_state());
    }
    if !(self.striding && costly) {
      return self.population();
    }
    let mut last = self.sample_pop.lock().unwrap();
    if last.1.is_none_or(|t| t.elapsed() >= Duration::from_millis(250)) {
      *last = (self.population(), Some(Instant::now()));
    }
    last.0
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
    #[cfg(target_arch = "x86_64")]
    if self.tiles_ahead {
      let b = match (&self.tiles, &self.sparse) {
        (Some(t), _) => t.bbox(),
        (None, Some(e)) => e.bbox(),
        (None, None) => None,
      };
      return b.map(|(x0, y0, x1, y1)| Rect::from_corners(x0, y0, x1, y1));
    }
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
    #[cfg(target_arch = "x86_64")]
    if self.tiles_ahead {
      match (&self.tiles, &self.sparse) {
        (Some(t), _) => t.read_rect(rect.x, rect.y, rect.w as usize, rect.h as usize, out),
        (None, Some(e)) => e.read_rect(rect.x, rect.y, rect.w as usize, rect.h as usize, out),
        (None, None) => {}
      }
      return;
    }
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

  /// Live cells per block of `2^level` cells a side ([`Universe::coverage`]).
  pub(crate) fn coverage(&mut self, bx0: i64, by0: i64, level: u32, nx: usize, ny: usize, out: &mut [u32]) {
    #[cfg(target_arch = "x86_64")]
    if self.tiles_ahead {
      match (self.tiles.as_mut(), self.sparse.as_ref()) {
        (Some(t), _) => t.coverage(bx0, by0, level, nx, ny, out),
        (None, Some(e)) => e.coverage(bx0, by0, level, nx, ny, out),
        (None, None) => out[..nx * ny].fill(0),
      }
      return;
    }
    self.sync_host();
    let r = self.root;
    self.host.coverage(r.id, r.level, r.x, r.y, bx0, by0, level as usize, nx, ny, out);
  }

  /// [`Universe::blend_begin`]: from the cells of `rect` now, where plain cells hold the state.
  pub(crate) fn blend_begin(&mut self, rect: Rect) {
    self.blend_end();
    self.blend = Some((rect, self.generation, false));
    if self.blend_slot().is_none() {
      // the recursion or the GPU holds the state: counted from a take where plain cells hold it
      return;
    }
    let mut cells = vec![0u8; rect.area() as usize];
    self.read_region(rect, &mut cells);
    let rec = Box::new(crate::blend::Recording::new(rect, self.generation, cells));
    if let Some(slot) = self.blend_slot() {
      *slot = Some(rec);
    }
  }

  /// [`Universe::blend_take`].
  pub(crate) fn blend_take(&mut self, palette: Option<&[[f32; 3]]>) -> std::result::Result<crate::blend::Blend, crate::blend::NoBlend> {
    use crate::blend::NoBlend;
    let Some((rect, from, edited)) = self.blend else { return Err(NoBlend::Still) };
    let generation = self.generation;
    let rec = self.blend_slot().and_then(|s| s.take());
    if edited {
      self.blend_begin(rect);
      return Err(NoBlend::Edited);
    }
    let pal = match palette {
      Some(p) => crate::blocks::Palette::new(p),
      None => crate::blocks::Palette::new(&self.rule.palette().iter().map(|c| c.map(srgb_to_linear)).collect::<Vec<_>>()),
    };
    let result = match rec {
      // too many generations or changes to note
      Some(r) if r.broken.is_some() => Err(r.broken.expect("a reason")),
      // every generation since was noted where it was stepped
      Some(r) if r.start_generation + r.gens as u64 == generation => {
        let (result, next) = r.take(self.rule.states(), &pal);
        if let (Some(next), Some(slot)) = (next, self.blend_slot()) {
          *slot = Some(Box::new(next));
          self.blend = Some((rect, generation, false));
          return result;
        }
        result
      }
      _ if generation == from => Err(NoBlend::Still),
      _ => Err(NoBlend::Leapt),
    };
    self.blend_begin(rect);
    result
  }

  /// The state changed otherwise than by a generation: the counting starts again at the next take.
  fn blend_edited(&mut self) {
    if let Some(b) = self.blend.as_mut() {
      b.2 = true;
    }
    if let Some(slot) = self.blend_slot() {
      *slot = None;
    }
  }

  /// [`Universe::blend_end`].
  pub(crate) fn blend_end(&mut self) {
    self.blend = None;
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = self.tiles.as_mut() {
      t.blend = None;
    }
    if let Some(e) = self.sparse.as_mut() {
      e.blend = None;
    }
  }

  /// Where the recording of generations goes: the plain cells that hold the state.
  fn blend_slot(&mut self) -> Option<&mut Option<Box<crate::blend::Recording>>> {
    if !self.tiles_ahead {
      return None;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = self.tiles.as_mut() {
      return Some(&mut t.blend);
    }
    self.sparse.as_mut().map(|e| &mut e.blend)
  }

  /// [`Universe::colours`].
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn colours(&mut self, bx0: i64, by0: i64, level: u32, nx: usize, ny: usize, pal: &crate::blocks::Palette, live: &mut [u32], mean: &mut [u32]) {
    let mut scratch = std::mem::take(&mut self.blocks);
    let mut out = crate::blocks::Sums::new(nx, ny, live, &mut scratch);
    let mut done = false;
    #[cfg(target_arch = "x86_64")]
    if self.tiles_ahead {
      match (self.tiles.as_mut(), self.sparse.as_ref()) {
        (Some(t), _) => t.colours(bx0, by0, level, ny, pal, &mut out),
        (None, Some(e)) => e.colours(bx0, by0, level, ny, pal, &mut out),
        (None, None) => {}
      }
      done = true;
    }
    if !done {
      self.sync_host();
      let r = self.root;
      self.host.colours(r.id, r.level, r.x, r.y, bx0, by0, level as usize, ny, pal, &mut out);
    }
    out.finish(mean);
    self.blocks = scratch;
  }

  /// [`Universe::device_frame`].
  #[cfg(feature = "gpu")]
  pub(crate) fn device_frame(&mut self, rect: Rect, store: &mut crate::gpu::frames::FrameStore) -> Option<crate::gpu::frames::GpuFrame> {
    use crate::gpu::frames::{TileKey, TILE};
    if rect.is_empty() || store.ctx().is_lost() {
      return None;
    }
    let generation = self.generation;
    if let Some(g) = self.gpu.as_ref().filter(|g| g.holds_state()) {
      // (wgpu's handles compare by ID, which two instances may share: a context of the same
      // device is the same context or a clone of it)
      if !g.ctx.same(store.ctx()) {
        return None;
      }
      let holder = self.last_engine.filter(|e| e.on_gpu()).unwrap_or(EngineKind::GpuSharedTile);
      let view = g.view()?;
      return store.engine_frame(generation, holder, rect, &view).ok();
    }
    let planes = self.rule.planes();
    // the tiles of 64x64 cells over the view, from a corner on the holder's lattice
    let lattice = |x: i64, y: i64| ((rect.x - x).div_euclid(TILE) * TILE + x, (rect.y - y).div_euclid(TILE) * TILE + y);
    let grid = |o: (i64, i64)| (((rect.x1() - o.0) as u64).div_ceil(TILE as u64) as usize, ((rect.y1() - o.1) as u64).div_ceil(TILE as u64) as usize);
    #[cfg(target_arch = "x86_64")]
    if self.tiles_ahead {
      if let Some(t) = self.tiles.as_ref() {
        let o = lattice(0, 0);
        let (nx, ny) = grid(o);
        let at: Vec<Option<u32>> = (0..nx * ny).map(|i| t.find((o.0 / TILE) as i32 + (i % nx) as i32, (o.1 / TILE) as i32 + (i / nx) as i32)).collect();
        let keys: Vec<TileKey> = at.iter().map(|a| match a {
          Some(i) if t.tile_population_counted(*i) != Some(0) => TileKey::Tile(t.version(*i)),
          _ => TileKey::Empty,
        }).collect();
        return store.host_frame(generation, EngineKind::HostCells, rect, planes, o, nx, ny, &keys, &mut |i, rows| rows.copy_from_slice(t.current_rows(at[i].expect("a tile")))).ok();
      }
    }
    if self.tiles_ahead {
      let e = self.sparse.as_ref()?;
      let o = lattice(0, 0);
      let (nx, ny) = grid(o);
      let (bx0, by0) = (o.0 / TILE, o.1 / TILE);
      let keys: Vec<TileKey> = (0..nx * ny).map(|i| {
        let (bx, by) = (bx0 + (i % nx) as i64, by0 + (i / nx) as i64);
        e.block_version(bx, by).map_or(TileKey::Empty, |v| TileKey::Block(bx, by, v))
      }).collect();
      return store.host_frame(generation, EngineKind::HostCells, rect, planes, o, nx, ny, &keys, &mut |i, rows| e.block_rows(bx0 + (i % nx) as i64, by0 + (i / nx) as i64, planes as usize, rows)).ok();
    }
    // the quadtree: its nodes of 64x64 cells on the root's lattice
    if self.host_out() || self.host.a > 6 {
      return None;
    }
    // (a root below 64 cells a side is looked at as the corner of one)
    let mut r = self.root;
    while r.level < 6 {
      let z = self.host.empty(r.level);
      r = Root { id: self.host.intern(r.level + 1, [r.id, z, z, z]), level: r.level + 1, x: r.x, y: r.y };
    }
    store.node_epoch(self.host.reclaim_epoch());
    let o = lattice(r.x, r.y);
    let (nx, ny) = grid(o);
    // the smallest node that holds the whole grid of tiles, found once: each tile is looked for
    // from there, not from the root (a universe whose gliders flew far has its root tens of levels
    // above the view)
    let (gx0, gy0) = (o.0, o.1);
    let (gx1, gy1) = (o.0 + nx as i64 * TILE - 1, o.1 + ny as i64 * TILE - 1);
    let (mut aid, mut al, mut ax, mut ay) = (r.id, r.level, r.x, r.y);
    while al > 6 {
      let half = 1i64 << (al - 1);
      let inside = gx0 >= ax && gy0 >= ay && gx1 < ax + 2 * half && gy1 < ay + 2 * half;
      let (qx, qy) = (gx0 - ax >= half, gy0 - ay >= half);
      if !inside || qx != (gx1 - ax >= half) || qy != (gy1 - ay >= half) {
        break;
      }
      aid = self.host.ch(al, aid)[qy as usize * 2 + qx as usize];
      al -= 1;
      ax += if qx { half } else { 0 };
      ay += if qy { half } else { 0 };
    }
    let side = 1i64 << al;
    let node6 = |x: i64, y: i64| -> Option<u32> {
      let (mut dx, mut dy) = (x - ax, y - ay);
      if dx < 0 || dy < 0 || dx >= side || dy >= side {
        return None;
      }
      let mut id = aid;
      for l in (7..=al).rev() {
        let half = 1i64 << (l - 1);
        let quad = (dy >= half) as usize * 2 + (dx >= half) as usize;
        id = self.host.ch(l, id)[quad];
        (dx, dy) = (dx & (half - 1), dy & (half - 1));
      }
      (!self.host.is_empty(6, id)).then_some(id)
    };
    let ids: Vec<Option<u32>> = (0..nx * ny).map(|i| node6(o.0 + (i % nx) as i64 * TILE, o.1 + (i / nx) as i64 * TILE)).collect();
    let keys: Vec<TileKey> = ids.iter().map(|id| id.map_or(TileKey::Empty, TileKey::Node)).collect();
    let host = &self.host;
    store.host_frame(generation, EngineKind::Host, rect, planes, o, nx, ny, &keys, &mut |i, rows| host.node_rows(ids[i].expect("a node"), rows)).ok()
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
      reclaims_in_parts: self.reclaims_in_parts,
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
    let n = self.host.results_at(level as usize);
    let (t, mask, avg) = tile::build_table(lv.nodes.iter().filter_map(|node| Some((node.ch, self.host.node_result(level as usize, node))).filter(|r| r.1 != NONE)), n, 10);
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
      info.results = self.host.results_at(l) as u64;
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
          side: crate::inspect::side_of(l),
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

/// What a reclaim keeps: the root and the kept states.
fn reclaim_roots(root: &Root, marks: &[Option<Mark>]) -> Vec<(usize, u32)> {
  let mut roots: Vec<(usize, u32)> = vec![(root.level, root.id)];
  roots.extend(marks.iter().flatten().map(|m| (m.root.level, m.root.id)));
  roots
}

/// Reclaim around `roots` and the kept states, which are all renumbered with it.
fn reclaim_keeping(e: &mut Engine, roots: &mut [&mut Root], marks: &mut [Option<Mark>], keep_results: bool) {
  let t0 = Instant::now();
  let mut kept: Vec<(usize, u32)> = roots.iter().map(|r| (r.level, r.id)).collect();
  kept.extend(marks.iter().flatten().map(|m| (m.root.level, m.root.id)));
  let (map, stats) = reclaim::reclaim(e, &kept, keep_results);
  for r in roots.iter_mut() {
    r.id = map.node(r.level, r.id);
  }
  for m in marks.iter_mut().flatten() {
    m.root.id = map.node(m.root.level, m.root.id);
  }
  if tracing() {
    eprintln!("{:10.3} reclaim (results {}): {:.3} ms, nodes {} -> {}, tiles {} -> {}", trace_ms(), if keep_results { "kept" } else { "dropped" }, t0.elapsed().as_secs_f64() * 1e3, stats.nodes_before, stats.nodes_after, stats.tiles_before, stats.tiles_after);
  }
}

/// Advance `left` generations from `start` by HashLife steps, the largest power of two first
/// (`cap`: the longest step, lowered when one outgrew the memory). Returns the root reached and the
/// generations run: all of them, or the whole steps done when `cancel` was set (looked at after a
/// step given up and between two steps: steps the memo knows never look at it themselves).
///
/// A step that outgrows the memory reclaims, which renumbers the nodes: the root reached, the kept
/// states and `start` are renumbered with them, so `start` is the state the run began with
/// whatever the run did (a caller that keeps that state, a duel another engine won, reads it back
/// from there).
///
/// With `threads` of two or more (`Config::threads`), a step goes on on that many once it has
/// created `Tuning::memory.threads_after` nodes on one, if the universe spreads far enough to share (sixteen
/// squares of the fork level) and `busy` is not set (the tiles are running beside it and need the
/// cores).
#[allow(clippy::too_many_arguments)]
fn host_run(e: &mut Engine, start: &mut Root, mut left: u64, min_level: usize, cap: &mut u32, memory_limit: u64, mem: &crate::tuning::Memory, threads: usize, busy: Option<&std::sync::atomic::AtomicBool>, cancel: Option<&std::sync::atomic::AtomicBool>, marks: &mut [Option<Mark>]) -> (Root, u64) {
  use std::sync::atomic::Ordering::Relaxed;
  let mut mem_limit = memory_limit;
  let mut root = *start;
  let mut ran = 0u64;
  while left > 0 {
    if ran > 0 && cancel.is_some_and(|c| c.load(Relaxed)) {
      break;
    }
    let mut k = log2_floor(left).min(*cap).min(62) as usize;
    loop {
      e.set_step(k);
      e.set_memory_limit(mem_limit);
      // the recursion cannot reclaim midway: a step is abandoned once it has created as many
      // nodes as the memory limit holds, or once a table may not or cannot grow, and taken in
      // shorter steps after a reclaim
      let room = ((memory_limit as f64 * mem.node_share) as u64).saturating_sub(e.nodes_created());
      let on_threads = threads >= 2 && e.can_step_on_threads() && room > 4 * mem.threads_after && !busy.is_some_and(|b| b.load(Relaxed)) && e.spread(root.id, root.level, e.fork_level(), mem.threads_spread) >= mem.threads_spread;
      e.set_node_budget(if on_threads { mem.threads_after } else if k <= mem.unbudgeted_k as usize { u64::MAX } else { room.max(1 << 20) });
      if let Some((id, level, x, y)) = e.step_root_fast(root.id, root.level, root.x, root.y, min_level) {
        root = Root { id, level, x, y };
        break;
      }
      if cancel.is_some_and(|c| c.load(Relaxed)) {
        return (root, ran);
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
            cpu::par::ParStep::Cancelled => return (root, ran),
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
      reclaim_keeping(e, &mut [&mut root, &mut *start], marks, true);
      if e.memory_bytes() > memory_limit / 2 {
        reclaim_keeping(e, &mut [&mut root, &mut *start], marks, false);
      }
      k = k.saturating_sub(4).max(10).min(k);
      *cap = k as u32;
    }
    left -= 1u64 << k;
    ran += 1u64 << k;
  }
  (root, ran)
}

/// The recursion alone for at most `lead`: the new root when it finished in time. A step it gave up
/// leaves what it memoized for the next; `start` is renumbered with the memo as by [`host_run`].
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "gpu")]
fn host_lead(e: &mut Engine, start: &mut Root, gens: u64, min_level: usize, cap: &mut u32, memory_limit: u64, mem: &crate::tuning::Memory, threads: usize, lead: Duration, marks: &mut [Option<Mark>]) -> Option<Root> {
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
    let (root, ran) = host_run(e, start, gens, min_level, cap, memory_limit, mem, threads, None, Some(flag), marks);
    finished.store(true, Relaxed);
    (ran == gens).then_some(root)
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
/// What plain cells beside the recursion in a duel go by ([`Tuning::race`], [`Tuning::plain`]).
#[cfg(target_arch = "x86_64")]
struct SideKnobs {
  /// they join once the time passed is this share of what they would need for the rest
  wait: f64,
  poll: Duration,
  /// the tiles start at once below this share of known blocks
  eager_known: f64,
  /// they give up past this share of the memory limit
  give_up_share: f64,
}

#[cfg(target_arch = "x86_64")]
impl SideKnobs {
  fn of(t: &Tuning) -> SideKnobs {
    SideKnobs { wait: t.race.plain_start, poll: t.race.plain_poll, eager_known: t.race.eager_known, give_up_share: t.plain.give_up_share }
  }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn tiles_side(t: &mut cpu::tiles::Tiles, gens: u64, generation: u64, memory_limit: u64, cancel: &std::sync::atomic::AtomicBool, over: &std::sync::atomic::AtomicBool, busy: &std::sync::atomic::AtomicBool, few: bool, knobs: &SideKnobs, threads: usize, t0: Instant, ran: &std::sync::atomic::AtomicU64) -> bool {
  let (out, done) = tiles_side_run(t, gens, generation, memory_limit, cancel, over, busy, few, knobs, threads, t0);
  // where they stopped they hold a whole generation: an interrupted duel goes on from there
  ran.store(done, std::sync::atomic::Ordering::SeqCst);
  out
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn tiles_side_run(t: &mut cpu::tiles::Tiles, gens: u64, generation: u64, memory_limit: u64, cancel: &std::sync::atomic::AtomicBool, over: &std::sync::atomic::AtomicBool, busy: &std::sync::atomic::AtomicBool, few: bool, knobs: &SideKnobs, threads: usize, t0: Instant) -> (bool, u64) {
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
      done += t.run_until(1, generation + done, 1, Some(over), Some(cancel));
    }
    blocks.clear();
    t.block_hashes(&mut blocks);
    let known = if blocks.is_empty() { 1.0 } else { blocks.iter().filter(|h| seen.contains(h)).count() as f64 / blocks.len() as f64 };
    eager = known < knobs.eager_known;
    per_gen = c0.elapsed().as_secs_f64() / 2.0;
  }
  // many tiles stepped at once take every core: the recursion stays on its one thread then
  busy.store(eager && t.active() >= 64, Relaxed);
  while done < gens {
    if cancel.load(Relaxed) || t.memory_bytes() as f64 > memory_limit as f64 * knobs.give_up_share {
      return (false, done);
    }
    if t.active() == 0 {
      // nothing can change any more
      t.run(gens - done, generation + done, 1, None);
      return (true, gens);
    }
    if !eager && t0.elapsed().as_secs_f64() < knobs.wait * per_gen * (gens - done) as f64 {
      std::thread::sleep(knobs.poll);
      continue;
    }
    if !eager {
      busy.store(t.active() >= 64, Relaxed);
    }
    let c0 = Instant::now();
    // (somebody else finishing ends them at once, their state being of no use then; an interrupt
    // from outside ends them between two generations)
    let ran = t.run_until((gens - done).min(64), generation + done, threads, Some(over), Some(cancel));
    if ran > 0 {
      let s = c0.elapsed().as_secs_f64() / ran as f64;
      per_gen = if per_gen == 0.0 { s } else { 0.5 * (per_gen + s) };
    }
    done += ran;
  }
  (done == gens, done)
}

/// The events' side of a duel (a rule without a network): `gens` generations beside the
/// recursion, `true` when they finished. A generation costs what changed in the one before, so
/// the events run at once on a small universe and otherwise once the time passed is an eighth of
/// what they would need for the rest, measured on chunks that start at one generation.
#[cfg(target_arch = "x86_64")]
#[expect(clippy::too_many_arguments, reason = "the duel's flags and clocks, as `tiles_side` takes them")]
fn sparse_side(e: &mut cpu::sparse::Sparse, gens: u64, memory_limit: u64, cancel: &std::sync::atomic::AtomicBool, few: bool, knobs: &SideKnobs, t0: Instant, ran: &std::sync::atomic::AtomicU64) -> bool {
  let (out, done) = sparse_side_run(e, gens, memory_limit, cancel, few, knobs, t0);
  ran.store(done, std::sync::atomic::Ordering::SeqCst);
  out
}

#[cfg(target_arch = "x86_64")]
fn sparse_side_run(e: &mut cpu::sparse::Sparse, gens: u64, memory_limit: u64, cancel: &std::sync::atomic::AtomicBool, few: bool, knobs: &SideKnobs, t0: Instant) -> (bool, u64) {
  use std::sync::atomic::Ordering::Relaxed;
  let mut done = 0u64;
  let mut per_gen = 0.0f64;
  let mut chunk = 1u64;
  while done < gens {
    if cancel.load(Relaxed) || e.memory_bytes() as f64 > memory_limit as f64 * knobs.give_up_share {
      return (false, done);
    }
    if e.active() == 0 {
      e.run(gens - done, None);
      return (true, gens);
    }
    if !few && per_gen > 0.0 && t0.elapsed().as_secs_f64() < knobs.wait * per_gen * (gens - done) as f64 {
      std::thread::sleep(knobs.poll);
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
  (done == gens, done)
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
    let tp = &self.config.tuning.plain;
    let (mut ok, places) = match self.host.census(r.id, r.level, tp.census_places) {
      Some((places, distinct)) if fits => (places <= tp.distinct.0 || distinct as f64 >= places as f64 * tp.distinct.1, places),
      _ => (false, 0),
    };
    // plain cells are given up at a quarter of the memory limit ([`Core::plain_fits`]): content
    // is theirs only where it starts at an eighth or less
    let limit = (self.config.host_memory_limit as f64 * tp.start_share) as u64;
    if self.tiles.is_some() {
      // a tile of 64x64 cells: two states of every plane
      let tiles = places.saturating_mul(1 << (2 * self.host.a)) / 4096 + 64;
      ok &= tiles.saturating_mul(self.rule.planes() as u64 * 1024) <= limit;
    }
    if self.tiles.is_none() && fits {
      // the events keep one state per cell of the bounding box: at most 2^24 cells, whatever
      // repeats in them
      let cap = (tp.events_cells.0 as i64).min((limit / 2) as i64);
      ok = places > 0 && self.host.bbox(r.id, r.level, r.x, r.y).is_some_and(|(x0, y0, x1, y1)| (x1 - x0 + 16).saturating_mul(y1 - y0 + 16) <= cap);
    }
    self.census = (r.id, r.level, ok, places);
    ok
  }

  /// Whether plain cells still hold what they are for: a quarter of the memory limit at most, and
  /// for the events, which keep a state per cell of a rectangle, 2^25 cells.
  fn plain_fits(&self) -> bool {
    let tp = &self.config.tuning.plain;
    let limit = (self.config.host_memory_limit as f64 * tp.give_up_share) as u64;
    match (&self.tiles, &self.sparse) {
      (Some(t), _) => t.memory_bytes() <= limit,
      (None, Some(e)) => e.memory_bytes() <= limit && e.area() as u64 <= tp.events_cells.1,
      (None, None) => true,
    }
  }

  /// Bring the host's state into the tiles, unless they hold it already.
  fn tiles_load(&mut self) {
    self.tiles_load_until(None);
  }

  /// [`Core::tiles_load`] at the start of a run: given up when `stop` is set meanwhile (`false`;
  /// the tiles then hold nothing, and the host the state as before).
  fn tiles_load_until(&mut self, stop: Option<&std::sync::atomic::AtomicBool>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if self.tiles_ahead || self.tiles_at == Some((self.root, self.generation)) {
      return true;
    }
    // (a race of the engine stayed with has so much time to get ready: [`Core::stride`])
    let until = if stop.is_some() { self.race_until } else { None };
    if self.tiles.is_none() {
      let (host, e) = (&self.host, self.sparse.as_mut().expect("an event engine"));
      let r = self.root;
      let bbox = host.bbox(r.id, r.level, r.x, r.y).unwrap_or((0, 0, 1, 1));
      // cell by cell, at ten nanoseconds each or so
      if until.is_some_and(|t| Instant::now() + Duration::from_secs_f64(((bbox.2 - bbox.0) * (bbox.3 - bbox.1)) as f64 * 1e-8) > t) {
        self.race_gave_up = true;
        return false;
      }
      e.load(bbox, &mut |f| host.for_each_cell(r.id, r.level, r.x, r.y, &mut |x, y, s| f(x, y, s)));
      self.tiles_at = Some((self.root, self.generation));
      return true;
    }
    let (host, tiles) = (&self.host, self.tiles.as_mut().expect("a tile engine"));
    tiles.clear();
    let geom = host.geom;
    let (side, planes) = (geom.side, geom.planes as usize);
    let r = self.root;
    let (mut seen, mut stopped, mut late) = (0u32, false, false);
    // node by node of 64×64 cells: one tile each, filled from its base tiles
    host.for_each_node(r.id, r.level, r.x, r.y, 6.max(host.a), &mut |nx, ny, node| {
      seen += 1;
      if !stopped && seen % 64 == 1 && until.is_some_and(|t| Instant::now() >= t) {
        late = true;
        stopped = true;
      }
      if stopped || (seen % 256 == 0 && stop.is_some_and(|s| s.load(Relaxed))) {
        stopped = true;
        return;
      }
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
    if stopped {
      tiles.clear();
      self.tiles_at = None;
      self.race_gave_up |= late;
      return false;
    }
    tiles.prepare();
    self.tiles_at = Some((self.root, self.generation));
    true
  }

  /// Build the host's quadtree from the tiles' state.
  fn tiles_sync(&mut self) {
    self.tiles_sync_until(None);
  }

  /// [`Core::tiles_sync`] at the start of a run: given up when `stop` is set meanwhile (`false`;
  /// the tiles then hold the state as before).
  fn tiles_sync_until(&mut self, stop: Option<&std::sync::atomic::AtomicBool>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let until = if stop.is_some() { self.race_until } else { None };
    if self.tiles.is_none() {
      // the events' grid, cut to its live cells, on the aligned lattice
      let e = self.sparse.as_ref().expect("an event engine");
      let (gx, gy, w, h, cells) = e.grid();
      // (a copy of the grid and a look at each of its cells come before anything else)
      if until.is_some_and(|t| Instant::now() + Duration::from_secs_f64((w * h) as f64 * 2e-9) > t) {
        self.race_gave_up = true;
        return false;
      }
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
          let Some((id, level)) = self.host.from_grid_until(&g, until) else {
            self.race_gave_up = true;
            return false;
          };
          Root { id, level, x: ax, y: ay }
        }
      };
      self.root = self.normalise(root);
      self.tiles_ahead = false;
      self.tiles_at = Some((self.root, self.generation));
      return true;
    }
    let tiles = self.tiles.as_ref().expect("a tile engine");
    let planes = self.host.geom.planes as usize;
    let mut rows = vec![0u64; planes * 64];
    let mut nodes: Vec<((i32, i32), u32)> = Vec::new();
    for t in 0..tiles.len() as u32 {
      if t % 64 == 0 && until.is_some_and(|u| Instant::now() >= u) {
        self.race_gave_up = true;
        return false;
      }
      if t % 256 == 255 && stop.is_some_and(|s| s.load(Relaxed)) {
        // (the nodes made so far stay in the tables, of no harm, until the next reclaim)
        return false;
      }
      if !tiles.is_live(t) {
        continue;
      }
      for k in 0..planes {
        rows[k * 64..(k + 1) * 64].copy_from_slice(tiles.plane(t, k));
      }
      nodes.push((tiles.position(t), self.host.node_from_rows(&rows)));
    }
    // the square of tiles on the aligned lattice that holds them all
    let (id, level, x, y) = self.host.root_from_blocks(nodes, self.config.align_log2 as usize);
    self.root = self.normalise(Root { id, level, x, y });
    self.tiles_ahead = false;
    self.tiles_at = Some((self.root, self.generation));
    true
  }

  /// [`Core::sync_host`] at the start of a run: given up when the run is interrupted while the
  /// tiles' state is on its way (`false`: the tiles hold it as before).
  fn sync_host_run(&mut self) -> bool {
    if self.host_out() {
      self.chase_end();
    }
    if self.tiles_ahead {
      let stop = self.interrupt.clone();
      if !self.tiles_sync_until(Some(&stop)) {
        return false;
      }
    }
    self.sync_host();
    true
  }

  /// One generation (the odd one of an alternating rule): on the tiles where the content is for
  /// them, else on a dense grid.
  fn one_generation(&mut self) -> (EngineKind, f64, Duration) {
    let t = Instant::now();
    // the tiles wherever they hold the universe in memory, whether or not its content is theirs
    // for a long run: the dense grid spans the whole bounding box, empty or not
    let fits = |c: &Core| {
      let bl = 6.max(c.host.a);
      let blocks = c.host.count_nonempty(c.root.id, c.root.level, bl) << (2 * (bl - 6));
      c.root.level <= 36 && c.root.x.abs() < 1 << 36 && c.root.y.abs() < 1 << 36 && (blocks + 64).saturating_mul(c.rule.planes() as u64 * 1024) <= (c.config.host_memory_limit as f64 * c.config.tuning.plain.start_share) as u64
    };
    if self.tiles.is_some() && (self.tiles_ahead || self.tiles_eligible() || fits(self)) {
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
  /// them. Returns the engine and the generations run: all of them, unless the universe's
  /// interrupt was raised. The recursion then gave up its step (none were run, and the host holds
  /// the state the run began with); plain cells that ran alone stopped after a generation.
  fn duel(&mut self, gens: u64, host: bool, tiles: bool, tiles_done: u64) -> (EngineKind, u64) {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    debug_assert!(host || tiles);
    let t0 = Instant::now();
    let limit = self.config.host_memory_limit;
    let (generation, min_level) = (self.generation, self.min_level());
    // the state the run begins with, renumbered with the memo by the reclaims of the recursion's
    // steps ([`host_run`]), and the engine's count of them
    let mut start = self.root;
    let mut epoch = self.host.reclaim_epoch();
    let mut cap = self.host_step_cap;
    let all = cpu::leaf::threads();
    let few = self.census.3 <= self.config.tuning.race.few_tiles;
    // the GPU joins a run long enough to pay for its upload and short enough for plain cells to
    // finish it (from 2^21 generations on, a dispatch's latency alone, a microsecond a generation,
    // loses to the memo), from the host's state (the tiles' lead does not move it). The recursion
    // runs alone for a millisecond first, unless the content is a wide one for plain cells (many
    // mostly distinct tiles, where the memo seldom finishes at once): many runs are over by then,
    // and the GPU costs them nothing. A grid the GPU lent to the host ([`Core::lend`]) is this
    // state already: the GPU runs on from it at once, whatever the run's length.
    #[cfg(feature = "gpu")]
    let twin = self.gpu.as_ref().is_some_and(|g| g.lent_at(generation));
    #[cfg(not(feature = "gpu"))]
    let twin = false;
    // plain cells held the state when the duel began: a twin on the GPU is then one they fed it
    let plain_held = self.tiles_ahead;
    #[cfg(feature = "gpu")]
    let (g_lo, g_hi) = self.config.tuning.race.gpu_generations;
    #[cfg(feature = "gpu")]
    let gpu_wanted = (host || twin) && (twin || (g_lo..=g_hi).contains(&gens)) && self.config.regime.is_none() && self.config.tuning.racers.gpu && self.gpu.is_some();
    #[cfg(feature = "gpu")]
    if gpu_wanted && !twin && (!tiles || few) {
      let tl = Instant::now();
      let lead = host_lead(&mut self.host, &mut start, gens, min_level, &mut cap, limit, &self.config.tuning.memory, self.config.threads.unwrap_or(1), self.config.tuning.race.host_solo, &mut self.marks);
      self.host_renumbered(start, &mut epoch);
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
        return (EngineKind::Host, gens);
      }
    }
    let tp = Instant::now();
    #[cfg(feature = "gpu")]
    let gpu_side = gpu_wanted && !self.interrupt.load(SeqCst) && (twin || self.race_until.is_none_or(|t| Instant::now() < t)) && {
      if !twin {
        // the GPU takes the state from the root, which holds this generation's
        self.note_host();
      }
      let (h, r, until) = (&self.host, self.root, self.race_until);
      let ready = self.gpu.as_mut().map(|g| {
        if twin {
          g.take_back();
          Ok(true)
        } else {
          g.prepare_dense(h, r, gens, until)
        }
      });
      match ready {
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
    if let Some(t) = self.race_began.take() {
      self.race_cost = t.elapsed();
    }
    self.race_sides = host as u32 + tiles as u32 + gpu_side as u32;
    // who finished first: 1 the recursion, 2 the plain cells, 3 the GPU; 0: nobody (an interrupt)
    let winner = AtomicUsize::new(0);
    // generations the GPU ran, epoch by epoch
    let gpu_ran = std::sync::atomic::AtomicU64::new(0);
    // generations the plain cells ran where they ran alone, and beside the others in a duel
    let mut cells_ran = gens;
    let cells_beside = std::sync::atomic::AtomicU64::new(0);
    let host_out = match (host, tiles, gpu_side) {
      (true, false, false) => {
        // the recursion alone: an interrupt makes it give up its step
        self.host.set_cancel(Some(self.interrupt.clone()));
        let out = host_run(&mut self.host, &mut start, gens, min_level, &mut cap, limit, &self.config.tuning.memory, self.config.threads.unwrap_or(1), None, Some(&self.interrupt), &mut self.marks);
        self.host.set_cancel(None);
        if out.1 == gens {
          winner.store(1, SeqCst);
        }
        Some(out)
      }
      (false, _, false) => {
        // plain cells alone: an interrupt stops them after the generation they are in. In chunks,
        // since nobody runs beside them here: cells that outgrow what plain cells are for (a
        // glider that leaves stretches the events' grid without end) stop, and the caller hands
        // the state to the recursion
        let stop = self.interrupt.clone();
        let mut done = tiles_done;
        // (a core for each challenger that chases them on the host)
        let threads = all.saturating_sub(self.chase_cores()).max(1);
        while done < gens {
          let chunk = (gens - done).min(4096);
          let ran = match (self.tiles.as_mut(), self.sparse.as_mut()) {
            (Some(tl), _) => tl.run_until(chunk, generation + done, threads, None, Some(&stop)),
            (None, Some(ev)) => ev.run(chunk, Some(&stop)),
            (None, None) => unreachable!("no engine of plain cells"),
          };
          done += ran;
          // (what travelling content left behind is dropped now and then)
          if let Some(tl) = self.tiles.as_mut() {
            tl.compact_if_sparse();
          }
          if ran < chunk {
            break;
          }
          if !self.plain_fits() {
            self.plain_outgrown = true;
            break;
          }
        }
        cells_ran = done;
        winner.store(2, SeqCst);
        None
      }
      _ => {
        // the interrupt is the flag that ends the duel as well: whoever finishes raises it for the
        // others, and it is taken down again when somebody finished. (Without the recursion,
        // plain cells and the GPU race on their threads, and this one waits for them.)
        let cancel: Arc<AtomicBool> = self.interrupt.clone();
        // somebody finished: the others' states are of no use any more
        let over = AtomicBool::new(false);
        let tiles_busy = AtomicBool::new(false);
        let host_threads = self.config.threads.unwrap_or(1);
        let (margin, share) = (self.config.tuning.race.incumbent_margin, self.config.tuning.race.challenger_share);
        let knobs = &SideKnobs::of(&self.config.tuning);
        let mem = &self.config.tuning.memory;
        let e = &mut self.host;
        let marks = &mut self.marks[..];
        let (mut tl, mut ev) = if tiles { (self.tiles.as_mut(), self.sparse.as_mut()) } else { (None, None) };
        #[cfg(feature = "gpu")]
        let mut gpu = if gpu_side { self.gpu.as_mut() } else { None };
        let gpu_error: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        if host {
          e.set_cancel(Some(cancel.clone()));
        }
        // the engine stayed with, where it runs in this duel: 1 the recursion, 2 plain cells, 3 the GPU
        let stayed = match self.race_incumbent {
          Some(EngineKind::Host) if host => 1usize,
          Some(EngineKind::HostCells) if tiles => 2,
          Some(EngineKind::GpuSharedTile) if gpu_side => 3,
          _ => 0,
        };
        let par = self.race_par;
        let stayed_done = AtomicBool::new(false);
        let out = std::thread::scope(|sc| {
          let (flag, busy, win, gerr, beside, over, gran, stayed_done) = (&*cancel, &tiles_busy, &winner, &gpu_error, &cells_beside, &over, &gpu_ran, &stayed_done);
          let finish = move |who: usize| {
            if stayed != 0 && stayed != who && !stayed_done.load(SeqCst) {
              // whoever is stayed with keeps its place if it is done within a quarter more of the
              // time: two engines of one pace would else take turns, the state going to and fro
              let until = tr + tr.elapsed().mul_f64(margin);
              while Instant::now() < until && win.load(SeqCst) == 0 && !flag.load(SeqCst) {
                std::thread::yield_now();
              }
            } else if stayed == who && par > 0.0 {
              // the engine stayed with is measured by the pace of its whole time, its slow
              // strides with the others, which one stride of a duel does not show: a challenger
              // that is done before four fifths of that time takes its place
              stayed_done.store(true, SeqCst);
              let until = tr + Duration::from_secs_f64(par * share);
              while Instant::now() < until && win.load(SeqCst) == 0 && !flag.load(SeqCst) {
                std::thread::yield_now();
              }
            }
            if win.compare_exchange(0, who, SeqCst, SeqCst).is_ok() {
              over.store(true, SeqCst);
              flag.store(true, SeqCst);
            }
          };
          let other = tiles.then(|| {
            sc.spawn(move || {
              let done = match (tl.as_mut(), ev.as_mut()) {
                // a core for the recursion, and one for the GPU's thread when it runs: a thread
                // that records and waits for the GPU's epochs loses whole epochs when it waits
                // for a core
                (Some(tl), _) => tiles_side(tl, gens - tiles_done, generation + tiles_done, limit, flag, over, busy, few, knobs, all.saturating_sub(1 + gpu_side as usize).max(1), t0, beside),
                (None, Some(ev)) => sparse_side(ev, gens - tiles_done, limit, flag, few, knobs, t0, beside),
                (None, None) => false,
              };
              if done {
                finish(2);
              }
            })
          });
          #[cfg(feature = "gpu")]
          let device = gpu.take().map(|g| {
            sc.spawn(move || match g.dense_side(gens, generation, flag, gran) {
              Ok(true) => finish(3),
              Ok(false) => {}
              Err(err) => *gerr.lock().unwrap() = Some(err.to_string()),
            })
          });
          let out = host.then(|| host_run(e, &mut start, gens, min_level, &mut cap, limit, mem, host_threads, Some(busy), Some(flag), marks));
          let done = out.is_some_and(|o| o.1 == gens);
          if done {
            finish(1);
          }
          let tj = Instant::now();
          if std::env::var("GHL_GPU_TRACE").is_ok() {
            eprintln!("duel: recursion done ({done}) after {:.3} ms", tr.elapsed().as_secs_f64() * 1e3);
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
          let _ = (gerr, gran);
          out
        });
        e.set_cancel(None);
        if winner.load(SeqCst) != 0 {
          self.interrupt.store(false, SeqCst);
        }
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
    self.host_renumbered(start, &mut epoch);
    let who = winner.load(SeqCst);
    // an interrupt between two epochs of a GPU that ran on from its own grid: it holds the state
    // as it did, some generations on
    #[cfg(feature = "gpu")]
    let gpu_keeps = who == 0 && twin && gpu_side && (self.race_incumbent == Some(EngineKind::GpuSharedTile) || (self.race_incumbent.is_none() && !plain_held)) && self.gpu.as_ref().is_some_and(|g| g.holds_dense());
    #[cfg(not(feature = "gpu"))]
    let gpu_keeps = false;
    // what lost holds no state any more (a grid still lent took no part: the stride that lent it
    // settles it)
    #[cfg(feature = "gpu")]
    if who != 3 && !gpu_keeps {
      if let Some(g) = self.gpu.as_mut().filter(|g| !g.is_lent()) {
        g.invalidate();
      }
    }
    let _ = (twin, plain_held);
    match (who, host_out) {
      (0, _) if gpu_keeps => {
        let ran = gpu_ran.load(SeqCst);
        self.generation += ran;
        self.tiles_ahead = false;
        self.tiles_at = None;
        (EngineKind::GpuSharedTile, ran)
      }
      (0, _) => {
        // interrupted. Plain cells that ran beside the others stopped after a whole generation
        // and keep what they ran; else the host holds the state after the whole steps the
        // recursion did before it gave one up (the state the run began with, if none), and
        // nothing else holds one
        let ran = tiles_done + cells_beside.load(SeqCst);
        if (!host && tiles) || (host && tiles && ran > 0 && self.plain_fits()) {
          self.generation += ran;
          self.tiles_ahead = true;
          self.tiles_at = None;
          return (EngineKind::HostCells, ran);
        }
        self.tiles_ahead = false;
        self.tiles_at = None;
        match host_out {
          Some((r, ran)) if ran > 0 => {
            self.generation += ran;
            self.root = r;
            (EngineKind::Host, ran)
          }
          _ => (EngineKind::Host, 0),
        }
      }
      (1, Some((r, _))) => {
        self.generation += gens;
        self.root = r;
        self.tiles_ahead = false;
        self.tiles_at = None;
        (EngineKind::Host, gens)
      }
      (3, _) => {
        // the GPU holds the state: the host takes it when it is read
        self.generation += gens;
        self.tiles_ahead = false;
        self.tiles_at = None;
        (EngineKind::GpuSharedTile, gens)
      }
      _ => {
        if cells_ran > 0 {
          self.generation += cells_ran;
          self.tiles_ahead = true;
          self.tiles_at = None;
        }
        (EngineKind::HostCells, cells_ran)
      }
    }
  }

  /// `gens` generations on the host's engines: a duel of the recursion and the tiles
  /// ([`Core::duel`]), or one of them. Returns what ran: engine, generations, cell-updates, time;
  /// fewer generations than asked for after an interrupt.
  fn race(&mut self, gens: u64, host: bool, tiles: bool) -> Vec<(EngineKind, u64, f64, Duration)> {
    let t = Instant::now();
    if host && !self.sync_host_run() {
      return Vec::new();
    }
    let synced = t.elapsed();
    let mut tiles_done = 0u64;
    let mut tiles = tiles;
    if tiles {
      let stop = self.interrupt.clone();
      if !self.tiles_load_until(Some(&stop)) {
        if !(host && self.race_gave_up) || stop.load(std::sync::atomic::Ordering::SeqCst) {
          return Vec::new();
        }
        // the state did not reach the tiles in the time a race has: they sit this one out
        tiles = false;
      }
    }
    if tiles {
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
    let (kind, ran) = if tiles_done == gens {
      self.generation += gens;
      self.tiles_ahead = true;
      self.tiles_at = None;
      (EngineKind::HostCells, gens)
    } else {
      self.duel(gens, host, tiles, tiles_done)
    };
    if tracing() {
      eprintln!("{:10.3} race: {gens} generations, recursion {host}, plain cells {tiles}: state to the recursion {:.3} ms, {:.3} ms in all; {ran} run by {kind:?}", trace_ms(), synced.as_secs_f64() * 1e3, t.elapsed().as_secs_f64() * 1e3);
    }
    if ran == 0 {
      return Vec::new();
    }
    #[cfg(feature = "gpu")]
    if kind == EngineKind::GpuSharedTile {
      let cu = self.gpu.as_ref().map_or(0.0, |g| g.active_cells()) * ran as f64;
      self.sched.cycles.reset();
      self.trace = None;
      // (the copies the host took for the duels the GPU won)
      self.memory_check(false);
      return vec![(kind, ran, cu, t.elapsed())];
    }
    let cells = if self.tiles_ahead { self.tiles.as_ref().map_or_else(|| self.sparse.as_ref().map_or(0.0, |e| e.area() as f64), |t| t.len() as f64 * 4096.0) } else { self.bbox_cells_cached() };
    self.sched.cycles.reset();
    self.trace = None;
    self.memory_check(true);
    vec![(kind, ran, cells * ran as f64, t.elapsed())]
  }

  /// A run of `generations` generations without a time budget; `only`: the engine to run alone
  /// (the configuration's, or the one a run of strides stays with).
  fn run_cpu(&mut self, generations: u64, only: Option<Regime>, hub: &Hub) -> StepReport {
    let t0 = Instant::now();
    self.bulk = true;
    let mut rep = StepReport::default();
    let note = |core: &mut Core, rep: &mut StepReport, gens: u64, out: (EngineKind, f64, Duration)| {
      core.account(out.0, gens, out.1, out.2);
      rep.add(out.0, gens, out.1, out.2);
      rep.epochs += 1;
    };
    let mut left = generations;
    // a few generations at a time (a UI stepping): no race, and tiles that hold the state keep it;
    // so do plain cells that run alone
    let small = generations < self.config.tuning.race.min_generations;
    // the race is held without the recursion: plain cells hold the state, the GPU has it from
    // them ([`Core::feed_gpu`]), and the quadtree is not made within the pause
    let mut no_host = false;
    if !((small || only == Some(Regime::PlainCells)) && self.tiles_ahead) {
      let fed = self.gpu_fed();
      // (a state known not to get there in time is not sent on its way)
      if (fed && self.too_large()) || !self.sync_host_run() {
        if fed && !self.interrupt.load(std::sync::atomic::Ordering::SeqCst) {
          no_host = true;
        } else {
          // interrupted while the state was on its way to the recursion: nothing ran
          rep.interrupted = true;
          rep.wall = t0.elapsed();
          rep.generation = self.generation;
          return rep;
        }
      }
      if !no_host && self.root.level < self.min_level() {
        self.root = self.normalise(self.root);
      }
    }
    if left > 0 && self.needs_parity_step() {
      let out = self.one_generation();
      note(self, &mut rep, 1, out);
      left -= 1;
    }
    let body = if self.rule.alternates() { left & !1 } else { left };
    let mut ran = 0u64;
    if body > 0 {
      // plain cells that hold the state but have outgrown what they are for hand it back first
      if self.tiles_ahead && !self.plain_fits() {
        self.plain_outgrown = true;
      }
      loop {
        if self.plain_outgrown {
          // the recursion takes the state and the rest of the run
          self.plain_outgrown = false;
          self.sync_host();
          self.tiles_at = None;
          self.pin = None;
          self.census = (self.root.id, self.root.level, false, u64::MAX);
          match (self.tiles.as_mut(), self.sparse.as_mut()) {
            (Some(t), _) => t.clear(),
            (None, Some(e)) => e.release(),
            (None, None) => {}
          }
        }
        let rest = if self.rule.alternates() { (body - ran) & !1 } else { body - ran };
        if rest == 0 {
          break;
        }
        let racers = self.config.tuning.racers;
        // (plain cells that hold the state run whoever races, as they alone have it)
        let for_tiles = only != Some(Regime::HostRecursion) && (self.tiles_ahead || (racers.plain && self.tiles_eligible()));
        let (host, tiles) = if (only == Some(Regime::PlainCells) && for_tiles) || (no_host && self.tiles_ahead) {
          (false, true)
        } else if small || (!racers.host && for_tiles) {
          (!for_tiles, for_tiles)
        } else {
          (true, for_tiles)
        };
        if host && self.root.level < self.min_level() {
          self.root = self.normalise(self.root);
        }
        self.host_alone = host && !tiles;
        for (kind, gens, cu, wall) in self.race(rest, host, tiles) {
          ran += gens;
          note(self, &mut rep, gens, (kind, cu, wall));
        }
        if !self.plain_outgrown {
          break;
        }
      }
    }
    if ran < body {
      rep.interrupted = true;
    } else if left > body {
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
      self.publish_simple(hub, Regime::HostRecursion, rep.generations, e, rep.cell_updates, rep.wall);
    }
    if !self.tiles_ahead {
      hub.serve(self);
    }
    rep
  }

  /// `gens` generations as one stride of a run of many (a session's frames, a time budget). While
  /// the winner of a duel is stayed with, every stride goes to it, alone and from the state it
  /// holds, whatever the stride's length: nothing is carried between the engines' structures from
  /// stride to stride. A duel is held when no engine is stayed with and the stride has 64
  /// generations or more; shorter strides then go to plain cells where the content is theirs, as
  /// those of [`Core::run_cpu`] do.
  ///
  /// Content changes while it runs, and with it the engine that runs it fastest. So whoever is
  /// stayed with is raced again ([`Core::race_due`]), the GPU as well as the host's engines, in
  /// the background ([`chase`]): the engine stayed with runs this stride and the next ones, while
  /// the others take a copy of one generation and run after it on threads of their own. Before
  /// the stride they are told where it ends, after it one of them may take the engine's place
  /// ([`Core::chase_after`]); one that was done with the stride first ends it. A race asked for
  /// ([`Universe::race_again`]) is a duel held in the stride, as is the GPU's hand-over of a
  /// grid that outgrew a run of strides.
  fn stride(&mut self, gens: u64, hub: &Hub) -> StepReport {
    self.striding = true;
    // (strides go on after this one: the GPU's grid gets room for what follows)
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_mut() {
      g.set_horizon(4096);
    }
    // the challengers of a chase may run to the end of this stride, and one may take the place
    // of the engine stayed with at its end
    let g0 = self.generation;
    self.chase.observed = hub.observers.load(std::sync::atomic::Ordering::Relaxed) > 0;
    self.chase_aim(g0, gens);
    let mut rep = self.stride_of(gens, hub);
    let mut cut = self.chase_after(g0, gens, &mut rep);
    // a challenger that was done first ended the stride, and did not take it over after all (it
    // moved on, or failed): the engine stayed with runs the rest
    let mut again = 0;
    while cut && rep.generations < gens && again < 4 && !self.interrupt.load(std::sync::atomic::Ordering::SeqCst) {
      again += 1;
      let (g1, rest) = (self.generation, gens - rep.generations);
      self.chase_aim(g1, rest);
      let mut r = self.stride_of(rest, hub);
      cut = self.chase_after(g1, rest, &mut r);
      for (e, et) in &r.by_engine {
        rep.add(*e, et.generations, et.cell_updates, et.wall);
      }
      rep.epochs += r.epochs;
      rep.wall += r.wall;
      rep.generation = r.generation;
      rep.interrupted = r.interrupted;
    }
    #[cfg(feature = "gpu")]
    if let Some(g) = self.gpu.as_mut() {
      g.set_horizon(0);
    }
    self.striding = false;
    rep
  }

  /// The stride itself: who is raced, the race or the engine's own stride, and what is kept of
  /// either ([`Core::stride`] sets the scene around it).
  fn stride_of(&mut self, gens: u64, hub: &Hub) -> StepReport {
    if !self.cpu_bulk() {
      return self.run(gens, None, hub);
    }
    let k = log2_floor(gens);
    let began = Instant::now();
    let tp = self.config.tuning.pin;
    let (first_hold, strikes) = (tp.first_hold, tp.strikes);
    #[cfg(feature = "gpu")]
    let gen0 = self.generation;
    // the engine to go back to where the race cannot be held, and whether the GPU lent its grid
    let mut back: Option<Pin> = None;
    #[allow(unused_mut)]
    let mut lent = false;
    // plain cells gave the GPU their state for the race
    #[allow(unused_mut, unused_variables)]
    let mut fed = false;
    // a race asked for is held in this stride, whatever it takes, and so is the GPU's hand-over
    // of a grid that outgrew a run of strides; a stride without an engine stayed with may need
    // every engine: whatever chases ends first
    if self.chase_busy() && ((self.race_now && gens >= 64) || self.gpu_outgrown()) {
      self.chase_end();
    } else if self.pin.is_none() {
      // (the engines of its challengers that are not back yet sit the duel out)
      self.chase_stop();
      if self.host_out() {
        // the recursion's engine is not back yet: whoever holds the state runs the stride (a duel
        // would wait for the engine, a challenger at a lower priority than this thread)
        let holder = if self.tiles_ahead { Some(EngineKind::HostCells) } else { self.gpu_holds_dense().then_some(EngineKind::GpuSharedTile) };
        if let Some(engine) = holder {
          self.pin = Some(Pin { engine, k, since: began, hold: first_hold, seen: [0.0; 32], strikes: 0, ran: 0, busy: Duration::ZERO, best: f64::INFINITY });
        }
      }
    }
    // a race that is due otherwise is a chase: held in the background, the engine stayed with
    // running on with this stride and the ones after it (where nobody is stayed with, whoever
    // holds the state outside the quadtree is, from here on)
    if !self.race_now && self.config.regime.is_none() && !self.chase_busy() && !self.gpu_outgrown() {
      let due = match self.pin {
        Some(p) => (self.chase_rested() && self.race_due(&p, gens)).then_some(p.engine),
        None if gens >= 64 => {
          if self.tiles_ahead {
            Some(EngineKind::HostCells)
          } else {
            self.gpu_holds_dense().then_some(EngineKind::GpuSharedTile)
          }
        }
        None => None,
      };
      if let Some(engine) = due {
        let p = *self.pin.get_or_insert(Pin { engine, k, since: began, hold: first_hold, seen: [0.0; 32], strikes: 0, ran: 0, busy: Duration::ZERO, best: f64::INFINITY });
        if p.strikes >= strikes {
          // the content changed: how long the last winners lasted says nothing any more
          self.last_pin = None;
          if self.look_base > 0.0 {
            self.look_failed(Duration::ZERO);
          }
        }
        if self.chase_rested() && self.chase_start(engine, k, chase::Why::Due) && tracing() {
          eprintln!("stride: {engine:?} is raced again after {:.3} s ({}), in the background", p.since.elapsed().as_secs_f64(), if p.strikes >= strikes { "its pace changed" } else if p.since.elapsed() > p.hold { "its time is over" } else { "its strides changed" });
        }
      }
    }
    // who is raced in this stride: the engine stayed with when a race was asked for, when its
    // grid outgrew a run of strides, or when a regime is fixed; and where nobody is stayed with,
    // whoever holds the state outside the quadtree, as if it were (any other race is a chase,
    // above)
    let in_stride = self.race_now || self.gpu_outgrown() || self.config.regime.is_some();
    let incumbent = match self.pin {
      Some(p) => (in_stride && self.race_due(&p, gens)).then_some(p),
      None if gens >= 64 && self.config.regime.is_none() => {
        let holder = if self.tiles_ahead { Some(EngineKind::HostCells) } else { self.gpu_holds_dense().then_some(EngineKind::GpuSharedTile) };
        holder.map(|engine| Pin { engine, k, since: began, hold: first_hold, seen: [0.0; 32], strikes: 0, ran: 0, busy: Duration::ZERO, best: f64::INFINITY })
      }
      None => None,
    };
    // plain cells whose state did not reach the quadtree within the pause the last time, and
    // has not shrunk since, are not raced: they go on, and are looked at again after twice the
    // time
    let incumbent = match incumbent {
      Some(p) if gens >= 64 && !self.race_now && self.config.regime.is_none() && p.engine == EngineKind::HostCells && self.too_large() && !self.has_gpu() => {
        self.pin = Some(Pin { since: began, strikes: 0, hold: (p.hold * 2).clamp(tp.hold.0, tp.hold.1), ..p });
        None
      }
      other => other,
    };
    {
      if let Some(p) = incumbent {
        // a race that was asked for takes the time it takes; so does the state's way to plain
        // cells for strides too short for a duel, which is no race
        let pause = ((gens >= 64 || p.engine == EngineKind::GpuSharedTile) && !self.race_now && self.config.regime.is_none()).then_some(self.race_pause);
        if p.strikes >= strikes {
          // the content changed: how long the last winners lasted says nothing any more
          self.last_pin = None;
          if self.look_base > 0.0 {
            self.look_failed(Duration::ZERO);
          }
        }
        self.pin = None;
        // (a race that cannot be held is tried again after twice the time)
        back = Some(Pin { since: began, strikes: 0, hold: (p.hold * 2).clamp(tp.hold.0, tp.hold.1), ..p });
        // (the pace of its time so far goes with it into the race; its next time starts anew)
        self.race_until = pause.map(|d| began + d);
        #[cfg(feature = "gpu")]
        if p.engine == EngineKind::HostCells && gens >= 64 {
          fed = self.feed_gpu(gens);
        }
        #[cfg(feature = "gpu")]
        if p.engine == EngineKind::GpuSharedTile && self.gpu_outgrown() {
          // the grid is given up: the host takes its blocks whatever that takes (they are few
          // where a grid outgrew its content), and its engines race among themselves
          if self.lend(None) {
            if let Some(g) = self.gpu.as_mut() {
              g.invalidate();
            }
            self.race_until = None;
          } else {
            self.pin = back.take();
            self.race_until = None;
            self.race_now = false;
          }
        } else if p.engine == EngineKind::GpuSharedTile {
          lent = self.lend(pause);
          if !lent {
            // its state does not come down within the pause: the GPU goes on
            self.pin = back.take();
            self.race_until = None;
            self.race_now = false;
            self.races.not_held += 1;
          }
        }
        if tracing() {
          eprintln!("stride: {:?} is raced again after {:.3} s ({}){}", p.engine, p.since.elapsed().as_secs_f64(), if p.strikes >= strikes { "its pace changed" } else if self.race_now { "asked for" } else if p.since.elapsed() > p.hold { "its time is over" } else { "nobody was stayed with" }, if lent { format!(", from a copy taken in {:.3} ms", began.elapsed().as_secs_f64() * 1e3) } else if self.pin.is_some() { ": no copy of its state within the pause, it goes on".to_string() } else { String::new() });
        }
      }
    }
    // what ran of this stride before a race was given up
    let mut before: Option<StepReport> = None;
    if self.pin.is_none() {
      if gens >= 64 {
        self.race_now = false;
      }
      self.race_began = Some(began);
      self.race_sides = 0;
      self.race_incumbent = back.map(|p| p.engine);
      // (the recursion's pace is another at every stride's length: no par for it)
      self.race_par = match back {
        Some(p) if p.engine != EngineKind::Host && p.ran >= self.config.tuning.race.par_after.0 && p.busy >= self.config.tuning.race.par_after.1 => gens as f64 * p.busy.as_secs_f64() / p.ran as f64,
        _ => 0.0,
      };
      let rep = self.run_cpu(gens, self.config.regime, hub);
      self.race_incumbent = None;
      self.race_par = 0.0;
      self.race_began = None;
      self.race_until = None;
      let gave_up = std::mem::take(&mut self.race_gave_up);
      #[cfg(feature = "gpu")]
      if lent || fed {
        // a grid still lent took no part: where the GPU held the state it is the state yet if
        // nothing ran; else it is stale, or a copy of what plain cells hold
        let same = self.generation == gen0;
        if let Some(g) = self.gpu.as_mut().filter(|g| g.is_lent()) {
          if same && lent {
            // (a copy plain cells took of it is theirs no more)
            g.take_back();
            self.tiles_ahead = false;
            self.tiles_at = None;
          } else {
            g.invalidate();
          }
        }
      }
      if gave_up && rep.generations < gens && !lent && back.is_some() && !self.interrupt.load(std::sync::atomic::Ordering::SeqCst) {
        // the state did not reach the other engines within the pause (nobody interrupted the
        // run): whoever holds it goes on with the rest of this stride, and the time spent counts
        // as a race's cost
        self.race_cost = began.elapsed();
        self.pin = back;
        self.races.not_held += 1;
        if self.tiles_ahead {
          self.gave_up_at = Some(self.plain_size());
        }
        if tracing() {
          eprintln!("stride: no race within {:.3} ms, {:?} goes on", self.race_pause.as_secs_f64() * 1e3, self.pin.map(|p| p.engine));
        }
        if self.looking {
          // a look that could not be held: its 64 generations are not this frame's to run
          self.pin = None;
          let mut rep = rep;
          rep.interrupted = false;
          return rep;
        }
        before = Some(rep);
      } else {
        let winner = rep.by_engine.iter().max_by_key(|e| e.1.generations).map(|e| e.0);
        if let (Some(p), Some(engine)) = (back, winner.or(back.map(|p| p.engine))) {
          if self.race_sides >= 2 {
            // (a race that ended at its deadline was held: nobody finished, and nothing changes)
            self.races.held += 1;
            self.races.from_gpu += lent as u64;
            self.races.changed += (!rep.interrupted && engine != p.engine) as u64;
          } else if gave_up && !rep.interrupted {
            // the incumbent ran alone: the others were not ready in time
            self.races.not_held += 1;
          }
        }
        // (a race from the GPU's grid has a winner whatever the stride's length)
        if let (true, Some(engine), false, None) = (gens >= 64 || lent, winner, rep.interrupted, self.config.regime) {
          if matches!(engine, EngineKind::Host | EngineKind::HostCells | EngineKind::GpuSharedTile) {
            self.pin_hold = if self.last_pin == Some(engine) { (self.pin_hold * 2).min(tp.hold.1) } else { tp.hold.0 };
            self.last_pin = Some(engine);
            self.pin = Some(Pin { engine, k, since: Instant::now(), hold: self.pin_hold, seen: [0.0; 32], strikes: 0, ran: 0, busy: Duration::ZERO, best: f64::INFINITY });
          }
        } else if let Some(p) = back {
          // a race that was not decided (it was interrupted, or the stride was too short for a
          // duel's winner): whoever was raced goes on where it holds the state as before, and is
          // raced again when its time is over, not in the next stride
          let holds = match p.engine {
            EngineKind::HostCells => self.tiles_ahead,
            EngineKind::GpuSharedTile => self.gpu_holds_dense(),
            _ => !self.tiles_ahead && !self.gpu_holds_dense(),
          };
          if holds && rep.interrupted {
            self.pin = Some(p);
          }
        }
        return rep;
      }
    }
    let pin = self.pin.expect("an engine that is stayed with");
    let rest = gens - before.as_ref().map_or(0, |r| r.generations.min(gens));
    let mut rep = match pin.engine {
      EngineKind::Host => self.run_cpu(rest, Some(Regime::HostRecursion), hub),
      EngineKind::HostCells => self.run_cpu(rest, Some(Regime::PlainCells), hub),
      _ => self.gpu_stride(rest, hub),
    };
    if let Some(b) = before {
      for (e, et) in &b.by_engine {
        rep.add(*e, et.generations, et.cell_updates, et.wall);
      }
      rep.epochs += b.epochs;
      rep.wall = began.elapsed();
    }
    if let Some(p) = self.pin.as_mut() {
      p.ran += rep.generations;
      p.busy += rep.wall;
      if rep.generations > 0 && rep.wall >= tp.min_timed {
        p.best = p.best.min(rep.wall.as_secs_f64() / rep.generations as f64);
      }
    }
    if let (Some(p), false) = (self.pin.as_mut(), rep.interrupted) {
      // strides of one length tell whether the content changed (a longer stride runs at another
      // pace by itself: the recursion's results, the GPU's latency); those too short to time say
      // nothing
      if rep.generations == gens && rep.wall >= tp.min_timed && p.engine != EngineKind::Host {
        let (r, at) = (rep.gens_per_s() as f32, (k as usize).min(31));
        let was = p.seen[at];
        if was == 0.0 {
          p.seen[at] = r;
        } else if r > tp.off_pace as f32 * was || r < was / tp.off_pace as f32 {
          p.strikes += 1;
        } else {
          p.strikes = 0;
          p.seen[at] = was + (r - was) * tp.pace_weight as f32;
        }
      }
    }
    rep
  }

  /// Whether the engine stayed with is raced again in a stride of `gens` generations. It is when
  /// its time is over (a second at first, twice as long each time the same engine wins again,
  /// sixteen seconds at most), and when its pace changed: four strides in a row that ran twice as
  /// fast or half as fast as strides of their length had before, in either direction, since
  /// content that became easier may have become easier still for another engine. Plain cells are
  /// raced as well when the strides have become sixteen times longer than the one they were
  /// chosen at (the recursion may carry those), and the recursion when they have become shorter
  /// than a duel's 64 generations (a short step costs it every cell). The recursion's pace
  /// counts for nothing here: it changes by itself from stride to stride, with what the memo
  /// knows of each. No race is held before fifty times what the last
  /// one cost has passed (the state's way to the engines that did not hold it), which bounds
  /// what all of them cost at a fiftieth of the run. A stride shorter than a duel's 64 generations
  /// is no race among the host's engines (plain cells take it, as ever); the GPU is raced in it
  /// all the same, from its own grid, since a GPU chosen for long strides is seldom the one for
  /// single generations.
  ///
  /// Such a race is a chase ([`chase`]): held in the background, it holds no stride up, and no
  /// other is due while it is in progress or for as long after it as it took. What is held in a
  /// stride is a race that was asked for ([`Universe::race_again`]), which takes the time it
  /// takes, and the hand-over of a GPU's grid that outgrew a run of strides.
  fn race_due(&self, p: &Pin, gens: u64) -> bool {
    if self.race_now || (p.engine == EngineKind::GpuSharedTile && self.gpu_outgrown()) {
      return true;
    }
    if self.config.regime.is_none() && !self.chase_rested() {
      return false;
    }
    let k = log2_floor(gens);
    // (the recursion's pace is the pace of its step: one chosen at a duel's stride or a longer
    // one says nothing about strides shorter than a duel's, where it steps every cell)
    let tp = &self.config.tuning.pin;
    if self.config.regime.is_some() || (p.engine == EngineKind::HostCells && k >= p.k + tp.rerace_k_step) || (p.engine == EngineKind::Host && k < 6 && p.k >= 6) {
      return true;
    }
    let age = p.since.elapsed();
    self.race_now || self.long_now || (age >= self.race_cost * tp.rerace_age && (p.strikes >= tp.strikes || age > p.hold)) || (p.engine == EngineKind::GpuSharedTile && self.gpu_outgrown())
  }

  /// The GPU's grid has grown beyond what a run of strides keeps there (content that spreads):
  /// its state goes to the host's engines, block by block as ever.
  fn gpu_outgrown(&self) -> bool {
    #[cfg(feature = "gpu")]
    {
      self.gpu.as_ref().is_some_and(|g| g.holds_dense() && g.outgrown())
    }
    #[cfg(not(feature = "gpu"))]
    {
      false
    }
  }

  /// The state plain cells hold, to the GPU as they hold it: the rows of their tiles, or the
  /// events' cells, written into a dense grid that is the state's twin for the duel that follows
  /// ([`crate::gpu::GpuCore::feed_dense`]). The quadtree has no part in it, so the GPU joins a
  /// race from a state whose quadtree would take longer to make than a race may pause; the
  /// grid's words are written within that pause or not at all.
  #[cfg(feature = "gpu")]
  fn feed_gpu(&mut self, gens: u64) -> bool {
    let (lo, hi) = self.config.tuning.race.gpu_generations;
    if !self.tiles_ahead || !(lo..=hi).contains(&gens) || self.config.regime.is_some() || !self.config.tuning.racers.gpu {
      return false;
    }
    let (until, generation) = (self.race_until, self.generation);
    let Some(g) = self.gpu.as_mut() else { return false };
    #[cfg(target_arch = "x86_64")]
    let tiles = self.tiles.as_ref();
    #[cfg(not(target_arch = "x86_64"))]
    let tiles: Option<&()> = None;
    let out = match (tiles, self.sparse.as_ref()) {
      #[cfg(target_arch = "x86_64")]
      (Some(t), _) => {
        let Some(bbox) = t.bbox() else { return false };
        g.feed_dense(bbox, gens, generation, until, &mut |data, ww, planes, gx0| {
          for i in 0..t.len() as u32 {
            let (tx, ty) = t.position(i);
            let (cx, cy) = (tx as i64 * 64, ty as i64 * 64);
            // (a tile outside the box of the live cells holds none)
            if cx + 64 <= bbox.0 || cx >= bbox.2 || cy + 64 <= bbox.1 || cy >= bbox.3 {
              continue;
            }
            let group = 1 + ((cx - gx0) / 32) as usize;
            for k in 0..planes {
              for (y, &v) in t.plane(i, k).iter().enumerate() {
                let row = cy + y as i64 - bbox.1;
                if v != 0 && row >= 0 && row < bbox.3 - bbox.1 {
                  let at = (row as usize * ww + group) * planes + k;
                  data[at] = v as u32;
                  data[at + planes] = (v >> 32) as u32;
                }
              }
            }
          }
        })
      }
      (_, Some(e)) => {
        let Some(bbox) = e.bbox() else { return false };
        let (ex, ey, ew, _, cells) = e.grid();
        g.feed_dense(bbox, gens, generation, until, &mut |data, ww, planes, gx0| {
          for y in bbox.1..bbox.3 {
            let row = &cells[(y - ey) as usize * ew + (bbox.0 - ex) as usize..(y - ey) as usize * ew + (bbox.2 - ex) as usize];
            for (i, &s) in row.iter().enumerate() {
              if s != 0 {
                let x = bbox.0 + i as i64 - gx0;
                let at = ((y - bbox.1) as usize * ww + 1 + (x / 32) as usize) * planes;
                for k in 0..planes {
                  data[at + k] |= ((s as u32 >> k) & 1) << (x % 32);
                }
              }
            }
          }
        })
      }
      _ => return false,
    };
    match out {
      Ok(fed) => fed,
      Err(e) => {
        eprintln!("ghl: GPU engine disabled after an error: {e}");
        self.gpu_error = Some(e.to_string());
        self.gpu = None;
        false
      }
    }
  }

  /// Whether the GPU holds a twin of the state plain cells hold ([`Core::feed_gpu`]).
  fn gpu_fed(&self) -> bool {
    #[cfg(feature = "gpu")]
    {
      self.tiles_ahead && self.gpu.as_ref().is_some_and(|g| g.lent_at(self.generation))
    }
    #[cfg(not(feature = "gpu"))]
    {
      false
    }
  }

  /// How large the state of plain cells is, in what its way to the quadtree goes by: tiles of
  /// 64×64 cells, or as many cells of the events' grid.
  fn plain_size(&self) -> usize {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = self.tiles.as_ref() {
      return t.len();
    }
    self.sparse.as_ref().map_or(0, |e| e.area() as usize / 4096)
  }

  /// Plain cells hold a state at least seven tenths as large as the one whose way to the
  /// quadtree was last given up for the pause.
  fn too_large(&self) -> bool {
    self.tiles_ahead && self.gave_up_at.is_some_and(|n| self.plain_size() as f64 >= n as f64 * self.config.tuning.pin.too_large)
  }

  /// The state the GPU holds, into the quadtree as well: the host holds it from here on, and the
  /// GPU's grid stays as its twin for the duel that follows, in which the GPU runs on from the
  /// grid itself ([`Core::duel`]). `false` where the GPU holds no dense grid.
  ///
  /// The copy is of the grid's live blocks of 64×64 cells, gathered on the GPU, so that it costs
  /// what the content is, not the box around it; plain cells take the same blocks as their
  /// tiles. With a `pause`, the copy is made within it or not at all (`false`: the GPU holds the
  /// state as it did).
  #[cfg(feature = "gpu")]
  fn lend(&mut self, pause: Option<Duration>) -> bool {
    let (align, generation) = (self.config.align_log2 as usize, self.generation);
    let host = &mut self.host;
    let Some(g) = self.gpu.as_mut() else { return false };
    let blocks = match g.lend(host, generation, pause) {
      crate::gpu::Lent::Yes(blocks) => blocks,
      crate::gpu::Lent::TooLarge(n) => {
        if tracing() {
          eprintln!("stride: the GPU's grid has {n} live blocks of 64x64: more than come down within {:.3} ms", pause.unwrap_or_default().as_secs_f64() * 1e3);
        }
        return false;
      }
      crate::gpu::Lent::No => return false,
    };
    // plain cells take the blocks as they are: a tile is a block's rows, an event's cell a bit
    // of each plane
    let mut rows = vec![0u64; blocks.planes * 64];
    #[allow(unused_mut)]
    let mut plain = false;
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = self.tiles.as_mut() {
      t.clear();
      for (s, &(bx, by)) in blocks.pos.iter().enumerate() {
        blocks.rows(s, &mut rows);
        let i = t.tile_at(bx, by);
        for k in 0..blocks.planes {
          t.plane_mut(i, k).copy_from_slice(&rows[k * 64..(k + 1) * 64]);
        }
      }
      t.prepare();
      plain = true;
    }
    if let (false, Some(e), false) = (plain, self.sparse.as_mut(), blocks.len() == 0) {
      let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
      for &(bx, by) in &blocks.pos {
        x0 = x0.min(bx as i64 * 64);
        y0 = y0.min(by as i64 * 64);
        x1 = x1.max(bx as i64 * 64 + 64);
        y1 = y1.max(by as i64 * 64 + 64);
      }
      // the events take a cell in forty nanoseconds or so, and their grid is as large as the
      // box: cells that are not taken within the pause, or a box the events are not made for,
      // stay with the GPU
      let live: u64 = blocks.words.chunks_exact(blocks.planes).map(|w| w.iter().fold(0u32, |a, &v| a | v).count_ones() as u64).sum();
      let in_time = self.race_until.is_none_or(|t| Instant::now() + Duration::from_secs_f64(live as f64 * 4e-8 + ((x1 - x0) * (y1 - y0)) as f64 * 1e-9) <= t);
      if in_time && e.takes(x0, y0, x1, y1, self.config.tuning.plain.events_cells.0 as usize) {
        e.load((x0, y0, x1, y1), &mut |f| {
          for (s, &(bx, by)) in blocks.pos.iter().enumerate() {
            blocks.rows(s, &mut rows);
            for y in 0..64usize {
              let mut any = (0..blocks.planes).fold(0u64, |a, k| a | rows[k * 64 + y]);
              while any != 0 {
                let x = any.trailing_zeros() as usize;
                any &= any - 1;
                let state = (0..blocks.planes).fold(0u8, |a, k| a | ((((rows[k * 64 + y] >> x) & 1) as u8) << k));
                f(bx as i64 * 64 + x as i64, by as i64 * 64 + y as i64, state);
              }
            }
          }
        });
        plain = true;
      }
    }
    // the quadtree in the time that is left (plain cells came first: they are the cheaper to
    // give the state to, and the likelier to win a short stride)
    let until = pause.and(self.race_until);
    let root = match self.gpu.as_mut() {
      Some(g) => g.lend_root(&mut self.host, &blocks, align, until),
      None => None,
    };
    match root {
      Some(root) => {
        self.root = self.normalise(root);
        self.tiles_ahead = false;
        self.tiles_at = plain.then_some((self.root, self.generation));
        // (the quadtree holds the state the GPU lent it)
        self.note_host();
      }
      None if plain => {
        // the quadtree would not have been made in time: plain cells hold the copy alone, and
        // the race is held without the recursion
        self.tiles_ahead = true;
        self.tiles_at = None;
        self.gave_up_at = Some(self.plain_size());
      }
      None => {
        // nobody on the host can take the state in time
        if let Some(g) = self.gpu.as_mut() {
          g.take_back();
        }
        return false;
      }
    }
    true
  }

  fn gpu_holds_dense(&self) -> bool {
    #[cfg(feature = "gpu")]
    {
      self.gpu.as_ref().is_some_and(|g| g.holds_dense())
    }
    #[cfg(not(feature = "gpu"))]
    {
      false
    }
  }

  /// A look for a faster engine found none, or none that lasted: the next one waits twice as long
  /// as the last (a second at first, sixteen at most), and fifty times what this one cost.
  fn look_failed(&mut self, cost: Duration) {
    let tb = &self.config.tuning.budget;
    let (wait, most) = (cost * tb.look_wait, tb.look_hold.1);
    self.look_at = Some(Instant::now() + self.look_hold.max(wait));
    self.look_hold = (self.look_hold * 2).min(most);
    self.look_base = 0.0;
    self.look_strikes = 0;
  }

  /// A stride on the dense grid the GPU holds since it won a duel, epoch by epoch; an interrupt
  /// ends it between two epochs. Without the grid (an edit or a rewind took the state back to the
  /// host) the next duel decides again.
  fn gpu_stride(&mut self, gens: u64, hub: &Hub) -> StepReport {
    #[cfg(feature = "gpu")]
    {
      use std::sync::atomic::Ordering::SeqCst;
      if self.gpu.as_ref().is_some_and(|g| g.holds_dense()) {
        let t0 = Instant::now();
        let mut rep = StepReport::default();
        let mut left = gens;
        while left > 0 && !self.interrupt.load(SeqCst) {
          let gen0 = self.generation;
          let g = self.gpu.as_mut().expect("a GPU");
          match g.dense_epoch_alone(left, gen0) {
            Ok((ran, cu, wall)) => {
              self.generation += ran;
              left -= ran;
              self.account(EngineKind::GpuSharedTile, ran, cu, wall);
              rep.add(EngineKind::GpuSharedTile, ran, cu, wall);
              rep.epochs += 1;
            }
            Err(e) => {
              self.gpu_failed(&e);
              break;
            }
          }
        }
        rep.interrupted = left > 0;
        rep.wall = t0.elapsed();
        rep.generation = self.generation;
        self.publish_simple(hub, Regime::SharedTile, rep.generations, EngineKind::GpuSharedTile, rep.cell_updates, rep.wall);
        return rep;
      }
    }
    self.pin = None;
    self.run_cpu(gens, self.config.regime, hub)
  }

  /// Strides within a time budget, `cap` generations at most. The stride is a power of two that
  /// grows while one takes less than three tenths of the budget and shrinks when one takes more
  /// than three quarters, remembered from call to call; what the budget leaves after it goes to
  /// shorter strides, where the engine's time goes with the generations (plain cells; the
  /// recursion keeps to one step, whose results it memoizes; the GPU, whose stride has a
  /// dispatch's latency in it whatever its length, takes 16 generations at the least and grows
  /// its stride up to half the budget). The watch interrupts a stride that is still running when
  /// the budget is over by half.
  ///
  /// Where the pace is below 64 generations a stride no duel would ever be held, and an engine
  /// that needs a longer stride to show itself (the recursion on content it knows, the GPU) would
  /// never be found. So now and then, as long as no engine is stayed with and there is one to
  /// find, one stride of 64 generations is run as a duel all the same, with the time a race may
  /// take ([`Universe::set_race_pause`]; a frame's at the least).
  /// Plain cells run in it as ever and keep what they ran if it is interrupted, so a look that
  /// finds nothing costs the state's way into the quadtree and little else. The first look comes
  /// when the run is a quarter of a second old; a look that found nothing, or an engine that
  /// then ran no faster than plain cells had, is followed by the next after twice the time (from
  /// a second up to sixteen) and fifty times what the look cost.
  ///
  /// A stride that holds a duel (nobody is stayed with, or whoever is has to show itself again:
  /// [`Core::race_due`]) has the state's way to the other engines in it: it gets the time for
  /// that as well, and says nothing about the pace.
  ///
  /// The recursion's stride is a step, and its pace that of the step: it takes 64 generations at
  /// the least, a stride it finished is not made shorter, and one it gave up at the deadline is
  /// taken up again by the next call (see where a stride comes late, below). Plain cells and
  /// the GPU are raced at sixteen times their stride now and then, so that the recursion can
  /// show itself where it would win (see `long`, below).
  fn run_for(&mut self, budget: Duration, cap: u64, hub: &Hub, watch: &Watch) -> StepReport {
    use std::sync::atomic::Ordering::SeqCst;
    let t0 = Instant::now();
    let mut rep = StepReport::default();
    let mut left = cap;
    // the longest stride: a run with an end of its own (a session's step, a pace caught up) stops
    // there, and its strides may grow up to it (a step to a generation far ahead is crossed in
    // strides the recursion makes as long as it can, not in strides of 2^30)
    // (62: the generation a run stops at is below 2^62)
    let tb = self.config.tuning.budget;
    let (gpu_pace, host_pace) = tb.min_pace_log2;
    let max_pace = if cap >= UNENDING { tb.max_pace_log2 } else { 62 };
    // a shorter stride that fills what the budget leaves
    let mut fill: Option<u32> = None;
    self.chase.budget = budget;
    self.slicing = true;
    // the memo's tables made larger ahead of need take a part of the frame, once a call, and the
    // strides the rest (a reclaim under way builds tables of its own)
    let mut grown = false;
    while left > 0 && self.generation < 1 << 62 {
      if self.grow_due && !grown && self.reclaim_job.is_none() && !self.host_out() {
        grown = true;
        let slice = (budget.saturating_sub(t0.elapsed()) / 2).max(Duration::from_micros(300));
        self.grow_due = !self.host.grow_turn(Instant::now() + slice);
      }
      // a reclaim of the memo in parts takes what is left of the frame (a little at the least),
      // and nothing runs meanwhile: the frame is cut, and the next call takes the next turn
      if self.reclaim_job.is_some() {
        let slice = budget.saturating_sub(t0.elapsed()).max(Duration::from_micros(400));
        if self.reclaim_turn(slice) {
          break;
        }
      }
      let on_gpu = matches!(self.pin, Some(p) if p.engine == EngineKind::GpuSharedTile);
      // the GPU's stride: a dispatch of its active tiles at the least
      // the recursion runs the strides: it is stayed with, or the content is for nobody else
      let on_host = matches!(self.pin, Some(p) if p.engine == EngineKind::Host) || (self.pin.is_none() && self.host_alone && !self.tiles_ahead);
      // (the recursion's pace is that of its step: a generation at a time costs it every cell,
      // so it takes a duel's 64 generations at the least)
      let pace = self.pace_k.min(max_pace).max(if on_gpu { gpu_pace } else if on_host { host_pace } else { 0 });
      // a look: nobody is stayed with, single generations set the pace, and there is somebody to
      // find (the recursion and the GPU beside plain cells; the GPU beside the recursion)
      // (a look is a chase: plain cells go on with their single generations while the others
      // run after them, [`Core::chase_start`]; what it found is settled when it ends)
      let look = false;
      if fill.is_none() && pace < 6 && left >= 64 && self.pin.is_none() && self.config.regime.is_none() && self.pace_gen > 0.0 && self.tiles_ahead && !self.chase_busy() {
        match self.look_at {
          // the first of this run
          None => self.look_at = Some(Instant::now() + tb.first_look),
          Some(t) if Instant::now() >= t && self.chase_rested() => {
            let k = pace.min(log2_floor(left));
            self.pin = Some(Pin { engine: EngineKind::HostCells, k, since: Instant::now(), hold: self.config.tuning.pin.hold.1, seen: [0.0; 32], strikes: 0, ran: 0, busy: Duration::ZERO, best: f64::INFINITY });
            if !self.chase_start(EngineKind::HostCells, k, chase::Why::Look(self.pace_gen)) {
              self.pin = None;
              self.look_failed(Duration::ZERO);
            }
          }
          Some(_) => {}
        }
      }
      let k = fill.unwrap_or(pace).min(log2_floor(left));
      // the GPU is raced in a stride that can hold a duel: when a race is asked for and its
      // strides are shorter, this one is of 64 generations
      let k = if on_gpu && k < 6 && left >= 64 && self.race_now { 6 } else { k };
      // a duel held in the stride: nobody is stayed with and the state is in the quadtree (the
      // first after a start, an edit, a rewind), or a race was asked for; a race of an engine
      // stayed with is a chase, in the background
      let duel = k >= 6 && self.config.regime.is_none() && ((self.pin.is_none() && !self.tiles_ahead && !self.gpu_holds_dense()) || self.race_now || self.gpu_outgrown()) && !(self.pin.is_none() && on_host);
      // plain cells and the GPU never reach by themselves the long strides in which the recursion
      // shows its pace (a settled universe, a circuit that counts: 2^30 generations in the time
      // of 64). So a linear engine that is stayed with is raced at sixteen times its stride now
      // and then, within the time of a usual race: the recursion wins it by finishing, and
      // whoever is stayed with keeps what it ran when nobody does, so that such a race costs it
      // the state's copy and no more. What the recursion memoized of a stride it did not finish
      // stays, and the next such race takes it up from there: a quarter of a second after the
      // engine was chosen, then twice as long after each one the recursion did not win (four
      // seconds at most), and fifty times what a race costs
      let linear = self.pin.is_some_and(|p| p.engine != EngineKind::Host);
      let now = Instant::now();
      let long_due = fill.is_none() && linear && self.config.regime.is_none() && match (self.long_at, self.pin) {
        (None, _) => {
          self.long_at = Some(now + self.long_hold);
          false
        }
        (Some(t), Some(p)) => now >= t && p.since.elapsed() >= self.race_cost * self.config.tuning.pin.rerace_age,
        _ => false,
      };
      // (such a race is a chase as well: the recursion runs after the engine stayed with, and
      // takes its place if it gets ahead of it; it is settled when it ends)
      if long_due && self.chase_rested() {
        if let Some(p) = self.pin {
          if !self.chase_start(p.engine, k, chase::Why::Long) {
            self.long_hold = (self.long_hold * 2).min(tb.long_hold.1);
            self.long_at = Some(Instant::now() + self.long_hold);
          }
        }
      }
      let long = false;
      // a single generation runs to its end: a universe too large for the budget still advances
      if duel {
        watch.arm(Instant::now() + budget + budget / 2 + self.race_pause);
      } else if !look && k > 0 {
        watch.arm(t0 + budget + budget / 2);
      }
      let base = self.pace_gen;
      let t = Instant::now();
      self.looking = look;
      // a challenger that leapt ahead, faster, gets a stride that ends where it stands (within
      // what the call asked for): it ends that stride at once and takes it over
      let gens = match self.chase_lead() {
        Some(h) if fill.is_none() && !duel && !look && h - self.generation <= left => h - self.generation,
        _ => 1u64 << k,
      };
      let pinned = self.pin.map(|p| p.engine);
      let r = self.stride(gens, hub);
      // (a challenger that took over in the stride set the strides of its own: [`Core::chase_switch`])
      let switched = self.pin.map(|p| p.engine) != pinned;
      self.looking = false;
      if long {
        self.long_now = false;
        if matches!(self.pin, Some(p) if p.engine == EngineKind::Host) {
          self.long_hold = tb.long_hold.0;
          self.long_at = None;
        } else {
          self.long_hold = (self.long_hold * 2).min(tb.long_hold.1);
          self.long_at = Some(Instant::now() + self.long_hold);
        }
      }
      let dt = t.elapsed();
      let late = watch.disarm();
      if tracing() {
        eprintln!("{:10.3} run_for: stride 2^{k}{}: {} generations in {:.3} ms by {:?}{}{}", trace_ms(), if look { " (a look)" } else if long { " (a long race)" } else if duel { " (a duel)" } else if fill.is_some() { " (filling)" } else { "" }, r.generations, dt.as_secs_f64() * 1e3, r.by_engine.iter().map(|e| e.0).collect::<Vec<_>>(), if late { ", past the deadline" } else { "" }, if r.interrupted { ", interrupted" } else { "" });
      }
      for (e, et) in &r.by_engine {
        rep.add(*e, et.generations, et.cell_updates, et.wall);
      }
      rep.epochs += r.epochs;
      left -= r.generations.min(left);
      if look {
        match self.pin {
          Some(p) if r.generations == 64 && !late && p.engine != EngineKind::HostCells => {
            // found: stayed with from here on, as long as it runs faster than plain cells did
            self.look_base = base;
            self.look_strikes = 0;
            self.look_hold = tb.look_hold.0;
            self.look_at = None;
            self.pace_k = 6;
          }
          _ => {
            // nobody finished in time, or plain cells did: they go on
            if self.pin.is_some_and(|p| p.engine == EngineKind::HostCells) {
              self.pin = None;
            }
            self.look_failed(dt);
          }
        }
      }
      if late {
        // the stride was too long for the budget: shorter ones from here on
        self.interrupt.store(false, SeqCst);
        if on_host && !look && !long && r.generations == 0 && self.look_base > 0.0 && { self.look_strikes += 1; self.look_strikes >= tb.look_strikes.0 } {
          // the recursion was found by a look, at the strides of plain cells, and gives up the
          // longer ones it gets since: what it was found by tells nothing about those, and plain
          // cells go on (as with one found that ran no faster)
          self.pin = None;
          self.pace_k = 0;
          self.look_failed(dt);
        } else if on_host && !look && !long && r.generations == 0 {
          // the recursion gave its step up at the deadline. What it memoized of it stays, so the
          // same stride is taken up again in the next call and gets further each time (no frame
          // comes meanwhile: nothing changed, and the session cuts none); a stride that has not
          // been finished for a second is made half as long, and gets a second in its turn
          match self.host_stalled {
            Some(t) if t.elapsed() >= tb.stall => {
              self.pace_k = k.saturating_sub(1);
              self.host_stalled = Some(Instant::now());
              // (and whoever else can take the state gets a race for it)
              if let Some(p) = self.pin.as_mut() {
                p.hold = Duration::ZERO;
              }
            }
            Some(_) => self.pace_k = k,
            None => {
              self.pace_k = k;
              self.host_stalled = Some(Instant::now());
            }
          }
        } else if on_host && !look && !long && r.generations > 0 {
          // the recursion finished its stride past the deadline (what a reclaim had dropped,
          // content new to it): its step stays, since a shorter one is another step, of which it
          // has learned nothing at the levels above it, and whose first strides would be the
          // longer (tens of milliseconds where this one took a few; a stride it cannot finish is
          // made shorter after a second, above)
          self.host_stalled = None;
          self.pace_k = k;
        } else if !look && !long {
          self.pace_k = k.saturating_sub(2);
        }
        break;
      }
      if r.interrupted || self.interrupt.load(SeqCst) {
        rep.interrupted = true;
        break;
      }
      if r.generations == 0 {
        break;
      }
      let per = dt.as_secs_f64() / r.generations as f64;
      let on_gpu = matches!(self.pin, Some(p) if p.engine == EngineKind::GpuSharedTile);
      if !look && !duel && !switched {
        if self.look_base > 0.0 && self.pin.is_some() && fill.is_none() {
          // what a look found has to be faster than what it replaced, or it is let go again
          self.look_strikes = if per > tb.look_strikes.1 * self.look_base { self.look_strikes + 1 } else { self.look_strikes.saturating_sub(1) };
          if self.look_strikes >= tb.look_strikes.0 {
            self.pin = None;
            self.pace_k = 0;
            self.look_failed(dt);
          }
        }
        if self.pin.is_none() || self.look_base == 0.0 {
          self.pace_gen = if self.pace_gen > 0.0 { 0.5 * (self.pace_gen + per) } else { per };
        }
        if fill.is_none() {
          // (a stride with a dispatch's latency in it is as well twice as long; a stride the
          // recursion finished is not made shorter: a shorter one is another step, of which it
          // knows nothing)
          let (grow, shrink) = if on_gpu { tb.stride_band_gpu } else { tb.stride_band };
          if dt < budget.mul_f64(grow) {
            // (the recursion's stride grows fourfold: a stride of another length is another step,
            // of which it has learned nothing at the levels above the step's, and it gets from 64
            // generations to 2^30 in half the strides that it would else)
            // (a stride the end of the run made shorter than the pace's says nothing of the pace:
            // a key's single generation leaves the pace of the run before it as it was)
            self.pace_k = (k + if on_host { 2 } else { 1 }).min(max_pace).max(self.pace_k);
          } else if dt > budget.mul_f64(shrink) && k > 0 && !on_host {
            self.pace_k = k - 1;
          }
        }
        if on_host && r.generations > 0 {
          self.host_stalled = None;
        }
      }
      // what is next: the pace's stride if it fits what is left, else the longest shorter one
      let rest = budget.saturating_sub(t0.elapsed()).as_secs_f64();
      let want = self.pace_k.min(max_pace);
      if per * (1u64 << want) as f64 <= rest {
        fill = None;
        continue;
      }
      // the recursion keeps to one step: its results are results of that step
      let recursion = match self.pin {
        Some(p) => p.engine == EngineKind::Host,
        None => !self.tiles_ahead,
      };
      let least = if on_gpu { (1u64 << gpu_pace) as f64 } else { 1.0 };
      let fit = rest * tb.fill / per;
      if recursion || fit < least || want == 0 {
        break;
      }
      fill = Some(log2_floor(fit as u64).min(want - 1));
    }
    self.slicing = false;
    rep.wall = t0.elapsed();
    rep.generation = self.generation;
    rep
  }

  fn has_gpu(&self) -> bool {
    #[cfg(feature = "gpu")]
    {
      self.gpu.is_some() || self.gpu_out()
    }
    #[cfg(not(feature = "gpu"))]
    {
      false
    }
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
  match kernel_class(rule, false) {
    KernelClass::LifeLike => "adder tree".into(),
    KernelClass::Circuit => format!("circuit ({} gates)", rule.network().map(|n| n.gates().len()).unwrap_or(0)),
    KernelClass::Lut => "LUT".into(),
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

/// An sRGB channel as linear light.
fn srgb_to_linear(c: u8) -> f32 {
  let v = c as f32 / 255.0;
  if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}
