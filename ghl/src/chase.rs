//! Races in the background: a chase. The engine a run of strides stays with ([`Pin`]) is raced
//! again as the content changes, and the state of one generation `G` has to reach the other
//! engines for that. Held in a stride, that way is a pause (a quadtree built from the tiles of
//! plain cells or from the GPU's grid, tiles filled from the quadtree, a grid uploaded), and a
//! state too large for the pause was never raced. A chase holds no stride up: the engine stayed
//! with keeps every stride and every frame, while
//!
//! * the state of `G` is copied without a wait: the live tiles of plain cells or the events' live
//!   blocks at memory speed, into a buffer written beforehand ([`Core::chase_prepare`]), the GPU's
//!   live blocks by a read-back that is looked at between strides,
//!   the quadtree's nodes of 64×64 cells in slices of [`CHASE_SLICE`] between strides;
//! * each challenger is taken out of the universe onto a thread of its own, at a priority below
//!   the universe's (the tiles, the events, the GPU's engines, and the recursion's engine with the
//!   kept states, whose place a stand-in takes meanwhile), takes the copy into its own structures
//!   there, and runs from `G` after the generation of the engine stayed with, never past the end
//!   of the stride in progress (but for the recursion's leaps, below);
//! * a challenger that stands at the generation a stride ended at takes the place of the engine
//!   stayed with if it ran that far at a quarter less time a generation (the same state, by
//!   exactness); one that stands at the end of a stride the engine stayed with is still running
//!   ends that stride, once a quarter more of the time it took has passed, and takes its place
//!   there, as the first to finish a duel would; one that is not faster, falls behind, takes twice
//!   as long a generation, or has not caught up within [`RUN_TIME`] is dropped (and drops out by
//!   itself between strides when nobody looks);
//! * in a chase for the recursion's long strides, which plain cells and the GPU never reach, the
//!   recursion leaps past the strides of the engine stayed with: sixteen times their length from
//!   `G`, four times as far again each time it lands not faster, and once more as far from where
//!   it landed faster, which has to be faster as well and fit [`LEAP_FRAMES`] frames; then a stride
//!   is made to end where it stands ([`Core::chase_lead`]), and it ends that stride at once and
//!   takes it over.
//!
//! The universe takes a challenger's engine from a slot that the challenger's thread locks only
//! while it runs: a hand-over waits for no thread. An edit and a rewind stop a chase without
//! waiting ([`Core::chase_stop`]): the engines come back holding nothing when their threads are
//! done, and the universe runs without them meanwhile. A bulk `step`, a race asked for, and
//! anything that needs the recursion's engine or the kept states while the recursion chases wait
//! for them ([`Core::chase_end`]).

use std::{
  sync::{
    atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::SeqCst},
    Arc, Mutex, OnceLock,
  },
  thread::JoinHandle,
  time::{Duration, Instant},
};

use super::*;

/// The longest a chase's own work holds a stride up on the universe's thread: a slice of the
/// quadtree's way to the others, a look at the GPU's read-back, a hand-over; but for the copy of
/// plain cells, which cannot wait for their next generation and is one copy at memory speed of
/// what lives in them (1 to 3 ms for the 6 MB of a ROM of 9.5 million cells of 32 states).
/// Measured as [`crate::query::Races::longest_hold`].
pub const CHASE_SLICE: Duration = Duration::from_millis(1);
/// How long the state of `G` may take to reach the challengers (the quadtree's slices, the GPU's
/// read-back) before the chase is given up.
const COPY_TIME: Duration = Duration::from_secs(1);
/// How long a challenger may take to bring the state into its structures on its thread.
const LOAD_TIME: Duration = Duration::from_secs(2);
/// How long a challenger may run without taking the place of the engine stayed with.
const RUN_TIME: Duration = Duration::from_secs(2);
/// A challenger that has run this long and is further behind than when it began is dropped.
const LOSING_AFTER: Duration = Duration::from_millis(250);
/// Blocks of 64×64 cells beyond which the quadtree's state is not copied for the others (2^28
/// cells: more than plain cells and the GPU's grids are for in a run of strides).
const MAX_BLOCKS: usize = 1 << 16;
/// Blocks in a part of the quadtree's copy: the copy goes into parts of this many that are
/// never grown, since a grown buffer is moved (16 MB in a slice: 6 ms).
const PART: usize = 1 << 10;
/// The buffer of a copy of plain cells is kept for the next one up to this size (bytes): a copy
/// into fresh memory spends half its time in page faults, which more threads do not share.
const KEEP_BYTES: usize = 64 << 20;
/// A challenger that caught up takes the place of the engine stayed with if a generation took it
/// less than the engine's time by this factor (two engines of one pace would else take turns).
const MARGIN: f64 = 1.25;
/// A leap of the recursion that landed faster is made once more, as far, from where it landed:
/// it takes the place of plain cells or the GPU only if that one is faster as well and its step
/// took no more than this many frames' time. A step of the recursion is given up at a deadline
/// only now and then on content new to it (a ROM, `squares.rle`: a hundred milliseconds and more),
/// and the strides it takes over are of the leap's length.
const LEAP_FRAMES: u32 = 8;
/// The margin of the recursion over plain cells or the GPU: its pace at their strides says little
/// of its pace at the longer ones it gets once it holds the state (a ROM that is no faster in
/// leaps, where its steps are given up at every deadline), so it takes their place only where it
/// is clearly faster (the counter, a gun: tenfold and more).
const HOST_MARGIN: f64 = 2.0;

/// The state of one generation as blocks of 64×64 cells on the lattice of 64 cells: what every
/// engine takes.
pub(crate) struct Rows {
  pub planes: usize,
  pub pos: Vec<(i32, i32)>,
  /// block `s`, plane `k`, row `y` at `(s * planes + k) * 64 + y`; bit `x` the cell at `x`
  pub rows: Vec<u64>,
}

impl Rows {
  fn new(planes: usize) -> Rows {
    Rows { planes, pos: Vec::new(), rows: Vec::new() }
  }
  fn block(&self, s: usize) -> &[u64] {
    let bw = self.planes * 64;
    &self.rows[s * bw..(s + 1) * bw]
  }
  /// Without the blocks that hold no live cell (a copy of the tiles takes every tile).
  fn compact(mut self) -> Rows {
    let bw = self.planes * 64;
    let mut j = 0;
    for s in 0..self.pos.len() {
      if self.rows[s * bw..(s + 1) * bw].iter().any(|&v| v != 0) {
        if j != s {
          self.rows.copy_within(s * bw..(s + 1) * bw, j * bw);
          self.pos[j] = self.pos[s];
        }
        j += 1;
      }
    }
    self.pos.truncate(j);
    self.rows.truncate(j * bw);
    self
  }
}

/// The state of `G` as it was copied, before it is made [`Rows`] on a challenger's thread.
enum Frozen {
  Rows(Rows),
  /// the quadtree's blocks: `Rows` whose `rows` are the last of the parts (of [`PART`] blocks)
  Parts(Rows, Vec<Vec<u64>>),
  /// the events' live blocks: block `s` at `pos[s]` (in blocks of 64), its 64×64 cells from
  /// `cells[4096 s]`, row by row, a state each
  Cells { pos: Vec<(i32, i32)>, cells: Vec<u8> },
  #[cfg(feature = "gpu")]
  Blocks(crate::gpu::Blocks),
}

impl Frozen {
  fn into_rows(self, planes: usize, keep: &Mutex<Buffers>) -> Rows {
    match self {
      Frozen::Rows(r) => r.compact(),
      Frozen::Parts(last, parts) => {
        let mut rows = Vec::with_capacity(last.pos.len() * planes * 64);
        for p in parts.iter().chain([&last.rows]) {
          rows.extend_from_slice(p);
        }
        Rows { planes, pos: last.pos, rows }
      }
      Frozen::Cells { pos, cells } => {
        let bw = planes * 64;
        let mut rows = vec![0u64; pos.len() * bw];
        for (s, block) in cells.chunks_exact(4096).enumerate() {
          let out = &mut rows[s * bw..(s + 1) * bw];
          for (y, line) in block.chunks_exact(64).enumerate() {
            for (x, &c) in line.iter().enumerate() {
              for k in 0..planes {
                out[k * 64 + y] |= (((c >> k) & 1) as u64) << x;
              }
            }
          }
        }
        keep.lock().unwrap().keep_cells(cells);
        Rows { planes, pos, rows }
      }
      #[cfg(feature = "gpu")]
      Frozen::Blocks(b) => {
        let mut out = Rows::new(planes);
        let mut buf = vec![0u64; planes * 64];
        for s in 0..b.len() {
          b.rows(s, &mut buf);
          out.pos.push(b.pos[s]);
          out.rows.extend_from_slice(&buf);
        }
        out
      }
    }
  }
}

/// The copy every challenger of a chase loads from, made [`Rows`] once by whichever needs it first.
struct Source {
  frozen: Mutex<Option<Frozen>>,
  rows: OnceLock<Rows>,
  planes: usize,
  /// where its buffers go when the challengers are done with it
  keep: Arc<Mutex<Buffers>>,
}

impl Source {
  fn rows(&self) -> &Rows {
    self.rows.get_or_init(|| self.frozen.lock().unwrap().take().expect("the copy").into_rows(self.planes, &self.keep))
  }
}

impl Drop for Source {
  fn drop(&mut self) {
    let mut b = self.keep.lock().unwrap();
    match (self.rows.take(), self.frozen.get_mut().unwrap().take()) {
      (Some(r), _) | (None, Some(Frozen::Rows(r))) => b.keep_rows(r.rows),
      (None, Some(Frozen::Cells { cells, .. })) => b.keep_cells(cells),
      _ => {}
    }
  }
}

/// The buffers of the last copy of plain cells, already in memory, for the next one ([`KEEP_BYTES`]).
#[derive(Default)]
pub(crate) struct Buffers {
  rows: Vec<u64>,
  cells: Vec<u8>,
  /// a thread of the pool makes them ready ([`Core::chase_prepare`])
  preparing: bool,
}

impl Buffers {
  // (kept at their full length, written to the end on the thread that hands them back, so that
  // the copy into them writes no more than it copies)
  fn keep_rows(&mut self, mut v: Vec<u64>) {
    if v.capacity() * 8 <= KEEP_BYTES && v.capacity() > self.rows.len() {
      v.resize(v.capacity(), 0);
      self.rows = v;
    }
  }
  fn keep_cells(&mut self, mut v: Vec<u8>) {
    if v.capacity() <= KEEP_BYTES && v.capacity() > self.cells.len() {
      v.resize(v.capacity(), 0);
      self.cells = v;
    }
  }
}

/// `v` of `n` elements, its old content left where it is (to be overwritten).
fn sized<T: Copy + Default>(mut v: Vec<T>, n: usize) -> Vec<T> {
  if v.len() >= n {
    v.truncate(n);
  } else {
    v.resize(n, T::default());
  }
  v
}

/// What a challenger's thread and the universe's thread share.
struct Shared {
  /// the challenger runs up to this generation (the end of the stride in progress)
  target: AtomicU64,
  /// the generation its engine holds, between two of its runs
  at: AtomicU64,
  /// it stands at or past its target and waits
  parked: AtomicBool,
  /// it took the state and runs
  running: AtomicBool,
  /// it could not take the state, or outgrew what it is for, or failed
  failed: AtomicBool,
  stop: Arc<AtomicBool>,
  /// nanoseconds in its runs
  busy: AtomicU64,
  error: Mutex<Option<String>>,
  /// the stride in progress (0: none) and the generation it ends at: a challenger that stands
  /// there while the engine stayed with is still running it ends that stride
  /// ([`Shared::interrupt`]), after a quarter of the time the stride had taken when it got there
  stride: AtomicU64,
  end: AtomicU64,
  /// the universe's interrupt, and whether this challenger raised it
  interrupt: Arc<AtomicBool>,
  raised: AtomicBool,
  /// the seconds a generation took the engine stayed with (the bits of an `f64`; infinite while it
  /// ran none): a challenger ends a stride only where it is faster by the margin
  inc_pace: AtomicU64,
  /// the challenger's thread is done with it
  done: AtomicBool,
  /// whether it ends a stride it stands at the end of: by its pace (0), never (1: a leap not
  /// confirmed yet), always (2: a leap confirmed)
  end_rule: AtomicU8,
}

/// A challenger's engine, out of the universe while it chases.
enum Eng {
  /// the recursion's engine with the universe's kept states, the universe's own root last among
  /// them (a reclaim renumbers them all), the root the challenger holds, and the longest step
  Host { e: Box<Engine>, marks: Vec<Option<Mark>>, root: Root, cap: u32 },
  #[cfg(target_arch = "x86_64")]
  Tiles(Box<cpu::tiles::Tiles>),
  Sparse(Box<cpu::sparse::Sparse>),
  #[cfg(feature = "gpu")]
  Gpu(Box<crate::gpu::GpuCore>),
}

impl Eng {
  fn kind(&self) -> EngineKind {
    match self {
      Eng::Host { .. } => EngineKind::Host,
      #[cfg(target_arch = "x86_64")]
      Eng::Tiles(_) => EngineKind::HostCells,
      Eng::Sparse(_) => EngineKind::HostCells,
      #[cfg(feature = "gpu")]
      Eng::Gpu(_) => EngineKind::GpuSharedTile,
    }
  }
}

/// A challenger.
struct Side {
  kind: EngineKind,
  /// the GPU's engines (the universe has a GPU while they chase)
  gpu: bool,
  /// the recursion's engine
  host: bool,
  sh: Arc<Shared>,
  /// its engine: the challenger's thread holds the lock while it runs, the universe takes the
  /// engine from here while it waits (no wait for the thread to be scheduled), or once the
  /// thread is done
  slot: Arc<Mutex<Option<Eng>>>,
  /// the pool's thread it runs on (back to the pool when it is done)
  worker: Worker,
  /// the generation its target is held at while it stands ahead of the engine stayed with
  held: Option<u64>,
  /// when it was first seen running, and how far it was behind then
  ran_from: Option<(Instant, u64)>,
  /// the generation the recursion leaps to in a chase for its long strides (0: none), past the
  /// strides of the engine stayed with; a stride is then made to end there ([`Core::chase_lead`])
  lead: u64,
  /// the length of that leap: fourfold the last one's while it is not faster (its strides grow
  /// so once it holds the state)
  leap: u64,
  /// a leap made once more, as far, to confirm one that landed faster: where it began, and the
  /// side's busy time then ([`LEAP_FRAMES`])
  confirm: Option<(u64, u64)>,
  /// the leap was confirmed: the side takes the place of the engine stayed with where it stands
  confirmed: bool,
}

impl Side {
  fn aim(&self, target: u64) {
    if self.sh.target.swap(target, SeqCst) != target {
      self.worker.thread.unpark();
    }
  }
  fn stop(&self) {
    self.sh.stop.store(true, SeqCst);
    self.worker.thread.unpark();
  }
  /// Its thread is done with it: the engine, if the universe has not taken it, is in its slot.
  fn done(&self) -> bool {
    self.sh.done.load(SeqCst)
  }
  /// Wait for that.
  fn wait(&self) {
    if !self.done() {
      // (the universe waits for it: no lower priority than the universe's thread meanwhile)
      self.worker.priority(0);
    }
    while !self.done() {
      self.worker.thread.unpark();
      std::thread::sleep(Duration::from_micros(200));
    }
  }
  /// Seconds a generation took it so far.
  fn pace(&self, g0: u64) -> f64 {
    let ran = self.sh.at.load(SeqCst).saturating_sub(g0);
    self.sh.busy.load(SeqCst) as f64 * 1e-9 / ran.max(1) as f64
  }
}

/// Why a chase was held: a race that was due, a look for a faster engine than plain cells at
/// single generations (with the seconds a generation took them), a race for the recursion's
/// long strides.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Why {
  Due,
  Look(f64),
  Long,
}

/// The way of `G`'s state out of the quadtree, in slices: the kept root, the reclaims of the
/// engine when the walk began, and the nodes still to open (top-left cell, level, ID: a walk
/// depth first, so that at most three per level wait, and a state of more blocks than the
/// challengers take is told after that many, however large the universe).
struct TreeCopy {
  slot: usize,
  epoch: u64,
  open: Vec<(i64, i64, usize, u32)>,
  /// the blocks' places, and the part being filled ([`PART`])
  rows: Rows,
  /// the parts filled
  parts: Vec<Vec<u64>>,
}

impl TreeCopy {
  fn fresh(planes: usize) -> Rows {
    Rows { planes, pos: Vec::new(), rows: Vec::with_capacity(PART * planes * 64) }
  }
}

enum Copying {
  Tree(TreeCopy),
  /// the GPU's read-back is under way
  #[cfg(feature = "gpu")]
  Gpu,
  Done,
}

/// The engines a chase takes out of the universe.
#[derive(Clone, Copy, Default)]
struct Want {
  host: bool,
  plain: bool,
  gpu: bool,
}

/// A chase in progress.
pub(crate) struct Chase {
  g0: u64,
  began: Instant,
  incumbent: EngineKind,
  copy: Copying,
  want: Want,
  sides: Vec<Side>,
  /// the generations the engine stayed with ran since `G`, and the time its strides took
  inc_ran: u64,
  inc_busy: Duration,
  /// the fewest seconds a generation took it in a stride of its stay (infinite: unknown, and for
  /// the recursion, whose pace is another at every stride's length)
  inc_best: f64,
  /// time spent on the universe's thread
  spent: Duration,
  k: u32,
  why: Why,
  /// a challenger ran
  ran: bool,
}

/// The chases of a universe.
#[derive(Default)]
pub(crate) struct Chases {
  cur: Option<Box<Chase>>,
  /// challengers that were stopped and are finishing what they were doing, their engines with
  /// them
  retiring: Vec<Side>,
  /// no chase begins before this
  pub(super) rest_until: Option<Instant>,
  /// what stands in for the recursion's engine while it chases
  spare: Option<Box<Engine>>,
  /// the generation the stride in progress ends at, and the strides so far
  aim: u64,
  strides: u64,
  /// the budget of the last run within a time budget (the first stride of an engine that took
  /// over is sized by it)
  pub(crate) budget: Duration,
  /// observers read the quadtree between strides: the recursion does not chase
  pub(crate) observed: bool,
  pool: Pool,
  buffers: Arc<Mutex<Buffers>>,
}

impl Drop for Chases {
  fn drop(&mut self) {
    // (the universe ends its chases first; this only keeps a thread from running on its own)
    if let Some(c) = self.cur.as_ref() {
      for s in &c.sides {
        s.stop();
      }
    }
    for s in &self.retiring {
      s.stop();
    }
  }
}

/// A thread of the pool challengers run on ([`Pool`]).
struct Worker {
  tx: std::sync::mpsc::Sender<Box<dyn FnOnce() + Send>>,
  thread: std::thread::Thread,
  handle: Option<JoinHandle<()>>,
}

impl Worker {
  /// Set the thread's priority (Windows' scale: 0 normal, -1 below).
  fn priority(&self, p: i32) {
    #[cfg(windows)]
    {
      use std::os::windows::io::AsRawHandle;
      if let Some(h) = self.handle.as_ref() {
        // (the handle of a thread this pool owns and has not joined)
        os::SetThreadPriority(h.as_raw_handle() as isize, p);
      }
    }
    let _ = p;
  }
}

/// Threads the challengers run on, kept from chase to chase: a thread that starts costs what
/// every library the process loaded does for it (a millisecond and more where a GPU's driver is
/// loaded), which a stride must not wait for; they wait parked, at a priority below the
/// universe's.
#[derive(Default)]
struct Pool {
  idle: Vec<Worker>,
}

impl Pool {
  /// A thread for a job: an idle one, or a new one where none is.
  fn take(&mut self) -> Worker {
    if let Some(w) = self.idle.pop() {
      return w;
    }
    let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send>>();
    let handle = std::thread::Builder::new()
      .name("ghl-chase".into())
      .spawn(move || {
        while let Ok(job) = rx.recv() {
          // (each job at the challengers' priority: one the universe waited for was raised)
          below_normal();
          job();
        }
      })
      .expect("a thread for the chases");
    Worker { tx, thread: handle.thread().clone(), handle: Some(handle) }
  }
  fn give_back(&mut self, w: Worker) {
    self.idle.push(w);
  }
}

impl Drop for Pool {
  fn drop(&mut self) {
    // (the universe ended its chases: every thread is idle, and ends with its channel)
    let handles: Vec<JoinHandle<()>> = self.idle.iter_mut().filter_map(|w| w.handle.take()).collect();
    self.idle.clear();
    for h in handles {
      let _ = h.join();
    }
  }
}

/// Everything a challenger's thread needs to know.
#[derive(Clone, Copy)]
struct Params {
  g0: u64,
  planes: usize,
  alternates: bool,
  align: usize,
  min_level: usize,
  host_threads: usize,
  plain_threads: usize,
  memory_limit: u64,
  /// how much faster a generation must take this challenger to end a stride
  margin: f64,
}

/// The cells of node `node` of 64×64 cells (its top-left cell at `(nx, ny)`) into `out`, 64 rows
/// per plane.
fn node_rows(host: &Engine, node: u32, nx: i64, ny: i64, out: &mut [u64]) {
  let geom = host.geom;
  let (side, planes) = (geom.side, geom.planes as usize);
  host.for_each_tile(node, 6.max(host.a), nx, ny, &mut |x, y, id| {
    let words = host.tile_words(id);
    let (ox, oy) = ((x & 63) as usize, (y & 63) as usize);
    for k in 0..planes {
      let p = &mut out[k * 64 + oy..k * 64 + oy + side];
      let w = &words[k * geom.wpp..(k + 1) * geom.wpp];
      match side {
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
}

/// A root of at least `min` levels, its corner kept.
fn grown(e: &mut Engine, mut r: Root, min: usize) -> Root {
  while r.level < min {
    let z = e.empty(r.level);
    r.id = e.intern(r.level + 1, [r.id, z, z, z]);
    r.level += 1;
  }
  r
}

/// A copy of `words` into `out`, on several threads where it is large: what a copy of plain
/// cells' state costs is the memory's speed.
fn copy_rows(out: &mut [u64], parts: &[(usize, usize)], src: &[u64], bw: usize) {
  // (the blocks at `parts[s] = (source offset, words)`; on one thread, at memory speed: 6 MB
  // in 1.0 to 1.3 ms on 4 cores of 2015, where threads of their own made it 1.4 to 2.2)
  for (s, &(at, n)) in parts.iter().enumerate() {
    out[s * bw..s * bw + n].copy_from_slice(&src[at..at + n]);
  }
}

/// The calling thread at a priority below the others': where every core is busy, a challenger
/// waits, not the universe's thread or the engine stayed with.
fn below_normal() {
  #[cfg(windows)]
  {
    // THREAD_PRIORITY_BELOW_NORMAL, of the calling thread (its pseudo-handle)
    os::SetThreadPriority(os::GetCurrentThread(), -1);
  }
  #[cfg(all(unix, not(target_os = "macos")))]
  {
    // (on Linux a thread's own niceness, which only grows: once per thread of the pool)
    thread_local!(static NICE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    if !NICE.with(|n| n.replace(true)) {
      os::nice(5);
    }
  }
}

/// The system's calls for a thread's priority. They are declared safe: none of them reads or
/// writes memory through an argument, a handle that is no thread's is refused with an error, and
/// a failure leaves the priority as it was.
#[cfg(windows)]
mod os {
  // SAFETY: the signatures are kernel32's (`HANDLE` is pointer-sized, `int` and `BOOL` 32 bits)
  unsafe extern "system" {
    pub safe fn GetCurrentThread() -> isize;
    pub safe fn SetThreadPriority(thread: isize, priority: i32) -> i32;
  }
}
#[cfg(all(unix, not(target_os = "macos")))]
mod os {
  // SAFETY: the signature is libc's
  unsafe extern "C" {
    pub safe fn nice(inc: i32) -> i32;
  }
}

/// A challenger's thread: the state into its engine, then runs after the target until stopped.
fn side_main(slot: Arc<Mutex<Option<Eng>>>, p: Params, src: Arc<Source>, sh: Arc<Shared>) {
  let stop = sh.stop.clone();
  let mut guard = slot.lock().unwrap();
  let eng = guard.as_mut().expect("the challenger's engine");
  let fail = |sh: &Shared, why: String| {
    if tracing() {
      eprintln!("{:10.3} chase: a challenger gives up: {why}", trace_ms());
    }
    sh.failed.store(true, SeqCst);
  };
  let t0 = Instant::now();
  let rows = src.rows();
  // the state of G into the engine's own structures
  let loaded: std::result::Result<(), String> = match eng {
    Eng::Host { e, root, .. } => {
      let mut nodes = Vec::with_capacity(rows.pos.len());
      let mut stopped = false;
      for (s, &at) in rows.pos.iter().enumerate() {
        if s % 64 == 0 && stop.load(SeqCst) {
          stopped = true;
          break;
        }
        nodes.push((at, e.node_from_rows(rows.block(s))));
      }
      if stopped {
        Err("stopped".into())
      } else {
        let (id, level, x, y) = e.root_from_blocks(nodes, p.align);
        *root = grown(e, Root { id, level, x, y }, p.min_level);
        Ok(())
      }
    }
    #[cfg(target_arch = "x86_64")]
    Eng::Tiles(t) => {
      t.clear();
      for (s, &(bx, by)) in rows.pos.iter().enumerate() {
        let i = t.tile_at(bx, by);
        let b = rows.block(s);
        for k in 0..p.planes {
          t.plane_mut(i, k).copy_from_slice(&b[k * 64..(k + 1) * 64]);
        }
      }
      t.prepare();
      if t.memory_bytes() > p.memory_limit / 4 {
        Err(format!("{} tiles are more than plain cells are for", t.len()))
      } else {
        Ok(())
      }
    }
    Eng::Sparse(e) => {
      let mut bbox = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
      for &(bx, by) in &rows.pos {
        bbox = (bbox.0.min(bx as i64 * 64), bbox.1.min(by as i64 * 64), bbox.2.max(bx as i64 * 64 + 64), bbox.3.max(by as i64 * 64 + 64));
      }
      if rows.pos.is_empty() {
        bbox = (0, 0, 64, 64);
      }
      // (the events keep a state per cell of the box)
      if ((bbox.2 - bbox.0 + 256) as u128) * ((bbox.3 - bbox.1 + 256) as u128) > 1 << 24 {
        Err("a box larger than the events are for".into())
      } else {
        e.load(bbox, &mut |f| {
          for s in 0..rows.pos.len() {
            let (bx, by) = rows.pos[s];
            let b = rows.block(s);
            for y in 0..64usize {
              let mut any = (0..p.planes).fold(0u64, |a, k| a | b[k * 64 + y]);
              while any != 0 {
                let x = any.trailing_zeros() as usize;
                any &= any - 1;
                let state = (0..p.planes).fold(0u8, |a, k| a | ((((b[k * 64 + y] >> x) & 1) as u8) << k));
                f(bx as i64 * 64 + x as i64, by as i64 * 64 + y as i64, state);
              }
            }
          }
        });
        Ok(())
      }
    }
    #[cfg(feature = "gpu")]
    Eng::Gpu(g) => {
      g.set_horizon(4096);
      match g.load_rows(&rows.pos, &rows.rows, p.g0) {
        Ok(true) => Ok(()),
        Ok(false) => Err("a grid larger than a run of strides keeps on the GPU".into()),
        Err(err) => {
          *sh.error.lock().unwrap() = Some(err.to_string());
          Err(err.to_string())
        }
      }
    }
  };
  if let Err(why) = loaded {
    fail(&sh, why);
    match eng {
      #[cfg(feature = "gpu")]
      Eng::Gpu(g) => g.invalidate(),
      #[cfg(target_arch = "x86_64")]
      Eng::Tiles(t) => t.clear(),
      Eng::Sparse(e) => e.release(),
      _ => {}
    }
    drop(guard);
    sh.done.store(true, SeqCst);
    return;
  }
  if tracing() {
    eprintln!("{:10.3} chase: {:?} took the state of generation {} ({} blocks of 64x64) in {:.3} ms", trace_ms(), eng.kind(), p.g0, rows.pos.len(), t0.elapsed().as_secs_f64() * 1e3);
  }
  // (the last to let go of the copy hands its buffer back for the next one)
  drop(src);
  let mut at = p.g0;
  sh.at.store(at, SeqCst);
  sh.running.store(true, SeqCst);
  if let Eng::Host { e, .. } = eng {
    e.set_cancel(Some(stop.clone()));
  }
  let host = matches!(eng, Eng::Host { .. });
  drop(guard);
  // generations per run of plain cells: about a millisecond's, so that a new target is seen soon
  let mut chunk = 1u64;
  // a challenger gives up by itself when its time is over and no stride is in progress, whether
  // or not the universe looks (a step of the recursion is long: a watch ends it). Within a stride
  // it goes on: the engine stayed with may never finish one (2^40 generations of plain cells),
  // and the challenger may, as in a duel
  let deadline = t0 + LOAD_TIME + RUN_TIME;
  let done = Arc::new(AtomicBool::new(false));
  if host {
    let (stop, done, sh) = (stop.clone(), done.clone(), sh.clone());
    std::thread::spawn(move || {
      while !done.load(SeqCst) && !stop.load(SeqCst) {
        let now = Instant::now();
        if now >= deadline && sh.stride.load(SeqCst) == 0 {
          stop.store(true, SeqCst);
          return;
        }
        std::thread::sleep(deadline.saturating_duration_since(now).clamp(Duration::from_millis(1), Duration::from_millis(20)));
      }
    });
  }
  // the stride it saw begin and when, and when it stood at that stride's end
  let mut seen: (u64, Instant, Option<Instant>) = (0, Instant::now(), None);
  loop {
    if stop.load(SeqCst) || (Instant::now() >= deadline && sh.stride.load(SeqCst) == 0) {
      break;
    }
    let mut goal = sh.target.load(SeqCst);
    if p.alternates && host {
      // (the recursion steps an alternating rule from even generations, by even steps)
      goal &= !1;
    }
    if goal <= at {
      sh.parked.store(true, SeqCst);
      // done with a stride the engine stayed with is still running: like the first to finish a
      // duel, it ends that stride once a quarter more of the time it took has passed (two
      // engines of one pace would else take turns)
      let stride = sh.stride.load(SeqCst);
      if stride != seen.0 {
        seen = (stride, Instant::now(), None);
      }
      let mut wait = Duration::from_millis(2);
      let pace = sh.busy.load(SeqCst) as f64 * 1e-9 / at.saturating_sub(p.g0).max(1) as f64;
      let faster = match sh.end_rule.load(SeqCst) {
        0 => pace * p.margin < f64::from_bits(sh.inc_pace.load(SeqCst)),
        1 => false,
        _ => true,
      };
      if stride != 0 && at == sh.end.load(SeqCst) && !sh.raised.load(SeqCst) && faster {
        let now = Instant::now();
        let done = *seen.2.get_or_insert(now);
        let until = done + done.duration_since(seen.1) / 4;
        if now >= until {
          if sh.stride.load(SeqCst) == stride {
            sh.raised.store(true, SeqCst);
            sh.interrupt.store(true, SeqCst);
          }
        } else {
          wait = wait.min(until - now);
        }
      }
      std::thread::park_timeout(wait);
      continue;
    }
    // the engine in hand for a run: the universe may have taken it meanwhile, holding the state
    let mut guard = slot.lock().unwrap();
    let Some(eng) = guard.as_mut() else { break };
    if stop.load(SeqCst) {
      break;
    }
    sh.parked.store(false, SeqCst);
    let t = Instant::now();
    let left = goal - at;
    let ran = match eng {
      Eng::Host { e, marks, root, cap } => {
        // the largest power of two first, a step at a time: what was run is kept between them
        let n = 1u64 << log2_floor(left);
        // (an eighth of the limit, where the universe's thread begins to reclaim in parts: here a
        // step that outgrows it reclaims on this thread, at once; the root comes back renumbered
        // with the memo, whether or not the step was given up)
        let ts = Instant::now();
        let mut start = *root;
        let (r, ran) = host_run(e, &mut start, n, p.min_level, cap, p.memory_limit / 8, p.host_threads, None, Some(&*stop), marks);
        *root = r;
        if tracing() && ran >= 256 {
          eprintln!("{:10.3} chase: the recursion stepped {ran} generations from generation {at} in {:.3} ms", trace_ms(), ts.elapsed().as_secs_f64() * 1e3);
        }
        ran
      }
      #[cfg(target_arch = "x86_64")]
      Eng::Tiles(tl) => {
        let ran = tl.run_until(left.min(chunk), at, p.plain_threads, None, Some(&*stop));
        if tl.memory_bytes() > p.memory_limit / 4 {
          fail(&sh, "plain cells outgrew what they are for".into());
        }
        ran
      }
      Eng::Sparse(e) => {
        let ran = e.run(left.min(chunk), Some(&*stop));
        if e.memory_bytes() > p.memory_limit / 4 || e.area() > 1 << 25 {
          fail(&sh, "the events outgrew what they are for".into());
        }
        ran
      }
      #[cfg(feature = "gpu")]
      Eng::Gpu(g) => match g.dense_epoch_alone(left, at) {
        Ok((ran, _, _)) => {
          if g.outgrown() {
            fail(&sh, "the GPU's grid outgrew a run of strides".into());
          }
          ran
        }
        Err(err) => {
          *sh.error.lock().unwrap() = Some(err.to_string());
          fail(&sh, err.to_string());
          0
        }
      },
    };
    let dt = t.elapsed();
    sh.busy.fetch_add(dt.as_nanos() as u64, SeqCst);
    at += ran;
    sh.at.store(at, SeqCst);
    drop(guard);
    if dt < Duration::from_micros(500) && chunk < 1 << 16 {
      chunk *= 2;
    } else if dt > Duration::from_millis(2) && chunk > 1 {
      chunk /= 2;
    }
    if sh.failed.load(SeqCst) || (ran == 0 && !stop.load(SeqCst) && !host) {
      break;
    }
  }
  done.store(true, SeqCst);
  // what it holds is let go of here, not on the universe's thread (a GPU's grid that outgrew a
  // run of strides takes milliseconds to free); under the lock, with the flag that keeps the
  // universe from taking an engine that holds nothing any more
  let mut guard = slot.lock().unwrap();
  sh.failed.store(true, SeqCst);
  sh.parked.store(false, SeqCst);
  match guard.as_mut() {
    #[cfg(feature = "gpu")]
    Some(Eng::Gpu(g)) => g.invalidate(),
    #[cfg(target_arch = "x86_64")]
    Some(Eng::Tiles(t)) => t.clear(),
    Some(Eng::Sparse(e)) => e.release(),
    _ => {}
  }
  drop(guard);
  sh.done.store(true, SeqCst);
}

#[cfg(target_arch = "x86_64")]
impl Core {
  /// A chase is in progress, or challengers of the last one still have their engines.
  pub(crate) fn chase_busy(&self) -> bool {
    self.chase.cur.is_some() || !self.chase.retiring.is_empty()
  }

  /// The recursion's engine is out on a chase: a stand-in holds its place.
  pub(crate) fn host_out(&self) -> bool {
    self.chase.cur.as_ref().is_some_and(|c| c.sides.iter().any(|s| s.host)) || self.chase.retiring.iter().any(|s| s.host)
  }

  /// Challengers that run on the host's cores (the recursion, plain cells), stopped ones included.
  pub(crate) fn chase_cores(&self) -> usize {
    self.chase.cur.as_ref().map_or(0, |c| c.sides.iter().filter(|s| !s.gpu).count()) + self.chase.retiring.iter().filter(|s| !s.gpu).count()
  }

  /// The GPU holds the state, in whatever form.
  fn gpu_holds_any(&self) -> bool {
    #[cfg(feature = "gpu")]
    {
      self.gpu.as_ref().is_some_and(|g| g.holds_state())
    }
    #[cfg(not(feature = "gpu"))]
    {
      false
    }
  }

  /// The GPU's engines are out on a chase.
  pub(crate) fn gpu_out(&self) -> bool {
    self.chase.cur.as_ref().is_some_and(|c| c.sides.iter().any(|s| s.gpu)) || self.chase.retiring.iter().any(|s| s.gpu)
  }

  /// A chase may begin: none is in progress, every engine is back, and the last one's rest is over.
  pub(crate) fn chase_rested(&self) -> bool {
    !self.chase_busy() && self.chase.rest_until.is_none_or(|t| Instant::now() >= t)
  }

  /// Begin a chase of the engine stayed with, `incumbent`, which holds the state at the
  /// generation now; `k` is the stride (log2) it runs. Who chases: the recursion, plain cells and
  /// the GPU, each where the universe has it, it is not the engine chased and it does not hold
  /// the state (`why` narrows that). `false` where nobody can (the race is not held, and the
  /// engine stays), and where the engine stayed with does not hold the state (its stride takes
  /// it first).
  pub(crate) fn chase_start(&mut self, incumbent: EngineKind, k: u32, why: Why) -> bool {
    let t0 = Instant::now();
    if !self.chase_rested() || self.config.regime.is_some() {
      return false;
    }
    // (`GHL_NO_CHASE`: the engine first chosen is kept, for measurements without races)
    static OFF: OnceLock<bool> = OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("GHL_NO_CHASE").is_some()) {
      return false;
    }
    let g0 = self.generation;
    let gpu_has = self.gpu_holds_dense();
    let twin = self.tiles_at == Some((self.root, self.generation));
    let in_plain = self.tiles_ahead || (twin && !gpu_has);
    // the quadtree holds the state, and nothing else does
    let tree_only = !self.tiles_ahead && !gpu_has && !twin && !self.gpu_holds_any();
    let holds = match incumbent {
      EngineKind::HostCells => in_plain,
      EngineKind::GpuSharedTile => gpu_has,
      _ => !self.tiles_ahead && !self.gpu_holds_any(),
    };
    if !holds {
      return false;
    }
    let mut want = Want {
      // (the recursion steps an alternating rule from even generations; observers read the
      // quadtree between strides, where it would be the stand-in's)
      host: incumbent != EngineKind::Host && !tree_only && !(self.rule.alternates() && g0 % 2 == 1) && !self.chase.observed && self.host.a <= 6,
      // (whether the content is theirs is not looked at here, which would cost a walk of the
      // quadtree: they take it on their thread if it fits, and lose if it is not theirs)
      plain: incumbent != EngineKind::HostCells && !self.tiles_ahead && (self.tiles.is_some() || self.sparse.is_some()),
      gpu: false,
    };
    #[cfg(feature = "gpu")]
    {
      want.gpu = incumbent != EngineKind::GpuSharedTile && !gpu_has && self.gpu.is_some();
    }
    match why {
      Why::Due => {}
      Why::Look(_) => want.plain = false,
      Why::Long => {
        want.plain = false;
        want.gpu = false;
      }
    }
    let nobody = !(want.host || want.plain || want.gpu);
    // the state of G, as it lies
    let copy = if nobody {
      None
    } else if in_plain {
      Some(Copying::Done)
    } else if gpu_has {
      #[cfg(feature = "gpu")]
      {
        self.gpu.as_mut().is_some_and(|g| g.snap_start()).then_some(Copying::Gpu)
      }
      #[cfg(not(feature = "gpu"))]
      {
        None
      }
    } else {
      // (with the empty node of every level at hand, the walk tells an empty node by its ID, not
      // by its population, which a node met for the first time sums from all below it)
      self.host.empty(self.root.level);
      // the root is kept through the reclaims of the strides that follow
      let mark = Mark { root: self.root, generation: g0, serial: u64::MAX };
      let slot = match self.marks.iter().position(|m| m.is_none()) {
        Some(i) => {
          self.marks[i] = Some(mark);
          i
        }
        None => {
          self.marks.push(Some(mark));
          self.marks.len() - 1
        }
      };
      let r = self.root;
      Some(Copying::Tree(TreeCopy { slot, epoch: self.host.reclaim_epoch(), open: vec![(r.x, r.y, r.level, r.id)], rows: TreeCopy::fresh(self.rule.planes() as usize), parts: Vec::new() }))
    };
    let Some(copy) = copy else {
      // nobody can take the state: the engine stays, and is raced again after twice the time (a
      // look and a long race are settled by their callers)
      if let (Why::Due, Some(p)) = (why, self.pin.as_mut()) {
        self.races.not_held += 1;
        p.since = t0;
        p.k = k;
        p.strikes = 0;
        p.hold = (p.hold * 2).clamp(Duration::from_secs(1), Duration::from_secs(16));
      }
      return false;
    };
    let t1 = Instant::now();
    let frozen = matches!(copy, Copying::Done).then(|| self.plain_copy());
    let t2 = Instant::now();
    // (the engine stayed with is measured by the pace of its whole stay, its slow strides with the
    // others, and of the chase's strides from here on)
    // (not the recursion's: its pace is another at every stride's length)
    let (inc_ran, inc_busy, inc_best) = self.pin.filter(|p| p.engine == incumbent && incumbent != EngineKind::Host).map_or((0, Duration::ZERO, f64::INFINITY), |p| (p.ran, p.busy, p.best));
    self.chase.cur = Some(Box::new(Chase { g0, began: t0, incumbent, copy, want, sides: Vec::new(), inc_ran, inc_busy, inc_best, spent: Duration::ZERO, k, why, ran: false }));
    if tracing() {
      eprintln!("{:10.3} chase: {incumbent:?} is chased from generation {g0} ({why:?}; the recursion {}, plain cells {}, the GPU {}; the state {})", trace_ms(), want.host, want.plain, want.gpu, if in_plain { "copied from plain cells" } else if gpu_has { "read back from the GPU" } else { "taken from the quadtree in slices" });
    }
    if let Some(f) = frozen {
      self.chase_spawn(f);
    } else {
      self.chase_copy(t0 + CHASE_SLICE);
    }
    if tracing() && t0.elapsed() > CHASE_SLICE {
      eprintln!("{:10.3} chase: begun in {:.3} ms ({:.3} ms of it the copy of plain cells)", trace_ms(), t0.elapsed().as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3);
    }
    self.chase_note(t0);
    true
  }

  /// Plain cells hold the state: the buffer their next copy goes to is made ready, a quarter
  /// larger than they are, its memory written once on a thread of the pool (a copy into fresh
  /// memory spent half its time in page faults: 3.5 ms for the ROM of 9.5 million cells, where
  /// one into memory written before takes 1 to 1.5).
  fn chase_prepare(&mut self) {
    if !self.tiles_ahead {
      return;
    }
    let planes = self.rule.planes() as usize;
    let (rows, cells) = match (self.tiles.as_ref(), self.sparse.as_ref()) {
      (Some(t), _) => (t.len() * planes * 64, 0),
      (None, Some(e)) => (0, e.live_block_count() * 4096),
      _ => return,
    };
    let Ok(mut b) = self.chase.buffers.try_lock() else { return };
    if b.preparing || (b.rows.len() >= rows && b.cells.len() >= cells) {
      return;
    }
    // (only the one that is short)
    let rows = if rows > b.rows.len() { rows + rows / 4 } else { 0 };
    let cells = if cells > b.cells.len() { cells + cells / 4 } else { 0 };
    if rows * 8 > KEEP_BYTES || cells > KEEP_BYTES {
      return;
    }
    b.preparing = true;
    drop(b);
    let keep = self.chase.buffers.clone();
    let w = self.chase.pool.take();
    let _ = w.tx.send(Box::new(move || {
      // (written, not allocated zeroed: an allocation's pages come with their first write)
      let mut r: Vec<u64> = Vec::with_capacity(rows);
      r.resize(rows, 0);
      let mut c: Vec<u8> = Vec::with_capacity(cells);
      c.resize(cells, 0);
      let mut b = keep.lock().unwrap();
      if r.len() > b.rows.len() {
        b.rows = r;
      }
      if c.len() > b.cells.len() {
        b.cells = c;
      }
      b.preparing = false;
    }));
    self.chase.pool.give_back(w);
  }

  /// The state plain cells hold, copied as it is, at memory speed, into the buffer of the last
  /// copy where it is back ([`KEEP_BYTES`]): the rows of
  /// their tiles but those counted empty since they last changed (tiles content left long ago;
  /// a tile not counted is copied without a count, which would read it twice, and the
  /// challenger's thread drops it if it is empty), or the events' live blocks of 64×64 cells
  /// (their grid, which a mover grows by half again at a border, held 31 MB for Langton's ant
  /// where the blocks hold some 100 kB).
  fn plain_copy(&mut self) -> Frozen {
    let planes = self.rule.planes() as usize;
    if let Some(t) = self.tiles.as_ref() {
      let live: Vec<u32> = (0..t.len() as u32).filter(|&i| t.tile_population_counted(i) != Some(0)).collect();
      let kept = self.chase.buffers.try_lock().map(|mut b| std::mem::take(&mut b.rows)).unwrap_or_default();
      let (all, cur, pos) = t.raw();
      let bw = planes * 64;
      let parts: Vec<(usize, usize)> = live.iter().map(|&i| ((i as usize * 2 + cur) * bw, bw)).collect();
      // (every word of it is written)
      let mut rows = sized(kept, live.len() * bw);
      copy_rows(&mut rows, &parts, all, bw);
      return Frozen::Rows(Rows { planes, pos: live.iter().map(|&i| pos[i as usize]).collect(), rows });
    }
    let e = self.sparse.as_ref().expect("an engine of plain cells");
    let pos: Vec<(i32, i32)> = e.live_blocks().map(|(bx, by)| (bx as i32, by as i32)).collect();
    let kept = self.chase.buffers.try_lock().map(|mut b| std::mem::take(&mut b.cells)).unwrap_or_default();
    let mut cells = sized(kept, pos.len() * 4096);
    for (s, &(bx, by)) in pos.iter().enumerate() {
      e.read_rect(i64::from(bx) << 6, i64::from(by) << 6, 64, 64, &mut cells[s * 4096..(s + 1) * 4096]);
    }
    Frozen::Cells { pos, cells }
  }

  /// The copy's next slice, until `until`: the quadtree's nodes, or a look at the GPU's read-back.
  /// When the copy is complete the challengers are sent on their way.
  fn chase_copy(&mut self, until: Instant) {
    let Some(c) = self.chase.cur.as_mut() else { return };
    match &mut c.copy {
      Copying::Done => {}
      #[cfg(feature = "gpu")]
      Copying::Gpu => {
        let Some(g) = self.gpu.as_mut() else {
          self.chase_drop_all("the GPU went away");
          return;
        };
        match g.snap_poll() {
          crate::gpu::Snapped::Waiting => {}
          crate::gpu::Snapped::Ready(b) => self.chase_spawn(Frozen::Blocks(b)),
          crate::gpu::Snapped::Again if self.gpu_holds_dense() => {
            // more live blocks than the read-back had room for: another, of the generation now
            let g0 = self.generation;
            if self.gpu.as_mut().is_some_and(|g| g.snap_start()) {
              if let Some(c) = self.chase.cur.as_mut() {
                c.g0 = g0;
                c.inc_ran = 0;
                c.inc_busy = Duration::ZERO;
              }
            } else {
              self.chase_drop_all("the GPU's grid could not be read back");
            }
          }
          _ => self.chase_drop_all("the GPU's grid could not be read back"),
        }
      }
      Copying::Tree(t) => {
        let host = &self.host;
        let Some(mark) = self.marks.get(t.slot).copied().flatten() else {
          self.chase_drop_all("the kept root was lost");
          return;
        };
        let r = mark.root;
        if host.reclaim_epoch() != t.epoch {
          // a reclaim renumbered the nodes: walked again from the kept root
          t.epoch = host.reclaim_epoch();
          t.open.clear();
          t.open.push((r.x, r.y, r.level, r.id));
          t.rows = TreeCopy::fresh(t.rows.planes);
          t.parts.clear();
        }
        // (blocks are placed by 32-bit coordinates: where plain cells reach, as for their census)
        let far = r.level > 36 || r.x.abs() >= 1 << 36 || r.y.abs() >= 1 << 36;
        let bw = t.rows.planes * 64;
        let mut n = 0u32;
        let done = loop {
          if far {
            break None;
          }
          if n > 0 && n % 8 == 0 && Instant::now() >= until {
            break Some(false);
          }
          n += 1;
          let Some((x, y, l, id)) = t.open.pop() else { break Some(true) };
          if host.is_empty(l, id) {
            continue;
          }
          if l <= 6 {
            if t.rows.pos.len() >= MAX_BLOCKS {
              break None;
            }
            if t.rows.rows.len() == PART * bw {
              let full = std::mem::replace(&mut t.rows.rows, Vec::with_capacity(PART * bw));
              t.parts.push(full);
            }
            let s = t.rows.rows.len();
            t.rows.pos.push(((x >> 6) as i32, (y >> 6) as i32));
            t.rows.rows.resize(s + bw, 0);
            node_rows(host, id, x, y, &mut t.rows.rows[s..]);
            continue;
          }
          let h = 1i64 << (l - 1);
          let ch = host.ch(l, id);
          t.open.extend([(x + h, y + h, l - 1, ch[3]), (x, y + h, l - 1, ch[2]), (x + h, y, l - 1, ch[1]), (x, y, l - 1, ch[0])]);
        };
        if done.is_none() {
          self.chase_drop_all("the state is larger than the others take");
          return;
        }
        if done == Some(true) {
          let rows = std::mem::replace(&mut t.rows, Rows::new(0));
          let parts = std::mem::take(&mut t.parts);
          let slot = t.slot;
          self.marks[slot] = None;
          self.chase_spawn(Frozen::Parts(rows, parts));
        }
      }
    }
  }

  /// The copy of `G` is complete: every challenger leaves the universe with its engine, for a
  /// thread of its own.
  fn chase_spawn(&mut self, frozen: Frozen) {
    let ts = Instant::now();
    let planes = self.rule.planes() as usize;
    let Some(c) = self.chase.cur.as_mut() else { return };
    c.copy = Copying::Done;
    let (want, g0, incumbent) = (c.want, c.g0, c.incumbent);
    let src = Arc::new(Source { frozen: Mutex::new(Some(frozen)), rows: OnceLock::new(), planes, keep: self.chase.buffers.clone() });
    let all = cpu::leaf::threads();
    let p = Params {
      g0,
      planes,
      alternates: self.rule.alternates(),
      align: self.config.align_log2 as usize,
      min_level: self.min_level(),
      host_threads: self.config.threads.unwrap_or(1),
      // a core for the engine stayed with, and one for the recursion when it chases as well
      plain_threads: all.saturating_sub(1 + want.host as usize).max(1),
      memory_limit: self.config.host_memory_limit,
      margin: MARGIN,
    };
    let mut engines: Vec<Eng> = Vec::new();
    if want.host {
      if !self.tiles_ahead && self.tiles_at == Some((self.root, self.generation)) {
        // plain cells hold the same state as the quadtree, which leaves: theirs is the state
        self.tiles_ahead = true;
      }
      let spare = self.chase.spare.take().unwrap_or_else(|| Box::new(Engine::new(&self.rule, self.host.a, 1)));
      let e = std::mem::replace(&mut self.host, *spare);
      let mut marks = std::mem::take(&mut self.marks);
      // (the universe's own root goes along, last: a reclaim on the challenger's thread
      // renumbers it with the kept states)
      marks.push(Some(Mark { root: self.root, generation: self.generation, serial: u64::MAX }));
      self.tiles_at = None;
      engines.push(Eng::Host { e: Box::new(e), marks, root: self.root, cap: self.host_step_cap });
    }
    if want.plain {
      self.tiles_at = None;
      if let Some(t) = self.tiles.take() {
        engines.push(Eng::Tiles(Box::new(t)));
      } else if let Some(e) = self.sparse.take() {
        engines.push(Eng::Sparse(Box::new(e)));
      }
    }
    #[cfg(feature = "gpu")]
    if want.gpu {
      if let Some(mut g) = self.gpu.take() {
        g.invalidate();
        engines.push(Eng::Gpu(Box::new(g)));
      }
    }
    let aim = self.chase.aim.max(g0);
    let (striding, strides) = (self.striding, self.chase.strides);
    let inc_pace = self.chase.cur.as_ref().map_or(f64::INFINITY, |c| if c.inc_ran == 0 { f64::INFINITY } else { c.inc_busy.as_secs_f64() / c.inc_ran as f64 }.min(c.inc_best));
    for eng in engines {
      let kind = eng.kind();
      let (host, gpu) = (matches!(eng, Eng::Host { .. }), kind == EngineKind::GpuSharedTile);
      let sh = Arc::new(Shared {
        target: AtomicU64::new(aim),
        at: AtomicU64::new(g0),
        parked: AtomicBool::new(false),
        running: AtomicBool::new(false),
        failed: AtomicBool::new(false),
        stop: Arc::new(AtomicBool::new(false)),
        busy: AtomicU64::new(0),
        error: Mutex::new(None),
        // (sent on its way within a stride: that stride's, which it may end as well)
        stride: AtomicU64::new(if striding { strides } else { 0 }),
        end: AtomicU64::new(if striding { aim } else { u64::MAX }),
        interrupt: self.interrupt.clone(),
        raised: AtomicBool::new(false),
        inc_pace: AtomicU64::new(inc_pace.to_bits()),
        done: AtomicBool::new(false),
        end_rule: AtomicU8::new(0),
      });
      let slot = Arc::new(Mutex::new(Some(eng)));
      let (src, sh2, slot2) = (src.clone(), sh.clone(), slot.clone());
      let worker = self.chase.pool.take();
      let p = Params { margin: if host && incumbent != EngineKind::Host { HOST_MARGIN } else { MARGIN }, ..p };
      worker.tx.send(Box::new(move || side_main(slot2, p, src, sh2))).expect("a thread of the pool");
      let c = self.chase.cur.as_mut().expect("the chase");
      // the recursion shows its pace in long strides only, which plain cells and the GPU never
      // reach: in a chase for those it leaps sixteen times their stride ahead of the copied
      // generation, as the duel's long race did
      let leap = if host && matches!(c.why, Why::Long) && incumbent != EngineKind::Host { 1u64 << (c.k + 4).min(40) } else { 0 };
      let lead = if leap > 0 { g0.saturating_add(leap) } else { 0 };
      if leap > 0 {
        sh.end_rule.store(1, SeqCst);
      }
      c.sides.push(Side { kind, gpu, host, sh, slot, worker, held: None, ran_from: None, lead, leap, confirm: None, confirmed: false });
    }
    if let (true, Some(c)) = (tracing(), self.chase.cur.as_ref()) {
      eprintln!("{:10.3} chase: the state of generation {g0} reached {} challengers after {:.3} ms (sent on their way in {:.3} ms)", trace_ms(), c.sides.len(), c.began.elapsed().as_secs_f64() * 1e3, ts.elapsed().as_secs_f64() * 1e3);
    }
  }

  /// Time spent on the universe's thread for the chase since `t0`.
  fn chase_note(&mut self, t0: Instant) {
    let dt = t0.elapsed();
    if tracing() && dt > CHASE_SLICE {
      eprintln!("{:10.3} chase: held a stride up for {:.3} ms", trace_ms(), dt.as_secs_f64() * 1e3);
    }
    if let Some(c) = self.chase.cur.as_mut() {
      c.spent += dt;
    }
    self.races.longest_hold = self.races.longest_hold.max(dt);
  }

  /// Between two calls: a slice of the copy, the challengers' bounds, and the engines of
  /// stopped challengers taken back.
  pub(crate) fn chase_tend(&mut self) {
    if !self.chase_busy() {
      self.chase_prepare();
      return;
    }
    let t0 = Instant::now();
    self.chase_reap(false);
    let reaped = t0.elapsed();
    if self.chase.cur.is_none() {
      if tracing() && reaped > CHASE_SLICE {
        eprintln!("{:10.3} chase: held a stride up for {:.3} ms taking engines back", trace_ms(), reaped.as_secs_f64() * 1e3);
      }
      self.races.longest_hold = self.races.longest_hold.max(reaped);
      return;
    }
    self.chase_copy(t0 + CHASE_SLICE);
    if tracing() && t0.elapsed() > CHASE_SLICE {
      eprintln!("{:10.3} chase: {:.3} ms taking engines back, {:.3} ms of copy", trace_ms(), reaped.as_secs_f64() * 1e3, (t0.elapsed() - reaped).as_secs_f64() * 1e3);
    }
    let gen = self.generation;
    let Some(c) = self.chase.cur.as_mut() else {
      self.races.longest_hold = self.races.longest_hold.max(t0.elapsed());
      return;
    };
    let copying = !matches!(c.copy, Copying::Done);
    if copying && c.began.elapsed() > COPY_TIME {
      self.chase_drop_all("the state did not reach the challengers in time");
      self.chase_note(t0);
      return;
    }
    let now = Instant::now();
    let mut out: Vec<(usize, &'static str)> = Vec::new();
    for (i, s) in c.sides.iter_mut().enumerate() {
      if s.sh.failed.load(SeqCst) || s.done() {
        out.push((i, "it failed"));
        continue;
      }
      if !s.sh.running.load(SeqCst) {
        if c.began.elapsed() > COPY_TIME + LOAD_TIME {
          out.push((i, "it did not take the state in time"));
        }
        continue;
      }
      let at = s.sh.at.load(SeqCst);
      let behind = gen.saturating_sub(at);
      let (from, behind0) = *s.ran_from.get_or_insert((now, behind));
      let ran = now.duration_since(from);
      let slower = c.inc_ran > 0 && s.pace(c.g0) > 2.0 * (c.inc_busy.as_secs_f64() / c.inc_ran as f64).min(c.inc_best);
      if ran > RUN_TIME {
        out.push((i, "it did not catch up in time"));
      } else if ran > LOSING_AFTER && behind > 2 * behind0.max(64) && !s.sh.parked.load(SeqCst) && at >= s.lead {
        out.push((i, "it falls behind"));
      } else if ran > LOSING_AFTER && slower && at > c.g0 && s.lead == 0 {
        // (a paced engine stayed with leaves time over: a challenger keeps up with it although a
        // generation takes it twice as long, and would never take its place)
        out.push((i, "a generation takes it twice as long"));
      }
    }
    for &(i, why) in out.iter().rev() {
      self.chase_retire(i, why);
    }
    if self.chase.cur.as_ref().is_some_and(|c| matches!(c.copy, Copying::Done) && c.sides.is_empty()) {
      self.chase_over(None);
    }
    self.chase_note(t0);
  }

  /// Stop challenger `i` of the chase in progress and let it finish on its thread.
  fn chase_retire(&mut self, i: usize, why: &str) {
    let Some(c) = self.chase.cur.as_mut() else { return };
    let s = c.sides.remove(i);
    c.ran |= s.sh.running.load(SeqCst);
    if tracing() {
      eprintln!("{:10.3} chase: {:?} is dropped at generation {} (the engine chased is at {}): {why}", trace_ms(), s.kind, s.sh.at.load(SeqCst), self.generation);
    }
    s.stop();
    self.chase.retiring.push(s);
  }

  /// Give the chase up: every challenger is dropped.
  fn chase_drop_all(&mut self, why: &str) {
    while self.chase.cur.as_ref().is_some_and(|c| !c.sides.is_empty()) {
      self.chase_retire(0, why);
    }
    if let Some(c) = self.chase.cur.as_mut() {
      if let Copying::Tree(t) = std::mem::replace(&mut c.copy, Copying::Done) {
        if let Some(m) = self.marks.get_mut(t.slot) {
          *m = None;
        }
        // (a copy given up on may hold 2^28 cells: freed on a thread of the pool, 4 ms on this one)
        let w = self.chase.pool.take();
        let _ = w.tx.send(Box::new(move || drop(t)));
        self.chase.pool.give_back(w);
      }
    }
    if tracing() {
      eprintln!("{:10.3} chase: given up: {why}", trace_ms());
    }
    self.chase_over(None);
  }

  /// Take back the engines of stopped challengers whose threads are done (all of them, waiting,
  /// with `wait`).
  fn chase_reap(&mut self, wait: bool) {
    let mut i = 0;
    while i < self.chase.retiring.len() {
      if wait || self.chase.retiring[i].done() {
        let s = self.chase.retiring.swap_remove(i);
        s.stop();
        s.wait();
        if tracing() {
          eprintln!("{:10.3} chase: the engine of {:?} is back (at generation {})", trace_ms(), s.kind, s.sh.at.load(SeqCst));
        }
        let eng = s.slot.lock().unwrap().take();
        if let Some(eng) = eng {
          self.chase_home(eng, &s.sh, false);
        }
        self.chase.pool.give_back(s.worker);
      } else {
        i += 1;
      }
    }
  }

  /// A challenger's engine back in the universe: holding the state (`holds`), or nothing.
  fn chase_home(&mut self, eng: Eng, sh: &Shared, holds: bool) {
    match eng {
      Eng::Host { mut e, mut marks, root, cap } => {
        e.set_cancel(None);
        // (the universe's root went along as the last of the kept states)
        let own = marks.pop().flatten().expect("the universe's root").root;
        let spare = std::mem::replace(&mut self.host, *e);
        self.chase.spare = Some(Box::new(spare));
        self.marks = marks;
        self.host_step_cap = cap;
        self.root = if holds { root } else { own };
        // the nodes may have been renumbered meanwhile: what was remembered by ID is forgotten
        self.tiles_at = None;
        self.census = (NONE, 0, false, 0);
        self.bbox_cache = (NONE, 0, 0, 0.0);
        self.sched.cycles.reset();
        self.trace = None;
        #[cfg(feature = "gpu")]
        if let Some(g) = self.gpu.as_mut() {
          g.host_reclaimed();
        }
      }
      #[cfg(target_arch = "x86_64")]
      Eng::Tiles(mut t) => {
        if !holds {
          t.clear();
        }
        self.tiles = Some(*t);
      }
      Eng::Sparse(mut e) => {
        if !holds {
          e.release();
        }
        self.sparse = Some(*e);
      }
      #[cfg(feature = "gpu")]
      Eng::Gpu(mut g) => {
        if let Some(err) = sh.error.lock().unwrap().take() {
          eprintln!("ghl: GPU engine disabled after an error: {err}");
          self.gpu_error = Some(err);
          self.sched.racer = crate::sched::Racer::new(&[Regime::HostRecursion]);
          return;
        }
        if !holds {
          g.invalidate();
        }
        g.set_horizon(0);
        self.gpu = Some(*g);
      }
    }
    let _ = sh;
  }

  /// The chase ended without a challenger taking the place of the engine stayed with (or with
  /// one, `won`: [`Core::chase_switch`] did the rest).
  fn chase_over(&mut self, won: Option<EngineKind>) {
    let Some(c) = self.chase.cur.take() else { return };
    debug_assert!(c.sides.is_empty());
    let took = c.began.elapsed();
    // the next one rests as long as this one took
    self.chase.rest_until = Some(Instant::now() + took);
    self.race_cost = c.spent;
    if won.is_none() {
      if c.ran {
        self.races.held += 1;
        self.races.chased += 1;
        self.races.from_gpu += (c.incumbent == EngineKind::GpuSharedTile) as u64;
      } else {
        self.races.not_held += 1;
      }
      // the engine stays, and is raced again after twice the time
      let engine = self.pin.map_or(c.incumbent, |p| p.engine);
      if self.pin.is_some() {
        self.pin_again(engine, c.k);
      }
      if tracing() {
        eprintln!("{:10.3} chase: {engine:?} stays after {:.3} s ({:.3} ms of it on the universe's thread)", trace_ms(), took.as_secs_f64(), c.spent.as_secs_f64() * 1e3);
      }
    }
    match c.why {
      Why::Due => {}
      Why::Look(base) => {
        if won.is_some_and(|e| e != EngineKind::HostCells) {
          // found: stayed with from here on, as long as it runs faster than plain cells did
          self.look_base = base;
          self.look_strikes = 0;
          self.look_hold = Duration::from_secs(1);
          self.look_at = None;
          self.pace_k = self.pace_k.max(6);
        } else {
          if self.pin.is_some_and(|p| p.engine == EngineKind::HostCells) {
            self.pin = None;
          }
          self.look_failed(c.spent);
        }
      }
      Why::Long => {
        if won == Some(EngineKind::Host) {
          self.long_hold = Duration::from_millis(250);
          self.long_at = None;
        } else {
          self.long_hold = (self.long_hold * 2).min(Duration::from_secs(4));
          self.long_at = Some(Instant::now() + self.long_hold);
        }
      }
    }
  }

  /// `engine` is stayed with from here on: for a second at first, twice as long each time the
  /// same engine wins again (sixteen seconds at most).
  fn pin_again(&mut self, engine: EngineKind, k: u32) {
    self.pin_hold = if self.last_pin == Some(engine) { (self.pin_hold * 2).min(Duration::from_secs(16)) } else { Duration::from_secs(1) };
    self.last_pin = Some(engine);
    self.pin = Some(Pin { engine, k, since: Instant::now(), hold: self.pin_hold, seen: [0.0; 32], strikes: 0, ran: 0, busy: Duration::ZERO, best: f64::INFINITY });
  }

  /// Before a stride from `g0` of `gens` generations: the challengers may run to its end (one that
  /// stands ahead of the engine stayed with is held where it stands).
  pub(crate) fn chase_aim(&mut self, g0: u64, gens: u64) {
    let end = g0.saturating_add(gens);
    self.chase.aim = end;
    self.chase.strides += 1;
    let stride = self.chase.strides;
    let Some(c) = self.chase.cur.as_mut() else { return };
    for s in c.sides.iter_mut() {
      s.sh.end.store(end, SeqCst);
      s.sh.stride.store(stride, SeqCst);
      match s.held {
        Some(h) if h >= g0 => s.aim(h),
        _ => {
          s.held = None;
          s.aim(end.max(s.lead));
        }
      }
    }
  }

  /// The stride is over: no challenger ends it any more, and an interrupt one of them raised is
  /// taken down (`true`: one did).
  fn chase_stride_over(&mut self) -> bool {
    let mut raised = false;
    if let Some(c) = self.chase.cur.as_ref() {
      for s in &c.sides {
        s.sh.stride.store(0, SeqCst);
      }
      for s in &c.sides {
        raised |= s.sh.raised.swap(false, SeqCst);
      }
    }
    for s in &self.chase.retiring {
      s.sh.stride.store(0, SeqCst);
      raised |= s.sh.raised.swap(false, SeqCst);
    }
    if raised {
      self.interrupt.store(false, SeqCst);
    }
    raised
  }

  /// After a stride from `g0` of `gens` generations, which `rep` reports: the time the engine
  /// stayed with took, and whether a challenger takes its place. One that stands at the
  /// generation the stride ended at, and ran there at a quarter less time a generation, does; so
  /// does one that stands further, within the stride, where the engine stayed with did not
  /// finish it. One that stands there and is not faster is dropped.
  pub(crate) fn chase_after(&mut self, g0: u64, gens: u64, rep: &mut StepReport) -> bool {
    let raised = self.chase_stride_over();
    let budget = self.chase.budget;
    let Some(c) = self.chase.cur.as_mut() else { return raised };
    let t0 = Instant::now();
    c.inc_ran += rep.generations;
    c.inc_busy += rep.wall;
    if !matches!(c.copy, Copying::Done) {
      return raised;
    }
    let (gen, end) = (self.generation, g0.saturating_add(gens));
    let inc = if c.inc_ran == 0 { f64::INFINITY } else { c.inc_busy.as_secs_f64() / c.inc_ran as f64 }.min(c.inc_best);
    for s in &c.sides {
      s.sh.inc_pace.store(inc.to_bits(), SeqCst);
    }
    // (an engine that ran nothing of the stride, the recursion giving up its step, is no match)
    let stalled = rep.generations == 0;
    let mut best: Option<(usize, u64, f64)> = None;
    let mut slow: Vec<usize> = Vec::new();
    for (i, s) in c.sides.iter_mut().enumerate() {
      if !s.sh.running.load(SeqCst) || s.sh.failed.load(SeqCst) {
        continue;
      }
      let parked = s.sh.parked.load(SeqCst);
      let at = s.sh.at.load(SeqCst);
      let margin = if s.host && c.incumbent != EngineKind::Host { HOST_MARGIN } else { MARGIN };
      // (a leap done, and not faster: the next one is four times as long, from where the
      // engine stayed with stands at the least)
      let leap_on = |s: &mut Side| {
        if tracing() {
          eprintln!("{:10.3} chase: the recursion landed at {at} not faster ({:.3e} s a generation against {:.3e}): it leaps again", trace_ms(), s.pace(c.g0), inc);
        }
        s.confirm = None;
        s.leap = s.leap.saturating_mul(4).min(1 << 40);
        s.lead = at.max(end).saturating_add(s.leap);
        s.aim(s.lead);
      };
      if parked && s.lead > 0 && at >= s.lead && !s.confirmed {
        let busy = s.sh.busy.load(SeqCst);
        match s.confirm {
          None if s.pace(c.g0) * margin < inc => {
            // faster over its leaps: once more, as far, from here (on content new to it)
            s.confirm = Some((at, busy));
            s.lead = at.saturating_add(s.leap);
            s.aim(s.lead);
          }
          None => leap_on(s),
          Some((from, b0)) => {
            let step = Duration::from_nanos(busy.saturating_sub(b0));
            let pace = step.as_secs_f64() / at.saturating_sub(from).max(1) as f64;
            let fits = step <= budget * LEAP_FRAMES;
            if tracing() {
              eprintln!("{:10.3} chase: the recursion leapt once more to {at} in {:.3} ms ({:.3e} s a generation against {:.3e}){}", trace_ms(), step.as_secs_f64() * 1e3, pace, inc, if fits { "" } else { ": longer than its frames" });
            }
            if pace * margin < inc && fits {
              s.confirmed = true;
              s.sh.end_rule.store(2, SeqCst);
            } else {
              leap_on(s);
            }
          }
        }
        if !s.confirmed {
          continue;
        }
      }
      if parked && at >= gen && at <= end {
        let pace = s.pace(c.g0);
        if (s.lead == 0 && (pace * margin < inc || (at > gen && stalled))) || s.confirmed {
          if best.is_none_or(|b| at > b.1 || (at == b.1 && pace < b.2)) {
            best = Some((i, at, pace));
          }
        } else if s.lead > 0 && at >= s.lead {
          leap_on(s);
        } else {
          slow.push(i);
        }
      } else if at > gen && !parked && s.held.is_none() && at >= s.lead {
        // ahead of the engine stayed with and running: held where it stands, so that it stops at
        // a generation a stride can end at
        s.held = Some(at);
        s.aim(at);
      }
    }
    if let Some((i, at, pace)) = best {
      if tracing() {
        let s = &c.sides[i];
        eprintln!("{:10.3} chase: {:?} stands at generation {at} with the engine chased at {gen}: {:.3e} s a generation against {:.3e}", trace_ms(), s.kind, pace, inc);
      }
      self.chase_switch(i, g0, gens, rep);
    } else {
      for &i in slow.iter().rev() {
        self.chase_retire(i, "it caught up and is not faster");
      }
      if self.chase.cur.as_ref().is_some_and(|c| c.sides.is_empty()) {
        self.chase_over(None);
      }
    }
    let dt = t0.elapsed();
    if let Some(c) = self.chase.cur.as_mut() {
      c.spent += dt;
    }
    if tracing() && dt > CHASE_SLICE {
      eprintln!("{:10.3} chase: held a stride up for {:.3} ms after it", trace_ms(), dt.as_secs_f64() * 1e3);
    }
    self.races.longest_hold = self.races.longest_hold.max(dt);
    raised
  }

  /// Challenger `i` takes the place of the engine stayed with: its engine comes back holding the
  /// state, at the generation it stands at (the stride's report counts what it ran past the
  /// engine chased), and the others are dropped.
  fn chase_switch(&mut self, i: usize, g0: u64, gens: u64, rep: &mut StepReport) {
    let ts = Instant::now();
    let end = g0.saturating_add(gens);
    let gen = self.generation;
    // the engine, from a challenger that still waits where it was seen (while it runs it holds
    // its slot: then it is looked at again after the next stride)
    let taken = {
      let c = self.chase.cur.as_ref().expect("the chase");
      let s = &c.sides[i];
      match s.slot.try_lock() {
        Ok(mut g) => {
          let at = s.sh.at.load(SeqCst);
          if s.sh.parked.load(SeqCst) && !s.sh.failed.load(SeqCst) && at >= gen && at <= end {
            g.take().map(|e| (e, at))
          } else {
            None
          }
        }
        Err(_) => None,
      }
    };
    let Some((eng, at)) = taken else { return };
    let mut c = self.chase.cur.take().expect("the chase");
    let s = c.sides.remove(i);
    for o in c.sides.drain(..) {
      o.stop();
      self.chase.retiring.push(o);
    }
    // (its thread finds the slot empty and ends)
    s.stop();
    let pace = s.pace(c.g0);
    let (kind, sh, leapt, leap) = (s.kind, s.sh.clone(), s.lead > 0 && at > gen, s.leap);
    // (its thread finds the slot empty and is done: back to the pool with the stopped ones)
    self.chase.retiring.push(Side { host: false, gpu: false, lead: 0, leap: 0, confirm: None, confirmed: false, ..s });
    // what held the state holds nothing from here on
    match c.incumbent {
      EngineKind::HostCells => {
        self.tiles_ahead = false;
        self.tiles_at = None;
      }
      #[cfg(feature = "gpu")]
      EngineKind::GpuSharedTile => {
        if let Some(g) = self.gpu.as_mut() {
          g.invalidate();
        }
      }
      _ => {}
    }
    self.chase_home(eng, &sh, true);
    self.tiles_ahead = kind == EngineKind::HostCells;
    self.tiles_at = None;
    self.generation = at;
    if at > gen {
      rep.add(kind, at - gen, 0.0, Duration::ZERO);
      self.account(kind, at - gen, 0.0, Duration::ZERO);
      rep.generation = at;
      rep.interrupted = rep.generations < gens;
    } else {
      self.last_engine = Some(kind);
    }
    self.sched.cycles.reset();
    self.trace = None;
    self.bbox_cache = (NONE, 0, 0, 0.0);
    self.races.held += 1;
    self.races.chased += 1;
    self.races.changed += 1;
    self.races.leapt += leapt as u64;
    self.races.from_gpu += (c.incumbent == EngineKind::GpuSharedTile) as u64;
    if tracing() {
      eprintln!("{:10.3} chase: {kind:?} takes the place of {:?} at generation {at}, {:.3} s after generation {} (handed over in {:.3} ms)", trace_ms(), c.incumbent, c.began.elapsed().as_secs_f64(), c.g0, ts.elapsed().as_secs_f64() * 1e3);
    }
    // its first strides: as long as its pace fits the budget (the recursion's grow by themselves)
    if kind != EngineKind::Host && pace > 0.0 && !self.chase.budget.is_zero() {
      self.pace_gen = pace;
      let fit = (self.chase.budget.as_secs_f64() * 0.5 / pace) as u64;
      self.pace_k = log2_floor(fit.max(1)).min(MAX_PACE_LOG2);
    } else if kind == EngineKind::Host {
      self.pace_k = self.pace_k.max(6);
      if leapt {
        // (it was found faster at the length of its leap: its strides begin there, where its
        // memo knows the step)
        self.pace_k = self.pace_k.max(log2_floor(leap.max(1)).min(MAX_PACE_LOG2));
      }
      // it took over at the strides of the engine it chased: it has to stay faster at the longer
      // ones it gets from here on, or it is let go, as an engine a look found is
      // ([`Core::run_for`])
      if c.inc_ran > 0 {
        self.look_base = c.inc_busy.as_secs_f64() / c.inc_ran as f64;
        self.look_strikes = 0;
      }
    }
    self.pin_again(kind, c.k);
    self.chase.cur = Some(c);
    self.chase_over(Some(kind));
  }

  /// End the chase in progress without waiting (an edit, a rewind): every challenger stops, and
  /// its engine comes back holding nothing when its thread is done with what it was doing (a
  /// generation of plain cells, an epoch of the GPU, a step of the recursion, which it gives up).
  /// Until then the universe runs without it; [`Core::chase_end`] waits for it.
  pub(crate) fn chase_stop(&mut self) {
    if let Some(mut c) = self.chase.cur.take() {
      if let Copying::Tree(t) = &c.copy {
        // (while the quadtree is copied nobody is out yet: the kept states are home)
        if let Some(m) = self.marks.get_mut(t.slot) {
          *m = None;
        }
      }
      for s in c.sides.drain(..) {
        s.stop();
        self.chase.retiring.push(s);
      }
      // the engine stays; whatever ended the chase decides what comes next
      if let Some(p) = self.pin.as_mut() {
        p.since = Instant::now();
      }
      if tracing() {
        eprintln!("{:10.3} chase: ended from outside after {:.3} s", trace_ms(), c.began.elapsed().as_secs_f64());
      }
    }
    self.chase_reap(false);
  }

  /// End the chase in progress now and wait for every challenger's engine (a run that needs every
  /// engine, a read of the quadtree or of the kept states while the recursion chases).
  pub(crate) fn chase_end(&mut self) {
    if !self.chase_busy() {
      return;
    }
    let t0 = Instant::now();
    self.chase_stop();
    self.chase_reap(true);
    if tracing() {
      eprintln!("{:10.3} chase: the challengers' engines are back after {:.3} ms", trace_ms(), t0.elapsed().as_secs_f64() * 1e3);
    }
  }

  /// A chase is in progress (for the tests and the session's status).
  pub(crate) fn chasing(&self) -> bool {
    self.chase.cur.is_some()
  }

  /// The generation a challenger leapt to and stands at, ahead of the universe, faster than the
  /// engine stayed with by its margin: a stride that ends there is ended by it at once, which
  /// takes the engine's place there, as the first to finish a duel would.
  pub(crate) fn chase_lead(&self) -> Option<u64> {
    let c = self.chase.cur.as_ref()?;
    if !matches!(c.copy, Copying::Done) {
      return None;
    }
    c.sides
      .iter()
      .filter(|s| s.confirmed && s.sh.running.load(SeqCst) && s.sh.parked.load(SeqCst) && !s.sh.failed.load(SeqCst))
      .map(|s| s.sh.at.load(SeqCst))
      .filter(|&at| at > self.generation)
      .min()
  }
}

#[cfg(not(target_arch = "x86_64"))]
impl Core {
  pub(crate) fn chase_busy(&self) -> bool {
    false
  }
  pub(crate) fn host_out(&self) -> bool {
    false
  }
  pub(crate) fn gpu_out(&self) -> bool {
    false
  }
  pub(crate) fn chase_end(&mut self) {}
  pub(crate) fn chase_stop(&mut self) {}
  pub(crate) fn chase_tend(&mut self) {}
  pub(crate) fn chasing(&self) -> bool {
    false
  }
  pub(crate) fn chase_lead(&self) -> Option<u64> {
    None
  }
}
