//! A universe behind a thread of its own, driven the way a front end drives one: played and
//! paused, stepped a generation at a time, edited, rewound to where it started, at a speed that
//! changes while it runs, and read as frames of a viewport that are published as they are
//! stepped, up to several hundred a second.
//!
//! ```no_run
//! use ghl::{live::{Session, SessionConfig, Speed, View}, Config, Pattern, Rule, Universe};
//! let mut u = Universe::new(Rule::named("B3/S23")?, Config::default())?;
//! u.load(&Pattern::load("glider.rle")?.pattern, (0, 0))?;
//! let s = Session::new(u, SessionConfig { view: View::cells(-64, -64, 256, 256), ..Default::default() });
//! s.set_speed(Speed::PerSecond(60.0));
//! s.play();
//! let frame = s.frame();                 // the newest frame; never waits for the engine
//! s.pause();
//! s.step(1);                             // a keypress
//! s.edit(vec![((3, 3), 1)]);
//! s.rewind();                            // the state it was started (or last edited at its start) with
//! # Ok::<(), ghl::Error>(())
//! ```
//!
//! The session's thread owns the universe. Every call here queues a command and returns at once;
//! commands that change what is shown (pause, a step, an edit, a rewind, a new speed) interrupt
//! the stride in progress, so they take effect within the time the engine needs to see an
//! interrupt, whatever the stride's length. What the universe learned is never thrown away for
//! them: an interrupted stride of the recursion leaves its results memoized, and a rewind goes to
//! a kept root of the same quadtree.
//!
//! A frame is cut from whatever holds the state (the quadtree, the tiles of plain cells, the
//! GPU's grid) at the cost of the cells in view. With overlays, it also carries what the engines
//! show of themselves ([`Overlay`]).

use std::{
  collections::VecDeque,
  sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
    mpsc, Arc, Condvar, Mutex,
  },
  time::{Duration, Instant},
};

use crate::{
  io::Pattern,
  query::{EngineKind, Rect, StepReport},
  universe::{Interrupt, Snapshot, Universe},
};

/// How fast a playing session advances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Speed {
  /// So many generations a second: one at a time up to the frame rate, above it in strides of a
  /// power of two (which the recursion memoizes best) at even intervals. A universe that cannot
  /// keep the pace runs as fast as it can; [`Status::rate`] says how fast that is.
  PerSecond(f64),
  /// `2^k` generations per frame (Golly's step exponent): the way to cross long times with the
  /// recursion.
  Stride(u32),
  /// As many generations as fit a frame, in strides that adapt to the frame's time.
  Max,
}

/// What a frame shows: `w × h` pixels, each a block of `2^level` cells a side; pixel `(i, j)`
/// starts at cell `((x + i) << level, (y + j) << level)`. At level 0 a pixel is a cell and `x`,
/// `y` are cell coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct View {
  pub x: i64,
  pub y: i64,
  pub w: u32,
  pub h: u32,
  pub level: u32,
}

impl View {
  /// A view of single cells with its corner at cell `(x, y)`.
  pub fn cells(x: i64, y: i64, w: u32, h: u32) -> View {
    View { x, y, w, h, level: 0 }
  }
  /// The cells in view (saturating far out).
  pub fn rect(&self) -> Rect {
    let l = self.level.min(40);
    Rect::new(self.x << l, self.y << l, (self.w as u64) << l, (self.h as u64) << l)
  }
  pub fn pixels(&self) -> usize {
    self.w as usize * self.h as usize
  }
}

/// A frame's pixels, row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pixels {
  /// level 0: the state of each cell
  Cells(Vec<u8>),
  /// above: the live cells in each block
  Counts(Vec<u32>),
  /// above, for a rule of more than two states once the front end gave a palette
  /// ([`Session::set_palette`]): the live cells in each block and the mean of their colours in
  /// linear light, RGB9E5 ([`crate::blocks`]; a block without live cells has no colour to read)
  Colours { live: Vec<u32>, mean: Vec<u32> },
}

/// What an engine shows of itself in a frame, on request.
#[derive(Clone)]
pub enum Overlay {
  /// the rectangle of the live cells
  BoundingBox,
  /// the host's tiles of plain cells in view: which exist, which were stepped in the last
  /// generation and how many of their strips, which the next generation steps
  CellTiles,
  /// the cells the events evaluate next (rules without a gate network)
  Events,
  /// the quadtree's nodes of side `2^level` in view, by ID: equal IDs are equal content. Brings the
  /// state into the quadtree for every frame: free while the recursion runs, the cost of the
  /// universe per frame while plain cells or the GPU hold the state
  Nodes { level: u32 },
  /// the GPU's dense grid and the flags of its active tiles (a read-back per frame)
  GpuTiles,
  /// anything else, computed on the session's thread with the universe at the frame's generation
  Custom(Arc<dyn Fn(&mut Universe, &View) -> Layer + Send + Sync>),
}

impl std::fmt::Debug for Overlay {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Overlay::BoundingBox => write!(f, "BoundingBox"),
      Overlay::CellTiles => write!(f, "CellTiles"),
      Overlay::Events => write!(f, "Events"),
      Overlay::Nodes { level } => write!(f, "Nodes {{ level: {level} }}"),
      Overlay::GpuTiles => write!(f, "GpuTiles"),
      Overlay::Custom(_) => write!(f, "Custom"),
    }
  }
}

/// A mark of an overlay: a rectangle of cells with what it stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
  pub rect: Rect,
  /// what the mark is, by overlay (see [`Layer`])
  pub kind: u32,
  /// a number that goes with it: an ID, a count, a mask
  pub value: u64,
}

/// One overlay of a frame.
///
/// * `bounding box`: one mark.
/// * `cell tiles`: a mark per tile of 64×64 cells; `kind` 0 exists, 1 stepped in the last
///   generation, 2 stepped and on the list for the next, 3 not stepped but on the list; `value`:
///   strips stepped (of sixteen) in the low 16 bits, the mask of the strips that changed above.
/// * `events`: a mark per cell on the list.
/// * `nodes`: a mark per node, `value` its ID; `kind` 0 empty, 1 not.
/// * `gpu tiles`: kind 0 the grid, 1 where cells may be live, 2 the tiles of the last dispatch,
///   3 a tile with a flag (`value`: its flags).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layer {
  pub name: String,
  pub marks: Vec<Mark>,
  /// lines for a legend
  pub text: Vec<String>,
}

/// A published frame.
#[derive(Clone, Debug)]
pub struct Frame {
  /// counts the frames of a session from 1; 0: none yet
  pub seq: u64,
  pub generation: u64,
  pub view: View,
  pub pixels: Pixels,
  pub layers: Vec<Layer>,
  /// what held the state the frame was cut from
  pub holder: EngineKind,
  /// the time to cut the frame, overlays included
  pub render: Duration,
  pub at: Instant,
  /// the frame's cells on the front end's device, where the session was given one and the view
  /// is of single cells ([`SessionConfig::frame_device`]): `pixels` is then empty, and nothing was
  /// cut cell by cell. Draw it with [`crate::frame_wgsl`], submitted on the device's queue before
  /// the frame is let go of ([`crate::gpu::frames`] says why)
  #[cfg(feature = "gpu")]
  pub gpu: Option<crate::gpu::frames::GpuFrame>,
  /// the generations since the frame before, counted per cell, where the session was asked for
  /// them ([`Session::set_blend`]): `Err` says why the frame shows only its last generation
  pub blend: Option<Result<crate::blend::Blend, crate::blend::NoBlend>>,
}

/// Where a session stands; a copy, refreshed after every stride and command.
#[derive(Clone, Debug)]
pub struct Status {
  pub running: bool,
  pub generation: u64,
  pub speed: Speed,
  /// generations a second over the last half second of playing
  pub rate: f64,
  /// frames published a second, over the same time
  pub frame_rate: f64,
  /// the engine of the last stride, and what holds the state
  pub engine: Option<EngineKind>,
  pub holder: EngineKind,
  /// the last stride: generations and time
  pub stride: (u64, Duration),
  /// live cells; refreshed a few times a second
  pub population: u64,
  /// generations still to run of the steps asked for, falling stride by stride (a pause drops them)
  pub pending_steps: u64,
  /// the generation a rewind goes back to
  pub origin: u64,
  pub frames: u64,
  /// strides cut short by a command
  pub interrupts: u64,
  /// the races held among the engines while playing, and those not held for the pause they
  /// would have taken ([`SessionConfig::race_pause`])
  pub races: crate::Races,
  /// the GPU's engines: there, being compiled, or why not
  pub gpu: GpuState,
}

/// Where a session's GPU engines stand.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuState {
  /// the universe runs on the host's engines alone
  None,
  /// the rule's kernels are being compiled on a thread of their own ([`Session::attach_gpu`]);
  /// the session plays on meanwhile
  Compiling,
  /// the GPU's active tiles join the duels; the seconds its kernels took to get ready
  Ready { seconds: f64 },
  /// no GPU, or its kernels failed
  Failed(String),
}

/// How a session starts.
#[derive(Clone, Debug)]
pub struct SessionConfig {
  pub view: View,
  pub speed: Speed,
  /// the least time between two frames: the display's refresh interval (2 ms for 500 Hz)
  pub frame_interval: Duration,
  /// a new view is shown with the next frame; when a stride has been running this long since it
  /// was asked for, the stride is interrupted for it (every other stride at most, so that the
  /// universe still advances)
  pub view_patience: Duration,
  pub overlays: Vec<Overlay>,
  /// a colour per state in linear light, for the frames of zoomed-out views ([`Session::set_palette`])
  pub palette: Option<Vec<[f32; 3]>>,
  /// count the generations within each frame ([`Session::set_blend`])
  pub blend: bool,
  /// the longest a race of the engines may hold a frame up ([`Universe::set_race_pause`]);
  /// `None`: a frame interval, 8 ms at the least and 50 ms at the most
  pub race_pause: Option<Duration>,
  /// the device the front end draws with: frames of single cells are made on it
  /// ([`Universe::device_frame`], [`Frame::gpu`]) instead of being cut cell by cell on the
  /// session's thread. The universe's GPU, if it has one, should be on the same device
  /// ([`crate::GpuContext::from_device`]), so that the frames of its state are copies made on it
  #[cfg(feature = "gpu")]
  pub frame_device: Option<crate::GpuContext>,
}

impl Default for SessionConfig {
  fn default() -> Self {
    SessionConfig {
      view: View::cells(0, 0, 256, 256),
      speed: Speed::PerSecond(30.0),
      frame_interval: Duration::from_micros(16_667),
      view_patience: Duration::from_millis(50),
      overlays: Vec::new(),
      palette: None,
      blend: false,
      race_pause: None,
      #[cfg(feature = "gpu")]
      frame_device: None,
    }
  }
}

enum Cmd {
  #[cfg(feature = "gpu")]
  FrameDevice(Option<crate::GpuContext>),
  Play,
  Pause,
  Step(u64),
  Speed(Speed),
  View(View),
  FrameInterval(Duration),
  Edit(Vec<((i64, i64), u8)>),
  Paste(Box<Pattern>, (i64, i64)),
  ClearRect(Rect),
  Clear,
  Rewind,
  SetOrigin,
  Overlays(Vec<Overlay>),
  Palette(Option<Vec<[f32; 3]>>),
  Blend(bool),
  With(Box<dyn FnOnce(&mut Universe) + Send>),
  /// answered once nothing is left to do of what was asked before, and a frame shows it
  Settle(mpsc::Sender<()>),
  Quit,
}

struct Shared {
  queue: Mutex<VecDeque<Cmd>>,
  wake: Condvar,
  interrupt: Interrupt,
  frame: Mutex<Arc<Frame>>,
  frame_cv: Condvar,
  status: Mutex<Status>,
  /// when a view was asked for that no frame shows yet (nanoseconds since `epoch`, 0: none)
  view_asked: AtomicU64,
  /// a stride is running, and may be interrupted for a view
  striding: AtomicBool,
  view_grace: AtomicBool,
  epoch: Instant,
  patience: Duration,
}

impl Shared {
  fn send(&self, cmd: Cmd, interrupt: bool) {
    let mut q = self.queue.lock().unwrap();
    q.push_back(cmd);
    if interrupt {
      // under the queue's lock: the thread takes the flag down only with the commands it was raised for
      self.interrupt.raise();
    }
    drop(q);
    self.wake.notify_one();
  }

  /// A view to show: when it was asked for is noted under the queue's lock, with the command, so
  /// that the note stands as long as a view waits in the queue or for its frame (the thread takes
  /// it down under the same lock: `Engine::view_shown`).
  fn send_view(&self, view: View) {
    let mut q = self.queue.lock().unwrap();
    let now = self.epoch.elapsed().as_nanos() as u64 + 1;
    let _ = self.view_asked.compare_exchange(0, now, SeqCst, SeqCst);
    q.push_back(Cmd::View(view));
    drop(q);
    self.wake.notify_one();
  }
}

/// A universe on a thread of its own ([module](self)).
pub struct Session {
  shared: Arc<Shared>,
  thread: Option<std::thread::JoinHandle<Universe>>,
}

impl Session {
  /// Take the universe onto a thread of its own. Its state as it is now is where a rewind goes.
  pub fn new(universe: Universe, config: SessionConfig) -> Session {
    let interrupt = universe.interrupt();
    let holder = universe.holder();
    let first = Frame {
      seq: 0,
      generation: universe.generation(),
      view: config.view,
      pixels: Pixels::Cells(Vec::new()),
      layers: Vec::new(),
      holder,
      render: Duration::ZERO,
      at: Instant::now(),
      #[cfg(feature = "gpu")]
      gpu: None,
      blend: None,
    };
    let gpu = if universe.has_gpu() { GpuState::Ready { seconds: 0.0 } } else { GpuState::None };
    let status = Status { running: false, generation: universe.generation(), speed: config.speed, rate: 0.0, frame_rate: 0.0, engine: None, holder, stride: (0, Duration::ZERO), population: 0, pending_steps: 0, origin: universe.generation(), frames: 0, interrupts: 0, races: Default::default(), gpu };
    let shared = Arc::new(Shared {
      queue: Mutex::new(VecDeque::new()),
      wake: Condvar::new(),
      interrupt,
      frame: Mutex::new(Arc::new(first)),
      frame_cv: Condvar::new(),
      status: Mutex::new(status),
      view_asked: AtomicU64::new(0),
      striding: AtomicBool::new(false),
      view_grace: AtomicBool::new(false),
      epoch: Instant::now(),
      patience: config.view_patience,
    });
    let sh = shared.clone();
    let thread = std::thread::Builder::new().name("ghl-session".into()).spawn(move || Sim::new(universe, sh, config).run()).expect("the session's thread");
    Session { shared, thread: Some(thread) }
  }

  fn send(&self, cmd: Cmd, interrupt: bool) {
    self.shared.send(cmd, interrupt);
  }

  /// Compile the rule's GPU kernels on a thread of their own and give them to the universe when
  /// they are ready; the session plays on the host meanwhile. `ctx`: a device shared with the
  /// front end, or `None` for one of the library's own. The first time a rule is seen its
  /// kernels can take the driver a minute; later runs load them from the kernel cache
  /// ([`crate::GpuContext::kernel_cache`]). [`Status::gpu`] says where it stands.
  #[cfg(feature = "gpu")]
  pub fn attach_gpu(&self, ctx: Option<crate::GpuContext>) {
    let (rule, config) = self.with(|u| (u.rule(), u.config()));
    self.shared.status.lock().unwrap().gpu = GpuState::Compiling;
    let sh = self.shared.clone();
    let spawned = std::thread::Builder::new().name("ghl-kernels".into()).spawn(move || {
      let t = Instant::now();
      match ctx.map_or_else(crate::GpuContext::new, Ok).and_then(|c| crate::gpu::GpuCore::new(c, &rule, &config)) {
        Ok(gpu) => {
          let seconds = t.elapsed().as_secs_f64();
          let done = sh.clone();
          sh.send(
            Cmd::With(Box::new(move |u| {
              u.attach_gpu(gpu);
              done.status.lock().unwrap().gpu = GpuState::Ready { seconds };
            })),
            false,
          );
        }
        Err(e) => sh.status.lock().unwrap().gpu = GpuState::Failed(e.to_string()),
      }
    });
    if let Err(e) = spawned {
      self.shared.status.lock().unwrap().gpu = GpuState::Failed(e.to_string());
    }
  }

  pub fn play(&self) {
    self.send(Cmd::Play, false);
  }
  /// Stop after the stride in progress is cut short: at once, as a front end sees it. A step
  /// that is still running stops too: the generations it has not run are dropped
  /// ([`Status::pending_steps`] reads 0 from the next status on), and the universe stays at the
  /// generation it reached.
  pub fn pause(&self) {
    self.send(Cmd::Pause, true);
  }
  /// Advance exactly `generations` and stay paused (a playing session pauses first). A step runs
  /// in strides that fill a frame, as at full speed, the last ending at the generation asked for:
  /// a frame and a status after each show how far it is ([`Status::generation`],
  /// [`Status::pending_steps`]), and a new view is shown meanwhile as while it plays. A key's
  /// single generation is one stride, on the screen at once. Steps asked for while one runs add
  /// up; [`Session::pause`] drops what is left of them, so a step of a million generations is no
  /// mode: it stops where it is.
  pub fn step(&self, generations: u64) {
    self.send(Cmd::Step(generations), true);
  }
  pub fn set_speed(&self, speed: Speed) {
    self.send(Cmd::Speed(speed), true);
  }
  /// Show another part of the universe, or the same at another scale, from the next frame on.
  pub fn set_view(&self, view: View) {
    self.shared.send_view(view);
  }
  /// The display's refresh interval: the least time between two frames.
  pub fn set_frame_interval(&self, interval: Duration) {
    self.send(Cmd::FrameInterval(interval), false);
  }
  /// Make frames on the front end's device from the next frame on, or cut them cell by cell
  /// again (`None`): [`SessionConfig::frame_device`].
  #[cfg(feature = "gpu")]
  pub fn set_frame_device(&self, ctx: Option<crate::GpuContext>) {
    self.send(Cmd::FrameDevice(ctx), false);
  }
  /// Set cells: `((x, y), state)`. Edits made at the generation a rewind goes to change what it
  /// goes to.
  pub fn edit(&self, cells: Vec<((i64, i64), u8)>) {
    self.send(Cmd::Edit(cells), true);
  }
  /// Paste a pattern with its corner at `origin`.
  pub fn paste(&self, pattern: Pattern, origin: (i64, i64)) {
    self.send(Cmd::Paste(Box::new(pattern), origin), true);
  }
  pub fn clear_rect(&self, rect: Rect) {
    self.send(Cmd::ClearRect(rect), true);
  }
  /// Remove every cell; generation 0 is where a rewind goes from then on.
  pub fn clear(&self) {
    self.send(Cmd::Clear, true);
  }
  /// Back to the state the session started with (as edited at that generation, or the one
  /// [`Session::set_origin`] named), paused or playing as it was. The memo stays.
  pub fn rewind(&self) {
    self.send(Cmd::Rewind, true);
  }
  /// The current state is where a rewind goes from now on.
  pub fn set_origin(&self) {
    self.send(Cmd::SetOrigin, true);
  }
  pub fn set_overlays(&self, overlays: Vec<Overlay>) {
    self.send(Cmd::Overlays(overlays), false);
  }
  /// The colours of the states in linear light, one per state (black for states it does not
  /// give), for zoomed-out views of a rule of more than two states: their frames then carry the
  /// mean colour of each block's live cells ([`Pixels::Colours`]) besides its count, from whatever
  /// holds the state. `None`: counts alone ([`Pixels::Counts`]), as for a rule of two states.
  pub fn set_palette(&self, palette: Option<Vec<[f32; 3]>>) {
    self.send(Cmd::Palette(palette), false);
  }
  /// Count the generations within each frame of single cells ([`Frame::blend`], [`crate::blend`]):
  /// while plain cells step them, up to [`crate::blend::MAX_BLEND`] a frame, each cell's states
  /// over the frame's generations come with the frame (for a rule of more than two states in the
  /// colours of [`Session::set_palette`], else the rule's own). A frame the recursion or the GPU
  /// leapt to says so, as does one of more generations. It costs a look at the view's tiles a
  /// generation and a note per cell that changed.
  pub fn set_blend(&self, on: bool) {
    self.send(Cmd::Blend(on), false);
  }

  /// Run `f` with the universe on the session's thread, between two strides, and wait for it:
  /// saving a file, reading statistics, anything this interface has no command for.
  pub fn with<R: Send + 'static>(&self, f: impl FnOnce(&mut Universe) -> R + Send + 'static) -> R {
    let (tx, rx) = mpsc::channel();
    self.send(
      Cmd::With(Box::new(move |u| {
        let _ = tx.send(f(u));
      })),
      true,
    );
    rx.recv().expect("the session's thread")
  }

  /// Wait until every command sent so far was carried out, the steps asked for were run, and a
  /// frame and the status show the result. (A playing session goes on meanwhile.)
  pub fn settle(&self) {
    let (tx, rx) = mpsc::channel();
    self.send(Cmd::Settle(tx), false);
    rx.recv().expect("the session's thread")
  }

  /// The newest frame. Never waits for the engine; a front end calls this once per refresh.
  pub fn frame(&self) -> Arc<Frame> {
    self.nudge_for_view();
    self.shared.frame.lock().unwrap().clone()
  }

  /// The next frame after frame `seq`, waiting for it at most `timeout`.
  pub fn frame_after(&self, seq: u64, timeout: Duration) -> Option<Arc<Frame>> {
    self.nudge_for_view();
    let g = self.shared.frame.lock().unwrap();
    let (g, _) = self.shared.frame_cv.wait_timeout_while(g, timeout, |f| f.seq <= seq).unwrap();
    (g.seq > seq).then(|| g.clone())
  }

  /// A stride that has kept a new view waiting past the session's patience is interrupted, once.
  fn nudge_for_view(&self) {
    let asked = self.shared.view_asked.load(SeqCst);
    if asked == 0 || !self.shared.striding.load(SeqCst) || self.shared.view_grace.load(SeqCst) {
      return;
    }
    let waited = (self.shared.epoch.elapsed().as_nanos() as u64).saturating_sub(asked);
    if waited > self.shared.patience.as_nanos() as u64 && !self.shared.view_grace.swap(true, SeqCst) {
      // the queue's lock, as for every interrupt (see `send`)
      let _q = self.shared.queue.lock().unwrap();
      self.shared.interrupt.raise();
    }
  }

  pub fn status(&self) -> Status {
    self.shared.status.lock().unwrap().clone()
  }

  /// End the session and take the universe back.
  pub fn close(mut self) -> Universe {
    self.send(Cmd::Quit, true);
    self.thread.take().expect("a running session").join().expect("the session's thread")
  }
}

impl Drop for Session {
  fn drop(&mut self) {
    if let Some(t) = self.thread.take() {
      self.send(Cmd::Quit, true);
      let _ = t.join();
    }
  }
}

/// The session's thread.
struct Sim {
  u: Universe,
  sh: Arc<Shared>,
  running: bool,
  speed: Speed,
  view: View,
  interval: Duration,
  /// the pause a race of the engines may take, where the session was given one
  race_pause: Option<Duration>,
  overlays: Vec<Overlay>,
  /// the front end's colours for zoomed-out frames of a rule of many states
  palette: Option<Vec<[f32; 3]>>,
  /// the generations within a frame are counted
  blend: bool,
  /// where a rewind goes; `origin_dirty`: the state was edited at that generation since it was kept
  origin: Snapshot,
  origin_gen: u64,
  origin_dirty: bool,
  pending: u64,
  /// the state or the view changed since the last frame
  dirty: bool,
  /// when the next stride of a paced speed is due
  due: Instant,
  /// the clock of a pace in generations a second: when it was set, and the generation then
  clock: (Instant, u64),
  last_frame: Instant,
  seq: u64,
  quit: bool,
  /// buffers of frames nobody holds any more
  spare: Vec<Pixels>,
  render_avg: Duration,
  // the rates' window
  win_start: Instant,
  win_gens: u64,
  win_frames: u64,
  rate: f64,
  frame_rate: f64,
  last_report: (u64, Duration, Option<EngineKind>),
  population: u64,
  population_at: Instant,
  interrupts: u64,
  /// callers of [`Session::settle`]
  waiters: Vec<mpsc::Sender<()>>,
  /// the state was set anew (a start, a rewind, a paste): the engine of single generations is
  /// got ready when nothing else is asked for
  cold: bool,
  /// frames on the front end's device
  #[cfg(feature = "gpu")]
  frames: Option<crate::gpu::frames::FrameStore>,
}

impl Sim {
  fn new(mut u: Universe, sh: Arc<Shared>, config: SessionConfig) -> Sim {
    let origin = u.snapshot();
    let now = Instant::now();
    u.set_race_pause(config.race_pause.unwrap_or_else(|| race_pause_of(config.frame_interval)));
    Sim {
      origin_gen: origin.generation,
      origin,
      origin_dirty: false,
      u,
      sh,
      running: false,
      speed: config.speed,
      view: config.view,
      interval: config.frame_interval,
      race_pause: config.race_pause,
      overlays: config.overlays,
      palette: config.palette,
      blend: config.blend,
      pending: 0,
      dirty: true,
      due: now,
      clock: (now, 0),
      last_frame: now - Duration::from_secs(1),
      seq: 0,
      quit: false,
      spare: Vec::new(),
      render_avg: Duration::ZERO,
      win_start: now,
      win_gens: 0,
      win_frames: 0,
      rate: 0.0,
      frame_rate: 0.0,
      last_report: (0, Duration::ZERO, None),
      population: 0,
      population_at: now - Duration::from_secs(1),
      interrupts: 0,
      waiters: Vec::new(),
      cold: true,
      #[cfg(feature = "gpu")]
      frames: config.frame_device.and_then(|c| crate::gpu::frames::FrameStore::new(c).ok()),
    }
  }

  fn run(mut self) -> Universe {
    while !self.quit {
      self.commands(None);
      if self.quit {
        break;
      }
      let worked = self.work();
      // what came while the stride ran is carried out before its frame is cut: a view asked for
      // meanwhile (a stride is interrupted for one, once) is in that frame, not behind the next
      // stride
      self.commands(None);
      if self.quit {
        break;
      }
      let now = Instant::now();
      // a frame when the state or the view changed: at once while paused, at the display's pace
      // while playing
      // (a frame an eighth of the interval early is on time: strides paced at the display's own
      // rate come a hair before or after it)
      if self.dirty && (!self.running || now + self.interval / 8 >= self.last_frame + self.interval) {
        self.publish();
      } else if self.dirty && self.running && self.speed == Speed::Max {
        // a stride at full speed fills its frame's time but for a rest: wait that out, and show it
        self.wait_until(self.last_frame + self.interval);
        if self.sh.queue.lock().unwrap().is_empty() {
          self.publish();
        }
      }
      self.report();
      if self.pending == 0 && !self.dirty {
        for w in self.waiters.drain(..) {
          let _ = w.send(());
        }
      }
      if !worked {
        self.idle();
      }
    }
    self.u
  }

  /// Carry out the commands queued; with `wait`, sleep until one comes or the time is over.
  fn commands(&mut self, wait: Option<Option<Instant>>) {
    let cmds: Vec<Cmd> = {
      let mut q = self.sh.queue.lock().unwrap();
      if let (true, Some(until)) = (q.is_empty(), wait) {
        match until {
          None => q = self.sh.wake.wait_while(q, |q| q.is_empty()).unwrap(),
          Some(t) => {
            let left = t.saturating_duration_since(Instant::now());
            q = self.sh.wake.wait_timeout_while(q, left, |q| q.is_empty()).unwrap().0;
          }
        }
      }
      let cmds: Vec<Cmd> = q.drain(..).collect();
      if !cmds.is_empty() {
        // the interrupts raised so far were for these
        self.sh.interrupt.clear();
      }
      cmds
    };
    let mut viewed = false;
    for c in cmds {
      match c {
        Cmd::Play => {
          if !self.running {
            self.running = true;
            self.clock_reset();
            self.window_reset();
          }
        }
        Cmd::Pause => {
          // a long step stops where it is: the generations it has not run are dropped
          self.running = false;
          self.pending = 0;
        }
        Cmd::Step(n) => {
          self.running = false;
          self.pending = self.pending.saturating_add(n);
        }
        Cmd::Speed(s) => {
          if s != self.speed {
            // other strides: the engine stayed with shows itself again
            self.u.race_soon();
          }
          self.speed = s;
          self.clock_reset();
          self.window_reset();
        }
        Cmd::View(v) => {
          viewed = true;
          if v != self.view {
            self.view = v;
            self.dirty = true;
          }
        }
        #[cfg(feature = "gpu")]
        Cmd::FrameDevice(ctx) => {
          self.frames = ctx.and_then(|c| crate::gpu::frames::FrameStore::new(c).ok());
          self.dirty = true;
        }
        Cmd::FrameInterval(d) => {
          self.interval = d.max(Duration::from_micros(100));
          self.u.set_race_pause(self.race_pause.unwrap_or_else(|| race_pause_of(self.interval)));
        }
        Cmd::Edit(cells) => {
          self.u.set_cells(&cells);
          self.edited();
        }
        Cmd::Paste(p, origin) => {
          // a pattern the rule cannot hold is not pasted; the universe is as it was
          let _ = self.u.load(&p, origin);
          self.edited();
          self.cold = true;
        }
        Cmd::ClearRect(r) => {
          self.u.clear_rect(r);
          self.edited();
        }
        Cmd::Clear => {
          self.u.clear();
          self.origin_gen = 0;
          self.origin_dirty = true;
          self.pending = 0;
          self.clock_reset();
          self.dirty = true;
        }
        Cmd::Rewind => {
          // edits made at the origin and not yet kept are the origin: nothing to go back from
          if !(self.origin_dirty && self.u.generation() == self.origin_gen) {
            self.u.restore(&self.origin).expect("the session's kept state");
          }
          self.pending = 0;
          self.clock_reset();
          self.dirty = true;
          self.cold = true;
        }
        Cmd::SetOrigin => {
          self.origin_gen = self.u.generation();
          self.origin_dirty = true;
          self.keep_origin();
        }
        Cmd::Overlays(o) => {
          self.overlays = o;
          self.dirty = true;
        }
        Cmd::Palette(p) => {
          self.palette = p;
          self.dirty = true;
        }
        Cmd::Blend(on) => {
          self.blend = on;
          if !on {
            self.u.blend_end();
          }
          self.dirty = true;
        }
        Cmd::With(f) => {
          f(&mut self.u);
          self.edited();
          self.cold = true;
        }
        Cmd::Settle(tx) => self.waiters.push(tx),
        Cmd::Quit => self.quit = true,
      }
    }
    if viewed && !self.dirty {
      // the view asked for is the one shown: no frame is owed for it
      self.view_shown();
    }
  }

  /// The frame of the view asked for is out (or that view was the one shown): no stride is
  /// interrupted for it any more, unless another view came meanwhile and waits in the queue.
  fn view_shown(&self) {
    let q = self.sh.queue.lock().unwrap();
    if !q.iter().any(|c| matches!(c, Cmd::View(_))) {
      self.sh.view_asked.store(0, SeqCst);
    }
  }

  fn edited(&mut self) {
    self.dirty = true;
    self.clock_reset();
    if self.u.generation() == self.origin_gen {
      self.origin_dirty = true;
    }
  }

  /// Before the universe leaves the origin's generation: keep the state as it was edited there.
  fn keep_origin(&mut self) {
    if self.origin_dirty && self.u.generation() == self.origin_gen {
      self.u.release(self.origin);
      self.origin = self.u.snapshot();
      self.origin_dirty = false;
    }
  }

  /// A stride, if one is due. Returns whether anything ran.
  fn work(&mut self) -> bool {
    let now = Instant::now();
    let rep = if self.pending > 0 {
      self.keep_origin();
      // the steps asked for, in strides that fill a frame as at full speed, up to what is left of
      // them: a frame after each shows how far a long step is, and a pause or a new view is taken
      // between them (a key's generation is one stride, at once)
      let budget = self.frame_budget();
      Some(self.stride(|u| u.steps(budget)))
    } else if self.running {
      match self.speed {
        Speed::Max => {
          self.keep_origin();
          let budget = self.frame_budget();
          Some(self.stride(|u| u.budget(budget)))
        }
        Speed::PerSecond(r) => {
          // a clock of generations: so many strides are due since it was set, and the universe is
          // run up to them
          let r = r.max(1e-6);
          let per_frame = r * self.interval.as_secs_f64();
          let s = if per_frame < 2.0 { 1u64 } else { 1u64 << (per_frame.log2().floor() as u32).min(40) };
          let period = s as f64 / r;
          let ticks = (now.duration_since(self.clock.0).as_secs_f64() / period).floor() as u64;
          let target = self.clock.1.saturating_add(ticks.saturating_mul(s));
          let have = self.u.generation();
          if target > have {
            self.keep_origin();
            let owed = target - have;
            let rep = if owed <= s {
              self.stride(|u| u.gens(owed))
            } else {
              // behind its pace: a frame's time of strides at once, as at full speed (where the
              // engine that keeps the pace is looked for), the generations owed at most
              let budget = self.frame_budget();
              self.stride(|u| u.within(budget, owed))
            };
            let have = self.u.generation();
            let cap = ((r * 0.25) as u64).max(2 * s);
            // (the stride took its time: the clock's target moved on meanwhile)
            let now = Instant::now();
            let ticks = (now.duration_since(self.clock.0).as_secs_f64() / period).floor() as u64;
            let target = self.clock.1.saturating_add(ticks.saturating_mul(s));
            if target.saturating_sub(have) > cap {
              // the universe does not keep the pace: no debt beyond a quarter of a second (and no
              // rest either: the clock is set so that the debt is the cap)
              self.clock = (now.checked_sub(Duration::from_secs_f64(cap as f64 / r)).unwrap_or(now), have);
            }
            // the next stride when the clock's target passes the generation again: at once as
            // long as the universe is behind
            let done = have.saturating_sub(self.clock.1) / s;
            self.due = self.clock.0 + Duration::from_secs_f64(period * (done.min(1 << 40) + 1) as f64).min(Duration::from_secs(1 << 30));
            Some(rep)
          } else {
            self.due = self.clock.0 + Duration::from_secs_f64(period * (ticks.min(1 << 40) + 1) as f64).min(Duration::from_secs(1 << 30));
            None
          }
        }
        Speed::Stride(k) => {
          if now >= self.due {
            self.keep_origin();
            let rep = self.stride(|u| u.gens(1u64 << k.min(62)));
            self.due = (self.due + self.interval).max(Instant::now());
            Some(rep)
          } else {
            None
          }
        }
      }
    } else {
      None
    };
    let Some(rep) = rep else { return false };
    if self.pending > 0 {
      self.pending -= rep.generations.min(self.pending);
    }
    if rep.generations > 0 {
      self.dirty = true;
      self.win_gens += rep.generations;
      self.last_report = (rep.generations, rep.wall, rep.by_engine.iter().max_by_key(|e| e.1.generations).map(|e| e.0));
    }
    if rep.interrupted {
      self.interrupts += 1;
    }
    true
  }

  /// The time a frame leaves for strides: what the frame's cutting takes comes off the interval.
  fn frame_budget(&self) -> Duration {
    self.interval.saturating_sub(self.render_avg + Duration::from_micros(60)).max(self.interval / 4)
  }

  /// One stride with the bookkeeping around it: a new view may interrupt it once it ran long.
  fn stride(&mut self, f: impl FnOnce(&mut Stride<'_>) -> StepReport) -> StepReport {
    if self.dirty && self.sh.view_grace.load(SeqCst) {
      // the last stride was interrupted for a view, and this one will not be: the frame owed goes
      // out before it begins, at the display's pace
      let due = self.last_frame + self.interval;
      let left = due.saturating_duration_since(Instant::now());
      if !left.is_zero() {
        std::thread::sleep(left);
      }
      self.publish();
    }
    self.sh.striding.store(true, SeqCst);
    let pending = self.pending;
    let rep = f(&mut Stride { u: &mut self.u, pending });
    self.sh.striding.store(false, SeqCst);
    if !rep.interrupted {
      // a stride ran to its end: the next one may be interrupted for a view again
      self.sh.view_grace.store(false, SeqCst);
    }
    rep
  }

  /// Nothing ran: sleep until the next stride or frame is due, or a command comes.
  fn idle(&mut self) {
    if !self.waiters.is_empty() && !self.dirty {
      return;
    }
    if !self.running && self.pending == 0 && !self.dirty {
      if self.cold && self.sh.queue.lock().unwrap().is_empty() {
        // paused with nothing to do: the first key's generation need not load the tiles
        self.cold = false;
        self.u.warm();
        return;
      }
      self.commands(Some(None));
      return;
    }
    let mut until = if self.running { self.due } else { Instant::now() };
    if self.dirty {
      until = until.min(self.last_frame + self.interval);
    }
    self.wait_until(until);
  }

  /// Sleep until `until` or until a command comes.
  fn wait_until(&mut self, until: Instant) {
    // in slices of a millisecond, between which the queue is looked at: a wait on the condition
    // variable with a timeout wakes up to a timer tick late (15 ms on Windows), a sleep does not.
    // The last stretch is spun, giving the core away at every turn
    loop {
      if !self.sh.queue.lock().unwrap().is_empty() {
        return;
      }
      let left = until.saturating_duration_since(Instant::now());
      if left <= Duration::from_micros(1500) {
        break;
      }
      std::thread::sleep((left - Duration::from_micros(1000)).min(Duration::from_millis(1)));
    }
    while Instant::now() < until && self.sh.queue.lock().unwrap().is_empty() {
      std::thread::yield_now();
    }
  }

  fn window_reset(&mut self) {
    self.win_start = Instant::now();
    self.win_gens = 0;
    self.win_frames = 0;
  }

  /// The pace's clock starts here: at this time, from this generation.
  fn clock_reset(&mut self) {
    self.clock = (Instant::now(), self.u.generation());
    self.due = self.clock.0;
  }

  /// Refresh the status.
  fn report(&mut self) {
    let now = Instant::now();
    let dt = now.duration_since(self.win_start);
    if dt >= Duration::from_millis(500) {
      self.rate = self.win_gens as f64 / dt.as_secs_f64();
      self.frame_rate = self.win_frames as f64 / dt.as_secs_f64();
      self.window_reset();
    }
    self.report_slow();
    let mut st = self.sh.status.lock().unwrap();
    st.running = self.running;
    st.generation = self.u.generation();
    st.speed = self.speed;
    st.rate = if self.running { self.rate } else { 0.0 };
    st.frame_rate = self.frame_rate;
    st.engine = self.last_report.2;
    st.holder = self.u.holder();
    st.stride = (self.last_report.0, self.last_report.1);
    st.population = self.population;
    st.pending_steps = self.pending;
    st.origin = self.origin_gen;
    st.frames = self.seq;
    st.interrupts = self.interrupts;
    st.races = self.u.races();
  }

  /// The slower part of the status: what a front end shows a few times a second.
  fn report_slow(&mut self) {
    let now = Instant::now();
    if now.duration_since(self.population_at) < Duration::from_millis(250) {
      return;
    }
    self.population = self.u.population_tracked();
    self.population_at = now;
    #[cfg(feature = "gpu")]
    if let (false, Some(e)) = (self.u.has_gpu(), self.u.gpu_error()) {
      let mut st = self.sh.status.lock().unwrap();
      if matches!(st.gpu, GpuState::Ready { .. }) {
        st.gpu = GpuState::Failed(e);
      }
    }
  }

  /// The generations since the frame before, counted per cell of `view` ([`Session::set_blend`]),
  /// and the counting of the next frame's from here.
  fn blend_of(&mut self, view: &View) -> Result<crate::blend::Blend, crate::blend::NoBlend> {
    if view.level > 0 {
      self.u.blend_end();
      return Err(crate::blend::NoBlend::Zoomed);
    }
    let r = self.u.blend_take(self.palette.as_deref());
    // (a take starts the counting again for the view it had: a new view starts its own)
    if self.u.blend_rect() != Some(view.rect()) {
      self.u.blend_begin(view.rect());
      return Err(crate::blend::NoBlend::Still);
    }
    r
  }

  /// Cut a frame of the view and hand it out.
  fn publish(&mut self) {
    let t = Instant::now();
    let view = self.view;
    let n = view.pixels().min(1 << 26);
    // on the front end's device, where it gave one: nothing is cut cell by cell
    #[cfg(feature = "gpu")]
    let gpu = match (view.level, self.frames.as_mut()) {
      (0, Some(store)) => self.u.device_frame(view.rect(), store),
      _ => None,
    };
    #[cfg(feature = "gpu")]
    let on_device = gpu.is_some();
    #[cfg(not(feature = "gpu"))]
    let on_device = false;
    let pixels = if on_device {
      Pixels::Cells(Vec::new())
    } else if view.level == 0 {
      let mut buf = match self.spare.iter().position(|p| matches!(p, Pixels::Cells(_))).map(|i| self.spare.swap_remove(i)) {
        Some(Pixels::Cells(b)) => b,
        _ => Vec::new(),
      };
      buf.resize(n, 0);
      if n == view.pixels() {
        self.u.read_region(view.rect(), &mut buf);
      }
      Pixels::Cells(buf)
    } else if let Some(pal) = self.palette.as_ref().filter(|_| self.u.rule().states() > 2) {
      let (mut live, mut mean) = match self.spare.iter().position(|p| matches!(p, Pixels::Colours { .. })).map(|i| self.spare.swap_remove(i)) {
        Some(Pixels::Colours { live, mean }) => (live, mean),
        _ => (Vec::new(), Vec::new()),
      };
      live.resize(n, 0);
      mean.resize(n, 0);
      if n == view.pixels() {
        self.u.colours(view.x, view.y, view.level, view.w as usize, view.h as usize, pal, &mut live, &mut mean);
      }
      Pixels::Colours { live, mean }
    } else {
      let mut buf = match self.spare.iter().position(|p| matches!(p, Pixels::Counts(_))).map(|i| self.spare.swap_remove(i)) {
        Some(Pixels::Counts(b)) => b,
        _ => Vec::new(),
      };
      buf.resize(n, 0);
      if n == view.pixels() {
        self.u.coverage(view.x, view.y, view.level, view.w as usize, view.h as usize, &mut buf);
      }
      Pixels::Counts(buf)
    };
    let blend = self.blend.then(|| self.blend_of(&view));
    let overlays = self.overlays.clone();
    let layers: Vec<Layer> = overlays.iter().map(|o| layer(&mut self.u, o, &view)).collect();
    self.seq += 1;
    let render = t.elapsed();
    self.render_avg = if self.render_avg.is_zero() { render } else { (self.render_avg * 7 + render) / 8 };
    let frame = Arc::new(Frame {
      seq: self.seq,
      generation: self.u.generation(),
      view,
      pixels,
      layers,
      holder: self.u.holder(),
      render,
      at: Instant::now(),
      #[cfg(feature = "gpu")]
      gpu,
      blend,
    });
    let old = {
      let mut f = self.sh.frame.lock().unwrap();
      std::mem::replace(&mut *f, frame)
    };
    self.sh.frame_cv.notify_all();
    // the last frame's buffer serves again once nobody holds the frame
    if let Ok(old) = Arc::try_unwrap(old) {
      if self.spare.len() < 4 {
        self.spare.push(old.pixels);
      }
    }
    self.view_shown();
    self.last_frame = Instant::now();
    self.win_frames += 1;
    self.dirty = false;
  }
}

/// What a stride runs: so many generations, the steps asked for, or a time budget.
struct Stride<'a> {
  u: &'a mut Universe,
  pending: u64,
}

impl Stride<'_> {
  fn gens(&mut self, n: u64) -> StepReport {
    self.u.advance(n)
  }
  fn steps(&mut self, d: Duration) -> StepReport {
    // strides within the budget, the steps asked for at most; a single generation by a key as
    // well: the engine that holds the state runs it
    self.u.step_within(d, self.pending)
  }
  fn budget(&mut self, d: Duration) -> StepReport {
    self.u.step_for(d)
  }
  fn within(&mut self, d: Duration, generations: u64) -> StepReport {
    self.u.step_within(d, generations)
  }
}

/// The pause a race may take where the session was given none: a frame, within 8 and 50 ms (a
/// display of 60 frames a second loses one frame to a race, one of 500 four).
fn race_pause_of(interval: Duration) -> Duration {
  interval.clamp(Duration::from_millis(8), Duration::from_millis(50))
}

/// One overlay of a frame, from the engines' own structures.
fn layer(u: &mut Universe, overlay: &Overlay, view: &View) -> Layer {
  let rect = view.rect();
  match overlay {
    Overlay::BoundingBox => {
      let b = u.bounding_box();
      Layer { name: "bounding box".into(), marks: b.iter().map(|&rect| Mark { rect, kind: 0, value: 0 }).collect(), text: vec![b.map_or("empty".into(), |b| format!("{} x {} cells", b.w, b.h))] }
    }
    Overlay::CellTiles => {
      let tiles = u.cell_tiles(rect);
      let (mut stepped, mut strips, mut active) = (0u64, 0u64, 0u64);
      let marks = tiles
        .iter()
        .map(|t| {
          let (s, m) = t.stepped.unwrap_or((0, 0));
          stepped += t.stepped.is_some() as u64;
          strips += s as u64;
          active += t.active as u64;
          let kind = match (t.stepped.is_some(), t.active) {
            (false, false) => 0,
            (true, false) => 1,
            (true, true) => 2,
            (false, true) => 3,
          };
          Mark { rect: Rect::new(t.x, t.y, 64, 64), kind, value: s as u64 | (m as u64) << 16 }
        })
        .collect();
      Layer { name: "cell tiles".into(), marks, text: vec![format!("{} tiles in view; the last generation stepped {stepped} of them ({strips} strips), the next steps {active}", tiles.len())] }
    }
    Overlay::Events => {
      let cells = u.events(rect);
      Layer { name: "events".into(), text: vec![format!("{} cells in view are evaluated next", cells.len())], marks: cells.into_iter().map(|(x, y)| Mark { rect: Rect::new(x, y, 1, 1), kind: 0, value: 0 }).collect() }
    }
    Overlay::Nodes { level } => {
      let level = (*level).max(u.base_tile_log2());
      let (tx0, ty0, nx, ny) = rect.tiles(level);
      if nx * ny > 1 << 20 {
        return Layer { name: "nodes".into(), marks: Vec::new(), text: vec![format!("{} nodes of 2^{level} cells in view: too many to mark", nx * ny)] };
      }
      let ids = u.node_ids(rect, level);
      let empty = u.observer_empty(level);
      let side = 1u64 << level;
      let mut distinct: rustc_hash::FxHashSet<u32> = Default::default();
      let marks = ids
        .iter()
        .enumerate()
        .filter(|(_, &id)| id != crate::tile::NONE)
        .map(|(i, &id)| {
          distinct.insert(id);
          Mark { rect: Rect::new((tx0 + (i % nx) as i64) << level, (ty0 + (i / nx) as i64) << level, side, side), kind: (Some(id) != empty) as u32, value: id as u64 }
        })
        .collect();
      Layer { name: "nodes".into(), marks, text: vec![format!("{} nodes of 2^{level} cells in view, {} distinct", nx * ny, distinct.len())] }
    }
    Overlay::GpuTiles => {
      #[cfg(feature = "gpu")]
      if let Some(g) = u.gpu_tiles() {
        let (tw, th) = (g.tile.0 as u64, g.tile.1 as u64);
        let mut marks = vec![Mark { rect: Rect::new(g.x, g.y, g.w, g.h), kind: 0, value: 0 }];
        if let Some((x0, y0, x1, y1)) = g.live {
          marks.push(Mark { rect: Rect::from_corners(x0, y0, x1, y1), kind: 1, value: 0 });
        }
        if let Some((a, b, c, d)) = g.dispatched {
          marks.push(Mark { rect: Rect::new(g.x + a as i64 * tw as i64, g.y + b as i64 * th as i64, (c - a) as u64 * tw, (d - b) as u64 * th), kind: 2, value: 0 });
        }
        let (mut changed, mut live) = (0u64, 0u64);
        for (i, &f) in g.flags.iter().enumerate() {
          if f == 0 {
            continue;
          }
          changed += (f & 1) as u64;
          live += (f >> 1 & 1) as u64;
          let r = Rect::new(g.x + (i as u32 % g.nx) as i64 * tw as i64, g.y + (i as u32 / g.nx) as i64 * th as i64, tw, th);
          if !r.intersect(&rect).is_empty() {
            marks.push(Mark { rect: r, kind: 3, value: f as u64 });
          }
        }
        let text = vec![format!("{}: a grid of {} x {} cells in {} x {} tiles of {tw} x {th}; {changed} tiles changed in the last dispatch, {live} hold live cells", g.kernel, g.w, g.h, g.nx, g.ny)];
        return Layer { name: "gpu tiles".into(), marks, text };
      }
      Layer { name: "gpu tiles".into(), marks: Vec::new(), text: vec!["the GPU does not hold the state".into()] }
    }
    Overlay::Custom(f) => f(u, view),
  }
}
