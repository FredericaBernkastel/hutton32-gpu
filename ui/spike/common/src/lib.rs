//! What the three spike windows share (ui/spec.html, work `spike`): the counter's session, the
//! run's phases, the keys sent to the window, the statistics and the logs.
//!
//! A window built on any toolkit does the same three things: it shows the session's newest frame
//! of 512 × 512 cells, a readout and one live chart; it calls [`Spike::on_key`] when the `.` key
//! arrives; and it calls [`Spike::presented`] once a frame has gone to the display. Everything
//! measured is measured here, the same way for every toolkit:
//!
//! * warm-up (2 s, not counted), then the counter plays at full speed for `--seconds`: the time
//!   between two frames presented (median, p99, worst, how many over 3 ms);
//! * then the session pauses and `--keys` presses of `.` are posted to the window's message queue,
//!   one every 150 ms, as Windows would deliver them: the time from a key to the first frame
//!   presented that shows the generation it stepped to, and to the key's arrival in the toolkit.
//!
//! A summary goes to `research/logs/<date>/spike/<name>-<present>.txt` and a line to
//! `research/logs/<date>/spike.tsv`.

use std::{
  collections::VecDeque,
  fmt::Write as _,
  io::Write as _,
  path::{Path, PathBuf},
  sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
  },
  time::{Duration, Instant},
};

use ghl::{
  live::{Frame, Pixels, Session, SessionConfig, Speed, View},
  Config, Pattern, Rule, Universe,
};

/// The frame's side in cells: the session's frame of the spike's question.
pub const SIDE: u32 = 512;
/// The display's refresh interval the session publishes frames for: 500 Hz.
pub const FRAME_INTERVAL: Duration = Duration::from_millis(2);
/// The frames the live chart shows, newest at the right.
pub const CHART: usize = 200;
const WARMUP: Duration = Duration::from_secs(2);
const KEY_EVERY: Duration = Duration::from_millis(150);

/// The run's options: `--seconds S` of playing (120), `--keys N` presses (40), `--present
/// fifo|mailbox|immediate` (the toolkits that let a window choose), `--sdr` (no HDR surface),
/// `--ui MODE` (a window that is built more than one way: which; egui-board), `--fullscreen`
/// (borderless, on the display the window opens on; wgpu has no exclusive fullscreen), `--size WxH`
/// (the window's inner size, where a window lets it be set), `--look LIST` (the hologram's passes,
/// where a window has them: glow, plates, dust, sparks, all).
#[derive(Clone, Debug)]
pub struct Args {
  pub seconds: f64,
  pub keys: u32,
  pub present: String,
  pub hdr: bool,
  pub ui: String,
  pub fullscreen: bool,
  pub size: Option<(u32, u32)>,
  pub look: String,
}

pub fn args() -> Args {
  let mut a = Args { seconds: 120.0, keys: 40, present: "fifo".into(), hdr: true, ui: String::new(), fullscreen: false, size: None, look: String::new() };
  let v: Vec<String> = std::env::args().skip(1).collect();
  let mut i = 0;
  while i < v.len() {
    match v[i].as_str() {
      "--seconds" => { a.seconds = v[i + 1].parse().expect("--seconds S"); i += 1; }
      "--keys" => { a.keys = v[i + 1].parse().expect("--keys N"); i += 1; }
      "--present" => { a.present = v[i + 1].clone(); i += 1; }
      "--sdr" => a.hdr = false,
      "--ui" => { a.ui = v[i + 1].clone(); i += 1; }
      "--fullscreen" => a.fullscreen = true,
      "--size" => {
        let (w, h) = v[i + 1].split_once('x').expect("--size WxH");
        a.size = Some((w.parse().expect("--size WxH"), h.parse().expect("--size WxH")));
        i += 1;
      }
      "--look" => { a.look = v[i + 1].clone(); i += 1; }
      x => panic!("unknown argument {x}"),
    }
    i += 1;
  }
  a
}

/// The repository's root, from this crate's place in it.
pub fn root() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().expect("the repository's root")
}

/// What the window says about its surface, for the log.
#[derive(Clone, Debug, Default)]
pub struct Surface {
  pub toolkit: String,
  pub format: String,
  pub color_space: String,
  pub present_mode: String,
  /// the display's luminance as the OS reports it: max, max full frame, SDR white (nits)
  pub display: String,
  pub hdr: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
  Warmup,
  Play,
  Settle,
  Keys,
  Done,
}

/// A key on its way: when it was posted, when the toolkit gave it to the window, and the
/// generation its step goes to.
struct Pending {
  sent: Instant,
  arrived: Instant,
  target: u64,
}

pub struct Spike {
  pub name: String,
  pub args: Args,
  pub session: Session,
  pub palette: Vec<[u8; 4]>,
  pub surface: Surface,
  /// the newest frame shown, its cells as RGBA (sRGB) and whether they are new since the last
  /// call of [`Spike::frame`]
  pub frame: Arc<Frame>,
  pub rgba: Vec<u8>,
  /// the time between the last [`CHART`] frames presented, ms, newest last
  pub chart: VecDeque<f32>,
  phase: Phase,
  phase_at: Instant,
  presents: Vec<Instant>,
  last_present: Option<Instant>,
  hwnd: Option<isize>,
  /// the window's title, to find it by where the toolkit does not hand out its handle
  title: Option<String>,
  /// the key on its way: when it was posted. Taken by the key that arrives; a key that never arrives
  /// is overwritten by the next, so a lost key cannot pair another with the wrong time
  sent: Arc<Mutex<Option<Instant>>>,
  stop: Arc<AtomicBool>,
  pending: VecDeque<Pending>,
  keys: Vec<(f64, f64)>,
  keys_seen: u32,
  shown_generation: u64,
  started: Instant,
  session_fps: Vec<f64>,
  rates: Vec<f64>,
  /// CPU time at the start and the end of playing
  cpu: [Cpu; 2],
  /// what the window was told while it ran (focus, occlusion), and when
  notes: Vec<(Instant, String)>,
  /// where the run's summary went, once it is written
  pub summary: Option<PathBuf>,
}

impl Spike {
  /// The counter (the default preset, Hutton32b, a tick of 272 generations) in a session of its
  /// own on the host's engines, a frame of 512 × 512 cells around it, 500 frames a second, at full
  /// speed.
  pub fn new(name: &str) -> Spike {
    let args = args();
    let path = root().join("research/patterns/presets/hutton32b_8bit_counter.rle");
    let loaded = Pattern::load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let rule = Rule::named(if loaded.rule.is_empty() { "Hutton32b" } else { &loaded.rule }).expect("the counter's rule");
    let palette: Vec<[u8; 4]> = (0..256).map(|s| if s == 0 { [0, 0, 0, 255] } else { let c = rule.palette().get(s).copied().unwrap_or([255, 255, 255]); [c[0], c[1], c[2], 255] }).collect();
    let mut u = Universe::new(rule, Config::default()).expect("a universe");
    u.load(&loaded.pattern, (0, 0)).expect("the counter");
    let b = u.bounding_box().expect("cells");
    let view = View::cells(b.x + (b.w as i64 - SIDE as i64) / 2, b.y + (b.h as i64 - SIDE as i64) / 2, SIDE, SIDE);
    let session = Session::new(u, SessionConfig { view, speed: Speed::Max, frame_interval: FRAME_INTERVAL, ..Default::default() });
    session.play();
    // the display stays on while the window plays: Windows turns it off after its idle time (300 s
    // here) with nobody at the keys, and then presents at about 64 frames a second
    unsafe {
      use windows_sys::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED};
      SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED);
    }
    let frame = session.frame();
    let now = Instant::now();
    Spike {
      name: name.into(),
      args,
      session,
      palette,
      surface: Surface { toolkit: name.into(), ..Default::default() },
      frame,
      rgba: vec![0; (SIDE * SIDE * 4) as usize],
      chart: VecDeque::with_capacity(CHART),
      phase: Phase::Warmup,
      phase_at: now,
      presents: Vec::with_capacity(200_000),
      last_present: None,
      hwnd: None,
      title: None,
      sent: Arc::new(Mutex::new(None)),
      stop: Arc::new(AtomicBool::new(false)),
      pending: VecDeque::new(),
      keys: Vec::new(),
      keys_seen: 0,
      shown_generation: 0,
      started: now,
      session_fps: Vec::new(),
      rates: Vec::new(),
      cpu: [Cpu::default(); 2],
      notes: Vec::new(),
      summary: None,
    }
  }

  /// The window's handle, for the keys posted to it.
  /// The window's title: when the keys start and no handle was given, the window is found by it.
  pub fn set_title(&mut self, title: &str) {
    self.title = Some(title.into());
  }

  pub fn set_hwnd(&mut self, hwnd: isize) {
    self.hwnd = Some(hwnd);
  }

  /// Take the newest frame; true if it is new, and then `rgba` holds its cells. The frame drawn
  /// next is this one: its generation is what a key's step is checked against.
  pub fn frame(&mut self) -> bool {
    let f = self.session.frame();
    let new = f.seq != self.frame.seq || self.shown_generation == 0;
    if new {
      if let Pixels::Cells(c) = &f.pixels {
        for (i, &s) in c.iter().enumerate() {
          self.rgba[4 * i..4 * i + 4].copy_from_slice(&self.palette[s as usize]);
        }
      }
      self.frame = f;
    }
    self.shown_generation = self.frame.generation.max(1);
    new
  }

  /// The readout: the generation, the rate, the frames, the phase.
  pub fn readout(&self) -> Vec<String> {
    let st = self.session.status();
    let ms = self.chart.back().copied().unwrap_or(0.0);
    vec![
      format!("generation {}", group(self.frame.generation)),
      format!("{} gen/s, held by {:?}", sci(st.rate), st.holder),
      format!("session {:.0} frames/s", st.frame_rate),
      format!("frame {:.2} ms", ms),
      format!("{} {}", self.surface.toolkit, self.phase_name()),
      format!("{} {}", self.surface.format, self.surface.color_space),
    ]
  }

  /// Something the window was told (it lost the focus, it was covered): kept with its time, and
  /// written beside the per-second timeline, so that a stretch of late frames can be told from
  /// the program's own.
  pub fn note(&mut self, what: impl Into<String>) {
    self.notes.push((Instant::now(), what.into()));
  }

  /// Whether the counter is playing and its frames are being timed.
  pub fn playing(&self) -> bool {
    self.phase == Phase::Play
  }

  /// Whether the keys are being sent and timed.
  pub fn in_keys(&self) -> bool {
    self.phase == Phase::Keys
  }

  fn phase_name(&self) -> String {
    match self.phase {
      Phase::Warmup => "warming up".into(),
      Phase::Play => format!("playing {:.0} / {:.0} s", self.phase_at.elapsed().as_secs_f64(), self.args.seconds),
      Phase::Settle => "pausing".into(),
      Phase::Keys => format!("keys {} / {}", self.keys_seen, self.args.keys),
      Phase::Done => "done".into(),
    }
  }

  /// The `.` key arrived: step one generation (the session is paused by then). Keys that arrive
  /// in another phase are a person's, and counted nowhere.
  pub fn on_key(&mut self) {
    let arrived = Instant::now();
    if self.phase != Phase::Keys {
      return;
    }
    let Some(sent) = self.sent.lock().unwrap().take() else { return };
    self.keys_seen += 1;
    let target = self.session.status().generation + 1 + self.pending.len() as u64;
    self.session.step(1);
    self.pending.push_back(Pending { sent, arrived, target });
  }

  /// A frame went to the display (or, where the toolkit does not say when, was drawn). Returns
  /// false when the run is over and the logs are written: the window closes.
  pub fn presented(&mut self) -> bool {
    let now = Instant::now();
    if let Some(p) = self.last_present {
      let ms = (now - p).as_secs_f32() * 1e3;
      if self.chart.len() == CHART {
        self.chart.pop_front();
      }
      self.chart.push_back(ms);
    }
    self.last_present = Some(now);
    match self.phase {
      Phase::Warmup if self.phase_at.elapsed() >= WARMUP => {
        self.cpu[0] = Cpu::now();
        self.enter(Phase::Play);
      }
      Phase::Play => {
        self.presents.push(now);
        if self.presents.len() % 250 == 0 {
          let st = self.session.status();
          self.session_fps.push(st.frame_rate);
          self.rates.push(st.rate);
        }
        if self.phase_at.elapsed().as_secs_f64() >= self.args.seconds {
          self.cpu[1] = Cpu::now();
          self.session.pause();
          self.enter(Phase::Settle);
        }
      }
      Phase::Settle if self.phase_at.elapsed() >= Duration::from_millis(500) => {
        self.session.settle();
        self.start_keys();
        self.enter(Phase::Keys);
      }
      Phase::Keys => {
        while let Some(p) = self.pending.front() {
          if self.shown_generation < p.target {
            break;
          }
          let p = self.pending.pop_front().unwrap();
          self.keys.push(((p.arrived - p.sent).as_secs_f64() * 1e3, (now - p.sent).as_secs_f64() * 1e3));
        }
        let all_sent = self.keys_seen >= self.args.keys;
        if (all_sent && self.pending.is_empty()) || self.phase_at.elapsed() > KEY_EVERY * (self.args.keys + 20) {
          self.stop.store(true, Ordering::SeqCst);
          self.write_logs();
          self.enter(Phase::Done);
        }
      }
      Phase::Done => return false,
      _ => {}
    }
    true
  }

  fn enter(&mut self, p: Phase) {
    self.phase = p;
    self.phase_at = Instant::now();
  }

  /// A thread that posts `.` to the window every 150 ms, as WM_KEYDOWN and WM_KEYUP in its
  /// message queue, and says when it posted each.
  fn start_keys(&mut self) {
    if self.hwnd.is_none() {
      if let Some(t) = &self.title {
        let wide: Vec<u16> = t.encode_utf16().chain(std::iter::once(0)).collect();
        let h = unsafe { windows_sys::Win32::UI::WindowsAndMessaging::FindWindowW(std::ptr::null(), wide.as_ptr()) };
        if !h.is_null() {
          self.hwnd = Some(h as isize);
        }
      }
    }
    let Some(hwnd) = self.hwnd else {
      eprintln!("{}: no window handle, no keys", self.name);
      return;
    };
    let slot = self.sent.clone();
    let (n, stop) = (self.args.keys, self.stop.clone());
    std::thread::spawn(move || {
      use windows_sys::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_KEYDOWN, WM_KEYUP};
      const VK_OEM_PERIOD: usize = 0xBE;
      const SCAN: isize = 0x34;
      for _ in 0..n {
        std::thread::sleep(KEY_EVERY);
        if stop.load(Ordering::SeqCst) {
          return;
        }
        let t = Instant::now();
        *slot.lock().unwrap() = Some(t);
        unsafe {
          PostMessageW(hwnd as _, WM_KEYDOWN, VK_OEM_PERIOD, 1 | (SCAN << 16));
          PostMessageW(hwnd as _, WM_KEYUP, VK_OEM_PERIOD, 1 | (SCAN << 16) | (1 << 30) | (1 << 31));
        }
      }
    });
  }

  /// The play's frames: presented a second, the share over 3 ms (%), the p99 of the frame times (ms).
  pub fn frame_summary(&self) -> (f64, f64, f64) {
    let gaps: Vec<f64> = self.presents.windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3).collect();
    let secs = match (self.presents.first(), self.presents.last()) {
      (Some(a), Some(b)) => (*b - *a).as_secs_f64(),
      _ => 0.0,
    };
    let fps = if secs > 0.0 { (self.presents.len() - 1) as f64 / secs } else { 0.0 };
    let over = 100.0 * gaps.iter().filter(|&&g| g > 3.0).count() as f64 / gaps.len().max(1) as f64;
    (fps, over, pct(&gaps, 0.99))
  }

  fn write_logs(&mut self) {
    let gaps: Vec<f64> = self.presents.windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3).collect();
    let secs = match (self.presents.first(), self.presents.last()) {
      (Some(a), Some(b)) => (*b - *a).as_secs_f64(),
      _ => 0.0,
    };
    let fps = if secs > 0.0 { (self.presents.len() - 1) as f64 / secs } else { 0.0 };
    let (g50, g99, gmax) = (pct(&gaps, 0.5), pct(&gaps, 0.99), gaps.iter().copied().fold(0.0, f64::max));
    let over3 = gaps.iter().filter(|&&g| g > 3.0).count();
    let arrive: Vec<f64> = self.keys.iter().map(|k| k.0).collect();
    let shown: Vec<f64> = self.keys.iter().map(|k| k.1).collect();
    let mut s = String::new();
    let _ = writeln!(s, "spike: {} (present {}), {}", self.name, self.surface.present_mode, date());
    let _ = writeln!(s, "surface: {} / {}; HDR {}; display {}", self.surface.format, self.surface.color_space, if self.surface.hdr { "on" } else { "off" }, self.surface.display);
    let _ = writeln!(s, "pattern: the counter (presets/hutton32b_8bit_counter.rle), {SIDE} x {SIDE} cells, speed Max, host engines, frame interval {} ms", FRAME_INTERVAL.as_millis());
    let _ = writeln!(s, "playing {:.1} s: {} frames presented, {:.1} a second", secs, self.presents.len(), fps);
    let _ = writeln!(s, "frame time ms: median {:.3}, p99 {:.3}, worst {:.3}; {} of {} over 3 ms ({:.3} %)", g50, g99, gmax, over3, gaps.len(), 100.0 * over3 as f64 / gaps.len().max(1) as f64);
    let _ = writeln!(s, "session: {:.0} frames published a second (median of samples), {} generations a second", pct(&self.session_fps, 0.5), sci(pct(&self.rates, 0.5)));
    let _ = writeln!(s, "keys: {} of {} shown; key to frame presented ms: median {:.2}, p99 {:.2}, worst {:.2}; key to its arrival in the toolkit: median {:.2}, worst {:.2}",
      self.keys.len(), self.args.keys, pct(&shown, 0.5), pct(&shown, 0.99), shown.iter().copied().fold(0.0, f64::max), pct(&arrive, 0.5), arrive.iter().copied().fold(0.0, f64::max));
    let c = Cpu::share(&self.cpu);
    let _ = writeln!(s, "CPU while playing, in cores of {}: this program {:.2} (the thread that draws {:.2}, the rest: the session's engines and the driver's threads {:.2}); the machine {:.2} busy ({:.0} %), of which other programs {:.2}",
      c.cores, c.app, c.ui, c.app - c.ui, c.machine, 100.0 * c.machine / c.cores as f64, c.machine - c.app);
    // a line a second of play: frames presented, the worst gap, the gaps over 3 ms
    let mut timeline = String::from("second	frames	worst_ms	over_3ms
");
    let mut slow = 0;
    if let Some(&t0) = self.presents.first() {
      let mut sec = vec![(0u32, 0f64, 0u32); secs.ceil() as usize + 1];
      for w in self.presents.windows(2) {
        let i = ((w[1] - t0).as_secs_f64() as usize).min(sec.len() - 1);
        let g = (w[1] - w[0]).as_secs_f64() * 1e3;
        sec[i].0 += 1;
        sec[i].1 = sec[i].1.max(g);
        sec[i].2 += u32::from(g > 3.0);
      }
      let whole = secs.floor() as usize;
      for (i, (n, worst, over)) in sec.iter().enumerate() {
        if i < whole && *n < 480 {
          slow += 1;
        }
        let _ = writeln!(timeline, "{i}	{n}	{worst:.3}	{over}");
      }
      for (t, what) in &self.notes {
        let at = if *t >= t0 { (*t - t0).as_secs_f64() } else { -(t0 - *t).as_secs_f64() };
        let _ = writeln!(timeline, "# {at:.3} s: {what}");
      }
    }
    let noted: Vec<String> = self.notes.iter().map(|(t, w)| format!("{:.1} s {w}", (*t - self.started).as_secs_f64())).collect();
    let _ = writeln!(s, "seconds of play with fewer than 480 frames: {slow} of {:.0}; the window was told: {}", secs.floor(), if noted.is_empty() { "nothing".to_string() } else { noted.join(", ") });
    let _ = writeln!(s, "wall clock: {:.1} s", self.started.elapsed().as_secs_f64());
    print!("{s}");
    let dir = root().join("research/logs").join(date());
    let _ = std::fs::create_dir_all(dir.join("spike"));
    // a run of the same window and present mode as an earlier one gets a name of its own (", 2", ...)
    let base = format!("{}-{}", self.name, self.surface.present_mode.to_lowercase());
    let free = (1..).map(|n| if n == 1 { base.clone() } else { format!("{base}, {n}") }).find(|b| !dir.join("spike").join(format!("{b}.txt")).exists()).unwrap();
    let _ = std::fs::write(dir.join("spike").join(format!("{free}.txt")), &s);
    let _ = std::fs::write(dir.join("spike").join(format!("{free}.timeline.tsv")), &timeline);
    self.summary = Some(dir.join("spike").join(format!("{free}.txt")));
    let tsv = dir.join("spike.tsv");
    let new = !tsv.exists();
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&tsv) {
      if new {
        let _ = writeln!(f, "toolkit\tpresent\tformat\tcolor_space\thdr\tdisplay\tseconds\tframes\tfps\tframe_median_ms\tframe_p99_ms\tframe_max_ms\tover_3ms\tkeys\tkey_median_ms\tkey_p99_ms\tkey_max_ms\tarrive_median_ms\tsession_fps\trate\tcpu_app_cores\tcpu_ui_thread_cores\tcpu_machine_cores\tcpu_others_cores\tcores");
      }
      let _ = writeln!(f, "{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{}\t{:.1}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.0}\t{:.3e}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}",
        self.name, self.surface.present_mode, self.surface.format, self.surface.color_space, self.surface.hdr, self.surface.display, secs, self.presents.len(), fps, g50, g99, gmax, over3,
        self.keys.len(), pct(&shown, 0.5), pct(&shown, 0.99), shown.iter().copied().fold(0.0, f64::max), pct(&arrive, 0.5), pct(&self.session_fps, 0.5), pct(&self.rates, 0.5),
        c.app, c.ui, c.machine, c.machine - c.app, c.cores);
    }
  }
}

impl Drop for Spike {
  fn drop(&mut self) {
    self.stop.store(true, Ordering::SeqCst);
    unsafe {
      windows_sys::Win32::System::Power::SetThreadExecutionState(windows_sys::Win32::System::Power::ES_CONTINUOUS);
    }
  }
}

/// CPU time, in 100 ns: this process's, the calling thread's (the one that draws), and the machine's
/// busy and in all, with the wall clock.
#[derive(Clone, Copy, Debug)]
struct Cpu {
  at: Instant,
  app: u64,
  ui: u64,
  busy: u64,
  all: u64,
}

impl Default for Cpu {
  fn default() -> Self {
    Cpu { at: Instant::now(), app: 0, ui: 0, busy: 0, all: 0 }
  }
}

/// what a stretch of time took, in cores: this program, its drawing thread, the machine
struct Share {
  cores: usize,
  app: f64,
  ui: f64,
  machine: f64,
}

impl Cpu {
  fn now() -> Cpu {
    use windows_sys::Win32::{
      Foundation::FILETIME,
      System::Threading::{GetCurrentProcess, GetCurrentThread, GetProcessTimes, GetSystemTimes, GetThreadTimes},
    };
    let z = || FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let v = |f: FILETIME| (f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64;
    let (mut a, mut b, mut k, mut u) = (z(), z(), z(), z());
    let (mut tk, mut tu) = (z(), z());
    let (mut si, mut sk, mut su) = (z(), z(), z());
    unsafe {
      GetProcessTimes(GetCurrentProcess(), &mut a, &mut b, &mut k, &mut u);
      GetThreadTimes(GetCurrentThread(), &mut a, &mut b, &mut tk, &mut tu);
      GetSystemTimes(&mut si, &mut sk, &mut su);
    }
    // the system's kernel time holds its idle time
    Cpu { at: Instant::now(), app: v(k) + v(u), ui: v(tk) + v(tu), busy: v(sk) + v(su) - v(si), all: v(sk) + v(su) }
  }

  fn share(c: &[Cpu; 2]) -> Share {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let wall = (c[1].at - c[0].at).as_secs_f64() * 1e7;
    if wall <= 0.0 || c[1].all <= c[0].all {
      return Share { cores, app: 0.0, ui: 0.0, machine: 0.0 };
    }
    let machine = (c[1].busy - c[0].busy) as f64 / (c[1].all - c[0].all) as f64 * cores as f64;
    Share { cores, app: (c[1].app - c[0].app) as f64 / wall, ui: (c[1].ui - c[0].ui) as f64 / wall, machine }
  }
}

fn pct(v: &[f64], q: f64) -> f64 {
  if v.is_empty() {
    return 0.0;
  }
  let mut s = v.to_vec();
  s.sort_by(|a, b| a.partial_cmp(b).unwrap());
  s[((s.len() - 1) as f64 * q).round() as usize]
}

/// 1234567 as 1,234,567
pub fn group(n: u64) -> String {
  let s = n.to_string();
  let mut o = String::new();
  for (i, c) in s.chars().enumerate() {
    if i > 0 && (s.len() - i) % 3 == 0 {
      o.push(',');
    }
    o.push(c);
  }
  o
}

/// a rate as 1.23e6
pub fn sci(x: f64) -> String {
  if x < 1e4 { format!("{x:.0}") } else { format!("{x:.2e}") }
}

/// Today, as the logs' folders are named (YYYY-MM-DD): the local date, as the repository's logs are.
pub fn date() -> String {
  let mut t: windows_sys::Win32::Foundation::SYSTEMTIME = unsafe { std::mem::zeroed() };
  unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t) };
  format!("{:04}-{:02}-{:02}", t.wYear, t.wMonth, t.wDay)
}
