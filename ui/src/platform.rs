//! The platform: the only module that names the window, its events, the swapchain, the clock,
//! Windows' own dialog and its power requests (ui/spec.html, How it is built and held: the code's
//! shape). Three threads besides the session's:
//!
//! * the event loop's (this one): keys and the pointer become commands at once, applied to the
//!   app; it never waits for the display, so a key reaches the universe as it comes;
//! * egui's: it builds the chrome from the app's scene when input comes or the scene changed, and
//!   hands its meshes over (option A of ui/docs/egui-fork.md);
//! * the frame's: one frame a refresh of the display, presented in Fifo with a latency of one;
//!   each frame takes the session's newest frame, uploads egui's last meshes once, writes the
//!   cells and the numbers, and draws. Paused with nothing moving, it draws nothing.

use std::{
  collections::HashMap,
  path::PathBuf,
  sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc, Arc, Condvar, Mutex,
  },
  time::{Duration, Instant},
};

use egui::vec2;
use ghl::GpuContext;
use ghl_ui::{
  app::{self, App, AppConfig, Command, Hooks, PanelCmd, Request},
  compose::{
    chrome::{Chrome, Face, SlotPlace},
    gpu::{Live, Resources},
  },
  files,
  keys::{Key, Mods, Press},
  layout::{PanelId, Shown},
  settings::Settings,
};
use winit::{
  application::ApplicationHandler,
  dpi::{LogicalSize, PhysicalPosition, PhysicalSize},
  event::{ElementState, MouseButton, WindowEvent},
  event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy},
  keyboard::{Key as WKey, KeyCode, ModifiersState, NamedKey, PhysicalKey},
  window::{CursorIcon, ResizeDirection, Window, WindowId},
};

/// The command line.
#[derive(Clone, Debug, Default)]
pub struct Args {
  pub open: Option<PathBuf>,
  pub fullscreen: bool,
  pub size: Option<(u32, u32)>,
  pub measure: Option<f64>,
  pub log: Option<PathBuf>,
  /// destroy the device this many seconds in, as a driver reset would (`frame.lost`)
  pub lose_after: Option<f64>,
  /// the drawer undocked into a window of its own from the start
  pub undock: bool,
  /// the timing run at one cell a pixel
  pub one: bool,
  /// the timing run on a soup of Life this many cells a side
  pub soup: Option<u32>,
  /// the timing run at 2^k generations a frame, in place of as fast as the frames allow
  pub stride: Option<u32>,
}

impl Args {
  pub fn parse() -> Args {
    let mut a = Args::default();
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
      match v[i].as_str() {
        "--fullscreen" => a.fullscreen = true,
        "--size" => {
          i += 1;
          a.size = v.get(i).and_then(|s| s.split_once('x')).and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
        }
        "--measure" => {
          i += 1;
          a.measure = v.get(i).and_then(|s| s.parse().ok());
        }
        "--log" => {
          i += 1;
          a.log = v.get(i).map(PathBuf::from);
        }
        "--undock" => a.undock = true,
        "--one" => a.one = true,
        "--soup" => {
          i += 1;
          a.soup = v.get(i).and_then(|s| s.parse().ok());
        }
        "--stride" => {
          i += 1;
          a.stride = v.get(i).and_then(|s| s.parse().ok());
        }
        "--lose-after" => {
          i += 1;
          a.lose_after = v.get(i).and_then(|s| s.parse().ok());
        }
        s => a.open = Some(PathBuf::from(s)),
      }
      i += 1;
    }
    a
  }
}

/// What the other threads send the event loop.
enum Wake {
  /// egui built: what it says to the window, what a person did, the controls, when it wants to
  /// build again
  Built(Box<Built>),
  /// the scene changed by itself (work done, a refusal): egui should build
  Scene,
  /// Windows' dialog answered
  Dialog(Option<PathBuf>),
  /// the device was lost: the frame's thread made another
  Lost(String),
  /// the timing run is over
  Done,
}

/// What a build of egui says to the event loop: what to tell the window, what a person did, the
/// controls, when egui wants to build again.
struct Built {
  target: Option<PanelId>,
  platform: egui::PlatformOutput,
  intents: Vec<Command>,
  controls: Vec<app::Control>,
  repaint: Duration,
}

/// A build of egui for the frame's thread.
struct Meshes {
  prims: Vec<egui::ClippedPrimitive>,
  textures: egui::TexturesDelta,
  ppp: f32,
  slots: Vec<SlotPlace>,
  faces: Vec<Face>,
}

impl Drop for Meshes {
  /// A build nobody drew (its window closed, the program leaving): its textures go unapplied.
  fn drop(&mut self) {
    self.textures.clear();
  }
}

/// Which window a build is for: the main one, or an undocked panel's.
enum Target {
  Main,
  Panel { id: PanelId, ctx: egui::Context, meshes: Arc<Mutex<Option<Meshes>>>, busy: Arc<AtomicBool> },
}

struct Job {
  target: Target,
  raw: egui::RawInput,
  scene: Box<app::scene::Scene>,
  /// the device was made anew: the fonts and the icons go to it again
  reset: bool,
}

/// A panel undocked into a window of its own: its window, its egui, its frame's thread.
struct Undocked {
  window: Arc<Window>,
  ctx: egui::Context,
  state: egui_winit::State,
  meshes: Arc<Mutex<Option<Meshes>>>,
  busy: Arc<AtomicBool>,
  quit: Arc<AtomicBool>,
  resized: Arc<Mutex<Option<PhysicalSize<u32>>>>,
  thread: Option<std::thread::JoinHandle<()>>,
  dirty: bool,
}

/// The device everything draws with, kept for the windows made later and made anew after a loss.
#[derive(Clone)]
struct Device {
  instance: wgpu::Instance,
  adapter: wgpu::Adapter,
  device: wgpu::Device,
  queue: wgpu::Queue,
}

/// What the threads share.
struct Shared {
  app: Mutex<App>,
  /// egui's newest build, not yet taken by the frame's thread
  meshes: Mutex<Option<Meshes>>,
  /// wakes the frame's thread
  wake: Condvar,
  wake_lock: Mutex<bool>,
  /// the window's size changed: (pixels, pixels a point)
  resized: Mutex<Option<(PhysicalSize<u32>, f32)>>,
  quit: AtomicBool,
  /// the frames presented, for the timing run, and the frame thread's own work in each (ms)
  presents: Mutex<Vec<Instant>>,
  work: Mutex<Vec<f64>>,
  egui_busy: AtomicBool,
  /// the device the engines share, for the hook (made anew after a loss)
  gpu: Arc<Mutex<Option<GpuContext>>>,
  device: Mutex<Option<Device>>,
  /// a loss of the device to come back from, and why
  lost: Mutex<Option<String>>,
  /// which device is the current one: a lost one's callback that comes late counts for nothing
  epoch: AtomicU64,
  /// frames presented in undocked panels' windows
  panel_frames: AtomicU64,
  started: Instant,
  frames: AtomicU64,
}

impl Shared {
  fn kick(&self) {
    *self.wake_lock.lock().expect("lock poisoned") = true;
    self.wake.notify_one();
  }
  fn now(&self) -> f64 {
    self.started.elapsed().as_secs_f64()
  }
}

pub fn run(args: Args) {
  // a timing run starts from the board as shipped and leaves a person's settings alone
  let settings = if args.measure.is_some() {
    Settings::default()
  } else {
    files::read(&files::settings_path()).ok().and_then(|b| String::from_utf8(b).ok()).map_or_else(Settings::default, |t| Settings::from_json(&t))
  };
  let event_loop = EventLoop::<Wake>::with_user_event().build().expect("an event loop");
  event_loop.set_control_flow(ControlFlow::Wait);
  let proxy = event_loop.create_proxy();
  let mut p = Platform {
    args,
    settings: Some(settings),
    proxy,
    window: None,
    shared: None,
    egui: None,
    state: None,
    jobs: None,
    mods: ModifiersState::empty(),
    cursor: None,
    dirty: true,
    next_build: None,
    frame_thread: None,
    undocked: HashMap::new(),
    reset: false,
  };
  event_loop.run_app(&mut p).expect("the event loop");
}

struct Platform {
  args: Args,
  settings: Option<Settings>,
  proxy: EventLoopProxy<Wake>,
  window: Option<Arc<Window>>,
  shared: Option<Arc<Shared>>,
  egui: Option<egui::Context>,
  state: Option<egui_winit::State>,
  jobs: Option<mpsc::Sender<Job>>,
  mods: ModifiersState,
  cursor: Option<PhysicalPosition<f64>>,
  /// input egui has not seen yet
  dirty: bool,
  next_build: Option<Instant>,
  frame_thread: Option<std::thread::JoinHandle<()>>,
  undocked: HashMap<PanelId, Undocked>,
  /// the next build gives egui's fonts and icons to a device made anew
  reset: bool,
}

/// A device of `adapter` with what the engines need: all of its limits, and the pipeline cache
/// where it has one. wgpu's own handler of errors no scope caught panics; this one says them, so
/// that a device lost under the engines is a loss to come back from, not the end of the program.
fn request(adapter: &wgpu::Adapter) -> Option<(wgpu::Device, wgpu::Queue)> {
  let features = adapter.features() & (wgpu::Features::PIPELINE_CACHE | wgpu::Features::TIMESTAMP_QUERY);
  let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
    label: Some("the window's"),
    required_features: features,
    required_limits: adapter.limits(),
    ..Default::default()
  }))
  .ok()?;
  device.on_uncaptured_error(Arc::new(|e: wgpu::Error| eprintln!("ghl-ui: wgpu: {e}")));
  Some((device, queue))
}

/// Vulkan first, DX12 second: a device the engines' kernels compile on and the window draws with.
fn device(window: Arc<Window>) -> (wgpu::Instance, wgpu::Surface<'static>, wgpu::Adapter, wgpu::Device, wgpu::Queue) {
  for backends in [wgpu::Backends::VULKAN, wgpu::Backends::DX12] {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from_env().unwrap_or(backends);
    desc.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    let instance = wgpu::Instance::new(desc);
    let Ok(surface) = instance.create_surface(window.clone()) else { continue };
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
      power_preference: wgpu::PowerPreference::HighPerformance,
      compatible_surface: Some(&surface),
      ..Default::default()
    })) else {
      continue;
    };
    let Some((device, queue)) = request(&adapter) else { continue };
    return (instance, surface, adapter, device, queue);
  }
  panic!("no GPU device on Vulkan or DX12");
}

fn date() -> String {
  // the day on this machine's clock: a log's folder is named by it
  // SAFETY: GetLocalTime fills the struct it is given and keeps nothing
  let t = unsafe {
    let mut t = std::mem::zeroed::<windows_sys::Win32::Foundation::SYSTEMTIME>();
    windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t);
    t
  };
  format!("{}-{:02}-{:02}", t.wYear, t.wMonth, t.wDay)
}

/// Keep the display on while a universe plays in front of a person (Windows turns it off after
/// its idle time otherwise, and then paces presents at some 64 a second), and hold the system's
/// timer at a millisecond meanwhile: Windows' default tick is often 15.6 ms here, and every timed
/// wait in the program and the library would wake on it.
fn keep_display(on: bool) {
  use windows_sys::Win32::{
    Media::{timeBeginPeriod, timeEndPeriod},
    System::Power::{SetThreadExecutionState, ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED},
  };
  static HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
  // SAFETY: plain Win32 calls with flags and a period; each is undone by its pair, and HELD keeps
  // the timer's request and its release paired
  unsafe {
    SetThreadExecutionState(if on { ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED } else { ES_CONTINUOUS });
    if on != HELD.swap(on, Ordering::SeqCst) {
      if on {
        timeBeginPeriod(1);
      } else {
        timeEndPeriod(1);
      }
    }
  }
}

/// Wake the display for a timing run: Windows turns an idle display off and then presents at
/// some 64 frames a second, whatever the program asks. A nudge of the pointer by nothing is input
/// as Windows counts it, and the display is held on from then.
fn wake_display() {
  use windows_sys::Win32::UI::Input::KeyboardAndMouse::{SendInput, INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_MOVE, MOUSEINPUT};
  let nudge = |dx: i32| INPUT { r#type: INPUT_MOUSE, Anonymous: INPUT_0 { mi: MOUSEINPUT { dx, dy: 0, mouseData: 0, dwFlags: MOUSEEVENTF_MOVE, time: 0, dwExtraInfo: 0 } } };
  let inputs = [nudge(1), nudge(-1)];
  // SAFETY: two plain INPUT records of the size given; SendInput reads them and keeps nothing
  unsafe {
    SendInput(inputs.len() as u32, inputs.as_ptr(), std::mem::size_of::<INPUT>() as i32);
  }
  keep_display(true);
}

/// A key of winit's as the keymap reads it: letters by character, punctuation by place.
fn press_of(e: &winit::event::KeyEvent, mods: ModifiersState) -> Option<Press> {
  let m = Mods { ctrl: mods.control_key(), shift: mods.shift_key(), alt: mods.alt_key() };
  let named = |k: &NamedKey| -> Option<Key> {
    Some(match k {
      NamedKey::Space => Key::Space,
      NamedKey::Enter => Key::Enter,
      NamedKey::Escape => Key::Escape,
      NamedKey::Tab => Key::Tab,
      NamedKey::Backspace => Key::Backspace,
      NamedKey::Delete => Key::Delete,
      NamedKey::Insert => Key::Insert,
      NamedKey::Home => Key::Home,
      NamedKey::End => Key::End,
      NamedKey::PageUp => Key::PageUp,
      NamedKey::PageDown => Key::PageDown,
      NamedKey::ArrowLeft => Key::Left,
      NamedKey::ArrowRight => Key::Right,
      NamedKey::ArrowUp => Key::Up,
      NamedKey::ArrowDown => Key::Down,
      NamedKey::F1 => Key::F(1),
      NamedKey::F2 => Key::F(2),
      NamedKey::F3 => Key::F(3),
      NamedKey::F4 => Key::F(4),
      NamedKey::F5 => Key::F(5),
      NamedKey::F6 => Key::F(6),
      NamedKey::F7 => Key::F(7),
      NamedKey::F8 => Key::F(8),
      NamedKey::F9 => Key::F(9),
      NamedKey::F10 => Key::F(10),
      NamedKey::F11 => Key::F(11),
      NamedKey::F12 => Key::F(12),
      _ => return None,
    })
  };
  let by_place = |c: KeyCode| -> Option<char> {
    Some(match c {
      KeyCode::BracketLeft => '[',
      KeyCode::BracketRight => ']',
      KeyCode::Backslash => '\\',
      KeyCode::Quote => '\'',
      KeyCode::Comma => ',',
      KeyCode::Period => '.',
      KeyCode::Equal => '=',
      KeyCode::Minus => '-',
      KeyCode::Semicolon => ';',
      KeyCode::Slash => '/',
      KeyCode::Backquote => '`',
      KeyCode::Digit0 => '0',
      KeyCode::Digit1 => '1',
      KeyCode::Digit2 => '2',
      KeyCode::Digit3 => '3',
      KeyCode::Digit4 => '4',
      KeyCode::Digit5 => '5',
      KeyCode::Digit6 => '6',
      KeyCode::Digit7 => '7',
      KeyCode::Digit8 => '8',
      KeyCode::Digit9 => '9',
      _ => return None,
    })
  };
  let key = match (&e.logical_key, e.physical_key) {
    (WKey::Named(n), _) => named(n)?,
    (_, PhysicalKey::Code(c)) if by_place(c).is_some() => Key::Char(by_place(c)?),
    (WKey::Character(s), _) => {
      let c = s.chars().next()?;
      if c.is_alphabetic() {
        Key::Char(c.to_lowercase().next()?)
      } else {
        Key::Char(c)
      }
    }
    _ => return None,
  };
  Some(Press { key, mods: m, repeat: e.repeat })
}

impl Platform {
  fn shared(&self) -> &Arc<Shared> {
    self.shared.as_ref().expect("the window is open")
  }

  /// Apply a command to the app; the frame's thread draws what it changed.
  fn apply(&mut self, c: Command) {
    let sh = self.shared().clone();
    {
      let mut a = sh.app.lock().expect("lock poisoned");
      a.apply(c);
    }
    sh.kick();
  }

  /// What the app asked of the platform.
  fn requests(&mut self, el: &ActiveEventLoop) {
    let sh = self.shared().clone();
    let reqs: Vec<Request> = std::mem::take(&mut sh.app.lock().expect("lock poisoned").requests);
    let Some(w) = self.window.clone() else { return };
    for r in reqs {
      match r {
        Request::FileDialog(folder) => {
          let proxy = self.proxy.clone();
          let w2 = w.clone();
          std::thread::spawn(move || {
            let mut d = rfd::FileDialog::new().add_filter("Patterns and rules", &["rle", "mc", "gz", "rule", "table", "tree"]).set_parent(&*w2);
            if let Some(f) = folder {
              d = d.set_directory(f);
            }
            let _ = proxy.send_event(Wake::Dialog(d.pick_file()));
          });
        }
        Request::Fullscreen(on) => w.set_fullscreen(on.then_some(winit::window::Fullscreen::Borderless(None))),
        Request::Minimize => w.set_minimized(true),
        Request::MaximizeToggle => w.set_maximized(!w.is_maximized()),
        Request::DragWindow => {
          let _ = w.drag_window();
        }
        Request::Quit => self.quit(el),
      }
    }
  }

  /// Leave: no window is left behind by a stride in flight; the settings are written and the
  /// compiled kernels kept for the next start.
  fn quit(&mut self, el: &ActiveEventLoop) {
    let sh = self.shared().clone();
    if let Some(w) = &self.window {
      w.set_visible(false);
    }
    sh.quit.store(true, Ordering::SeqCst);
    sh.kick();
    if let Some(t) = self.frame_thread.take() {
      let _ = t.join();
    }
    for (_, mut u) in self.undocked.drain() {
      u.quit.store(true, Ordering::SeqCst);
      if let Some(t) = u.thread.take() {
        let _ = t.join();
      }
    }
    if let Some(g) = sh.gpu.lock().expect("lock poisoned").as_ref() {
      let _ = g.save_kernels();
    }
    let mut s = sh.app.lock().expect("lock poisoned").settings.clone();
    if let Some(w) = &self.window {
      let p = w.outer_position().unwrap_or_default();
      let sz = w.inner_size();
      s.window = Some((p.x, p.y, sz.width, sz.height, w.is_maximized()));
    }
    if self.args.measure.is_none() {
      let _ = files::write(&files::settings_path(), s.to_json().as_bytes());
    }
    keep_display(false);
    el.exit();
  }

  /// egui builds when input came, the scene changed, or egui asked to by now.
  fn maybe_build(&mut self) {
    let Some(sh) = self.shared.clone() else { return };
    if sh.egui_busy.load(Ordering::Acquire) {
      return;
    }
    let due = self.next_build.is_some_and(|t| Instant::now() >= t);
    let scene_dirty = sh.app.lock().expect("lock poisoned").chrome_dirty;
    if !(self.dirty || due || scene_dirty) {
      return;
    }
    let (Some(w), Some(state)) = (self.window.clone(), self.state.as_mut()) else { return };
    let mut raw = state.take_egui_input(&w);
    raw.time = Some(sh.now());
    let scene = {
      let mut a = sh.app.lock().expect("lock poisoned");
      a.chrome_dirty = false;
      Box::new(a.scene())
    };
    self.dirty = false;
    self.next_build = None;
    sh.egui_busy.store(true, Ordering::Release);
    let reset = std::mem::take(&mut self.reset);
    if let Some(j) = &self.jobs {
      let _ = j.send(Job { target: Target::Main, raw, scene: scene.clone(), reset });
    }
    // the undocked panels' windows, from the same scene
    for (id, u) in self.undocked.iter_mut() {
      if u.busy.load(Ordering::Acquire) {
        continue;
      }
      let mut raw = u.state.take_egui_input(&u.window);
      raw.time = Some(sh.now());
      u.dirty = false;
      u.busy.store(true, Ordering::Release);
      if let Some(j) = &self.jobs {
        let _ = j.send(Job { target: Target::Panel { id: *id, ctx: u.ctx.clone(), meshes: u.meshes.clone(), busy: u.busy.clone() }, raw, scene: scene.clone(), reset });
      }
    }
  }

  /// A window for every undocked panel, and none for a panel docked again.
  fn sync_undocked(&mut self, el: &ActiveEventLoop) {
    let Some(sh) = self.shared.clone() else { return };
    let board = sh.app.lock().expect("lock poisoned").settings.board.clone();
    let want: Vec<PanelId> = board.panels.iter().filter(|p| p.shown == Shown::Undocked).map(|p| p.id).collect();
    let gone: Vec<PanelId> = self.undocked.keys().copied().filter(|id| !want.contains(id)).collect();
    for id in gone {
      if let Some(mut u) = self.undocked.remove(&id) {
        u.quit.store(true, Ordering::SeqCst);
        if let Some(t) = u.thread.take() {
          let _ = t.join();
        }
      }
    }
    for id in want {
      if self.undocked.contains_key(&id) {
        continue;
      }
      let Some(dev) = sh.device.lock().expect("lock poisoned").clone() else { return };
      let place = board.panel(id).place;
      let attrs = Window::default_attributes().with_title(format!("GHL: {}", id.name())).with_inner_size(LogicalSize::new(place.w.max(320.0) as f64, place.h.max(200.0) as f64));
      let window = match el.create_window(attrs) {
        Ok(w) => w,
        Err(e) => {
          eprintln!("ghl-ui: no window for the {}: {e}", id.name());
          continue;
        }
      };
      let window = Arc::new(window);
      // the surface is made here: the window's handle is the event loop's thread's
      let surface = match dev.instance.create_surface(window.clone()) {
        Ok(s) => s,
        Err(e) => {
          eprintln!("ghl-ui: no surface for the {}'s window: {e}", id.name());
          continue;
        }
      };
      let ctx = egui::Context::default();
      let state = egui_winit::State::new(ctx.clone(), egui::ViewportId::ROOT, &window, Some(window.scale_factor() as f32), None, None);
      let meshes = Arc::new(Mutex::new(None));
      let quit = Arc::new(AtomicBool::new(false));
      let resized = Arc::new(Mutex::new(None));
      let thread = {
        let (sh, w, m, q, r) = (sh.clone(), window.clone(), meshes.clone(), quit.clone(), resized.clone());
        std::thread::Builder::new().name(format!("frames of the {}", id.name())).spawn(move || panel_thread(sh, dev, surface, w, m, q, r)).ok()
      };
      self.undocked.insert(id, Undocked { window, ctx, state, meshes, busy: Arc::new(AtomicBool::new(false)), quit, resized, thread, dirty: true });
      self.dirty = true;
    }
  }

  /// A resize from the window's edge, where the window has no frame of Windows' own.
  fn edge(&self, w: &Window) -> Option<ResizeDirection> {
    let p = self.cursor?;
    if w.is_maximized() || w.fullscreen().is_some() {
      return None;
    }
    let s = w.inner_size();
    const E: f64 = 6.0;
    let (l, r, t, b) = (p.x < E, p.x > s.width as f64 - E, p.y < E, p.y > s.height as f64 - E);
    Some(match (l, r, t, b) {
      (true, _, true, _) => ResizeDirection::NorthWest,
      (_, true, true, _) => ResizeDirection::NorthEast,
      (true, _, _, true) => ResizeDirection::SouthWest,
      (_, true, _, true) => ResizeDirection::SouthEast,
      (true, ..) => ResizeDirection::West,
      (_, true, ..) => ResizeDirection::East,
      (_, _, true, _) => ResizeDirection::North,
      (_, _, _, true) => ResizeDirection::South,
      _ => return None,
    })
  }
}

/// egui's thread: a job in, a build out, for the main window or an undocked panel's.
fn egui_thread(ctx: egui::Context, rx: mpsc::Receiver<Job>, sh: Arc<Shared>, proxy: EventLoopProxy<Wake>, mono: Option<Vec<u8>>) {
  let mut chromes: HashMap<Option<PanelId>, Chrome> = HashMap::new();
  for job in rx {
    if job.reset {
      chromes.clear();
    }
    let (key, c) = match &job.target {
      Target::Main => (None, ctx.clone()),
      Target::Panel { id, ctx, .. } => (Some(*id), ctx.clone()),
    };
    let chrome = chromes.entry(key).or_insert_with(|| Chrome::new(mono.clone()));
    let mut outcome = None;
    let full = c.run_ui(job.raw, |ui| {
      outcome = Some(match key {
        None => chrome.ui(ui, &job.scene),
        Some(id) => chrome.panel_window(ui, &job.scene, id),
      });
    });
    let out = outcome.unwrap_or_default();
    let prims = c.tessellate(full.shapes, full.pixels_per_point);
    let repaint = full.viewport_output.get(&egui::ViewportId::ROOT).map_or(Duration::MAX, |o| o.repaint_delay);
    let (slot, busy) = match &job.target {
      Target::Main => (None, None),
      Target::Panel { meshes, busy, .. } => (Some(meshes.clone()), Some(busy.clone())),
    };
    {
      let mut g = match &slot {
        None => sh.meshes.lock().expect("lock poisoned"),
        Some(m) => m.lock().expect("lock poisoned"),
      };
      let mut textures = full.textures_delta;
      // a build the frame's thread has not taken: its textures go on with this one
      if let Some(mut old) = g.take() {
        let mut t = std::mem::take(&mut old.textures);
        t.append(textures);
        textures = t;
      }
      *g = Some(Meshes { prims, textures, ppp: full.pixels_per_point, slots: out.slots, faces: out.faces });
    }
    match busy {
      None => sh.egui_busy.store(false, Ordering::Release),
      Some(b) => b.store(false, Ordering::Release),
    }
    sh.kick();
    let controls = if key.is_none() { out.controls } else { Vec::new() };
    let _ = proxy.send_event(Wake::Built(Box::new(Built { target: key, platform: full.platform_output, intents: out.intents, controls, repaint })));
  }
}

/// The surface and what draws on it.
struct Gpu {
  surface: wgpu::Surface<'static>,
  device: wgpu::Device,
  queue: wgpu::Queue,
  config: wgpu::SurfaceConfiguration,
  renderer: egui_wgpu::Renderer,
  prims: Vec<egui::ClippedPrimitive>,
  ppp: f32,
  to_free: Vec<egui::TextureId>,
}

impl Gpu {
  fn new(surface: wgpu::Surface<'static>, adapter: &wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue, size: PhysicalSize<u32>) -> Gpu {
    let caps = surface.get_capabilities(adapter);
    let format = caps.formats.iter().copied().find(|f| matches!(f, wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb)).unwrap_or(caps.formats[0]);
    let config = wgpu::SurfaceConfiguration {
      usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
      format,
      color_space: wgpu::SurfaceColorSpace::Srgb,
      width: size.width.max(1),
      height: size.height.max(1),
      present_mode: wgpu::PresentMode::Fifo,
      desired_maximum_frame_latency: 1,
      alpha_mode: wgpu::CompositeAlphaMode::Opaque,
      view_formats: vec![],
    };
    surface.configure(&device, &config);
    let mut renderer = egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions { dithering: true, ..Default::default() });
    renderer.callback_resources.insert(Resources::new(&device, format, 1.0));
    Gpu { surface, device, queue, config, renderer, prims: Vec::new(), ppp: 1.0, to_free: Vec::new() }
  }

  fn resize(&mut self, size: PhysicalSize<u32>) {
    self.config.width = size.width.max(1);
    self.config.height = size.height.max(1);
    self.surface.configure(&self.device, &self.config);
  }

  /// egui's new build: its textures, its meshes uploaded once.
  fn take(&mut self, m: Meshes, enc: &mut wgpu::CommandEncoder) -> Vec<wgpu::CommandBuffer> {
    let mut m = m;
    let (prims, mut textures, ppp, slots, faces) =
      (std::mem::take(&mut m.prims), std::mem::take(&mut m.textures), m.ppp, std::mem::take(&mut m.slots), std::mem::take(&mut m.faces));
    for (id, deltas) in &textures.set {
      for d in deltas {
        // a part of a texture this renderer never had (a device made anew): the whole comes
        if d.pos.is_some() && self.renderer.texture(id).is_none() {
          continue;
        }
        self.renderer.update_texture(&self.device, &self.queue, *id, d);
      }
    }
    let atlas_new = textures.set.iter().any(|(id, _)| *id == egui::TextureId::default());
    let sd = egui_wgpu::ScreenDescriptor { size_in_pixels: [self.config.width, self.config.height], pixels_per_point: ppp };
    let cmds = self.renderer.update_buffers(&self.device, &self.queue, enc, &prims, &sd);
    let mut res = self.renderer.callback_resources.remove::<Resources>().expect("the program's resources");
    if atlas_new || res.faces.is_empty() {
      res.bind_atlas(&self.device, &self.renderer);
    }
    res.slots = slots;
    res.faces = faces;
    self.renderer.callback_resources.insert(res);
    self.prims = prims;
    self.ppp = ppp;
    self.to_free.extend(std::mem::take(&mut textures.free));
    // applied: the delta is told so before it goes
    textures.clear();
    cmds
  }
}

/// The frame's thread.
fn frame_thread(sh: Arc<Shared>, mut gpu: Gpu, window: Arc<Window>, proxy: EventLoopProxy<Wake>, measure: Option<f64>, lose_after: Option<f64>) {
  let mut shown_seq = u64::MAX;
  let mut lose_after = lose_after;
  let mut failures = 0u32;
  let mut palette: (String, Arc<Vec<[u8; 4]>>) = (String::new(), Arc::new(Vec::new()));
  let mut playing = false;
  let mut measure_from: Option<Instant> = None;
  loop {
    if sh.quit.load(Ordering::SeqCst) {
      if let Some(mut m) = sh.meshes.lock().expect("lock poisoned").take() {
        m.textures.clear();
      }
      return;
    }
    if let Some((size, _)) = sh.resized.lock().expect("lock poisoned").take() {
      gpu.resize(size);
      shown_seq = u64::MAX;
    }
    // a driver reset, as the test of `frame.lost` makes one
    if lose_after.is_some_and(|t| sh.now() >= t) {
      lose_after = None;
      sh.epoch.fetch_add(1, Ordering::SeqCst);
      gpu.device.destroy();
      *sh.lost.lock().expect("lock poisoned") = Some("the device was destroyed, as a driver reset leaves it".into());
    }
    // the device was lost: a new one, its surface and renderer, and the engines told
    let lost = sh.lost.lock().expect("lock poisoned").take();
    if let Some(why) = lost {
      let t = Instant::now();
      let size = window.inner_size();
      if let Some(mut m) = sh.meshes.lock().expect("lock poisoned").take() {
        m.textures.clear();
      }
      let Some(old) = sh.device.lock().expect("lock poisoned").clone() else { return };
      let Some((device, queue)) = request(&old.adapter) else {
        eprintln!("ghl-ui: no new device after the loss ({why})");
        std::thread::sleep(Duration::from_millis(500));
        *sh.lost.lock().expect("lock poisoned") = Some(why);
        continue;
      };
      watch_loss(&sh, &device);
      *sh.gpu.lock().expect("lock poisoned") = Some(GpuContext::from_device(device.clone(), queue.clone(), old.adapter.get_info()));
      *sh.device.lock().expect("lock poisoned") = Some(Device { instance: old.instance, adapter: old.adapter.clone(), device: device.clone(), queue: queue.clone() });
      let surface = gpu.surface;
      gpu = Gpu::new(surface, &old.adapter, device, queue, size);
      shown_seq = u64::MAX;
      {
        // the engines and the frames onto the new device, before a frame is drawn from it
        let mut a = sh.app.lock().expect("lock poisoned");
        a.apply(Command::DeviceLost(why.clone()));
        a.session.settle();
        if let Some(m) = &a.message {
          eprintln!("ghl-ui: {}", m.text());
        }
      }
      let _ = proxy.send_event(Wake::Lost(format!("{why}; drawing again after {:.0} ms", t.elapsed().as_secs_f64() * 1e3)));
    }
    let t_work = Instant::now();
    let have_meshes = sh.meshes.lock().expect("lock poisoned").is_some();
    // what this frame draws, taken from the app under its lock
    let (live, wants, dirty, running) = {
      let mut a = sh.app.lock().expect("lock poisoned");
      a.tick(sh.now());
      let wants = a.wants_frame(shown_seq) || have_meshes;
      let (frame, st) = a.frame();
      let name = a.doc.rule.name().to_string();
      if name != palette.0 {
        palette = (name, Arc::new(app::palette_of(&a.doc.rule)));
      }
      let (w, h) = (gpu.config.width as f64, gpu.config.height as f64);
      let live = Live { frame: frame.clone(), placed: a.view.placed(w, h), palette: palette.1.clone(), dynamic: a.dynamic(&frame, &st) };
      (live, wants, a.chrome_dirty, st.running)
    };
    if dirty {
      let _ = proxy.send_event(Wake::Scene);
    }
    if running != playing {
      playing = running;
      keep_display(playing);
    }
    if !wants {
      // nothing to draw: sleep until something changes
      let g = sh.wake_lock.lock().expect("lock poisoned");
      let (mut g, _) = sh.wake.wait_timeout_while(g, Duration::from_millis(20), |k| !*k).expect("lock poisoned");
      *g = false;
      continue;
    }
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    let mut cmds = Vec::new();
    if let Some(m) = sh.meshes.lock().expect("lock poisoned").take() {
      cmds.extend(gpu.take(m, &mut enc));
    }
    {
      let mut res = gpu.renderer.callback_resources.remove::<Resources>().expect("the program's resources");
      res.upload(&gpu.device, &gpu.queue, &live, [gpu.config.width, gpu.config.height], gpu.ppp);
      gpu.renderer.callback_resources.insert(res);
    }
    let work_before = t_work.elapsed();
    let t_wait = Instant::now();
    let frame = match gpu.surface.get_current_texture() {
      wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
      wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
        let size = PhysicalSize::new(gpu.config.width, gpu.config.height);
        gpu.resize(size);
        continue;
      }
      other => {
        // a surface that keeps failing is a device that is gone
        failures += 1;
        if failures >= 3 {
          failures = 0;
          let mut l = sh.lost.lock().expect("lock poisoned");
          if l.is_none() {
            *l = Some(format!("the surface failed: {other:?}"));
          }
        }
        std::thread::sleep(Duration::from_millis(5));
        continue;
      }
    };
    failures = 0;
    let waited = t_wait.elapsed();
    let t_draw = Instant::now();
    let view = frame.texture.create_view(&Default::default());
    {
      let mut pass = enc
        .begin_render_pass(&wgpu::RenderPassDescriptor {
          label: Some("the window"),
          color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
          })],
          ..Default::default()
        })
        .forget_lifetime();
      let sd = egui_wgpu::ScreenDescriptor { size_in_pixels: [gpu.config.width, gpu.config.height], pixels_per_point: gpu.ppp };
      gpu.renderer.render(&mut pass, &gpu.prims, &sd);
    }
    cmds.push(enc.finish());
    gpu.queue.submit(cmds);
    let work = work_before + t_draw.elapsed();
    gpu.queue.present(frame);
    let _ = waited;
    for id in gpu.to_free.drain(..) {
      gpu.renderer.free_texture(&id);
    }
    shown_seq = live.frame.seq;
    sh.frames.fetch_add(1, Ordering::Relaxed);
    if let Some(secs) = measure {
      let t0 = *measure_from.get_or_insert_with(Instant::now);
      // two seconds of warm-up, then every present kept
      let el = t0.elapsed().as_secs_f64();
      if el > 2.0 {
        sh.presents.lock().expect("lock poisoned").push(Instant::now());
        sh.work.lock().expect("lock poisoned").push(work.as_secs_f64() * 1e3);
      }
      if el > secs + 2.0 {
        let _ = proxy.send_event(Wake::Done);
        measure_from = Some(Instant::now() + Duration::from_secs(3600));
      }
    }
  }
}

/// Tell the threads when `device` is lost, unless the program is leaving.
fn watch_loss(sh: &Arc<Shared>, device: &wgpu::Device) {
  let sh2 = Arc::downgrade(sh);
  let epoch = sh.epoch.fetch_add(1, Ordering::SeqCst) + 1;
  device.set_device_lost_callback(move |reason, msg| {
    let Some(sh) = sh2.upgrade() else { return };
    if sh.quit.load(Ordering::SeqCst) || sh.epoch.load(Ordering::SeqCst) != epoch {
      return;
    }
    if let Some(c) = sh.gpu.lock().expect("lock poisoned").as_ref() {
      c.set_lost();
    }
    *sh.lost.lock().expect("lock poisoned") = Some(format!("{reason:?}: {msg}"));
    sh.kick();
  });
}

/// The frame's thread of an undocked panel's window: its own surface on the shared device, at its
/// own display's rate, the panel's numbers written as in the main window.
fn panel_thread(
  sh: Arc<Shared>,
  dev: Device,
  surface: wgpu::Surface<'static>,
  window: Arc<Window>,
  meshes: Arc<Mutex<Option<Meshes>>>,
  quit: Arc<AtomicBool>,
  resized: Arc<Mutex<Option<PhysicalSize<u32>>>>,
) {
  let mut gpu = Gpu::new(surface, &dev.adapter, dev.device, dev.queue, window.inner_size());
  let palette: Arc<Vec<[u8; 4]>> = Arc::new(Vec::new());
  loop {
    if quit.load(Ordering::SeqCst) || sh.quit.load(Ordering::SeqCst) {
      if let Some(mut m) = meshes.lock().expect("lock poisoned").take() {
        m.textures.clear();
      }
      return;
    }
    if let Some(size) = resized.lock().expect("lock poisoned").take() {
      gpu.resize(size);
    }
    let live = {
      let a = sh.app.lock().expect("lock poisoned");
      let (frame, st) = a.frame();
      Live { frame: frame.clone(), placed: a.view.placed(1.0, 1.0), palette: palette.clone(), dynamic: a.dynamic(&frame, &st) }
    };
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    let mut cmds = Vec::new();
    if let Some(m) = meshes.lock().expect("lock poisoned").take() {
      cmds.extend(gpu.take(m, &mut enc));
    }
    if gpu.prims.is_empty() {
      std::thread::sleep(Duration::from_millis(5));
      continue;
    }
    {
      let mut res = gpu.renderer.callback_resources.remove::<Resources>().expect("the program's resources");
      res.upload(&gpu.device, &gpu.queue, &live, [gpu.config.width, gpu.config.height], gpu.ppp);
      gpu.renderer.callback_resources.insert(res);
    }
    let frame = match gpu.surface.get_current_texture() {
      wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
      _ => {
        let size = window.inner_size();
        gpu.resize(size);
        std::thread::sleep(Duration::from_millis(5));
        continue;
      }
    };
    let view = frame.texture.create_view(&Default::default());
    {
      let mut pass = enc
        .begin_render_pass(&wgpu::RenderPassDescriptor {
          label: Some("an undocked panel"),
          color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
          })],
          ..Default::default()
        })
        .forget_lifetime();
      let sd = egui_wgpu::ScreenDescriptor { size_in_pixels: [gpu.config.width, gpu.config.height], pixels_per_point: gpu.ppp };
      gpu.renderer.render(&mut pass, &gpu.prims, &sd);
    }
    cmds.push(enc.finish());
    gpu.queue.submit(cmds);
    gpu.queue.present(frame);
    sh.panel_frames.fetch_add(1, Ordering::Relaxed);
    for id in gpu.to_free.drain(..) {
      gpu.renderer.free_texture(&id);
    }
  }
}

impl ApplicationHandler<Wake> for Platform {
  fn resumed(&mut self, el: &ActiveEventLoop) {
    if self.window.is_some() {
      return;
    }
    let settings = self.settings.take().unwrap_or_default();
    let mut attrs = Window::default_attributes().with_title("GHL").with_decorations(false).with_min_inner_size(LogicalSize::new(640.0, 360.0)).with_visible(false);
    match (self.args.size, settings.window) {
      (Some((w, h)), _) => attrs = attrs.with_inner_size(PhysicalSize::new(w, h)),
      (None, Some((x, y, w, h, max))) => attrs = attrs.with_position(winit::dpi::PhysicalPosition::new(x, y)).with_inner_size(PhysicalSize::new(w, h)).with_maximized(max),
      (None, None) => attrs = attrs.with_maximized(true),
    }
    if self.args.fullscreen {
      attrs = attrs.with_fullscreen(Some(winit::window::Fullscreen::Borderless(None)));
    }
    let window = Arc::new(el.create_window(attrs).expect("a window"));
    let (instance, surface, adapter, device, queue) = device(window.clone());
    let info = adapter.get_info();
    let size = window.inner_size();
    let scale = window.scale_factor() as f32;
    let interval = window.current_monitor().and_then(|m| m.refresh_rate_millihertz()).map_or(Duration::from_millis(2), |mhz| Duration::from_secs_f64(1000.0 / mhz as f64));

    if self.args.measure.is_some() {
      wake_display();
      eprintln!("ghl-ui: {} on {:?}, {}x{} px at {scale}, a frame every {:.3} ms", info.name, info.backend, size.width, size.height, interval.as_secs_f64() * 1e3);
    }
    // the engines share the window's device: frames of the GPU's state are copies made on it
    let ctx = GpuContext::from_device(device.clone(), queue.clone(), info);
    let gpu_slot: Arc<Mutex<Option<GpuContext>>> = Arc::new(Mutex::new(Some(ctx)));
    let hook_slot = gpu_slot.clone();
    let hooks = Hooks {
      session: Some(Arc::new(move |s: &ghl::live::Session| {
        if let Some(c) = hook_slot.lock().expect("lock poisoned").clone() {
          s.set_frame_device(Some(c.clone()));
          s.attach_gpu(Some(c));
        }
      })),
    };
    let started = Instant::now();
    let pts = vec2(size.width as f32 / scale, size.height as f32 / scale);
    let app = App::new(AppConfig {
      open: self.args.open.clone(),
      settings,
      size: pts,
      scale,
      frame_interval: interval,
      hooks,
      now: 0.0,
      seed: started.elapsed().as_nanos() as u64 ^ 0x5EED,
      engines: ghl::Config::default(),
    });
    let shared = Arc::new(Shared {
      app: Mutex::new(app),
      meshes: Mutex::new(None),
      wake: Condvar::new(),
      wake_lock: Mutex::new(false),
      resized: Mutex::new(None),
      quit: AtomicBool::new(false),
      presents: Mutex::new(Vec::new()),
      work: Mutex::new(Vec::new()),
      egui_busy: AtomicBool::new(false),
      gpu: gpu_slot,
      device: Mutex::new(Some(Device { instance, adapter: adapter.clone(), device: device.clone(), queue: queue.clone() })),
      lost: Mutex::new(None),
      epoch: AtomicU64::new(0),
      panel_frames: AtomicU64::new(0),
      started,
      frames: AtomicU64::new(0),
    });
    watch_loss(&shared, &device);
    if self.args.measure.is_some() {
      let mut a = shared.app.lock().expect("lock poisoned");
      if let Some(side) = self.args.soup {
        a.apply(Command::value("file.soup", &format!("{side} B3/S23 1")));
      }
      if self.args.one {
        a.apply(Command::act("view.one"));
      }
      match self.args.stride {
        Some(k) => a.apply(Command::value("run.stride", &format!("2^{k}"))),
        None => a.apply(Command::act("run.max")),
      }
      a.apply(Command::act("run.play"));
    }
    if self.args.undock {
      let mut a = shared.app.lock().expect("lock poisoned");
      if a.settings.board.panel(PanelId::Drawer).shown != Shown::Undocked {
        a.apply(Command::Panel(PanelCmd::Button(PanelId::Drawer, "undock")));
      }
    }

    let ctx = egui::Context::default();
    let state = egui_winit::State::new(ctx.clone(), egui::ViewportId::ROOT, &window, Some(scale), None, Some(device.limits().max_texture_dimension_2d as usize));
    let (tx, rx) = mpsc::channel::<Job>();
    let mono = files::windows_font("CascadiaMono.ttf");
    {
      let (c, sh, p) = (ctx.clone(), shared.clone(), self.proxy.clone());
      std::thread::Builder::new().name("egui".into()).spawn(move || egui_thread(c, rx, sh, p, mono)).expect("egui's thread");
    }
    let gpu = Gpu::new(surface, &adapter, device, queue, size);
    {
      let (sh, w, p, m, l) = (shared.clone(), window.clone(), self.proxy.clone(), self.args.measure, self.args.lose_after);
      self.frame_thread = Some(std::thread::Builder::new().name("frames".into()).spawn(move || frame_thread(sh, gpu, w, p, m, l)).expect("the frame's thread"));
    }
    window.set_visible(true);
    self.window = Some(window);
    self.shared = Some(shared);
    self.egui = Some(ctx);
    self.state = Some(state);
    self.jobs = Some(tx);
    self.maybe_build();
  }

  fn user_event(&mut self, el: &ActiveEventLoop, e: Wake) {
    match e {
      Wake::Built(b) => {
        let Built { target, platform, intents, controls, repaint } = *b;
        match target {
          None => {
            if let (Some(w), Some(s)) = (self.window.clone(), self.state.as_mut()) {
              s.handle_platform_output(&w, platform);
            }
          }
          Some(id) => {
            if let Some(u) = self.undocked.get_mut(&id) {
              let w = u.window.clone();
              u.state.handle_platform_output(&w, platform);
            }
          }
        }
        let sh = self.shared().clone();
        {
          let mut a = sh.app.lock().expect("lock poisoned");
          if target.is_none() {
            a.controls = controls;
          }
          for c in intents {
            a.apply(c);
          }
        }
        sh.kick();
        if target.is_none() {
          self.next_build = (repaint < Duration::from_secs(3600)).then(|| Instant::now() + repaint);
        }
      }
      Wake::Scene => {}
      Wake::Dialog(p) => self.apply(Command::Dialog(p)),
      Wake::Lost(why) => {
        // the undocked panels' windows drew on the lost device: they come back to the board
        let ids: Vec<PanelId> = self.undocked.keys().copied().collect();
        for id in ids {
          self.apply(Command::Panel(PanelCmd::Button(id, "undock")));
        }
        self.reset = true;
        self.dirty = true;
        eprintln!("ghl-ui: the device was lost: {why}");
        self.sync_undocked(el);
      }
      Wake::Done => {
        self.report();
        self.quit(el);
        return;
      }
    }
    self.requests(el);
    self.maybe_build();
  }

  fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
    let Some(w) = self.window.clone() else { return };
    if id != w.id() {
      self.panel_window_event(el, id, event);
      return;
    }
    // egui sees the pointer and the window; the keys go to their commands here (Esc as well to
    // egui, which closes its menus)
    let to_egui = match &event {
      WindowEvent::KeyboardInput { event: k, .. } => matches!(k.logical_key, WKey::Named(NamedKey::Escape)),
      WindowEvent::RedrawRequested => false,
      _ => true,
    };
    if to_egui {
      if let Some(s) = self.state.as_mut() {
        if s.on_window_event(&w, &event).repaint {
          self.dirty = true;
        }
      }
    }
    match event {
      WindowEvent::CloseRequested => self.quit(el),
      WindowEvent::Resized(size) => {
        let scale = w.scale_factor() as f32;
        *self.shared().resized.lock().expect("lock poisoned") = Some((size, scale));
        self.apply(Command::Resize(vec2(size.width as f32 / scale, size.height as f32 / scale), scale));
        self.dirty = true;
      }
      WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
        let size = w.inner_size();
        let scale = scale_factor as f32;
        self.apply(Command::Resize(vec2(size.width as f32 / scale, size.height as f32 / scale), scale));
      }
      WindowEvent::ModifiersChanged(m) => {
        let alt = m.state().alt_key();
        if alt != self.mods.alt_key() {
          self.apply(Command::Alt(alt));
        }
        self.mods = m.state();
      }
      WindowEvent::KeyboardInput { event: k, .. } => {
        if k.state == ElementState::Pressed {
          if let Some(p) = press_of(&k, self.mods) {
            self.apply(Command::Key(p));
          }
          if let Some(t) = &k.text {
            if !self.mods.control_key() && !self.mods.alt_key() && t.chars().all(|c| !c.is_control()) {
              self.apply(Command::Text(t.to_string()));
            }
          }
        } else if let Some(p) = press_of(&k, self.mods) {
          self.apply(Command::KeyUp(p.key));
        }
        self.dirty = true;
      }
      WindowEvent::DroppedFile(p) => self.apply(Command::Drop(p)),
      WindowEvent::Occluded(o) if self.args.measure.is_some() => eprintln!("ghl-ui: the window is {}", if o { "covered" } else { "uncovered" }),
      WindowEvent::Focused(f) if self.args.measure.is_some() => eprintln!("ghl-ui: the window {} the focus", if f { "has" } else { "lost" }),
      WindowEvent::CursorMoved { position, .. } => {
        self.cursor = Some(position);
        w.set_cursor(match self.edge(&w) {
          Some(ResizeDirection::East | ResizeDirection::West) => CursorIcon::EwResize,
          Some(ResizeDirection::North | ResizeDirection::South) => CursorIcon::NsResize,
          Some(ResizeDirection::NorthWest | ResizeDirection::SouthEast) => CursorIcon::NwseResize,
          Some(_) => CursorIcon::NeswResize,
          None => CursorIcon::Default,
        });
      }
      WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
        if let Some(d) = self.edge(&w) {
          let _ = w.drag_resize_window(d);
        }
      }
      WindowEvent::Moved(_) => {
        if let Some(mhz) = w.current_monitor().and_then(|m| m.refresh_rate_millihertz()) {
          self.apply(Command::Interval(Duration::from_secs_f64(1000.0 / mhz as f64)));
        }
      }
      _ => {}
    }
    self.requests(el);
    self.maybe_build();
  }

  fn about_to_wait(&mut self, el: &ActiveEventLoop) {
    if self.shared.is_none() {
      return;
    }
    self.sync_undocked(el);
    self.requests(el);
    self.maybe_build();
    match self.next_build {
      Some(t) => el.set_control_flow(ControlFlow::WaitUntil(t.max(Instant::now() + Duration::from_millis(1)))),
      None => el.set_control_flow(ControlFlow::WaitUntil(Instant::now() + Duration::from_millis(50))),
    }
  }
}

impl Platform {
  /// An event of an undocked panel's window: egui's, a resize, the keys as in the main window,
  /// and closing it docks the panel again.
  fn panel_window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
    let Some((&panel, u)) = self.undocked.iter_mut().find(|(_, u)| u.window.id() == id) else { return };
    let w = u.window.clone();
    if !matches!(event, WindowEvent::KeyboardInput { .. } | WindowEvent::RedrawRequested) && u.state.on_window_event(&w, &event).repaint {
      u.dirty = true;
      self.dirty = true;
    }
    match event {
      WindowEvent::CloseRequested => {
        self.apply(Command::Panel(PanelCmd::Button(panel, "undock")));
        self.sync_undocked(el);
      }
      WindowEvent::Resized(size) => {
        *u.resized.lock().expect("lock poisoned") = Some(size);
        self.dirty = true;
      }
      WindowEvent::KeyboardInput { event: k, .. } if k.state == ElementState::Pressed => {
        if let Some(p) = press_of(&k, self.mods) {
          self.apply(Command::Key(p));
        }
      }
      WindowEvent::ModifiersChanged(m) => self.mods = m.state(),
      _ => {}
    }
    self.requests(el);
    self.maybe_build();
  }

  /// The timing run's summary: frames a second, the time between frames, the late ones.
  fn report(&self) {
    let sh = self.shared();
    let p = sh.presents.lock().expect("lock poisoned").clone();
    if p.len() < 2 {
      return;
    }
    let mut d: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3).collect();
    let secs = (p[p.len() - 1] - p[0]).as_secs_f64();
    let fps = (p.len() - 1) as f64 / secs;
    let over = d.iter().filter(|&&x| x > 3.0).count() as f64 / d.len() as f64 * 100.0;
    d.sort_by(f64::total_cmp);
    let at = |q: f64| d[((d.len() - 1) as f64 * q).round() as usize];
    let (a, st) = {
      let a = sh.app.lock().expect("lock poisoned");
      let st = a.session.status();
      (format!("{} ({}x{} px, {})", a.doc.name, a.viewport_px().0, a.viewport_px().1, a.view.scale.describe()), st)
    };
    let mut work = sh.work.lock().expect("lock poisoned").clone();
    work.sort_by(f64::total_cmp);
    let wk = |q: f64| work.get(((work.len().max(1) - 1) as f64 * q).round() as usize).copied().unwrap_or(0.0);
    let line = format!(
      "{a}\tframes {}\tfps {fps:.1}\tmedian {:.3} ms\tp99 {:.3} ms\tworst {:.3} ms\tover 3 ms {over:.2} %\tgenerations/s {:.3e}\tholder {}\tframe thread's work median {:.3} ms, p99 {:.3} ms\n",
      d.len(),
      at(0.5),
      at(0.99),
      d[d.len() - 1],
      st.rate,
      st.holder.name(),
      wk(0.5),
      wk(0.99)
    );
    let line = if self.args.undock { format!("{}\tundocked window's frames {}\n", line.trim_end(), sh.panel_frames.load(Ordering::Relaxed)) } else { line };
    print!("{line}");
    let path = self.args.log.clone().unwrap_or_else(|| files::repo().join("research").join("logs").join(date()).join("ui").join("measure.tsv"));
    if let Err(e) = files::append(&path, line.as_bytes()) {
      eprintln!("ghl-ui: the log {}: {e}", path.display());
    }
  }
}
