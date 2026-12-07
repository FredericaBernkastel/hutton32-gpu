//! The state of the interface, the commands, and what each command does (ui/spec.html, How it is
//! built and held: the chain a gesture travels). A command is one value of one type; the
//! scenario tests enter here, apply commands to an [`App`] with a session and no window, and read
//! the outcome in the universe and in the state.
//!
//! This module names no window, no GPU, no clock and no file: time comes in as seconds from the
//! caller, files through [`crate::patterns`], the GPU through the hook the platform gives
//! ([`Hooks::session`]), and what only the platform can do (Windows' dialog, the window's own
//! buttons) goes out as [`Request`]s.

pub mod light;
pub mod pages;
pub mod palette;
pub mod refusal;
pub mod saver;
pub mod scene;
pub mod values;
pub mod view;

mod input;
mod open;
mod panels;
mod run;

use std::{collections::HashMap, path::PathBuf, sync::Arc, time::Duration};

use egui::{pos2, vec2, Pos2, Vec2};
use ghl::{
  live::{Frame, Overlay, Session, SessionConfig, Speed, Status},
  Config, EngineKind, Pattern, Rule, Universe,
};

use crate::{
  keys::{Arg, Dir, Group, Key, Keymap, Press},
  layout::{self, Board, Edges, Layout, PanelId, Seam, Shown},
  patterns::{self, Folder, Header, Opened},
  settings::Settings,
  work::Job,
};
pub use input::{hint_labels, PaletteRow};
pub use palette::{Ask, Palette};
pub use refusal::Refusal;
pub use view::{Scale, ViewState};

/// What the platform hands the app to do with every new session: attach the GPU's engines and
/// the frame device. Tests give none, or their own.
#[derive(Clone, Default)]
pub struct Hooks {
  pub session: Option<SessionHook>,
}

/// What is done with every new session (the platform's: the GPU and the frame device).
pub type SessionHook = Arc<dyn Fn(&Session) + Send + Sync>;

/// A pattern being read, where it is read from, and whether the view stays as it is (a reload).
struct Opening {
  job: Job<Result<Opened, Refusal>>,
  keep_view: bool,
}

/// What the library's headers job hands back: each file and what its header says.
type Headers = Vec<(PathBuf, Header)>;

/// The box of the live cells, and the cell under the cursor with its state.
type Watch = (Option<ghl::Rect>, Option<((i64, i64), u8)>);

/// How the app starts.
pub struct AppConfig {
  /// a pattern named on the command line; else the default preset
  pub open: Option<PathBuf>,
  pub settings: Settings,
  /// the window in points, and pixels a point
  pub size: Vec2,
  pub scale: f32,
  /// the display's refresh interval
  pub frame_interval: Duration,
  pub hooks: Hooks,
  /// seconds since the program started, at its start
  pub now: f64,
  /// where soups get a seed when none is asked for
  pub seed: u64,
  /// the engines a universe is made with (tests choose the host's)
  pub engines: Config,
}

impl Default for AppConfig {
  fn default() -> Self {
    AppConfig {
      open: None,
      settings: Settings::default(),
      size: vec2(1920.0, 1080.0),
      scale: 1.0,
      frame_interval: Duration::from_millis(2),
      hooks: Hooks::default(),
      now: 0.0,
      seed: 1,
      engines: Config::default(),
    }
  }
}

/// A command: an action of the key table with its argument or its value, or what a pointer, the
/// window or the platform did.
#[derive(Clone, Debug, PartialEq)]
pub enum Command {
  /// an action, as a key or a click gives it
  Act(String, Arg),
  /// an action given its value, as typed in the palette
  Value(String, String),
  /// a key from the platform, to go through the keymap
  Key(Press),
  /// a key let go of (a held arrow stops)
  KeyUp(Key),
  /// characters typed, for a text field
  Text(String),
  /// Alt held or let go
  Alt(bool),
  /// the pointer
  Pointer(PointerCmd),
  /// a panel's chrome: its head dragged, an edge, a button, a chain
  Panel(PanelCmd),
  /// a row of the drawer clicked, a folder opened
  Drawer(DrawerCmd),
  /// a row of the palette clicked
  PaletteRow(usize),
  /// a control named by its hint letters, or clicked: the control's index in the last build
  Control(usize),
  /// a setting changed in the settings window
  Setting(SettingCmd),
  /// the window's size changed: points, pixels a point
  Resize(Vec2, f32),
  /// a file dropped on the window
  Drop(PathBuf),
  /// Windows' dialog answered
  Dialog(Option<PathBuf>),
  /// the graphics device was lost and made again
  DeviceLost(String),
  /// the display's refresh interval
  Interval(Duration),
  /// one of Windows' buttons of the strip, or the strip dragged
  Window(Request),
  /// a menu of the strip named by its hint letters: the palette with its rows first
  Menu(String),
  /// the display the window is on, as Windows says it
  Display(light::Display),
  /// what the renderer measured of the frame it drew
  Stats(light::LightStats),
}

impl Command {
  pub fn act(a: &str) -> Command {
    Command::Act(a.to_string(), Arg::None)
  }
  pub fn arg(a: &str, arg: Arg) -> Command {
    Command::Act(a.to_string(), arg)
  }
  pub fn value(a: &str, v: &str) -> Command {
    Command::Value(a.to_string(), v.to_string())
  }
  pub fn key(k: Key) -> Command {
    Command::Key(Press::plain(k))
  }
}

#[derive(Clone, Debug, PartialEq)]
pub enum PointerCmd {
  /// where it is, in points (`None`: it left the window)
  Move(Option<Pos2>),
  /// a click in the viewport
  Click(Pos2),
  /// a drag in the viewport: points moved
  Drag(Vec2),
  /// the wheel: notches, at a point
  Wheel(f32, Pos2),
  /// the wheel with Ctrl held: notches of a quarter of a power of two (a pixel a cell above one
  /// pixel a cell), at a point
  Nudge(f32, Pos2),
  /// the right button, at a point
  Right(Pos2),
}

#[derive(Clone, Debug, PartialEq)]
pub enum PanelCmd {
  /// a drag taken by a panel's head (move) or an edge (resize), at a point
  Begin(PanelId, Edges, Pos2),
  /// the pointer during the drag, snapping or not (Ctrl held)
  To(Pos2, Snapping),
  End,
  /// one of a panel's buttons: "settings", "min", "max", "undock", "close"
  Button(PanelId, &'static str),
  /// the chain between two panels clicked
  Chain(PanelId, PanelId),
  /// a panel opened from its lamp, its menu row or the palette
  Open(PanelId),
  /// a panel focused by a click
  Focus(PanelId),
}

/// Whether a drag snaps: Ctrl held while dragging snaps nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Snapping {
  On,
  Off,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DrawerCmd {
  /// a row clicked: a folder opens or closes, a file opens
  Row(usize),
  /// the drawer's list sorted by a column (its last step)
  Sort(u8),
  /// the field focused by a click
  Field,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SettingCmd {
  /// a setting of a section given a value: (section, index of the setting, the value)
  Set(pages::Section, usize, pages::Value),
  /// the section shown
  Section(pages::Section),
  /// typing into a text field begins
  Type(pages::Section, usize),
  /// OK or Cancel
  Close(bool),
}

/// Where the focus is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
  Universe,
  Panel(PanelId),
}

/// What the message row says.
#[derive(Clone, Debug, PartialEq)]
pub enum Message {
  Refusal(Refusal),
  /// work in flight: what, how far, the key that stops it
  Work {
    what: String,
    done: u64,
    total: u64,
  },
  /// something the program says once, which goes on the next command
  Note(String),
}

impl Message {
  pub fn text(&self) -> String {
    match self {
      Message::Refusal(r) => r.sentence(),
      Message::Work { what, done, total } if *total > 0 => format!("{what}: {} of {}. Esc stops it.", values::group(*done), values::group(*total)),
      Message::Work { what, .. } => format!("{what}. Esc stops it."),
      Message::Note(s) => s.clone(),
    }
  }
}

/// What only the platform can do, asked by a command.
#[derive(Clone, Debug, PartialEq)]
pub enum Request {
  /// Windows' own dialog for choosing a pattern, in this folder
  FileDialog(Option<PathBuf>),
  Fullscreen(bool),
  Minimize,
  MaximizeToggle,
  /// the strip dragged: Windows moves the window
  DragWindow,
  Quit,
  /// the pointer shown or hidden over the window
  Pointer(bool),
  /// what is on screen saved: a PNG in standard range at this path, and with HDR on a second
  /// file in the display's range beside it
  Shot(PathBuf),
}

/// The open pattern.
#[derive(Clone, Debug)]
pub struct Doc {
  /// the file it came from; `None` for a soup
  pub path: Option<PathBuf>,
  pub name: String,
  pub rule: Rule,
  /// the box of its cells as opened
  pub size: (u64, u64),
  pub tick: Option<u64>,
  /// the soup's side and seed, where it is one
  pub soup: Option<(u32, u64)>,
}

/// The speed asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Asked {
  /// 2^e generations a second
  PerSecond(u32),
  Max,
  /// 2^k generations a frame
  Stride(u32),
}

impl Asked {
  pub fn speed(self) -> Speed {
    match self {
      Asked::PerSecond(e) => Speed::PerSecond((2f64).powi(e as i32)),
      Asked::Max => Speed::Max,
      Asked::Stride(k) => Speed::Stride(k),
    }
  }
}

/// A run to a generation in flight, or a step of many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Long {
  pub from: u64,
  pub to: u64,
}

/// A control on screen as the last build of the chrome laid it out: its name, where it is, and
/// what a click on it does. Hint letters and tests find controls here.
#[derive(Clone, Debug, PartialEq)]
pub struct Control {
  pub label: String,
  pub rect: egui::Rect,
  pub command: Command,
}

/// Following what moves: the middle of the box of the live cells when following began (in
/// half cells), and the whole cells the view has moved since.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Follow {
  pub start: Option<(i128, i128)>,
  pub moved: (i128, i128),
}

/// A panel being dragged.
#[derive(Clone, Debug, PartialEq)]
pub struct Drag {
  pub panel: PanelId,
  pub edges: Edges,
  pub from: Pos2,
  pub board: Board,
  pub seams: Vec<Seam>,
  pub cancelled: bool,
}

/// The drawer's list: the folders, which are open, the field that narrows it, the chosen row.
#[derive(Clone, Debug, Default)]
pub struct Library {
  pub roots: Vec<Folder>,
  pub filter: String,
  pub selected: usize,
  /// the field has the keys
  pub typing: bool,
  /// sorted by: 0 name, 1 rule, 2 size, 3 date
  pub sort: u8,
  pub headers: HashMap<PathBuf, Header>,
}

/// A row of the drawer's list as it is shown.
#[derive(Clone, Debug, PartialEq)]
pub struct DrawerRow {
  pub depth: usize,
  pub name: String,
  pub path: PathBuf,
  pub folder: bool,
  pub open: bool,
  pub count: usize,
  pub size: u64,
  pub modified: u64,
}

/// The settings window: the section shown, the setting with the focus.
#[derive(Clone, Debug, PartialEq)]
pub struct SettingsWindow {
  pub section: pages::Section,
  /// the setting with the focus, in its section
  pub focused: usize,
  /// in a field of states, the state with the focus
  pub sub: usize,
  /// a text field being typed into: its text so far
  pub typing: Option<String>,
  /// the settings as they were when it opened, for Cancel
  pub before: Settings,
}

/// The interface.
pub struct App {
  pub keymap: Keymap,
  pub session: Arc<Session>,
  pub doc: Doc,
  pub view: ViewState,
  /// the window, in points, and pixels a point
  pub size: Vec2,
  pub scale: f32,
  pub layout: Layout,
  pub asked: Asked,
  pub playing: bool,
  pub long: Option<Long>,
  pub focus: Focus,
  pub palette: Option<Palette>,
  pub group: Option<Group>,
  /// P L was pressed: an arrow names the side to link
  pub linking: bool,
  /// P M: the focused panel in hand, and the board before
  pub moving: Option<(PanelId, Board)>,
  pub message: Option<Message>,
  /// hint letters are on: what was typed of them so far
  pub hints: Option<String>,
  pub controls: Vec<Control>,
  pub alt: bool,
  pub cursor: Option<(i64, i64)>,
  /// the pointer in points, while it is over the window
  pub pointer: Option<Pos2>,
  pub follow: Option<Follow>,
  pub last: Option<Command>,
  pub settings: Settings,
  pub library: Library,
  pub settings_window: Option<SettingsWindow>,
  pub drag: Option<Drag>,
  /// when the pointer was last over each panel
  pub hovered: HashMap<PanelId, f64>,
  pub requests: Vec<Request>,
  pub fullscreen: bool,
  /// anything the chrome draws changed since it was last built
  pub chrome_dirty: bool,
  pub quit: bool,
  /// the box of the live cells, as last asked, and when
  pub bbox: Option<(Option<ghl::Rect>, f64)>,
  pub now: f64,
  pub started: f64,
  /// arrows held: since when, and the time the last steady move was made to
  held: HashMap<Dir, (f64, f64)>,
  opening: Option<Opening>,
  scanning: Option<Job<Vec<Folder>>>,
  heading: Option<Job<Headers>>,
  bbox_job: Option<Job<Watch>>,
  /// the state under the cell cursor, as last read, and of which cell
  pub under_cursor: Option<((i64, i64), u8)>,
  hooks: Hooks,
  frame_interval: Duration,
  /// the draws the renderer takes to send one frame (`set_frame_parts`)
  frame_parts: u32,
  engines: Config,
  seed: u64,
  opened_count: u64,
  /// the run so far, for the readout's last step: (seconds, generation, rate, holder)
  pub history: Vec<(f64, u64, f64, EngineKind)>,
  /// the holder of the state, and since when
  pub holder: (EngineKind, f64),
  /// the display the window is on
  pub display: light::Display,
  /// the test card in place of the universe
  pub card: bool,
  /// nothing but the universe
  pub clean: bool,
  /// in the clean view, the name of the last key's action and when it was pressed
  pub key_shown: Option<(String, f64)>,
  pub flash: light::FlashGuard,
  /// the renderer's last measure of a frame
  pub stats: light::LightStats,
  /// the gain of a zoomed-out view, a power of two
  pub gain: u32,
  pub saver: Option<saver::Saver>,
  /// counts the universes and the rewinds: the light of what changed starts again at each
  pub epoch: u64,
  /// the generation last seen in a frame, and when it changed
  pub changed_at: (u64, f64),
  /// with the blend on, why the frame shown has none (the recursion leapt, it was zoomed out…)
  pub blend_note: Option<&'static str>,
  /// a timing run's folder for a picture of each screensaver entry, ten seconds after its name
  /// has faded (`--shots`)
  pub saver_shots: Option<PathBuf>,
  /// how the CPU and the GPU compute the running rule, as the universe holds it (`Universe::rule().forms()`: a choice
  /// the configuration forced included), in the readout's words
  pub forms: String,
}

/// An action of the key table, and whether this release does it.
pub struct ActionInfo {
  pub action: &'static str,
  /// `None`: built; else what it comes with
  pub later: Option<&'static str>,
}

const P3: &str = "phase 3, Instruments";
const P4: &str = "phase 4, Live visuals";
const P5: &str = "phase 5, Editing";
const P6: &str = "phase 6, Making it one's own";

/// Every action the program has: one for every row of the key table, and no other.
pub const ACTIONS: &[(&str, Option<&str>)] = &[
  ("run.play", None),
  ("run.step", None),
  ("run.tick", None),
  ("run.set-tick", None),
  ("run.step-n", None),
  ("run.slower", None),
  ("run.faster", None),
  ("run.max", None),
  ("run.stride", None),
  ("run.rewind", None),
  ("run.origin", None),
  ("run.goto", None),
  ("view.pan", None),
  ("view.page", None),
  ("view.zoom-in", None),
  ("view.zoom-out", None),
  ("view.fit", None),
  ("view.one", None),
  ("view.cursor", None),
  ("view.follow", None),
  ("view.goto", None),
  ("view.keep", None),
  ("view.recall", None),
  ("view.scale", None),
  ("keys.palette", None),
  ("keys.help", None),
  ("keys.hints", None),
  ("keys.repeat", None),
  ("keys.pointer", None),
  ("own.dressing", Some(P6)),
  ("frame.next", None),
  ("frame.prev", None),
  ("frame.left", None),
  ("full.toggle", None),
  ("full.clean", None),
  ("full.saver", None),
  ("frame.quit", None),
  ("file.open", None),
  ("file.reload", None),
  ("file.recent", None),
  ("file.library", None),
  ("file.rule", None),
  ("file.soup", None),
  ("rules.open", Some(P4)),
  ("file.save", Some(P5)),
  ("overlay.bbox", Some(P3)),
  ("overlay.tiles", Some(P3)),
  ("overlay.events", Some(P3)),
  ("overlay.nodes", Some(P3)),
  ("overlay.gpu", Some(P3)),
  ("overlay.outcomes", Some(P3)),
  ("overlay.changed", Some(P3)),
  ("overlay.legend", Some(P3)),
  ("overlay.set", Some(P3)),
  ("overlay.none", Some(P3)),
  ("vis.find", Some(P4)),
  ("vis.board", Some(P4)),
  ("vis.hold", Some(P4)),
  ("vis.paper", Some(P4)),
  ("vis.middle", Some(P4)),
  ("vis.none", Some(P4)),
  ("vis.lock-all", Some(P4)),
  ("light.hdr", None),
  ("light.paper-up", None),
  ("light.paper-down", None),
  ("light.peak", None),
  ("light.activity", None),
  ("light.glow", None),
  ("light.sparks", None),
  ("light.card", None),
  ("light.states", None),
  ("light.limit", None),
  ("light.flash", None),
  ("probe.hud", Some(P3)),
  ("probe.frames", Some(P3)),
  ("probe.race", Some(P3)),
  ("probe.engine", Some(P3)),
  ("probe.log", Some(P3)),
  ("edit.draw", Some(P5)),
  ("edit.state", Some(P5)),
  ("edit.select", Some(P5)),
  ("edit.clear", Some(P5)),
  ("edit.copy", Some(P5)),
  ("edit.paste", Some(P5)),
  ("edit.undo", Some(P5)),
  ("edit.redo", Some(P5)),
  ("own.shot", None),
  ("own.window", None),
  ("own.find", Some(P6)),
  ("own.ok", None),
  ("own.cancel", None),
  ("panel.settings", None),
  ("panel.min", None),
  ("panel.max", None),
  ("panel.undock", None),
  ("panel.close", None),
  ("panel.move", None),
  ("panel.link", None),
  ("panel.lock", Some(P4)),
  ("panel.goto", Some(P4)),
];

/// The default preset's starting speed: 64 generations a second.
pub const START: Asked = Asked::PerSecond(6);

/// The colour of each state, in sRGB: the rule's palette, state 0 the dark of the universe.
pub fn palette_of(rule: &Rule) -> Vec<[u8; 4]> {
  (0..256)
    .map(|s| {
      if s == 0 {
        [0, 0, 0, 255]
      } else {
        let c = rule.palette().get(s).copied().unwrap_or([255, 255, 255]);
        [c[0], c[1], c[2], 255]
      }
    })
    .collect()
}

fn universe(opened: &Opened, engines: &Config) -> Result<Universe, Refusal> {
  let mut u = Universe::new(opened.rule.clone(), engines.clone()).map_err(|e| Refusal::Unreadable { file: patterns::file_name(&opened.path), why: e.to_string() })?;
  u.load(&opened.pattern, (0, 0)).map_err(|e| Refusal::Unreadable { file: patterns::file_name(&opened.path), why: e.to_string() })?;
  Ok(u)
}

impl App {
  /// The interface at its start: the pattern named, or the default preset, at generation 0,
  /// paused, fitted. Nothing waits for the GPU: the hook attaches it on a thread of its own.
  pub fn new(cfg: AppConfig) -> App {
    let keymap = Keymap::default();
    let settings = cfg.settings;
    let path = cfg.open.clone().unwrap_or_else(patterns::preset);
    let rule_dirs = settings.rule_folders.clone();
    let progress = crate::work::Progress::default();
    let (opened, refusal) = match patterns::open(&path, &rule_dirs, &progress) {
      Ok(o) => (o, None),
      Err(r) => {
        // the preset, then an empty Life universe: a window always opens
        let fallback = patterns::open(&patterns::preset(), &rule_dirs, &progress).unwrap_or_else(|_| Opened {
          path: PathBuf::from("empty"),
          pattern: Pattern::Cells(ghl::Grid::new(1, 1)),
          rule: Rule::named("B3/S23").unwrap(),
        });
        (fallback, Some(r))
      }
    };
    let u = universe(&opened, &cfg.engines).unwrap_or_else(|_| Universe::new(Rule::named("B3/S23").unwrap(), Config::cpu()).unwrap());
    let menu_names: Vec<&str> = keymap.menus().iter().map(|m| m.0).collect();
    let layout = layout::layout(cfg.size, cfg.scale, &settings.board, &menu_names);
    let bb = u.bounding_box();
    let doc =
      Doc { name: patterns::file_name(&opened.path), rule: opened.rule.clone(), size: bb.map_or((0, 0), |b| (b.w, b.h)), tick: None, soup: None, path: Some(opened.path.clone()) };
    let forms = scene::forms_words(&u.rule());
    let session = Arc::new(Session::new(u, SessionConfig { speed: START.speed(), frame_interval: cfg.frame_interval, ..Default::default() }));
    let mut app = App {
      forms,
      keymap,
      session,
      doc,
      view: ViewState::centred(0, 0, Scale::Px(1)),
      size: cfg.size,
      scale: cfg.scale,
      layout,
      asked: START,
      playing: false,
      long: None,
      focus: Focus::Universe,
      palette: None,
      group: None,
      linking: false,
      moving: None,
      message: refusal.map(Message::Refusal),
      hints: None,
      controls: Vec::new(),
      alt: false,
      cursor: None,
      pointer: None,
      follow: None,
      last: None,
      settings,
      library: Library::default(),
      settings_window: None,
      drag: None,
      hovered: HashMap::new(),
      requests: Vec::new(),
      fullscreen: false,
      chrome_dirty: true,
      quit: false,
      bbox: Some((bb, cfg.now)),
      now: cfg.now,
      started: cfg.now,
      held: HashMap::new(),
      opening: None,
      scanning: None,
      heading: None,
      bbox_job: None,
      under_cursor: None,
      hooks: cfg.hooks,
      frame_interval: cfg.frame_interval,
      frame_parts: 1,
      engines: cfg.engines,
      seed: cfg.seed,
      opened_count: 0,
      history: Vec::new(),
      holder: (EngineKind::Host, cfg.now),
      display: light::Display::default(),
      card: false,
      clean: false,
      key_shown: None,
      flash: light::FlashGuard::default(),
      stats: light::LightStats::default(),
      gain: 0,
      saver: None,
      epoch: 0,
      changed_at: (0, cfg.now),
      blend_note: None,
      saver_shots: None,
    };
    app.doc.tick = app.tick_of(&opened.path);
    app.settings.opened(opened.path.clone(), opened.rule.name().to_string());
    app.fit_now(bb);
    app.session_started();
    app.scan_library();
    app
  }

  /// The pattern's tick: what the person set for its path, the preset's own.
  fn tick_of(&self, path: &std::path::Path) -> Option<u64> {
    let key = path.display().to_string();
    self.settings.notes(&key).and_then(|n| n.tick).or_else(|| (path == patterns::preset()).then_some(patterns::PRESET_TICK))
  }

  /// A new session: the view and the speed given, the hook run; a rule of more than two states
  /// gets its colours, so that zoomed out a block is the mean of its cells' colours; the blend as
  /// set.
  fn session_started(&mut self) {
    self.send_view();
    self.session.set_speed(self.asked.speed());
    self.session.set_palette((self.doc.rule.states() > 2).then(|| self.linear_palette()));
    self.session.set_blend(self.settings.scale.blend);
    if let Some(h) = self.hooks.session.clone() {
      h(&self.session);
    }
    self.holder = (self.session.status().holder, self.now);
    self.history.clear();
  }

  /// Replace the universe with `u`, of the pattern `doc`: the old session closes (its thread
  /// joins), the new one starts paused.
  fn replace(&mut self, u: Universe, doc: Doc) {
    self.forms = scene::forms_words(&u.rule());
    let session = Arc::new(Session::new(u, SessionConfig { speed: self.asked.speed(), frame_interval: self.frame_interval * self.frame_parts, ..Default::default() }));
    let old = std::mem::replace(&mut self.session, session);
    drop(old);
    self.doc = doc;
    self.playing = false;
    self.long = None;
    self.follow = None;
    self.started = self.now;
    self.epoch += 1;
    self.gain = 0;
    self.session_started();
    self.chrome_dirty = true;
  }

  pub fn menu_names(&self) -> Vec<&str> {
    self.keymap.menus().iter().map(|m| m.0).collect()
  }

  /// The layout again, after the window or the board changed.
  pub fn relayout(&mut self) {
    let names: Vec<String> = self.menu_names().iter().map(|s| s.to_string()).collect();
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    self.layout = layout::layout(self.size, self.scale, &self.settings.board, &names);
    if self.clean {
      // nothing but the universe: the whole window is free
      self.layout.free = egui::Rect::from_min_size(Pos2::ZERO, self.size);
    }
    self.chrome_dirty = true;
  }

  /// The viewport in device pixels.
  pub fn viewport_px(&self) -> (f64, f64) {
    ((self.size.x * self.scale).round().max(1.0) as f64, (self.size.y * self.scale).round().max(1.0) as f64)
  }

  /// The view as the session takes it, sent.
  pub fn send_view(&mut self) {
    let (w, h) = self.viewport_px();
    let p = self.view.placed(w, h);
    self.session.set_view(p.view);
  }

  /// Whether an action of the key table is done by this release, and if not what it comes with.
  pub fn later(action: &str) -> Option<&'static str> {
    ACTIONS.iter().find(|(a, _)| *a == action).and_then(|(_, l)| *l)
  }

  /// Whether an action can run now, and if not why (the menus and the palette dim it with the
  /// reason in its row).
  pub fn can(&self, action: &str) -> Result<(), String> {
    if let Some(w) = Self::later(action) {
      return Err(format!("comes with {w}"));
    }
    match action {
      "run.tick" if self.doc.tick.is_none() => Err("the pattern has no tick".into()),
      "file.reload" if self.doc.path.is_none() => Err("the pattern came from no file".into()),
      "panel.settings" | "panel.min" | "panel.max" | "panel.undock" | "panel.close" | "panel.move" | "panel.link" if !matches!(self.focus, Focus::Panel(_)) => {
        Err("the focus is on the universe".into())
      }
      "view.recall" if self.kept_count() == 0 => Err("no view is kept for this pattern".into()),
      "light.hdr" if !self.display.hdr => Err("the display is not in HDR".into()),
      "light.paper-up" | "light.paper-down" | "light.peak" if !self.levels().hdr => Err("HDR output is off".into()),
      _ => Ok(()),
    }
  }

  fn kept_count(&self) -> usize {
    self.doc.path.as_ref().and_then(|p| self.settings.notes(&p.display().to_string())).map_or(0, |n| n.kept.len())
  }

  /// Say a refusal: nothing changed.
  pub fn refuse(&mut self, r: Refusal) {
    self.message = Some(Message::Refusal(r));
    self.chrome_dirty = true;
  }

  /// Apply a command.
  pub fn apply(&mut self, cmd: Command) {
    match cmd {
      Command::Key(p) => self.key(p),
      Command::KeyUp(k) => {
        if let Some(d) = Dir::of(k) {
          self.held.remove(&d);
        }
      }
      Command::Text(t) => self.text(&t),
      Command::Alt(on) => {
        if self.alt != on {
          self.alt = on;
          self.chrome_dirty = true;
        }
      }
      Command::Act(a, arg) => {
        let repeatable = !matches!(a.as_str(), "keys.repeat" | "keys.palette" | "keys.help" | "keys.hints");
        let ok = self.act(&a, arg);
        if ok && repeatable {
          self.last = Some(Command::Act(a, arg));
        }
      }
      Command::Value(a, v) => {
        if self.with_value(&a, &v) {
          self.last = Some(Command::Value(a, v));
        }
      }
      Command::Pointer(p) => self.pointer_cmd(p),
      Command::Panel(p) => self.panel_cmd(p),
      Command::Drawer(d) => self.drawer_cmd(d),
      Command::PaletteRow(i) => {
        if let Some(p) = &mut self.palette {
          p.selected = i;
        }
        self.palette_enter();
      }
      Command::Control(i) => {
        if let Some(c) = self.controls.get(i).cloned() {
          self.hints = None;
          self.chrome_dirty = true;
          self.apply(c.command);
        }
      }
      Command::Setting(s) => self.setting(s),
      Command::Resize(size, scale) => self.resize(size, scale),
      Command::Drop(path) => self.open_path(path),
      Command::Dialog(Some(path)) => self.open_path(path),
      Command::Dialog(None) => {}
      Command::DeviceLost(why) => self.device_lost(&why),
      Command::Interval(i) => {
        self.frame_interval = i;
        self.session.set_frame_interval(i * self.frame_parts);
      }
      Command::Menu(name) => {
        let first: Vec<String> = self.keymap.rows.iter().filter(|r| r.menu() == name).map(|r| r.action.clone()).collect();
        self.palette = Some(Palette { first, ..Palette::commands() });
        self.chrome_dirty = true;
      }
      Command::Window(r) => {
        if r == Request::Quit {
          self.quit = true;
        }
        self.requests.push(r);
      }
      Command::Display(d) => {
        if d != self.display {
          self.display = d;
          self.chrome_dirty = true;
        }
      }
      Command::Stats(s) => self.light_stats(s),
    }
  }

  /// An action with what its key gave it. `false` where it was refused.
  pub fn act(&mut self, action: &str, arg: Arg) -> bool {
    if let Some(w) = Self::later(action) {
      let label = self.keymap.row(action).map_or(action.to_string(), |r| r.label.trim_end_matches('…').to_string());
      self.refuse(Refusal::Later { action: label, waits: w.to_string() });
      return false;
    }
    if !matches!(action, "keys.help" | "keys.hints" | "keys.palette") {
      // a refusal stays until the next command replaces it; a note goes at once
      if matches!(self.message, Some(Message::Note(_))) {
        self.message = None;
      }
    }
    self.chrome_dirty = true;
    match action {
      a if a.starts_with("run.") => self.run_action(a, arg),
      a if a.starts_with("view.") => self.view_action(a, arg),
      a if a.starts_with("file.") => self.file_action(a),
      a if a.starts_with("panel.") => self.panel_action(a, arg),
      a if a.starts_with("light.") => self.light_action(a),
      "keys.palette" => {
        self.palette = Some(Palette::commands());
        true
      }
      "keys.help" => {
        self.alt = !self.alt;
        true
      }
      "keys.hints" => {
        self.hints = if self.hints.is_some() { None } else { Some(String::new()) };
        true
      }
      "keys.repeat" => match self.last.clone() {
        Some(c) => {
          self.apply(c);
          true
        }
        None => false,
      },
      "keys.pointer" => {
        self.settings.pointer_off = !self.settings.pointer_off;
        self.message = Some(Message::Note(if self.settings.pointer_off {
          "The pointer is switched off: everything is reached by keys, and the tips follow the focus.".into()
        } else {
          "The pointer is switched on again.".into()
        }));
        true
      }
      "frame.next" | "frame.prev" => {
        self.cycle_focus(action == "frame.next");
        true
      }
      "frame.left" => {
        self.toggle_drawer();
        true
      }
      "frame.quit" => {
        self.quit = true;
        self.requests.push(Request::Quit);
        true
      }
      "full.toggle" => {
        self.fullscreen = !self.fullscreen;
        self.requests.push(Request::Fullscreen(self.fullscreen));
        true
      }
      "full.clean" => {
        if self.saver.is_some() {
          self.stop_saver();
        } else {
          self.set_clean(!self.clean);
        }
        true
      }
      "full.saver" => {
        if self.saver.is_some() {
          self.stop_saver();
        } else {
          self.start_saver(false);
        }
        true
      }
      "own.shot" => {
        self.requests.push(Request::Shot(self.shot_path()));
        true
      }
      "own.window" => {
        let section = match self.focus {
          Focus::Panel(p) => pages::Section::Panel(p),
          Focus::Universe => pages::Section::Light,
        };
        self.open_settings(section);
        true
      }
      "own.ok" | "own.cancel" => {
        self.setting(SettingCmd::Close(action == "own.ok"));
        true
      }
      _ => false,
    }
  }

  /// A command given its value from the palette. `false` where the value was refused.
  pub fn with_value(&mut self, action: &str, text: &str) -> bool {
    self.chrome_dirty = true;
    let label = self.keymap.row(action).map_or(action.to_string(), |r| r.label.trim_end_matches('…').to_string());
    let bad = |why: String| Refusal::Value { asked: format!("{label}, {}", text.trim()), why };
    match action {
      "run.step-n" => match values::count(text, self.doc.tick) {
        Ok(n) => {
          self.step_n(n);
          true
        }
        Err(w) => {
          self.refuse(bad(w));
          false
        }
      },
      "run.goto" => match values::count(text, self.doc.tick) {
        Ok(g) => self.run_to(g),
        Err(w) => {
          self.refuse(bad(w));
          false
        }
      },
      "run.stride" => match values::power_of_two(text) {
        Ok(k) => {
          self.asked = Asked::Stride(k);
          self.session.set_speed(self.asked.speed());
          true
        }
        Err(w) => {
          self.refuse(bad(w));
          false
        }
      },
      "run.set-tick" => match values::count(text, None) {
        Ok(0) => {
          self.refuse(bad("a tick of no generations".into()));
          false
        }
        Ok(t) => {
          self.doc.tick = Some(t);
          if let Some(p) = &self.doc.path {
            self.settings.notes_mut(&p.display().to_string()).tick = Some(t);
          }
          true
        }
        Err(w) => {
          self.refuse(bad(w));
          false
        }
      },
      "view.goto" => match values::cell(text) {
        Ok((x, y)) => {
          self.goto_cell(x, y);
          true
        }
        Err(w) => {
          self.refuse(bad(w));
          false
        }
      },
      "file.open" => {
        let p = crate::files::expand(text);
        self.open_path(p);
        true
      }
      "file.rule" => self.change_rule(text),
      "file.soup" => match values::soup(text) {
        Ok((side, rule, seed)) => self.make_soup(side, rule.as_deref(), seed),
        Err(w) => {
          self.refuse(bad(w));
          false
        }
      },
      "file.recent" => {
        let idx: usize = text.trim().parse().unwrap_or(0);
        self.open_recent(idx);
        true
      }
      "view.scale" => match values::scale(text) {
        Ok(q) => {
          let s = if q < 0 { Scale::Px((-q) as u32) } else { Scale::of_fine(q) };
          let (w, h) = self.viewport_px();
          self.view.zoom_to(s, w, h, w / 2.0, h / 2.0);
          self.send_view();
          true
        }
        Err(w) => {
          self.refuse(bad(w));
          false
        }
      },
      a if a.starts_with("light.") => match self.light_value(a, text) {
        Ok(()) => true,
        Err(w) => {
          self.refuse(bad(w));
          false
        }
      },
      _ => false,
    }
  }

  /// The window's size changed: the cell at the viewport's centre stays there, at the same scale.
  pub fn resize(&mut self, size: Vec2, scale: f32) {
    let size = vec2(size.x.max(1.0), size.y.max(1.0));
    if size == self.size && scale == self.scale {
      return;
    }
    self.size = size;
    self.scale = scale;
    self.relayout();
    self.send_view();
  }

  /// Done every frame: held arrows, following, work in flight, the hover's time.
  pub fn tick(&mut self, now: f64) {
    let dt = (now - self.now).max(0.0);
    self.now = now;
    self.held_arrows(now);
    self.poll_open();
    self.poll_library();
    self.poll_bbox(now);
    self.long_progress();
    if self.follow.is_some() {
      self.follow_step();
    }
    let st = self.session.status();
    if st.holder != self.holder.0 {
      self.holder = (st.holder, now);
    }
    let frame = self.session.frame();
    let g = frame.generation;
    if g != self.changed_at.0 {
      self.changed_at = (g, now);
    }
    // with the blend on, the state line says when a frame has none, and why
    let note = match &frame.blend {
      Some(Err(ghl::blend::NoBlend::Leapt)) => Some("no blend: the recursion or the GPU leapt over the generations"),
      Some(Err(ghl::blend::NoBlend::Long)) => Some("no blend: more than 64 generations a frame"),
      Some(Err(ghl::blend::NoBlend::Zoomed)) => Some("no blend: zoomed out"),
      _ => None,
    };
    if note != self.blend_note {
      self.blend_note = note;
      self.chrome_dirty = true;
    }
    if self.saver.is_some() {
      self.saver_tick();
      if self.saver_name().is_some() {
        self.chrome_dirty = true;
      }
    }
    if let Some((_, t)) = &self.key_shown {
      if now - t >= saver::KEY_SHOWN {
        self.key_shown = None;
      }
      self.chrome_dirty = true;
    }
    if st.running && self.history.last().is_none_or(|h| now - h.0 >= 0.1) {
      self.history.push((now, st.generation, st.rate, st.holder));
      if self.history.len() > 600 {
        self.history.remove(0);
      }
    }
    // the panels' buttons go 0.3 s after the pointer left
    let before = self.hovered.len();
    self.hovered.retain(|_, t| now - *t < 0.3 || *t == f64::INFINITY);
    if self.hovered.len() != before {
      self.chrome_dirty = true;
    }
    let _ = dt;
  }

  /// The session's newest frame and status, together.
  /// How many draws the renderer takes to send one frame: a zoomed-out frame of a block a pixel
  /// is too large to send in one (`compose::gpu::PART`). The session is asked for frames that
  /// much less often, so that it does not cut frames no one sees, at the cost of its strides.
  pub fn set_frame_parts(&mut self, n: u32) {
    let n = n.clamp(1, 64);
    if n != self.frame_parts {
      self.frame_parts = n;
      self.session.set_frame_interval(self.frame_interval * n);
    }
  }

  pub fn frame(&self) -> (Arc<Frame>, Status) {
    let f = self.session.frame();
    (f, self.session.status())
  }

  /// Whether the window has anything to draw: a playing universe, steps in flight, a frame not
  /// shown yet, or the chrome changed. Paused with nothing moving, nothing is drawn.
  pub fn wants_frame(&self, shown_seq: u64) -> bool {
    let st = self.session.status();
    // what changed still glows, its sparks still drift
    let l = self.levels();
    let glowing = (l.afterglow || l.sparks) && self.now - self.changed_at.1 < (l.fall as f64).max(if l.sparks { 0.5 } else { 0.0 }) + 0.05;
    st.running
      || st.pending_steps > 0
      || self.session.frame().seq != shown_seq
      || self.chrome_dirty
      || self.drag.is_some()
      || !self.held.is_empty()
      || self.opening.is_some()
      || glowing
      || self.saver.is_some()
  }

  /// Where `own.shot` saves: the pictures folder, the file named by pattern and generation.
  pub fn shot_path(&self) -> PathBuf {
    let stem = self.doc.name.split('.').next().unwrap_or("universe").to_string();
    crate::files::shots_folder().join(format!("{stem} at {}.png", self.session.frame().generation))
  }

  /// The overlays the session is asked for: the box of the live cells while following.
  fn overlays(&self) -> Vec<Overlay> {
    if self.follow.is_some() {
      vec![Overlay::BoundingBox]
    } else {
      Vec::new()
    }
  }

  fn device_lost(&mut self, why: &str) {
    let st = self.session.status();
    self.message =
      Some(Message::Note(format!("The graphics device was lost ({why}) and made again; the run goes on from generation {}, the last the host had.", values::group(st.generation))));
    if let Some(h) = self.hooks.session.clone() {
      h(&self.session);
    }
    self.chrome_dirty = true;
  }

  /// Leave: the settings to be written; the session closes with the app.
  pub fn close(self) -> Settings {
    self.settings
  }
}

/// The point at the middle of a rectangle, for tests and the platform.
pub fn mid(r: egui::Rect) -> Pos2 {
  pos2((r.min.x + r.max.x) / 2.0, (r.min.y + r.max.y) / 2.0)
}
