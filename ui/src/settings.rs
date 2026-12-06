//! A person's settings: one file, with its version, kept apart from any pattern's file (ui/spec.html,
//! Patterns, and what is remembered about them). What a person adds to a pattern (its tick, its
//! kept views) is kept here under the pattern's path; nothing is ever written into a pattern.

use std::{collections::BTreeMap, path::PathBuf};

use serde::{Deserialize, Serialize};

use crate::layout::Board;

pub const VERSION: u32 = 1;
/// The recent list's length.
pub const RECENT: usize = 20;

/// A view kept under a digit: its centre, its scale and its cursor.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Kept {
  pub cx: i64,
  pub cy: i64,
  pub fx: f64,
  pub fy: f64,
  /// the scale: positive, pixels a cell; negative, -k for 2^k cells a pixel
  pub scale: i32,
  pub cursor: Option<(i64, i64)>,
}

/// What a person has added to one pattern.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Notes {
  pub tick: Option<u64>,
  pub kept: BTreeMap<u8, Kept>,
}

/// A pattern opened, for the recent list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recent {
  pub path: PathBuf,
  pub rule: String,
}

/// The readout's settings (its section of the settings window).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReadoutSettings {
  /// the tick count beside the generation, where the pattern has a tick
  pub ticks: bool,
  /// the population in the pattern's line
  pub population: bool,
}

impl Default for ReadoutSettings {
  fn default() -> Self {
    ReadoutSettings { ticks: true, population: true }
  }
}

/// The drawer's settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DrawerSettings {
  /// each file's rule at the right
  pub rules: bool,
  /// the folders of patterns, in order
  pub folders: Vec<PathBuf>,
}

/// Light (ui/spec.html, Light): how the frame is lit on the display. A level in nits that is
/// `None` follows the display: Windows' SDR white, the display's own peak.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LightSettings {
  /// HDR output where the display is in HDR
  pub hdr: bool,
  /// paper white, 80 to 400 nits
  pub paper: Option<f32>,
  /// the peak, paper white to 1000 nits
  pub peak: Option<f32>,
  /// the mean limit, 100 to 1000 nits
  pub mean: f32,
  /// light what changed, and the fall in seconds (0.05 to 1)
  pub afterglow: bool,
  pub fall: f32,
  /// the instruments' glow, none (0) to the reference's 3.4
  pub glow: f32,
  pub sparks: bool,
  /// keep large areas from flashing
  pub flash_guard: bool,
  /// by rule, the states a change into which does not glow
  pub dark_states: BTreeMap<String, Vec<u8>>,
}

impl Default for LightSettings {
  fn default() -> Self {
    LightSettings { hdr: true, paper: None, peak: None, mean: 250.0, afterglow: true, fall: 0.1, glow: 1.0, sparks: false, flash_guard: true, dark_states: BTreeMap::new() }
  }
}

/// Scale (ui/spec.html, Scale and antialiasing): what is drawn when cells are large.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScaleSettings {
  /// the lattice between cells from eight pixels a cell
  pub grid: bool,
  /// each state's icon from sixteen pixels a cell, where the rule has icons
  pub icons: bool,
  /// a cell shows the states it held over the frame's generations
  pub blend: bool,
}

impl Default for ScaleSettings {
  fn default() -> Self {
    ScaleSettings { grid: true, icons: true, blend: false }
  }
}

/// How an entry of the playlist shows its universe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntryView {
  /// fitted to the display
  Fitted,
  /// following what moves
  Following,
  /// a view kept under a digit for the pattern
  Kept(u8),
}

impl EntryView {
  pub const CHOICES: [EntryView; 11] = [
    EntryView::Fitted,
    EntryView::Following,
    EntryView::Kept(1),
    EntryView::Kept(2),
    EntryView::Kept(3),
    EntryView::Kept(4),
    EntryView::Kept(5),
    EntryView::Kept(6),
    EntryView::Kept(7),
    EntryView::Kept(8),
    EntryView::Kept(9),
  ];
  pub fn name(self) -> String {
    match self {
      EntryView::Fitted => "fitted".into(),
      EntryView::Following => "following what moves".into(),
      EntryView::Kept(d) => format!("the view kept as {d}"),
    }
  }
}

/// An entry of the screensaver's playlist.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
  /// a path, or a soup as the palette takes one ("soup 512 B3/S23 7"); empty: the default preset
  pub pattern: String,
  /// a speed as the palette takes one ("4,096", "2^10 a frame"); empty: the pattern's tick
  /// sixteen times a second where it has one, else 64 generations a second
  pub speed: String,
  pub view: EntryView,
  /// 1 to 240
  pub minutes: u32,
}

impl Default for Entry {
  fn default() -> Self {
    Entry { pattern: String::new(), speed: String::new(), view: EntryView::Fitted, minutes: 10 }
  }
}

impl Entry {
  /// The playlist as shipped: the default preset, then a universe of each kind the library
  /// holds — the two movies of Hutton32's computers, Life's metapixels far zoomed out, and a
  /// soup that plays until it settles. Paths are in the library (`research/patterns`).
  pub fn shipped() -> Vec<Entry> {
    let e = |pattern: &str, speed: &str, minutes| Entry { pattern: pattern.into(), speed: speed.into(), view: EntryView::Fitted, minutes };
    vec![
      e("", "", 10),
      e("32x32 movie/32x32 movie.mc", "max", 10),
      e("life/metapixel-galaxy.mc", "4,096", 10),
      e("16x16 movie/16x16 movie.mc", "max", 10),
      e("soup 1440 B3/S23", "1,024", 5),
    ]
  }
}

/// Fullscreen and the screensaver (ui/spec.html, Fullscreen and screensaver).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScreenSettings {
  /// the display fullscreen opens on, by name; `None`: the one the window is on
  pub display: Option<String>,
  /// the playlist; empty: the list as shipped
  pub playlist: Vec<Entry>,
  pub shuffle: bool,
}

impl ScreenSettings {
  /// The playlist as it plays: the list as shipped where none is set.
  pub fn entries(&self) -> Vec<Entry> {
    if self.playlist.is_empty() {
      Entry::shipped()
    } else {
      self.playlist.clone()
    }
  }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
  pub version: u32,
  pub recent: Vec<Recent>,
  pub patterns: BTreeMap<String, Notes>,
  pub board: Board,
  /// the folders of rules, looked in after the pattern's own folder
  pub rule_folders: Vec<PathBuf>,
  pub last_folder: Option<PathBuf>,
  pub pointer_off: bool,
  pub readout: ReadoutSettings,
  pub drawer: DrawerSettings,
  /// the folders of the drawer that are open
  pub open_folders: Vec<PathBuf>,
  /// the window as it was left: maximized, or its rectangle in pixels
  pub window: Option<(i32, i32, u32, u32, bool)>,
  pub light: LightSettings,
  pub scale: ScaleSettings,
  pub screen: ScreenSettings,
}

impl Default for Settings {
  fn default() -> Self {
    let (patterns, rules) = crate::patterns::known_folders();
    Settings {
      version: VERSION,
      recent: Vec::new(),
      patterns: BTreeMap::new(),
      board: Board::default(),
      rule_folders: rules,
      last_folder: None,
      pointer_off: false,
      readout: ReadoutSettings::default(),
      drawer: DrawerSettings { rules: true, folders: patterns },
      open_folders: Vec::new(),
      window: None,
      light: LightSettings::default(),
      scale: ScaleSettings::default(),
      screen: ScreenSettings::default(),
    }
  }
}

impl Settings {
  /// From the file's text; a file of another version, or none, gives the defaults.
  pub fn from_json(text: &str) -> Settings {
    match serde_json::from_str::<Settings>(text) {
      Ok(s) if s.version == VERSION => s,
      _ => Settings::default(),
    }
  }
  pub fn to_json(&self) -> String {
    serde_json::to_string_pretty(self).unwrap_or_default()
  }
  pub fn notes(&self, path: &str) -> Option<&Notes> {
    self.patterns.get(path)
  }
  pub fn notes_mut(&mut self, path: &str) -> &mut Notes {
    self.patterns.entry(path.to_string()).or_default()
  }
  /// A pattern opened: first in the recent list, which keeps twenty.
  pub fn opened(&mut self, path: PathBuf, rule: String) {
    self.recent.retain(|r| r.path != path);
    self.recent.insert(0, Recent { path, rule });
    self.recent.truncate(RECENT);
  }
}
