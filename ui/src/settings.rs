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
