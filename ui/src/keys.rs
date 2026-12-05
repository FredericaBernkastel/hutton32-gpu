//! The keymap, as data: the registry's key table (ui/spec.html, Keys), exported from the
//! specification into `data/keys.json` and held equal to it by a test. An event and the place
//! the focus is in become an action's name here, and nowhere else; no key is written in code.
//!
//! A key is read by character where it is a letter and by place where it is punctuation (the
//! platform does that when it makes a [`Press`]): `O` is whichever key types `o`, `[` is the key
//! in that place on any layout.

use std::collections::BTreeMap;

use serde::Deserialize;

/// The key table as the specification exports it.
pub const TABLE: &str = include_str!("../data/keys.json");

/// One row of the key table.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct Row {
  pub action: String,
  pub label: String,
  #[serde(default)]
  pub key: Option<String>,
  #[serde(rename = "where")]
  pub place: String,
  pub group: String,
  pub item: String,
  pub icon: String,
}

impl Row {
  /// The menu the row is in: the group's name without its keys ("Light (L, then)" is "Light").
  pub fn menu(&self) -> &str {
    self.group.split(" (").next().unwrap_or(&self.group)
  }
  /// The key as a person reads it, `None` where the row is reached by name.
  pub fn key_label(&self) -> Option<&str> {
    self.key.as_deref()
  }
}

/// A key, as the platform hands it over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Key {
  /// a letter (lower case) or a punctuation key, by the character printed in its place on a US
  /// layout
  Char(char),
  Space,
  Enter,
  Escape,
  Tab,
  Backspace,
  Delete,
  Insert,
  Home,
  End,
  PageUp,
  PageDown,
  Left,
  Right,
  Up,
  Down,
  F(u8),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Mods {
  pub ctrl: bool,
  pub shift: bool,
  pub alt: bool,
}

impl Mods {
  pub const NONE: Mods = Mods { ctrl: false, shift: false, alt: false };
  pub const SHIFT: Mods = Mods { ctrl: false, shift: true, alt: false };
  pub const CTRL: Mods = Mods { ctrl: true, shift: false, alt: false };
}

/// A key pressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Press {
  pub key: Key,
  pub mods: Mods,
  /// Windows' own repeat of a held key
  pub repeat: bool,
}

impl Press {
  pub fn new(key: Key, mods: Mods) -> Press {
    Press { key, mods, repeat: false }
  }
  pub fn plain(key: Key) -> Press {
    Press::new(key, Mods::NONE)
  }
  pub fn ch(c: char) -> Press {
    Press::plain(Key::Char(c))
  }
}

/// A direction an arrow names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dir {
  Left,
  Right,
  Up,
  Down,
}

impl Dir {
  pub fn of(key: Key) -> Option<Dir> {
    match key {
      Key::Left => Some(Dir::Left),
      Key::Right => Some(Dir::Right),
      Key::Up => Some(Dir::Up),
      Key::Down => Some(Dir::Down),
      _ => None,
    }
  }
  /// the unit step: x right, y down
  pub fn step(self) -> (i64, i64) {
    match self {
      Dir::Left => (-1, 0),
      Dir::Right => (1, 0),
      Dir::Up => (0, -1),
      Dir::Down => (0, 1),
    }
  }
}

/// Where the focus is, as the key table's `where` column names places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
  Viewport,
  /// a panel or a list
  Panel,
  /// a text field: the palette's line
  Text,
  /// the settings window
  Settings,
}

/// A group of keys, opened by its first key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Group {
  Overlays,
  Visuals,
  Light,
  Panel,
  Keep,
  Recall,
}

impl Group {
  pub const ALL: [Group; 6] = [Group::Overlays, Group::Visuals, Group::Light, Group::Panel, Group::Keep, Group::Recall];
  /// the key that opens it
  pub fn letter(self) -> char {
    match self {
      Group::Overlays => 'o',
      Group::Visuals => 'f',
      Group::Light => 'l',
      Group::Panel => 'p',
      Group::Keep => 'm',
      Group::Recall => '\'',
    }
  }
  pub fn of_letter(c: char) -> Option<Group> {
    Group::ALL.into_iter().find(|g| g.letter() == c)
  }
  pub fn name(self) -> &'static str {
    match self {
      Group::Overlays => "Overlays",
      Group::Visuals => "Visuals",
      Group::Light => "Light",
      Group::Panel => "Panel",
      Group::Keep => "Keep this view as",
      Group::Recall => "Back to view",
    }
  }
  /// the place its keys work in: the two of views only over the universe
  fn viewport_only(self) -> bool {
    matches!(self, Group::Keep | Group::Recall)
  }
}

/// What a binding hands its action besides its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arg {
  None,
  Dir(Dir),
  Digit(u8),
}

/// A key or chord of the table, parsed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Chord {
  /// one key with its modifiers
  Single(Key, Mods, Arg),
  /// a group's first key, then this key
  Second(Group, Key, Arg),
  /// Alt, held
  HoldAlt,
}

/// An action found for a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit<'a> {
  pub action: &'a str,
  pub arg: Arg,
}

/// What a key did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome<'a> {
  /// an action, with what the key gave it
  Action(Hit<'a>),
  /// a group of keys opened: the keys panel shows its second keys
  Open(Group),
  /// the key means nothing here
  Nothing,
}

#[derive(Clone, Debug)]
struct Binding {
  row: usize,
  chord: Chord,
}

/// The keymap: the table and its parsed keys.
#[derive(Clone, Debug)]
pub struct Keymap {
  pub rows: Vec<Row>,
  bindings: Vec<Binding>,
}

fn key_word(w: &str) -> Option<Key> {
  Some(match w {
    "Space" => Key::Space,
    "Enter" => Key::Enter,
    "Esc" => Key::Escape,
    "Tab" => Key::Tab,
    "Home" => Key::Home,
    "End" => Key::End,
    "Delete" | "Del" => Key::Delete,
    "Backspace" => Key::Backspace,
    "Ins" => Key::Insert,
    "PgUp" => Key::PageUp,
    "PgDn" => Key::PageDown,
    "←" => Key::Left,
    "→" => Key::Right,
    "↑" => Key::Up,
    "↓" => Key::Down,
    w if w.len() > 1 && w.starts_with('F') && w[1..].chars().all(|c| c.is_ascii_digit()) => Key::F(w[1..].parse().ok()?),
    w if w.chars().count() == 1 => Key::Char(w.chars().next()?.to_ascii_lowercase()),
    _ => return None,
  })
}

fn parse_mods(s: &str) -> (Mods, &str) {
  let mut m = Mods::NONE;
  let mut rest = s;
  loop {
    if let Some(r) = rest.strip_prefix("Ctrl+") {
      m.ctrl = true;
      rest = r;
    } else if let Some(r) = rest.strip_prefix("Shift+") {
      m.shift = true;
      rest = r;
    } else if let Some(r) = rest.strip_prefix("Alt+") {
      m.alt = true;
      rest = r;
    } else {
      return (m, rest);
    }
  }
}

/// The chords a key column stands for; empty where it names none this module can read.
fn parse_key(text: &str) -> Vec<Chord> {
  let text = text.trim();
  if text == "Alt, held" {
    return vec![Chord::HoldAlt];
  }
  let (mods, rest) = parse_mods(text);
  let words: Vec<&str> = rest.split_whitespace().collect();
  // four arrows: one chord a direction
  if words.len() == 4 && words.iter().all(|w| matches!(*w, "←" | "↑" | "↓" | "→")) {
    return words.iter().filter_map(|w| key_word(w)).map(|k| Chord::Single(k, mods, Arg::Dir(Dir::of(k).unwrap()))).collect();
  }
  if words.len() == 2 && mods == Mods::NONE {
    let first = words[0].chars().next().map(|c| c.to_ascii_lowercase());
    if let Some(g) = first.filter(|_| words[0].chars().count() == 1).and_then(Group::of_letter) {
      // a range of digits: one chord a digit
      if words[1] == "1–9" || words[1] == "1-9" {
        return (1..=9u8).map(|d| Chord::Second(g, Key::Char((b'0' + d) as char), Arg::Digit(d))).collect();
      }
      if let Some(k) = key_word(words[1]) {
        let arg = match k {
          Key::Char(c) if c.is_ascii_digit() => Arg::Digit(c as u8 - b'0'),
          _ => Dir::of(k).map_or(Arg::None, Arg::Dir),
        };
        return vec![Chord::Second(g, k, arg)];
      }
    }
  }
  if words.len() == 1 {
    if let Some(k) = key_word(words[0]) {
      return vec![Chord::Single(k, mods, Arg::None)];
    }
  }
  Vec::new()
}

impl Default for Keymap {
  fn default() -> Self {
    Keymap::from_json(TABLE).expect("the key table exported from ui/spec.html")
  }
}

impl Keymap {
  pub fn from_json(text: &str) -> Result<Keymap, String> {
    let rows: Vec<Row> = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let mut bindings = Vec::new();
    for (i, r) in rows.iter().enumerate() {
      if let Some(k) = &r.key {
        let chords = parse_key(k);
        if chords.is_empty() {
          return Err(format!("the key of {} cannot be read: {k}", r.action));
        }
        bindings.extend(chords.into_iter().map(|chord| Binding { row: i, chord }));
      }
    }
    Ok(Keymap { rows, bindings })
  }

  pub fn row(&self, action: &str) -> Option<&Row> {
    self.rows.iter().find(|r| r.action == action)
  }

  /// The menus, in the order the top strip shows them, each with its rows in the table's order.
  pub fn menus(&self) -> Vec<(&str, Vec<&Row>)> {
    const ORDER: [&str; 11] = ["File", "Edit", "View", "Run", "Overlays", "Visuals", "Light", "Instruments", "Panel", "Window", "Palette and focus"];
    let mut by: BTreeMap<usize, (&str, Vec<&Row>)> = BTreeMap::new();
    for r in &self.rows {
      let m = r.menu();
      let at = ORDER.iter().position(|o| *o == m).unwrap_or(ORDER.len());
      by.entry(at).or_insert((m, Vec::new())).1.push(r);
    }
    by.into_values().collect()
  }

  fn applies(&self, row: &Row, place: Place) -> bool {
    match row.place.as_str() {
      "anywhere" => true,
      "anywhere but a text field" => place != Place::Text,
      "viewport" => place == Place::Viewport,
      "the settings window" => place == Place::Settings,
      _ => false,
    }
  }

  /// What `press` does with the focus at `place` and the group `open` (if one is open).
  ///
  /// In a text field only the field's own keys, Enter and Esc and the keys of `anywhere` with a
  /// modifier act; with a group open only its second keys do (and Esc, which the caller handles).
  pub fn lookup(&self, press: Press, place: Place, open: Option<Group>) -> Outcome<'_> {
    if let Some(g) = open {
      for b in &self.bindings {
        if let Chord::Second(bg, k, arg) = b.chord {
          if bg == g && k == press.key && !press.mods.ctrl {
            return Outcome::Action(Hit { action: &self.rows[b.row].action, arg });
          }
        }
      }
      return Outcome::Nothing;
    }
    // in a text field nothing fires but the field's own keys, Enter and Esc: only a chord with
    // Ctrl or Alt, or a function key, reaches the keymap
    if place == Place::Text && !press.mods.ctrl && !press.mods.alt && !matches!(press.key, Key::F(_)) {
      return Outcome::Nothing;
    }
    for b in &self.bindings {
      if let Chord::Single(k, m, arg) = b.chord {
        if k == press.key && m == press.mods {
          let row = &self.rows[b.row];
          if self.applies(row, place) {
            return Outcome::Action(Hit { action: &row.action, arg });
          }
        }
      }
    }
    // a group's first key: a letter without modifiers, out of a text field
    if let (Key::Char(c), Mods::NONE) = (press.key, press.mods) {
      if place != Place::Text {
        if let Some(g) = Group::of_letter(c) {
          if !g.viewport_only() || place == Place::Viewport {
            return Outcome::Open(g);
          }
        }
      }
    }
    Outcome::Nothing
  }

  /// The second keys of a group, as the keys panel shows them: the key, the action, its label.
  pub fn seconds(&self, g: Group) -> Vec<(Key, Arg, &Row)> {
    self
      .bindings
      .iter()
      .filter_map(|b| match b.chord {
        Chord::Second(bg, k, arg) if bg == g => Some((k, arg, &self.rows[b.row])),
        _ => None,
      })
      .collect()
  }

  /// Every single key that means something at `place`, as the keys panel shows them while Alt
  /// is held.
  pub fn singles(&self, place: Place) -> Vec<(Key, Mods, &Row)> {
    let mut v: Vec<(Key, Mods, &Row)> = self
      .bindings
      .iter()
      .filter_map(|b| match b.chord {
        Chord::Single(k, m, _) if self.applies(&self.rows[b.row], place) => Some((k, m, &self.rows[b.row])),
        _ => None,
      })
      .collect();
    v.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
    v
  }

  /// The row Alt held opens.
  pub fn hold_alt(&self) -> Option<&Row> {
    self.bindings.iter().find(|b| b.chord == Chord::HoldAlt).map(|b| &self.rows[b.row])
  }

  /// The key that opens group `g`'s rows, for a row reached through it.
  pub fn group_of(&self, action: &str) -> Option<Group> {
    self.bindings.iter().find_map(|b| match b.chord {
      Chord::Second(g, _, _) if self.rows[b.row].action == action => Some(g),
      _ => None,
    })
  }
}

/// A key as the keys panel and the menus print it.
pub fn key_name(k: Key) -> String {
  match k {
    Key::Char(' ') | Key::Space => "Space".into(),
    Key::Char(c) => c.to_ascii_uppercase().to_string(),
    Key::Enter => "Enter".into(),
    Key::Escape => "Esc".into(),
    Key::Tab => "Tab".into(),
    Key::Backspace => "Backspace".into(),
    Key::Delete => "Del".into(),
    Key::Insert => "Ins".into(),
    Key::Home => "Home".into(),
    Key::End => "End".into(),
    Key::PageUp => "PgUp".into(),
    Key::PageDown => "PgDn".into(),
    Key::Left => "←".into(),
    Key::Right => "→".into(),
    Key::Up => "↑".into(),
    Key::Down => "↓".into(),
    Key::F(n) => format!("F{n}"),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn every_key_of_the_table_is_read() {
    let k = Keymap::default();
    assert_eq!(k.lookup(Press::plain(Key::Space), Place::Viewport, None), Outcome::Action(Hit { action: "run.play", arg: Arg::None }));
    assert_eq!(k.lookup(Press::new(Key::Home, Mods::SHIFT), Place::Panel, None), Outcome::Action(Hit { action: "run.origin", arg: Arg::None }));
    assert_eq!(k.lookup(Press::ch('o'), Place::Viewport, None), Outcome::Open(Group::Overlays));
    assert_eq!(k.lookup(Press::ch('b'), Place::Viewport, Some(Group::Overlays)), Outcome::Action(Hit { action: "overlay.bbox", arg: Arg::None }));
    assert_eq!(k.lookup(Press::ch('3'), Place::Viewport, Some(Group::Keep)), Outcome::Action(Hit { action: "view.keep", arg: Arg::Digit(3) }));
    assert_eq!(k.lookup(Press::plain(Key::Left), Place::Viewport, None), Outcome::Action(Hit { action: "view.pan", arg: Arg::Dir(Dir::Left) }));
    assert_eq!(k.lookup(Press::plain(Key::Left), Place::Panel, None), Outcome::Nothing);
    assert_eq!(k.lookup(Press::ch('k'), Place::Text, None), Outcome::Nothing);
    assert_eq!(k.lookup(Press::new(Key::Char('k'), Mods::CTRL), Place::Text, None), Outcome::Action(Hit { action: "keys.palette", arg: Arg::None }));
    assert_eq!(k.lookup(Press::plain(Key::Up), Place::Panel, Some(Group::Panel)), Outcome::Action(Hit { action: "panel.max", arg: Arg::Dir(Dir::Up) }));
  }
}
