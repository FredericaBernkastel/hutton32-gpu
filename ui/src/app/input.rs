//! Keys and characters: where a key goes given what is open, the palette's line, hint letters,
//! the focus going round (ui/spec.html, Anatomy: Getting about; Palette and keys).

use super::*;
use crate::keys::{Mods, Outcome, Place};

/// Hint labels for `n` controls: single letters while they last, then pairs.
pub fn hint_labels(n: usize) -> Vec<String> {
  const L: &[u8] = b"asdfgjklqwertyuiopzxcvbnm";
  if n <= L.len() {
    return L[..n].iter().map(|&c| (c as char).to_string()).collect();
  }
  let mut v = Vec::with_capacity(n);
  'outer: for &a in L {
    for &b in L {
      v.push(format!("{}{}", a as char, b as char));
      if v.len() == n {
        break 'outer;
      }
    }
  }
  v
}

impl App {
  /// The place the keys go to, as the key table names places.
  pub fn place(&self) -> Place {
    if self.palette.is_some() || self.library.typing || self.settings_window.as_ref().is_some_and(|w| w.typing.is_some()) {
      Place::Text
    } else if self.settings_window.is_some() {
      Place::Settings
    } else {
      match self.focus {
        Focus::Universe => Place::Viewport,
        Focus::Panel(_) => Place::Panel,
      }
    }
  }

  pub(super) fn key(&mut self, p: Press) {
    if p.key == Key::Escape && p.mods == Mods::NONE {
      self.escape();
      return;
    }
    if p.key == Key::Enter && p.mods == Mods::CTRL && self.settings_window.is_some() {
      self.setting(SettingCmd::Close(true));
      return;
    }
    if self.moving.is_some() && self.move_key(p) {
      return;
    }
    if self.linking {
      self.linking = false;
      self.chrome_dirty = true;
      if let Some(d) = Dir::of(p.key) {
        self.link_side(d);
      }
      return;
    }
    if self.hints.is_some() {
      if let (Key::Char(c), false) = (p.key, p.mods.ctrl || p.mods.alt) {
        if c.is_ascii_alphabetic() {
          self.hint_letter(c);
          return;
        }
      }
    }
    if self.palette.is_some() && self.palette_key(p) {
      return;
    }
    if self.library.typing && self.drawer_key(p) {
      return;
    }
    if self.settings_window.is_some() && self.settings_key(p) {
      return;
    }
    if self.focus == Focus::Panel(PanelId::Drawer) && self.palette.is_none() && self.group.is_none() && self.drawer_nav(p) {
      return;
    }
    let place = self.place();
    let open = self.group;
    let found = match self.keymap.lookup(p, place, open) {
      Outcome::Action(hit) => Some((hit.action.to_string(), hit.arg)),
      Outcome::Open(g) => {
        self.group = Some(g);
        self.chrome_dirty = true;
        None
      }
      Outcome::Nothing => {
        if self.group.take().is_some() {
          self.chrome_dirty = true;
        }
        None
      }
    };
    if let Some((a, arg)) = found {
      self.group = None;
      // a held arrow moves by time: Windows' own repeat of it is not a press
      if p.repeat && Dir::of(p.key).is_some() {
        return;
      }
      // in the clean view a key does what it does, and its name shows for a second
      if self.clean && self.saver.is_none() && a != "full.clean" {
        let label = self.keymap.row(&a).map_or(a.clone(), |r| r.label.trim_end_matches('…').to_string());
        self.key_shown = Some((label, self.now));
      }
      self.apply(Command::Act(a, arg));
    }
  }

  /// Esc backs out of the innermost thing that is open. It never quits.
  pub fn escape(&mut self) {
    self.chrome_dirty = true;
    if self.group.take().is_some() || std::mem::take(&mut self.linking) {
      return;
    }
    if let Some(d) = &mut self.drag {
      if !d.cancelled {
        d.cancelled = true;
        self.settings.board = d.board.clone();
        self.relayout();
        return;
      }
    }
    if let Some((_, before)) = self.moving.take() {
      self.settings.board = before;
      self.relayout();
      return;
    }
    if self.palette.take().is_some() {
      return;
    }
    if self.hints.take().is_some() {
      return;
    }
    if self.library.typing {
      self.library.typing = false;
      return;
    }
    if let Some(w) = &mut self.settings_window {
      // typing into a field stops, and the field keeps what it had
      if w.typing.take().is_some() {
        return;
      }
      self.setting(SettingCmd::Close(false));
      return;
    }
    if let Some(o) = &self.opening {
      o.job.progress.stop();
      self.opening = None;
      self.message = Some(Message::Note("Opening stopped; the universe on screen is unchanged.".into()));
      return;
    }
    if self.long.is_some() {
      self.pause_long();
      return;
    }
    if self.saver.is_some() {
      self.stop_saver();
      return;
    }
    if self.clean {
      self.set_clean(false);
      return;
    }
    if self.message.take().is_some() {
      return;
    }
    if self.cursor.is_some() && self.follow.is_none() {
      self.cursor = None;
    }
  }

  pub(super) fn text(&mut self, t: &str) {
    let t: String = t.chars().filter(|c| !c.is_control()).collect();
    if t.is_empty() {
      return;
    }
    if let Some(p) = &mut self.palette {
      p.text.push_str(&t);
      p.selected = 0;
      self.chrome_dirty = true;
    } else if self.library.typing {
      self.library.filter.push_str(&t);
      self.library.selected = 0;
      self.chrome_dirty = true;
    } else if let Some(typed) = self.settings_window.as_mut().and_then(|w| w.typing.as_mut()) {
      typed.push_str(&t);
      self.chrome_dirty = true;
    }
  }

  fn hint_letter(&mut self, c: char) {
    let typed = format!("{}{}", self.hints.clone().unwrap_or_default(), c);
    let labels = hint_labels(self.controls.len());
    if let Some(i) = labels.iter().position(|l| *l == typed) {
      self.apply(Command::Control(i));
    } else if labels.iter().any(|l| l.starts_with(&typed)) {
      self.hints = Some(typed);
    } else {
      self.hints = Some(String::new());
    }
    self.chrome_dirty = true;
  }

  /// The regions the focus goes round: the universe, then the panels on the board in its order.
  pub fn regions(&self) -> Vec<Focus> {
    let mut v = vec![Focus::Universe];
    for b in &self.layout.panels {
      if matches!(b.shown, Shown::Open | Shown::Min | Shown::Max) {
        v.push(Focus::Panel(b.id));
      }
    }
    v
  }

  pub(super) fn cycle_focus(&mut self, forward: bool) {
    let r = self.regions();
    let i = r.iter().position(|f| *f == self.focus).unwrap_or(0);
    let n = r.len();
    self.focus = r[if forward { (i + 1) % n } else { (i + n - 1) % n }];
    self.library.typing = false;
    self.chrome_dirty = true;
  }

  // ---- the palette ------------------------------------------------------------------------

  /// What an action asks for before it runs, if anything.
  pub fn asks(action: &str) -> Option<Ask> {
    Some(match action {
      "run.set-tick" | "run.step-n" | "run.goto" => Ask::Count,
      "run.stride" => Ask::Stride,
      "view.goto" => Ask::Cell,
      "file.open" => Ask::Path,
      "file.rule" => Ask::Rule,
      "file.soup" => Ask::Soup,
      "file.recent" => Ask::Recent,
      "light.peak" | "light.limit" => Ask::Nits,
      "light.glow" => Ask::Glow,
      "light.states" => Ask::States,
      "view.scale" => Ask::Scale,
      _ => return None,
    })
  }

  /// The palette's rows as they are now: commands that match, or the value's completions.
  pub fn palette_rows(&self) -> Vec<PaletteRow> {
    let Some(p) = &self.palette else { return Vec::new() };
    match &p.mode {
      palette::Mode::Commands => {
        let mut rows: Vec<(u32, usize, PaletteRow)> = self
          .keymap
          .rows
          .iter()
          .enumerate()
          .filter_map(|(i, r)| {
            let s = palette::score(&p.text, &r.label)?;
            let first = p.first.iter().position(|a| *a == r.action).map_or(0, |_| 0);
            let s = if p.first.contains(&r.action) { first as u32 } else { s + 100 };
            Some((s, i, PaletteRow { label: r.label.clone(), key: r.key.clone(), icon: r.icon.clone(), action: Some(r.action.clone()), value: None, enabled: self.can(&r.action) }))
          })
          .collect();
        rows.sort_by_key(|(s, i, _)| (*s, *i));
        rows.into_iter().map(|r| r.2).collect()
      }
      palette::Mode::Value { ask, .. } => self
        .completions(*ask, &p.text)
        .into_iter()
        .map(|(label, value)| PaletteRow { label, key: None, icon: String::new(), action: None, value: Some(value), enabled: Ok(()) })
        .collect(),
    }
  }

  fn completions(&self, ask: Ask, text: &str) -> Vec<(String, String)> {
    match ask {
      Ask::Path => crate::files::complete(text).into_iter().take(200).map(|c| (c.clone(), c)).collect(),
      Ask::Rule => {
        let t = text.trim().to_lowercase();
        let mut v: Vec<String> = patterns::NAMED.iter().map(|s| s.to_string()).collect();
        for d in &self.settings.rule_folders {
          for e in crate::files::list(d) {
            if matches!(patterns::kind(&e.path).0, patterns::Kind::Rule) {
              if let Some(stem) = e.path.file_stem() {
                v.push(stem.to_string_lossy().into_owned());
              }
            }
          }
        }
        v.sort();
        v.dedup();
        v.into_iter().filter(|n| n.to_lowercase().starts_with(&t)).take(200).map(|n| (n.clone(), n)).collect()
      }
      Ask::Recent => self
        .settings
        .recent
        .iter()
        .enumerate()
        .filter(|(_, r)| palette::score(text, &r.path.display().to_string()).is_some())
        .map(|(i, r)| {
          let gone = if crate::files::exists(&r.path) { "" } else { " (no longer on the disk)" };
          (format!("{}  ·  {}{gone}", r.path.display(), r.rule), i.to_string())
        })
        .collect(),
      _ => Vec::new(),
    }
  }

  /// Open the palette for an action's value.
  pub(super) fn ask(&mut self, action: &str, ask: Ask) {
    let text = match ask {
      Ask::Path => self.settings.last_folder.as_ref().map(|f| format!("{}\\", f.display())).unwrap_or_default(),
      _ => String::new(),
    };
    self.palette = Some(Palette::value(action, ask, text));
    self.chrome_dirty = true;
  }

  fn palette_key(&mut self, p: Press) -> bool {
    let Some(pal) = self.palette.clone() else { return false };
    let rows = self.palette_rows();
    match (p.key, p.mods.ctrl) {
      (Key::Up, false) => {
        if let Some(q) = &mut self.palette {
          q.selected = q.selected.saturating_sub(1);
        }
      }
      (Key::Down, false) => {
        if let Some(q) = &mut self.palette {
          q.selected = (q.selected + 1).min(rows.len().saturating_sub(1));
        }
      }
      (Key::Backspace, false) => {
        if let Some(q) = &mut self.palette {
          q.text.pop();
          q.selected = 0;
        }
      }
      (Key::Tab, false) => {
        // completion: the chosen row, or what all rows share
        if let palette::Mode::Value { .. } = pal.mode {
          let vals: Vec<String> = rows.iter().filter_map(|r| r.value.clone()).collect();
          let pick = rows.get(pal.selected).and_then(|r| r.value.clone()).filter(|_| vals.len() == 1 || pal.selected > 0).unwrap_or_else(|| palette::common_prefix(&vals));
          if let Some(q) = &mut self.palette {
            if !pick.is_empty() && !matches!(q.mode, palette::Mode::Value { ask: Ask::Recent, .. }) {
              q.text = pick;
              q.selected = 0;
            }
          }
        }
      }
      (Key::Enter, false) => self.palette_enter(),
      // Ctrl+O again on a path: Windows' own dialog
      (Key::Char('o'), true) if matches!(pal.mode, palette::Mode::Value { ask: Ask::Path, .. }) => {
        self.palette = None;
        self.requests.push(Request::FileDialog(self.settings.last_folder.clone()));
      }
      // the field's own keys and every other key without a modifier stay in the field
      (_, false) if !p.mods.alt && !matches!(p.key, Key::F(_)) => {}
      _ => return false,
    }
    self.chrome_dirty = true;
    true
  }

  /// Enter in the palette: the chosen command runs, or the value is given.
  pub(super) fn palette_enter(&mut self) {
    let Some(pal) = self.palette.clone() else { return };
    let rows = self.palette_rows();
    self.chrome_dirty = true;
    match pal.mode {
      palette::Mode::Commands => {
        let Some(row) = rows.get(pal.selected).or(rows.first()).cloned() else { return };
        let action = row.action.unwrap_or_default();
        self.palette = None;
        match Self::asks(&action) {
          Some(ask) if Self::later(&action).is_none() => self.ask(&action, ask),
          _ => self.apply(Command::Act(action, Arg::None)),
        }
      }
      palette::Mode::Value { action, ask } => {
        let chosen = rows.get(pal.selected).and_then(|r| r.value.clone());
        let text = match ask {
          // a folder chosen: into it, and the palette stays
          Ask::Path => {
            let t = if pal.selected > 0 || (pal.text.is_empty() && chosen.is_some()) { chosen.clone().unwrap_or(pal.text.clone()) } else { pal.text.clone() };
            if crate::files::is_dir(&crate::files::expand(&t)) && !t.is_empty() {
              if let Some(q) = &mut self.palette {
                q.text = if t.ends_with('\\') || t.ends_with('/') { t } else { format!("{t}\\") };
                q.selected = 0;
              }
              return;
            }
            t
          }
          Ask::Recent | Ask::Rule if pal.text.trim().is_empty() || pal.selected > 0 => chosen.unwrap_or(pal.text.clone()),
          Ask::Recent => chosen.unwrap_or(pal.text.clone()),
          _ => pal.text.clone(),
        };
        self.palette = None;
        self.apply(Command::Value(action, text));
      }
    }
  }
}

/// A row of the palette.
#[derive(Clone, Debug, PartialEq)]
pub struct PaletteRow {
  pub label: String,
  pub key: Option<String>,
  pub icon: String,
  /// the action it runs (commands), or the value it gives (completions)
  pub action: Option<String>,
  pub value: Option<String>,
  pub enabled: Result<(), String>,
}
