//! The settings window's pages, declared as data (ui/spec.html, Making it one's own: settings are
//! declared, not drawn): each setting a name, what it changes, a kind of field and its value. The
//! window's sections, its keys and the tests are made from the declarations.

use super::*;
use crate::settings::{Entry, EntryView};

/// A section of the settings window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Section {
  Light,
  Scale,
  Screen,
  Panel(PanelId),
}

impl Section {
  pub const ALL: [Section; 5] = [Section::Light, Section::Scale, Section::Screen, Section::Panel(PanelId::Readout), Section::Panel(PanelId::Drawer)];
  pub fn name(self) -> &'static str {
    match self {
      Section::Light => "Light",
      Section::Scale => "Scale",
      Section::Screen => "Fullscreen and screensaver",
      Section::Panel(p) => p.name(),
    }
  }
}

/// A field of a setting, with its value.
#[derive(Clone, Debug, PartialEq)]
pub enum Field {
  Switch(bool),
  Number {
    value: f32,
    min: f32,
    max: f32,
    step: f32,
    unit: &'static str,
  },
  /// a switch a state of the rule
  States(Vec<bool>),
  Choice {
    index: usize,
    options: Vec<String>,
  },
  Text(String),
  Button,
  /// a line that says something and changes nothing
  Note,
}

/// A setting as the window shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct Setting {
  pub name: String,
  pub about: String,
  pub field: Field,
  /// whether it can be changed now, and if not why
  pub enabled: Result<(), String>,
}

impl Setting {
  fn new(name: impl Into<String>, about: impl Into<String>, field: Field) -> Setting {
    Setting { name: name.into(), about: about.into(), field, enabled: Ok(()) }
  }
  fn unless(mut self, why: Option<&str>) -> Setting {
    if let Some(w) = why {
      self.enabled = Err(w.to_string());
    }
    self
  }
  /// A value a key at the field gives: Left or Right a step, Space or Enter the switch.
  pub fn step(&self, up: bool) -> Option<Value> {
    match &self.field {
      Field::Switch(_) => Some(Value::Bool(up)),
      Field::Number { value, min, max, step, .. } => Some(Value::Num((value + if up { *step } else { -*step }).clamp(*min, *max))),
      Field::Choice { index, options } => {
        let n = options.len().max(1);
        Some(Value::Index(if up { (index + 1) % n } else { (index + n - 1) % n }))
      }
      _ => None,
    }
  }
}

/// A value given to a setting.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
  Bool(bool),
  Num(f32),
  Index(usize),
  Text(String),
  /// a state's switch turned over
  Toggle(u8),
  /// a button pressed
  Press,
}

/// The fields an entry of the playlist has, and the first of the entries.
const ENTRY_FIELDS: usize = 5;
const SCREEN_FIRST: usize = 2;

impl App {
  /// A section's settings, as they are now.
  pub fn page(&self, s: Section) -> Vec<Setting> {
    let l = &self.settings.light;
    match s {
      Section::Light => {
        let hdr = self.levels().hdr;
        let no_hdr = (!hdr).then_some("HDR output is off");
        let states = self.doc.rule.states() as usize;
        vec![
          Setting::new(self.display.describe(), "", Field::Note),
          Setting::new("HDR output", "Which swapchain the window has; nothing at or under paper white changes appearance", Field::Switch(hdr))
            .unless((!self.display.hdr).then_some("the display is not in HDR")),
          Setting::new(
            "Paper white",
            "Everything that is not lit, together",
            Field::Number { value: self.paper(), min: light::PAPER.0, max: light::PAPER.1, step: light::PAPER_STEP, unit: "nits" },
          )
          .unless(no_hdr),
          Setting::new("Peak", "The ceiling of every lit thing", Field::Number { value: self.peak(), min: self.paper(), max: self.peak_max(), step: 50.0, unit: "nits" })
            .unless(no_hdr),
          Setting::new(
            "Mean limit",
            "The scale applied to a frame that is bright all over",
            Field::Number { value: l.mean, min: light::MEAN.0, max: light::MEAN.1, step: 50.0, unit: "nits" },
          ),
          Setting::new("Light what changed", "A cell glows five times as bright in the frame it changed", Field::Switch(l.afterglow)).unless(no_hdr),
          Setting::new(
            "Fall",
            "How long a cell that changed takes to fall back to paper white",
            Field::Number { value: l.fall, min: light::FALL.0, max: light::FALL.1, step: 0.05, unit: "s" },
          ),
          Setting::new("Which states glow", "Whether a cell that changes into a state glows", Field::States((0..states.min(256)).map(|s| self.glows(s as u8)).collect())),
          Setting::new(
            "Glow",
            "Line work, plates and numbers spread light onto what is around them; the cells never",
            Field::Number { value: l.glow, min: 0.0, max: light::GLOW_MAX, step: 0.2, unit: "×" },
          ),
          Setting::new("Sparks", "A cell that changed gives off a spark that drifts off it and fades", Field::Switch(l.sparks)),
          Setting::new(
            "Keep large areas from flashing",
            "Where a quarter of the viewport would flash more than three times a second, what changed is drawn at its own light",
            Field::Switch(l.flash_guard),
          ),
          Setting::new("Test card", "Steps from 100 to 1000 nits, and where the display clips", Field::Switch(self.card)),
        ]
      }
      Section::Scale => vec![
        Setting::new("The lattice", "Lines between the cells from eight pixels a cell, heavier every ten", Field::Switch(self.settings.scale.grid)),
        Setting::new("Each state's icon", "From sixteen pixels a cell, a cell of a rule that has icons is drawn with its state's icon", Field::Switch(self.settings.scale.icons)),
        Setting::new(
          "Blend the generations within a frame",
          "Up to 64 generations a frame on plain cells, a cell shows the states it held, each by the square root of its share",
          Field::Switch(self.settings.scale.blend),
        ),
      ],
      Section::Screen => {
        let sc = &self.settings.screen;
        let mut options = vec!["the one the window is on".to_string()];
        options.extend(self.display.all.iter().cloned());
        let index = sc.display.as_ref().and_then(|d| options.iter().position(|o| o == d)).unwrap_or(0);
        let mut v = vec![
          Setting::new("Display", "The display fullscreen and the screensaver open on", Field::Choice { index, options }),
          Setting::new("Shuffle", "The entries play in an order of chance, not in their own", Field::Switch(sc.shuffle)),
        ];
        let views: Vec<String> = EntryView::CHOICES.iter().map(|c| c.name()).collect();
        let entries = sc.entries();
        for (i, e) in entries.iter().enumerate() {
          let n = i + 1;
          v.push(Setting::new(
            format!("{n}: pattern"),
            "A path, in the library or anywhere, or a soup: soup 512 B3/S23 7; empty, the default preset",
            Field::Text(e.pattern.clone()),
          ));
          v.push(Setting::new(format!("{n}: speed"), "As the palette takes one: 4,096; 2^10 a frame; max; empty, the tick sixteen times a second", Field::Text(e.speed.clone())));
          v.push(Setting::new(
            format!("{n}: view"),
            "Fitted, following what moves, or a view kept for the pattern",
            Field::Choice { index: EntryView::CHOICES.iter().position(|c| *c == e.view).unwrap_or(0), options: views.clone() },
          ));
          v.push(Setting::new(
            format!("{n}: minutes"),
            "How long it plays, unless it settles first",
            Field::Number { value: e.minutes as f32, min: 1.0, max: 240.0, step: 1.0, unit: "min" },
          ));
          v.push(Setting::new(format!("{n}: remove"), "Take the entry off the list", Field::Button).unless((entries.len() <= 1).then_some("the list keeps one entry")));
        }
        v.push(Setting::new("Add the open pattern", "A new entry: the pattern on screen, at its speed, fitted, for ten minutes", Field::Button));
        v
      }
      Section::Panel(PanelId::Readout) => vec![
        Setting::new("The tick count beside the generation", "", Field::Switch(self.settings.readout.ticks)),
        Setting::new("The population in the pattern's line", "", Field::Switch(self.settings.readout.population)),
      ],
      Section::Panel(PanelId::Drawer) => vec![Setting::new("Each file's rule at the right", "", Field::Switch(self.settings.drawer.rules))],
    }
  }

  /// A setting given a value; a setting that cannot change now is left as it is.
  pub fn set(&mut self, s: Section, i: usize, v: Value) {
    let Some(setting) = self.page(s).get(i).cloned() else { return };
    if setting.enabled.is_err() {
      self.refuse(Refusal::Value { asked: setting.name.clone(), why: setting.enabled.err().unwrap_or_default() });
      return;
    }
    let num = |v: &Value| if let Value::Num(n) = v { Some(*n) } else { None };
    let on = |v: &Value| if let Value::Bool(b) = v { Some(*b) } else { None };
    self.chrome_dirty = true;
    match s {
      Section::Light => {
        let l = &mut self.settings.light;
        match (i, &v) {
          (1, _) => {
            if let Some(b) = on(&v) {
              l.hdr = b;
            }
          }
          (2, _) => {
            if let Some(n) = num(&v) {
              l.paper = Some(n.clamp(light::PAPER.0, light::PAPER.1));
            }
          }
          (3, _) => {
            if let Some(n) = num(&v) {
              l.peak = Some(n);
            }
          }
          (4, _) => {
            if let Some(n) = num(&v) {
              l.mean = n.clamp(light::MEAN.0, light::MEAN.1);
            }
          }
          (5, _) => {
            if let Some(b) = on(&v) {
              l.afterglow = b;
            }
          }
          (6, _) => {
            if let Some(n) = num(&v) {
              l.fall = ((n * 100.0).round() / 100.0).clamp(light::FALL.0, light::FALL.1);
            }
          }
          (7, Value::Toggle(st)) => {
            let rule = self.doc.rule.name().to_string();
            let d = l.dark_states.entry(rule.clone()).or_default();
            if let Some(p) = d.iter().position(|x| x == st) {
              d.remove(p);
            } else {
              d.push(*st);
              d.sort_unstable();
            }
            if d.is_empty() {
              l.dark_states.remove(&rule);
            }
          }
          (8, _) => {
            if let Some(n) = num(&v) {
              l.glow = ((n * 10.0).round() / 10.0).clamp(0.0, light::GLOW_MAX);
            }
          }
          (9, _) => {
            if let Some(b) = on(&v) {
              l.sparks = b;
            }
          }
          (10, _) => {
            if let Some(b) = on(&v) {
              l.flash_guard = b;
            }
          }
          (11, _) => {
            if let Some(b) = on(&v) {
              self.card = b;
            }
          }
          _ => {}
        }
      }
      Section::Scale => match (i, on(&v)) {
        (0, Some(b)) => self.settings.scale.grid = b,
        (1, Some(b)) => self.settings.scale.icons = b,
        (2, Some(b)) => {
          self.settings.scale.blend = b;
          self.session.set_blend(b);
        }
        _ => {}
      },
      Section::Screen => self.set_screen(i, v),
      Section::Panel(p) => {
        let Some(b) = on(&v) else { return };
        match (p, i) {
          (PanelId::Readout, 0) => self.settings.readout.ticks = b,
          (PanelId::Readout, 1) => self.settings.readout.population = b,
          (PanelId::Drawer, 0) => self.settings.drawer.rules = b,
          _ => {}
        }
      }
    }
  }

  fn set_screen(&mut self, i: usize, v: Value) {
    let page_len = self.page(Section::Screen).len();
    let sc = &mut self.settings.screen;
    if i == 0 {
      if let Value::Index(k) = v {
        sc.display = if k == 0 { None } else { self.display.all.get(k - 1).cloned() };
      }
      return;
    }
    if i == 1 {
      if let Value::Bool(b) = v {
        sc.shuffle = b;
      }
      return;
    }
    if i + 1 == page_len {
      // the open pattern, as an entry
      if sc.playlist.is_empty() {
        sc.playlist = sc.entries();
      }
      let pattern = match (&self.doc.soup, &self.doc.path) {
        (Some((side, seed)), _) => format!("soup {side} {} {seed}", self.doc.rule.name()),
        (None, Some(p)) => p.display().to_string(),
        _ => String::new(),
      };
      let speed = match self.asked {
        Asked::PerSecond(e) => values::group(1u64 << e),
        Asked::Stride(k) => format!("2^{k} a frame"),
        Asked::Max => "max".into(),
      };
      sc.playlist.push(Entry { pattern, speed, ..Entry::default() });
      return;
    }
    let (k, f) = ((i - SCREEN_FIRST) / ENTRY_FIELDS, (i - SCREEN_FIRST) % ENTRY_FIELDS);
    if sc.playlist.is_empty() {
      sc.playlist = sc.entries();
    }
    if f == 4 {
      if sc.playlist.len() > 1 && k < sc.playlist.len() {
        sc.playlist.remove(k);
      }
      return;
    }
    let Some(e) = sc.playlist.get_mut(k) else { return };
    match (f, v) {
      (0, Value::Text(t)) => e.pattern = t,
      (1, Value::Text(t)) => e.speed = t,
      (2, Value::Index(c)) => e.view = EntryView::CHOICES[c.min(EntryView::CHOICES.len() - 1)],
      (3, Value::Num(n)) => e.minutes = (n.round() as u32).clamp(1, 240),
      _ => {}
    }
  }
}
