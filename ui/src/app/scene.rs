//! What the chrome draws, taken from the app at a build: everything that changes only when a
//! person does something. What changes by itself, every frame (the generation, the rates, the
//! population, how far a long step is), is not in it: those are [`Dynamic`], written into the
//! slots the chrome leaves by the program's own renderer, so that egui need not build while the
//! universe plays (ui/spec.html, How it is built and held: the toolkit, option A).

use super::*;
use crate::{
  keys::{key_name, Place},
  layout::TOOL_KINDS,
};

/// A row of a menu.
#[derive(Clone, Debug, PartialEq)]
pub struct MenuRow {
  pub action: String,
  pub label: String,
  pub icon: String,
  pub key: Option<String>,
  pub enabled: Result<(), String>,
  /// a switch, and where it stands
  pub on: Option<bool>,
}

/// A tool of the strip.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
  pub kind: usize,
  pub action: String,
  pub label: String,
  pub icon: String,
  pub key: Option<String>,
  pub on: Option<bool>,
  pub enabled: Result<(), String>,
}

/// A key on the keys panel.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyCap {
  pub key: String,
  pub label: String,
  pub icon: String,
}

/// A row of the drawer, with what the library knows of its file.
#[derive(Clone, Debug, PartialEq)]
pub struct DrawerLine {
  pub row: DrawerRow,
  pub rule: Option<String>,
  pub size: Option<(u64, u64)>,
  pub population: Option<u64>,
  /// the pattern that is open
  pub current: bool,
}

/// The readout's words: the state line and the pattern's line, without their numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadoutWords {
  /// before the speed had: "playing · 64 gen/s asked"
  pub state: String,
  /// after it: what else is in force
  pub extras: Vec<String>,
  pub ticks: bool,
  pub pattern: String,
  pub population: bool,
  /// the run so far, for the last step
  pub run: Vec<String>,
  /// how the CPU and the GPU compute the rule, as the engine chose: "Hutton32b · CPU: network, 317 gates · GPU: LUT"
  pub forms: String,
}

/// How each platform computes a rule, as the engine chose it (`Rule::forms`): its network with its gates, its LUT, or
/// its rule tree. Of the running universe's rule (`Universe::rule`), which carries a choice the configuration forced.
pub fn forms_words(rule: &ghl::Rule) -> String {
  let one = |f: ghl::rule::Form| match f {
    ghl::rule::Form::Network { gates } => format!("network, {} gates", values::group(gates as u64)),
    ghl::rule::Form::Lut => "LUT".to_string(),
    ghl::rule::Form::RuleTree => "rule tree".to_string(),
  };
  let f = rule.forms();
  format!("{} · CPU: {} · GPU: {}", rule.name(), one(f.cpu), one(f.gpu))
}

/// Everything the chrome draws, at a build.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
  pub size: Vec2,
  pub scale: f32,
  pub layout: Layout,
  pub title: String,
  pub menus: Vec<(String, Vec<MenuRow>)>,
  pub tools: Vec<Tool>,
  pub focus: Focus,
  pub readout: ReadoutWords,
  pub drawer: Vec<DrawerLine>,
  pub drawer_selected: usize,
  pub drawer_filter: String,
  pub drawer_typing: bool,
  pub drawer_rules: bool,
  pub drawer_sort: u8,
  pub drawer_ready: bool,
  /// the panels whose buttons show
  pub buttons: Vec<PanelId>,
  pub chains: Vec<(PanelId, PanelId, Pos2, bool)>,
  pub seams: Vec<Seam>,
  pub palette: Option<(String, String, Vec<PaletteRow>, usize)>,
  pub keys_panel: Option<(String, Vec<KeyCap>)>,
  pub message: Option<(String, bool)>,
  pub hints: Option<String>,
  pub pointer_off: bool,
  pub settings: Option<SettingsScene>,
  pub moving: Option<PanelId>,
  pub linking: bool,
  /// the lamps of the closed panels
  pub closed: Vec<PanelId>,
  /// nothing but the universe
  pub clean: bool,
  /// in the clean view, the last key's name and how strong it still is
  pub key_shown: Option<(String, f32)>,
  /// the screensaver's entry's name, fading
  pub saver_name: Option<(String, f32)>,
  /// the test card's labels: where each is in points, and what it says
  pub card: Vec<(egui::Rect, String)>,
}

/// The settings window as drawn: the section shown, the setting focused, every section's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct SettingsScene {
  pub section: pages::Section,
  pub focused: usize,
  pub sub: usize,
  pub typing: Option<String>,
  pub sections: Vec<(pages::Section, Vec<pages::Setting>)>,
}

/// A slot the chrome leaves for a number that changes by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Slot {
  Generation,
  Ticks,
  Had,
  Fps,
  Population,
  Engine,
  Progress,
  RunTime,
  /// the state of the cell under the cursor
  Cursor,
}

/// What the renderer writes at every frame: the slots' texts, and where an empty view's
/// pattern is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dynamic {
  pub slots: Vec<(Slot, String)>,
  pub lost: Option<String>,
  /// the cell cursor's rectangle, in device pixels, and the rulers' cells
  pub cursor: Option<[f32; 4]>,
}

impl Dynamic {
  pub fn get(&self, s: Slot) -> Option<&str> {
    self.slots.iter().find(|x| x.0 == s).map(|x| x.1.as_str())
  }
}

fn engine_name(k: EngineKind) -> &'static str {
  k.name()
}

impl App {
  /// The speed asked, as the state line says it.
  pub fn asked_words(&self) -> String {
    match self.asked {
      Asked::PerSecond(e) => format!("{} gen/s asked", values::group(1u64 << e)),
      Asked::Max => "max".into(),
      Asked::Stride(k) => format!("2^{k} a frame"),
    }
  }

  /// The readout's words now.
  pub fn readout_words(&self) -> ReadoutWords {
    let st = self.session.status();
    let mut state = format!(
      "{} · {}",
      if st.running {
        "playing"
      } else if self.long.is_some() {
        "stepping"
      } else {
        "paused"
      },
      self.asked_words()
    );
    if self.asked == Asked::Max {
      state.push_str(" ·");
    }
    let mut extras = Vec::new();
    match &st.gpu {
      ghl::live::GpuState::Compiling => extras.push("GPU kernels compiling".to_string()),
      ghl::live::GpuState::Ready { seconds } if self.now - self.started < 10.0 => extras.push(format!("GPU ready in {seconds:.2} s")),
      ghl::live::GpuState::Failed(why) => extras.push(format!("no GPU: {why}")),
      _ => {}
    }
    if self.follow.is_some() {
      extras.push("following".into());
    }
    if let Some((x, y)) = self.cursor {
      extras.push(format!("cursor {x},{y}"));
    }
    if let Some(n) = self.blend_note {
      extras.push(n.to_string());
    }
    if self.settings.light.flash_guard && self.flash.engaged(self.now) {
      extras.push("what changed is held at its own light: a large area would flash".into());
    }
    let d = &self.doc;
    let gain = if self.gain > 0 && !matches!(self.view.scale, Scale::Px(_)) { format!(" ×{}", values::group(1u64 << self.gain.min(62))) } else { String::new() };
    let pattern = format!(
      "{} · {} × {} cells · {}, {} states · {}{gain}",
      d.name,
      values::group(d.size.0),
      values::group(d.size.1),
      d.rule.name(),
      d.rule.states(),
      self.view.scale.describe()
    );
    let mut run = vec![format!("held by the {} since {:.1} s", engine_name(self.holder.0), (self.holder.1 - self.started).max(0.0)), format!("asked: {}", self.asked_words())];
    if let Some((side, seed)) = d.soup {
      run.push(format!("soup of {side} cells a side, seed {seed}"));
    }
    ReadoutWords { state, extras, ticks: d.tick.is_some() && self.settings.readout.ticks, pattern, population: self.settings.readout.population, run, forms: self.forms.clone() }
  }

  /// The menus: one a group of the key table, every action a row.
  pub fn menus(&self) -> Vec<(String, Vec<MenuRow>)> {
    self
      .keymap
      .menus()
      .into_iter()
      .map(|(name, rows)| {
        let rows = rows
          .into_iter()
          .map(|r| MenuRow { action: r.action.clone(), label: r.label.clone(), icon: r.icon.clone(), key: r.key.clone(), enabled: self.can(&r.action), on: self.switch(&r.action) })
          .collect();
        (name.to_string(), rows)
      })
      .collect()
  }

  /// Where a switch stands; `None` for an action that is not one.
  pub fn switch(&self, action: &str) -> Option<bool> {
    Some(match action {
      "run.play" => self.session.status().running,
      "view.cursor" => self.cursor.is_some(),
      "view.follow" => self.follow.is_some(),
      "frame.left" => self.layout.panel(PanelId::Drawer).is_some_and(|b| matches!(b.shown, Shown::Open | Shown::Min | Shown::Max)),
      "keys.hints" => self.hints.is_some(),
      "keys.pointer" => self.settings.pointer_off,
      "full.toggle" => self.fullscreen,
      "full.clean" => self.clean,
      "full.saver" => self.saver.is_some(),
      "run.max" => self.asked == Asked::Max,
      "light.hdr" => self.levels().hdr,
      "light.activity" => self.settings.light.afterglow,
      "light.sparks" => self.settings.light.sparks,
      "light.card" => self.card,
      "light.flash" => self.settings.light.flash_guard,
      _ => return None,
    })
  }

  /// The tools in the strip, a kind at a time as there is room.
  pub fn tools(&self) -> Vec<Tool> {
    let mut v = Vec::new();
    for (k, (_, actions)) in TOOL_KINDS.iter().enumerate().take(self.layout.strip.tool_kinds) {
      for a in actions.iter() {
        let Some(r) = self.keymap.row(a) else { continue };
        let playing = *a == "run.play" && self.session.status().running;
        v.push(Tool {
          kind: k,
          action: r.action.clone(),
          label: r.label.clone(),
          icon: if playing { "pause".into() } else { r.icon.clone() },
          key: r.key.clone(),
          on: if *a == "run.play" { None } else { self.switch(a) },
          enabled: self.can(a),
        });
      }
    }
    v
  }

  /// The keys panel: a group's second keys while it is open, else while Alt is held the keys
  /// of the place the focus is in.
  pub fn keys_panel(&self) -> Option<(String, Vec<KeyCap>)> {
    if let Some(g) = self.group {
      let caps = self.keymap.seconds(g).into_iter().map(|(k, _, r)| KeyCap { key: key_name(k), label: r.label.clone(), icon: r.icon.clone() }).collect();
      return Some((format!("{}, then:", g.name()), caps));
    }
    if self.alt {
      let place = self.place();
      let mut caps: Vec<KeyCap> = self
        .keymap
        .singles(place)
        .into_iter()
        .map(|(k, m, r)| {
          let mut key = key_name(k);
          if m.shift {
            key = format!("Shift+{key}");
          }
          if m.ctrl {
            key = format!("Ctrl+{key}");
          }
          KeyCap { key, label: r.label.clone(), icon: r.icon.clone() }
        })
        .collect();
      for g in Group::ALL {
        if place != Place::Text {
          caps.push(KeyCap { key: key_name(Key::Char(g.letter())), label: format!("{}…", g.name()), icon: String::new() });
        }
      }
      let where_ = match place {
        Place::Viewport => "the viewport",
        Place::Panel => "a panel",
        Place::Text => "a text field",
        Place::Settings => "the settings window",
      };
      return Some((format!("Keys for where the focus is: {where_}"), caps));
    }
    None
  }

  /// The scene the chrome is built from.
  pub fn scene(&self) -> Scene {
    let step = self.drawer_step();
    let current = self.doc.path.clone();
    let drawer = self
      .drawer_rows(step)
      .into_iter()
      .map(|row| {
        let h = self.library.headers.get(&row.path);
        DrawerLine {
          rule: h.and_then(|h| h.rule.clone()),
          size: h.and_then(|h| h.size),
          population: h.and_then(|h| h.population),
          current: current.as_ref() == Some(&row.path),
          row,
        }
      })
      .collect();
    let palette = self.palette.as_ref().map(|p| {
      let prompt = match &p.mode {
        palette::Mode::Commands => "Find a command".to_string(),
        palette::Mode::Value { action, ask } => format!("{}: {}", self.keymap.row(action).map_or(action.as_str(), |r| r.label.trim_end_matches('…')), ask.prompt()),
      };
      (prompt, p.text.clone(), self.palette_rows(), p.selected)
    });
    let message = self.message.as_ref().map(|m| (m.text(), matches!(m, Message::Refusal(_))));
    let settings = self.settings_window.as_ref().map(|w| SettingsScene {
      section: w.section,
      focused: w.focused,
      sub: w.sub,
      typing: w.typing.clone(),
      sections: pages::Section::ALL.iter().map(|&p| (p, self.page(p))).collect(),
    });
    let card = if self.card {
      let f = self.layout.free;
      let s = self.scale;
      light::card((f.min.x * s, f.min.y * s, f.width() * s, f.height() * s))
        .into_iter()
        .filter(|p| p.label)
        .map(|p| (egui::Rect::from_min_size(pos2(p.rect[0] / s, p.rect[1] / s), vec2(p.rect[2] / s, p.rect[3] / s)), format!("{} nits", values::group(p.nits as u64))))
        .collect()
    } else {
      Vec::new()
    };
    Scene {
      size: self.size,
      scale: self.scale,
      layout: self.layout.clone(),
      title: self.doc.name.clone(),
      menus: self.menus(),
      tools: self.tools(),
      focus: self.focus,
      readout: self.readout_words(),
      drawer,
      drawer_selected: self.library.selected,
      drawer_filter: self.library.filter.clone(),
      drawer_typing: self.library.typing,
      drawer_rules: self.settings.drawer.rules,
      drawer_sort: self.library.sort,
      drawer_ready: self.library_ready(),
      buttons: PanelId::ALL.into_iter().filter(|&p| self.buttons_shown(p)).collect(),
      chains: if self.settings.pointer_off { Vec::new() } else { self.chains() },
      seams: self.drag.as_ref().map(|d| d.seams.clone()).unwrap_or_default(),
      palette,
      keys_panel: self.keys_panel(),
      message,
      hints: self.hints.clone(),
      pointer_off: self.settings.pointer_off,
      settings,
      moving: self.moving.as_ref().map(|m| m.0),
      linking: self.linking,
      closed: self.layout.panels.iter().filter(|b| b.shown == Shown::Closed).map(|b| b.id).collect(),
      clean: self.clean,
      key_shown: self.key_shown.as_ref().map(|(k, t)| (k.clone(), (1.0 - (self.now - t) / saver::KEY_SHOWN).clamp(0.0, 1.0) as f32)),
      saver_name: self.saver_name(),
      card,
    }
  }

  /// What the renderer writes at this frame: the readout's numbers from the frame it is drawn
  /// over and the status of that moment.
  pub fn dynamic(&self, frame: &Frame, st: &Status) -> Dynamic {
    let mut slots = vec![(Slot::Generation, values::group(frame.generation))];
    if let Some(t) = self.doc.tick {
      let since = frame.generation.saturating_sub(st.origin);
      slots.push((Slot::Ticks, format!("{} ticks + {}", values::group(since / t), since % t)));
    }
    slots.push((Slot::Had, format!("{} had", values::rate(st.rate))));
    slots.push((Slot::Fps, format!("{:.0} fps", st.frame_rate)));
    slots.push((Slot::Population, format!("population {}", values::group(st.population))));
    slots.push((Slot::Engine, st.engine.map_or(String::new(), |e| e.name().to_string())));
    slots.push((Slot::RunTime, format!("{:.1} s since the start", (self.now - self.started).max(0.0))));
    if let (Some(c), Some((at, s))) = (self.cursor, self.under_cursor) {
      if c == at {
        slots.push((Slot::Cursor, format!("state {s}")));
      }
    }
    if let Some(Message::Work { done, total, .. }) = &self.message {
      if *total > 0 {
        slots.push((Slot::Progress, format!("{} of {}", values::group(*done), values::group(*total))));
      }
    }
    let (w, h) = self.viewport_px();
    let cursor = self.cursor.map(|(x, y)| {
      let (px, py) = self.view.pixel_of(w, h, x, y);
      let c = (1.0 / self.view.scale.cells_per_px()).max(1.0);
      [(px - c / 2.0) as f32, (py - c / 2.0) as f32, c as f32, c as f32]
    });
    Dynamic { slots, lost: self.lost(), cursor }
  }
}
