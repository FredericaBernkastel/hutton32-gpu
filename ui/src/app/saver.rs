//! Fullscreen's two further steps (ui/spec.html, Fullscreen and screensaver): the clean view,
//! which keeps only the universe, and the screensaver, which plays a list by itself and moves on
//! from a universe in which nothing happens any more.

use std::collections::HashMap;

use super::*;
use crate::settings::{Entry, EntryView};

/// How long a universe may repeat itself before the screensaver moves on, in seconds.
pub const SETTLE: f64 = 10.0;
/// How long the entry's name shows, and how long a key's name shows in the clean view.
pub const NAME_SHOWN: f64 = 5.0;
pub const KEY_SHOWN: f64 = 1.0;
/// How often the screensaver looks at the population and the box.
const SAMPLE: f64 = 0.25;

/// What the screensaver watches of a universe: its population and the box of its live cells.
type Seen = (u64, Option<(i64, i64, u64, u64)>);

/// What was on screen before the screensaver, to come back to.
#[derive(Clone, Debug)]
pub struct Before {
  pub path: Option<PathBuf>,
  pub soup: Option<(u32, u64, String)>,
  pub view: ViewState,
  pub asked: Asked,
  pub playing: bool,
  pub fullscreen: bool,
  pub clean: bool,
}

/// The screensaver, playing.
#[derive(Clone, Debug)]
pub struct Saver {
  pub entries: Vec<Entry>,
  /// the entries' order, and the one playing
  pub order: Vec<usize>,
  pub at: usize,
  pub started: f64,
  /// the entry's view and speed are set: its pattern is open
  pub applied: bool,
  /// the population and the box seen, each with when it was first seen; and when the last new one was
  seen: HashMap<Seen, f64>,
  pub last_new: f64,
  last_sample: f64,
  pub before: Before,
  /// started by Windows: any input ends the program
  pub os: bool,
  /// why the last entry was left: its minutes, or that it settled
  pub left: Vec<(usize, &'static str)>,
  /// every entry played, in turn: what opened, and for how long
  pub played: Vec<Played>,
  /// the picture of this play is taken (`App::saver_shots`)
  shot: bool,
}

/// An entry as it played.
#[derive(Clone, Debug)]
pub struct Played {
  pub entry: usize,
  /// the name of what opened, and whether it was the entry's pattern
  pub name: String,
  pub opened: bool,
  pub from: f64,
  /// when and why it was left; `None` while it plays
  pub left: Option<(f64, &'static str)>,
  /// the generation it began at, the one it was left at, and the engine that held it then
  pub generations: (u64, u64),
  pub holder: String,
}

impl Saver {
  pub fn entry(&self) -> &Entry {
    &self.entries[self.order[self.at]]
  }
}

/// An entry's name, as the screensaver shows it for five seconds.
pub fn entry_name(e: &Entry) -> String {
  if e.pattern.trim().is_empty() {
    patterns::file_name(&patterns::preset())
  } else if e.pattern.trim().to_lowercase().starts_with("soup") {
    e.pattern.trim().to_string()
  } else {
    patterns::file_name(std::path::Path::new(e.pattern.trim()))
  }
}

impl App {
  /// The clean view on or off: nothing but the universe, and no pointer.
  pub fn set_clean(&mut self, on: bool) {
    if self.clean == on {
      return;
    }
    self.clean = on;
    self.key_shown = None;
    self.requests.push(Request::Pointer(!on));
    self.relayout();
  }

  /// F9: the playlist, fullscreen and clean, from its first entry (shuffled where it is set so).
  pub fn start_saver(&mut self, os: bool) {
    let entries = self.settings.screen.entries();
    let mut order: Vec<usize> = (0..entries.len()).collect();
    if self.settings.screen.shuffle {
      // Fisher and Yates, on the app's own seed
      for i in (1..order.len()).rev() {
        self.seed = self.seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let j = (self.seed >> 33) as usize % (i + 1);
        order.swap(i, j);
      }
    }
    let before = Before {
      path: self.doc.path.clone(),
      soup: self.doc.soup.map(|(s, seed)| (s, seed, self.doc.rule.name().to_string())),
      view: self.view,
      asked: self.asked,
      playing: self.session.status().running,
      fullscreen: self.fullscreen,
      clean: self.clean,
    };
    if !self.fullscreen {
      self.fullscreen = true;
      self.requests.push(Request::Fullscreen(true));
    }
    self.set_clean(true);
    self.saver = Some(Saver {
      entries,
      order,
      at: 0,
      started: self.now,
      applied: false,
      seen: HashMap::new(),
      last_new: self.now,
      last_sample: 0.0,
      before,
      os,
      left: Vec::new(),
      played: Vec::new(),
      shot: false,
    });
    self.open_entry();
  }

  /// Leave the screensaver: what was open before, as it was.
  pub fn stop_saver(&mut self) {
    let Some(s) = self.saver.take() else { return };
    if s.os {
      self.quit = true;
      self.requests.push(Request::Quit);
      return;
    }
    let b = s.before;
    match (b.soup, b.path) {
      (Some((side, seed, rule)), _) => {
        self.make_soup(side, Some(&rule), Some(seed));
      }
      (None, Some(p)) if self.doc.path.as_ref() != Some(&p) => self.open_path(p),
      _ => {}
    }
    self.view = b.view;
    self.asked = b.asked;
    self.session.set_speed(self.asked.speed());
    if b.playing {
      self.session.play();
    } else {
      self.session.pause();
    }
    self.playing = b.playing;
    self.follow = None;
    self.set_clean(b.clean);
    if self.fullscreen != b.fullscreen {
      self.fullscreen = b.fullscreen;
      self.requests.push(Request::Fullscreen(b.fullscreen));
    }
    self.send_view();
    self.chrome_dirty = true;
  }

  /// Open the playing entry's pattern; its view and speed follow once it is open.
  fn open_entry(&mut self) {
    let Some(s) = &mut self.saver else { return };
    s.applied = false;
    s.shot = false;
    s.started = self.now;
    s.seen.clear();
    s.last_new = self.now;
    s.last_sample = 0.0;
    let e = s.entry().clone();
    let p = e.pattern.trim();
    if p.is_empty() {
      self.open_path(patterns::preset());
    } else if p.to_lowercase().starts_with("soup") {
      match values::soup(p[4..].trim()) {
        Ok((side, rule, seed)) => {
          self.make_soup(side, rule.as_deref(), seed);
        }
        Err(_) => self.open_path(patterns::preset()),
      }
    } else {
      self.open_path(patterns::library_path(p));
    }
    self.chrome_dirty = true;
  }

  /// Whether what is open is the entry's pattern: a file that could not be read leaves the
  /// universe before it on screen.
  fn entry_opened(&self, e: &Entry) -> bool {
    let p = e.pattern.trim();
    if p.is_empty() {
      self.doc.soup.is_none() && self.doc.path.as_deref() == Some(patterns::preset().as_path())
    } else if p.to_lowercase().starts_with("soup") {
      self.doc.soup.is_some()
    } else {
      self.doc.soup.is_none() && self.doc.path.as_deref() == Some(patterns::library_path(p).as_path())
    }
  }

  /// The entry's speed: as it says, else the pattern's tick sixteen times a second, else 64
  /// generations a second.
  fn entry_speed(&self, e: &Entry) -> Asked {
    let t = e.speed.trim().to_lowercase();
    if t == "max" {
      return Asked::Max;
    }
    if let Some(k) = t.strip_suffix("a frame").map(str::trim) {
      if let Ok(k) = values::power_of_two(k) {
        return Asked::Stride(k);
      }
    }
    let per_second = |g: f64| Asked::PerSecond(g.max(1.0).log2().round().clamp(0.0, 30.0) as u32);
    match values::count(&t, self.doc.tick) {
      Ok(n) if !t.is_empty() => per_second(n as f64),
      _ => match self.doc.tick {
        Some(tick) => per_second(tick as f64 * 16.0),
        None => START,
      },
    }
  }

  /// Every frame while the screensaver plays: the entry's view and speed once it is open, its
  /// minutes, and whether its universe has settled.
  pub(super) fn saver_tick(&mut self) {
    let Some(s) = &self.saver else { return };
    if !s.applied {
      if self.opening.is_some() {
        return;
      }
      let e = s.entry().clone();
      self.asked = self.entry_speed(&e);
      self.session.set_speed(self.asked.speed());
      let b = self.session.with(|u| u.bounding_box());
      self.bbox = Some((b, self.now));
      match e.view {
        EntryView::Fitted => self.fit_now(b),
        EntryView::Following => {
          self.fit_now(b);
          self.follow = Some(Follow::default());
          self.session.set_overlays(self.overlays());
        }
        EntryView::Kept(d) => {
          if !self.recall_view(d) {
            self.message = None;
            self.fit_now(b);
          }
        }
      }
      self.session.play();
      self.playing = true;
      let (opened, name, now) = (self.entry_opened(&e), self.doc.name.clone(), self.now);
      if let Some(s) = &mut self.saver {
        s.applied = true;
        s.started = now;
        s.last_new = now;
        let g = self.session.status().generation;
        s.played.push(Played { entry: s.order[s.at], name, opened, from: now, left: None, generations: (g, g), holder: String::new() });
      }
      self.chrome_dirty = true;
      return;
    }
    let now = self.now;
    let minutes = s.entry().minutes.clamp(1, 240) as f64;
    let over = now - s.started >= minutes * 60.0;
    // the population and the box, a few times a second: a value not seen before is news
    let sample = now - s.last_sample >= SAMPLE;
    let pop = self.session.status().population;
    let bbox = self.bbox.and_then(|(b, _)| b).map(|b| (b.x, b.y, b.w, b.h));
    let Some(s) = &mut self.saver else { return };
    if sample {
      s.last_sample = now;
      if let std::collections::hash_map::Entry::Vacant(e) = s.seen.entry((pop, bbox)) {
        e.insert(now);
        s.last_new = now;
      }
      // a growing universe never repeats; its map is kept small
      if s.seen.len() > 4096 {
        s.seen.clear();
      }
    }
    let settled = now - s.last_new >= SETTLE;
    if sample || over || settled {
      let st = self.session.status();
      if let Some(p) = s.played.last_mut() {
        p.generations.1 = st.generation;
        p.holder = st.holder.name().to_string();
      }
    }
    // a picture of the entry once its name is gone, for a timing run to keep
    let shoot = !s.shot && now - s.started >= NAME_SHOWN + 10.0 && self.saver_shots.is_some();
    if shoot {
      s.shot = true;
      let name: String = entry_name(s.entry()).chars().map(|c| if c.is_alphanumeric() || c == '.' || c == ' ' { c } else { '_' }).collect();
      let file = format!("{:02} {name}.png", s.played.len());
      if let Some(dir) = &self.saver_shots {
        self.requests.push(Request::Shot(dir.join(file)));
      }
    }
    let Some(s) = &mut self.saver else { return };
    if over || settled {
      let i = s.order[s.at];
      let why = if over { "its minutes" } else { "settled" };
      s.left.push((i, why));
      if let Some(p) = s.played.last_mut() {
        p.left = Some((now, why));
      }
      s.at = (s.at + 1) % s.order.len();
      self.follow = None;
      self.open_entry();
    }
  }

  /// The entry's name, while it shows: its text and how strong (it fades over its last second).
  pub fn saver_name(&self) -> Option<(String, f32)> {
    let s = self.saver.as_ref()?;
    let t = self.now - s.started;
    if !s.applied || t >= NAME_SHOWN {
      return None;
    }
    Some((entry_name(s.entry()), ((NAME_SHOWN - t) as f32).clamp(0.0, 1.0)))
  }
}
