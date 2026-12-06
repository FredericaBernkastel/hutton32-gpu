//! Light (ui/spec.html, Light): what the display can show, the levels every colour of a frame is
//! drawn at, the gain of a zoomed-out view, the test card, and the guard against a flashing
//! screen. The platform says what the display is ([`Display`]); the renderer says, frame by
//! frame, how much of the viewport changed ([`LightStats`]); everything between is here.

use std::collections::VecDeque;

use ghl::live::{Frame, Pixels};

use super::*;

/// scRGB's 1.0: the nits of a value of one on an HDR swapchain.
pub const SCRGB_NITS: f32 = 80.0;
/// A cell in the frame it changed is this many times as bright as at paper white.
pub const LIT: f32 = 5.0;
/// The most the peak may be, whatever the display.
pub const MAX_PEAK: f32 = 1000.0;
/// Paper white's range, and a step of `L ↑` / `L ↓`.
pub const PAPER: (f32, f32) = (80.0, 400.0);
pub const PAPER_STEP: f32 = 20.0;
/// The mean limit's range.
pub const MEAN: (f32, f32) = (100.0, 1000.0);
/// The fall's range, in seconds.
pub const FALL: (f32, f32) = (0.05, 1.0);
/// The instruments' glow: none to the reference's.
pub const GLOW_MAX: f32 = 3.4;
/// A frame in which more than this share of the viewport changed lights a large area.
pub const LARGE: f32 = 0.25;
/// More large lightings than this in a second is flashing.
pub const FLASHES: usize = 3;

/// The display the window is on, as Windows says it.
#[derive(Clone, Debug, PartialEq)]
pub struct Display {
  /// the swapchain can be scRGB and Windows has the display in HDR
  pub hdr: bool,
  /// the peak of a small patch, and over the whole frame, in nits
  pub peak: f32,
  pub full_frame: f32,
  /// the white Windows gives SDR content on it, in nits
  pub sdr_white: f32,
  pub bits: Option<u8>,
  /// the display's name, and every display's, for fullscreen's choice
  pub name: String,
  pub all: Vec<String>,
}

impl Default for Display {
  /// A display without HDR, at Windows' own SDR white of 80 nits.
  fn default() -> Self {
    Display { hdr: false, peak: 80.0, full_frame: 80.0, sdr_white: 80.0, bits: None, name: String::new(), all: Vec::new() }
  }
}

impl Display {
  /// A display in HDR: its peak and its SDR white.
  pub fn hdr(peak: f32, sdr_white: f32) -> Display {
    Display { hdr: true, peak, full_frame: peak, sdr_white, ..Default::default() }
  }

  /// As the settings' Light page says it.
  pub fn describe(&self) -> String {
    if self.hdr {
      format!(
        "This display: in HDR, a peak of {:.0} nits ({:.0} over the whole frame), SDR white {:.0} nits{}",
        self.peak,
        self.full_frame,
        self.sdr_white,
        self.bits.map_or(String::new(), |b| format!(", {b} bits a colour"))
      )
    } else {
      "This display is not in HDR: every lit thing is drawn at white or at its own colour".into()
    }
  }
}

/// The levels a frame is drawn at, from the settings and the display.
#[derive(Clone, Debug, PartialEq)]
pub struct Levels {
  /// HDR output in force: the swapchain is scRGB
  pub hdr: bool,
  /// paper white, the peak and the mean limit, in nits
  pub paper: f32,
  pub peak: f32,
  pub mean: f32,
  /// a cell that changed glows, and falls back over `fall` seconds
  pub afterglow: bool,
  pub fall: f32,
  pub sparks: bool,
  /// the instruments' glow, 0 to 3.4
  pub glow: f32,
  /// the test card is shown in place of the universe
  pub card: bool,
  /// Windows' SDR white as a value of an scRGB swapchain, where the display is in HDR (else 1):
  /// paper white with HDR output off
  pub sdr_value: f32,
}

impl Levels {
  /// The value paper white is written as on a target of half floats (scRGB): paper white with
  /// HDR output on, Windows' SDR white without; a target of eight bits has its own white.
  pub fn paper_value(&self) -> f32 {
    if self.hdr {
      self.paper / SCRGB_NITS
    } else {
      self.sdr_value
    }
  }
  /// The peak as a multiple of paper white.
  pub fn peak_ratio(&self) -> f32 {
    if self.hdr {
      (self.peak / self.paper).max(1.0)
    } else {
      1.0
    }
  }
  /// How bright a cell that just changed is, as a multiple of its light at paper white: five
  /// times, or as much as the peak allows for a colour whose strongest primary is `max`.
  pub fn lit_factor(&self, max: f32) -> f32 {
    if !self.afterglow {
      return 1.0;
    }
    (self.peak_ratio() / max.max(1e-6)).clamp(1.0, LIT)
  }
}

/// Everything the renderer needs to light a frame, besides the frame and the palette.
#[derive(Clone, Debug, PartialEq)]
pub struct Lighting {
  pub levels: Levels,
  /// the gain of a zoomed-out view, a multiple of the density
  pub gain: f32,
  /// for each state, whether a change into it glows
  pub glows: Vec<bool>,
  /// a rule of two states: what changed glows white
  pub two: bool,
  /// counts the universes and the rewinds: what changed starts again at each
  pub epoch: u64,
  /// seconds since the program started
  pub now: f64,
  /// the lattice between large cells
  pub grid: bool,
  /// the test card's patches, in device pixels
  pub card: Vec<Patch>,
}

impl Default for Lighting {
  fn default() -> Self {
    Lighting {
      levels: Levels { hdr: false, paper: 80.0, peak: 80.0, mean: 250.0, afterglow: false, fall: 0.1, sparks: false, glow: 0.0, card: false, sdr_value: 1.0 },
      gain: 1.0,
      glows: vec![true; 256],
      two: true,
      epoch: 0,
      now: 0.0,
      grid: true,
      card: Vec::new(),
    }
  }
}

/// A rule's icons at one size, as the renderer takes them: a square of `size` pixels a state,
/// RGBA, state 0's empty (Golly's pictures: drawn over the ground, `a` the icon's cover).
#[derive(Clone, Debug, PartialEq)]
pub struct IconUpload {
  /// which rule and size: the renderer sends them again only when it changes
  pub key: String,
  pub size: u32,
  /// the icons have their own colours; else they are grey levels of the state's colour
  pub multicolour: bool,
  pub pixels: Vec<[u8; 4]>,
}

/// What the renderer measured of a frame it drew.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LightStats {
  /// the share of the viewport lit by the afterglow (half way and more to its glow), as last
  /// summed (a frame in eight)
  pub changed: f32,
  /// the frame's mean over the viewport, in nits, before the mean limit
  pub mean: f32,
  /// the scale the mean limit put on it
  pub scale: f32,
}

/// The guard against a flashing screen: when a large area is lit anew more than three times in a
/// second, the light of what changed is held down until it has not been for two seconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlashGuard {
  /// when a large area was lit anew, the last second's
  events: VecDeque<f64>,
  last_large: Option<f64>,
  /// held down until then
  pub until: f64,
}

impl FlashGuard {
  /// The share of the viewport lit at `now`: a large area lit where the last reading had none is
  /// a flash; one that stays lit (cells changing frame after frame) is not. `fall` is kept for
  /// the readings' spacing: two readings further apart than it are both counted.
  pub fn frame(&mut self, now: f64, lit: f32, fall: f32) -> bool {
    let large = lit > LARGE;
    if large && self.last_large.is_none_or(|t| now - t > fall as f64) {
      self.events.push_back(now);
    }
    if large {
      self.last_large = Some(now);
    }
    while self.events.front().is_some_and(|t| now - t > 1.0) {
      self.events.pop_front();
    }
    if self.events.len() > FLASHES {
      self.until = now + 2.0;
    }
    self.engaged(now)
  }
  pub fn engaged(&self, now: f64) -> bool {
    now < self.until
  }
}

/// The share of its block's cells the densest block of a zoomed-out frame has live; `None` for a
/// frame of single cells.
pub fn densest(f: &Frame) -> Option<f64> {
  match &f.pixels {
    Pixels::Counts(c) | Pixels::Colours { live: c, .. } if f.view.level > 0 => {
      let all = (4f64).powi(f.view.level.min(60) as i32);
      Some(c.iter().copied().max().unwrap_or(0) as f64 / all)
    }
    _ => None,
  }
}

/// The gain of a zoomed-out view, as a power of two: none while the densest block in view has
/// half its cells live or more, else the power that brings it to between half of paper white and
/// paper white. `now` is the gain in force: it is kept while the densest block stays between a
/// quarter and the whole of paper white with it, so that the picture does not flicker as blocks
/// come and go at the edge.
pub fn gain_for(densest: f64, now: u32) -> u32 {
  if densest <= 0.0 {
    return now;
  }
  let lifted = densest * (2f64).powi(now as i32);
  if now > 0 && (0.25..=1.0).contains(&lifted) {
    return now;
  }
  if densest >= 0.5 {
    return 0;
  }
  ((1.0 / densest).log2().floor() as u32).min(62)
}

/// A patch of the test card: where it is in the viewport's device pixels, and its nits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Patch {
  pub rect: [f32; 4],
  pub nits: f32,
  /// what the chrome writes on it
  pub label: bool,
}

/// The test card over a region of the viewport `(x, y, w, h)` in device pixels: steps of 100 to
/// 1000 nits in a row, each with its number, and under them a row of patches from 500 to 1500
/// nits with a square at nine tenths of their light inside: where the display clips, the square
/// is lost in its patch.
pub fn card(region: (f32, f32, f32, f32)) -> Vec<Patch> {
  let (x, y, w, h) = region;
  let gap = (w * 0.01).max(4.0);
  let n = 10.0;
  let pw = ((w - gap * (n + 1.0)) / n).max(8.0);
  let ph = (h * 0.38).max(8.0);
  let mut v = Vec::new();
  for i in 0..10 {
    let px = x + gap + i as f32 * (pw + gap);
    v.push(Patch { rect: [px, y + gap, pw, ph], nits: 100.0 * (i + 1) as f32, label: true });
  }
  let y2 = y + gap * 2.0 + ph;
  for i in 0..11 {
    let nits = 500.0 + 100.0 * i as f32;
    let cw = (w - gap * 12.0) / 11.0;
    let px = x + gap + i as f32 * (cw + gap);
    let ch = (h - ph - gap * 4.0).max(8.0);
    v.push(Patch { rect: [px, y2, cw, ch], nits, label: true });
    let s = cw.min(ch) * 0.5;
    v.push(Patch { rect: [px + (cw - s) / 2.0, y2 + (ch - s) / 2.0, s, s], nits: nits * 0.9, label: false });
  }
  v
}

/// The states a value names: "all", "none", or numbers and ranges ("1 3 5-7", "1,2").
pub fn states_of(text: &str, states: u32) -> Result<Vec<u8>, String> {
  let t = text.trim().to_lowercase();
  let all: Vec<u8> = (0..states.min(256)).map(|s| s as u8).collect();
  match t.as_str() {
    "all" | "every state" | "" => return Ok(all),
    "none" | "no state" => return Ok(Vec::new()),
    _ => {}
  }
  let mut v = Vec::new();
  for part in t.split(|c: char| c == ',' || c.is_whitespace()).filter(|p| !p.is_empty()) {
    let (a, b) = match part.split_once('-') {
      Some((a, b)) => (a, b),
      None => (part, part),
    };
    let (a, b): (u32, u32) = (a.parse().map_err(|_| format!("{part} is not a state"))?, b.parse().map_err(|_| format!("{part} is not a state"))?);
    if a > b || b >= states {
      return Err(format!("the rule has states 0 to {}", states - 1));
    }
    v.extend((a..=b).map(|s| s as u8));
  }
  v.sort_unstable();
  v.dedup();
  Ok(v)
}

/// Nits from a value: "600", "600 nits".
fn nits_of(text: &str) -> Result<f32, String> {
  let t = text.trim().to_lowercase();
  let t = t.trim_end_matches("nits").trim_end_matches("nit").trim().replace(',', "");
  t.parse::<f32>().map_err(|_| format!("{} is not a number of nits", text.trim()))
}

impl App {
  /// The levels in force now.
  pub fn levels(&self) -> Levels {
    let l = &self.settings.light;
    let d = &self.display;
    let hdr = l.hdr && d.hdr;
    let paper = self.paper();
    let peak = if hdr { self.peak() } else { paper };
    let guard = l.flash_guard && self.flash.engaged(self.now);
    let sdr_value = if d.hdr { d.sdr_white / SCRGB_NITS } else { 1.0 };
    Levels { hdr, paper, peak, mean: l.mean, afterglow: hdr && l.afterglow && !guard, fall: l.fall, sparks: l.sparks, glow: l.glow, card: self.card, sdr_value }
  }

  /// Which icons [`App::icons_for`] gives for cells of `cell_px` pixels (the rule and the size),
  /// without making them.
  pub fn icons_key(&self, cell_px: f64) -> Option<String> {
    if !self.settings.scale.icons || cell_px < 16.0 || cell_px.fract() != 0.0 {
      return None;
    }
    let size = self.doc.rule.icons()?.fitting(cell_px as u32)?.size();
    Some(format!("{} {size}", self.doc.rule.name()))
  }

  /// The rule's icons for cells of `cell_px` pixels: from sixteen pixels a cell, the largest set
  /// the rule's file gives that fits, where the setting is on.
  pub fn icons_for(&self, cell_px: f64) -> Option<IconUpload> {
    if !self.settings.scale.icons || cell_px < 16.0 || cell_px.fract() != 0.0 {
      return None;
    }
    let icons = self.doc.rule.icons()?;
    let set = icons.fitting(cell_px as u32)?;
    let size = set.size();
    let states = self.doc.rule.states().min(256);
    let mut pixels = vec![[0u8; 4]; (states * size * size) as usize];
    for s in 1..states {
      if let Some(icon) = set.icon(s) {
        let at = (s * size * size) as usize;
        pixels[at..at + icon.len()].copy_from_slice(icon);
      }
    }
    Some(IconUpload { key: format!("{} {size}", self.doc.rule.name()), size, multicolour: icons.multicolour(), pixels })
  }

  /// The rule's colours in linear light, for the engine's zoomed-out frames of a rule of more
  /// than two states.
  pub fn linear_palette(&self) -> Vec<[f32; 3]> {
    let lin = |u: u8| {
      let c = u as f32 / 255.0;
      if c <= 0.04045 {
        c / 12.92
      } else {
        ((c + 0.055) / 1.055).powf(2.4)
      }
    };
    palette_of(&self.doc.rule).iter().take(self.doc.rule.states().min(256) as usize).map(|c| [lin(c[0]), lin(c[1]), lin(c[2])]).collect()
  }

  /// What the renderer lights the frame with now; `gain` from [`App::update_gain`].
  pub fn lighting(&self, gain: f32) -> Lighting {
    let levels = self.levels();
    let card = if levels.card {
      let f = self.layout.free;
      let s = self.scale;
      card((f.min.x * s, f.min.y * s, f.width() * s, f.height() * s))
    } else {
      Vec::new()
    };
    Lighting {
      levels,
      gain,
      glows: {
        let dark = self.settings.light.dark_states.get(self.doc.rule.name());
        (0..=255u8).map(|s| !dark.is_some_and(|d| d.contains(&s))).collect()
      },
      two: self.doc.rule.states() <= 2,
      epoch: self.epoch,
      now: self.now,
      grid: self.settings.scale.grid,
      card,
    }
  }

  /// Paper white in nits: as set, else Windows' SDR white for the display.
  pub fn paper(&self) -> f32 {
    self.settings.light.paper.unwrap_or(self.display.sdr_white).clamp(PAPER.0, PAPER.1)
  }

  /// The most the peak can be here: the display's own, 1000 nits at the most.
  pub fn peak_max(&self) -> f32 {
    self.display.peak.min(MAX_PEAK).max(self.paper())
  }

  /// The peak in nits: as set, else the display's own; never under paper white.
  pub fn peak(&self) -> f32 {
    self.settings.light.peak.unwrap_or(MAX_PEAK).clamp(self.paper(), self.peak_max())
  }

  /// Whether a change into `state` glows in the open rule.
  pub fn glows(&self, state: u8) -> bool {
    !self.settings.light.dark_states.get(self.doc.rule.name()).is_some_and(|d| d.contains(&state))
  }

  /// The renderer's measure of a frame: the flash guard counts it.
  pub fn light_stats(&mut self, s: LightStats) {
    let was = self.flash.engaged(self.now);
    let now = self.flash.frame(self.now, s.changed, self.settings.light.fall);
    self.stats = s;
    if was != now && self.settings.light.flash_guard {
      self.chrome_dirty = true;
    }
  }

  /// The gain of the frame about to be drawn (a multiple of the density), kept from frame to
  /// frame; the readout says it when it lifts.
  pub fn update_gain(&mut self, f: &Frame) -> f32 {
    self.set_densest(densest(f))
  }

  /// The gain from the densest block of the frame drawn, where the renderer found it as it sent
  /// the frame (`Resources::densest`): the frame's thread reads no frame under the app's lock.
  pub fn set_densest(&mut self, densest: Option<f64>) -> f32 {
    let g = match densest {
      Some(d) => gain_for(d, self.gain),
      None => 0,
    };
    if g != self.gain {
      self.gain = g;
      self.chrome_dirty = true;
    }
    (2f32).powi(self.gain as i32)
  }

  pub(super) fn light_action(&mut self, a: &str) -> bool {
    match a {
      "light.hdr" => {
        if !self.display.hdr {
          self.refuse(Refusal::Value { asked: "HDR output".into(), why: "the display is not in HDR".into() });
          return false;
        }
        self.settings.light.hdr = !self.settings.light.hdr;
      }
      "light.paper-up" | "light.paper-down" => {
        let d = if a == "light.paper-up" { PAPER_STEP } else { -PAPER_STEP };
        let p = (self.paper() + d).clamp(PAPER.0, PAPER.1);
        self.settings.light.paper = Some(p);
        self.message = Some(Message::Note(format!("Paper white {p:.0} nits.")));
      }
      "light.activity" => self.settings.light.afterglow = !self.settings.light.afterglow,
      "light.sparks" => self.settings.light.sparks = !self.settings.light.sparks,
      "light.flash" => self.settings.light.flash_guard = !self.settings.light.flash_guard,
      "light.card" => self.card = !self.card,
      "light.peak" | "light.glow" | "light.states" | "light.limit" => {
        if let Some(ask) = Self::asks(a) {
          self.ask(a, ask);
        }
      }
      _ => return false,
    }
    true
  }

  /// A light action given its value.
  pub(super) fn light_value(&mut self, a: &str, text: &str) -> Result<(), String> {
    match a {
      "light.peak" => {
        let n = nits_of(text)?;
        let (lo, hi) = (self.paper(), self.peak_max());
        if !(lo..=hi).contains(&n) {
          return Err(format!("the peak is between paper white, {lo:.0} nits, and {hi:.0} nits, the most this display has"));
        }
        self.settings.light.peak = Some(n);
      }
      "light.limit" => {
        let n = nits_of(text)?;
        if !(MEAN.0..=MEAN.1).contains(&n) {
          return Err(format!("the mean limit is between {:.0} and {:.0} nits", MEAN.0, MEAN.1));
        }
        self.settings.light.mean = n;
      }
      "light.glow" => {
        let t = text.trim().to_lowercase();
        let g = match t.as_str() {
          "none" | "off" => 0.0,
          "the reference's" | "reference" | "full" => GLOW_MAX,
          _ => t.trim_end_matches(['x', '×']).trim().parse::<f32>().map_err(|_| format!("{} is not a strength of glow", text.trim()))?,
        };
        if !(0.0..=GLOW_MAX).contains(&g) {
          return Err(format!("the glow is between none and the reference's {GLOW_MAX}"));
        }
        self.settings.light.glow = g;
      }
      "light.states" => {
        let n = self.doc.rule.states();
        let on = states_of(text, n)?;
        let dark: Vec<u8> = (0..n.min(256)).map(|s| s as u8).filter(|s| !on.contains(s)).collect();
        let rule = self.doc.rule.name().to_string();
        if dark.is_empty() {
          self.settings.light.dark_states.remove(&rule);
        } else {
          self.settings.light.dark_states.insert(rule, dark);
        }
      }
      _ => return Err("not a light setting".into()),
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_gain_lifts_only_what_is_sparse_and_holds_steady() {
    // a checkerboard: half its cells live, no lift
    assert_eq!(gain_for(0.5, 0), 0);
    // one cell in a block of a million: lifted by 2^19, to between half and the whole of white
    let g = gain_for(1.0 / 1048576.0, 0);
    let lifted = (2f64).powi(g as i32) / 1048576.0;
    assert!((0.5..=1.0).contains(&lifted), "{lifted}");
    // a little denser or sparser keeps it
    assert_eq!(gain_for(0.9 / 1048576.0, g), g);
    assert_eq!(gain_for(0.3 / 1048576.0, g), g);
    // twice as dense as the lift allows: one power less
    assert_eq!(gain_for(2.0 / 1048576.0, g), g - 1);
  }

  #[test]
  fn a_large_area_lit_four_times_a_second_engages_the_guard() {
    let mut f = FlashGuard::default();
    let mut on = false;
    for i in 0..8 {
      let t = i as f64 * 0.2;
      on = f.frame(t, 0.4, 0.1);
      f.frame(t + 0.1, 0.0, 0.1);
    }
    assert!(on, "five a second is flashing");
    let mut g = FlashGuard::default();
    // changing every frame keeps the area lit: no flash
    for i in 0..500 {
      assert!(!g.frame(i as f64 * 0.002, 0.4, 0.1));
    }
  }

  #[test]
  fn states_are_read_as_lists_and_ranges() {
    assert_eq!(states_of("1 3 5-7", 8), Ok(vec![1, 3, 5, 6, 7]));
    assert_eq!(states_of("all", 3), Ok(vec![0, 1, 2]));
    assert!(states_of("9", 4).is_err());
  }
}
