//! Time and place: the transport's actions (ui/spec.html, Transport) and the viewport's (Viewport),
//! with held arrows, following and the hint of where an empty view's pattern is.

use super::*;

/// How long an arrow is held before it moves by time.
const HOLD: f64 = 0.25;
/// A held arrow moves the view a viewport's width a second.
const PAN_WIDTHS_PER_S: f64 = 1.0;
/// A held arrow moves the cell cursor this many cells a second.
const CURSOR_CELLS_PER_S: f64 = 30.0;
/// How often the box of the live cells is asked for while the universe plays.
const BBOX_EVERY: f64 = 0.25;
/// The highest rung of the ladder: 2^62 generations a second.
const TOP_RUNG: u32 = 62;

impl App {
  pub(super) fn run_action(&mut self, a: &str, arg: Arg) -> bool {
    match a {
      "run.play" => {
        if self.long.is_some() {
          self.pause_long();
          return true;
        }
        self.playing = !self.playing;
        if self.playing {
          self.session.play();
        } else {
          self.session.pause();
        }
        true
      }
      "run.step" => {
        self.playing = false;
        self.session.step(1);
        true
      }
      "run.tick" => match self.doc.tick {
        Some(t) => {
          self.playing = false;
          self.session.step(t);
          true
        }
        None => {
          self.refuse(Refusal::NoTick);
          false
        }
      },
      "run.set-tick" | "run.step-n" | "run.goto" | "run.stride" => {
        if let Some(ask) = Self::asks(a) {
          self.ask(a, ask);
        }
        true
      }
      "run.slower" | "run.faster" => {
        let e = match self.asked {
          Asked::PerSecond(e) => e,
          // off the ladder: back onto it at the rung nearest the speed had
          _ => self.session.status().rate.max(1.0).log2().round().clamp(0.0, TOP_RUNG as f64) as u32,
        };
        let e = if a == "run.faster" { (e + 1).min(TOP_RUNG) } else { e.saturating_sub(1) };
        self.asked = Asked::PerSecond(e);
        self.session.set_speed(self.asked.speed());
        true
      }
      "run.max" => {
        self.asked = Asked::Max;
        self.session.set_speed(Speed::Max);
        true
      }
      "run.rewind" => {
        self.long = None;
        self.session.rewind();
        self.clear_work();
        true
      }
      "run.origin" => {
        self.session.set_origin();
        true
      }
      _ => {
        let _ = arg;
        false
      }
    }
  }

  fn clear_work(&mut self) {
    if matches!(self.message, Some(Message::Work { .. })) {
      self.message = None;
    }
  }

  /// The generation the session stands at once every command sent so far is done.
  fn settled_generation(&self) -> u64 {
    self.session.settle();
    self.session.status().generation
  }

  /// Step exactly `n` generations and stay paused; a long step says how far it is.
  pub(super) fn step_n(&mut self, n: u64) {
    self.playing = false;
    self.session.pause();
    let from = self.settled_generation();
    self.session.step(n);
    self.long = Some(Long { from, to: from + n });
    self.long_progress();
  }

  /// Run to generation `g` and stop there: on from here, or from the start again.
  pub(super) fn run_to(&mut self, g: u64) -> bool {
    self.playing = false;
    self.session.pause();
    let now = self.settled_generation();
    let origin = self.session.status().origin;
    let from = if g >= now {
      now
    } else if g >= origin {
      self.session.rewind();
      origin
    } else {
      self.refuse(Refusal::BeforeOrigin { asked: g, origin });
      return false;
    };
    if g > from {
      self.session.step(g - from);
    }
    self.long = Some(Long { from, to: g });
    self.long_progress();
    true
  }

  /// A long step stopped where it is.
  pub(super) fn pause_long(&mut self) {
    self.session.pause();
    self.long = None;
    let g = self.settled_generation();
    self.playing = false;
    self.message = Some(Message::Note(format!("Stopped at generation {}.", values::group(g))));
    self.chrome_dirty = true;
  }

  /// How far a long step is, in the message row; done when its generation is on screen.
  pub(super) fn long_progress(&mut self) {
    let Some(l) = self.long else { return };
    let st = self.session.status();
    let shown = self.session.frame().generation;
    if st.pending_steps == 0 && shown == l.to && st.generation == l.to {
      self.long = None;
      self.clear_work();
      self.chrome_dirty = true;
      return;
    }
    let what = format!("Running to generation {}", values::group(l.to));
    self.message = Some(Message::Work { what, done: st.generation.saturating_sub(l.from), total: l.to - l.from });
  }

  // ---- the viewport -------------------------------------------------------------------------

  /// The device pixel zooms happen about: the keyboard's cursor, else the pointer, else the
  /// viewport's centre.
  fn anchor_px(&self) -> (f64, f64) {
    let (w, h) = self.viewport_px();
    if let Some((x, y)) = self.cursor {
      return self.view.pixel_of(w, h, x, y);
    }
    if let (Some(p), false) = (self.pointer, self.settings.pointer_off) {
      return ((p.x * self.scale) as f64, (p.y * self.scale) as f64);
    }
    (w / 2.0, h / 2.0)
  }

  pub(super) fn view_action(&mut self, a: &str, arg: Arg) -> bool {
    let (w, h) = self.viewport_px();
    match a {
      "view.pan" => {
        let Arg::Dir(d) = arg else { return false };
        self.follow_off();
        if self.cursor.is_some() {
          self.move_cursor(d, 1);
        } else {
          let (dx, dy) = d.step();
          self.view.pan_px(dx as f64 * w / 10.0, dy as f64 * h / 10.0);
        }
        self.held.insert(d, (self.now, self.now));
      }
      "view.page" => {
        let Arg::Dir(d) = arg else { return false };
        self.follow_off();
        let (dx, dy) = d.step();
        // the row or column at one edge goes to the other
        let across = if dx != 0 { self.view.cells_across(w) } else { self.view.cells_across(h) };
        let by = (across - 1).max(1);
        self.view.pan_cells(dx as i128 * by, dy as i128 * by);
      }
      "view.zoom-in" | "view.zoom-out" => {
        let (px, py) = self.anchor_px();
        let s = if a == "view.zoom-in" { self.view.scale.zoom_in() } else { self.view.scale.zoom_out() };
        self.view.zoom_to(s, w, h, px, py);
      }
      "view.one" => {
        let (px, py) = self.anchor_px();
        self.view.zoom_to(Scale::Px(1), w, h, px, py);
      }
      "view.fit" => {
        let session = self.session.clone();
        let b = session.with(|u| u.bounding_box());
        self.bbox = Some((b, self.now));
        if b.is_none() {
          self.refuse(Refusal::Empty { asked: "Not fitted".into() });
          return false;
        }
        self.fit_now(b);
      }
      "view.cursor" => {
        self.cursor = match self.cursor {
          Some(_) => None,
          None => {
            let (px, py) = match (self.pointer, self.settings.pointer_off) {
              (Some(p), false) => ((p.x * self.scale) as f64, (p.y * self.scale) as f64),
              _ => (w / 2.0, h / 2.0),
            };
            Some(self.view.cell_at(w, h, px, py))
          }
        };
      }
      "view.follow" => {
        if self.follow.is_some() {
          self.follow_off();
        } else {
          self.follow = Some(Follow::default());
          self.session.set_overlays(self.overlays());
        }
        return true;
      }
      "view.goto" => {
        self.ask(a, Ask::Cell);
        return true;
      }
      "view.keep" => match arg {
        Arg::Digit(d) => self.keep_view(d),
        _ => {
          self.group = Some(Group::Keep);
          return true;
        }
      },
      "view.recall" => match arg {
        Arg::Digit(d) => return self.recall_view(d),
        _ => {
          self.group = Some(Group::Recall);
          return true;
        }
      },
      _ => return false,
    }
    self.send_view();
    true
  }

  /// The box of the live cells whole in the largest region no panel covers.
  pub(super) fn fit_now(&mut self, b: Option<ghl::Rect>) {
    let Some(b) = b else { return };
    let (w, h) = self.viewport_px();
    let s = self.scale as f64;
    let f = self.layout.free;
    let region = (f.min.x as f64 * s, f.min.y as f64 * s, f.width() as f64 * s, f.height() as f64 * s);
    self.view = ViewState::fitting(b.x, b.y, b.w, b.h, w, h, region);
    self.send_view();
  }

  /// The cell cursor moved by `n` cells; the view follows it at the edge.
  fn move_cursor(&mut self, d: Dir, n: i64) {
    let Some((x, y)) = self.cursor else { return };
    let (dx, dy) = d.step();
    let lim = (HALF_I64 - 1, -HALF_I64);
    let c = ((x + dx * n).clamp(lim.1, lim.0), (y + dy * n).clamp(lim.1, lim.0));
    self.cursor = Some(c);
    let (w, h) = self.viewport_px();
    let (px, py) = self.view.pixel_of(w, h, c.0, c.1);
    let cell = 1.0 / self.view.scale.cells_per_px();
    let margin = cell.max(8.0);
    let ex = if px < margin {
      px - margin
    } else if px > w - margin {
      px - (w - margin)
    } else {
      0.0
    };
    let ey = if py < margin {
      py - margin
    } else if py > h - margin {
      py - (h - margin)
    } else {
      0.0
    };
    if ex != 0.0 || ey != 0.0 {
      self.view.pan_px(ex, ey);
    }
    self.chrome_dirty = true;
  }

  pub(super) fn goto_cell(&mut self, x: i64, y: i64) {
    self.follow_off();
    self.view.x = view::Pos::mid(x);
    self.view.y = view::Pos::mid(y);
    self.cursor = Some((x, y));
    self.send_view();
  }

  fn notes_key(&self) -> Option<String> {
    self.doc.path.as_ref().map(|p| p.display().to_string())
  }

  fn keep_view(&mut self, d: u8) {
    let Some(k) = self.notes_key() else { return };
    let kept = crate::settings::Kept { cx: self.view.x.c, cy: self.view.y.c, fx: self.view.x.f, fy: self.view.y.f, scale: self.view.scale.code(), cursor: self.cursor };
    self.settings.notes_mut(&k).kept.insert(d, kept);
    self.message = Some(Message::Note(format!("View kept as {d}; ' {d} comes back to it.")));
  }

  pub(super) fn recall_view(&mut self, d: u8) -> bool {
    let kept = self.notes_key().and_then(|k| self.settings.notes(&k).and_then(|n| n.kept.get(&d).copied()));
    let Some(k) = kept else {
      self.refuse(Refusal::NoView { slot: d });
      return false;
    };
    self.follow_off();
    self.view = ViewState { x: view::Pos { c: k.cx, f: k.fx }, y: view::Pos { c: k.cy, f: k.fy }, scale: Scale::from_code(k.scale) };
    self.cursor = k.cursor;
    self.send_view();
    true
  }

  fn follow_off(&mut self) {
    if self.follow.take().is_some() {
      self.session.set_overlays(self.overlays());
      self.chrome_dirty = true;
    }
  }

  /// Follow what moves: the view by whole cells, by the box's move since following began, so
  /// that frames cut between two strides (whose boxes are half a cell apart) add up to nothing.
  pub(super) fn follow_step(&mut self) {
    let f = self.session.frame();
    let Some(b) = f.layers.iter().find(|l| l.name == "bounding box").and_then(|l| l.marks.first()).map(|m| m.rect) else { return };
    let Some(mut st) = self.follow else { return };
    // the box's middle, in half cells
    let mid = (b.x as i128 * 2 + b.w as i128, b.y as i128 * 2 + b.h as i128);
    let start = *st.start.get_or_insert(mid);
    let owed = ((mid.0 - start.0).div_euclid(2) - st.moved.0, (mid.1 - start.1).div_euclid(2) - st.moved.1);
    if owed != (0, 0) {
      self.view.pan_cells(owed.0, owed.1);
      st.moved = (st.moved.0 + owed.0, st.moved.1 + owed.1);
      self.follow = Some(st);
      self.send_view();
    } else {
      self.follow = Some(st);
    }
  }

  /// Arrows held past [`HOLD`] move by time, the same at any frame rate.
  pub(super) fn held_arrows(&mut self, now: f64) {
    if self.held.is_empty() {
      return;
    }
    let (w, h) = self.viewport_px();
    let mut moved = false;
    let held: Vec<(Dir, (f64, f64))> = self.held.iter().map(|(d, t)| (*d, *t)).collect();
    for (d, (since, last)) in held {
      if now - since < HOLD {
        continue;
      }
      let from = last.max(since + HOLD);
      let dt = (now - from).max(0.0);
      if dt <= 0.0 {
        continue;
      }
      let (dx, dy) = d.step();
      if self.cursor.is_some() {
        let n = (dt * CURSOR_CELLS_PER_S).floor() as i64;
        if n == 0 {
          continue;
        }
        self.move_cursor(d, n);
        self.held.insert(d, (since, from + n as f64 / CURSOR_CELLS_PER_S));
      } else {
        self.view.pan_px(dx as f64 * w * PAN_WIDTHS_PER_S * dt, dy as f64 * h * PAN_WIDTHS_PER_S * dt);
        self.held.insert(d, (since, now));
      }
      moved = true;
    }
    if moved {
      self.send_view();
    }
  }

  /// The box of the live cells, asked of the session off this thread, a few times a second.
  pub(super) fn poll_bbox(&mut self, now: f64) {
    if let Some(j) = &mut self.bbox_job {
      if let Some((b, under)) = j.poll() {
        self.bbox = Some((b, now));
        if under != self.under_cursor {
          self.under_cursor = under;
        }
        self.bbox_job = None;
      }
      return;
    }
    let stale = self.bbox.is_none_or(|(_, t)| now - t >= BBOX_EVERY);
    let cursor_moved = self.cursor.is_some() && self.under_cursor.map(|u| u.0) != self.cursor;
    if (stale && (self.session.status().running || self.bbox.is_none())) || cursor_moved {
      let s = self.session.clone();
      let cursor = self.cursor;
      self.bbox_job = Some(Job::spawn("the box of the live cells", move |_| {
        s.with(move |u| {
          // and the state of the cell under the cursor, where there is one
          let under = cursor.map(|(x, y)| {
            let mut out = [0u8; 1];
            u.read_region(ghl::Rect::new(x, y, 1, 1), &mut out);
            ((x, y), out[0])
          });
          (u.bounding_box(), under)
        })
      }));
    }
  }

  /// Where the pattern is, where the view shows none of it: the direction and the distance in
  /// cells, or that the universe has no live cell.
  pub fn lost(&self) -> Option<String> {
    let (b, _) = self.bbox?;
    let Some(b) = b else { return Some("The universe has no live cell.".into()) };
    let (w, h) = self.viewport_px();
    let p = self.view.placed(w, h);
    let v = p.view.rect();
    let (bx1, by1) = (b.x as i128 + b.w as i128, b.y as i128 + b.h as i128);
    let (vx1, vy1) = (v.x as i128 + v.w as i128, v.y as i128 + v.h as i128);
    let overlap = (b.x as i128) < vx1 && (v.x as i128) < bx1 && (b.y as i128) < vy1 && (v.y as i128) < by1;
    if overlap {
      return None;
    }
    let dx = if bx1 <= v.x as i128 {
      bx1 - v.x as i128
    } else if b.x as i128 >= vx1 {
      b.x as i128 - vx1
    } else {
      0
    };
    let dy = if by1 <= v.y as i128 {
      by1 - v.y as i128
    } else if b.y as i128 >= vy1 {
      b.y as i128 - vy1
    } else {
      0
    };
    let mut parts = Vec::new();
    if dx != 0 {
      parts.push(format!("{} cells to the {}", group128(dx.abs()), if dx < 0 { "left" } else { "right" }));
    }
    if dy != 0 {
      parts.push(format!("{} cells {}", group128(dy.abs()), if dy < 0 { "up" } else { "down" }));
    }
    Some(format!("No live cell in view: the pattern is {}. 0 fits it.", parts.join(" and ")))
  }

  pub(super) fn pointer_cmd(&mut self, p: PointerCmd) {
    if let PointerCmd::Move(at) = p {
      self.pointer = at;
      self.hover(at);
      return;
    }
    if self.settings.pointer_off {
      return;
    }
    let (w, h) = self.viewport_px();
    let s = self.scale as f64;
    match p {
      PointerCmd::Click(at) => {
        self.focus = Focus::Universe;
        self.cursor = Some(self.view.cell_at(w, h, at.x as f64 * s, at.y as f64 * s));
        self.chrome_dirty = true;
      }
      PointerCmd::Drag(d) => {
        self.follow_off();
        self.view.pan_px(-(d.x as f64) * s, -(d.y as f64) * s);
        self.send_view();
      }
      PointerCmd::Wheel(notches, at) => {
        let mut sc = self.view.scale;
        let n = notches.round() as i32;
        for _ in 0..n.unsigned_abs() {
          sc = if n > 0 { sc.zoom_in() } else { sc.zoom_out() };
        }
        self.view.zoom_to(sc, w, h, at.x as f64 * s, at.y as f64 * s);
        self.send_view();
      }
      PointerCmd::Nudge(notches, at) => {
        let mut sc = self.view.scale;
        let n = notches.round() as i32;
        for _ in 0..n.unsigned_abs() {
          sc = sc.nudge(n > 0);
        }
        self.view.zoom_to(sc, w, h, at.x as f64 * s, at.y as f64 * s);
        self.send_view();
      }
      PointerCmd::Right(at) => {
        // the palette, the commands for what is under the pointer first
        let over_panel = self.layout.covering().any(|b| b.rect.contains(at));
        let first: Vec<String> = if over_panel {
          ["panel.settings", "panel.min", "panel.max", "panel.undock", "panel.close", "panel.move", "panel.link"].map(String::from).to_vec()
        } else {
          self.pointer = Some(at);
          ["view.cursor", "view.zoom-in", "view.zoom-out", "view.one", "view.fit", "view.follow", "view.keep"].map(String::from).to_vec()
        };
        self.palette = Some(Palette { first, ..Palette::commands() });
        self.chrome_dirty = true;
      }
      PointerCmd::Move(_) => {}
    }
  }
}

const HALF_I64: i64 = 1 << 61;

fn group128(n: i128) -> String {
  if n <= u64::MAX as i128 {
    values::group(n as u64)
  } else {
    n.to_string()
  }
}
