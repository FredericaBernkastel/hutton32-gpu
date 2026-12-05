//! The one function from the window's size and scale factor and the board to every region's
//! rectangle and state (ui/spec.html, Anatomy of the window: Sizes, and what gives way), and the
//! geometry of panels: where a panel stands, how it snaps, which panels touch.
//!
//! Everything here is in points, the unit egui lays out in; a point is `scale` device pixels.
//! Nothing here reads anything but its arguments.

use egui::{pos2, vec2, Pos2, Rect, Vec2};
use serde::{Deserialize, Serialize};

/// The top strip's height.
pub const STRIP: f32 = 44.0;
/// How near an edge comes before it snaps: nearer than this.
pub const SNAP: f32 = 10.0;
/// A panel's head: its icon, its name, and the five buttons at its right.
pub const HEAD: f32 = 28.0;
/// The size of a panel's button and of a chain.
pub const BUTTON: f32 = 22.0;
/// Under these the window is small: one menu button, panels one at a time.
pub const SMALL_W: f32 = 1280.0;
pub const SMALL_H: f32 = 720.0;
/// The board as drawn is for 2560 × 1440; under 1920 wide the tools leave the strip.
pub const FULL_W: f32 = 1920.0;
/// The smallest window Windows is allowed to make.
pub const MIN_W: f32 = 640.0;
pub const MIN_H: f32 = 360.0;

/// The panels of this release.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PanelId {
  Readout,
  Drawer,
}

impl PanelId {
  pub const ALL: [PanelId; 2] = [PanelId::Readout, PanelId::Drawer];

  pub fn name(self) -> &'static str {
    match self {
      PanelId::Readout => "Readout",
      PanelId::Drawer => "Patterns",
    }
  }
  pub fn icon(self) -> &'static str {
    match self {
      PanelId::Readout => "gauge",
      PanelId::Drawer => "library",
    }
  }
  /// Whether it stands on a plate with a head (the readout has neither).
  pub fn has_head(self) -> bool {
    !matches!(self, PanelId::Readout)
  }
  /// Its steps of detail: the least size each needs, in points, the smallest first.
  pub fn steps(self) -> &'static [Vec2] {
    const READOUT: [Vec2; 3] = [vec2(280.0, 92.0), vec2(320.0, 150.0), vec2(460.0, 300.0)];
    const DRAWER: [Vec2; 3] = [vec2(200.0, 140.0), vec2(280.0, 240.0), vec2(560.0, 420.0)];
    match self {
      PanelId::Readout => &READOUT,
      PanelId::Drawer => &DRAWER,
    }
  }
  pub fn min_size(self) -> Vec2 {
    self.steps()[0]
  }
  /// Where it stands on the board as shipped, at 2560 × 1440 (anchored to the nearest edges, so
  /// that any window keeps the distances).
  pub fn shipped(self) -> Place {
    match self {
      PanelId::Readout => Place { ax: Side::Start, ay: Side::Start, dx: 16.0, dy: 12.0, w: 520.0, h: 168.0 },
      PanelId::Drawer => Place { ax: Side::Start, ay: Side::Start, dx: 16.0, dy: 180.0, w: 340.0, h: 640.0 },
    }
  }
}

/// Which edge a panel keeps its distance from, on one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
  /// the left, or the strip's lower edge
  Start,
  /// the right, or the window's bottom
  End,
}

/// Where a panel stands: its size, and its distance from the edges it is nearest.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Place {
  pub ax: Side,
  pub ay: Side,
  pub dx: f32,
  pub dy: f32,
  pub w: f32,
  pub h: f32,
}

impl Place {
  /// Its rectangle in a window of `size` points.
  pub fn rect(&self, size: Vec2) -> Rect {
    let x = match self.ax {
      Side::Start => self.dx,
      Side::End => size.x - self.dx - self.w,
    };
    let y = match self.ay {
      Side::Start => STRIP + self.dy,
      Side::End => size.y - self.dy - self.h,
    };
    Rect::from_min_size(pos2(x, y), vec2(self.w, self.h))
  }
  /// The place of `r` in a window of `size`, anchored to the edges `r` is nearest.
  pub fn of(r: Rect, size: Vec2) -> Place {
    let (left, right) = (r.min.x, size.x - r.max.x);
    let (top, bottom) = (r.min.y - STRIP, size.y - r.max.y);
    let ax = if left <= right { Side::Start } else { Side::End };
    let ay = if top <= bottom { Side::Start } else { Side::End };
    Place { ax, ay, dx: if ax == Side::Start { left } else { right }, dy: if ay == Side::Start { top } else { bottom }, w: r.width(), h: r.height() }
  }
  /// The place of `r` anchored to given edges.
  pub fn anchored(r: Rect, size: Vec2, ax: Side, ay: Side) -> Place {
    Place {
      ax,
      ay,
      dx: if ax == Side::Start { r.min.x } else { size.x - r.max.x },
      dy: if ay == Side::Start { r.min.y - STRIP } else { size.y - r.max.y },
      w: r.width(),
      h: r.height(),
    }
  }
}

/// What a panel is on the board.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Shown {
  Open,
  /// its head alone, in its place
  Min,
  /// the window under the strip
  Max,
  /// gone from the board; its lamp, its menu row or the palette opens it again
  Closed,
  /// a window of its own
  Undocked,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Panel {
  pub id: PanelId,
  pub place: Place,
  pub shown: Shown,
  /// when it was last opened (a count): the later of two that would overlap gives way
  pub opened: u64,
}

/// A board: the panels with their places, and which are linked.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Board {
  pub panels: Vec<Panel>,
  /// pairs of linked panels, the lower id first
  pub links: Vec<(PanelId, PanelId)>,
  /// the panel opened over a small window, where every panel but the readout is closed to its
  /// lamp and one is open at a time
  #[serde(default)]
  pub called: Option<PanelId>,
}

impl Default for Board {
  fn default() -> Self {
    Board {
      panels: PanelId::ALL.iter().enumerate().map(|(i, &id)| Panel { id, place: id.shipped(), shown: Shown::Open, opened: i as u64 }).collect(),
      links: Vec::new(),
      called: None,
    }
  }
}

impl Board {
  pub fn panel(&self, id: PanelId) -> &Panel {
    self.panels.iter().find(|p| p.id == id).expect("every panel is on the board")
  }
  pub fn panel_mut(&mut self, id: PanelId) -> &mut Panel {
    self.panels.iter_mut().find(|p| p.id == id).expect("every panel is on the board")
  }
  pub fn linked(&self, a: PanelId, b: PanelId) -> bool {
    let k = if a < b { (a, b) } else { (b, a) };
    self.links.contains(&k)
  }
  pub fn set_link(&mut self, a: PanelId, b: PanelId, on: bool) {
    let k = if a < b { (a, b) } else { (b, a) };
    self.links.retain(|l| *l != k);
    if on && a != b {
      self.links.push(k);
    }
  }
  /// `id` and every panel joined to it by links, of those on the board in their places (a
  /// maximized, closed or undocked panel is out of its group while it is so).
  pub fn group(&self, id: PanelId) -> Vec<PanelId> {
    let in_place = |p: PanelId| matches!(self.panel(p).shown, Shown::Open | Shown::Min);
    let mut out = vec![id];
    if !in_place(id) {
      return out;
    }
    let mut i = 0;
    while i < out.len() {
      let a = out[i];
      for &(x, y) in &self.links {
        let other = if x == a {
          y
        } else if y == a {
          x
        } else {
          continue;
        };
        if in_place(other) && !out.contains(&other) {
          out.push(other);
        }
      }
      i += 1;
    }
    out
  }
}

/// How much of the top strip there is room for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strip {
  /// the menus as one button that opens them as a list
  pub menu_button: bool,
  /// the kinds of tools shown, of [`TOOL_KINDS`], the run's first
  pub tool_kinds: usize,
  pub file_name: bool,
}

/// The kinds of tools, in the order they stay: the run's, the view's, the file's, the switches.
pub const TOOL_KINDS: [(&str, &[&str]); 4] = [
  ("run", &["run.play", "run.step", "run.tick", "run.slower", "run.faster", "run.max", "run.rewind"]),
  ("view", &["view.zoom-out", "view.zoom-in", "view.fit", "view.one"]),
  ("file", &["file.open", "file.reload"]),
  ("switches", &["view.cursor", "view.follow", "frame.left", "keys.hints"]),
];
pub const TOOL_W: f32 = 30.0;
pub const TOOL_GAP: f32 = 10.0;
pub const NAME_W: f32 = 56.0;
pub const MENU_BUTTON_W: f32 = 44.0;
pub const FIELD_W: f32 = 240.0;
pub const FILE_W: f32 = 200.0;
pub const WINDOW_BUTTONS_W: f32 = 3.0 * 46.0;

/// The width of the menus' row, from their names (Rajdhani at the body size: 6.2 points a
/// character, 16 of padding a menu, as the chrome draws them).
pub fn menus_width(names: &[&str]) -> f32 {
  names.iter().map(|n| n.chars().count() as f32 * 6.2 + 16.0).sum()
}

fn tools_width(kinds: usize) -> f32 {
  TOOL_KINDS[..kinds].iter().map(|(_, t)| t.len() as f32 * TOOL_W + TOOL_GAP).sum()
}

/// A panel as the layout places it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanelBox {
  pub id: PanelId,
  pub rect: Rect,
  /// what it is drawn as: the board's, or given way (minimized where it would overlap, closed in
  /// a small window)
  pub shown: Shown,
  /// the step of detail that fits it whole
  pub step: usize,
}

/// Every region of the window.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
  pub size: Vec2,
  pub scale: f32,
  pub strip_rect: Rect,
  pub strip: Strip,
  pub panels: Vec<PanelBox>,
  /// the window is small: panels one at a time
  pub small: bool,
  /// the largest region no panel covers, where a pattern is fitted
  pub free: Rect,
  /// the message row, under the strip in the middle
  pub message: Rect,
  /// the keys panel, in the middle
  pub keys_panel: Rect,
  /// the palette's field in the strip, and the list that drops from it
  pub field: Rect,
  pub palette: Rect,
}

impl Layout {
  pub fn panel(&self, id: PanelId) -> Option<&PanelBox> {
    self.panels.iter().find(|p| p.id == id)
  }
  /// The viewport: all of the window.
  pub fn viewport(&self) -> Rect {
    Rect::from_min_size(Pos2::ZERO, self.size)
  }
  /// The panels that cover cells: on the board in their places or maximized.
  pub fn covering(&self) -> impl Iterator<Item = &PanelBox> {
    self.panels.iter().filter(|p| matches!(p.shown, Shown::Open | Shown::Min | Shown::Max))
  }
}

/// The step of detail of `id` that fits `size` whole.
pub fn step_for(id: PanelId, size: Vec2) -> usize {
  let s = id.steps();
  (0..s.len()).rev().find(|&i| s[i].x <= size.x + 0.5 && s[i].y <= size.y + 0.5).unwrap_or(0)
}

/// The rectangle of a panel shown as `shown` with its place at `r`.
fn shown_rect(id: PanelId, r: Rect, shown: Shown, under: Rect) -> Rect {
  match shown {
    Shown::Max => under,
    Shown::Min => {
      let h = if id.has_head() { HEAD } else { id.min_size().y };
      Rect::from_min_size(r.min, vec2(r.width(), h))
    }
    _ => r,
  }
}

/// Keep `r` inside `bounds` by moving it, and shrink it only where it is larger.
fn keep_inside(r: Rect, bounds: Rect) -> Rect {
  let w = r.width().min(bounds.width());
  let h = r.height().min(bounds.height());
  let x = r.min.x.clamp(bounds.min.x, bounds.max.x - w);
  let y = r.min.y.clamp(bounds.min.y, bounds.max.y - h);
  Rect::from_min_size(pos2(x, y), vec2(w, h))
}

/// The layout of the window: `size` in points at `scale` pixels a point, the board, and the
/// panel opened over a small window (the one that is open there, if any).
pub fn layout(size: Vec2, scale: f32, board: &Board, menu_names: &[&str]) -> Layout {
  let size = vec2(size.x.max(1.0), size.y.max(STRIP + 1.0));
  let small = size.x < SMALL_W || size.y < SMALL_H;
  let strip_rect = Rect::from_min_size(Pos2::ZERO, vec2(size.x, STRIP));
  let under = Rect::from_min_max(pos2(0.0, STRIP), pos2(size.x, size.y));

  // the strip: what stays, the run's tools last
  let menu_button = small;
  let menus = if menu_button { MENU_BUTTON_W } else { menus_width(menu_names) };
  let fixed = NAME_W + menus + FIELD_W + WINDOW_BUTTONS_W + 16.0;
  let mut file_name = size.x - fixed >= FILE_W + tools_width(TOOL_KINDS.len()) || size.x >= FULL_W;
  let room = size.x - fixed - if file_name { FILE_W } else { 0.0 };
  let mut tool_kinds = if size.x >= FULL_W { TOOL_KINDS.len() } else { (0..TOOL_KINDS.len()).rev().find(|&k| tools_width(k) <= room).unwrap_or(0) };
  while tool_kinds > 0 && tools_width(tool_kinds) > room {
    tool_kinds -= 1;
  }
  if fixed + tools_width(tool_kinds) + if file_name { FILE_W } else { 0.0 } > size.x {
    file_name = false;
  }
  let strip = Strip { menu_button, tool_kinds, file_name };
  let field_x = NAME_W + menus + tools_width(tool_kinds) + 8.0;
  let field = Rect::from_min_size(pos2(field_x.min(size.x - WINDOW_BUTTONS_W - FIELD_W), 8.0), vec2(FIELD_W, STRIP - 16.0));
  let palette = Rect::from_min_size(pos2(field.min.x.min(size.x - 520.0).max(0.0), STRIP), vec2(520.0f32.min(size.x), (size.y - STRIP - 8.0).min(460.0)));

  // the panels: each at its place, kept inside the window under the strip, a group as one
  let mut boxes: Vec<PanelBox> = Vec::new();
  let mut order: Vec<&Panel> = board.panels.iter().collect();
  order.sort_by_key(|p| p.opened);
  // in a small window: the readout, and the one panel called over the universe
  let small_open = if small { board.called.filter(|&c| c != PanelId::Readout && matches!(board.panel(c).shown, Shown::Open | Shown::Max)) } else { None };
  let mut placed: Vec<(PanelId, Rect)> = Vec::new();
  for p in &order {
    let mut shown = p.shown;
    if small && p.id != PanelId::Readout && Some(p.id) != small_open && shown != Shown::Undocked {
      shown = Shown::Closed;
    }
    let rect = keep_inside(p.place.rect(size), under);
    // a group moves as one: members keep their offsets from the group's own rectangle
    let rect = {
      let g = board.group(p.id);
      if g.len() > 1 {
        let whole = g.iter().map(|&q| board.panel(q).place.rect(size)).reduce(|a, b| a.union(b)).unwrap();
        let moved = keep_inside(whole, under);
        let d = moved.min - whole.min;
        keep_inside(p.place.rect(size).translate(d), under)
      } else {
        rect
      }
    };
    let mut r = shown_rect(p.id, rect, shown, under);
    if small && p.id == PanelId::Readout && shown == Shown::Open {
      // the readout's generation and state line, whole, in any window
      let m = p.id.min_size();
      r = keep_inside(Rect::from_min_size(r.min, vec2(r.width().max(m.x), r.height().max(m.y))), under);
    }
    if matches!(shown, Shown::Open) && !small {
      // the one opened later gives way: minimized, in its place
      let g = board.group(p.id);
      if placed.iter().any(|(q, o)| !g.contains(q) && o.intersects(r) && o.intersect(r).area() > 0.5) {
        shown = Shown::Min;
        r = shown_rect(p.id, rect, shown, under);
        if placed.iter().any(|(q, o)| !g.contains(q) && o.intersect(r).area() > 0.5) {
          shown = Shown::Closed;
        }
      }
    }
    if matches!(shown, Shown::Open | Shown::Min) {
      placed.push((p.id, r));
    }
    let step = if shown == Shown::Max { p.id.steps().len() - 1 } else { step_for(p.id, r.size()) };
    boxes.push(PanelBox { id: p.id, rect: r, shown, step });
  }
  boxes.sort_by_key(|b| b.id);

  let covered: Vec<Rect> = boxes.iter().filter(|b| matches!(b.shown, Shown::Open | Shown::Min | Shown::Max)).map(|b| b.rect).collect();
  let free = largest_free(under, &covered);
  let mw = (size.x - 2.0 * 24.0).min(960.0);
  let message = Rect::from_min_size(pos2((size.x - mw) / 2.0, STRIP + 6.0), vec2(mw, 34.0));
  let kw = (size.x - 32.0).min(1240.0);
  let kh = (size.y - STRIP - 32.0).min(420.0);
  let keys_panel = Rect::from_min_size(pos2((size.x - kw) / 2.0, STRIP + (size.y - STRIP - kh) / 2.0), vec2(kw, kh));
  Layout { size, scale, strip_rect, strip, panels: boxes, small, free, message, keys_panel, field, palette }
}

/// The largest rectangle of `bounds` that none of `covered` overlaps.
pub fn largest_free(bounds: Rect, covered: &[Rect]) -> Rect {
  let mut xs: Vec<f32> = vec![bounds.min.x, bounds.max.x];
  let mut ys: Vec<f32> = vec![bounds.min.y, bounds.max.y];
  for c in covered {
    for x in [c.min.x, c.max.x] {
      if x > bounds.min.x && x < bounds.max.x {
        xs.push(x);
      }
    }
    for y in [c.min.y, c.max.y] {
      if y > bounds.min.y && y < bounds.max.y {
        ys.push(y);
      }
    }
  }
  xs.sort_by(f32::total_cmp);
  xs.dedup();
  ys.sort_by(f32::total_cmp);
  ys.dedup();
  let mut best = Rect::NOTHING;
  let mut best_area = 0.0;
  for (i, &x0) in xs.iter().enumerate() {
    for &x1 in &xs[i + 1..] {
      for (j, &y0) in ys.iter().enumerate() {
        for &y1 in &ys[j + 1..] {
          let r = Rect::from_min_max(pos2(x0, y0), pos2(x1, y1));
          let a = r.area();
          if a <= best_area {
            continue;
          }
          if covered.iter().all(|c| c.intersect(r).area() <= 0.01 || !c.intersects(r)) {
            best = r;
            best_area = a;
          }
        }
      }
    }
  }
  if best_area == 0.0 {
    bounds
  } else {
    best
  }
}

/// A seam: where a dragged panel meets an edge it snapped to, as a line to light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seam {
  pub a: Pos2,
  pub b: Pos2,
}

/// Overlap of two intervals, positive where they share some length.
fn shared(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
  a1.min(b1) - a0.max(b0)
}

/// Snap a rectangle being moved: an edge within [`SNAP`] of an edge it faces, along a stretch
/// the two share (another panel's, the window's, the strip's lower edge), jumps onto it, and an
/// end then within [`SNAP`] of the other's end lines up with it. `bounds` is the window under
/// the strip. Returns the rectangle and the seams to light.
pub fn snap_move(r: Rect, others: &[Rect], bounds: Rect) -> (Rect, Vec<Seam>) {
  // horizontal: the best dx, from panels' facing edges and the window's sides
  let mut best_x: Option<(f32, Option<Rect>)> = None;
  let mut consider_x = |d: f32, o: Option<Rect>| {
    if d.abs() < SNAP && best_x.is_none_or(|(b, _)| d.abs() < b.abs()) {
      best_x = Some((d, o));
    }
  };
  for o in others {
    if shared(r.min.y, r.max.y, o.min.y, o.max.y) > 0.0 {
      consider_x(o.max.x - r.min.x, Some(*o));
      consider_x(o.min.x - r.max.x, Some(*o));
    }
  }
  consider_x(bounds.min.x - r.min.x, None);
  consider_x(bounds.max.x - r.max.x, None);
  let mut best_y: Option<(f32, Option<Rect>)> = None;
  let mut consider_y = |d: f32, o: Option<Rect>| {
    if d.abs() < SNAP && best_y.is_none_or(|(b, _)| d.abs() < b.abs()) {
      best_y = Some((d, o));
    }
  };
  for o in others {
    if shared(r.min.x, r.max.x, o.min.x, o.max.x) > 0.0 {
      consider_y(o.max.y - r.min.y, Some(*o));
      consider_y(o.min.y - r.max.y, Some(*o));
    }
  }
  consider_y(bounds.min.y - r.min.y, None);
  consider_y(bounds.max.y - r.max.y, None);

  let mut out = r;
  let mut seams = Vec::new();
  if let Some((d, o)) = best_x {
    out = out.translate(vec2(d, 0.0));
    // side by side: line up a top or a bottom within reach, unless an edge snapped vertically
    if let (Some(o), None) = (o, best_y) {
      let dt = o.min.y - out.min.y;
      let db = o.max.y - out.max.y;
      let e = if dt.abs() <= db.abs() { dt } else { db };
      if e.abs() < SNAP {
        out = out.translate(vec2(0.0, e));
      }
    }
  }
  if let Some((d, o)) = best_y {
    out = out.translate(vec2(0.0, d));
    if let (Some(o), None) = (o, best_x) {
      let dl = o.min.x - out.min.x;
      let dr = o.max.x - out.max.x;
      let e = if dl.abs() <= dr.abs() { dl } else { dr };
      if e.abs() < SNAP {
        out = out.translate(vec2(e, 0.0));
      }
    }
  }
  if let Some((_, o)) = best_x {
    let x = if (out.min.x - o.map_or(bounds.min.x, |o| o.max.x)).abs() < 0.5 { out.min.x } else { out.max.x };
    let (y0, y1) = o.map_or((out.min.y, out.max.y), |o| (out.min.y.max(o.min.y), out.max.y.min(o.max.y)));
    seams.push(Seam { a: pos2(x, y0), b: pos2(x, y1) });
  }
  if let Some((_, o)) = best_y {
    let y = if (out.min.y - o.map_or(bounds.min.y, |o| o.max.y)).abs() < 0.5 { out.min.y } else { out.max.y };
    let (x0, x1) = o.map_or((out.min.x, out.max.x), |o| (out.min.x.max(o.min.x), out.max.x.min(o.max.x)));
    seams.push(Seam { a: pos2(x0, y), b: pos2(x1, y) });
  }
  (out, seams)
}

/// The edges a resize drags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Edges {
  pub left: bool,
  pub right: bool,
  pub top: bool,
  pub bottom: bool,
}

impl Edges {
  pub const LOWER_RIGHT: Edges = Edges { left: false, right: true, top: false, bottom: true };
}

/// Snap the edges being dragged in a resize, as [`snap_move`] snaps a move.
pub fn snap_resize(r: Rect, edges: Edges, others: &[Rect], bounds: Rect) -> (Rect, Vec<Seam>) {
  let mut out = r;
  let mut seams = Vec::new();
  let near = |v: f32, targets: &[f32]| targets.iter().map(|t| t - v).filter(|d| d.abs() < SNAP).min_by(|a, b| a.abs().total_cmp(&b.abs()));
  let xs_l: Vec<f32> = others.iter().filter(|o| shared(r.min.y, r.max.y, o.min.y, o.max.y) > 0.0).map(|o| o.max.x).chain([bounds.min.x]).collect();
  let xs_r: Vec<f32> = others.iter().filter(|o| shared(r.min.y, r.max.y, o.min.y, o.max.y) > 0.0).map(|o| o.min.x).chain([bounds.max.x]).collect();
  let ys_t: Vec<f32> = others.iter().filter(|o| shared(r.min.x, r.max.x, o.min.x, o.max.x) > 0.0).map(|o| o.max.y).chain([bounds.min.y]).collect();
  let ys_b: Vec<f32> = others.iter().filter(|o| shared(r.min.x, r.max.x, o.min.x, o.max.x) > 0.0).map(|o| o.min.y).chain([bounds.max.y]).collect();
  if edges.left {
    if let Some(d) = near(r.min.x, &xs_l) {
      out.min.x += d;
      seams.push(Seam { a: pos2(out.min.x, out.min.y), b: pos2(out.min.x, out.max.y) });
    }
  }
  if edges.right {
    if let Some(d) = near(r.max.x, &xs_r) {
      out.max.x += d;
      seams.push(Seam { a: pos2(out.max.x, out.min.y), b: pos2(out.max.x, out.max.y) });
    }
  }
  if edges.top {
    if let Some(d) = near(r.min.y, &ys_t) {
      out.min.y += d;
      seams.push(Seam { a: pos2(out.min.x, out.min.y), b: pos2(out.max.x, out.min.y) });
    }
  }
  if edges.bottom {
    if let Some(d) = near(r.max.y, &ys_b) {
      out.max.y += d;
      seams.push(Seam { a: pos2(out.min.x, out.max.y), b: pos2(out.max.x, out.max.y) });
    }
  }
  (out, seams)
}

/// Where two panels touch: the side of `a` that `b` is at, and the middle of the stretch they
/// share (where the chain goes); `None` where they do not touch.
pub fn touching(a: Rect, b: Rect) -> Option<(crate::keys::Dir, Pos2)> {
  use crate::keys::Dir;
  const E: f32 = 0.75;
  let sy = shared(a.min.y, a.max.y, b.min.y, b.max.y);
  let sx = shared(a.min.x, a.max.x, b.min.x, b.max.x);
  if sy > 1.0 {
    let my = (a.min.y.max(b.min.y) + a.max.y.min(b.max.y)) / 2.0;
    if (a.max.x - b.min.x).abs() < E {
      return Some((Dir::Right, pos2(a.max.x, my)));
    }
    if (a.min.x - b.max.x).abs() < E {
      return Some((Dir::Left, pos2(a.min.x, my)));
    }
  }
  if sx > 1.0 {
    let mx = (a.min.x.max(b.min.x) + a.max.x.min(b.max.x)) / 2.0;
    if (a.max.y - b.min.y).abs() < E {
      return Some((Dir::Down, pos2(mx, a.max.y)));
    }
    if (a.min.y - b.max.y).abs() < E {
      return Some((Dir::Up, pos2(mx, a.min.y)));
    }
  }
  None
}
