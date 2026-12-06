//! Panels (ui/spec.html, Anatomy of the window: A panel; Snapping, and groups): moved and sized
//! by the pointer or by keys, snapped, linked into groups, minimized, maximized, closed,
//! undocked, and set up in the settings window.

use super::pages::{Field, Section, Value};
use super::*;
use crate::layout::Place;

/// A key move: ten points a press, one with Shift.
const KEY_STEP: f32 = 10.0;

impl App {
  /// The panel the panel keys act on: the focused one.
  fn focused_panel(&self) -> Option<PanelId> {
    match self.focus {
      Focus::Panel(p) => Some(p),
      Focus::Universe => None,
    }
  }

  pub(super) fn panel_action(&mut self, a: &str, arg: Arg) -> bool {
    let Some(id) = self.focused_panel() else {
      let label = self.keymap.row(a).map_or(a.to_string(), |r| r.label.clone());
      self.refuse(Refusal::NoPanel { asked: format!("Not done: {}", label.to_lowercase()) });
      return false;
    };
    match a {
      "panel.settings" => self.open_settings(super::pages::Section::Panel(id)),
      "panel.min" => self.toggle_shown(id, Shown::Min),
      "panel.max" => self.toggle_shown(id, Shown::Max),
      "panel.undock" => self.toggle_shown(id, Shown::Undocked),
      "panel.close" => self.close_panel(id),
      "panel.move" => {
        self.moving = Some((id, self.settings.board.clone()));
      }
      "panel.link" => {
        self.linking = true;
      }
      _ => return false,
    }
    let _ = arg;
    self.chrome_dirty = true;
    true
  }

  /// Min, Max or Undocked, or back to its place.
  fn toggle_shown(&mut self, id: PanelId, s: Shown) {
    let p = self.settings.board.panel_mut(id);
    p.shown = if p.shown == s { Shown::Open } else { s };
    if p.shown == Shown::Open {
      self.opened_count += 1;
      let n = self.opened_count + 100;
      self.settings.board.panel_mut(id).opened = n;
    }
    self.relayout();
  }

  fn close_panel(&mut self, id: PanelId) {
    if self.layout.small && self.settings.board.called == Some(id) {
      // over a small window, closed to its lamp: the board keeps it open for the larger window
      self.settings.board.called = None;
      self.relayout();
      return;
    }
    self.settings.board.panel_mut(id).shown = Shown::Closed;
    if self.focus == Focus::Panel(id) {
      self.focus = Focus::Universe;
    }
    if id == PanelId::Drawer {
      self.library.typing = false;
    }
    self.relayout();
  }

  /// Open a panel where it was (its lamp, its menu row, the palette).
  pub(super) fn open_panel(&mut self, id: PanelId) {
    self.opened_count += 1;
    let n = self.opened_count + 100;
    let p = self.settings.board.panel_mut(id);
    if matches!(p.shown, Shown::Closed | Shown::Min) {
      p.shown = Shown::Open;
    }
    p.opened = n;
    // over a small window it is the one panel open there
    self.settings.board.called = Some(id);
    self.relayout();
  }

  /// The drawer's key and grip: away, or back with its folders as they were.
  pub(super) fn toggle_drawer(&mut self) {
    let shown = self.settings.board.panel(PanelId::Drawer).shown;
    if matches!(shown, Shown::Open | Shown::Max | Shown::Min) && self.layout.panel(PanelId::Drawer).is_some_and(|b| b.shown != Shown::Closed) {
      self.close_panel(PanelId::Drawer);
    } else {
      self.open_panel(PanelId::Drawer);
    }
  }

  fn under(&self) -> Rect {
    Rect::from_min_max(pos2(0.0, layout::STRIP), pos2(self.size.x, self.size.y))
  }

  /// Put the panels of a group at new rectangles, anchored together to the edges the group is
  /// nearest, so that a smaller window moves them as one.
  fn place_group(&mut self, rects: &[(PanelId, Rect)]) {
    let whole = rects.iter().map(|r| r.1).reduce(|a, b| a.union(b)).unwrap_or(Rect::NOTHING);
    let anchor = Place::of(whole, self.size);
    for &(id, r) in rects {
      let place = if rects.len() > 1 { Place::anchored(r, self.size, anchor.ax, anchor.ay) } else { Place::of(r, self.size) };
      self.settings.board.panel_mut(id).place = place;
    }
    self.relayout();
  }

  fn rect_of(&self, id: PanelId) -> Rect {
    self.layout.panel(id).map_or(Rect::NOTHING, |b| b.rect)
  }

  pub(super) fn panel_cmd(&mut self, c: PanelCmd) {
    self.chrome_dirty = true;
    match c {
      PanelCmd::Begin(id, edges, at) => {
        self.focus = Focus::Panel(id);
        self.drag = Some(Drag { panel: id, edges, from: at, board: self.settings.board.clone(), seams: Vec::new(), cancelled: false });
      }
      PanelCmd::To(at, snapping) => self.drag_to(at, snapping),
      PanelCmd::End => {
        if let Some(d) = self.drag.take() {
          if d.cancelled {
            self.settings.board = d.board;
            self.relayout();
          }
        }
      }
      PanelCmd::Button(id, which) => {
        self.focus = Focus::Panel(id);
        let a = match which {
          "settings" => "panel.settings",
          "min" => "panel.min",
          "max" => "panel.max",
          "undock" => "panel.undock",
          _ => "panel.close",
        };
        self.panel_action(a, Arg::None);
      }
      PanelCmd::Chain(a, b) => {
        let on = !self.settings.board.linked(a, b);
        if layout::touching(self.rect_of(a), self.rect_of(b)).is_some() || !on {
          self.settings.board.set_link(a, b, on);
          let g: Vec<(PanelId, Rect)> = self.settings.board.group(a).into_iter().map(|p| (p, self.rect_of(p))).collect();
          self.place_group(&g);
        }
      }
      PanelCmd::Open(id) => self.open_panel(id),
      PanelCmd::Focus(id) => self.focus = Focus::Panel(id),
    }
  }

  /// A drag's pointer: the panel (and its group) follows from where it was taken, snapping
  /// unless Ctrl is held; never out of the window; Esc before letting go puts it back.
  fn drag_to(&mut self, at: Pos2, snapping: Snapping) {
    let Some(d) = self.drag.clone() else { return };
    if d.cancelled {
      return;
    }
    // every rectangle from the board as the drag began
    let size = self.size;
    let start = |id: PanelId| d.board.panel(id).place.rect(size);
    let delta = at - d.from;
    let under = self.under();
    if d.edges == Edges::default() {
      let group = d.board.group(d.panel);
      let whole = group.iter().map(|&p| start(p)).reduce(|a, b| a.union(b)).unwrap();
      let moved = whole.translate(delta);
      let others: Vec<Rect> = d.board.panels.iter().filter(|p| matches!(p.shown, Shown::Open | Shown::Min) && !group.contains(&p.id)).map(|p| p.place.rect(size)).collect();
      let (snapped, seams) = if snapping == Snapping::On { layout::snap_move(moved, &others, under) } else { (moved, Vec::new()) };
      let inside = keep_in(snapped, under);
      let shift = inside.min - whole.min;
      let rects: Vec<(PanelId, Rect)> = group.iter().map(|&p| (p, start(p).translate(shift))).collect();
      self.settings.board = d.board.clone();
      self.place_group(&rects);
      if let Some(dd) = &mut self.drag {
        dd.seams = seams;
      }
    } else {
      let r0 = start(d.panel);
      let mut r = r0;
      if d.edges.left {
        r.min.x += delta.x;
      }
      if d.edges.right {
        r.max.x += delta.x;
      }
      if d.edges.top {
        r.min.y += delta.y;
      }
      if d.edges.bottom {
        r.max.y += delta.y;
      }
      let others: Vec<Rect> = d.board.panels.iter().filter(|p| matches!(p.shown, Shown::Open | Shown::Min) && p.id != d.panel).map(|p| p.place.rect(size)).collect();
      let (mut r, seams) = if snapping == Snapping::On { layout::snap_resize(r, d.edges, &others, under) } else { (r, Vec::new()) };
      r = clamp_size(d.panel, r, d.edges, under);
      // a seam shared with a linked panel moves that panel's edge with it
      let mut rects = vec![(d.panel, r)];
      for p in &d.board.panels {
        if p.id == d.panel || !d.board.linked(d.panel, p.id) {
          continue;
        }
        let o = p.place.rect(size);
        let mut o2 = o;
        let e = 0.75;
        if d.edges.right && (o.min.x - r0.max.x).abs() < e {
          o2.min.x = r.max.x;
        }
        if d.edges.left && (o.max.x - r0.min.x).abs() < e {
          o2.max.x = r.min.x;
        }
        if d.edges.bottom && (o.min.y - r0.max.y).abs() < e {
          o2.min.y = r.max.y;
        }
        if d.edges.top && (o.max.y - r0.min.y).abs() < e {
          o2.max.y = r.min.y;
        }
        if o2 != o {
          let m = p.id.min_size();
          if o2.width() >= m.x && o2.height() >= m.y {
            rects.push((p.id, o2));
          } else {
            // the neighbour at its smallest: the seam stops there
            return;
          }
        }
      }
      self.settings.board = d.board.clone();
      for (id, r) in rects {
        let shown = self.settings.board.panel(id).shown;
        let anchor = self.settings.board.panel(id).place;
        self.settings.board.panel_mut(id).place = if shown == Shown::Open { Place::anchored(r, size, anchor.ax, anchor.ay) } else { anchor };
      }
      self.relayout();
      if let Some(dd) = &mut self.drag {
        dd.seams = seams;
      }
    }
  }

  /// After P M: the arrows move the panel in hand and its group, snapping; Shift by one point
  /// without; Ctrl moves its lower right corner. Enter keeps it.
  pub(super) fn move_key(&mut self, p: Press) -> bool {
    let Some((id, _)) = self.moving.clone() else { return false };
    if p.key == Key::Enter {
      self.moving = None;
      self.chrome_dirty = true;
      return true;
    }
    let Some(d) = Dir::of(p.key) else { return false };
    let (dx, dy) = d.step();
    let step = if p.mods.shift { 1.0 } else { KEY_STEP };
    let v = vec2(dx as f32 * step, dy as f32 * step);
    let snapping = if p.mods.shift { Snapping::Off } else { Snapping::On };
    let r = self.rect_of(id);
    let (from, edges) = if p.mods.ctrl { (r.max, Edges::LOWER_RIGHT) } else { (r.center(), Edges::default()) };
    self.drag = Some(Drag { panel: id, edges, from, board: self.settings.board.clone(), seams: Vec::new(), cancelled: false });
    self.drag_to(from + v, snapping);
    self.drag = None;
    self.chrome_dirty = true;
    true
  }

  /// P L and an arrow: link the panel snapped at that side, or unlink it.
  pub(super) fn link_side(&mut self, d: Dir) {
    let Some(id) = self.focused_panel() else { return };
    let r = self.rect_of(id);
    let other = self
      .layout
      .panels
      .iter()
      .filter(|b| b.id != id && matches!(b.shown, Shown::Open | Shown::Min))
      .find(|b| layout::touching(r, b.rect).is_some_and(|(side, _)| side == d))
      .map(|b| b.id);
    match other {
      Some(o) => self.panel_cmd(PanelCmd::Chain(id, o)),
      None => {
        let side = match d {
          Dir::Left => "left",
          Dir::Right => "right",
          Dir::Up => "top",
          Dir::Down => "bottom",
        };
        self.refuse(Refusal::NoNeighbour { side: side.into() });
      }
    }
  }

  /// The chains drawn: on the seam of every two panels that touch, lit where they are linked.
  pub fn chains(&self) -> Vec<(PanelId, PanelId, Pos2, bool)> {
    let shown: Vec<&layout::PanelBox> = self.layout.panels.iter().filter(|b| matches!(b.shown, Shown::Open | Shown::Min)).collect();
    let mut v = Vec::new();
    for (i, a) in shown.iter().enumerate() {
      for b in &shown[i + 1..] {
        if let Some((_, at)) = layout::touching(a.rect, b.rect) {
          v.push((a.id, b.id, at, self.settings.board.linked(a.id, b.id)));
        }
      }
    }
    v
  }

  /// The pointer over the window: which panels show their buttons.
  pub(super) fn hover(&mut self, at: Option<Pos2>) {
    let mut changed = false;
    for b in &self.layout.panels {
      let over = at.is_some_and(|p| b.rect.expand(2.0).contains(p)) && matches!(b.shown, Shown::Open | Shown::Min | Shown::Max);
      let was = self.hovered.get(&b.id).copied();
      match (over, was) {
        (true, Some(t)) if t == f64::INFINITY => {}
        (true, _) => {
          self.hovered.insert(b.id, f64::INFINITY);
          changed = true;
        }
        (false, Some(t)) if t == f64::INFINITY => {
          self.hovered.insert(b.id, self.now);
          changed = true;
        }
        _ => {}
      }
    }
    if changed {
      self.chrome_dirty = true;
    }
  }

  /// Whether a panel shows its five buttons: the pointer over it, or gone from it less than
  /// 0.3 s ago.
  pub fn buttons_shown(&self, id: PanelId) -> bool {
    !self.settings.pointer_off && self.hovered.get(&id).is_some_and(|t| *t == f64::INFINITY || self.now - *t < 0.3)
  }

  // ---- the settings window ----------------------------------------------------------------

  /// The settings window at a section, its first setting focused; it comes forward if it is
  /// open.
  /// The settings window at a section, as Windows' `/c` asks for the screensaver's.
  pub fn settings_at(&mut self, section: Section) {
    self.open_settings(section);
  }

  pub(super) fn open_settings(&mut self, section: Section) {
    let before = self.settings_window.as_ref().map_or_else(|| self.settings.clone(), |w| w.before.clone());
    let focused = self.page(section).iter().position(|s| s.field != Field::Note).unwrap_or(0);
    self.settings_window = Some(SettingsWindow { section, focused, sub: 0, typing: None, before });
    self.chrome_dirty = true;
  }

  pub(super) fn setting(&mut self, s: SettingCmd) {
    self.chrome_dirty = true;
    match s {
      SettingCmd::Set(id, i, v) => {
        if let Some(w) = &mut self.settings_window {
          w.section = id;
          w.focused = i;
          if let Value::Toggle(st) = v {
            w.sub = st as usize;
          }
        }
        self.set(id, i, v);
      }
      SettingCmd::Type(id, i) => {
        let text = match self.page(id).get(i).map(|s| s.field.clone()) {
          Some(Field::Text(t)) => t,
          _ => return,
        };
        if let Some(w) = &mut self.settings_window {
          w.section = id;
          w.focused = i;
          w.typing = Some(text);
        }
      }
      SettingCmd::Section(id) => {
        let focused = self.page(id).iter().position(|s| s.field != Field::Note).unwrap_or(0);
        if let Some(w) = &mut self.settings_window {
          w.section = id;
          w.focused = focused;
          w.sub = 0;
          w.typing = None;
        }
      }
      SettingCmd::Close(keep) => {
        if let Some(w) = self.settings_window.take() {
          if !keep {
            // what was changed since it opened goes back; the board stays as it is now
            let board = self.settings.board.clone();
            self.settings = w.before;
            self.settings.board = board;
          }
        }
      }
    }
  }

  /// Keys in the settings window: Up and Down through its settings, Page Up and Page Down
  /// through its sections, Left and Right a step of the focused value (a state, in a field of
  /// states), Space or Enter its switch, its button, its state, or typing into its text.
  pub(super) fn settings_key(&mut self, p: Press) -> bool {
    let Some(w) = self.settings_window.clone() else { return false };
    if let Some(t) = &w.typing {
      match p.key {
        Key::Enter => {
          let t = t.clone();
          if let Some(w) = &mut self.settings_window {
            w.typing = None;
          }
          self.setting(SettingCmd::Set(w.section, w.focused, Value::Text(t)));
        }
        Key::Backspace => {
          if let Some(t) = self.settings_window.as_mut().and_then(|w| w.typing.as_mut()) {
            t.pop();
          }
        }
        _ => {}
      }
      self.chrome_dirty = true;
      return true;
    }
    let page = self.page(w.section);
    let n = page.len();
    let sections = Section::ALL;
    let si = sections.iter().position(|s| *s == w.section).unwrap_or(0);
    let cur = page.get(w.focused).cloned();
    // a line of text takes no focus
    let skip = |i: usize| page.get(i).is_some_and(|s| s.field == Field::Note);
    match p.key {
      Key::Up => {
        let mut i = w.focused;
        while i > 0 {
          i -= 1;
          if !skip(i) {
            break;
          }
        }
        if let Some(w) = &mut self.settings_window {
          if !skip(i) {
            w.focused = i;
          }
          w.sub = 0;
        }
      }
      Key::Down => {
        if let Some(w) = &mut self.settings_window {
          w.focused = (w.focused + 1).min(n.saturating_sub(1));
          w.sub = 0;
        }
      }
      Key::PageUp | Key::PageDown => {
        let j = if p.key == Key::PageDown { (si + 1) % sections.len() } else { (si + sections.len() - 1) % sections.len() };
        self.setting(SettingCmd::Section(sections[j]));
      }
      Key::Left | Key::Right => {
        let up = p.key == Key::Right;
        match cur.as_ref().map(|s| &s.field) {
          Some(Field::States(v)) => {
            if let Some(w) = &mut self.settings_window {
              w.sub = if up { (w.sub + 1).min(v.len().saturating_sub(1)) } else { w.sub.saturating_sub(1) };
            }
          }
          _ => {
            if let Some(v) = cur.as_ref().and_then(|s| s.step(up)) {
              self.setting(SettingCmd::Set(w.section, w.focused, v));
            }
          }
        }
      }
      Key::Space | Key::Enter if p.mods == crate::keys::Mods::NONE => match cur.as_ref().map(|s| &s.field) {
        Some(Field::Switch(on)) => self.setting(SettingCmd::Set(w.section, w.focused, Value::Bool(!on))),
        Some(Field::States(_)) => self.setting(SettingCmd::Set(w.section, w.focused, Value::Toggle(w.sub as u8))),
        Some(Field::Button) => self.setting(SettingCmd::Set(w.section, w.focused, Value::Press)),
        Some(Field::Text(t)) => {
          let t = t.clone();
          if let Some(w) = &mut self.settings_window {
            w.typing = Some(t);
          }
        }
        _ => {}
      },
      _ => return false,
    }
    self.chrome_dirty = true;
    true
  }
}

use egui::Rect;

fn keep_in(r: Rect, bounds: Rect) -> Rect {
  let x = r.min.x.clamp(bounds.min.x, (bounds.max.x - r.width()).max(bounds.min.x));
  let y = r.min.y.clamp(bounds.min.y, (bounds.max.y - r.height()).max(bounds.min.y));
  Rect::from_min_size(pos2(x, y), r.size())
}

/// A resized rectangle kept between the panel's smallest readable size and the window under the
/// strip, the edges not dragged staying where they are.
fn clamp_size(id: PanelId, mut r: Rect, e: Edges, under: Rect) -> Rect {
  let m = id.min_size();
  r.min.x = r.min.x.max(under.min.x);
  r.min.y = r.min.y.max(under.min.y);
  r.max.x = r.max.x.min(under.max.x);
  r.max.y = r.max.y.min(under.max.y);
  if r.width() < m.x {
    if e.left {
      r.min.x = r.max.x - m.x;
    } else {
      r.max.x = r.min.x + m.x;
    }
  }
  if r.height() < m.y {
    if e.top {
      r.min.y = r.max.y - m.y;
    } else {
      r.max.y = r.min.y + m.y;
    }
  }
  r
}
