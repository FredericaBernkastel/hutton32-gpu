//! The chrome: everything egui lays out over the universe, built from a [`Scene`] (ui/spec.html,
//! Anatomy of the window). It names every control in AccessKit's tree by its action's label, so
//! that hint letters and tests find it by name, and it hands back what a person did as
//! [`Command`]s; it calls nothing and asks no clock.
//!
//! The numbers that change by themselves are not laid out here: a [`Slot`] is left for each, a
//! paint callback in egui's order, which the renderer writes at every frame
//! ([`super::gpu`]).

use egui::{pos2, vec2, Align, Align2, Color32, Id, Layout as ELayout, Order, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};

use super::{
  gpu::{CellsCallback, SlotCallback},
  icons::{Icons, SIDE},
  theme::{self, Ink},
};
use crate::{
  app::{
    hint_labels,
    scene::{Scene, Slot},
    Command, Control, DrawerCmd, Focus, PanelCmd, PointerCmd, Request, SettingCmd, Snapping,
  },
  keys::Arg,
  layout::{Edges, PanelBox, PanelId, Shown, HEAD},
};

/// The characters a slot's text is written with: the renderer finds each in egui's atlas.
pub const CHARSET: &str = "0123456789,.×^ -+:/·abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// A face of the slots: its glyphs in egui's atlas, at the build's scale.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Face {
  /// from the top of a line to its baseline, in points
  pub baseline: f32,
  pub height: f32,
  pub glyphs: Vec<Glyph>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
  pub chr: char,
  pub uv_min: [u16; 2],
  pub uv_max: [u16; 2],
  pub offset: Vec2,
  pub advance: f32,
}

impl Face {
  pub fn glyph(&self, c: char) -> Option<&Glyph> {
    self.glyphs.iter().find(|g| g.chr == c)
  }
  /// The width of `chars` digits.
  pub fn digits(&self, chars: usize) -> f32 {
    self.glyph('0').map_or(10.0, |g| g.advance) * chars as f32
  }
}

/// The faces slots are written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaceId {
  /// the generation, the largest thing on screen
  Big = 0,
  /// the numbers of the state line and the pattern's line
  Num = 1,
}

/// A slot as a build placed it. A number that changes by itself is written in a monospace face,
/// at the right of its slot where it grows and shrinks (a rate, a count), so that none of its
/// digits moves; the generation, which only grows, from the left.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotPlace {
  pub slot: Slot,
  pub rect: Rect,
  pub face: FaceId,
  pub color: Color32,
  pub align: Align,
}

/// What a build hands back.
#[derive(Default)]
pub struct Out {
  pub intents: Vec<Command>,
  pub controls: Vec<Control>,
  pub slots: Vec<SlotPlace>,
  pub faces: Vec<Face>,
}

/// The chrome's own state between builds.
#[derive(Default)]
pub struct Chrome {
  icons: Icons,
  installed: bool,
  mono: Option<Vec<u8>>,
  last_pointer: Option<Pos2>,
}

fn face(ui: &Ui, font: egui::FontId) -> Face {
  let g = ui.painter().layout_no_wrap(CHARSET.into(), font, Color32::WHITE);
  let mut f = Face { height: g.size().y, ..Default::default() };
  if let Some(row) = g.rows.first() {
    for gl in &row.row.glyphs {
      f.baseline = row.pos.y + gl.pos.y;
      f.glyphs.push(Glyph { chr: gl.chr, uv_min: gl.uv_rect.min, uv_max: gl.uv_rect.max, offset: gl.uv_rect.offset, advance: gl.advance_width });
    }
  }
  f
}

fn font_of(f: FaceId) -> egui::FontId {
  match f {
    FaceId::Big => theme::num_of(&theme::big()),
    // as the numbers among words are set (theme::job): a tenth under the words' size
    FaceId::Num => egui::FontId::new(theme::body().size * theme::NUM_SCALE, theme::numbers()),
  }
}

impl Chrome {
  /// A chrome with Cascadia Mono's bytes for file names, where Windows has it.
  pub fn new(mono: Option<Vec<u8>>) -> Chrome {
    Chrome { mono, ..Default::default() }
  }

  /// Fonts and style on the context: once, before the first build.
  pub fn install(&mut self, ctx: &egui::Context) {
    if !self.installed {
      theme::install(ctx, self.mono.take());
      self.installed = true;
    }
  }

  /// Build one panel filling a window of its own (an undocked panel): its content alone, at the
  /// step of detail the window's size fits.
  pub fn panel_window(&mut self, ui: &mut Ui, scene: &Scene, id: PanelId) -> Out {
    let ctx = ui.ctx().clone();
    self.install(&ctx);
    let mut b = Build { ctx: ctx.clone(), scene, out: Out::default(), icons: &mut self.icons };
    b.out.faces = vec![face(ui, font_of(FaceId::Big)), face(ui, font_of(FaceId::Num))];
    let rect = ui.max_rect();
    ui.painter().rect_filled(rect, 0.0, Ink::plate());
    let p = PanelBox { id, rect, shown: Shown::Open, step: crate::layout::step_for(id, rect.size()) };
    b.content(ui, &p, rect.shrink(8.0));
    b.out
  }

  /// Build the chrome of `scene` in `ui` (the whole window).
  pub fn ui(&mut self, ui: &mut Ui, scene: &Scene) -> Out {
    let ctx = ui.ctx().clone();
    self.install(&ctx);
    let mut b = Build { ctx: ctx.clone(), scene, out: Out::default(), icons: &mut self.icons };
    b.out.faces = vec![face(ui, font_of(FaceId::Big)), face(ui, font_of(FaceId::Num))];
    b.universe(ui);
    b.card();
    if scene.clean {
      // nothing but the universe: a key's name for a second, the screensaver's entry fading
      b.over_clean();
      b.palette();
      b.settings();
      return b.out;
    }
    for p in &scene.layout.panels {
      if matches!(p.shown, Shown::Open | Shown::Min | Shown::Max) {
        b.panel(p);
      }
    }
    b.chains();
    b.strip();
    b.lamps();
    b.message();
    b.palette();
    b.keys_panel();
    b.settings();
    b.hints();
    // the pointer, for the panels' buttons and the zoom about it
    let p = ctx.input(|i| i.pointer.latest_pos());
    if p != self.last_pointer {
      self.last_pointer = p;
      b.out.intents.push(Command::Pointer(PointerCmd::Move(p)));
    }
    b.out
  }
}

/// What an icon button is: its icon, its action's label and key, whether it is a switch that is on,
/// whether it can run now (and why not), and what a click does.
struct Btn<'a> {
  icon: &'a str,
  label: &'a str,
  key: Option<&'a str>,
  on: bool,
  enabled: Result<(), String>,
  command: Command,
}

/// One build.
struct Build<'a> {
  ctx: egui::Context,
  scene: &'a Scene,
  out: Out,
  icons: &'a mut Icons,
}

impl Build<'_> {
  fn area(&self, id: impl std::hash::Hash + std::fmt::Debug, at: Pos2, order: Order) -> egui::Area {
    egui::Area::new(Id::unique(id)).fixed_pos(at).order(order).constrain(false).interactable(true)
  }

  fn control(&mut self, r: &egui::Response, label: &str, command: Command) {
    let enabled = r.enabled();
    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, enabled, label));
    self.out.controls.push(Control { label: label.to_string(), rect: r.rect, command: command.clone() });
    if r.clicked() {
      self.out.intents.push(command);
    }
  }

  fn icon(&mut self, name: &str) -> Option<egui::TextureId> {
    self.icons.get(&self.ctx, name)
  }

  /// An icon button: its action's label for its name, its key in its tip.
  fn icon_button(&mut self, ui: &mut Ui, b: Btn<'_>) -> egui::Response {
    let Btn { icon, label, key, on, enabled, command } = b;
    let tint = if on { Ink::accent() } else { Ink::ink() };
    let img = self.icon(icon).map(|t| egui::Image::new(egui::load::SizedTexture::new(t, vec2(SIDE, SIDE))).tint(tint));
    let btn = match img {
      Some(i) => egui::Button::image(i),
      None => egui::Button::new(label.chars().next().map(String::from).unwrap_or_default()),
    }
    .selected(on)
    .min_size(vec2(26.0, 26.0));
    let ok = enabled.is_ok();
    let mut r = ui.add_enabled(ok, btn);
    let tip = match (&enabled, key) {
      (Err(why), _) => format!("{label}: {why}"),
      (Ok(()), Some(k)) => format!("{label}  {k}"),
      (Ok(()), None) => label.to_string(),
    };
    r = if ok { r.on_hover_text(tip) } else { r.on_disabled_hover_text(tip) };
    self.control(&r, label, command);
    r
  }

  /// A slot for a number the renderer writes, `chars` digits wide.
  fn slot(&mut self, ui: &mut Ui, slot: Slot, face: FaceId, chars: usize, color: Color32) {
    let f = &self.out.faces[face as usize];
    let size = vec2(f.digits(chars), f.height);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, SlotCallback { slot }));
    let align = if matches!(slot, Slot::Generation) { Align::Min } else { Align::Max };
    self.out.slots.push(SlotPlace { slot, rect, face, color, align });
  }

  // ---- the universe ---------------------------------------------------------------------

  fn universe(&mut self, _ui: &mut Ui) {
    let size = self.scene.size;
    let scene = self.scene;
    let inner = self.area("universe", Pos2::ZERO, Order::Background).show(&self.ctx.clone(), |ui| {
      let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
      ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, CellsCallback));
      if scene.focus == Focus::Universe {
        ui.painter().rect_stroke(rect.shrink(1.0), 0.0, Stroke::new(1.0, Ink::accent().gamma_multiply(0.5)), StrokeKind::Inside);
      }
      resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Canvas, true, "The universe"));
      resp
    });
    let r = inner.inner;
    if scene.pointer_off {
      return;
    }
    if r.clicked() {
      if let Some(p) = r.interact_pointer_pos() {
        self.out.intents.push(Command::Pointer(PointerCmd::Click(p)));
      }
    }
    if r.secondary_clicked() {
      if let Some(p) = r.interact_pointer_pos() {
        self.out.intents.push(Command::Pointer(PointerCmd::Right(p)));
      }
    }
    if r.dragged() {
      let d = r.drag_delta();
      if d != Vec2::ZERO {
        self.out.intents.push(Command::Pointer(PointerCmd::Drag(d)));
      }
    }
    if r.hovered() {
      let (notches, at) = self.ctx.input(|i| {
        let n: f32 = i
          .events
          .iter()
          .filter_map(
            |e| if let egui::Event::MouseWheel { delta, unit, .. } = e { Some(if *unit == egui::MouseWheelUnit::Point { delta.y / 40.0 } else { delta.y }) } else { None },
          )
          .sum();
        (n, i.pointer.hover_pos())
      });
      if notches.abs() >= 0.5 {
        if let Some(at) = at {
          let fine = self.ctx.input(|i| i.modifiers.ctrl);
          self.out.intents.push(Command::Pointer(if fine { PointerCmd::Nudge(notches, at) } else { PointerCmd::Wheel(notches, at) }));
        }
      }
    }
  }

  // ---- the top strip ----------------------------------------------------------------------

  fn strip(&mut self) {
    let s = self.scene;
    let rect = s.layout.strip_rect;
    let ctx = self.ctx.clone();
    self.area("strip", Pos2::ZERO, Order::Middle).show(&ctx, |ui| {
      ui.set_min_size(rect.size());
      ui.painter().rect_filled(rect, 0.0, Ink::plate());
      ui.painter().line_segment([rect.left_bottom(), rect.right_bottom()], Stroke::new(1.0, Ink::line()));
      // dragging the strip moves the window, as Windows' title bar does
      let drag = ui.interact(rect, Id::unique("strip drag"), Sense::click_and_drag());
      if drag.drag_started() {
        self.out.intents.push(Command::Window(Request::DragWindow));
      }
      if drag.double_clicked() {
        self.out.intents.push(Command::Window(Request::MaximizeToggle));
      }
      let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink2(vec2(8.0, 6.0))).layout(ELayout::left_to_right(Align::Center)));
      let ui = &mut child;
      ui.label(theme::job("GHL", theme::label(), Ink::accent()));
      ui.add_space(8.0);
      if s.layout.strip.menu_button {
        let menus = s.menus.clone();
        ui.menu_button("Menus", |ui| {
          for (name, rows) in &menus {
            ui.menu_button(name, |ui| self.menu_rows(ui, rows));
          }
        })
        .response
        .widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Menus"));
      } else {
        let menus = s.menus.clone();
        for (name, rows) in &menus {
          let r = ui.menu_button(name, |ui| self.menu_rows(ui, rows)).response;
          // a menu's title is a control: its hint letters show its rows in the palette
          self.out.controls.push(Control { label: name.clone(), rect: r.rect, command: Command::Menu(name.clone()) });
        }
      }
      ui.add_space(12.0);
      let tools = s.tools.clone();
      let mut kind = usize::MAX;
      for t in &tools {
        if t.kind != kind && kind != usize::MAX {
          ui.add_space(10.0);
        }
        kind = t.kind;
        let label = if t.action == "run.play" && t.icon == "pause" { "Pause".to_string() } else { t.label.clone() };
        self.icon_button(ui, Btn { icon: &t.icon, label: &label, key: t.key.as_deref(), on: t.on == Some(true), enabled: t.enabled.clone(), command: Command::act(&t.action) });
      }
      // the right end, from the right: Windows' buttons, the file's name, the palette's field
      ui.with_layout(ELayout::right_to_left(Align::Center), |ui| {
        self.icon_button(ui, Btn { icon: "x", label: "Quit", key: Some("Ctrl+Q"), on: false, enabled: Ok(()), command: Command::act("frame.quit") });
        self.icon_button(
          ui,
          Btn { icon: "square", label: "Maximize or restore the window", key: None, on: false, enabled: Ok(()), command: Command::Window(Request::MaximizeToggle) },
        );
        self.icon_button(ui, Btn { icon: "minus", label: "Minimize the window", key: None, on: false, enabled: Ok(()), command: Command::Window(Request::Minimize) });
        ui.add_space(8.0);
        if s.layout.strip.file_name {
          ui.label(theme::job(&s.title, theme::mono(), Ink::ink2()));
          ui.add_space(8.0);
        }
        let field = s.layout.field;
        let text = match &s.palette {
          Some((_, t, ..)) if !t.is_empty() => t.clone(),
          _ => "Find a command".to_string(),
        };
        let btn = egui::Button::new(theme::job(&format!("{text}   Ctrl+K"), theme::body(), Ink::ink3()))
          .min_size(vec2(field.width(), field.height()))
          .stroke(Stroke::new(1.0, if s.palette.is_some() { Ink::accent() } else { Ink::line() }));
        let r = ui.add(btn);
        self.control(&r, "Find a command", Command::act("keys.palette"));
      });
    });
  }

  fn menu_rows(&mut self, ui: &mut Ui, rows: &[crate::app::scene::MenuRow]) {
    ui.set_min_width(340.0);
    for r in rows {
      let key = r.key.clone().unwrap_or_default();
      let label = match (&r.enabled, r.on) {
        (Err(why), _) => format!("{}   ({why})", r.label),
        (Ok(()), Some(true)) => format!("{}   (on)", r.label),
        _ => r.label.clone(),
      };
      let img = self.icon(&r.icon).map(|t| egui::Image::new(egui::load::SizedTexture::new(t, vec2(SIDE, SIDE))).tint(Ink::ink()));
      let text = theme::job(&label, theme::body(), Ink::ink());
      let mut btn = match img {
        Some(i) => egui::Button::image_and_text(i, text),
        None => egui::Button::new(text),
      };
      btn = btn.shortcut_text(theme::job(&key, theme::mono(), Ink::ink2())).min_size(vec2(ui.available_width(), 22.0));
      let resp = ui.add_enabled(r.enabled.is_ok(), btn);
      let clicked = resp.clicked();
      let enabled = r.enabled.is_ok();
      let rl = r.label.clone();
      resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::MenuItem, enabled, &rl));
      self.out.controls.push(Control { label: r.label.clone(), rect: resp.rect, command: Command::act(&r.action) });
      if clicked {
        self.out.intents.push(Command::act(&r.action));
        ui.close();
      }
    }
  }

  // ---- panels -----------------------------------------------------------------------------

  fn panel(&mut self, p: &PanelBox) {
    let s = self.scene;
    let rect = p.rect;
    let ctx = self.ctx.clone();
    let focused = s.focus == Focus::Panel(p.id);
    self.area(("panel", p.id), rect.min, Order::Middle).show(&ctx, |ui| {
      ui.set_min_size(rect.size());
      ui.set_max_size(rect.size());
      let painter = ui.painter().clone();
      if p.id.has_head() {
        painter.rect_filled(rect, 0.0, Ink::plate().gamma_multiply(0.94));
        painter.rect_stroke(rect, 0.0, Stroke::new(1.0, Ink::line()), StrokeKind::Inside);
      }
      if focused {
        painter.rect_stroke(rect, 0.0, Stroke::new(1.0, Ink::accent()), StrokeKind::Inside);
      }
      if s.moving == Some(p.id) {
        painter.rect_stroke(rect.expand(2.0), 0.0, Stroke::new(1.0, Ink::hot()), StrokeKind::Outside);
      }
      // moved by its head, or anywhere where it has none; sized by its edges
      let head = if p.id.has_head() { Rect::from_min_size(rect.min, vec2(rect.width(), HEAD)) } else { rect };
      let grip = ui.interact(head, Id::unique(("grip", p.id)), Sense::click_and_drag());
      self.drag_intents(&grip, p.id, Edges::default());
      if grip.clicked() {
        self.out.intents.push(Command::Panel(PanelCmd::Focus(p.id)));
      }
      if p.shown != Shown::Max {
        self.edges(ui, p);
      }
      if p.id.has_head() {
        let mut head_ui = ui.new_child(egui::UiBuilder::new().max_rect(head.shrink2(vec2(8.0, 4.0))).layout(ELayout::left_to_right(Align::Center)));
        if let Some(t) = self.icon(p.id.icon()) {
          head_ui.add(egui::Image::new(egui::load::SizedTexture::new(t, vec2(SIDE, SIDE))).tint(Ink::ink2()));
        }
        head_ui.label(theme::job(p.id.name(), theme::label(), Ink::ink()));
      }
      if s.buttons.contains(&p.id) {
        self.buttons(ui, p);
      }
      if p.shown == Shown::Min && p.id.has_head() {
        return;
      }
      let content = if p.id.has_head() { Rect::from_min_max(pos2(rect.min.x, rect.min.y + HEAD), rect.max).shrink(8.0) } else { rect.shrink(4.0) };
      self.content(ui, p, content);
    });
  }

  /// What a panel shows, in `content`.
  fn content(&mut self, ui: &mut Ui, p: &PanelBox, content: Rect) {
    let mut cui = ui.new_child(egui::UiBuilder::new().max_rect(content).layout(ELayout::top_down(Align::Min)));
    cui.set_clip_rect(content);
    match p.id {
      PanelId::Readout => self.readout(&mut cui, p.step),
      PanelId::Drawer => self.drawer(&mut cui, p.step),
    }
  }

  fn drag_intents(&mut self, r: &egui::Response, id: PanelId, edges: Edges) {
    if self.scene.pointer_off {
      return;
    }
    if r.drag_started() {
      if let Some(p) = r.interact_pointer_pos() {
        self.out.intents.push(Command::Panel(PanelCmd::Begin(id, edges, p)));
      }
    } else if r.dragged() {
      if let Some(p) = r.interact_pointer_pos() {
        let snapping = if self.ctx.input(|i| i.modifiers.ctrl) { Snapping::Off } else { Snapping::On };
        self.out.intents.push(Command::Panel(PanelCmd::To(p, snapping)));
      }
    }
    if r.drag_stopped() {
      self.out.intents.push(Command::Panel(PanelCmd::End));
    }
  }

  /// The edges and corners a panel is sized by.
  fn edges(&mut self, ui: &mut Ui, p: &PanelBox) {
    const T: f32 = 5.0;
    let r = p.rect;
    let zones: [(Edges, Rect, egui::CursorIcon); 8] = [
      (Edges { left: true, ..Default::default() }, Rect::from_min_max(r.min, pos2(r.min.x + T, r.max.y)), egui::CursorIcon::ResizeHorizontal),
      (Edges { right: true, ..Default::default() }, Rect::from_min_max(pos2(r.max.x - T, r.min.y), r.max), egui::CursorIcon::ResizeHorizontal),
      (Edges { top: true, ..Default::default() }, Rect::from_min_max(r.min, pos2(r.max.x, r.min.y + T)), egui::CursorIcon::ResizeVertical),
      (Edges { bottom: true, ..Default::default() }, Rect::from_min_max(pos2(r.min.x, r.max.y - T), r.max), egui::CursorIcon::ResizeVertical),
      (Edges { left: true, top: true, ..Default::default() }, Rect::from_min_size(r.min, vec2(2.0 * T, 2.0 * T)), egui::CursorIcon::ResizeNwSe),
      (Edges { right: true, bottom: true, ..Default::default() }, Rect::from_min_max(r.max - vec2(2.0 * T, 2.0 * T), r.max), egui::CursorIcon::ResizeNwSe),
      (
        Edges { right: true, top: true, ..Default::default() },
        Rect::from_min_max(pos2(r.max.x - 2.0 * T, r.min.y), pos2(r.max.x, r.min.y + 2.0 * T)),
        egui::CursorIcon::ResizeNeSw,
      ),
      (
        Edges { left: true, bottom: true, ..Default::default() },
        Rect::from_min_max(pos2(r.min.x, r.max.y - 2.0 * T), pos2(r.min.x + 2.0 * T, r.max.y)),
        egui::CursorIcon::ResizeNeSw,
      ),
    ];
    for (i, (e, z, cursor)) in zones.into_iter().enumerate() {
      let resp = ui.interact(z, Id::unique(("edge", p.id, i)), Sense::drag()).on_hover_cursor(cursor);
      self.drag_intents(&resp, p.id, e);
    }
  }

  /// The five buttons: at the right of the head, or in the corner where it has none; the gear
  /// first. They take no room of their own.
  fn buttons(&mut self, ui: &mut Ui, p: &PanelBox) {
    let names: [(&str, &str, &'static str, &str); 5] = [
      ("settings", "The panel's settings", "settings", "P S"),
      ("minus", "Minimize the panel to its head, or open it", "min", "P ↓"),
      ("square", "Maximize the panel, or put it back", "max", "P ↑"),
      ("external-link", "Undock the panel into a window of its own, or dock it", "undock", "P U"),
      ("x", "Close the panel", "close", "P X"),
    ];
    let w = names.len() as f32 * (crate::layout::BUTTON + 2.0);
    let at = pos2(p.rect.max.x - w - 4.0, p.rect.min.y + 3.0);
    let mut bui = ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_min_size(at, vec2(w, crate::layout::BUTTON))).layout(ELayout::left_to_right(Align::Center)));
    bui.spacing_mut().item_spacing.x = 2.0;
    for (icon, label, which, key) in names {
      let id = p.id;
      self.icon_button(
        &mut bui,
        Btn { icon, label: &format!("{label} ({})", id.name()), key: Some(key), on: false, enabled: Ok(()), command: Command::Panel(PanelCmd::Button(id, which)) },
      );
    }
  }

  fn chains(&mut self) {
    let s = self.scene;
    for &(a, b, at, linked) in &s.chains {
      if !(linked || s.buttons.contains(&a) || s.buttons.contains(&b)) {
        continue;
      }
      let ctx = self.ctx.clone();
      let r = Rect::from_center_size(at, vec2(crate::layout::BUTTON, crate::layout::BUTTON));
      self.area(("chain", a, b), r.min, Order::Foreground).show(&ctx, |ui| {
        let label = format!("Link {} and {}", a.name(), b.name());
        self.icon_button(ui, Btn { icon: "link", label: &label, key: Some("P L"), on: linked, enabled: Ok(()), command: Command::Panel(PanelCmd::Chain(a, b)) });
      });
    }
    let seams = s.seams.clone();
    if !seams.is_empty() {
      let painter = self.ctx.layer_painter(egui::LayerId::new(Order::Foreground, Id::unique("seams")));
      for seam in seams {
        painter.line_segment([seam.a, seam.b], Stroke::new(1.0, Ink::accent()));
      }
    }
  }

  fn readout(&mut self, ui: &mut Ui, step: usize) {
    let w = &self.scene.readout;
    // the generation, the largest thing on screen: as many digits as the panel is wide
    let chars = (ui.available_width() / self.out.faces[FaceId::Big as usize].digits(1)).floor().max(1.0) as usize;
    self.slot(ui, Slot::Generation, FaceId::Big, chars, Ink::ink());
    ui.horizontal_wrapped(|ui| {
      if w.ticks {
        self.slot(ui, Slot::Ticks, FaceId::Num, 16, Ink::ink2());
        ui.label(theme::job("·", theme::body(), Ink::ink3()));
      }
      ui.label(theme::job(&w.state, theme::body(), Ink::ink2()));
      self.slot(ui, Slot::Had, FaceId::Num, 16, Ink::ink2());
      ui.label(theme::job("·", theme::body(), Ink::ink3()));
      self.slot(ui, Slot::Fps, FaceId::Num, 8, Ink::ink2());
      for e in &w.extras {
        ui.label(theme::job(&format!("· {e}"), theme::body(), Ink::ink3()));
        if e.starts_with("cursor ") {
          self.slot(ui, Slot::Cursor, FaceId::Num, 9, Ink::ink2());
        }
      }
    });
    if step >= 1 {
      ui.horizontal_wrapped(|ui| {
        ui.label(theme::job(&w.pattern, theme::body(), Ink::ink3()));
        if w.population {
          self.slot(ui, Slot::Population, FaceId::Num, 22, Ink::ink3());
        }
      });
      // how the CPU and the GPU compute the rule, as the engine chose
      ui.label(theme::job(&w.forms, theme::body(), Ink::ink3()));
    }
    if step >= 2 {
      ui.separator();
      for l in &w.run {
        ui.label(theme::job(l, theme::body(), Ink::ink3()));
      }
      ui.horizontal(|ui| {
        self.slot(ui, Slot::RunTime, FaceId::Num, 24, Ink::ink3());
        ui.label("·");
        self.slot(ui, Slot::Engine, FaceId::Num, 20, Ink::ink3());
      });
    }
  }

  fn drawer(&mut self, ui: &mut Ui, step: usize) {
    let s = self.scene;
    let field_text = if s.drawer_filter.is_empty() { "type to narrow".to_string() } else { s.drawer_filter.clone() };
    let caret = if s.drawer_typing { "|" } else { "" };
    let r = ui.add(
      egui::Button::new(theme::job(&format!("{field_text}{caret}"), theme::body(), if s.drawer_filter.is_empty() { Ink::ink3() } else { Ink::ink() }))
        .min_size(vec2(ui.available_width(), 22.0))
        .stroke(Stroke::new(1.0, if s.drawer_typing { Ink::accent() } else { Ink::line() })),
    );
    self.control(&r, "Narrow the patterns", Command::Drawer(DrawerCmd::Field));
    if !s.drawer_ready {
      ui.label(theme::job("reading the library…", theme::body(), Ink::ink3()));
      return;
    }
    if step >= 2 {
      ui.horizontal(|ui| {
        for (i, name) in ["Name", "Rule", "Size", "Date"].iter().enumerate() {
          let on = s.drawer_sort == i as u8;
          let r = ui.selectable_label(on, *name);
          self.control(&r, &format!("Sort by {}", name.to_lowercase()), Command::Drawer(DrawerCmd::Sort(i as u8)));
        }
      });
    }
    let lines = s.drawer.clone();
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
      for (i, l) in lines.iter().enumerate() {
        let selected = i == s.drawer_selected && s.focus == Focus::Panel(PanelId::Drawer);
        let indent = l.row.depth as f32 * 12.0;
        let name = if l.row.folder { format!("{}  {}", l.row.name, l.row.count) } else { l.row.name.clone() };
        let chevron = if l.row.folder { self.icon(if l.row.open { "chevron-down" } else { "chevron-right" }) } else { None };
        let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::click());
        if selected || resp.hovered() {
          ui.painter().rect_filled(rect, 0.0, if selected { Ink::accent().gamma_multiply(0.18) } else { Ink::holo().gamma_multiply(0.12) });
        }
        let color = if l.current {
          Ink::accent()
        } else if l.row.folder {
          Ink::ink2()
        } else {
          Ink::ink()
        };
        if let Some(t) = chevron {
          ui.painter().image(
            t,
            Rect::from_min_size(pos2(rect.min.x + indent, rect.center().y - SIDE / 2.0), vec2(SIDE, SIDE)),
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Ink::ink3(),
          );
        }
        let tx = rect.min.x + 4.0 + indent + if l.row.folder { SIDE } else { 0.0 };
        paint(ui.painter(), pos2(tx, rect.center().y), Align2::LEFT_CENTER, &name, theme::body(), color);
        if l.current {
          ui.painter().circle_filled(pos2(rect.min.x + indent - 2.0, rect.center().y), 2.5, Ink::accent());
        }
        if !l.row.folder && s.drawer_rules && step >= 1 {
          let mut right = l.rule.clone().unwrap_or_default();
          if step >= 2 {
            right = format!("{right}   {} KB   {}", l.row.size.div_ceil(1024), date(l.row.modified));
          }
          paint(ui.painter(), pos2(rect.max.x - 4.0, rect.center().y), Align2::RIGHT_CENTER, &right, theme::cap(), Ink::ink3());
        }
        let tip = match (l.size, l.population) {
          (Some((w, h)), Some(p)) => format!("{}: {w} × {h} cells, population {p}", l.row.name),
          _ => l.row.name.clone(),
        };
        let resp = resp.on_hover_text(tip);
        self.control(&resp, &l.row.name, Command::Drawer(DrawerCmd::Row(i)));
      }
    });
  }

  /// The lamps of closed panels, in the lower left corner: a click opens the panel where it was.
  fn lamps(&mut self) {
    let s = self.scene;
    if s.closed.is_empty() {
      return;
    }
    let ctx = self.ctx.clone();
    let at = pos2(12.0, s.size.y - 40.0);
    self.area("lamps", at, Order::Middle).show(&ctx, |ui| {
      ui.horizontal(|ui| {
        for id in s.closed.clone() {
          let label = if id == PanelId::Drawer { "Grip: the drawer of patterns".to_string() } else { format!("Open the {}", id.name().to_lowercase()) };
          let cmd = if id == PanelId::Drawer { Command::Act("frame.left".into(), Arg::None) } else { Command::Panel(PanelCmd::Open(id)) };
          self.icon_button(ui, Btn { icon: id.icon(), label: &label, key: None, on: false, enabled: Ok(()), command: cmd });
        }
      });
    });
  }

  // ---- what drops over the universe -------------------------------------------------------

  fn message(&mut self) {
    let s = self.scene;
    let Some((text, refusal)) = &s.message else { return };
    let r = s.layout.message;
    let ctx = self.ctx.clone();
    self.area("message", r.min, Order::Foreground).show(&ctx, |ui| {
      ui.set_width(r.width());
      egui::Frame::new().fill(Ink::plate()).stroke(Stroke::new(1.0, if *refusal { Ink::warn() } else { Ink::line() })).inner_margin(8.0).show(ui, |ui| {
        ui.set_width(r.width() - 16.0);
        ui.horizontal_wrapped(|ui| {
          let l = ui.label(theme::job(text, theme::body(), Ink::ink()));
          l.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, text));
          if !*refusal {
            self.slot(ui, Slot::Progress, FaceId::Num, 30, Ink::ink2());
          }
        });
      });
    });
  }

  fn palette(&mut self) {
    let s = self.scene;
    let Some((prompt, text, rows, selected)) = &s.palette else { return };
    let r = s.layout.palette;
    let ctx = self.ctx.clone();
    self.area("palette", r.min, Order::Foreground).show(&ctx, |ui| {
      egui::Frame::new().fill(Ink::plate()).stroke(Stroke::new(1.0, Ink::accent())).inner_margin(8.0).show(ui, |ui| {
        ui.set_width(r.width() - 16.0);
        ui.label(theme::job(prompt, theme::cap(), Ink::ink3()));
        let line = ui.label(theme::job(&format!("{text}|"), theme::label(), Ink::ink()));
        line.widget_info(|| egui::WidgetInfo::labeled(egui::Role::TextInput, true, "The palette's line"));
        ui.separator();
        let max_rows = ((r.height() - 80.0) / 22.0).max(3.0) as usize;
        let start = selected.saturating_sub(max_rows.saturating_sub(1));
        for (i, row) in rows.iter().enumerate().skip(start).take(max_rows) {
          let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::click());
          if i == *selected {
            ui.painter().rect_filled(rect, 0.0, Ink::accent().gamma_multiply(0.2));
          }
          let color = if row.enabled.is_ok() { Ink::ink() } else { Ink::ink3() };
          let mut x = rect.min.x + 4.0;
          if let Some(t) = (!row.icon.is_empty()).then(|| self.icon(&row.icon)).flatten() {
            ui.painter().image(t, Rect::from_min_size(pos2(x, rect.center().y - SIDE / 2.0), vec2(SIDE, SIDE)), Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), color);
            x += SIDE + 6.0;
          }
          let label = match &row.enabled {
            Err(why) => format!("{}  ({why})", row.label),
            Ok(()) => row.label.clone(),
          };
          paint(ui.painter(), pos2(x, rect.center().y), Align2::LEFT_CENTER, &label, theme::body(), color);
          if let Some(k) = &row.key {
            paint(ui.painter(), pos2(rect.max.x - 4.0, rect.center().y), Align2::RIGHT_CENTER, k, theme::mono(), Ink::ink2());
          }
          self.control(&resp, &row.label, Command::PaletteRow(i));
        }
      });
    });
  }

  fn keys_panel(&mut self) {
    let s = self.scene;
    let Some((title, caps)) = &s.keys_panel else { return };
    let r = s.layout.keys_panel;
    let ctx = self.ctx.clone();
    self.area("keys panel", r.min, Order::Foreground).show(&ctx, |ui| {
      egui::Frame::new().fill(Ink::plate().gamma_multiply(0.96)).stroke(Stroke::new(1.0, Ink::holo())).inner_margin(10.0).show(ui, |ui| {
        ui.set_width(r.width() - 20.0);
        ui.label(theme::job(title, theme::label(), Ink::ink()));
        ui.separator();
        let cols = ((r.width() - 20.0) / 300.0).floor().max(1.0) as usize;
        egui::Grid::new("keys grid").num_columns(cols * 2).spacing(vec2(10.0, 4.0)).show(ui, |ui| {
          for (i, c) in caps.iter().enumerate() {
            ui.label(theme::job(&c.key, theme::mono(), Ink::accent()));
            let l = ui.label(theme::job(&c.label, theme::body(), Ink::ink()));
            let text = format!("{} {}", c.key, c.label);
            l.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, true, &text));
            if (i + 1) % cols == 0 {
              ui.end_row();
            }
          }
        });
      });
    });
  }

  fn settings(&mut self) {
    use crate::app::pages::{Field, Value};
    let s = self.scene;
    let Some(crate::app::scene::SettingsScene { section, focused, sub, typing, sections }) = &s.settings else { return };
    let ctx = self.ctx.clone();
    let w = 820.0f32.min(s.size.x - 32.0);
    let h = (s.size.y - crate::layout::STRIP - 120.0).max(240.0);
    let at = pos2((s.size.x - w) / 2.0, crate::layout::STRIP + 60.0);
    self.area("settings", at, Order::Foreground).show(&ctx, |ui| {
      egui::Frame::new().fill(Ink::plate()).stroke(Stroke::new(1.0, Ink::accent())).inner_margin(10.0).show(ui, |ui| {
        ui.set_width(w - 20.0);
        ui.label(theme::job("Settings", theme::head(), Ink::ink()));
        ui.separator();
        ui.horizontal_top(|ui| {
          ui.vertical(|ui| {
            ui.set_width(180.0);
            for (id, _) in sections {
              let r = ui.selectable_label(id == section, theme::job(id.name(), theme::body(), Ink::ink()));
              self.control(&r, &format!("Settings: {}", id.name().to_lowercase()), Command::Setting(SettingCmd::Section(*id)));
            }
          });
          ui.separator();
          ui.vertical(|ui| {
            let Some((_, items)) = sections.iter().find(|(id, _)| id == section) else { return };
            egui::ScrollArea::vertical().max_height(h - 120.0).auto_shrink([false, true]).show(ui, |ui| {
              for (i, st) in items.iter().enumerate() {
                let enabled = st.enabled.is_ok();
                let ink = if enabled { Ink::ink() } else { Ink::ink3() };
                let set = |v: Value| Command::Setting(SettingCmd::Set(*section, i, v));
                let row = ui.vertical(|ui| {
                  match &st.field {
                    Field::Note => {
                      ui.label(theme::job(&st.name, theme::body(), Ink::ink2()));
                    }
                    Field::Switch(on) => {
                      let mut v = *on;
                      let r = ui.add_enabled(enabled, egui::Checkbox::new(&mut v, theme::job(&st.name, theme::body(), ink)));
                      if r.changed() {
                        self.out.intents.push(set(Value::Bool(v)));
                      }
                      self.out.controls.push(Control { label: st.name.clone(), rect: r.rect, command: set(Value::Bool(!on)) });
                    }
                    Field::Number { value, min, max, step, unit } => {
                      ui.horizontal(|ui| {
                        ui.label(theme::job(&st.name, theme::body(), ink));
                        let mut v = *value;
                        // drawn as it is: a value is written only when a person drags or clicks it
                        let r = ui.add_enabled(enabled, egui::Slider::new(&mut v, *min..=*max).show_value(false).clamping(egui::SliderClamping::Never));
                        let name = st.name.clone();
                        r.widget_info(|| egui::WidgetInfo::slider(enabled, *value as f64, &name));
                        if r.changed() && (r.dragged() || r.clicked()) {
                          let v = ((v / step).round() * step).clamp(*min, *max);
                          self.out.intents.push(set(Value::Num(v)));
                        }
                        let text = format!("{} {unit}", crate::app::values::decimal(*value as f64, 2));
                        ui.label(theme::job(&text, theme::body(), ink));
                        self.out.controls.push(Control { label: st.name.clone(), rect: r.rect, command: set(Value::Num((value + step).min(*max))) });
                      });
                    }
                    Field::States(on) => {
                      ui.label(theme::job(&st.name, theme::body(), ink));
                      ui.horizontal_wrapped(|ui| {
                        for (k, g) in on.iter().enumerate() {
                          let b = egui::Button::new(theme::job(&k.to_string(), theme::cap(), if *g { Ink::on_accent() } else { Ink::ink2() }))
                            .fill(if *g { Ink::accent().gamma_multiply(0.7) } else { Color32::TRANSPARENT })
                            .min_size(vec2(24.0, 20.0));
                          let r = ui.add_enabled(enabled, b);
                          if i == *focused && k == *sub {
                            ui.painter().rect_stroke(r.rect.expand(1.0), 0.0, Stroke::new(1.0, Ink::hot()), StrokeKind::Outside);
                          }
                          let label = format!("State {k} glows");
                          r.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, enabled, *g, &label));
                          self.out.controls.push(Control { label: label.clone(), rect: r.rect, command: set(Value::Toggle(k as u8)) });
                          if r.clicked() {
                            self.out.intents.push(set(Value::Toggle(k as u8)));
                          }
                        }
                      });
                    }
                    Field::Choice { index, options } => {
                      ui.horizontal(|ui| {
                        ui.label(theme::job(&st.name, theme::body(), ink));
                        let text = options.get(*index).cloned().unwrap_or_default();
                        let r = ui.add_enabled(enabled, egui::Button::new(theme::job(&format!("{text}  ›"), theme::body(), ink)));
                        let next = Value::Index((index + 1) % options.len().max(1));
                        self.control(&r, &st.name, set(next));
                      });
                    }
                    Field::Text(t) => {
                      ui.horizontal(|ui| {
                        ui.label(theme::job(&st.name, theme::body(), ink));
                        let editing = i == *focused && typing.is_some();
                        let shown = if editing {
                          format!("{}|", typing.clone().unwrap_or_default())
                        } else if t.is_empty() {
                          "(as shipped)".to_string()
                        } else {
                          t.clone()
                        };
                        let b = egui::Button::new(theme::job(&shown, theme::mono(), if editing { Ink::ink() } else { Ink::ink2() }))
                          .stroke(Stroke::new(1.0, if editing { Ink::accent() } else { Ink::line() }))
                          .min_size(vec2(320.0, 22.0));
                        let r = ui.add_enabled(enabled, b);
                        self.control(&r, &st.name, Command::Setting(SettingCmd::Type(*section, i)));
                      });
                    }
                    Field::Button => {
                      let r = ui.add_enabled(enabled, egui::Button::new(theme::job(&st.name, theme::body(), ink)));
                      self.control(&r, &st.name, set(Value::Press));
                    }
                  }
                  let about = match &st.enabled {
                    Err(why) => format!("{} ({why})", st.about),
                    Ok(()) => st.about.clone(),
                  };
                  if !about.trim().is_empty() {
                    ui.label(theme::job(about.trim(), theme::cap(), Ink::ink3()));
                  }
                });
                if i == *focused && st.field != Field::Note {
                  ui.painter().rect_stroke(row.response.rect.expand(2.0), 0.0, Stroke::new(1.0, Ink::accent()), StrokeKind::Outside);
                  row.response.scroll_to_me(None);
                }
                ui.add_space(4.0);
              }
            });
          });
        });
        ui.separator();
        ui.horizontal(|ui| {
          let ok = ui.button("OK");
          self.control(&ok, "OK: close the settings and keep what was changed", Command::Setting(SettingCmd::Close(true)));
          let cancel = ui.button("Cancel");
          self.control(&cancel, "Cancel: take back what was changed since the settings opened", Command::Setting(SettingCmd::Close(false)));
          ui.label(theme::job("Up and Down: a setting · Left and Right: its value · Space: its switch · Page Up and Page Down: a section", theme::cap(), Ink::ink3()));
        });
      });
    });
  }

  /// The test card's numbers, on its steps and patches.
  fn card(&mut self) {
    let s = self.scene;
    if s.card.is_empty() {
      return;
    }
    let painter = self.ctx.layer_painter(egui::LayerId::new(Order::Background, Id::unique("card")));
    for (r, text) in &s.card {
      // under the patch, where it is dark
      paint(&painter, pos2(r.center().x, r.max.y + 4.0), Align2::CENTER_TOP, text, theme::cap(), Ink::ink());
    }
  }

  /// Over the clean view: the last key's name for a second, the screensaver's entry's name as
  /// it fades.
  fn over_clean(&mut self) {
    let s = self.scene;
    let painter = self.ctx.layer_painter(egui::LayerId::new(Order::Foreground, Id::unique("clean")));
    if let Some((k, a)) = &s.key_shown {
      paint(&painter, pos2(s.size.x / 2.0, s.size.y - 48.0), Align2::CENTER_CENTER, k, theme::head(), Ink::ink().gamma_multiply(*a));
    }
    if let Some((n, a)) = &s.saver_name {
      paint(&painter, pos2(32.0, s.size.y - 48.0), Align2::LEFT_CENTER, n, theme::head(), Ink::ink2().gamma_multiply(*a));
    }
  }

  /// Hint letters on every control in view, on top of everything.
  fn hints(&mut self) {
    let Some(typed) = &self.scene.hints else { return };
    let labels = hint_labels(self.out.controls.len());
    let painter = self.ctx.layer_painter(egui::LayerId::new(Order::Tooltip, Id::unique("hints")));
    for (c, l) in self.out.controls.iter().zip(labels) {
      if !l.starts_with(typed.as_str()) {
        continue;
      }
      let at = c.rect.left_top();
      let g = painter.layout_no_wrap(l.to_uppercase(), theme::cap(), Ink::on_accent());
      let r = Rect::from_min_size(at, g.size() + vec2(6.0, 2.0));
      painter.rect_filled(r, 0.0, Ink::accent());
      painter.galley(at + vec2(3.0, 1.0), g, Ink::on_accent());
    }
  }
}

/// Text painted with its numbers in the monospace face, placed by `align` at `at`.
fn paint(painter: &egui::Painter, at: Pos2, align: Align2, text: &str, font: egui::FontId, color: Color32) {
  let g = painter.layout_job(theme::job(text, font, color));
  let r = align.anchor_size(at, g.size());
  painter.galley(r.min, g, color);
}

/// A day, from seconds since 1970: `2026-12-06`.
fn date(secs: u64) -> String {
  if secs == 0 {
    return String::new();
  }
  // civil from days (Howard Hinnant's algorithm)
  let z = (secs / 86_400) as i64 + 719_468;
  let era = z.div_euclid(146_097);
  let doe = z - era * 146_097;
  let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
  let y = yoe + era * 400;
  let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  let mp = (5 * doy + 2) / 153;
  let d = doy - (153 * mp + 2) / 5 + 1;
  let m = if mp < 10 { mp + 3 } else { mp - 9 };
  format!("{}-{m:02}-{d:02}", if m <= 2 { y + 1 } else { y })
}
