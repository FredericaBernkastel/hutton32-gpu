//! End to end through the chrome: the app's scene built by egui in a kittest harness, controls
//! found by their names and clicked, what was done applied to the app, and the window rendered
//! with the program's own cells and numbers to a picture (`tests/snapshots`).
#![allow(dead_code, reason = "each test file uses a part of these helpers")]

use std::sync::Arc;

use egui_kittest::{kittest::Queryable, Harness};
use ghl_ui::{
  app::{self, App, Command},
  compose::{
    chrome::Chrome,
    gpu::{Live, Resources},
  },
};

/// What the harness holds: the app, and the chrome that draws it.
pub struct World {
  pub app: App,
  pub chrome: Chrome,
  pub out_slots: Vec<ghl_ui::compose::chrome::SlotPlace>,
  pub faces: Vec<ghl_ui::compose::chrome::Face>,
  pub t: f64,
}

/// A harness over `app`, at the app's size and scale, rendering with wgpu.
pub fn harness(app: App) -> (Harness<'static, World>, egui_wgpu::RenderState) {
  let rs = egui_kittest::wgpu::create_render_state(egui_kittest::wgpu::default_wgpu_setup(), egui_wgpu::RendererOptions::PREDICTABLE);
  rs.device.set_device_lost_callback(|r, m| eprintln!("the test's device was lost: {r:?}: {m}"));
  let size = app.size;
  let ppp = app.scale;
  let world = World { app, chrome: Chrome::new(ghl_ui::files::windows_font("CascadiaMono.ttf")), out_slots: Vec::new(), faces: Vec::new(), t: 0.0 };
  let h = Harness::builder().with_size(size).with_pixels_per_point(ppp).renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs.clone())).build_ui_state(
    |ui, w: &mut World| {
      w.t += 1.0 / 60.0;
      w.app.tick(w.t);
      let scene = w.app.scene();
      let out = w.chrome.ui(ui, &scene);
      w.app.controls = out.controls;
      w.out_slots = out.slots;
      w.faces = out.faces;
      w.app.chrome_dirty = false;
      for c in out.intents {
        w.app.apply(c);
      }
    },
    world,
  );
  (h, rs)
}

/// Fill the program's drawing for the newest frame before a render: the cells, the palette,
/// the slots' texts.
pub fn prepare(h: &mut Harness<'static, World>, rs: &egui_wgpu::RenderState) {
  let w = h.state_mut();
  let (frame, mut st) = w.app.frame();
  // The harness steps when the test says, not at a display's pace, so the session's frame rate
  // is how fast this machine ran the test: pinned, so the picture does not depend on it.
  st.frame_rate = 0.0;
  let (pw, ph) = w.app.viewport_px();
  let gain = w.app.update_gain(&frame);
  let light = w.app.lighting(gain);
  let w = h.state();
  let placed = w.app.view.placed(pw, ph);
  let icons = w.app.icons_for(placed.cell_px).map(Arc::new);
  let live = Live { frame: frame.clone(), placed, palette: Arc::new(app::palette_of(&w.app.doc.rule)), light, icons, dynamic: w.app.dynamic(&frame, &st) };
  let mut r = rs.renderer.write();
  let mut res = r.callback_resources.remove::<Resources>().unwrap_or_else(|| Resources::new(&rs.device, rs.target_format, 1.0));
  res.slots = w.out_slots.clone();
  res.faces = w.faces.clone();
  res.bind_atlas(&rs.device, &r);
  res.upload(&rs.device, &rs.queue, &live, [pw as u32, ph as u32], w.app.scale);
  r.callback_resources.insert(res);
}

/// Run the harness until the library is read and the chrome is still, then render it with the
/// program's drawing.
pub fn snapshot(h: &mut Harness<'static, World>, rs: &egui_wgpu::RenderState, name: &str) {
  for _ in 0..3000 {
    if h.state().app.library_ready() {
      break;
    }
    h.run_steps(1);
    std::thread::sleep(std::time::Duration::from_millis(10));
  }
  h.run_steps(4);
  prepare(h, rs);
  h.snapshot(name);
}

/// Click the control named `label` and let the app take what it did.
pub fn click(h: &mut Harness<'static, World>, label: &str) {
  h.get_by_label(label).click();
  h.run_steps(3);
}

/// Click the menu row named `label`.
pub fn click_menu(h: &mut Harness<'static, World>, label: &str) {
  h.get_by_role_and_label(egui::Role::MenuItem, label).click();
  h.run_steps(3);
}

/// Click the button named `label` (a tool, a panel's button, a lamp).
pub fn click_button(h: &mut Harness<'static, World>, label: &str) {
  h.get_by_role_and_label(egui::Role::Button, label).click();
  h.run_steps(3);
}

/// Whether some node is named `label`.
pub fn has(h: &Harness<'static, World>, label: &str) -> bool {
  h.query_all_by_label(label).next().is_some()
}

/// Apply a command as a key would, and let the chrome build again.
pub fn apply(h: &mut Harness<'static, World>, c: Command) {
  h.state_mut().app.apply(c);
  h.run_steps(2);
}
