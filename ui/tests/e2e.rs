//! The window end to end, through egui and kittest: what a person sees and clicks.

mod common;

use common::{e2e::*, *};
use egui_kittest::kittest::Queryable;
use ghl_ui::app::Command;

/// spec: frame.start
#[test]
fn the_window_at_its_start() {
  let (mut h, rs) = harness(app());
  snapshot(&mut h, &rs, "start_1920x1080");
  let a = &h.state().app;
  assert_eq!(a.session.frame().generation, 0);
}

/// spec: frame.menu
#[test]
fn the_view_menu_lists_every_action_of_its_group() {
  let (mut h, rs) = harness(app());
  click(&mut h, "View");
  let rows: Vec<String> = h.state().app.keymap.rows.iter().filter(|r| r.menu() == "View").map(|r| r.label.clone()).collect();
  for r in &rows {
    assert!(h.query_by_role_and_label(egui::Role::MenuItem, r).is_some(), "the View menu has a row for {r}");
  }
  snapshot(&mut h, &rs, "menu_view");
  let before = h.state().app.view.scale;
  click_menu(&mut h, "Zoom in");
  assert_ne!(h.state().app.view.scale, before, "a click runs the row's action");
  let _ = Command::act("view.zoom-in");
}

/// spec: frame.status
#[test]
fn the_readouts_numbers_are_monospace_and_keep_their_places() {
  let (mut h, _rs) = harness(app());
  h.run_steps(3);
  let w = h.state();
  for (i, f) in w.faces.iter().enumerate() {
    let adv: Vec<f32> = ('0'..='9').map(|c| f.glyph(c).expect("every digit in the atlas").advance).collect();
    assert!(adv.iter().all(|a| (a - adv[0]).abs() < 0.01), "face {i}: every digit as wide as the others: {adv:?}");
  }
  for s in &w.out_slots {
    let want = if s.slot == ghl_ui::app::scene::Slot::Generation { egui::Align::Min } else { egui::Align::Max };
    assert_eq!(s.align, want, "{:?}: a number that grows and shrinks keeps its last digit in place", s.slot);
  }
  // the words around them are Rajdhani, the numbers in them Share Tech Mono
  let job = ghl_ui::compose::theme::job("191 × 197 cells, population 24,449", ghl_ui::compose::theme::body(), egui::Color32::WHITE);
  let mono: Vec<&str> =
    job.sections.iter().filter(|s| s.format.font_id.family == ghl_ui::compose::theme::numbers()).map(|s| &job.text[s.byte_range.start.0..s.byte_range.end.0]).collect();
  assert_eq!(mono, vec!["191", "197", "24,449"]);
}
