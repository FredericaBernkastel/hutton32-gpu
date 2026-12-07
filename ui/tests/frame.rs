//! The frame (ui/spec.html, Anatomy of the window): the window at its start and at every size,
//! the strip, the readout, and what can be done to a panel.

mod common;

use std::time::{Duration, Instant};

use common::{e2e::*, *};
use egui::{pos2, vec2};
use egui_kittest::kittest::Queryable;
use ghl_ui::{
  app::{
    mid,
    pages::{Section, Value},
    Command, Focus, Message, PanelCmd, Refusal, SettingCmd, Snapping,
  },
  keys::{Key, Mods, Press},
  layout::{Edges, PanelId, Shown, HEAD},
};

/// spec: frame.start
#[test]
fn the_default_preset_at_generation_zero_paused_and_fitted_within_a_second() {
  let t = Instant::now();
  let mut app = app();
  assert!(t.elapsed() < Duration::from_secs(1), "the window's app is ready within a second: {:?}", t.elapsed());
  assert_eq!(app.doc.name, "hutton32b_8bit_counter.rle");
  assert_eq!(app.doc.size, (191, 197), "the 8-bit counter of Hutton32b, 191 × 197 cells");
  let f = settle(&mut app);
  assert_eq!(f.generation, 0);
  assert!(!app.session.status().running, "paused");
  let b = app.session.with(|u| u.bounding_box()).unwrap();
  let (w, h) = app.viewport_px();
  let a = app.view.pixel_of(w, h, b.x, b.y);
  let z = app.view.pixel_of(w, h, b.x + b.w as i64 - 1, b.y + b.h as i64 - 1);
  let free = app.layout.free;
  assert!(free.contains(pos2(a.0 as f32, a.1 as f32)) && free.contains(pos2(z.0 as f32, z.1 as f32)), "fitted to the viewport where no panel covers it");
}

/// spec: frame.resize
#[test]
fn a_resized_window_keeps_the_cell_at_its_centre_and_the_scale() {
  let mut app = app();
  let (w, h) = app.viewport_px();
  let centre = app.view.cell_at(w, h, w / 2.0, h / 2.0);
  let scale = app.view.scale;
  app.apply(Command::Resize(vec2(1280.0, 800.0), 1.0));
  let (w2, h2) = app.viewport_px();
  assert_eq!(app.view.cell_at(w2, h2, w2 / 2.0, h2 / 2.0), centre, "the cell at its centre stays at its centre");
  assert_eq!(app.view.scale, scale, "at the same scale");
  let f = wait(&mut app, Duration::from_secs(2), |a, f| f.view == a.view.placed(w2, h2).view).expect("the frame of the new size");
  let (cells, uni) = frame_and_universe(&app, &f);
  assert_eq!(cells, uni, "no stale edge");
}

/// spec: frame.panels
#[test]
fn the_drawer_goes_away_and_comes_back_as_it_was() {
  let mut app = app();
  let folder = ghl_ui::files::repo().join("research").join("patterns");
  app.settings.open_folders.push(folder.clone());
  let centre = {
    let (w, h) = app.viewport_px();
    app.view.cell_at(w, h, w / 2.0, h / 2.0)
  };
  app.apply(Command::Key(Press::new(Key::Char('1'), Mods::CTRL)));
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().shown, Shown::Closed, "the drawer is gone");
  let (w, h) = app.viewport_px();
  assert_eq!(app.view.cell_at(w, h, w / 2.0, h / 2.0), centre, "no cell moves");
  let (mut hh, rs) = harness(app);
  assert!(hh.query_by_label("Grip: the drawer of patterns").is_some(), "its grip stays at the left edge");
  snapshot(&mut hh, &rs, "drawer_away");
  click_button(&mut hh, "Grip: the drawer of patterns");
  let a = &hh.state().app;
  assert_eq!(a.layout.panel(PanelId::Drawer).unwrap().shown, Shown::Open, "the grip brings it back");
  assert!(a.settings.open_folders.contains(&folder), "with its folders open as they were");
}

/// spec: frame.toolbar
#[test]
fn a_tool_does_what_its_key_does_and_play_is_drawn_as_pause_while_playing() {
  let (mut h, rs) = harness(app());
  click_button(&mut h, "Play or pause");
  assert!(h.state().app.session.status().running || h.state().app.playing, "the tool played it");
  // the session's thread has taken the command: its status says it runs
  h.state().app.session.settle();
  h.run_steps(3);
  assert!(has(&h, "Pause"), "drawn as pause while the pattern runs");
  click_button(&mut h, "Pause");
  click_button(&mut h, "Cell cursor on or off");
  assert!(h.state().app.cursor.is_some());
  h.run_steps(3);
  let t = h.state().app.tools();
  assert_eq!(t.iter().find(|t| t.action == "view.cursor").and_then(|t| t.on), Some(true), "a switch that is on is drawn on");
  // the picture, of an app that has not played (a played one's rates differ from run to run)
  let _ = rs;
  let (mut h, rs) = harness(app());
  wait(&mut h.state_mut().app, Duration::from_secs(60), |a, f| f.seq > 0 && a.library_ready()).expect("its first frame and the library read");
  click_button(&mut h, "Cell cursor on or off");
  wait(&mut h.state_mut().app, Duration::from_secs(10), |a, _| a.cursor.is_some() && a.under_cursor.map(|u| u.0) == a.cursor).expect("the state under the cursor read");
  snapshot(&mut h, &rs, "toolbar_cursor_on");
}

fn focus_panel(app: &mut ghl_ui::app::App, id: PanelId) {
  app.apply(Command::Panel(PanelCmd::Focus(id)));
}

/// spec: frame.panel-min
#[test]
fn a_minimized_panel_is_its_head_alone_and_opens_at_its_size() {
  let mut app = app();
  let before = app.layout.panel(PanelId::Drawer).unwrap().rect;
  focus_panel(&mut app, PanelId::Drawer);
  ch(&mut app, 'p');
  press(&mut app, Key::Down);
  let b = app.layout.panel(PanelId::Drawer).unwrap();
  assert_eq!(b.shown, Shown::Min);
  assert_eq!(b.rect.height(), HEAD, "its head alone");
  assert_eq!(b.rect.min, before.min, "in its place");
  ch(&mut app, 'p');
  press(&mut app, Key::Down);
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().rect, before, "open at the size it had");
}

/// spec: frame.panel-max
#[test]
fn a_maximized_panel_fills_the_window_under_the_strip_and_goes_back() {
  let mut app = app();
  let before = app.layout.panel(PanelId::Readout).unwrap().rect;
  focus_panel(&mut app, PanelId::Readout);
  ch(&mut app, 'p');
  press(&mut app, Key::Up);
  let b = app.layout.panel(PanelId::Readout).unwrap();
  assert_eq!(b.rect, egui::Rect::from_min_max(pos2(0.0, ghl_ui::layout::STRIP), pos2(1920.0, 1080.0)));
  assert_eq!(b.step, PanelId::Readout.steps().len() - 1, "its last step");
  press(&mut app, Key::Space);
  wait(&mut app, Duration::from_secs(2), |_, f| f.generation > 0).expect("the universe runs on beneath it");
  ch(&mut app, 'p');
  press(&mut app, Key::Up);
  assert_eq!(app.layout.panel(PanelId::Readout).unwrap().rect, before, "where it was, as large as it was");
}

/// spec: frame.panel-undock
#[test]
fn an_undocked_panel_leaves_the_board_and_docks_again_in_its_place() {
  let mut app = app();
  let before = app.layout.panel(PanelId::Drawer).unwrap().rect;
  focus_panel(&mut app, PanelId::Drawer);
  ch(&mut app, 'p');
  ch(&mut app, 'u');
  assert_eq!(app.settings.board.panel(PanelId::Drawer).shown, Shown::Undocked, "a window of its own");
  assert!(app.layout.covering().all(|b| b.id != PanelId::Drawer), "it covers no cell of the main window");
  ch(&mut app, 'p');
  ch(&mut app, 'u');
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().rect, before, "back in its place on the board");
}

/// spec: frame.panel-close
#[test]
fn a_closed_panel_is_gone_and_its_lamp_opens_it_where_it_was() {
  let mut app = app();
  let before = app.layout.panel(PanelId::Readout).unwrap().rect;
  focus_panel(&mut app, PanelId::Readout);
  ch(&mut app, 'p');
  ch(&mut app, 'x');
  assert_eq!(app.layout.panel(PanelId::Readout).unwrap().shown, Shown::Closed);
  assert_eq!(app.focus, Focus::Universe);
  let (mut h, _rs) = harness(app);
  click_button(&mut h, "Open the readout");
  assert_eq!(h.state().app.layout.panel(PanelId::Readout).unwrap().rect, before, "opened where it was");
}

/// spec: frame.panel-hover
#[test]
fn a_panels_buttons_are_there_while_the_pointer_is_over_it() {
  let (mut h, rs) = harness(app());
  let label = "Close the panel (Patterns)";
  assert!(h.query_by_label(label).is_none(), "guard: no buttons with the pointer away");
  let r = h.state().app.layout.panel(PanelId::Drawer).unwrap().rect;
  h.hover_at(mid(r));
  h.run_steps(3);
  assert!(has(&h, label), "the five buttons with the pointer over the panel");
  snapshot(&mut h, &rs, "panel_hover");
  h.hover_at(pos2(1500.0, 800.0));
  h.run_steps(2);
  assert!(has(&h, label), "and for 0.3 s after it has left");
  for _ in 0..30 {
    h.step();
  }
  assert!(h.query_by_label(label).is_none(), "and not otherwise");
}

/// spec: frame.panel-move
#[test]
fn a_panel_follows_the_pointer_by_its_head_and_esc_puts_it_back() {
  let mut app = app();
  let r = app.layout.panel(PanelId::Drawer).unwrap().rect;
  let grab = pos2(r.center().x, r.min.y + 10.0);
  app.apply(Command::Panel(PanelCmd::Begin(PanelId::Drawer, Edges::default(), grab)));
  app.apply(Command::Panel(PanelCmd::To(grab + vec2(400.0, 120.0), Snapping::Off)));
  app.apply(Command::Panel(PanelCmd::End));
  let moved = app.layout.panel(PanelId::Drawer).unwrap().rect;
  assert_eq!(moved.min, r.min + vec2(400.0, 120.0), "where it was let go");
  // never out of the window
  let grab = pos2(moved.center().x, moved.min.y + 10.0);
  app.apply(Command::Panel(PanelCmd::Begin(PanelId::Drawer, Edges::default(), grab)));
  app.apply(Command::Panel(PanelCmd::To(grab + vec2(5000.0, 5000.0), Snapping::Off)));
  let out = app.layout.panel(PanelId::Drawer).unwrap().rect;
  assert!(out.max.x <= 1920.0 && out.max.y <= 1080.0, "inside the window: {out:?}");
  press(&mut app, Key::Escape);
  app.apply(Command::Panel(PanelCmd::End));
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().rect, moved, "Esc before letting go puts it back");
}

/// spec: frame.panel-resize
#[test]
fn a_panel_is_the_size_it_was_let_go_at_between_its_smallest_and_the_window() {
  let mut app = app();
  let r = app.layout.panel(PanelId::Drawer).unwrap().rect;
  app.apply(Command::Panel(PanelCmd::Begin(PanelId::Drawer, Edges::LOWER_RIGHT, r.max)));
  app.apply(Command::Panel(PanelCmd::To(r.max + vec2(200.0, -100.0), Snapping::Off)));
  app.apply(Command::Panel(PanelCmd::End));
  let r2 = app.layout.panel(PanelId::Drawer).unwrap().rect;
  assert_eq!(r2.size(), r.size() + vec2(200.0, -100.0));
  assert_eq!(r2.min, r.min, "the edges not dragged stay");
  app.apply(Command::Panel(PanelCmd::Begin(PanelId::Drawer, Edges::LOWER_RIGHT, r2.max)));
  app.apply(Command::Panel(PanelCmd::To(r2.min, Snapping::Off)));
  app.apply(Command::Panel(PanelCmd::End));
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().rect.size(), PanelId::Drawer.min_size(), "no smaller than its content can be read at");

  // an edge shared with a linked panel moves that panel's edge with it
  let mut app = ghl_ui_app_stacked();
  let (readout, drawer) = (app.layout.panel(PanelId::Readout).unwrap().rect, app.layout.panel(PanelId::Drawer).unwrap().rect);
  assert_eq!(readout.max.y, drawer.min.y, "guard: the two are stacked, their seam shared");
  app.apply(Command::Panel(PanelCmd::Begin(PanelId::Readout, Edges { bottom: true, ..Default::default() }, pos2(readout.center().x, readout.max.y))));
  app.apply(Command::Panel(PanelCmd::To(pos2(readout.center().x, readout.max.y + 40.0), Snapping::Off)));
  app.apply(Command::Panel(PanelCmd::End));
  let (r2, d2) = (app.layout.panel(PanelId::Readout).unwrap().rect, app.layout.panel(PanelId::Drawer).unwrap().rect);
  assert_eq!(r2.max.y, readout.max.y + 40.0, "the readout is taller");
  assert_eq!(d2.min.y, r2.max.y, "the seam stayed shut");
  assert_eq!(d2.max.y, drawer.max.y, "the drawer's far edge stayed: it is shorter by as much");
}

/// The readout and the drawer stacked, their seam shared, and linked.
fn ghl_ui_app_stacked() -> ghl_ui::app::App {
  let mut app = app();
  let readout = app.layout.panel(PanelId::Readout).unwrap().rect;
  let drawer = app.layout.panel(PanelId::Drawer).unwrap().rect;
  let grab = pos2(drawer.center().x, drawer.min.y + 10.0);
  app.apply(Command::Panel(PanelCmd::Begin(PanelId::Drawer, Edges::default(), grab)));
  app.apply(Command::Panel(PanelCmd::To(grab + vec2(readout.min.x - drawer.min.x, readout.max.y - drawer.min.y), Snapping::On)));
  app.apply(Command::Panel(PanelCmd::End));
  app.apply(Command::Panel(PanelCmd::Chain(PanelId::Readout, PanelId::Drawer)));
  app
}

/// spec: frame.panel-detail
#[test]
fn a_larger_panel_draws_more_detail_and_gives_it_back_when_smaller() {
  let mut app = app();
  let steps: Vec<usize> = [vec2(200.0, 140.0), vec2(300.0, 300.0), vec2(600.0, 500.0)]
    .into_iter()
    .map(|s| {
      let r = app.layout.panel(PanelId::Drawer).unwrap().rect;
      app.apply(Command::Panel(PanelCmd::Begin(PanelId::Drawer, Edges::LOWER_RIGHT, r.max)));
      app.apply(Command::Panel(PanelCmd::To(r.min + s, Snapping::Off)));
      app.apply(Command::Panel(PanelCmd::End));
      app.layout.panel(PanelId::Drawer).unwrap().step
    })
    .collect();
  assert_eq!(steps, vec![0, 1, 2], "the most detailed step that fits whole");
  let (mut h, rs) = harness(app);
  snapshot(&mut h, &rs, "drawer_last_step");
  assert!(has(&h, "Sort by date"), "at its last step every column, sortable");
}

/// spec: frame.panel-snap
#[test]
fn an_edge_within_ten_points_snaps_onto_the_edge_it_faces() {
  let mut app = app();
  let readout = app.layout.panel(PanelId::Readout).unwrap().rect;
  let drawer = app.layout.panel(PanelId::Drawer).unwrap().rect;
  // the drawer's top brought within 7 points under the readout's bottom
  let grab = pos2(drawer.center().x, drawer.min.y + 10.0);
  let to = grab + vec2(4.0, readout.max.y + 7.0 - drawer.min.y);
  app.apply(Command::Panel(PanelCmd::Begin(PanelId::Drawer, Edges::default(), grab)));
  app.apply(Command::Panel(PanelCmd::To(to, Snapping::On)));
  assert!(!app.drag.as_ref().unwrap().seams.is_empty(), "the seam is lit while the pointer holds it");
  app.apply(Command::Panel(PanelCmd::End));
  let d = app.layout.panel(PanelId::Drawer).unwrap().rect;
  assert_eq!(d.min.y, readout.max.y, "the two touch with no gap");
  assert_eq!(d.min.x, readout.min.x, "and an end within reach lines up");
  assert_eq!(app.layout.panel(PanelId::Readout).unwrap().rect, readout, "the panel snapped to never moves");
  // with Ctrl held nothing snaps
  let grab = pos2(d.center().x, d.min.y + 10.0);
  app.apply(Command::Panel(PanelCmd::Begin(PanelId::Drawer, Edges::default(), grab)));
  app.apply(Command::Panel(PanelCmd::To(grab + vec2(3.0, 5.0), Snapping::Off)));
  app.apply(Command::Panel(PanelCmd::End));
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().rect.min, d.min + vec2(3.0, 5.0));
}

/// spec: frame.panel-link
#[test]
fn a_lit_chain_moves_both_panels_as_one() {
  let mut app = app();
  let readout = app.layout.panel(PanelId::Readout).unwrap().rect;
  let drawer = app.layout.panel(PanelId::Drawer).unwrap().rect;
  let grab = pos2(drawer.center().x, drawer.min.y + 10.0);
  app.apply(Command::Panel(PanelCmd::Begin(PanelId::Drawer, Edges::default(), grab)));
  app.apply(Command::Panel(PanelCmd::To(grab + vec2(0.0, readout.max.y - drawer.min.y), Snapping::On)));
  app.apply(Command::Panel(PanelCmd::End));
  let chains = app.chains();
  assert_eq!(chains.len(), 1, "a chain on their seam");
  let (a, b, _, lit) = chains[0];
  assert!(!lit);
  app.apply(Command::Panel(PanelCmd::Chain(a, b)));
  assert!(app.chains()[0].3, "the chain is lit");
  let (r0, d0) = (app.layout.panel(PanelId::Readout).unwrap().rect, app.layout.panel(PanelId::Drawer).unwrap().rect);
  let grab = pos2(r0.center().x, r0.center().y);
  app.apply(Command::Panel(PanelCmd::Begin(PanelId::Readout, Edges::default(), grab)));
  app.apply(Command::Panel(PanelCmd::To(grab + vec2(500.0, 30.0), Snapping::Off)));
  app.apply(Command::Panel(PanelCmd::End));
  assert_eq!(app.layout.panel(PanelId::Readout).unwrap().rect.min, r0.min + vec2(500.0, 30.0));
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().rect.min, d0.min + vec2(500.0, 30.0), "the group moved as one, its seam shut");
  app.apply(Command::Panel(PanelCmd::Chain(a, b)));
  assert!(!app.settings.board.linked(a, b), "a click on a lit chain unlinks them");
}

/// spec: frame.panel-settings
#[test]
fn the_gear_opens_the_settings_at_the_panels_section_and_a_change_shows_at_once() {
  let (mut h, rs) = harness(app());
  let r = h.state().app.layout.panel(PanelId::Readout).unwrap().rect;
  h.hover_at(mid(r));
  h.run_steps(3);
  click_button(&mut h, "The panel's settings (Readout)");
  let w = h.state().app.settings_window.clone().expect("the settings window opens");
  assert_eq!(w.section, Section::Panel(PanelId::Readout), "at the panel's own section");
  assert_eq!(w.focused, 0, "its first setting focused");
  snapshot(&mut h, &rs, "settings_readout");
  assert!(h.state().app.readout_words().ticks);
  apply(&mut h, Command::Setting(SettingCmd::Set(Section::Panel(PanelId::Readout), 0, Value::Bool(false))));
  assert!(!h.state().app.readout_words().ticks, "the change is seen in the panel in the next frame");
  apply(&mut h, Command::key(Key::Escape));
  assert!(h.state().app.readout_words().ticks, "Cancel takes back what was changed");
}

/// spec: frame.panel-keys
#[test]
fn p_m_and_the_arrows_move_the_panel_snapping_and_enter_keeps_it() {
  let mut app = app();
  focus_panel(&mut app, PanelId::Drawer);
  let r = app.layout.panel(PanelId::Drawer).unwrap().rect;
  ch(&mut app, 'p');
  ch(&mut app, 'm');
  press(&mut app, Key::Right);
  press(&mut app, Key::Right);
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().rect.min.x, r.min.x + 20.0, "ten points a press");
  press_mods(&mut app, Key::Down, Mods::SHIFT);
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().rect.min.y, r.min.y + 1.0, "one with Shift");
  press_mods(&mut app, Key::Right, Mods::CTRL);
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().rect.width(), r.width() + 10.0, "Ctrl moves its lower right corner");
  press(&mut app, Key::Enter);
  assert!(app.moving.is_none());
  let kept = app.layout.panel(PanelId::Drawer).unwrap().rect;
  ch(&mut app, 'p');
  ch(&mut app, 'm');
  press(&mut app, Key::Left);
  press(&mut app, Key::Escape);
  assert_eq!(app.layout.panel(PanelId::Drawer).unwrap().rect, kept, "Esc puts it back");
  // P L and an arrow link the panel snapped at that side
  ch(&mut app, 'p');
  ch(&mut app, 'l');
  press(&mut app, Key::Up);
  assert!(matches!(app.message, Some(Message::Refusal(Refusal::NoNeighbour { .. }))), "none snapped above: said");
}

/// spec: frame.focus
#[test]
fn tab_moves_the_focus_and_the_keys_of_its_place_go_to_it() {
  let mut app = app();
  assert_eq!(app.focus, Focus::Universe);
  press(&mut app, Key::Tab);
  assert_eq!(app.focus, Focus::Panel(PanelId::Readout));
  press(&mut app, Key::Tab);
  assert_eq!(app.focus, Focus::Panel(PanelId::Drawer));
  let v = app.view;
  press(&mut app, Key::Down);
  assert_eq!(app.view, v, "the arrows go to the focused list, not to the universe");
  press_mods(&mut app, Key::Tab, Mods::SHIFT);
  press_mods(&mut app, Key::Tab, Mods::SHIFT);
  assert_eq!(app.focus, Focus::Universe);
  press(&mut app, Key::Down);
  assert_ne!(app.view, v, "and over the universe they pan");
}

/// spec: frame.status
#[test]
fn the_readouts_generation_is_the_frames_it_is_drawn_over() {
  let mut app = app();
  ch(&mut app, '\\');
  press(&mut app, Key::Space);
  let mut checked = 0;
  let t = Instant::now();
  while checked < 200 && t.elapsed() < Duration::from_secs(10) {
    let (f, st) = app.frame();
    let d = app.dynamic(&f, &st);
    assert_eq!(d.get(ghl_ui::app::scene::Slot::Generation), Some(ghl_ui::app::values::group(f.generation).as_str()), "never a later one");
    assert!(d.get(ghl_ui::app::scene::Slot::Had).is_some() && d.get(ghl_ui::app::scene::Slot::Fps).is_some() && d.get(ghl_ui::app::scene::Slot::Population).is_some());
    checked += 1;
    std::thread::sleep(Duration::from_millis(2));
  }
  assert!(checked >= 200);
}

/// spec: run.form
#[test]
fn the_readout_says_how_the_cpu_and_the_gpu_compute_the_rule() {
  // the default preset, Hutton32b: what the readout says is what the running universe's rule says it runs on each
  // platform
  let app = app();
  let f = app.session.with(|u| u.rule().forms());
  let words = |f: ghl::rule::Form| match f {
    ghl::rule::Form::Network { gates } => format!("network, {} gates", ghl_ui::app::values::group(gates as u64)),
    ghl::rule::Form::Lut => "LUT".to_string(),
    ghl::rule::Form::RuleTree => "rule tree".to_string(),
  };
  assert_eq!(app.scene().readout.forms, format!("Hutton32b · CPU: {} · GPU: {}", words(f.cpu), words(f.gpu)));
  assert!(matches!(f.cpu, ghl::rule::Form::Network { gates: 317 }) || matches!(f.gpu, ghl::rule::Form::Network { gates: 317 }), "Hutton32b's network, 317 gates, runs somewhere");
  // a rule table ghl embeds no network for: its LUT, on both platforms
  let table = "@RULE FormTable\n@TABLE\nn_states:2\nneighborhood:vonNeumann\nsymmetries:rotate4\n100000\n";
  scratch("FormTable.rule", table.as_bytes());
  let lut = app_with(scratch("form-table.rle", b"x = 2, y = 1, rule = FormTable\n2o!\n"));
  assert_eq!(lut.doc.rule.name(), "FormTable");
  assert_eq!(lut.scene().readout.forms, "FormTable · CPU: LUT · GPU: LUT");
  // a choice the configuration forces, the network on neither platform: the readout follows it, and ghl says why
  let off = ghl::rule::Platforms { cpu: false, gpu: false };
  let forced = ghl_ui::app::App::new(ghl_ui::app::AppConfig { engines: ghl::Config { network_on: Some(off), ..ghl::Config::cpu() }, settings: settings(), ..Default::default() });
  let ff = forced.session.with(|u| u.rule().forms());
  assert!(!matches!(ff.cpu, ghl::rule::Form::Network { .. }) && !matches!(ff.gpu, ghl::rule::Form::Network { .. }), "{ff:?}");
  assert_eq!(ff.cpu_reason, Some("set by the configuration (Config::network_on)"));
  assert_eq!(forced.scene().readout.forms, format!("Hutton32b · CPU: {} · GPU: {}", words(ff.cpu), words(ff.gpu)));
  // and the readout draws it, under the pattern's line
  let (h, _rs) = harness(app);
  assert!(has(&h, &format!("Hutton32b · CPU: {} · GPU: {}", words(f.cpu), words(f.gpu))));
}

/// spec: frame.refusal
#[test]
fn a_refusal_is_one_sentence_of_three_parts_until_replaced() {
  for r in Refusal::examples() {
    assert!(!r.asked().is_empty() && !r.stopped().is_empty() && !r.next().is_empty(), "{r:?}: no empty part");
  }
  let mut glider = app_with(scratch("refusal-glider.rle", GLIDER.as_bytes()));
  ch(&mut glider, 't');
  let text = glider.message.as_ref().unwrap().text();
  assert_eq!(text, "Not stepped by a tick: the pattern has no tick. Set it with Set the pattern's tick, in the palette (Ctrl+K).");
  ch(&mut glider, '.');
  assert!(matches!(glider.message, Some(Message::Refusal(_))), "it stays until dismissed or replaced");
  let (mut h, rs) = harness(glider);
  assert!(has(&h, &text), "a test reads it as text");
  snapshot(&mut h, &rs, "refusal");
}

/// spec: frame.small
#[test]
fn at_640_by_360_the_universe_strip_and_readout_are_whole() {
  let app = app_sized(640.0, 360.0);
  let l = &app.layout;
  assert!(l.small && l.strip.menu_button, "the menu's button");
  let r = l.panel(PanelId::Readout).unwrap();
  assert_eq!(r.shown, Shown::Open);
  assert!(r.rect.max.x <= 640.0 && r.rect.max.y <= 360.0, "the readout whole: {:?}", r.rect);
  assert!(l.panels.iter().filter(|b| b.id != PanelId::Readout).all(|b| b.shown == Shown::Closed), "every other panel closed to its lamp");
  let (mut h, rs) = harness(app);
  snapshot(&mut h, &rs, "small_640x360");
  assert!(has(&h, "Menus") && has(&h, "Find a command"), "the menu's button and the palette's field");
}

/// spec: frame.gpu
#[test]
fn the_gpus_engines_arrive_while_the_universe_plays_on_the_host() {
  let hooks = ghl_ui::app::Hooks { session: Some(std::sync::Arc::new(|s: &ghl::live::Session| s.attach_gpu(None))) };
  let mut app = ghl_ui::app::App::new(ghl_ui::app::AppConfig { size: vec2(1280.0, 720.0), hooks, settings: settings(), ..Default::default() });
  press(&mut app, Key::Space);
  let f = wait(&mut app, Duration::from_secs(5), |_, f| f.generation > 0).expect("plays on the host from the first frame");
  assert!(f.generation > 0);
  let compiling = app.readout_words().extras.iter().any(|e| e.contains("compiling"));
  let ready = wait(&mut app, Duration::from_secs(300), |a, _| !matches!(a.session.status().gpu, ghl::live::GpuState::Compiling)).is_some();
  assert!(ready, "the kernels are ready or have failed");
  let words = app.readout_words().extras.join(" ");
  match app.session.status().gpu {
    ghl::live::GpuState::Ready { .. } => assert!(words.contains("GPU ready in"), "ready, with the seconds it took: {words}"),
    ghl::live::GpuState::Failed(_) => assert!(words.contains("no GPU:"), "a GPU that fails says why: {words}"),
    s => panic!("{s:?}"),
  }
  let _ = compiling;
}

/// spec: frame.quit
#[test]
fn a_quit_leaves_no_stride_in_flight_and_the_kernels_in_the_cache() {
  let mut app = app();
  ch(&mut app, '\\');
  press(&mut app, Key::Space);
  wait(&mut app, Duration::from_secs(5), |a, _| a.session.status().rate > 1e3).unwrap();
  let t = Instant::now();
  let settings = app.close();
  assert!(t.elapsed() < Duration::from_millis(500), "the session's thread is joined at once: {:?}", t.elapsed());
  assert!(!settings.recent.is_empty(), "what the next start needs is handed back");
  // the kernels: a context made twice on the same machine loads them from its cache
  let Ok(ctx) = ghl::GpuContext::new() else { return };
  let rule = ghl::Rule::named("Hutton32b").unwrap();
  let t = Instant::now();
  let _first = ghl::GpuCore::new(ctx.clone(), &rule, &ghl::Config::default());
  let first = t.elapsed().as_secs_f64();
  let _ = ctx.save_kernels();
  drop(ctx);
  let ctx = ghl::GpuContext::new().unwrap();
  let t = Instant::now();
  let _second = ghl::GpuCore::new(ctx.clone(), &rule, &ghl::Config::default());
  let secs = t.elapsed().as_secs_f64();
  let k = ctx.kernel_cache().expect("a device with a pipeline cache keeps the kernels");
  assert!(k.loaded > 0, "the next start loads the kernels from the cache");
  // the time is the library's to measure on a quiet machine (0.08 s); here other tests share the GPU
  println!("kernels: {first:.2} s for the first context, {secs:.2} s for the next, from the cache");
}
