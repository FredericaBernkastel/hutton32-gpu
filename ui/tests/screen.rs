//! Fullscreen, the clean view and the screensaver (ui/spec.html, Fullscreen and screensaver).

mod common;

use std::time::Duration;

use common::{e2e::*, *};
use ghl_ui::{
  app::{
    light::Display,
    pages::{Field, Section, Value},
    App, Command, Request, SettingCmd,
  },
  keys::Key,
  settings::{Entry, EntryView},
};

/// The app's clock moved on by `secs` in steps of `step`, each step given a little of the real
/// time a window's frames would (the universe plays in real time meanwhile: a fiftieth of a
/// second a step, so that the session has the time to step between the app's questions).
fn run_clock(app: &mut App, secs: f64, step: f64) {
  let t0 = app.now;
  let mut t = t0;
  while t < t0 + secs {
    t += step;
    app.tick(t);
    std::thread::sleep(Duration::from_millis(20));
  }
}

/// Until the saver has opened its entry and set it going.
fn applied(app: &mut App) {
  for _ in 0..2000 {
    let t = app.now + 0.01;
    app.tick(t);
    if app.saver.as_ref().is_some_and(|s| s.applied) {
      return;
    }
    std::thread::sleep(Duration::from_millis(2));
  }
  panic!("the entry did not open");
}

/// spec: full.toggle
#[test]
fn f11_goes_fullscreen_and_back_with_the_view_centred_on_the_same_cell() {
  let mut app = app_sized(1280.0, 720.0);
  let (w, h) = app.viewport_px();
  let centre = app.view.cell_at(w, h, w / 2.0, h / 2.0);
  press(&mut app, Key::F(11));
  assert!(app.fullscreen);
  assert!(app.requests.contains(&Request::Fullscreen(true)), "the window covers its display");
  // the display's size: the cell at the centre stays there
  app.apply(Command::Resize(vec(2560.0, 1440.0), 1.0));
  let (w, h) = app.viewport_px();
  assert_eq!(app.view.cell_at(w, h, w / 2.0, h / 2.0), centre);
  press(&mut app, Key::F(11));
  assert!(!app.fullscreen && app.requests.contains(&Request::Fullscreen(false)), "and the same key comes back");
}

/// spec: full.clean
#[test]
fn f10_leaves_nothing_but_the_universe_and_a_key_shows_its_name() {
  let (mut h, _rs) = harness(app());
  assert!(has(&h, "Find a command"));
  apply(&mut h, Command::key(Key::F(10)));
  let a = &h.state().app;
  assert!(a.clean && a.requests.contains(&Request::Pointer(false)), "no pointer");
  assert!(!has(&h, "Find a command") && !has(&h, "Play or pause"), "no strip, no panel");
  assert_eq!(a.layout.free, egui::Rect::from_min_size(egui::Pos2::ZERO, a.size), "the universe has the whole window");
  // the next key does what it does, and says its name for a second
  let s0 = h.state().app.view.scale;
  apply(&mut h, Command::key(Key::Char('=')));
  assert_ne!(h.state().app.view.scale, s0, "zoomed in");
  assert_eq!(h.state().app.scene().key_shown.map(|k| k.0), Some("Zoom in".to_string()));
  let t = h.state().app.now + 1.5;
  h.state_mut().app.tick(t);
  assert!(h.state().app.scene().key_shown.is_none(), "gone after a second");
  // Esc brings everything back
  apply(&mut h, Command::key(Key::Escape));
  assert!(!h.state().app.clean && h.state().app.requests.contains(&Request::Pointer(true)));
  h.run_steps(2);
  assert!(has(&h, "Find a command"));
}

/// spec: full.display
#[test]
fn fullscreen_opens_on_the_display_named() {
  let mut app = app();
  let d = Display { name: "DISPLAY1".into(), all: vec!["DISPLAY1".into(), "DISPLAY2".into()], ..Default::default() };
  app.apply(Command::Display(d));
  let page = app.page(Section::Screen);
  let Field::Choice { index, options } = &page[0].field else { panic!("a choice") };
  assert_eq!((index, options.len()), (&0, 3), "the one the window is on, and each display by name");
  app.apply(Command::Setting(SettingCmd::Set(Section::Screen, 0, Value::Index(2))));
  assert_eq!(app.settings.screen.display.as_deref(), Some("DISPLAY2"));
  press(&mut app, Key::F(11));
  assert!(app.requests.contains(&Request::Fullscreen(true)), "the platform opens it on the display the settings name");
}

/// A playlist of two entries: a still block, then a glider.
fn playlist(app: &mut App, minutes: u32) {
  let block = scratch("saver-block.rle", b"x = 2, y = 2, rule = B3/S23\n2o$2o!\n");
  let glider = scratch("saver-glider.rle", GLIDER.as_bytes());
  app.settings.screen.playlist = vec![
    Entry { pattern: block.display().to_string(), speed: "64".into(), view: EntryView::Fitted, minutes },
    Entry { pattern: glider.display().to_string(), speed: "64".into(), view: EntryView::Following, minutes },
  ];
}

/// spec: full.saver
#[test]
fn f9_plays_the_playlist_fullscreen_with_nothing_but_the_universe_and_esc_ends_it() {
  let mut app = app_sized(1280.0, 720.0);
  playlist(&mut app, 10);
  let before = app.doc.name.clone();
  press(&mut app, Key::F(9));
  assert!(app.saver.is_some() && app.clean && app.fullscreen, "fullscreen, nothing but the universe");
  applied(&mut app);
  assert_eq!(app.doc.name, "saver-block.rle", "its first entry");
  app.session.settle();
  assert!(app.session.status().running, "playing");
  press(&mut app, Key::Escape);
  wait(&mut app, Duration::from_secs(10), |a, _| a.doc.name == before).expect("the pattern before it is back");
  assert!(app.saver.is_none() && !app.clean && !app.fullscreen);
  assert!(app.requests.contains(&Request::Fullscreen(false)));
}

/// spec: full.playlist
#[test]
fn the_playlist_has_its_entries_each_with_pattern_speed_view_and_minutes_in_order_or_shuffled() {
  let mut app = app();
  let n0 = app.settings.screen.entries().len();
  assert_eq!(n0, Entry::shipped().len(), "the list as shipped, at first");
  let page = app.page(Section::Screen);
  let add = page.len() - 1;
  assert_eq!(page[add].name, "Add the open pattern");
  app.apply(Command::Setting(SettingCmd::Set(Section::Screen, add, Value::Press)));
  assert_eq!(app.settings.screen.playlist.len(), n0 + 1);
  // the second entry's fields: pattern, speed, view, minutes
  let base = 2 + 5;
  app.apply(Command::Setting(SettingCmd::Set(Section::Screen, base + 1, Value::Text("2^10 a frame".into()))));
  app.apply(Command::Setting(SettingCmd::Set(Section::Screen, base + 2, Value::Index(1))));
  app.apply(Command::Setting(SettingCmd::Set(Section::Screen, base + 3, Value::Num(30.0))));
  let e = &app.settings.screen.playlist[1];
  assert_eq!((e.speed.as_str(), e.view, e.minutes), ("2^10 a frame", EntryView::Following, 30));
  // in order, or shuffled
  playlist(&mut app, 10);
  let first = app.settings.screen.playlist[0].clone();
  app.settings.screen.playlist.extend((0..6).map(|_| first.clone()));
  app.start_saver(false);
  assert_eq!(app.saver.as_ref().unwrap().order, (0..8).collect::<Vec<_>>());
  app.stop_saver();
  app.apply(Command::Setting(SettingCmd::Set(Section::Screen, 1, Value::Bool(true))));
  app.start_saver(false);
  let order = app.saver.as_ref().unwrap().order.clone();
  let mut sorted = order.clone();
  sorted.sort();
  assert_eq!(sorted, (0..8).collect::<Vec<_>>(), "every entry once");
  assert_ne!(order, sorted, "in an order of chance");
}

/// spec: full.playlist
#[test]
fn the_list_as_shipped_plays_a_universe_of_each_kind_and_every_entry_opens() {
  let shipped = Entry::shipped();
  assert!(shipped.len() >= 5, "a list, not one universe: {shipped:?}");
  let mut rules = Vec::new();
  for e in &shipped {
    let mut app = app_sized(1280.0, 720.0);
    app.settings.screen.playlist = vec![e.clone()];
    app.start_saver(false);
    applied(&mut app);
    let s = app.saver.as_ref().unwrap();
    let p = s.played.last().expect("a play");
    assert!(p.opened, "{:?} opens its pattern, not the universe before it: {}", e.pattern, p.name);
    app.session.settle();
    assert!(app.session.status().population > 0, "{:?} has live cells", e.pattern);
    rules.push(app.doc.rule.name().to_string());
    app.stop_saver();
  }
  rules.sort();
  rules.dedup();
  assert!(rules.len() >= 3, "more than one rule: {rules:?}");
}

/// spec: full.settle
#[test]
fn a_universe_that_stands_still_is_left_after_ten_seconds_and_one_that_moves_plays_on() {
  let mut app = app_sized(1280.0, 720.0);
  playlist(&mut app, 1);
  app.start_saver(false);
  applied(&mut app);
  assert_eq!(app.doc.name, "saver-block.rle");
  run_clock(&mut app, 9.0, 0.25);
  assert_eq!(app.saver.as_ref().unwrap().at, 0, "nine seconds of a block: still on it");
  run_clock(&mut app, 2.0, 0.25);
  let s = app.saver.as_ref().unwrap();
  assert_eq!((s.at, s.left.last().copied()), (1, Some((0, "settled"))), "left after ten seconds of nothing new");
  applied(&mut app);
  assert_eq!(app.doc.name, "saver-glider.rle");
  run_clock(&mut app, 15.0, 0.5);
  assert_eq!(app.saver.as_ref().unwrap().at, 1, "a glider moves on: it is not left");
  // and its minutes end it
  run_clock(&mut app, 50.0, 0.5);
  assert_eq!(app.saver.as_ref().unwrap().left.last().copied(), Some((1, "its minutes")));
}

/// spec: full.still
#[test]
fn nothing_the_interface_draws_stays_on_the_same_pixels_in_the_screensaver() {
  let (mut h, _rs) = harness(app());
  playlist(&mut h.state_mut().app, 10);
  h.state_mut().app.start_saver(false);
  applied(&mut h.state_mut().app);
  h.run_steps(2);
  let scene = h.state().app.scene();
  assert!(scene.clean, "no strip, no panel, no pointer");
  assert!(scene.saver_name.as_ref().is_some_and(|n| n.0 == "saver-block.rle"), "the entry's name");
  assert!(!has(&h, "Find a command"));
  // five and a half seconds after the entry began (the harness's clock and the one `applied`
  // moved on are apart by however long the opening took)
  let started = h.state().app.saver.as_ref().unwrap().started;
  let t = started.max(h.state().app.now) + 5.5;
  h.state_mut().app.tick(t);
  h.state_mut().t = t;
  h.run_steps(2);
  assert!(h.state().app.scene().saver_name.is_none(), "the name is gone after five seconds, and nothing of the interface is left");
}
