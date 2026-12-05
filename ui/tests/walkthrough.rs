//! A whole job, from nothing (ui/spec.html, A whole job): its first six steps as one scenario, by
//! keyboard alone. No pointer event is in it: every command is a key or a character typed.

mod common;

use std::time::{Duration, Instant};

use common::*;
use ghl::EngineKind;
use ghl_ui::{
  app::{scene::Slot, Asked, Command},
  keys::{Key, Mods, Press},
};

/// spec: frame.start, run.play, run.tick, view.cursor, view.zoom, run.goto, run.max, keys.palette
#[test]
fn steps_one_to_six_of_the_whole_job_with_no_pointer() {
  // 1 · start with no arguments: the 8-bit counter of Hutton32b, generation 0, paused, fitted
  let mut app = app();
  assert_eq!(app.doc.name, "hutton32b_8bit_counter.rle");
  assert_eq!(app.doc.size, (191, 197));
  assert_eq!(generation(&mut app), 0);
  assert!(!app.session.status().running);

  // 2 · Space: play at the starting speed, 64 generations a second
  press(&mut app, Key::Space);
  assert_eq!(app.asked, Asked::PerSecond(6));
  let f0 = wait(&mut app, Duration::from_secs(5), |_, f| f.generation > 0).expect("it plays");
  let t0 = Instant::now();
  std::thread::sleep(Duration::from_millis(1000));
  let g1 = app.session.frame().generation;
  let rate = (g1 - f0.generation) as f64 / t0.elapsed().as_secs_f64();
  assert!((rate - 64.0).abs() < 64.0 * 0.1, "64 generations a second: {rate:.1}");

  // 3 · Space, then T three times: paused; three ticks of 272
  press(&mut app, Key::Space);
  let paused = generation(&mut app);
  for _ in 0..3 {
    ch(&mut app, 't');
  }
  let f = settle(&mut app);
  assert_eq!(f.generation, paused + 3 * 272, "three ticks of 272 generations");
  let d = app.dynamic(&f, &app.session.status());
  let ticks = d.get(Slot::Ticks).expect("the readout shows the tick count");
  assert!(ticks.ends_with(&format!("+ {}", paused % 272)) && ticks.contains("ticks"), "{ticks}");

  // 4 · C, the arrows, = =: the cell cursor; the scale twice doubled about it; the readings
  // under the cursor give the cell and its state
  ch(&mut app, 'c');
  for k in [Key::Right, Key::Right, Key::Down] {
    press(&mut app, k);
    app.apply(Command::KeyUp(k));
  }
  let c = app.cursor.expect("the cell cursor");
  let s0 = app.view.scale;
  let (w, h) = app.viewport_px();
  let before = app.view.pixel_of(w, h, c.0, c.1);
  ch(&mut app, '=');
  ch(&mut app, '=');
  assert_eq!(app.view.scale, s0.zoom_in().zoom_in(), "the scale, twice doubled");
  let after = app.view.pixel_of(w, h, c.0, c.1);
  assert!((before.0 - after.0).abs() <= 2.0 && (before.1 - after.1).abs() <= 2.0, "about the cursor");
  wait(&mut app, Duration::from_secs(5), |a, _| a.under_cursor.is_some_and(|u| u.0 == c)).expect("the reading under the cursor");
  let state = app.session.with(move |u| {
    let mut out = [0u8; 1];
    u.read_region(ghl::Rect::new(c.0, c.1, 1, 1), &mut out);
    out[0]
  });
  assert_eq!(app.under_cursor, Some((c, state)), "the cell and its state");
  assert!(app.readout_words().extras.iter().any(|e| *e == format!("cursor {},{}", c.0, c.1)), "its coordinates in the readout");
  let d = app.dynamic(&app.session.frame(), &app.session.status());
  assert_eq!(d.get(Slot::Cursor), Some(format!("state {state}").as_str()));

  // 5 · Ctrl+K, "run to", Enter, 2^20, Enter: stops at generation 1,048,576 exactly
  app.apply(Command::Key(Press::new(Key::Char('k'), Mods::CTRL)));
  type_text(&mut app, "run to");
  press(&mut app, Key::Enter);
  type_text(&mut app, "2^20");
  press(&mut app, Key::Enter);
  let f = wait(&mut app, Duration::from_secs(60), |a, f| a.long.is_none() && f.generation == 1 << 20).expect("the run reaches 2^20");
  assert_eq!(f.generation, 1_048_576);
  std::thread::sleep(Duration::from_millis(100));
  assert_eq!(generation(&mut app), 1_048_576, "and stops there");

  // 6 · \: as fast as the frames allow, on the recursion
  ch(&mut app, '\\');
  press(&mut app, Key::Space);
  assert_eq!(app.asked, Asked::Max);
  let ok = wait(&mut app, Duration::from_secs(20), |a, _| a.session.status().rate > 1e12).is_some();
  let st = app.session.status();
  assert!(ok, "every frame's time filled with generations: {:.3e} a second", st.rate);
  assert_eq!(st.holder, EngineKind::Host, "on the recursion");
  assert!(app.readout_words().state.starts_with("playing · max"), "{}", app.readout_words().state);
}
