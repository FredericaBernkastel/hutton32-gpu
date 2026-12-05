//! Transport (ui/spec.html, Transport): commands applied to an app with a session and no window,
//! the outcome read in the universe and in the frames.

mod common;

use std::time::{Duration, Instant};

use common::*;
use ghl_ui::{
  app::{Asked, Command, Message, Refusal},
  keys::Key,
};

/// spec: run.play
#[test]
fn space_plays_and_a_pause_stops_the_generation_within_a_frame() {
  let mut app = app();
  let g0 = generation(&mut app);
  assert_eq!(g0, 0, "guard: the start is paused at generation 0");
  press(&mut app, Key::Space);
  let f = wait(&mut app, Duration::from_secs(5), |_, f| f.generation > 0).expect("generations advance while playing");
  assert!(f.generation > 0);
  assert_eq!(app.asked, Asked::PerSecond(6), "a new run plays at 64 generations a second");
  press(&mut app, Key::Space);
  let t = Instant::now();
  let paused = settle(&mut app).generation;
  assert!(t.elapsed() < Duration::from_millis(50), "the pause is shown at once");
  std::thread::sleep(Duration::from_millis(100));
  assert_eq!(app.session.frame().generation, paused, "after a pause the generation on screen stops changing");
}

/// spec: run.step
#[test]
fn a_dot_steps_exactly_one_generation() {
  let mut app = app();
  let g0 = generation(&mut app);
  ch(&mut app, '.');
  assert_eq!(settle(&mut app).generation, g0 + 1);
  ch(&mut app, '.');
  ch(&mut app, '.');
  assert_eq!(settle(&mut app).generation, g0 + 3, "from whichever engine holds the state");
}

/// spec: run.tick
#[test]
fn t_steps_the_counters_tick_and_the_tick_is_shown() {
  let mut app = app();
  assert_eq!(app.doc.tick, Some(272), "the default preset has its tick");
  for _ in 0..3 {
    ch(&mut app, 't');
  }
  let f = settle(&mut app);
  assert_eq!(f.generation, 3 * 272);
  let d = app.dynamic(&f, &app.session.status());
  assert_eq!(d.get(ghl_ui::app::scene::Slot::Ticks), Some("3 ticks + 0"), "the tick count beside the generation");

  // a pattern without one refuses T in a sentence that names the command
  let mut glider = app_with(scratch("glider.rle", GLIDER.as_bytes()));
  ch(&mut glider, 't');
  assert!(matches!(glider.message, Some(Message::Refusal(Refusal::NoTick))));
  assert_eq!(generation(&mut glider), 0, "nothing changed");
  glider.apply(Command::value("run.set-tick", "4"));
  ch(&mut glider, 't');
  assert_eq!(generation(&mut glider), 4, "a tick set by name");
}

/// spec: run.step-n
#[test]
fn a_number_of_generations_then_paused_again_and_a_pause_stops_a_long_step() {
  let mut app = app();
  app.apply(Command::value("run.step-n", "272*16"));
  let f = wait(&mut app, Duration::from_secs(10), |a, f| a.long.is_none() && f.generation == 4352).expect("the step ends");
  assert_eq!(f.generation, 4352);
  assert!(!app.session.status().running, "paused again");

  // a long step: how far it is in the message row, and the pause stops it where it is
  let mut soup = app_with(scratch("soup.rle", soup_rle(512).as_bytes()));
  soup.apply(Command::value("run.step-n", "2^40"));
  assert!(soup.long.is_some(), "a long step is in flight");
  assert!(matches!(soup.message, Some(Message::Work { .. })), "the message row says what is in flight");
  let shown =
    wait(&mut soup, Duration::from_secs(10), |a, f| f.generation > 0 && matches!(a.message, Some(Message::Work { done, .. }) if done > 0)).expect("how far it is, while it runs");
  assert!(shown.generation > 0, "frames come during the step");
  let text = soup.message.as_ref().unwrap().text();
  assert!(text.contains(" of 1,099,511,627,776") && text.contains("Esc stops it"), "{text}");
  press(&mut soup, Key::Space);
  let g = generation(&mut soup);
  assert!(g < 1 << 40, "stopped where it was: {g}");
  std::thread::sleep(Duration::from_millis(100));
  assert_eq!(generation(&mut soup), g, "and it stays stopped");
}

/// spec: run.speed
#[test]
fn the_brackets_change_the_speed_along_powers_of_two() {
  let mut app = app();
  ch(&mut app, ']');
  ch(&mut app, ']');
  assert_eq!(app.asked, Asked::PerSecond(8), "two rungs up from 64: 256 a second");
  press(&mut app, Key::Space);
  std::thread::sleep(Duration::from_millis(300));
  let (g0, t0) = (app.session.frame().generation, Instant::now());
  std::thread::sleep(Duration::from_millis(1000));
  let (g1, t1) = (app.session.frame().generation, Instant::now());
  let rate = (g1 - g0) as f64 / (t1 - t0).as_secs_f64();
  assert!((rate - 256.0).abs() / 256.0 < 0.05, "kept to the pace asked: {rate:.1} generations a second");
  ch(&mut app, '[');
  assert_eq!(app.asked, Asked::PerSecond(7));
  let words = app.readout_words();
  assert!(words.state.contains("128 gen/s asked"), "the state line shows the speed asked: {}", words.state);
}

/// spec: run.max
#[test]
fn backslash_lets_go_of_the_ladder() {
  let mut app = app();
  ch(&mut app, '\\');
  assert_eq!(app.asked, Asked::Max);
  press(&mut app, Key::Space);
  let f = wait(&mut app, Duration::from_secs(5), |a, _| a.session.status().rate > 1e4).expect("every frame's time filled with generations");
  let d = app.dynamic(&f, &app.session.status());
  assert!(d.get(ghl_ui::app::scene::Slot::Had).is_some_and(|s| s.ends_with("had")), "the dial shows the generations a second");
  assert!(app.session.status().engine.is_some(), "and the engine");
}

/// spec: run.stride
#[test]
fn every_frame_is_exactly_two_to_the_k_after_the_one_before() {
  let mut app = app();
  app.apply(Command::value("run.stride", "4096"));
  assert_eq!(app.asked, Asked::Stride(12));
  press(&mut app, Key::Space);
  let mut last = None;
  let mut seen = 0;
  let t0 = Instant::now();
  while seen < 20 && t0.elapsed() < Duration::from_secs(10) {
    if let Some(f) = app.session.frame_after(last.map_or(0, |(s, _)| s), Duration::from_millis(200)) {
      if let Some((_, g)) = last {
        assert_eq!((f.generation - g) % 4096, 0, "a frame a whole number of strides on");
        if f.generation > g {
          seen += 1;
        }
      }
      last = Some((f.seq, f.generation));
    }
  }
  assert!(seen >= 20);
  app.apply(Command::value("run.stride", "1000"));
  assert!(matches!(app.message, Some(Message::Refusal(Refusal::Value { .. }))), "not a power of two: refused before it runs");
}

/// spec: run.rewind
#[test]
fn home_goes_back_to_the_start_with_what_was_learned() {
  let mut app = app();
  app.apply(Command::value("run.step-n", "2^14"));
  wait(&mut app, Duration::from_secs(20), |a, f| a.long.is_none() && f.generation == 1 << 14).expect("the step ends");
  let t_first = Instant::now();
  press(&mut app, Key::Home);
  let f = settle(&mut app);
  assert_eq!(f.generation, 0, "the start's generation");
  assert!(t_first.elapsed() < Duration::from_millis(50), "within a frame or two");
  let (cells, want) = frame_and_universe(&app, &f);
  assert_eq!(cells, want, "the start's cells");
}

/// spec: run.origin
#[test]
fn a_generation_made_the_start_is_where_rewind_goes() {
  let mut app = app();
  ch(&mut app, 't');
  settle(&mut app);
  press_mods(&mut app, Key::Home, ghl_ui::keys::Mods::SHIFT);
  ch(&mut app, 't');
  assert_eq!(generation(&mut app), 544);
  press(&mut app, Key::Home);
  assert_eq!(generation(&mut app), 272, "back to the generation made the start");
}

/// spec: run.goto
#[test]
fn a_run_to_a_generation_stops_there_exactly() {
  let mut app = app();
  app.apply(Command::value("run.goto", "2^12"));
  let f = wait(&mut app, Duration::from_secs(20), |a, f| a.long.is_none() && f.generation == 4096).expect("the run reaches it");
  assert_eq!(f.generation, 4096);
  // and back below it, from the start
  app.apply(Command::value("run.goto", "1000"));
  let f = wait(&mut app, Duration::from_secs(20), |a, f| a.long.is_none() && f.generation == 1000).expect("from the start again");
  assert_eq!(f.generation, 1000);
  press_mods(&mut app, Key::Home, ghl_ui::keys::Mods::SHIFT);
  app.apply(Command::value("run.goto", "10"));
  assert!(matches!(app.message, Some(Message::Refusal(Refusal::BeforeOrigin { .. }))));
}

/// A soup of Life as RLE, `side` cells a side.
pub fn soup_rle(side: usize) -> String {
  let g = ghl_ui::patterns::soup(side as u32, 2, 0x5EED);
  ghl::io::write_rle(&g, "B3/S23", true)
}
