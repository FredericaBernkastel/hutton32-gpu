//! What the scenarios share: an app with a session and no window, keys pressed, frames waited
//! for, and the cells of a frame against the universe's own.
#![allow(dead_code, reason = "each test file uses a part of these helpers")]

pub mod e2e;
pub mod gpu;

use std::{
  path::PathBuf,
  sync::Arc,
  time::{Duration, Instant},
};

use egui::vec2;
use ghl::{
  live::{Frame, Pixels},
  Config, Rect,
};
use ghl_ui::{
  app::{App, AppConfig, Command},
  keys::{Key, Mods, Press},
  settings::Settings,
};

/// An app at 1920 × 1080 points, a point a pixel, on the host's engines.
pub fn app() -> App {
  app_sized(1920.0, 1080.0)
}

pub fn app_sized(w: f32, h: f32) -> App {
  App::new(AppConfig { size: vec2(w, h), engines: Config::cpu(), settings: settings(), ..Default::default() })
}

/// An app with a pattern of its own.
pub fn app_with(path: PathBuf) -> App {
  App::new(AppConfig { open: Some(path), size: vec2(1920.0, 1080.0), engines: Config::cpu(), settings: settings(), ..Default::default() })
}

/// The settings as shipped, with nothing a person kept.
pub fn settings() -> Settings {
  Settings::default()
}

pub fn press(app: &mut App, k: Key) {
  app.apply(Command::Key(Press::plain(k)));
}

pub fn press_mods(app: &mut App, k: Key, mods: Mods) {
  app.apply(Command::Key(Press::new(k, mods)));
}

pub fn ch(app: &mut App, c: char) {
  app.apply(Command::Key(Press::ch(c)));
}

/// Characters typed into a text field, as the platform gives them: a press and its text.
pub fn type_text(app: &mut App, t: &str) {
  for c in t.chars() {
    app.apply(Command::Key(Press::plain(Key::Char(c.to_ascii_lowercase()))));
    app.apply(Command::Text(c.to_string()));
  }
}

/// Wait until `pred` holds of the newest frame, ticking the app as a window would.
pub fn wait(app: &mut App, timeout: Duration, mut pred: impl FnMut(&App, &Frame) -> bool) -> Option<Arc<Frame>> {
  let t0 = Instant::now();
  let base = app.now;
  loop {
    app.tick(base + t0.elapsed().as_secs_f64());
    let f = app.session.frame();
    if pred(app, &f) {
      return Some(f);
    }
    if t0.elapsed() > timeout {
      return None;
    }
    std::thread::sleep(Duration::from_millis(1));
  }
}

/// Wait for the session to have done every command sent, and a frame to show it.
pub fn settle(app: &mut App) -> Arc<Frame> {
  app.session.settle();
  app.session.frame()
}

/// The cells of a frame of single cells, and what the universe holds in the same view.
pub fn frame_and_universe(app: &App, f: &Frame) -> (Vec<u8>, Vec<u8>) {
  let Pixels::Cells(c) = &f.pixels else { panic!("a frame of single cells, cut on the host") };
  let v = f.view;
  let rect = Rect::new(v.x, v.y, v.w as u64, v.h as u64);
  let want = app.session.with(move |u| {
    let mut out = vec![0u8; (rect.w * rect.h) as usize];
    u.read_region(rect, &mut out);
    out
  });
  (c.clone(), want)
}

/// The research's patterns folder.
pub fn research(rel: &str) -> PathBuf {
  ghl_ui::files::repo().join("research").join("patterns").join(rel)
}

/// A file in a folder of the test's own.
pub fn scratch(name: &str, bytes: &[u8]) -> PathBuf {
  let dir = std::env::temp_dir().join(format!("ghl-ui-tests-{}", std::process::id()));
  std::fs::create_dir_all(&dir).expect("a scratch folder");
  let p = dir.join(name);
  std::fs::write(&p, bytes).expect("a scratch file");
  p
}

/// A glider, heading down and right.
pub const GLIDER: &str = "#N Glider\nx = 3, y = 3, rule = B3/S23\nbob$2bo$3o!\n";

/// The generation the session is at, all commands done.
pub fn generation(app: &mut App) -> u64 {
  app.session.settle();
  app.session.status().generation
}

/// Ticks of the app's clock, as frames would give them, for `secs`.
pub fn run_for(app: &mut App, secs: f64) {
  let t0 = Instant::now();
  let base = app.now;
  while t0.elapsed().as_secs_f64() < secs {
    app.tick(base + t0.elapsed().as_secs_f64());
    std::thread::sleep(Duration::from_millis(2));
  }
}

pub fn vec(w: f32, h: f32) -> egui::Vec2 {
  vec2(w, h)
}
