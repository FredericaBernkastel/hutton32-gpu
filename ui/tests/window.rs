//! The program in a real window (ui/spec.html, How it is built and held: the program timing
//! itself). These open a window on the display, so they are run by hand on the evaluation
//! machine, nothing else running:
//!
//!     cargo build --release --offline
//!     cargo test --release --offline --test window -- --ignored --test-threads 1
//!
//! The timing runs cover the display (borderless fullscreen): the 3 ms rule holds there and not
//! in a window (ui/docs/phase0.md, present-500). The program wakes the display before it measures.

use std::{path::PathBuf, process::Command};

/// The release build where there is one: the test profile keeps debug assertions, which a
/// timing run must not have.
fn exe() -> PathBuf {
  let release = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target").join("release").join("ghl-ui.exe");
  if release.exists() {
    release
  } else {
    PathBuf::from(env!("CARGO_BIN_EXE_ghl-ui"))
  }
}

/// The summary line of a timing run, and everything the program said.
fn run(args: &[&str]) -> (String, String) {
  let log = std::env::temp_dir().join(format!("ghl-ui-window-{}.tsv", std::process::id()));
  let _ = std::fs::remove_file(&log);
  let out = Command::new(exe()).args(args).arg("--log").arg(&log).output().expect("the program runs");
  let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
  let line = std::fs::read_to_string(&log).unwrap_or_default();
  (line, said)
}

/// A number after `key` in a summary line.
fn field(line: &str, key: &str) -> f64 {
  let at = line.find(key).unwrap_or_else(|| panic!("{key} in {line}")) + key.len();
  line[at..]
    .trim_start()
    .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == 'e' || c == '+' || c == '-'))
    .next()
    .and_then(|s| s.parse().ok())
    .unwrap_or_else(|| panic!("a number after {key} in {line}"))
}

fn research(rel: &str) -> String {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("research").join("patterns").join(rel).display().to_string()
}

/// spec: frame.lost
#[test]
#[ignore = "opens a window on the display"]
fn after_a_driver_reset_the_window_draws_again_within_a_second() {
  let (line, said) = run(&["--size", "1600x900", "--measure", "6", "--lose-after", "3"]);
  let ms = said
    .lines()
    .find_map(|l| l.split("drawing again after ").nth(1))
    .and_then(|r| r.split(' ').next())
    .and_then(|n| n.parse::<f64>().ok())
    .unwrap_or_else(|| panic!("the device made anew: {said}"));
  assert!(ms < 1000.0, "drawing again within a second: {ms} ms");
  assert!(said.contains("the run goes on from generation"), "the message row says where the run goes on from: {said}");
  assert!(field(&line, "frames") > 1000.0, "frames went on after the loss: {line}");
}

/// spec: frame.panel-undock
#[test]
#[ignore = "opens a window on the display"]
fn an_undocked_panel_draws_in_a_window_of_its_own() {
  let (line, _) = run(&["--size", "1600x900", "--measure", "4", "--undock"]);
  assert!(field(&line, "undocked window's frames") > 100.0, "the panel's window keeps up with the run: {line}");
}

/// spec: view.rate, view.size
#[test]
#[ignore = "covers the display for some two minutes"]
fn the_display_rate_on_four_universes_with_a_view_of_the_displays_size() {
  let counter = research("presets/hutton32b_8bit_counter.rle");
  let galaxy = research("life/metapixel-galaxy.mc");
  let squares = research("misc/squares.rle");
  for args in [vec![counter.as_str(), "--one"], vec![galaxy.as_str(), "--one"], vec![squares.as_str(), "--one"], vec!["--soup", "1440", "--one"]] {
    let mut a = vec!["--fullscreen", "--measure", "20"];
    a.extend(args.iter().copied());
    let (line, _) = run(&a);
    println!("{line}");
    assert!(field(&line, "fps") >= 480.0, "480 frames a second or more: {line}");
    assert!(field(&line, "over 3 ms") <= 1.0, "every other frame within 3 ms of the one before: {line}");
  }
}

/// spec: run.max-recursion
#[test]
#[ignore = "covers the display for half a minute"]
fn a_settled_universe_on_the_recursion_keeps_its_frames_at_two_to_the_thirty_a_stride() {
  let (line, _) = run(&["--fullscreen", "--measure", "20", "--soup", "512", "--stride", "30"]);
  println!("{line}");
  assert!(field(&line, "p99") <= 12.0, "one frame in a hundred within 12 ms of the one before: {line}");
}

/// spec: full.saver
#[test]
#[ignore = "covers the display for an hour"]
fn the_screensaver_plays_its_list_for_an_hour_within_the_frame_bounds() {
  // the playlist as shipped, each entry for its minutes or until it settles, over and over
  let (line, said) = run(&["--fullscreen", "--saver", "--measure", "3600"]);
  println!("{line}");
  assert!(!line.is_empty(), "the run reached its end and wrote its summary: {said}");
  let entries = field(&line, "entries");
  assert!(entries >= 5.0, "a list, not one universe: {line}");
  assert_eq!(field(&line, "played"), entries, "every entry played: {line}");
  assert_eq!(field(&line, "not opened"), 0.0, "every entry opened its pattern: {line}");
  assert!(field(&line, "fps") >= 480.0, "480 frames a second or more for the hour: {line} {said}");
  assert!(field(&line, "over 3 ms") <= 1.0, "every other frame within 3 ms of the one before: {line}");
}
