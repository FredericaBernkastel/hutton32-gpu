//! Patterns and rules (ui/spec.html, Patterns and rules): files opened off the frame, refused
//! with the line that is wrong, the universe on screen unchanged until the new one is whole.

mod common;

use std::{io::Write as _, time::Duration};

use common::*;
use ghl_ui::app::{App, Command, Message, Refusal};

/// Wait for an open in flight to finish.
fn opened(app: &mut App) {
  wait(app, Duration::from_secs(30), |a, _| !matches!(a.message, Some(Message::Work { .. }))).expect("the open finishes");
}

fn gz(text: &str) -> Vec<u8> {
  let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
  e.write_all(text.as_bytes()).expect("gzip");
  e.finish().expect("gzip")
}

/// spec: file.open
#[test]
fn a_pattern_opens_at_generation_zero_fitted_under_its_rule() {
  let mut app = app();
  ch(&mut app, 't');
  settle(&mut app);
  // RLE, gzipped
  app.apply(Command::value("file.open", &scratch("glider.rle.gz", &gz(GLIDER)).display().to_string()));
  opened(&mut app);
  assert_eq!(app.doc.name, "glider.rle.gz");
  assert_eq!(app.doc.rule.name(), "B3/S23", "under the rule its header names");
  let f = settle(&mut app);
  assert_eq!(f.generation, 0);
  let (cells, uni) = frame_and_universe(&app, &f);
  assert_eq!(cells, uni);
  assert_eq!(cells.iter().filter(|&&c| c != 0).count(), 5, "the glider's five cells are on screen");
  // macrocell
  app.apply(Command::value("file.open", &research("life/metapixel-galaxy.mc").display().to_string()));
  opened(&mut app);
  assert_eq!(app.doc.name, "metapixel-galaxy.mc");
  assert!(app.session.with(|u| u.population()) > 0);
  // and a path typed is completed from the disk
  app.apply(Command::act("file.open"));
  let mut dir = research("life").display().to_string();
  dir.push_str("\\metapix");
  if let Some(p) = &mut app.palette {
    p.text = dir;
  }
  press(&mut app, ghl_ui::keys::Key::Tab);
  assert!(app.palette.as_ref().is_some_and(|p| p.text.ends_with("metapixel-galaxy.mc")), "completed: {:?}", app.palette.as_ref().map(|p| &p.text));
}

/// spec: file.drop
#[test]
fn a_file_dropped_opens_and_anything_else_is_refused() {
  let mut app = app();
  app.apply(Command::Drop(scratch("dropped.rle", GLIDER.as_bytes())));
  opened(&mut app);
  assert_eq!(app.doc.name, "dropped.rle");
  app.apply(Command::Drop(scratch("notes.txt", b"hello")));
  assert!(matches!(app.message, Some(Message::Refusal(Refusal::NotAPattern { .. }))));
  assert_eq!(app.doc.name, "dropped.rle", "the universe on screen is still there");
}

/// spec: file.rule
#[test]
fn the_same_cells_run_under_the_rule_chosen() {
  let mut blink = app_with(scratch("blinker.rle", b"x = 3, y = 1, rule = B3/S23\n3o!\n"));
  let before = blink.session.with(|u| {
    let b = u.bounding_box().unwrap();
    let mut out = vec![0u8; (b.w * b.h) as usize];
    u.read_region(b, &mut out);
    (b, out)
  });
  blink.apply(Command::value("file.rule", "B36/S23"));
  assert_eq!(blink.doc.rule.name(), "B36/S23");
  let after = blink.session.with(move |u| {
    let mut out = vec![0u8; (before.0.w * before.0.h) as usize];
    u.read_region(before.0, &mut out);
    out
  });
  assert_eq!(after, before.1, "the same cells");
  // states the rule does not have: refused before anything changes
  let mut counter = app();
  counter.apply(Command::value("file.rule", "B3/S23"));
  assert!(matches!(counter.message, Some(Message::Refusal(Refusal::States { .. }))), "{:?}", counter.message);
  assert_eq!(counter.doc.rule.name(), "Hutton32b");
}

/// spec: file.refusal
#[test]
fn a_refusal_names_the_file_the_line_and_what_is_wrong() {
  let mut app = app();
  let bad = scratch("counter-bad.rle", b"#C a comment\nx = 3, y = 1, rule = B3/S23\n\nbo$\n2bC!\n");
  app.apply(Command::value("file.open", &bad.display().to_string()));
  opened(&mut app);
  let Some(Message::Refusal(r)) = &app.message else { panic!("refused: {:?}", app.message) };
  let s = r.sentence();
  assert!(s.contains("counter-bad.rle") && s.contains("line 5") && s.contains("state 3"), "{s}");
  assert_eq!(app.doc.name, "hutton32b_8bit_counter.rle", "the universe that was on screen is still there");
  let unknown = scratch("loop.rle", b"x = 1, y = 1, rule = Nonesuch-Loops\no!\n");
  app.apply(Command::value("file.open", &unknown.display().to_string()));
  opened(&mut app);
  let Some(Message::Refusal(r)) = &app.message else { panic!("refused") };
  assert!(r.sentence().contains("Nonesuch-Loops") && r.sentence().contains("beside it"), "{}", r.sentence());
}

/// spec: file.recent
#[test]
fn the_last_patterns_are_listed_newest_first_and_a_gone_one_says_so() {
  let mut app = app();
  let a = scratch("recent-a.rle", GLIDER.as_bytes());
  let b = scratch("recent-b.rle", GLIDER.as_bytes());
  for p in [&a, &b] {
    app.apply(Command::value("file.open", &p.display().to_string()));
    opened(&mut app);
  }
  assert_eq!(app.settings.recent[0].path, b, "newest first");
  assert_eq!(app.settings.recent[1].path, a);
  assert_eq!(app.settings.recent[0].rule, "B3/S23", "with its rule");
  std::fs::remove_file(&a).expect("the file goes");
  app.apply(Command::act("file.recent"));
  let rows = app.palette_rows();
  assert!(rows.iter().any(|r| r.label.contains("recent-a.rle") && r.label.contains("no longer on the disk")));
  app.apply(Command::value("file.recent", "1"));
  assert!(matches!(app.message, Some(Message::Refusal(Refusal::Gone { .. }))));
}

/// spec: file.library
#[test]
fn the_drawer_lists_the_library_and_typing_narrows_it() {
  let mut app = app();
  wait(&mut app, Duration::from_secs(60), |a, _| a.library_ready()).expect("the library is read");
  app.apply(Command::Key(ghl_ui::keys::Press::new(ghl_ui::keys::Key::Char('l'), ghl_ui::keys::Mods::CTRL)));
  assert!(app.library.typing, "Ctrl+L: the drawer's field");
  type_text(&mut app, "galaxy");
  let rows = app.drawer_rows(1);
  assert!(rows.iter().any(|r| r.name == "metapixel-galaxy.mc"), "narrowed to the names that hold it");
  assert!(rows.iter().filter(|r| !r.folder).all(|r| r.name.to_lowercase().contains("galaxy")));
  let i = rows.iter().position(|r| r.name == "metapixel-galaxy.mc").unwrap();
  app.library.selected = i;
  press(&mut app, ghl_ui::keys::Key::Enter);
  opened(&mut app);
  assert_eq!(app.doc.name, "metapixel-galaxy.mc", "Enter opens one");
  wait(&mut app, Duration::from_secs(120), |a, _| a.headers_ready()).expect("the headers are read");
  let scene = app.scene();
  assert!(scene.drawer.iter().any(|l| l.current), "the pattern that is open is marked");
  let h = app.library.headers.get(&research("life/metapixel-galaxy.mc")).expect("its header");
  assert_eq!(h.rule.as_deref(), Some("B3/S23"));
  assert!(h.size.is_some() && h.population.is_some(), "its box and population, read from the file");
}

/// spec: file.reload
#[test]
fn the_file_is_read_again_as_it_is_now_at_the_same_view() {
  let p = scratch("reload.rle", GLIDER.as_bytes());
  let mut app = app_with(p.clone());
  ch(&mut app, '=');
  let view = app.view;
  std::fs::write(&p, b"x = 3, y = 1, rule = B3/S23\n3o!\n").expect("changed on the disk");
  app.apply(Command::Key(ghl_ui::keys::Press::new(ghl_ui::keys::Key::Char('r'), ghl_ui::keys::Mods::CTRL)));
  opened(&mut app);
  assert_eq!(app.view, view, "at the same view");
  assert_eq!(app.session.with(|u| u.population()), 3, "the file as it now is");
  assert_eq!(generation(&mut app), 0);
}

/// spec: file.soup
#[test]
fn a_soup_of_the_side_asked_with_a_seed_that_gives_it_again() {
  let mut app = app();
  app.apply(Command::value("file.soup", "256 B3/S23 7"));
  let b = app.session.with(|u| u.bounding_box()).expect("cells");
  assert!(b.w <= 256 && b.h <= 256 && b.w > 200);
  assert!(app.doc.name.contains("seed 7"), "the seed is shown: {}", app.doc.name);
  let p1 = app.session.with(|u| u.population());
  app.apply(Command::value("file.soup", "256 B3/S23 7"));
  assert_eq!(app.session.with(|u| u.population()), p1, "the same seed, the same soup");
}
