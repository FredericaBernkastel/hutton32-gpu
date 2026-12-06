//! Palette and keys (ui/spec.html, Palette and keys): every command by name, groups of keys,
//! values, the keys panel, tips, hint letters, repeat, and a run with the pointer switched off.

mod common;

use common::{e2e::*, *};
use egui_kittest::kittest::Queryable;
use ghl_ui::{
  app::{Command, Focus, Message, Refusal, ACTIONS},
  keys::{Group, Key, Mods, Press},
};

/// spec: keys.palette
#[test]
fn every_action_is_found_by_a_few_letters_and_runs_on_enter() {
  let mut app = app();
  // every row of the key table is found by the first letters of its words
  for r in app.keymap.rows.clone() {
    app.apply(Command::Key(Press::new(Key::Char('k'), Mods::CTRL)));
    assert!(app.palette.is_some(), "Ctrl+K opens the palette");
    let initials: String = r.label.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.chars().take(2).collect::<String>()).collect::<Vec<_>>().join(" ");
    app.palette.as_mut().unwrap().text = initials.clone();
    let rows = app.palette_rows();
    let found = rows.iter().take(8).find(|x| x.action.as_deref() == Some(&r.action));
    assert!(found.is_some(), "{} is found by \"{initials}\"", r.label);
    assert_eq!(found.unwrap().key, r.key, "with its key beside it");
    app.escape();
  }
  // and runs on Enter
  app.apply(Command::Key(Press::new(Key::Char('k'), Mods::CTRL)));
  type_text(&mut app, "step one gen");
  press(&mut app, Key::Enter);
  assert_eq!(generation(&mut app), 1);
  assert!(app.palette.is_none());
  // a command this release does not do is listed dimmed, the reason in its row
  app.apply(Command::Key(Press::new(Key::Char('k'), Mods::CTRL)));
  type_text(&mut app, "tiles and strips");
  let rows = app.palette_rows();
  assert!(rows[0].enabled.as_ref().is_err_and(|w| w.contains("phase 3")), "{:?}", rows[0]);
}

/// spec: keys.prefix
#[test]
fn a_groups_first_key_shows_its_second_keys_until_one_is_pressed() {
  let mut app = app();
  assert!(app.keys_panel().is_none(), "guard: no keys panel at the start");
  ch(&mut app, 'p');
  assert_eq!(app.group, Some(Group::Panel));
  let (title, caps) = app.keys_panel().expect("the keys panel shows the group's second keys");
  assert!(title.starts_with("Panel"));
  for (k, label) in [("S", "The panel's settings"), ("X", "Close the panel"), ("M", "Move and size the panel by keys")] {
    assert!(caps.iter().any(|c| c.key == k && c.label == label), "{k}: {label} on the keys panel");
  }
  press(&mut app, Key::Escape);
  assert!(app.keys_panel().is_none(), "Esc closes it");
  // the second key does what the panel said
  ch(&mut app, 'm');
  ch(&mut app, '2');
  assert!(app.keys_panel().is_none());
  assert!(app.settings.notes(&app.doc.path.clone().unwrap().display().to_string()).is_some_and(|n| n.kept.contains_key(&2)), "M 2 kept the view as 2");
  // and the keys panel is drawn
  let (mut h, _rs) = harness(app);
  apply(&mut h, Command::key(Key::Char('o')));
  assert!(has(&h, "B Bounding box"), "the second keys on the keyboard, each with its label");
}

/// spec: keys.args
#[test]
fn a_value_is_asked_in_the_palette_and_refused_before_it_runs() {
  let mut app = app();
  app.apply(Command::act("run.step-n"));
  assert!(app.palette.is_some(), "the palette asks for the value");
  type_text(&mut app, "1.5");
  press(&mut app, Key::Enter);
  assert!(matches!(&app.message, Some(Message::Refusal(Refusal::Value { why, .. })) if why.contains("fraction")));
  assert_eq!(generation(&mut app), 0, "refused before it runs");
  app.apply(Command::act("run.step-n"));
  type_text(&mut app, "2 ticks");
  press(&mut app, Key::Enter);
  wait(&mut app, std::time::Duration::from_secs(10), |a, f| a.long.is_none() && f.generation == 544).expect("2 ticks of 272");
  app.apply(Command::value("view.goto", "-2^61,0"));
  assert!(app.message.is_none() || !matches!(app.message, Some(Message::Refusal(_))), "the universe's edge is a cell");
  app.apply(Command::value("file.rule", "Nonesuch"));
  assert!(matches!(&app.message, Some(Message::Refusal(Refusal::UnknownRule { .. }))), "a name nothing answers to");
}

/// spec: keys.help
#[test]
fn alt_held_shows_every_key_for_where_the_focus_is() {
  let mut app = app();
  app.apply(Command::Alt(true));
  let (title, caps) = app.keys_panel().expect("the keys panel while Alt is held");
  assert!(title.contains("the viewport"));
  assert!(caps.iter().any(|c| c.key == "←" && c.label == "Pan"), "the viewport's own keys");
  assert!(caps.iter().any(|c| c.key == "Space"));
  app.apply(Command::Alt(false));
  assert!(app.keys_panel().is_none(), "and goes when Alt is let go");
  press(&mut app, Key::Tab);
  app.apply(Command::Alt(true));
  let (title, caps) = app.keys_panel().unwrap();
  assert!(title.contains("a panel"), "{title}");
  assert!(!caps.iter().any(|c| c.label == "Pan"), "the viewport's keys are not a panel's");
}

/// spec: keys.tip
#[test]
fn resting_on_a_button_shows_its_name_and_key() {
  let (mut h, rs) = harness(app());
  let play = h.get_by_role_and_label(egui::Role::Button, "Play or pause");
  play.hover();
  // the pointer at rest for 0.4 s
  for _ in 0..40 {
    h.step();
  }
  assert!(has(&h, "Play or pause  Space"), "the action's name and its key");
  snapshot(&mut h, &rs, "tip_play");
}

/// spec: keys.hints
#[test]
fn h_names_every_control_with_letters_and_typing_them_clicks() {
  let (mut h, rs) = harness(app());
  h.run_steps(3);
  apply(&mut h, Command::key(Key::Char('h')));
  assert!(h.state().app.hints.is_some());
  h.run_steps(2);
  snapshot(&mut h, &rs, "hints");
  let i = h.state().app.controls.iter().position(|c| c.label == "Play or pause").expect("the play tool is a control");
  let label = ghl_ui::app::hint_labels(h.state().app.controls.len())[i].clone();
  for c in label.chars() {
    apply(&mut h, Command::key(Key::Char(c)));
  }
  h.run_steps(3);
  assert!(h.state().app.session.status().running || h.state().app.playing, "the letters did what a click would");
}

/// spec: keys.repeat
#[test]
fn comma_does_the_last_command_again_with_its_value() {
  let mut app = app();
  app.apply(Command::value("run.step-n", "10"));
  wait(&mut app, std::time::Duration::from_secs(5), |a, f| a.long.is_none() && f.generation == 10).unwrap();
  ch(&mut app, ',');
  wait(&mut app, std::time::Duration::from_secs(5), |a, f| a.long.is_none() && f.generation == 20).expect("the step again, with its value");
  ch(&mut app, '=');
  let s = app.view.scale;
  ch(&mut app, ',');
  assert_eq!(app.view.scale, s.zoom_in(), "the last command again");
}

/// spec: keys.pointer-off
#[test]
fn every_action_runs_with_the_pointer_switched_off() {
  let mut app = app();
  app.apply(Command::act("keys.pointer"));
  assert!(app.settings.pointer_off);
  // a pointer gesture does nothing now
  let v = app.view;
  app.apply(Command::Pointer(ghl_ui::app::PointerCmd::Drag(egui::vec2(100.0, 0.0))));
  assert_eq!(app.view, v, "the pointer is switched off");
  // every action of the key table is reached by the palette, and runs or says why not
  for (action, later) in ACTIONS {
    if matches!(*action, "frame.quit" | "keys.pointer" | "full.toggle") {
      continue;
    }
    app.apply(Command::Key(Press::new(Key::Char('k'), Mods::CTRL)));
    let label = app.keymap.row(action).unwrap().label.clone();
    app.palette.as_mut().unwrap().text = label.clone();
    let rows = app.palette_rows();
    let i = rows.iter().position(|r| r.action.as_deref() == Some(action)).unwrap_or_else(|| panic!("{action} in the palette"));
    app.palette.as_mut().unwrap().selected = i;
    press(&mut app, Key::Enter);
    if later.is_some() {
      assert!(matches!(app.message, Some(Message::Refusal(Refusal::Later { .. }))), "{action} says what it waits for");
    }
    // back out of anything it opened
    for _ in 0..3 {
      app.escape();
    }
    app.focus = Focus::Universe;
  }
  // the gestures of the pointer each have a key: drag (arrows), wheel (= -), click (C), right
  // button (Ctrl+K)
  for a in ["view.pan", "view.zoom-in", "view.zoom-out", "view.cursor", "keys.palette"] {
    assert!(app.keymap.row(a).and_then(|r| r.key.clone()).is_some(), "{a} has a key");
  }
}
