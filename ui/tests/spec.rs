//! What holds the specification to the code (ui/spec.html, How it is built and held): its rules
//! pass, and the keymap, the tokens and the icons the program starts with are the ones it
//! exports, both ways.

use std::{collections::BTreeSet, path::PathBuf, process::Command};

use ghl_ui::{app::ACTIONS, compose::icons, keys::Keymap};

fn spec_py() -> Option<PathBuf> {
  let p = std::env::var_os("SPEC_PY").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("C:/git/skills/ui-spec-artifact/scripts/spec.py"));
  p.exists().then_some(p)
}

fn spec() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("spec.html")
}

/// Export `what` from the specification into a folder of the test's own.
fn export(what: &str) -> Option<PathBuf> {
  let py = spec_py()?;
  let dir = std::env::temp_dir().join(format!("ghl-ui-spec-{what}-{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&dir);
  let ok = Command::new("python").arg(&py).arg("export").arg(spec()).arg(what).arg("--out").arg(&dir).env("PYTHONIOENCODING", "utf-8").status().ok()?.success();
  assert!(ok, "spec.py export {what}");
  Some(dir)
}

#[test]
fn the_specification_passes_its_own_check() {
  let Some(py) = spec_py() else {
    eprintln!("spec.py not found: set SPEC_PY");
    return;
  };
  let out = Command::new("python").arg(py).arg("check").arg(spec()).env("PYTHONIOENCODING", "utf-8").output().expect("python");
  assert!(out.status.success(), "spec.py check:\n{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
}

#[test]
fn the_keymap_is_the_key_table_both_ways() {
  let k = Keymap::default();
  if let Some(dir) = export("keys") {
    let exported = std::fs::read_to_string(dir.join("keys.json")).expect("keys.json");
    let theirs = Keymap::from_json(&exported).expect("the exported table reads");
    assert_eq!(k.rows, theirs.rows, "data/keys.json is the specification's key table: export it again");
  }
  let table: BTreeSet<&str> = k.rows.iter().map(|r| r.action.as_str()).collect();
  let ours: BTreeSet<&str> = ACTIONS.iter().map(|a| a.0).collect();
  assert!(table.difference(&ours).next().is_none(), "no row without an action: {:?}", table.difference(&ours).collect::<Vec<_>>());
  assert!(ours.difference(&table).next().is_none(), "no action without a row: {:?}", ours.difference(&table).collect::<Vec<_>>());
}

#[test]
fn the_theme_is_the_token_block() {
  if let Some(dir) = export("tokens") {
    let exported = std::fs::read_to_string(dir.join("tokens.json")).expect("tokens.json");
    let a: serde_json::Value = serde_json::from_str(&exported).expect("the exported tokens read");
    let b: serde_json::Value = serde_json::from_str(ghl_ui::compose::theme::TOKENS).expect("data/tokens.json reads");
    assert_eq!(a, b, "data/tokens.json is the specification's token block");
  }
}

#[test]
fn the_icons_are_the_specifications_and_every_actions_icon_is_one() {
  let ours: BTreeSet<&str> = icons::ICONS.iter().map(|i| i.0).collect();
  if let Some(dir) = export("icons") {
    let names: BTreeSet<String> = std::fs::read_dir(&dir).expect("the export").filter_map(|e| e.ok()?.file_name().to_str()?.strip_suffix(".svg").map(str::to_string)).collect();
    let theirs: BTreeSet<&str> = names.iter().map(|s| s.as_str()).collect();
    assert_eq!(ours, theirs, "every icon the specification defines is one the program has, and the reverse");
    for (n, svg) in icons::ICONS {
      assert_eq!(std::fs::read_to_string(dir.join(format!("{n}.svg"))).expect("the icon"), *svg, "{n} as the specification draws it");
    }
  }
  for r in &Keymap::default().rows {
    assert!(ours.contains(r.icon.as_str()), "{}'s icon {} is one the program has", r.action, r.icon);
  }
  // at every size the program draws one, its stroke is one device pixel
  for px in [16u32, 24, 32] {
    let rgba = icons::rasterize("minus", px).expect("minus");
    // the horizontal stroke, across the middle column: its coverage sums to one pixel
    let x = px / 2;
    let cover: f32 = (0..px).map(|y| rgba[((y * px + x) * 4 + 3) as usize] as f32 / 255.0).sum();
    assert!((cover - 1.0).abs() < 0.25, "a stroke of one device pixel at {px} px: {cover:.2}");
  }
}
