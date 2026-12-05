//! Embeds the icons the specification defines (`data/icons/*.svg`, exported from ui/spec.html)
//! as a table of names and SVG text, so that the program carries them and a test can hold the
//! two sets equal.

use std::{env, fs, path::Path};

fn main() {
  let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data").join("icons");
  println!("cargo:rerun-if-changed={}", dir.display());
  let mut names: Vec<String> = fs::read_dir(&dir)
    .expect("data/icons, exported from ui/spec.html")
    .filter_map(|e| e.ok())
    .filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".svg")).map(str::to_string))
    .collect();
  names.sort();
  let mut out = String::from("/// The icons: (name, SVG), sorted by name.\npub const ICONS: &[(&str, &str)] = &[\n");
  for n in &names {
    out += &format!("  ({n:?}, include_str!(r\"{}\")),\n", dir.join(format!("{n}.svg")).display());
  }
  out += "];\n";
  let dest = Path::new(&env::var("OUT_DIR").expect("cargo sets OUT_DIR")).join("icons.rs");
  fs::write(dest, out).expect("the icons' table");
}
