//! Every `*.netlist` in `$DEPTHBENCH_NETS` as straight-line Rust: `eval_N<W: Word>(x, y)` computes
//! the outputs `y` from the inputs `x`, one `let` per gate in the netlist's order, and `thr_N_u64`,
//! `thr_N_Avx` run it over a buffer of inputs.
//!
//! `DEPTHBENCH_MODE`:
//!   * `ghl` (default): as GHL builds its circuits. No crate-wide target feature: `thr_N_Avx` is an
//!     `#[target_feature(enable = "avx2")]` entry point that calls the generic `eval_N::<Avx>`,
//!     which is `#[inline(always)]` and is inlined into it with the `Avx` operators.
//!   * `crate`: `thr_N_Avx` is a plain function; the crate must be built with AVX2 enabled
//!     (`-C target-cpu=native` or `-C target-feature=+avx2`), as research/bitslice/depthbench is.
//!
//! `DEPTHBENCH_PIN`, for every gate but a NOT (which the compiler folds into `vpandn` otherwise):
//!   * `0` (default): none;
//!   * `trait`: the generic code calls `Word::pin` on the gate's value; `Avx::pin` calls an
//!     `#[target_feature(enable = "avx")]` helper holding `asm!("", inout(ymm_reg) v)`;
//!   * `entry`: the AVX2 entry point holds the network's code itself (not the generic function),
//!     with the `asm!` written in it after each gate; the u64 entry point stays generic, unpinned.
//!
//! `DEPTHBENCH_SPLIT=K`: a branch that is never taken after every K gates (generic code only).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;

fn main() {
  let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
  let dir = std::env::var("DEPTHBENCH_NETS").map(PathBuf::from).unwrap_or_else(|_| manifest.join("../../out/schedule/nets"));
  for v in ["DEPTHBENCH_NETS", "DEPTHBENCH_SPLIT", "DEPTHBENCH_PIN", "DEPTHBENCH_MODE"] {
    println!("cargo:rerun-if-env-changed={v}");
  }
  println!("cargo:rerun-if-changed={}", dir.display());
  let mode = std::env::var("DEPTHBENCH_MODE").unwrap_or_else(|_| "ghl".into());
  let pin = std::env::var("DEPTHBENCH_PIN").unwrap_or_else(|_| "0".into());
  let pin = if pin == "1" { "trait".to_string() } else { pin };
  assert!(["ghl", "crate"].contains(&mode.as_str()), "DEPTHBENCH_MODE: ghl or crate");
  assert!(["0", "trait", "entry"].contains(&pin.as_str()), "DEPTHBENCH_PIN: 0, trait or entry");
  let split: usize = std::env::var("DEPTHBENCH_SPLIT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
  let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())).filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "netlist")).collect();
  files.sort();
  let mut code = format!("// mode {mode}, pins {pin}, split {split}\n");
  let mut table = String::from("pub const NETS: &[Net] = &[\n");
  let entry_attr = if mode == "ghl" { "#[target_feature(enable = \"avx2\")]\n#[inline(never)]\npub unsafe fn" } else { "#[inline(never)]\npub unsafe fn" };
  for (i, f) in files.iter().enumerate() {
    println!("cargo:rerun-if-changed={}", f.display());
    let text = std::fs::read_to_string(f).unwrap();
    let mut inputs: Vec<String> = Vec::new();
    let mut gates: Vec<(String, String, String, Option<String>)> = Vec::new();
    let mut outputs: Vec<String> = Vec::new();
    for line in text.lines() {
      let line = line.split('#').next().unwrap().trim();
      let tok: Vec<&str> = line.split_whitespace().collect();
      match tok.first() {
        None => {}
        Some(&"INPUT") => inputs = tok[1..].iter().map(|s| s.to_string()).collect(),
        Some(&"OUTPUT") => outputs.push(tok[2].to_string()),
        Some(_) => gates.push((tok[0].to_string(), tok[2].to_string(), tok[3].to_string(), tok.get(4).map(|s| s.to_string()))),
      }
    }
    let idx: HashMap<&str, usize> = inputs.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
    let sig = |s: &str, w: &str| -> String {
      match s {
        "0" => format!("{w}::zero()"),
        "1" => format!("{w}::ones()"),
        _ => match idx.get(s) {
          Some(i) => format!("x[{i}]"),
          None => format!("v_{s}"),
        },
      }
    };
    let mut d: HashMap<String, usize> = HashMap::new();
    for (name, _, a, b) in &gates {
      let da = d.get(a).copied().unwrap_or(0);
      let db = b.as_ref().map_or(0, |b| d.get(b).copied().unwrap_or(0));
      d.insert(name.clone(), da.max(db) + 1);
    }
    let depth = outputs.iter().map(|o| d.get(o).copied().unwrap_or(0)).max().unwrap_or(0);
    // the gates as Rust statements, for the word type `w`; `pin(value)` gives a gate's statement
    let body = |w: &str, pin_stmt: &dyn Fn(&str, &str) -> String, with_split: bool| -> String {
      let mut s = String::new();
      for (k, (name, op, a, b)) in gates.iter().enumerate() {
        if with_split && split > 0 && k > 0 && k % split == 0 {
          writeln!(s, "  if crate::split_flag() {{ crate::split_stop() }}").unwrap();
        }
        let e = match (op.as_str(), b) {
          ("NOT", _) => format!("{}.not()", sig(a, w)),
          ("AND", Some(b)) => format!("{}.and({})", sig(a, w), sig(b, w)),
          ("OR", Some(b)) => format!("{}.or({})", sig(a, w), sig(b, w)),
          ("XOR", Some(b)) => format!("{}.xor({})", sig(a, w), sig(b, w)),
          _ => panic!("{}: bad gate {name}", f.display()),
        };
        if op == "NOT" {
          writeln!(s, "  let v_{name} = {e};").unwrap();
        } else {
          s += &pin_stmt(name, &e);
        }
      }
      for (k, o) in outputs.iter().enumerate() {
        writeln!(s, "  y[{k}] = {};", sig(o, w)).unwrap();
      }
      s
    };
    let plain = |name: &str, e: &str| format!("  let v_{name} = {e};\n");
    let by_trait = |name: &str, e: &str| format!("  let v_{name} = ({e}).pin();\n");
    let generic = body("W", if pin == "trait" { &by_trait } else { &plain }, true);
    writeln!(code, "#[inline(always)]\n#[allow(non_snake_case, unused_variables)]\npub fn eval_{i}<W: Word>(x: &[W], y: &mut [W]) {{\n{generic}}}\n").unwrap();
    let (ni, no) = (inputs.len(), outputs.len());
    writeln!(code, "#[inline(never)]\npub fn thr_{i}_u64(inp: &[u64], out: &mut [u64], reps: usize) {{\n  for _ in 0..reps {{\n    for (x, y) in inp.chunks_exact({ni}).zip(out.chunks_exact_mut({no})) {{\n      eval_{i}::<u64>(x, y);\n    }}\n  }}\n}}\n").unwrap();
    if pin == "entry" {
      let in_entry = |name: &str, e: &str| {
        format!("  let mut p_{name} = ({e}).0;\n  std::arch::asm!(\"/* {{0}} */\", inout(ymm_reg) p_{name}, options(nomem, nostack, preserves_flags));\n  let v_{name} = Avx(p_{name});\n")
      };
      let avx = body("Avx", &in_entry, false);
      writeln!(code, "{entry_attr} thr_{i}_Avx(inp: &[Avx], out: &mut [Avx], reps: usize) {{\n  for _ in 0..reps {{\n    for (x, y) in inp.chunks_exact({ni}).zip(out.chunks_exact_mut({no})) {{\n      #[allow(non_snake_case, unused_variables)]\n      {{\n{avx}      }}\n    }}\n  }}\n}}\n").unwrap();
    } else {
      writeln!(code, "{entry_attr} thr_{i}_Avx(inp: &[Avx], out: &mut [Avx], reps: usize) {{\n  for _ in 0..reps {{\n    for (x, y) in inp.chunks_exact({ni}).zip(out.chunks_exact_mut({no})) {{\n      eval_{i}::<Avx>(x, y);\n    }}\n  }}\n}}\n").unwrap();
    }
    let name = f.file_stem().unwrap().to_string_lossy();
    writeln!(table, "  Net {{ name: {name:?}, inputs: {ni}, outputs: {no}, gates: {}, depth: {depth}, thr64: thr_{i}_u64, thr256: thr_{i}_Avx }},", gates.len()).unwrap();
  }
  table.push_str("];\n");
  std::fs::write(PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("nets.rs"), code + &table).unwrap();
}
