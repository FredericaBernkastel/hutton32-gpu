//! Every `*.netlist` in `$DEPTHBENCH_NETS` (default `../../out/depth/nets`) as straight-line Rust,
//! generic over the word type: `eval_N(x, y)` computes the outputs `y` from the inputs `x`, one
//! `let` per gate in the netlist's order.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;

fn main() {
  let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
  let dir = std::env::var("DEPTHBENCH_NETS").map(PathBuf::from).unwrap_or_else(|_| manifest.join("../../out/depth/nets"));
  println!("cargo:rerun-if-env-changed=DEPTHBENCH_NETS");
  println!("cargo:rerun-if-changed={}", dir.display());
  let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())).filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "netlist")).collect();
  files.sort();
  let mut code = String::new();
  let mut table = String::from("pub const NETS: &[Net] = &[\n");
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
    let sig = |s: &str| -> String {
      match s {
        "0" => "W::zero()".into(),
        "1" => "W::ones()".into(),
        _ => match idx.get(s) {
          Some(i) => format!("x[{i}]"),
          None => format!("v_{s}"),
        },
      }
    };
    // depth, counting every gate
    let mut d: HashMap<String, usize> = HashMap::new();
    for (name, _, a, b) in &gates {
      let da = d.get(a).copied().unwrap_or(0);
      let db = b.as_ref().map_or(0, |b| d.get(b).copied().unwrap_or(0));
      d.insert(name.clone(), da.max(db) + 1);
    }
    let depth = outputs.iter().map(|o| d.get(o).copied().unwrap_or(0)).max().unwrap_or(0);
    writeln!(code, "#[inline(always)]\n#[allow(non_snake_case, unused_variables)]\npub fn eval_{i}<W: Word>(x: &[W], y: &mut [W]) {{").unwrap();
    for (name, op, a, b) in &gates {
      let e = match (op.as_str(), b) {
        ("NOT", _) => format!("{}.not()", sig(a)),
        ("AND", Some(b)) => format!("{}.and({})", sig(a), sig(b)),
        ("OR", Some(b)) => format!("{}.or({})", sig(a), sig(b)),
        ("XOR", Some(b)) => format!("{}.xor({})", sig(a), sig(b)),
        _ => panic!("{}: bad gate {name}", f.display()),
      };
      writeln!(code, "  let v_{name} = {e};").unwrap();
    }
    for (k, o) in outputs.iter().enumerate() {
      writeln!(code, "  y[{k}] = {};", sig(o)).unwrap();
    }
    writeln!(code, "}}\n").unwrap();
    for w in ["u64", "Avx"] {
      writeln!(
        code,
        "#[inline(never)]\npub fn thr_{i}_{w}(inp: &[{w}], out: &mut [{w}], reps: usize) {{\n  for _ in 0..reps {{\n    for (x, y) in inp.chunks_exact({ni}).zip(out.chunks_exact_mut({no})) {{\n      eval_{i}::<{w}>(x, y);\n    }}\n  }}\n}}\n#[inline(never)]\npub fn lat_{i}_{w}(x0: &[{w}], iters: usize) -> {w} {{\n  let mut x: [{w}; {ni}] = std::array::from_fn(|j| x0[j]);\n  let mut y = [{w}::zero(); {no}];\n  for _ in 0..iters {{\n    eval_{i}::<{w}>(&x, &mut y);\n    for j in 0..{ni} {{\n      x[j] = x[j].xor(y[j % {no}]);\n    }}\n  }}\n  y[0]\n}}\n",
        ni = inputs.len(),
        no = outputs.len()
      )
      .unwrap();
    }
    let name = f.file_stem().unwrap().to_string_lossy();
    writeln!(table, "  Net {{ name: {name:?}, inputs: {}, outputs: {}, gates: {}, depth: {depth}, thr64: thr_{i}_u64, thr256: thr_{i}_Avx, lat64: lat_{i}_u64, lat256: lat_{i}_Avx }},", inputs.len(), outputs.len(), gates.len()).unwrap();
  }
  table.push_str("];\n");
  std::fs::write(PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("nets.rs"), code + &table).unwrap();
}
