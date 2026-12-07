//! Put the gates of netlist files in an order that needs few registers, and prove each result
//! the same function as its file.
//!
//! usage: netlist-schedule [--registers N] [--effort N] [--seed N] [--bdd-nodes N] [--out DIR] FILE...
//!
//! For every file one tab-separated line: the file, its gates and depth, then the peak of live
//! values, the spills and the reloads before and after (for N registers, 16 by default: AVX2),
//! and how the two were found equal. With `--out` the reordered netlist goes to DIR under the
//! file's name, its comment lines kept and one added.

use ruletable2netlist::schedule::{pressure, same_function, schedule, Same};
use ruletable2netlist::Netlist;
use std::path::{Path, PathBuf};

fn main() {
  let args: Vec<String> = std::env::args().skip(1).collect();
  if let Err(e) = run(&args) {
    eprintln!("error: {e}");
    std::process::exit(1);
  }
}

fn run(args: &[String]) -> Result<(), String> {
  let mut registers = 16usize;
  let mut effort = 400usize;
  let mut seed = 1u64;
  let mut bdd_nodes = 1usize << 24;
  let mut out: Option<PathBuf> = None;
  let mut files: Vec<PathBuf> = Vec::new();
  let mut it = args.iter();
  while let Some(a) = it.next() {
    let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
    match a.as_str() {
      "--registers" => registers = value(a)?.parse().map_err(|_| "bad --registers")?,
      "--effort" => effort = value(a)?.parse().map_err(|_| "bad --effort")?,
      "--seed" => seed = value(a)?.parse().map_err(|_| "bad --seed")?,
      "--bdd-nodes" => bdd_nodes = value(a)?.parse().map_err(|_| "bad --bdd-nodes")?,
      "--out" => out = Some(PathBuf::from(value(a)?)),
      s if s.starts_with("--") => return Err(format!("unknown option {s}")),
      _ => files.push(PathBuf::from(a)),
    }
  }
  if files.is_empty() {
    return Err("usage: netlist-schedule [--registers N] [--effort N] [--seed N] [--bdd-nodes N] [--out DIR] FILE...".to_string());
  }
  if let Some(dir) = &out {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
  }
  println!("file\tgates\tdepth\tpeak\tspills\treloads\tpeak_after\tspills_after\treloads_after\tproof");
  for f in &files {
    let text = std::fs::read_to_string(f).map_err(|e| format!("{}: {e}", f.display()))?;
    let nl = Netlist::parse(&text).map_err(|e| format!("{}: {e}", f.display()))?;
    let new = schedule(&nl, registers, effort, seed);
    let same = same_function(&nl, &new, bdd_nodes).map_err(|e| format!("{}: {e}", f.display()))?;
    let (b, a) = (pressure(&nl, registers), pressure(&new, registers));
    let proof = match same {
      Same::Diagrams => "decision diagrams",
      Same::Gates => "same gates",
    };
    let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    println!("{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{proof}", nl.gates.len(), nl.depth(), b.peak, b.spills, b.reloads, a.peak, a.spills, a.reloads);
    if let Some(dir) = &out {
      let mut s: String = text.lines().filter(|l| l.trim_start().starts_with('#')).map(|l| format!("{l}\n")).collect();
      s += &format!(
        "# Gates reordered for {registers} registers by netlist-schedule: peak of live values {} -> {}, spills {} -> {}, reloads {} -> {}; {}.\n",
        b.peak,
        a.peak,
        b.spills,
        a.spills,
        b.reloads,
        a.reloads,
        match same {
          Same::Diagrams => "the same function as before, proven by decision diagrams",
          Same::Gates => "the same gates as before in another order",
        }
      );
      s += &new.to_netlist();
      let path = Path::new(dir).join(&name);
      std::fs::write(&path, s).map_err(|e| format!("{}: {e}", path.display()))?;
    }
  }
  Ok(())
}
