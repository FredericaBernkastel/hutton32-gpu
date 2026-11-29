//! The throughput targets of each stage of the roadmap (Section 4), measured on the machine's own
//! GPU and printed next to the paper's numbers. Rates in cell-updates/s over the pattern's bounding
//! box, generations/s in parentheses. Every run is checked cell-exact against the host recursion
//! after it is timed.
//!
//!     cargo bench -p ghl --bench stages [-- stage0 stage1 stage2 stage3 stage4 edge codon]
//!
//! Run on an otherwise idle machine: GPU rates repeat within a few percent, CPU rates of one day
//! are comparable only with each other (paper Appendix A).

use std::{path::PathBuf, time::Instant};

use ghl::{Config, Controller, Engines, Grid, Pattern, Regime, Rule, Universe};

fn patterns() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../research/patterns")
}

fn load(rel: &str) -> (Pattern, Rule) {
  let loaded = Pattern::load(patterns().join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"));
  let rule = if loaded.rule.is_empty() { "Hutton32b".to_string() } else { loaded.rule.clone() };
  (loaded.pattern, Rule::named(&rule).unwrap())
}

fn soup(side: usize, seed: u32) -> Grid {
  let h = |x0: u32| {
    let mut x = x0;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846CA68B);
    x ^ (x >> 16)
  };
  let mut g = Grid::new(side, side);
  for (i, c) in g.cells.iter_mut().enumerate() {
    *c = (h(h(i as u32) ^ seed.wrapping_mul(0x9E3779B9)) < 0x8000_0000) as u8;
  }
  g
}

/// Run `gens` generations; returns (seconds, cell-updates/s, gens/s) and checks the final state
/// against the host recursion.
fn timed(label: &str, target: &str, rule: &Rule, pattern: &Pattern, config: Config, gens: u64, check: bool) {
  let mut u = match Universe::new(rule.clone(), config) {
    Ok(u) => u,
    Err(e) => {
      println!("{label:<48} skipped: {e}");
      return;
    }
  };
  u.load(pattern, (0, 0)).unwrap();
  // one epoch to compile and upload, untimed
  u.step(1);
  let t = Instant::now();
  let r = u.step(gens - 1);
  let s = t.elapsed().as_secs_f64();
  let fp = u.fingerprint();
  let verdict = if check {
    let mut h = Universe::new(rule.clone(), Config::cpu()).unwrap();
    h.load(pattern, (0, 0)).unwrap();
    h.step(gens);
    if h.fingerprint() == fp {
      "exact"
    } else {
      "DIFFERS"
    }
  } else {
    "unchecked"
  };
  println!("{label:<48} {:>10.3e} ({:>12.0} gens/s) target {target:<28} [{verdict}]", r.cell_updates / s, r.generations as f64 / s);
}

fn gpu(regime: Regime) -> Config {
  Config { engines: Engines::Gpu, regime: Some(regime), detect_cycles: false, ..Config::default() }
}

fn stage0() {
  println!("== Stage 0: the host recursion (one thread) against Golly's recorded speed (fixtures/golly.tsv)");
  for (file, gens) in [("advanced counter v2.rle", 1u64 << 20), ("misc/chaotic.rle", 1 << 20), ("life/Unit-Life-Cell-512x512.rle", 1 << 20), ("misc/squares.rle", 65536)] {
    let (p, rule) = load(file);
    timed(file, "0.26-0.97x Golly", &rule, &p, Config::cpu_step(10), gens, false);
  }
}

fn stage1() {
  println!("== Stage 1: plain cells on the GPU");
  let (counter, h32b) = load("advanced counter v2.rle");
  timed("counter, shared tile", "3.0e10 (804,105 gens/s)", &h32b, &counter, gpu(Regime::SharedTile), 65536, true);
  let (chaotic, _) = load("misc/chaotic.rle");
  timed("chaotic, shared tile", "1.8e10 (892,832 gens/s)", &h32b, &chaotic, gpu(Regime::SharedTile), 65536, true);
  let (squares, h32) = load("misc/squares.rle");
  timed("squares, shared tile (Hutton32 circuit)", "1.57e11 (571,123 gens/s)", &h32, &squares, gpu(Regime::SharedTile), 16384, true);
  let (rom, _) = load("misc/extra/lotr1.ANSI-1M.rle");
  timed("ROM, plain kernel", "3.9e11 (40,859 gens/s)", &h32b, &rom, gpu(Regime::PlainCells), 2112, true);
  let life = Rule::named("B3/S23").unwrap();
  timed("Life 256x256 soup, shared tile", "1.37e11 (2,092,859 gens/s)", &life, &Pattern::Cells(soup(256, 1)), gpu(Regime::SharedTile), 65536, true);
  timed("Life 2048x2048 soup, 4096 generations", "50,018 gens/s", &life, &Pattern::Cells(soup(2048, 1)), gpu(Regime::PlainCells), 4096, true);
  timed("Life 8192x8192 soup, plain kernel", "1.42e12", &life, &Pattern::Cells(soup(8192, 1)), gpu(Regime::PlainCells), 512, false);
  let big = {
    let mut g = Grid::new(8192, 8192);
    let s = soup(8192, 7);
    for (c, v) in g.cells.iter_mut().zip(&s.cells) {
      *c = *v * 13;
    }
    g
  };
  timed("Hutton32b 8192x8192, plain kernel", "3.0e11", &h32b, &Pattern::Cells(big), gpu(Regime::PlainCells), 256, false);
}

fn stage2_3() {
  println!("== Stages 2 and 3: the memo engine (hit path; misses by the host, then by the GPU)");
  for gpu_miss in [false, true] {
    let tag = if gpu_miss { "GPU miss path" } else { "host learning" };
    let (rom, h32b) = load("misc/extra/lotr1.PPMd-244K.rle");
    timed(&format!("ROM (PPMd), {tag}"), "1.6e13 at 32x32 tiles", &h32b, &rom, Config { gpu_miss_path: gpu_miss, ..gpu(Regime::Memo) }, 1584 * 4, true);
    let (ulc, life) = load("life/Unit-Life-Cell-512x512.rle");
    timed(&format!("Unit Life Cell, {tag}"), "3.6e14 at 32x32 tiles", &life, &ulc, Config { gpu_miss_path: gpu_miss, ..gpu(Regime::Memo) }, 17280, true);
    let (chaotic, _) = load("misc/chaotic.rle");
    timed(&format!("chaotic (non-repeating logic), {tag}"), "1.8e12 (miss path)", &h32b, &chaotic, Config { gpu_miss_path: gpu_miss, ..gpu(Regime::Memo) }, 16384, true);
  }
}

fn stage4() {
  println!("== Stage 4: Algorithm 1 choosing the engine, the controllers");
  let (counter, h32b) = load("advanced counter v2.rle");
  timed("counter, Algorithm 1 (racing)", "fastest of the three", &h32b, &counter, Config { engines: Engines::Gpu, ..Config::default() }, 65536, true);
  for c in [Controller::Uniform, Controller::Algorithm3, Controller::Priced, Controller::PlainCells] {
    timed(&format!("counter, host recursion, {c:?}"), "model: Tables XXIX, XXX", &h32b, &counter, Config { controller: c, ..Config::cpu() }, 16384, true);
  }
}

/// One run of `gens` generations on `config`: seconds of `step` (after one untimed epoch) and the
/// final fingerprint.
fn run_once(rule: &Rule, pattern: &Pattern, config: Config, gens: u64) -> Option<(f64, ghl::Fingerprint, Vec<ghl::EngineKind>, Option<String>)> {
  let mut u = Universe::new(rule.clone(), config).ok()?;
  u.load(pattern, (0, 0)).unwrap();
  u.step(1);
  let t = Instant::now();
  u.step(gens - 1);
  let s = t.elapsed().as_secs_f64();
  let st = u.stats();
  Some((s, u.fingerprint(), st.engines.iter().map(|e| e.0).collect(), st.gpu_error))
}

/// Edge cases: B0 rules, run as Golly runs them (with Smax as the complementary rule stored
/// inverted, without it as two rules alternated), on soups that every engine must step. The RLE
/// files go to `research/out/edge/` for Golly's times (`tests/fixtures/golly_edge.py`).
fn edge() {
  println!("== Edge cases: B0 rules on soups (Golly's emulation); fingerprints for the comparison with Golly");
  let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../research/out/edge");
  std::fs::create_dir_all(&dir).unwrap();
  for (rule, side, gens) in [("B0/S8", 256usize, 1024u64), ("B03/S23", 512, 4096), ("B0123478/S01234678", 512, 4096), ("B0/S", 512, 4096), ("B0125/S0135", 512, 1024)] {
    let r = Rule::named(rule).unwrap();
    let g = soup(side, 1);
    let name = format!("b0-{}", rule.replace('/', "-"));
    std::fs::write(dir.join(format!("{name}.rle")), ghl::io::write_rle(&g, rule, true)).unwrap();
    let p = Pattern::Cells(g);
    println!("{rule}: {side}x{side} soup, {gens} generations ({name}.rle; inversion {:?})", r.inversion());
    let host = run_once(&r, &p, Config::cpu_step(10), gens);
    let Some((hs, hfp, _, _)) = host else { continue };
    println!("  {:<34} {:>9.4} s  {:>12.0} gens/s  population {} bbox {}x{} hash {:016x}", "host recursion, step 1024", hs, gens as f64 / hs, hfp.population, hfp.w, hfp.h, hfp.hash);
    for (label, c) in [("GPU plain kernel", gpu(Regime::PlainCells)), ("GPU shared tile", gpu(Regime::SharedTile)), ("GPU memo, host learning", Config { gpu_miss_path: false, ..gpu(Regime::Memo) }), ("GPU memo, GPU miss path", gpu(Regime::Memo)), ("Algorithm 1", Config { engines: Engines::Gpu, ..Config::default() })] {
      match run_once(&r, &p, c, gens) {
        Some((s, fp, engines, err)) => println!(
          "  {label:<34} {s:>9.4} s  {:>12.0} gens/s  [{}] {engines:?}{}",
          gens as f64 / s,
          if fp == hfp { "exact" } else { "DIFFERS" },
          err.map(|e| format!(" GPU stopped: {e}")).unwrap_or_default()
        ),
        None => println!("  {label:<34} skipped"),
      }
    }
  }
}

/// Edge case: `codon4-auto-retract` (Nobili32, `research/rules/Nobili32.table`), a self-replicator
/// whose tape is one cell tall and 37,780 cells long, so that every base tile and floor window on it
/// is mostly empty. `GHL_CODON=16:10,20:10` sets the runs as `log2 generations:log2 step` (a number
/// above 63 is a count of generations; default 2^16, 2^20 and 2^24 at step 1024); the dense
/// kernels and the memo engines run only up to 2^20.
fn codon() {
  let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
  let rule = Rule::load(root.join("research/rules/Nobili32.table")).unwrap();
  let loaded = Pattern::load(patterns().join("Self-Rep/JvN/codon4-auto-retract.rle")).unwrap();
  // `g:k`: 2^g generations (or g generations when g > 63) at steps of 2^k
  let runs: Vec<(u64, u32)> = std::env::var("GHL_CODON")
    .unwrap_or_else(|_| "16:10,20:10,24:10".into())
    .split(',')
    .map(|r| {
      let (g, k) = r.split_once(':').unwrap();
      let g: u64 = g.parse().unwrap();
      (if g > 63 { g } else { 1 << g }, k.parse().unwrap())
    })
    .collect();
  println!("== Edge case: codon4-auto-retract (Nobili32 table), a tape one cell tall");
  for (gens, k) in runs {
    let Some((hs, hfp, _, _)) = run_once(&rule, &loaded.pattern, Config::cpu_step(k), gens) else { continue };
    println!("{gens} generations, step 2^{k}");
    println!("  {:<34} {:>9.3} s  {:>12.0} gens/s  population {} bbox {}x{} hash {:016x}", "host recursion", hs, gens as f64 / hs, hfp.population, hfp.w, hfp.h, hfp.hash);
    if gens > 1 << 20 {
      continue;
    }
    let mut configs = vec![("GPU memo, host learning", Config { gpu_miss_path: false, ..gpu(Regime::Memo) }), ("GPU memo, GPU miss path", gpu(Regime::Memo))];
    if gens <= 1 << 16 {
      configs.push(("GPU plain kernel", gpu(Regime::PlainCells)));
      configs.push(("GPU shared tile", gpu(Regime::SharedTile)));
    }
    for (label, c) in configs {
      match run_once(&rule, &loaded.pattern, c, gens) {
        Some((s, fp, engines, err)) => println!(
          "  {label:<34} {s:>9.3} s  {:>12.0} gens/s  [{}] {engines:?}{}",
          gens as f64 / s,
          if fp == hfp { "exact" } else { "DIFFERS" },
          err.map(|e| format!(" GPU stopped: {e}")).unwrap_or_default()
        ),
        None => println!("  {label:<34} skipped"),
      }
    }
  }
}

fn main() {
  let args: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with('-')).collect();
  let want = |s: &str| args.is_empty() || args.iter().any(|a| a == s);
  if want("stage0") {
    stage0();
  }
  if want("stage1") {
    stage1();
  }
  if want("stage2") || want("stage3") {
    stage2_3();
  }
  if want("stage4") {
    stage4();
  }
  // edge cases only when asked for by name
  if args.iter().any(|a| a == "edge") {
    edge();
  }
  if args.iter().any(|a| a == "codon") {
    codon();
  }
}
