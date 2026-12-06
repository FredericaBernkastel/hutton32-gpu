//! Zoomed-out frames of a display's size, timed per holder of the state: `Universe::coverage`
//! (live cells per block) and `Universe::colours` (with the mean colour of each block's live cells)
//! over a view of 2560×1440 blocks at levels 1 to 10, centred on the pattern, from the quadtree and
//! the tiles of plain cells. `colours` is timed twice: frames of a state already shown (what the
//! holders keep serves: a still pattern) and with the palette changed every time (nothing kept: as
//! when every tile and node changed).
//!
//!     cargo run --release -p ghl --example blockbench -- [--rounds N] [--only NAME]

use std::{path::PathBuf, time::Instant};

use ghl::{sched::Regime, Config, Grid, Pattern, Rule, Universe};

fn soup(w: usize, h: usize, states: u32, seed: u64) -> Grid {
  let mut g = Grid::new(w, h);
  let mut s = seed | 1;
  for c in g.cells.iter_mut() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    *c = if s % 100 < 35 { 1 + (s >> 32) as u8 % (states as u8 - 1) } else { 0 };
  }
  g
}

fn file(rel: &str) -> (Pattern, Rule) {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../research/patterns").join(rel);
  let loaded = Pattern::load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
  let rule = Rule::named(if loaded.rule.is_empty() { "Hutton32b" } else { &loaded.rule }).unwrap();
  (loaded.pattern, rule)
}

fn median(mut v: Vec<f64>) -> f64 {
  v.sort_by(f64::total_cmp);
  v[v.len() / 2]
}

fn main() {
  let mut args = std::env::args().skip(1);
  let (mut rounds, mut only) = (9usize, None::<String>);
  while let Some(a) = args.next() {
    match a.as_str() {
      "--rounds" => rounds = args.next().unwrap().parse().unwrap(),
      "--only" => only = args.next(),
      _ => panic!("unknown argument {a}"),
    }
  }
  let (w, h) = (2560usize, 1440usize);
  let h32b = Rule::named("Hutton32b").unwrap();
  let (counter, counter_rule) = file("presets/hutton32b_8bit_counter.rle");
  let (lotr, lotr_rule) = file("misc/extra/lotr1.ANSI-1M.rle");
  let soup32 = Pattern::Cells(soup(2048, 2048, 32, 0x5EED));
  let plain = Config { regime: Some(Regime::PlainCells), detect_cycles: false, ..Config::cpu() };
  let recursion = Config { regime: Some(Regime::HostRecursion), ..Config::cpu() };
  let cases: Vec<(&str, Pattern, Rule, Config, u64)> = vec![
    ("counter, recursion", counter, counter_rule, recursion.clone(), 1 << 12),
    ("ROM lotr1, recursion", lotr.clone(), lotr_rule.clone(), recursion.clone(), 64),
    ("ROM lotr1, plain cells", lotr, lotr_rule, plain.clone(), 4),
    ("Hutton32b soup 2048², recursion", soup32.clone(), h32b.clone(), recursion, 16),
    ("Hutton32b soup 2048², plain cells", soup32, h32b, plain, 16),
  ];
  // linear light, one colour a state
  let palette = |k: usize| -> Vec<[f32; 3]> { (0..256).map(|s| [((s + k) % 7) as f32 / 6.0, (s % 5) as f32 / 4.0, (s % 3) as f32 / 2.0]).collect() };
  println!("blockbench: 2560x1440 blocks, median of {rounds} rounds, ms");
  println!("universe | holder | level | coverage | colours, kept | colours, nothing kept");
  for (name, pattern, rule, config, gens) in cases {
    if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
      continue;
    }
    let mut u = Universe::new(rule, config).unwrap();
    u.load(&pattern, (0, 0)).unwrap();
    u.step(gens);
    let bb = u.bounding_box().unwrap_or(ghl::Rect::new(0, 0, 1, 1));
    let (cx, cy) = (bb.x + bb.w as i64 / 2, bb.y + bb.h as i64 / 2);
    let mut counts = vec![0u32; w * h];
    let mut colours = vec![0u32; w * h];
    for level in 1..=10u32 {
      let (bx0, by0) = ((cx >> level) - w as i64 / 2, (cy >> level) - h as i64 / 2);
      let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
      let still = palette(0);
      for _ in 0..rounds {
        let t = Instant::now();
        u.coverage(bx0, by0, level, w, h, &mut counts);
        a.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        u.colours(bx0, by0, level, w, h, &still, &mut counts, &mut colours);
        b.push(t.elapsed().as_secs_f64() * 1e3);
      }
      // (the holders keep one palette's colours: a new palette each time is nothing kept)
      for r in 0..rounds {
        let other = palette(r + 1);
        let t = Instant::now();
        u.colours(bx0, by0, level, w, h, &other, &mut counts, &mut colours);
        c.push(t.elapsed().as_secs_f64() * 1e3);
      }
      println!("{name} | {:?} | {level} | {:.3} | {:.3} | {:.3}", u.holder(), median(a), median(b), median(c));
    }
  }
}
