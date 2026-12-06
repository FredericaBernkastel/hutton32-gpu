//! What counting the generations within a frame costs plain cells (`Universe::blend_begin`,
//! `blend_take`): a frame's stride of k generations stepped with and without the counting, and
//! the take that makes the counts, over a view of 512×512 and of 2560×1440 cells centred on the
//! pattern. Median of the rounds, ms.
//!
//!     cargo run --release -p ghl --example blendbench -- [--rounds N]

use std::{path::PathBuf, time::Instant};

use ghl::{sched::Regime, Config, Grid, Pattern, Rect, Rule, Universe};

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
  let mut rounds = 7usize;
  while let Some(a) = args.next() {
    match a.as_str() {
      "--rounds" => rounds = args.next().unwrap().parse().unwrap(),
      _ => panic!("unknown argument {a}"),
    }
  }
  let (counter, hutton) = file("presets/hutton32b_8bit_counter.rle");
  let (lotr, lotr_rule) = file("misc/extra/lotr1.ANSI-1M.rle");
  let cases = [
    ("counter", counter, hutton),
    ("ROM lotr1", lotr, lotr_rule),
    ("Life soup 2048²", Pattern::Cells(soup(2048, 2048, 2, 5)), Rule::named("B3/S23").unwrap()),
    ("Hutton32b soup 1024²", Pattern::Cells(soup(1024, 1024, 32, 7)), Rule::named("Hutton32b").unwrap()),
  ];
  let palette: Vec<[f32; 3]> = (0..256).map(|s| [(s % 7) as f32 / 6.0, (s % 5) as f32 / 4.0, (s % 3) as f32 / 2.0]).collect();
  println!("blendbench: plain cells, median of {rounds} rounds, ms");
  println!("universe | view | k | stride | stride, counted | take | cells changed a frame");
  for (name, pattern, rule) in cases {
    for (w, h) in [(512u64, 512u64), (2560, 1440)] {
      for k in [1u64, 4, 16, 64] {
        let mut u = Universe::new(rule.clone(), Config { regime: Some(Regime::PlainCells), detect_cycles: false, ..Config::cpu() }).unwrap();
        u.load(&pattern, (0, 0)).unwrap();
        u.step(2);
        let bb = u.bounding_box().unwrap();
        let rect = Rect::new(bb.x + bb.w as i64 / 2 - w as i64 / 2, bb.y + bb.h as i64 / 2 - h as i64 / 2, w, h);
        let (mut plain, mut counted, mut take, mut changed) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut long = false;
        for _ in 0..rounds {
          let t = Instant::now();
          u.step(k);
          plain.push(t.elapsed().as_secs_f64() * 1e3);
        }
        u.blend_begin(rect);
        for _ in 0..rounds {
          let t = Instant::now();
          u.step(k);
          counted.push(t.elapsed().as_secs_f64() * 1e3);
          let t = Instant::now();
          let b = u.blend_take(Some(&palette));
          take.push(t.elapsed().as_secs_f64() * 1e3);
          match b {
            Ok(b) => changed.push(b.changed.len() as f64),
            Err(ghl::blend::NoBlend::Long) => long = true,
            Err(e) => panic!("{name}: {e:?}"),
          }
        }
        let ch = if changed.is_empty() { "-".to_string() } else { format!("{:.0}", median(changed)) };
        println!("{name} | {w}x{h} | {k} | {:.3} | {:.3} | {:.3} | {ch}{}", median(plain), median(counted), median(take), if long { " (some too many changes)" } else { "" });
      }
    }
  }
}
