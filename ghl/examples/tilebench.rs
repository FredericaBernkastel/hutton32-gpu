//! The sparse tile engine alone on an RLE pattern: nanoseconds per generation, tiles and strips
//! stepped per generation.
//!
//!     cargo run --release -p ghl --example tilebench -- <pattern.rle> <generations> [rule] [x y]
//!
//! `x y` places the pattern's corner in its tile (default 20 20).

use std::time::Instant;

use ghl::{cpu::tiles::Tiles, io, Rule};

fn main() {
  let args: Vec<String> = std::env::args().skip(1).collect();
  if args.len() < 2 {
    eprintln!("usage: tilebench <pattern.rle> <generations> [rule] [x y]");
    std::process::exit(2);
  }
  let gens: u64 = args[1].parse().expect("generations");
  let text = std::fs::read_to_string(&args[0]).expect("a pattern");
  let grid_rule = io::read_rle(&text).expect("an RLE pattern");
  let (grid, rule_name) = grid_rule;
  let rule_name = args.get(2).cloned().unwrap_or(rule_name);
  let rule = Rule::named(&rule_name).expect("a rule GHL names");
  let x0: usize = args.get(3).map_or(20, |v| v.parse().expect("x"));
  let y0: usize = args.get(4).map_or(20, |v| v.parse().expect("y"));
  let planes = rule.planes() as usize;
  let mut best = f64::INFINITY;
  let mut report = String::new();
  for _ in 0..5 {
    let mut t = Tiles::new(&rule).expect("a tile engine for the rule");
    let (w, h) = (grid.w, grid.h);
    for y in 0..h {
      for x in 0..w {
        let v = grid.get(x, y);
        if v == 0 {
          continue;
        }
        let (cx, cy) = (x + x0, y + y0);
        let tile = t.tile_at((cx >> 6) as i32, (cy >> 6) as i32);
        for k in 0..planes {
          if v >> k & 1 == 1 {
            t.plane_mut(tile, k)[cy & 63] |= 1u64 << (cx & 63);
          }
        }
      }
    }
    t.prepare();
    let c = Instant::now();
    t.run(gens, 0, 1, None);
    let s = c.elapsed().as_secs_f64();
    if s < best {
      best = s;
      report = format!("{:.1} ns/generation, {:.2} tiles and {:.2} strips stepped per generation, population {}", s * 1e9 / gens as f64, t.tile_gens as f64 / gens as f64, t.strip_gens as f64 / gens as f64, t.population());
    }
  }
  println!("{rule_name} {gens} generations in {:.3} ms: {report}", best * 1e3);
}
