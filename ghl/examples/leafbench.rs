//! Throughput of the host's brute force (cell-updates per second) on grids of several shapes.
//!
//!     cargo run --release -p ghl --example leafbench

use std::time::Instant;

use ghl::{
  cpu::{Leaf, PlaneGrid},
  Rule,
};

fn main() {
  for name in ["Hutton32b", "Hutton32", "B3/S23"] {
    let rule = Rule::named(name).unwrap();
    let planes = rule.planes() as usize;
    for &(w, h) in &[(64usize, 16usize), (128, 16), (256, 16), (1024, 64), (1024, 1024)] {
      for simd in [true, false] {
        let leaf = Leaf::new(&rule).with_simd(simd);
        let mut g = PlaneGrid::new(planes, w, h);
        let mut s = 0x9E3779B97F4A7C15u64;
        for y in 0..h {
          for x in 0..w {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // sparse live cells, states of the rule
            if s % 4 == 0 {
              g.set(x, y, ((s >> 8) % rule.states() as u64) as u8);
            }
          }
        }
        let mut tmp = g.clone();
        let gens = (20_000_000 / (w * h)).max(4);
        let t = Instant::now();
        leaf.step(&mut g, &mut tmp, gens, 0);
        let secs = t.elapsed().as_secs_f64();
        println!("{name:<10} {w:>5}x{h:<5} simd {simd:<5} {:>8.3e} cell-updates/s", (w * h * gens) as f64 / secs);
      }
    }
  }
}
