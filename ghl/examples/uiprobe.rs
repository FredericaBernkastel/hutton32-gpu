//! What a UI's calls cost through the plain `Universe` interface, call by call: the baseline the
//! interactive session (`ghl::live`) is measured against.
//!
//!     cargo run --release -p ghl --example uiprobe -- <pattern> [--rule NAME|FILE] [--config cpu|gpu] [--view N]
//!
//! Each line is one way a UI drives a universe, with the median, the 99th percentile and the
//! longest of its calls: stepping and reading the viewport are timed apart.

use std::{
  path::Path,
  time::{Duration, Instant},
};

use ghl::{Config, Engines, Pattern, Rect, Rule, Universe};

fn stats(mut v: Vec<f64>) -> String {
  if v.is_empty() {
    return "-".into();
  }
  v.sort_by(|a, b| a.partial_cmp(b).unwrap());
  let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize] * 1e3;
  format!("median {:8.3} ms  p99 {:8.3} ms  max {:8.3} ms", q(0.5), q(0.99), q(1.0))
}

fn main() {
  let mut args: Vec<String> = std::env::args().skip(1).collect();
  let mut take = |name: &str| -> Option<String> {
    let i = args.iter().position(|a| a == name)?;
    let v = args.remove(i + 1);
    args.remove(i);
    Some(v)
  };
  let rule_arg = take("--rule");
  let config_arg = take("--config").unwrap_or_else(|| "cpu".into());
  let view: u64 = take("--view").map(|s| s.parse().unwrap()).unwrap_or(512);
  let frames: usize = take("--frames").map(|s| s.parse().unwrap()).unwrap_or(200);
  let loaded = Pattern::load(&args[0]).unwrap_or_else(|e| panic!("{}: {e}", args[0]));
  let rule_name = rule_arg.unwrap_or_else(|| if loaded.rule.is_empty() { "Hutton32b".into() } else { loaded.rule.clone() });
  let rule = if Path::new(&rule_name).is_file() { Rule::load(&rule_name) } else { Rule::named(&rule_name) }.unwrap_or_else(|e| panic!("rule {rule_name}: {e}"));
  let config = match config_arg.as_str() {
    "cpu" => Config::default(),
    "gpu" => Config { engines: Engines::Gpu, ..Config::default() },
    c => panic!("unknown config {c}"),
  };
  let t = Instant::now();
  let mut u = Universe::new(rule.clone(), config).unwrap();
  let made = t.elapsed();
  let t = Instant::now();
  u.load(&loaded.pattern, (0, 0)).unwrap();
  let load = t.elapsed();
  let bbox = u.bounding_box().unwrap_or(Rect::new(0, 0, 1, 1));
  let rect = Rect::new(bbox.x + (bbox.w as i64 - view as i64) / 2, bbox.y + (bbox.h as i64 - view as i64) / 2, view, view);
  let mut out = vec![0u8; (view * view) as usize];
  println!("{}: rule {} ({} states), {}x{} cells, population {}; universe made in {:.1} ms, loaded in {:.1} ms; viewport {view}x{view}", args[0], rule.name(), rule.states(), bbox.w, bbox.h, u.population(), made.as_secs_f64() * 1e3, load.as_secs_f64() * 1e3);

  let mut run = |name: &str, u: &mut Universe, n: usize, f: &mut dyn FnMut(&mut Universe, usize) -> Duration| {
    let (mut steps, mut reads) = (Vec::new(), Vec::new());
    let g0 = u.generation();
    for i in 0..n {
      let t = Instant::now();
      let extra = f(u, i);
      steps.push((t.elapsed() - extra).as_secs_f64());
      let t = Instant::now();
      u.read_region(rect, &mut out);
      reads.push(t.elapsed().as_secs_f64());
    }
    println!("{name:<34} {:>9} gens  step: {}\n{:<50} read: {}", u.generation() - g0, stats(steps), "", stats(reads));
  };
  run("first step(1)", &mut u, 1, &mut |u, _| {
    u.step(1);
    Duration::ZERO
  });
  run("step(1) per frame", &mut u, frames, &mut |u, _| {
    u.step(1);
    Duration::ZERO
  });
  let origin = u.snapshot();
  for n in [16u64, 1000, 1024] {
    run(&format!("advance({n}) per frame"), &mut u, if n == 16 { frames } else { frames / 4 }, &mut |u, _| {
      u.advance(n);
      Duration::ZERO
    });
  }
  run("edit 3 cells, step(1)", &mut u, frames / 4, &mut |u, i| {
    let (cx, cy) = (rect.x + view as i64 / 2 + i as i64 % 7, rect.y + view as i64 / 2);
    u.set_cells(&[((cx, cy), 1), ((cx + 1, cy), 1), ((cx, cy + 1), 0)]);
    u.step(1);
    Duration::ZERO
  });
  run("step_for(2 ms)", &mut u, frames / 2, &mut |u, _| {
    u.step_for(Duration::from_millis(2));
    Duration::ZERO
  });
  let t = Instant::now();
  u.restore(&origin).unwrap();
  println!("rewind to generation {}: {:.3} ms", origin.generation, t.elapsed().as_secs_f64() * 1e3);
  run("advance(1024) per frame, again", &mut u, frames / 4, &mut |u, _| {
    u.advance(1024);
    Duration::ZERO
  });
  run("step(1) after the rewind's run", &mut u, frames / 4, &mut |u, _| {
    u.step(1);
    Duration::ZERO
  });
  let mut cov = vec![0u32; 512 * 512];
  for level in [3u32, 6] {
    let t = Instant::now();
    u.coverage(rect.x >> level, rect.y >> level, level, 512, 512, &mut cov);
    let first = t.elapsed();
    let t = Instant::now();
    u.coverage(rect.x >> level, rect.y >> level, level, 512, 512, &mut cov);
    println!("coverage of 512x512 blocks of 2^{level} cells: {:.3} ms, again {:.3} ms ({} live cells in view, held by {:?})", first.as_secs_f64() * 1e3, t.elapsed().as_secs_f64() * 1e3, cov.iter().map(|&c| c as u64).sum::<u64>(), u.holder());
  }
  let t = Instant::now();
  let pop = u.population_tracked();
  println!("population {pop}: {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
  let s = u.stats();
  println!("engines: {}", s.engines.iter().map(|e| format!("{:?} {} gens {:.1} ms", e.0, e.1.generations, e.1.wall.as_secs_f64() * 1e3)).collect::<Vec<_>>().join("; "));
}
