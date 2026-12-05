//! The recursion's frames at long strides, timed: settled soups at full speed and at strides of
//! 2^30 generations on a display of 500 frames a second, the recursion alone with its memory limit
//! as it is and with one small enough that its memo is reclaimed while it plays at full speed (yet
//! large enough to hold a stride: 64 MB for the small soups, 1 GB for the soup of 2560 x 1440,
//! whose first strides make some 14 million nodes), and every engine raced. A run is timed once
//! the universe has settled: after a second of play and two strides of 2^30 generations at least
//! (the first stride of the large soup takes seconds: work on content new to the recursion). One line a run: frames a second, the gaps between two frames in a row
//! (median, 99th percentile, longest, how many over 12 and over 40 ms, the three longest), and
//! the memo's reclaims (whole and in parts) meanwhile.
//!
//!     cargo run --release -p ghl --example reclaimbench -- [--seconds S] [--rounds N] [--log FILE]
//!         [--only UNIVERSE[/ENGINES[/SPEED]]] [--small-mb N]

use std::{
  io::Write,
  path::PathBuf,
  time::{Duration, Instant},
};

use ghl::{
  live::{Session, SessionConfig, Speed, View},
  Config, EngineKind, Grid, Pattern, Regime, Rule, Universe,
};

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

struct Run {
  settle: f64,
  fps: f64,
  gens: f64,
  gaps: Vec<f64>,
  engine: String,
  reclaims: u64,
  parts: u64,
  nodes: u64,
  step: u64,
}

fn run(rule: &Rule, g: &Grid, config: Config, speed: Speed, seconds: f64) -> Run {
  let mut u = Universe::new(rule.clone(), config).unwrap();
  u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
  let view = View::cells((g.w as i64 - 512) / 2, (g.h as i64 - 512) / 2, 512, 512);
  let s = Session::new(u, SessionConfig { view, frame_interval: Duration::from_millis(2), ..Default::default() });
  s.settle();
  s.set_speed(speed);
  s.play();
  // settled: a second of play and two strides of 2^30 generations first, a minute at most
  let mut last = s.frame();
  let warm = Instant::now();
  while (warm.elapsed() < Duration::from_secs(1) || last.generation < 1 << 31) && warm.elapsed() < Duration::from_secs(60) {
    if let Some(f) = s.frame_after(last.seq, Duration::from_millis(100)) {
      last = f;
    }
  }
  let settle = warm.elapsed().as_secs_f64();
  let before = s.with(|u| u.stats());
  let first = last.clone();
  let mut gaps = Vec::new();
  let mut engines: Vec<(EngineKind, u32)> = Vec::new();
  let t = Instant::now();
  while t.elapsed().as_secs_f64() < seconds {
    let Some(f) = s.frame_after(last.seq, Duration::from_millis(100)) else { continue };
    if f.seq == last.seq + 1 {
      gaps.push(f.at.duration_since(last.at).as_secs_f64() * 1e3);
    }
    if let Some(e) = s.status().engine {
      match engines.iter_mut().find(|x| x.0 == e) {
        Some(x) => x.1 += 1,
        None => engines.push((e, 1)),
      }
    }
    last = f;
  }
  let secs = last.at.duration_since(first.at).as_secs_f64();
  s.pause();
  let after = s.with(|u| u.stats());
  Run {
    settle,
    fps: (last.seq - first.seq) as f64 / secs,
    gens: (last.generation - first.generation) as f64 / secs,
    gaps,
    engine: engines.iter().max_by_key(|e| e.1).map_or("-".into(), |e| format!("{:?}", e.0)),
    reclaims: after.reclaims - before.reclaims,
    parts: after.reclaims_in_parts - before.reclaims_in_parts,
    nodes: after.host_nodes,
    step: after.step,
  }
}

/// The display stays on while the runs go (the request ends with the process): with the display
/// off, as it goes after five minutes without input on the evaluation machine, Windows times and
/// schedules otherwise, and runs longer than that are not alike.
#[cfg(windows)]
fn hold_display() {
  unsafe extern "system" {
    fn SetThreadExecutionState(flags: u32) -> u32;
  }
  // ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED
  unsafe { SetThreadExecutionState(0x8000_0000 | 0x2 | 0x1) };
}
#[cfg(not(windows))]
fn hold_display() {}

fn main() {
  hold_display();
  let mut args: Vec<String> = std::env::args().skip(1).collect();
  let mut take = |name: &str| -> Option<String> {
    let i = args.iter().position(|a| a == name)?;
    let v = args.remove(i + 1);
    args.remove(i);
    Some(v)
  };
  let seconds: f64 = take("--seconds").map(|s| s.parse().unwrap()).unwrap_or(8.0);
  let rounds: u32 = take("--rounds").map(|s| s.parse().unwrap()).unwrap_or(1);
  let log = take("--log");
  // `--only UNIVERSE[/ENGINES[/SPEED]]`: the runs whose names hold these
  // `--small-mb N`: the small limit of every universe
  let small_mb: Option<u64> = take("--small-mb").map(|s| s.parse().unwrap());
  let only: Vec<String> = take("--only").map_or(Vec::new(), |o| o.split('/').map(String::from).collect());
  let keep = |i: usize, name: &str| only.get(i).is_none_or(|o| name.contains(o.as_str()));
  let life = Rule::named("B3/S23").unwrap();
  let hutton = Rule::named("Hutton32b").unwrap();
  let universes = [("Life soup 512x512", life.clone(), soup(512, 512, 2, 1), 64u64), ("Life soup 2560x1440", life, soup(2560, 1440, 2, 0x5EED), 1024), ("Hutton32b soup 256x256", hutton.clone(), soup(256, 256, 32, 2), 64)];
  let recursion = Config { regime: Some(Regime::HostRecursion), ..Config::default() };
  let speeds = [("max", Speed::Max), ("2^30", Speed::Stride(30))];
  let mut text = format!("reclaimbench: {seconds} s a run after a second of play, a display of 500 frames a second (frames every 2 ms at most), a view of 512 x 512 cells cut on the session's thread\n");
  text += "universe | engines | speed | settled after s | frames/s | generations/s | engine | gaps ms: median / p99 / longest | over 12 ms | over 40 ms | three longest ms | reclaims whole / in parts | nodes at the end | step at the end\n";
  print!("{text}");
  let mut rows = String::new();
  for round in 0..rounds {
    for (uname, rule, g, small) in &universes {
      let small = &small_mb.unwrap_or(*small);
      let configs = [("recursion".to_string(), recursion.clone()), (format!("recursion, memo {small} MB"), Config { host_memory_limit: small << 20, ..recursion.clone() }), ("every engine".to_string(), Config::default())];
      for (cname, config) in &configs {
        for (sname, speed) in &speeds {
          if !(keep(0, uname) && keep(1, cname) && keep(2, sname)) {
            continue;
          }
          let mut r = run(rule, g, config.clone(), *speed, seconds);
          let n = r.gaps.len();
          let over12 = r.gaps.iter().filter(|&&x| x > 12.0).count();
          let over40 = r.gaps.iter().filter(|&&x| x > 40.0).count();
          r.gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
          let at = |q: f64| if n == 0 { 0.0 } else { r.gaps[((n - 1) as f64 * q).round() as usize] };
          let top: Vec<String> = r.gaps.iter().rev().take(3).map(|x| format!("{x:.1}")).collect();
          let line = format!("{uname} | {cname} | {sname} | {:.1} | {:.0} | {:.3e} | {} | {:.2} / {:.2} / {:.2} | {over12} of {n} | {over40} | {} | {} / {} | {} | {}\n", r.settle, r.fps, r.gens, r.engine, at(0.5), at(0.99), at(1.0), top.join(", "), r.reclaims, r.parts, r.nodes, r.step);
          print!("{line}");
          text += &line;
          rows += &format!("{round}\t{uname}\t{cname}\t{sname}\t{:.2}\t{:.1}\t{:.4e}\t{}\t{:.3}\t{:.3}\t{:.3}\t{over12}\t{over40}\t{n}\t{}\t{}\t{}\t{}\n", r.settle, r.fps, r.gens, r.engine, at(0.5), at(0.99), at(1.0), r.reclaims, r.parts, r.nodes, r.step);
        }
      }
    }
  }
  if let Some(p) = log {
    let tsv = PathBuf::from(&p).with_extension("tsv");
    let new = !tsv.exists();
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&tsv).unwrap();
    if new {
      writeln!(f, "round\tuniverse\tengines\tspeed\tsettle_s\tframes_s\tgens_s\tengine\tgap_median_ms\tgap_p99_ms\tgap_max_ms\tover_12ms\tover_40ms\tgaps\treclaims\treclaims_in_parts\tnodes\tstep").unwrap();
    }
    f.write_all(rows.as_bytes()).unwrap();
    std::fs::OpenOptions::new().create(true).append(true).open(PathBuf::from(&p).with_extension("txt")).unwrap().write_all(text.as_bytes()).unwrap();
    println!("logs: {}", tsv.display());
  }
}
