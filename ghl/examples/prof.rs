//! Counters of a host run, for finding where the recursion's time goes.
//!
//!     cargo run --release -p ghl --example prof -- <pattern> <generations> <step log2> [--rule NAME|FILE] [--no-trace]

use std::{path::Path, time::Instant};

use ghl::{Config, Pattern, Rule, Universe};

fn main() {
  let mut args: Vec<String> = std::env::args().skip(1).collect();
  let rule_arg = args.iter().position(|a| a == "--rule").map(|i| {
    let v = args.remove(i + 1);
    args.remove(i);
    v
  });
  let no_trace = args.iter().position(|a| a == "--no-trace").map(|i| args.remove(i)).is_some();
  let gens: u64 = args[1].parse().unwrap();
  let k: u32 = args[2].parse().unwrap();
  let loaded = Pattern::load(&args[0]).unwrap();
  let rule_name = rule_arg.unwrap_or_else(|| if loaded.rule.is_empty() { "Hutton32b".into() } else { loaded.rule.clone() });
  let rule = if Path::new(&rule_name).is_file() { Rule::load(&rule_name) } else { Rule::named(&rule_name) }.unwrap();
  let mut u = Universe::new(rule, Config { trace: !no_trace, detect_cycles: false, ..Config::cpu_step(k) }).unwrap();
  u.load(&loaded.pattern, (0, 0)).unwrap();
  #[cfg(feature = "prof")]
  let sampler = {
    use std::sync::atomic::{AtomicBool, Ordering};
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let s2 = stop.clone();
    let h = std::thread::spawn(move || {
      let mut hist = [0u64; 8];
      let mut next = Instant::now();
      while !s2.load(Ordering::Relaxed) {
        // a sample every 20 microseconds, on a core of its own
        while Instant::now() < next {
          std::hint::spin_loop();
        }
        next += std::time::Duration::from_micros(20);
        hist[(ghl::cpu::hl::PHASE.load(Ordering::Relaxed) & 7) as usize] += 1;
      }
      hist
    });
    (stop, h)
  };
  let t = Instant::now();
  u.step(gens);
  let secs = t.elapsed().as_secs_f64();
  #[cfg(feature = "prof")]
  {
    sampler.0.store(true, std::sync::atomic::Ordering::Relaxed);
    let hist = sampler.1.join().unwrap();
    let total: u64 = hist.iter().sum::<u64>().max(1);
    let names = ["recursion", "result read", "children read", "node probe", "window kernel", "tile probe", "atlas path", ""];
    let parts: Vec<String> = hist.iter().zip(names).filter(|(&h, _)| h > 0).map(|(&h, n)| format!("{n} {:.1}%", 100.0 * h as f64 / total as f64)).collect();
    println!("phases: {}", parts.join(", "));
  }
  let s = u.stats();
  println!("{:.3} s for {gens} generations at step 2^{k}: {} steps, {:.1} us per step; host nodes {}, tiles {}", secs, gens >> k, secs * 1e6 / (gens >> k) as f64, s.host_nodes, s.host_tiles);
  u.with_host(|e, root| {
    println!("root level {}, floor {}, base tile 2^{}", root.level, e.floor(), e.a);
    println!("{:>5} {:>12} {:>12} {:>12} {:>12} {:>10} {:>10} {:>12}", "level", "windows", "requests", "misses", "finds", "inserts", "waves", "brute wins");
    let (mut finds, mut misses, mut waves, mut requests, mut windows) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for (l, lv) in e.levels.iter().enumerate() {
      let st = lv.stats;
      if st.finds == 0 && st.requests == 0 {
        continue;
      }
      let bw = e.brute_win.get(l).copied().unwrap_or(0);
      println!("{l:>5} {:>12} {:>12} {:>12} {:>12} {:>10} {:>10} {:>12}", st.windows, st.requests, st.misses, st.finds, st.inserts, st.waves, bw);
      finds += st.finds;
      misses += st.misses;
      waves += st.waves;
      requests += st.requests;
      windows += st.windows;
    }
    let es = e.stats;
    println!("total: windows {windows}, requests {requests}, misses {misses}, node finds {finds}, waves {waves}; tile finds {}, tile inserts {}, atlases {}, atlas cell-updates {:.3e}", es.tile_finds, es.tile_inserts, es.atlases, es.atlas_cell_updates as f64);
    println!("brute force: blit {:.3} s, step {:.3} s, build {:.3} s", e.prof_ns[0] as f64 * 1e-9, e.prof_ns[1] as f64 * 1e-9, e.prof_ns[2] as f64 * 1e-9);
    println!("per second: {:.2e} node finds, {:.2e} misses, {:.2e} atlas cell-updates, {:.2e} waves", finds as f64 / secs, misses as f64 / secs, es.atlas_cell_updates as f64 / secs, waves as f64 / secs);
  });
}
