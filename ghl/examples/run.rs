//! Run a pattern for a number of generations and print the time of `step` and the final state's
//! fingerprint: the GHL side of `tests/fixtures/vs_golly.py`.
//!
//!     cargo run --release -p ghl --example run -- <pattern> <generations> [--rule NAME|FILE]
//!         [--config auto|auto4|cpu|host|host4|tiles|cpu:K|plain|shared|memo|memo-host] [--min-time S] [--max-runs N]
//!         [--base-tile A] [--network-on cpu,gpu|cpu|gpu|none] [--adder] [--no-state]
//!
//! Each run starts from a fresh universe (cold memo); creating the universe and loading the pattern
//! are not timed, as Golly's loading is not. The median of the runs that add up to `--min-time`
//! seconds (default 1, at most `--max-runs`, default 5) is printed.

use std::{path::Path, time::Instant};

use ghl::{Config, Engines, Pattern, Regime, Rule, Universe};

fn main() {
  let mut args: Vec<String> = std::env::args().skip(1).collect();
  let mut take = |name: &str| -> Option<String> {
    let i = args.iter().position(|a| a == name)?;
    let v = args.remove(i + 1);
    args.remove(i);
    Some(v)
  };
  let rule_arg = take("--rule");
  let config_arg = take("--config").unwrap_or_else(|| "auto".into());
  let min_time: f64 = take("--min-time").map(|s| s.parse().unwrap()).unwrap_or(1.0);
  let max_runs: usize = take("--max-runs").map(|s| s.parse().unwrap()).unwrap_or(5);
  // base tiles of 2^A cells on a side instead of the rule's choice (experiments)
  let base_tile: Option<u32> = take("--base-tile").map(|s| s.parse().expect("--base-tile A"));
  // the platforms the rule's network runs on instead of the measured ones (measurements)
  let network_on = take("--network-on").map(|s| ghl::rule::Platforms { cpu: s.split(',').any(|p| p == "cpu"), gpu: s.split(',').any(|p| p == "gpu") });
  // the time alone, without the final state's fingerprint (which visits every live cell: hours for
  // a universe of 10^10 cells)
  let no_state = args.iter().position(|a| a == "--no-state").map(|i| args.remove(i)).is_some();
  // a Life-like rule on its adder tree, its embedded network set aside (measurements)
  let adder = args.iter().position(|a| a == "--adder").map(|i| args.remove(i)).is_some();
  if args.len() != 2 {
    eprintln!("usage: run <pattern> <generations> [--rule NAME|FILE] [--config auto|auto4|cpu|host|host4|tiles|cpu:K|plain|shared|memo|memo-host] [--min-time S] [--max-runs N] [--base-tile A] [--network-on cpu,gpu|cpu|gpu|none] [--adder] [--no-state]");
    std::process::exit(2);
  }
  let gens: u64 = args[1].parse().expect("generations");
  let loaded = Pattern::load(&args[0]).unwrap_or_else(|e| panic!("{}: {e}", args[0]));
  let rule_name = rule_arg.unwrap_or_else(|| if loaded.rule.is_empty() { "Hutton32b".into() } else { loaded.rule.clone() });
  let rule = if Path::new(&rule_name).is_file() { Rule::load(&rule_name) } else { Rule::named(&rule_name) }.unwrap_or_else(|e| panic!("rule {rule_name}: {e}"));
  let rule = if adder { rule.with_adder_tree() } else { rule };
  let gpu = |r: Regime| Config { engines: Engines::Gpu, regime: Some(r), ..Config::default() };
  let config = match config_arg.as_str() {
    "auto" => Config::default(),
    // the default configuration with the GPU's engines: its active tiles join the host's duel
    "gpu" => Config { engines: Engines::Gpu, ..Config::default() },
    "cpu" => Config::cpu(),
    // one of the host's two engines alone
    "host" => Config { regime: Some(Regime::HostRecursion), ..Config::cpu() },
    // the recursion on four threads, alone and in the default configuration
    "host4" => Config { regime: Some(Regime::HostRecursion), threads: Some(4), ..Config::cpu() },
    "auto4" => Config { threads: Some(4), ..Config::default() },
    "tiles" => Config { regime: Some(Regime::PlainCells), ..Config::cpu() },
    "plain" => gpu(Regime::PlainCells),
    "shared" => gpu(Regime::SharedTile),
    "memo" => gpu(Regime::Memo),
    "memo-host" => Config { gpu_miss_path: false, ..gpu(Regime::Memo) },
    c if c.starts_with("cpu:") => Config::cpu_step(c[4..].parse().expect("cpu:K")),
    c => panic!("unknown config {c}"),
  };
  let config = Config { base_tile_log2: base_tile.or(config.base_tile_log2), network_on: network_on.or(config.network_on), ..config };
  let mut times = Vec::new();
  let mut last = None;
  while times.len() < max_runs && times.iter().sum::<f64>() < min_time {
    let mut u = Universe::new(rule.clone(), config.clone()).unwrap_or_else(|e| panic!("universe: {e}"));
    u.load(&loaded.pattern, (0, 0)).unwrap();
    let t = Instant::now();
    u.step(gens);
    times.push(t.elapsed().as_secs_f64());
    last = Some(u);
  }
  if no_state {
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let engines = last.map(|u| u.stats().engines.iter().map(|e| format!("{:?}", e.0)).collect::<Vec<_>>().join("+")).unwrap_or_default();
    println!("ghl config {config_arg} seconds {:.6} runs {} engines {engines} (no state)", times[times.len() / 2], times.len());
    return;
  }
  // the final state of the last run (read after the timing, and once: a fingerprint visits every
  // live cell)
  let last = last.map(|u| {
    let s = u.stats();
    (u.fingerprint(), s.engines.iter().map(|e| format!("{:?}", e.0)).collect::<Vec<_>>().join("+"), s.gpu_error)
  });
  times.sort_by(|a, b| a.partial_cmp(b).unwrap());
  let median = if times.len() % 2 == 1 { times[times.len() / 2] } else { 0.5 * (times[times.len() / 2 - 1] + times[times.len() / 2]) };
  let (fp, engines, err) = last.unwrap();
  println!(
    "ghl config {config_arg} seconds {median:.6} runs {} population {} bbox {}x{} hash {:016x} engines {engines}{}",
    times.len(),
    fp.population,
    fp.w,
    fp.h,
    fp.hash,
    err.map(|e| format!(" gpu_error {e:?}")).unwrap_or_default()
  );
}
