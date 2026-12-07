//! Every choice the engine takes from a measurement or a threshold can be set otherwise per
//! universe, and so per rule (`Config::cpu_form`, `gpu_form`, `network_on`, `Config::tuning`):
//! the forms are reported as the caller's, the engines left out do not run, and the final state is
//! the default configuration's.

use std::path::PathBuf;

use ghl::{
  io::{read_rle, Grid},
  rule::{Form, FormChoice, SetBy},
  tuning, Config, EngineKind, Pattern, PlainCells, Racers, Rule, Tuning, Universe,
};

fn soup(w: usize, h: usize, states: u32, density: u32, seed: u32) -> Grid {
  let mut g = Grid::new(w, h);
  let mut s = seed | 1;
  for c in g.cells.iter_mut() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *c = if s % 100 < density { 1 + ((s >> 8) % (states - 1)) as u8 } else { 0 };
  }
  g
}

fn counter() -> (Grid, Rule) {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../research/patterns/presets/hutton32b_8bit_counter.rle");
  let (g, _) = read_rle(&std::fs::read_to_string(path).unwrap()).unwrap();
  (g, Rule::named("Hutton32b").unwrap())
}

/// The final state of `g` under `rule` after `gens` generations with `config`, and the engines
/// that ran.
fn run(rule: &Rule, g: &Grid, config: Config, gens: u64) -> (ghl::Fingerprint, Vec<EngineKind>) {
  let mut u = Universe::new(rule.clone(), config).unwrap();
  u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
  u.step(gens);
  (u.fingerprint(), u.stats().engines.iter().filter(|e| e.1.generations > 0).map(|e| e.0).collect())
}

#[test]
fn forms_chosen_by_the_caller() {
  let (g, hutton) = counter();
  let default = run(&hutton, &g, Config::cpu(), 300).0;
  // Hutton32b on its LUT on the CPU: reported as the caller's, the same state
  let config = Config { cpu_form: Some(FormChoice::Lut), ..Config::cpu() };
  let u = Universe::new(hutton.clone(), config.clone()).unwrap();
  let f = u.rule().forms();
  assert_eq!((f.cpu, f.cpu_set_by), (Form::Lut, SetBy::Caller));
  assert_eq!(f.gpu, Form::Network { gates: hutton.network().unwrap().gates().len() });
  assert_ne!(f.gpu_set_by, SetBy::Caller);
  assert_eq!(run(&hutton, &g, config, 300).0, default, "Hutton32b on its LUT");
  // Life on its adder tree, its LUT and its network where it has one: the same state
  let life = Rule::named("B3/S23").unwrap();
  let s = soup(200, 150, 2, 35, 3);
  let want = run(&life, &s, Config::cpu(), 500).0;
  for c in [FormChoice::AdderTree, FormChoice::Lut, FormChoice::Lookups, FormChoice::Network] {
    let config = Config { cpu_form: Some(c), ..Config::cpu() };
    assert_eq!(run(&life, &s, config, 500).0, want, "B3/S23 on {c:?}");
  }
  // a B0 rule's halves both follow the choice
  let b0 = Rule::named("B03/S23").unwrap();
  let want = run(&b0, &s, Config::cpu(), 200).0;
  for c in [FormChoice::AdderTree, FormChoice::Lut, FormChoice::Network] {
    let r = b0.with_forms(Some(c), None).unwrap();
    assert_eq!(r.for_generation(1).forms().cpu_set_by, SetBy::Caller, "{c:?}: the odd half");
    assert_eq!(run(&b0, &s, Config { cpu_form: Some(c), ..Config::cpu() }, 200).0, want, "B03/S23 on {c:?}");
  }
  // forms a rule does not have are refused
  assert!(life.with_forms(Some(FormChoice::RuleTree), None).is_err(), "Life has no tree");
  assert!(hutton.with_forms(Some(FormChoice::AdderTree), None).is_err(), "Hutton32b is not Life-like");
  assert!(b0.with_forms(None, Some(FormChoice::Lut)).is_err(), "no LUT kernel for alternating generations");
  assert!(Universe::new(life, Config { cpu_form: Some(FormChoice::RuleTree), ..Config::cpu() }).is_err());
  // a rule from a tree on its tree or its LUT
  let tree = "@RULE T\n@TREE\nnum_states=3\nnum_neighbors=4\nnum_nodes=5\n1 0 1 2\n2 0 0 0\n3 1 1 1\n4 2 2 2\n5 3 3 3\n";
  let t = Rule::from_rule_text(tree, "T", "rule").unwrap();
  assert_eq!(t.with_forms(Some(FormChoice::RuleTree), Some(FormChoice::RuleTree)).unwrap().forms().cpu, Form::RuleTree);
  assert_eq!(t.with_forms(Some(FormChoice::Lut), Some(FormChoice::Lut)).unwrap().forms().gpu, Form::Lut);
  // network_on keeps its own reason
  let f = hutton.with_network_on(ghl::rule::Platforms { cpu: false, gpu: false }).forms();
  assert_eq!((f.cpu_set_by, f.gpu_set_by), (SetBy::Caller, SetBy::Caller));
  assert_eq!(f.cpu_reason, Some("set by the configuration (Config::network_on)"));
}

#[test]
fn racers_and_plain_cells_chosen_by_the_caller() {
  let (g, hutton) = counter();
  let gens = 4096;
  let (want, _) = run(&hutton, &g, Config::cpu(), gens);
  let with = |tuning: Tuning| Config { tuning, ..Config::cpu() };
  // the recursion alone: no plain cells, or plain cells left out of the race
  for tuning in [Tuning { plain_cells: PlainCells::Off, ..Tuning::default() }, Tuning { racers: Racers { plain: false, ..Racers::ALL }, ..Tuning::default() }] {
    let (fp, engines) = run(&hutton, &g, with(tuning.clone()), gens);
    assert_eq!(fp, want, "{tuning:?}");
    assert!(engines.iter().all(|&e| e == EngineKind::Host), "{tuning:?}: {engines:?}");
  }
  // plain cells alone, on tiles and on events
  for plain in [PlainCells::Tiles, PlainCells::Events] {
    let tuning = Tuning { racers: Racers { host: false, ..Racers::ALL }, plain_cells: plain, ..Tuning::default() };
    let (fp, engines) = run(&hutton, &g, with(tuning), gens);
    assert_eq!(fp, want, "{plain:?}");
    assert!(engines.contains(&EngineKind::HostCells) && !engines.contains(&EngineKind::Host), "{plain:?}: {engines:?}");
  }
  // the race's thresholds set otherwise: the same state
  let tuning = Tuning { race: tuning::Race { min_generations: 1 << 20, plain_start: 1.0, incumbent_margin: 1.0, challenger_share: 1.0, ..Default::default() }, ..Tuning::default() };
  assert_eq!(run(&hutton, &g, with(tuning), gens).0, want);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_tuning_chosen_by_the_caller() {
  let Ok(ctx) = ghl::GpuContext::new() else {
    eprintln!("no GPU, skipping");
    return;
  };
  let (g, hutton) = counter();
  let gens = 20_000;
  let want = run(&hutton, &g, Config::cpu(), gens).0;
  let base = Config { engines: ghl::Engines::Gpu, calibrate: false, regime: Some(ghl::Regime::SharedTile), ..Config::default() };
  for tuning in [
    Tuning { gpu: tuning::Gpu { tile_shape: Some((2, 16, 8)), ..Default::default() }, ..Tuning::default() },
    Tuning { gpu: tuning::Gpu { variant_trials: false, epoch_start: Some(256), k12: false, epoch_band: 4.0, ..Default::default() }, ..Tuning::default() },
  ] {
    let mut u = Universe::with_gpu(hutton.clone(), Config { tuning: tuning.clone(), ..base.clone() }, ctx.clone()).unwrap();
    u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
    u.step(gens);
    assert_eq!(u.fingerprint(), want, "{tuning:?}");
  }
  // the GPU on the LUT of Hutton32b
  let mut u = Universe::with_gpu(hutton.clone(), Config { gpu_form: Some(FormChoice::Lut), ..base }, ctx).unwrap();
  assert_eq!(u.rule().forms().gpu, Form::Lut);
  u.load(&Pattern::Cells(g), (0, 0)).unwrap();
  u.step(gens);
  assert_eq!(u.fingerprint(), want, "the GPU's LUT kernel");
}

/// Every value of the tuning set otherwise at once: the universe ends where the default one does,
/// in a run of many generations and in runs within a time budget (strides, pins, looks, chases).
#[test]
fn every_knob_set_otherwise_keeps_the_state() {
  use std::time::Duration;
  let (g, hutton) = counter();
  let life = Rule::named("B3/S23").unwrap();
  let s = soup(256, 256, 2, 35, 5);
  let other = Tuning {
    racers: Racers::ALL,
    plain_cells: PlainCells::Auto,
    race: tuning::Race { min_generations: 32, gpu_generations: (128, 1 << 20), host_solo: Duration::from_micros(300), plain_start: 0.25, plain_poll: Duration::from_micros(200), eager_known: 0.4, few_tiles: 64, incumbent_margin: 1.5, challenger_share: 0.7, par_after: (128, Duration::from_millis(20)) },
    pin: tuning::Pin { first_hold: Duration::from_millis(200), hold: (Duration::from_millis(500), Duration::from_secs(4)), strikes: 2, off_pace: 3.0, pace_weight: 0.25, min_timed: Duration::from_micros(20), rerace_k_step: 2, rerace_age: 20, too_large: 0.5 },
    budget: tuning::Budget { first_look: Duration::from_millis(50), look_hold: (Duration::from_millis(200), Duration::from_secs(2)), look_wait: 10, long_hold: (Duration::from_millis(100), Duration::from_secs(1)), look_strikes: (2, 0.8), stride_band: (0.2, 0.6), stride_band_gpu: (0.3, 0.7), fill: 0.8, stall: Duration::from_millis(300), max_pace_log2: 20, min_pace_log2: (3, 5) },
    chase: tuning::Chase { slice: Duration::from_micros(500), copy_time: Duration::from_millis(500), load_time: Duration::from_secs(1), run_time: Duration::from_secs(1), losing_after: Duration::from_millis(100), max_blocks: 1 << 14, keep_bytes: 16 << 20, margin: (1.5, 3.0), leap_frames: 4, leap: (3, 2), behind: (3, 32) },
    gpu: tuning::Gpu::default(),
    plain: tuning::Plain { census_places: 1 << 16, distinct: (128, 0.5), start_share: 0.1, give_up_share: 0.2, events_cells: (1 << 22, 1 << 24), par_min: 64 },
    lookups: tuning::Lookups { floor_lut: 1 << 10, events_lut: 1 << 12 },
    tiles: tuning::Tiles { network: (4, 5), lookups: 2 },
    memory: tuning::Memory { node_share: 1.0 / 64.0, unbudgeted_k: 8, threads_after: 100_000, threads_spread: 8, reclaim_share: 0.2 },
    costs: tuning::Costs { rates: None, gpu_cycle_tiles: Some(1 << 12), cycle_states: Some(1 << 10), racer_backoff: Some((1, 64)) },
  };
  other.validate().unwrap();
  for (rule, cells, gens) in [(&hutton, &g, 5000u64), (&life, &s, 3000)] {
    let want = run(rule, cells, Config::cpu(), gens).0;
    let (got, _) = run(rule, cells, Config { tuning: other.clone(), ..Config::cpu() }, gens);
    assert_eq!(got, want, "{}: a run of {gens} generations", rule.name());
    // runs within a budget, as a session drives them, to where the default ends
    let mut u = Universe::new(rule.clone(), Config { tuning: other.clone(), ..Config::cpu() }).unwrap();
    u.load(&Pattern::Cells(cells.clone()), (0, 0)).unwrap();
    for _ in 0..40 {
      u.step_within(Duration::from_millis(5), gens - u.generation());
      if u.generation() >= gens {
        break;
      }
    }
    u.step(gens - u.generation());
    assert_eq!(u.fingerprint(), want, "{}: runs within a budget", rule.name());
  }
}

/// Values out of their bounds are refused when the universe is made.
#[test]
fn values_out_of_bounds_are_refused() {
  let life = Rule::named("B3/S23").unwrap();
  let bad = [
    Tuning { tiles: tuning::Tiles { network: (5, 3), ..Default::default() }, ..Tuning::default() },
    Tuning { tiles: tuning::Tiles { lookups: 7, ..Default::default() }, ..Tuning::default() },
    Tuning { race: tuning::Race { challenger_share: 1.5, ..Default::default() }, ..Tuning::default() },
    Tuning { race: tuning::Race { gpu_generations: (1 << 21, 64), ..Default::default() }, ..Tuning::default() },
    Tuning { budget: tuning::Budget { stride_band: (0.8, 0.3), ..Default::default() }, ..Tuning::default() },
    Tuning { chase: tuning::Chase { margin: (0.5, 2.0), ..Default::default() }, ..Tuning::default() },
    Tuning { plain: tuning::Plain { start_share: 0.5, give_up_share: 0.25, ..Default::default() }, ..Tuning::default() },
    Tuning { gpu: tuning::Gpu { tile_shape: Some((0, 16, 8)), ..Default::default() }, ..Tuning::default() },
  ];
  for t in bad {
    assert!(t.validate().is_err(), "{t:?}");
    assert!(Universe::new(life.clone(), Config { tuning: t, ..Config::cpu() }).is_err());
  }
  assert!(Tuning::default().validate().is_ok());
}
