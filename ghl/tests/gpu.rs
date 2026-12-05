//! The GPU engines against the host recursion: every engine ends in the same state (Stages 1–3).
//! Tests return early when the machine has no GPU. No timing is asserted here.

#![cfg(feature = "gpu")]

use std::path::PathBuf;

use ghl::{io::read_rle, Config, Engines, Grid, Pattern, Rect, Regime, Rule, Universe};

fn gpu_config(regime: Regime) -> Config {
  Config { engines: Engines::Gpu, calibrate: false, regime: Some(regime), detect_cycles: false, ..Config::default() }
}

fn has_gpu() -> bool {
  match ghl::GpuContext::new() {
    Ok(_) => true,
    Err(e) => {
      eprintln!("no GPU, skipping: {e}");
      false
    }
  }
}

fn load(rel: &str) -> (Grid, Rule) {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../research/patterns").join(rel);
  let (g, rule) = read_rle(&std::fs::read_to_string(path).unwrap()).unwrap();
  (g, Rule::named(if rule.is_empty() { "Hutton32b" } else { &rule }).unwrap())
}

fn host_run(rule: &Rule, g: &Grid, origin: (i64, i64), gens: u64) -> ghl::Fingerprint {
  let mut u = Universe::new(rule.clone(), Config::cpu()).unwrap();
  u.load(&Pattern::Cells(g.clone()), origin).unwrap();
  u.step(gens);
  u.fingerprint()
}

fn random(w: usize, h: usize, states: u32, seed: u32) -> Grid {
  let mut g = Grid::new(w, h);
  let mut s = seed | 1;
  for c in g.cells.iter_mut() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *c = if s % 2 == 0 { 0 } else { (s >> 9) as u8 % states as u8 };
  }
  g
}

/// Plain and shared-tile kernels of every rule class: networks (adder trees, the two Hutton
/// circuits), B0 rules, a table rule and a tree rule.
#[test]
fn dense_kernels_equal_the_host() {
  if !has_gpu() {
    return;
  }
  let table_rule = Rule::from_rule_text(
    "@RULE Wires\n@TABLE\nn_states:4\nneighborhood:Moore\nsymmetries:permute\nvar a={0,1,2,3}\nvar b={0,1,2,3}\nvar c={0,1,2,3}\nvar d={0,1,2,3}\nvar e={0,1,2,3}\nvar f={0,1,2,3}\nvar g={0,1,2,3}\nvar h={0,1,2,3}\n1,a,b,c,d,e,f,g,h,2\n2,a,b,c,d,e,f,g,h,3\n3,1,1,a,b,c,d,e,f,1\n3,1,a,b,c,d,e,f,g,3\n",
    "Wires",
    "rule",
  )
  .unwrap();
  let rules = vec![
    Rule::named("B3/S23").unwrap(),
    Rule::named("B36/S23").unwrap(),
    Rule::named("B2/S34H").unwrap(),
    Rule::named("B13/S0V").unwrap(),
    Rule::named("B03/S23").unwrap(),
    Rule::named("B0123478/S01234678").unwrap(),
    Rule::named("Hutton32b").unwrap(),
    Rule::named("Hutton32").unwrap(),
    table_rule,
  ];
  for rule in rules {
    let g = random(90, 60, rule.states(), 99);
    for (regime, gens) in [(Regime::PlainCells, 37u64), (Regime::SharedTile, 77)] {
      let want = host_run(&rule, &g, (5, -3), gens);
      let mut u = Universe::new(rule.clone(), gpu_config(regime)).unwrap();
      u.load(&Pattern::Cells(g.clone()), (5, -3)).unwrap();
      u.step(gens);
      assert_eq!(u.fingerprint(), want, "{} under {regime:?}", rule.name());
      // queries while the GPU holds the state
      assert_eq!(u.population(), want.population);
      let bb = u.bounding_box().unwrap();
      assert_eq!((bb.w as i64, bb.h as i64), (want.w, want.h));
    }
  }
}

/// A grid that grows: a glider gun under the plain kernel for long enough to regrow the grid.
#[test]
fn dense_grid_grows() {
  if !has_gpu() {
    return;
  }
  let rule = Rule::named("B3/S23").unwrap();
  let gun = ghl::io::read_rle("x = 36, y = 9, rule = B3/S23\n24bo$22bobo$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$10bo5bo7bo$11bo3bo$12b2o!\n").unwrap().0;
  let want = host_run(&rule, &gun, (0, 0), 3000);
  let mut u = Universe::new(rule, gpu_config(Regime::PlainCells)).unwrap();
  u.load(&Pattern::Cells(gun), (0, 0)).unwrap();
  u.step(3000);
  assert_eq!(u.fingerprint(), want);
}

/// The memo engine: the hit path with the host learning (Stage 2) and with the GPU's miss path
/// (Stage 3), on Hutton32b and Life.
#[test]
fn memo_engine_equals_the_host() {
  if !has_gpu() {
    return;
  }
  for (file, gens) in [("presets/hutton32b_8bit_counter.rle", 2048u64), ("misc/chaotic.rle", 1024), ("life/Unit-Life-Cell-512x512.rle", 512)] {
    let (g, rule) = load(file);
    let want = host_run(&rule, &g, (0, 0), gens);
    for gpu_miss in [false, true] {
      let c = Config { gpu_miss_path: gpu_miss, ..gpu_config(Regime::Memo) };
      let mut u = Universe::new(rule.clone(), c).unwrap();
      u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
      u.step(gens);
      assert_eq!(u.fingerprint(), want, "{file}: memo engine, GPU miss path {gpu_miss}");
      assert_eq!(u.population(), want.population);
      // the engine that ran is the one asked for
      let engines: Vec<ghl::EngineKind> = u.stats().engines.iter().map(|e| e.0).collect();
      let want_engine = if gpu_miss { ghl::EngineKind::GpuMemo } else { ghl::EngineKind::GpuMemoHost };
      assert!(engines.contains(&want_engine), "{file}: engines {engines:?}");
      if gpu_miss {
        assert!(!engines.contains(&ghl::EngineKind::GpuMemoHost), "{file}: the GPU miss path fell back to the host: {engines:?}");
      }
    }
  }
}

/// Overflows inside a burst: memo tables started small enough to fill while the grid is uploaded
/// and while a burst learns, and miss-path waves small enough to overflow. Every run must end in
/// the host's state with the GPU still running.
#[test]
fn memo_overflows_are_recovered() {
  if !has_gpu() {
    return;
  }
  for (file, gens) in [("misc/chaotic.rle", 1024u64), ("life/Unit-Life-Cell-512x512.rle", 512)] {
    let (g, rule) = load(file);
    let want = host_run(&rule, &g, (0, 0), gens);
    for gpu_miss in [false, true] {
      for (tables, wave) in [(Some((12u32, 9u32)), None), (None, Some(64u32)), (Some((12, 9)), Some(64))] {
        if !gpu_miss && wave.is_some() && tables.is_none() {
          continue;
        }
        let c = Config { gpu_miss_path: gpu_miss, gpu_table_log2: tables, gpu_wave_capacity: wave, ..gpu_config(Regime::Memo) };
        let mut u = Universe::new(rule.clone(), c).unwrap();
        u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
        u.step(gens);
        let what = format!("{file}: GPU miss path {gpu_miss}, tables {tables:?}, waves {wave:?}");
        let s = u.stats();
        assert_eq!(s.gpu_error, None, "{what}: the GPU stopped");
        assert_eq!(u.fingerprint(), want, "{what}");
        if gpu_miss {
          let engines: Vec<ghl::EngineKind> = s.engines.iter().map(|e| e.0).collect();
          assert!(!engines.contains(&ghl::EngineKind::GpuMemoHost), "{what}: the miss path fell back to the host: {engines:?}");
        }
      }
    }
  }
}

/// A sparse universe: copies far apart, so that most blocks of the ID grid are inactive.
#[test]
fn sparse_universe_runs_on_active_blocks() {
  if !has_gpu() {
    return;
  }
  let (g, rule) = load("misc/chaotic.rle");
  let mut cells = Vec::new();
  for (ox, oy) in [(0i64, 0i64), (3000, 200), (900, 2500)] {
    for y in 0..g.h {
      for x in 0..g.w {
        let c = g.get(x, y);
        if c != 0 {
          cells.push(((ox + x as i64, oy + y as i64), c));
        }
      }
    }
  }
  let mut h = Universe::new(rule.clone(), Config::cpu()).unwrap();
  h.set_cells(&cells);
  h.step(1024);
  for gpu_miss in [false, true] {
    let mut u = Universe::new(rule.clone(), Config { gpu_miss_path: gpu_miss, ..gpu_config(Regime::Memo) }).unwrap();
    u.set_cells(&cells);
    u.step(1024);
    assert_eq!(u.fingerprint(), h.fingerprint(), "GPU miss path {gpu_miss}");
    assert_eq!(u.population(), h.population());
  }
}

/// Algorithm 1 choosing per epoch (racing in the latency-bound regime) ends where the host does.
#[test]
fn scheduler_choice_equals_the_host() {
  if !has_gpu() {
    return;
  }
  let (g, rule) = load("presets/hutton32b_8bit_counter.rle");
  let want = host_run(&rule, &g, (100, 200), 5000);
  let c = Config { engines: Engines::Gpu, calibrate: false, ..Config::default() };
  let mut u = Universe::new(rule, c).unwrap();
  u.load(&Pattern::Cells(g), (100, 200)).unwrap();
  let mut left = 5000u64;
  while left > 0 {
    let r = u.step(left.min(333));
    left -= r.generations;
  }
  assert_eq!(u.fingerprint(), want);
  // edits between steps on a GPU-held state
  u.set_cells(&[((0, 0), 7)]);
  let mut one = [0u8];
  u.read_region(Rect::new(0, 0, 1, 1), &mut one);
  assert_eq!(one[0], 7);
}

/// A globally periodic universe on the GPU's ID grid is recognised and its periods skipped.
#[test]
fn memo_cycles_are_skipped() {
  if !has_gpu() {
    return;
  }
  let rule = Rule::named("B3/S23").unwrap();
  let mut cells = Vec::new();
  for i in 0..20i64 {
    for j in 0..20i64 {
      // a field of blinkers and blocks
      let (x, y) = (i * 40, j * 40);
      if (i + j) % 2 == 0 {
        cells.extend([((x, y), 1u8), ((x + 1, y), 1), ((x + 2, y), 1)]);
      } else {
        cells.extend([((x, y), 1u8), ((x + 1, y), 1), ((x, y + 1), 1), ((x + 1, y + 1), 1)]);
      }
    }
  }
  let c = Config { detect_cycles: true, ..gpu_config(Regime::Memo) };
  let mut u = Universe::new(rule.clone(), c).unwrap();
  u.set_cells(&cells);
  let pop = u.population();
  u.step(1 << 30);
  assert_eq!(u.population(), pop);
  assert!(u.stats().cycle.is_some(), "no cycle found");
  let mut h = Universe::new(rule, Config::cpu()).unwrap();
  h.set_cells(&cells);
  h.step(1 << 30);
  assert_eq!(u.fingerprint(), h.fingerprint());
}

/// The memo engine with its node table split across four shards (tables beyond one binding).
#[test]
fn sharded_memo_table_equals_the_host() {
  if !has_gpu() {
    return;
  }
  let (g, rule) = load("presets/hutton32b_8bit_counter.rle");
  let want = host_run(&rule, &g, (0, 0), 1024);
  for gpu_miss in [false, true] {
    let c = Config { gpu_miss_path: gpu_miss, gpu_table_shard_log2: Some(18), ..gpu_config(Regime::Memo) };
    let mut u = Universe::new(rule.clone(), c).unwrap();
    u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
    u.step(1024);
    assert_eq!(u.fingerprint(), want, "GPU miss path {gpu_miss}");
    assert_eq!(u.population(), want.population);
    match u.gpu_view() {
      Some(ghl::GpuView::Ids { nodes, .. }) => assert_eq!(nodes.len(), 4),
      other => panic!("expected an ID grid: {other:?}"),
    }
  }
}

/// The dense regime on a grid split across shards (forced small), growing through the host.
#[test]
fn sharded_dense_regime_equals_the_host() {
  if !has_gpu() {
    return;
  }
  let (g, rule) = load("misc/chaotic.rle");
  let want = host_run(&rule, &g, (0, 0), 700);
  let c = Config { gpu_grid_shard_words: Some(30_000), ..gpu_config(Regime::PlainCells) };
  let mut u = Universe::new(rule, c).unwrap();
  u.load(&Pattern::Cells(g), (0, 0)).unwrap();
  u.step(700);
  assert_eq!(u.population(), want.population);
  assert_eq!(u.fingerprint(), want);
}

/// Maps read from VRAM equal the host's for the same universe and generation: the IDs of the GPU's
/// grid, re-keyed through the tile contents, give the host's cells (roadmap Section 8.4).
#[test]
fn vram_maps_equal_the_host() {
  if !has_gpu() {
    return;
  }
  let (g, rule) = load("presets/hutton32b_8bit_counter.rle");
  let mut u = Universe::new(rule.clone(), gpu_config(Regime::Memo)).unwrap();
  u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
  u.step(512);
  let Some(ghl::GpuView::Ids { lt, x0, y0, nx, ny, .. }) = u.gpu_view() else { panic!("expected an ID grid") };
  let mut h = Universe::new(rule, Config::cpu()).unwrap();
  h.load(&Pattern::Cells(g), (0, 0)).unwrap();
  h.step(512);
  let obs = u.observer();
  let s = 1i64 << lt;
  let rect = Rect::new(x0, y0, nx as u64 * s as u64, ny as u64 * s as u64);
  let ids = obs.ids(rect, lt).wait();
  assert_eq!(ids.len(), (nx * ny) as usize);
  // expand a GPU ID through the GPU's tables, down to the base tiles' cells
  fn cells(obs: &ghl::Observer, level: u32, id: u32, out: &mut Vec<u8>, side: usize, x: usize, y: usize) {
    match obs.tile(level, id).wait().expect("the ID is in the tables") {
      ghl::inspect::Tile::Cells { side: ts, cells } => {
        for yy in 0..ts as usize {
          out[(y + yy) * side + x..(y + yy) * side + x + ts as usize].copy_from_slice(&cells[yy * ts as usize..(yy + 1) * ts as usize]);
        }
      }
      ghl::inspect::Tile::Node { children, .. } => {
        let half = 1usize << (level - 1);
        for (q, c) in children.iter().enumerate() {
          cells(obs, level - 1, *c, out, side, x + (q & 1) * half, y + (q >> 1) * half);
        }
      }
    }
  }
  let mut checked = 0;
  for (i, &id) in ids.iter().enumerate() {
    let (tx, ty) = ((i as u32 % nx) as i64, (i as u32 / nx) as i64);
    let mut got = vec![0u8; (s * s) as usize];
    cells(&obs, lt, id, &mut got, s as usize, 0, 0);
    let mut want = vec![0u8; (s * s) as usize];
    h.read_region(Rect::new(x0 + tx * s, y0 + ty * s, s as u64, s as u64), &mut want);
    assert_eq!(got, want, "tile ({tx}, {ty})");
    checked += (got.iter().any(|&c| c != 0)) as u32;
  }
  assert!(checked > 0);
}

/// A grid split across shards steps as one.
#[test]
fn sharded_grid_equals_one_binding() {
  if !has_gpu() {
    return;
  }
  let ctx = ghl::GpuContext::new().unwrap();
  for name in ["B3/S23", "Hutton32b"] {
    let rule = Rule::named(name).unwrap();
    let g = random(200, 150, rule.states(), 7);
    let src = ghl::gpu::kernels::rule_source(&rule);
    let words = (256 / 32 + 2) * (180 + 2) * rule.planes() as u64;
    let mut sh = ghl::gpu::shard::ShardedGrid::new(&ctx, &src, None, 256, 180, 0, 0, Some(&g.padded(20, 10, 256, 180)), words / 3 + 1).unwrap();
    assert_eq!(sh.shards(), 3);
    sh.step(&ctx, 25, 0);
    let got = sh.download(&ctx);
    let k = ghl::gpu::brute::DenseKernels::new(&ctx, &rule).unwrap();
    let mut one = ghl::gpu::brute::DenseGrid::new(&ctx, &k, 256, 180, 0, 0, Some(&g.padded(20, 10, 256, 180))).unwrap();
    one.step(&ctx, &k, 25, 0, false);
    assert_eq!(got, one.download(&ctx), "{name}");
  }
}

/// A device of the test's own making, shared with the library as a front end shares its own: the
/// device (for the test to lose) and the library's context on it, with the adapter's limits as
/// `limits` makes them; `None` on a machine with no GPU. wgpu's handler of uncaptured errors is
/// left as it is: it panics.
fn own_device(limits: impl FnOnce(wgpu::Limits) -> wgpu::Limits) -> Option<(wgpu::Device, ghl::GpuContext)> {
  let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
  desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
  let instance = wgpu::Instance::new(desc);
  let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).ok()?;
  let info = adapter.get_info();
  if info.device_type == wgpu::DeviceType::Cpu {
    return None;
  }
  let required_limits = limits(adapter.limits());
  let required_features = adapter.features() & wgpu::Features::PIPELINE_CACHE;
  let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("the test's"), required_features, required_limits, ..Default::default() })).ok()?;
  Some((device.clone(), ghl::GpuContext::from_device(device, queue, info)))
}

/// A context on a device that takes `groups` workgroups a dimension in a dispatch (a front end
/// hands in a device of its own making, with its limits); `None` on a machine with no GPU.
fn narrow_context(groups: u32) -> Option<ghl::GpuContext> {
  own_device(|l| wgpu::Limits { max_compute_workgroups_per_dimension: groups, ..l }).map(|d| d.1)
}

/// A test universe's GPU context and its device, for the test to lose: a device of the test's own
/// (a front end's, whose lost callback the library does not hear: it finds the loss out when a
/// read-back fails), or one the library made (whose callback it set).
fn lost_contexts() -> Vec<(&'static str, wgpu::Device, ghl::GpuContext)> {
  let mut out = Vec::new();
  if let Some((device, ctx)) = own_device(|l| l) {
    out.push(("a device of the test's own", device, ctx));
  }
  if let Ok(ctx) = ghl::GpuContext::new() {
    out.push(("a device the library made", ctx.device.clone(), ctx));
  }
  out
}

/// The generation a lost device took the universe back to, as its error says it.
fn went_back_to(e: &str) -> u64 {
  let at = e.find(" to ").unwrap_or_else(|| panic!("no generation went back to: {e}"));
  e[at + 4..].split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap()
}

/// A device lost under the GPU, which holds the state (the dense grid and the memo engine): no
/// panic, and the universe goes on on the host, from the last state the host held. Here that is
/// the snapshot's: the GPU took the state from the host there, and ran on alone. Snapshots and a
/// new GPU work as before.
#[test]
fn a_lost_device_leaves_the_universe_on_the_host() {
  let (g, rule) = load("presets/hutton32b_8bit_counter.rle");
  let mut ran = 0;
  for regime in [Regime::PlainCells, Regime::Memo] {
    for (whose, device, ctx) in lost_contexts() {
      let what = format!("{regime:?}, {whose}");
      let mut u = Universe::with_gpu(rule.clone(), gpu_config(regime), ctx.clone()).unwrap();
      u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
      u.step(544);
      let snap = u.snapshot();
      u.step(272);
      assert!(u.holder().on_gpu(), "{what}: held by {:?}", u.holder());
      device.destroy();
      if whose == "a device the library made" {
        // its lost callback (it comes when the device is polled) tells the library: the universe
        // is on the host before any step, whatever is read first
        let _ = device.poll(wgpu::PollType::Poll);
        assert!(ctx.is_lost(), "{what}: the lost callback did not come");
        assert_eq!((u.generation(), u.has_gpu()), (544, false), "{what}: read before any step");
      } else {
        // the library finds the loss out in the step, which ends at the generation the universe
        // went back to
        let rep = u.step(272);
        assert_eq!(rep.generation, 544, "{what}: the step that met the loss");
      }
      let e = u.gpu_error().unwrap_or_else(|| panic!("{what}: no error"));
      assert!(e.starts_with("the GPU device was lost"), "{what}: {e}");
      assert!(e.contains("from generation 816 to 544"), "{what}: {e}");
      assert_eq!(u.generation(), 544, "{what}");
      assert!(!u.has_gpu(), "{what}");
      assert!(ctx.is_lost(), "{what}");
      assert_eq!(u.holder(), ghl::EngineKind::Host, "{what}");
      assert_eq!(u.fingerprint(), host_run(&rule, &g, (0, 0), 544), "{what}: the state went back to");
      // on the host from there; a snapshot taken now, and the one taken before
      u.step(272);
      assert_eq!(u.fingerprint(), host_run(&rule, &g, (0, 0), 816), "{what}: on the host");
      let later = u.snapshot();
      u.restore(&snap).unwrap();
      assert_eq!((u.generation(), u.fingerprint()), (544, host_run(&rule, &g, (0, 0), 544)), "{what}: restored");
      u.restore(&later).unwrap();
      assert_eq!(u.generation(), 816, "{what}");
      // a new device, and the GPU holds the state again
      let core = ghl::GpuCore::new(ghl::GpuContext::new().unwrap(), &rule, &gpu_config(regime)).unwrap();
      u.attach_gpu(core);
      u.step(272);
      let s = u.stats();
      assert_eq!(s.gpu_error, None, "{what}: the new GPU stopped");
      assert!(u.holder().on_gpu(), "{what}: held by {:?} after a new GPU came", u.holder());
      assert_eq!(u.fingerprint(), host_run(&rule, &g, (0, 0), 1088), "{what}: with the new GPU");
      ran += 1;
    }
  }
  if ran == 0 {
    eprintln!("no GPU, skipping");
  }
}

/// A session whose device is lost while it plays at full speed: it plays on on the host from
/// the generation the universe went back to, its status says the GPU failed and why, frames keep
/// coming, and a new GPU attaches and plays.
#[test]
fn a_session_plays_on_when_its_device_is_lost() {
  use ghl::live::{GpuState, Session, SessionConfig, Speed, View};
  use std::time::{Duration, Instant};
  let (g, rule) = load("presets/hutton32b_8bit_counter.rle");
  for regime in [Regime::PlainCells, Regime::Memo] {
    let Some((device, ctx)) = own_device(|l| l) else {
      eprintln!("no GPU, skipping");
      return;
    };
    let mut u = Universe::with_gpu(rule.clone(), gpu_config(regime), ctx).unwrap();
    u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
    let b = u.bounding_box().unwrap();
    let s = Session::new(u, SessionConfig { view: View::cells(b.x - 8, b.y - 8, b.w as u32 + 16, b.h as u32 + 16), speed: Speed::Max, frame_interval: Duration::from_millis(2), ..Default::default() });
    s.play();
    // frames of the GPU's state first
    let t = Instant::now();
    let last_gpu = loop {
      let f = s.frame();
      if f.holder.on_gpu() && f.generation >= 2048 {
        break f.generation;
      }
      assert!(t.elapsed() < Duration::from_secs(60), "{regime:?}: no frame of the GPU's state at 2048 generations");
      std::thread::sleep(Duration::from_millis(2));
    };
    device.destroy();
    let t = Instant::now();
    let e = loop {
      if let GpuState::Failed(e) = s.status().gpu {
        break e;
      }
      assert!(t.elapsed() < Duration::from_secs(10), "{regime:?}: the session did not see the loss");
      std::thread::sleep(Duration::from_millis(2));
    };
    assert!(e.starts_with("the GPU device was lost"), "{regime:?}: {e}");
    let back = if e.contains("went back") { went_back_to(&e) } else { last_gpu };
    // frames keep coming, from the host, on from the generation the universe went back to
    let (mut seq, mut frames, mut gens) = (s.frame().seq, 0, Vec::new());
    let t = Instant::now();
    while t.elapsed() < Duration::from_millis(500) {
      if let Some(f) = s.frame_after(seq, Duration::from_millis(250)) {
        seq = f.seq;
        frames += 1;
        assert!(!f.holder.on_gpu(), "{regime:?}: a frame of the GPU's state after the loss");
        gens.push(f.generation);
      }
    }
    assert!(frames >= 10, "{regime:?}: {frames} frames in half a second after the loss");
    assert!(gens.windows(2).all(|w| w[0] <= w[1]) && gens[0] >= back, "{regime:?}: went back to {back}, then frames of {:?}..", &gens[..gens.len().min(8)]);
    s.pause();
    s.settle();
    let (at, fp, has) = s.with(|u| (u.generation(), u.fingerprint(), u.has_gpu()));
    assert!(!has, "{regime:?}");
    assert_eq!(fp, host_run(&rule, &g, (0, 0), at), "{regime:?}: the session's state at generation {at}");
    // a new GPU, from the library's own device and the kernel cache
    s.play();
    let t = Instant::now();
    s.attach_gpu(None);
    let state = loop {
      match s.status().gpu {
        GpuState::Compiling => std::thread::sleep(Duration::from_millis(1)),
        other => break other,
      }
      assert!(t.elapsed() < Duration::from_secs(300), "{regime:?}: the kernels never got ready");
    };
    assert!(matches!(state, GpuState::Ready { .. }), "{regime:?}: {state:?}");
    eprintln!("{regime:?}: went back to generation {back} (the last frame of the GPU's state {last_gpu}); a new GPU ready in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let seq = s.frame().seq;
    let t = Instant::now();
    while !s.frame_after(seq, Duration::from_millis(250)).is_some_and(|f| f.holder.on_gpu()) {
      assert!(t.elapsed() < Duration::from_secs(10), "{regime:?}: no frame of the new GPU's state");
    }
    s.pause();
    s.settle();
    let (at, fp, has) = s.with(|u| (u.generation(), u.fingerprint(), u.has_gpu()));
    assert!(has, "{regime:?}");
    assert_eq!(fp, host_run(&rule, &g, (0, 0), at), "{regime:?}: the state with the new GPU at generation {at}");
  }
}

/// No dispatch is larger than the device takes. A device of 65,535 workgroups a dimension is
/// passed by a huge universe only: waves of 2^19 windows made the miss path's atlas 65,536
/// workgroups tall, and wgpu refused the dispatch (`a_huge_universe_runs_in_the_memo_regime`). A
/// device of 256 is passed by these patterns: waves of 2^14 windows are 512 workgroups down the
/// atlas as it was laid out, and every kernel that is indexed along one axis runs folded into rows.
#[test]
fn dispatches_keep_to_the_devices_limit() {
  let Some(ctx) = narrow_context(256) else {
    eprintln!("no GPU, skipping");
    return;
  };
  assert_eq!(ctx.max_groups(), 256);
  let (mut dense, mut refused) = (0, 0);
  for (file, gens) in [("misc/chaotic.rle", 1024u64), ("life/Unit-Life-Cell-512x512.rle", 512)] {
    let (g, rule) = load(file);
    let want = host_run(&rule, &g, (0, 0), gens);
    for gpu_miss in [false, true] {
      let c = Config { gpu_miss_path: gpu_miss, gpu_wave_capacity: Some(1 << 14), ..gpu_config(Regime::Memo) };
      let mut u = Universe::with_gpu(rule.clone(), c, ctx.clone()).unwrap();
      u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
      u.step(gens);
      let what = format!("{file}: memo engine, GPU miss path {gpu_miss}");
      let s = u.stats();
      assert_eq!(s.gpu_error, None, "{what}: the GPU stopped");
      assert_eq!(u.fingerprint(), want, "{what}");
      let engines: Vec<ghl::EngineKind> = s.engines.iter().map(|e| e.0).collect();
      if gpu_miss {
        assert_eq!(engines, [ghl::EngineKind::GpuMemo], "{what}: the miss path fell back to the host");
      }
    }
    // the dense grid's kernels, with its tiles scattered and gathered in folded dispatches. A grid
    // taller or wider than one dispatch covers (8 rows a workgroup) is refused and the host runs
    // the universe: the first pattern's grid is, at 2,244 rows
    for (regime, engine) in [(Regime::PlainCells, ghl::EngineKind::GpuPlain), (Regime::SharedTile, ghl::EngineKind::GpuSharedTile)] {
      let mut u = Universe::with_gpu(rule.clone(), gpu_config(regime), ctx.clone()).unwrap();
      u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
      u.step(gens);
      let s = u.stats();
      let engines: Vec<ghl::EngineKind> = s.engines.iter().map(|e| e.0).collect();
      assert_eq!(u.fingerprint(), want, "{file}: {regime:?}");
      match s.gpu_error {
        None => {
          assert_eq!(engines, [engine], "{file}: {regime:?}");
          dense += 1;
        }
        Some(e) => {
          assert!(e.contains("more than one dispatch"), "{file}: {regime:?}: the GPU stopped: {e}");
          assert_eq!(engines, [ghl::EngineKind::Host], "{file}: {regime:?}");
          refused += 1;
        }
      }
    }
  }
  assert_eq!((dense, refused), (2, 2), "dense grids run on the GPU, and refused");
  // a grid taller than one dispatch covers (8 rows a workgroup) is refused, not dispatched
  let rule = Rule::named("B3/S23").unwrap();
  let k = ghl::gpu::brute::DenseKernels::new(&ctx, &rule).unwrap();
  assert!(ghl::gpu::brute::DenseGrid::new(&ctx, &k, 64, 8 * 256 - 2, 0, 0, None).is_ok());
  assert!(ghl::gpu::brute::DenseGrid::new(&ctx, &k, 64, 8 * 256 - 1, 0, 0, None).is_err());
}

/// The universe that passed the limit of a device as they come, 30,720 cells a side: its misses
/// grow the miss path's waves to 2^20 windows, and at 2^19 the atlas was 65,536 workgroups tall
/// (ignored: a quarter of a minute, with large buffers on the GPU).
#[test]
#[ignore]
fn a_huge_universe_runs_in_the_memo_regime() {
  if !has_gpu() {
    return;
  }
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../research/patterns/life/metapixel-galaxy.mc");
  let loaded = Pattern::load(path.to_str().unwrap()).unwrap();
  let rule = Rule::named("B3/S23").unwrap();
  let mut host = Universe::new(rule.clone(), Config::cpu()).unwrap();
  host.load(&loaded.pattern, (0, 0)).unwrap();
  host.step(1024);
  let mut u = Universe::new(rule, gpu_config(Regime::Memo)).unwrap();
  u.load(&loaded.pattern, (0, 0)).unwrap();
  u.step(1024);
  let s = u.stats();
  assert_eq!(s.gpu_error, None, "the GPU stopped");
  assert!(s.engines.iter().any(|e| e.0 == ghl::EngineKind::GpuMemo), "engines {:?}", s.engines.iter().map(|e| e.0).collect::<Vec<_>>());
  assert_eq!(u.fingerprint(), host.fingerprint());
}
