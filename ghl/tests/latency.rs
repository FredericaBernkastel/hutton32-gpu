//! What a person at a front end waits for, in time: keys, strokes, frames, pauses, rewinds, a
//! change of speed, a relaunch. Ignored by default, since times are only meaningful on a machine
//! that does nothing else, and to be run one test at a time:
//!
//!     cargo test -p ghl --release --test latency -- --ignored --test-threads=1 --nocapture
//!
//! The bounds are a few times what the evaluation machine (four cores, RTX 5060 Ti) measures, so
//! that they catch a slowdown of a kind (a state carried between engines every frame, a memo
//! thrown away, a wait on a timer tick) and not the machine's noise. `GHL_LATENCY_SLACK=3` widens
//! every bound threefold for a slower or busier machine. `examples/uibench.rs` prints the same
//! measures for any pattern.

#[path = "support/drive.rs"]
mod drive;

use std::{
  path::PathBuf,
  time::{Duration, Instant},
};

use ghl::{
  live::{Session, SessionConfig, Speed, View},
  Config, Grid, Pattern, Regime, Rule, Universe,
};

/// `ms` milliseconds, times the slack of this machine.
fn ms(ms: f64) -> f64 {
  let slack: f64 = std::env::var("GHL_LATENCY_SLACK").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
  ms * 1e-3 * slack
}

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

fn file(rel: &str) -> Option<(Grid, Rule)> {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../research/patterns").join(rel);
  let (g, rule) = ghl::io::read_rle(&std::fs::read_to_string(path).ok()?).ok()?;
  Some((g, Rule::named(if rule.is_empty() { "Hutton32b" } else { &rule }).ok()?))
}

/// Universes whose generation takes well under a millisecond here: a soup of Life, a soup of
/// 32 states, a circuit that computes, a circuit that counts.
fn cases() -> Vec<(String, Rule, Grid)> {
  let mut out = vec![("a soup of Life, 512 x 512".to_string(), Rule::named("B3/S23").unwrap(), soup(512, 512, 2, 1)), ("a soup of Hutton32b, 256 x 256".to_string(), Rule::named("Hutton32b").unwrap(), soup(256, 256, 32, 2))];
  for rel in ["misc/squares.rle", "presets/hutton32b_8bit_counter.rle"] {
    if let Some((g, rule)) = file(rel) {
      out.push((rel.to_string(), rule, g));
    }
  }
  out
}

fn session(rule: &Rule, g: &Grid, config: Config, interval: Duration) -> Session {
  let mut u = Universe::new(rule.clone(), config).unwrap();
  u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
  let view = View::cells((g.w as i64 - 512) / 2, (g.h as i64 - 512) / 2, 512, 512);
  let s = Session::new(u, SessionConfig { view, frame_interval: interval, ..Default::default() });
  s.settle();
  s
}

/// A generation per key and a cell per stroke are on the screen within a frame of a 500 Hz display.
#[test]
#[ignore]
fn keys_and_strokes_are_answered_within_a_frame() {
  for (name, rule, g) in cases() {
    let s = session(&rule, &g, Config::default(), Duration::from_millis(2));
    // the first step loads the engine of plain cells: not a key's time
    s.step(1);
    s.settle();
    let key = drive::key_steps(&s, 200);
    let edit = drive::edits(&s, 200);
    println!("{name}: key step {} ms, edit {} ms (median / p99 / max)", key.ms(), edit.ms());
    assert!(key.median < ms(1.5) && key.p99 < ms(6.0), "{name}: a key step took {} ms", key.ms());
    assert!(edit.median < ms(1.5) && edit.p99 < ms(6.0), "{name}: an edit took {} ms", edit.ms());
    // and steps after edits cost what steps cost: an edit does not load the state anew
    let after = drive::key_steps(&s, 100);
    assert!(after.median < key.median * 2.0 + ms(0.3), "{name}: a key step after edits took {} ms, before them {} ms", after.ms(), key.ms());
    // a tick of the counter (272 generations) by a key, to the frame of its last generation (not
    // asserted: its time is the engine's)
    let tick = drive::steps(&s, 50, 272);
    println!("{name}: a step of 272 generations {} ms", tick.ms());
  }
}

/// What a run at full speed on a display of 500 frames a second is held to: frames a second, and
/// the 99th percentile and the longest of the gaps between two frames in milliseconds. Plain
/// cells, the GPU and the recursion keep to a frame and to the pause of a race: the recursion's
/// strides of 2^30 generations change its step without going over its memo, and reclaim the memo
/// in parts between strides.
fn bounds() -> (f64, f64, f64) {
  (300.0, 12.0, 60.0)
}

/// At full speed a 500 Hz display gets a frame every 2 ms, and no frame comes much late: the
/// engine of the last duel is stayed with, and nothing is carried between engines for a frame.
#[test]
#[ignore]
fn a_500_hz_display_gets_its_frames() {
  for (name, rule, g) in cases() {
    let s = session(&rule, &g, Config::default(), Duration::from_millis(2));
    drive::play(&s, Speed::Max, Duration::from_millis(2), 0.5);
    let p = drive::play(&s, Speed::Max, Duration::from_millis(2), 5.0);
    println!("{name}: {:.0} frames/s, {:.3e} generations/s by {:?}; frame gaps {} ms; frames cut in {} ms", p.fps(), p.rate(), p.engine, p.gaps.ms(), p.render.ms());
    let (frames, p99, max) = bounds();
    assert!(p.fps() > frames / ms(1000.0), "{name}: {:.0} frames a second", p.fps());
    assert!(p.gaps.median < ms(3.0), "{name}: every other frame came {:.2} ms after the one before", p.gaps.median * 1e3);
    assert!(p.gaps.p99 < ms(p99), "{name}: one frame in a hundred came {:.2} ms after the one before", p.gaps.p99 * 1e3);
    assert!(p.gaps.max < ms(max), "{name}: a frame came {:.2} ms after the one before", p.gaps.max * 1e3);
    assert!(p.render.median < ms(0.5), "{name}: a frame of 512 x 512 cells took {:.3} ms to cut", p.render.median * 1e3);
    assert!(p.generations > 0);
  }
}

/// The recursion alone, at strides of 2^30 generations on a settled soup and on the counter: the
/// frames come as they do from every engine (its step changes without a pass over its memo).
#[test]
#[ignore]
fn the_recursion_alone_gets_its_frames() {
  for (name, rule, g) in cases().into_iter().filter(|c| c.0.contains("soup") || c.0.contains("counter")) {
    let s = session(&rule, &g, Config { regime: Some(Regime::HostRecursion), ..Config::default() }, Duration::from_millis(2));
    drive::play(&s, Speed::Max, Duration::from_millis(2), 0.5);
    let p = drive::play(&s, Speed::Max, Duration::from_millis(2), 5.0);
    println!("{name}, the recursion alone: {:.0} frames/s, {:.3e} generations/s; frame gaps {} ms; frames cut in {} ms", p.fps(), p.rate(), p.gaps.ms(), p.render.ms());
    let (frames, p99, max) = bounds();
    assert!(p.fps() > frames / ms(1000.0), "{name}: {:.0} frames a second", p.fps());
    assert!(p.gaps.p99 < ms(p99), "{name}: one frame in a hundred came {:.2} ms after the one before", p.gaps.p99 * 1e3);
    assert!(p.gaps.max < ms(max), "{name}: a frame came {:.2} ms after the one before", p.gaps.max * 1e3);
    assert!(p.generations > 0);
  }
}

/// The recursion's memo is reclaimed while the display plays, with a limit far below what its
/// strides create (a reclaim begins at an eighth of it, every few hundred milliseconds here): no
/// frame waits for a pass over the memo.
#[test]
#[ignore]
fn a_reclaimed_memo_holds_no_frame_up() {
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(512, 512, 2, 1);
  // (the recursion alone: the memo is what this measures, not the engines' races)
  let config = Config { host_memory_limit: 64 << 20, regime: Some(Regime::HostRecursion), ..Config::default() };
  let s = session(&rule, &g, config, Duration::from_millis(2));
  drive::play(&s, Speed::Max, Duration::from_millis(2), 0.5);
  let before = s.with(|u| u.stats().reclaims_in_parts);
  let p = drive::play(&s, Speed::Max, Duration::from_millis(2), 5.0);
  let parts = s.with(|u| u.stats().reclaims_in_parts) - before;
  println!("a soup of Life, 512 x 512, memo limit 64 MB: {:.0} frames/s, {:.3e} generations/s by {:?}; frame gaps {} ms; {parts} reclaims in parts", p.fps(), p.rate(), p.engine, p.gaps.ms());
  let (frames, p99, max) = bounds();
  assert!(parts >= 3, "{parts} reclaims in parts in five seconds");
  assert!(p.fps() > frames / ms(1000.0), "{:.0} frames a second", p.fps());
  assert!(p.gaps.p99 < ms(p99), "one frame in a hundred came {:.2} ms after the one before", p.gaps.p99 * 1e3);
  assert!(p.gaps.max < ms(max), "a frame came {:.2} ms after the one before", p.gaps.max * 1e3);
  assert!(p.generations > 0);
}

/// A reclaim in parts holds no longer than its slice, however large the memo: the memo of a soup
/// stepped far enough to hold millions of nodes is reclaimed at once, then in slices of a quarter
/// of a millisecond, and the engine comes out the same. (A reclaim's work is that of what it keeps
/// and a bit per node it drops: a couple of milliseconds here.)
#[test]
#[ignore]
fn a_reclaim_in_parts_keeps_to_its_slice() {
  use ghl::cpu::{reclaim::Job, Engine};
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(1024, 1024, 2, 3);
  let build = || {
    let mut e = Engine::new(&rule, 4, 8);
    let (mut id, mut level) = e.from_grid(&g);
    let (mut x, mut y) = (0, 0);
    // (each step leaves the nodes of the states before it in the memo)
    for _ in 0..12 {
      (id, level, x, y) = e.step_root_fast(id, level, x, y, 0).expect("no node budget");
    }
    (e, id, level)
  };
  let (mut whole, root, level) = build();
  let nodes = whole.total_nodes();
  let bytes = whole.memory_bytes();
  let t = Instant::now();
  let (map, stats) = ghl::cpu::reclaim(&mut whole, &[(level, root)], true);
  let at_once = t.elapsed();
  let kept = whole.expand(map.node(level, root), level);
  let (mut parts, root, level) = build();
  let slice = Duration::from_micros(250);
  let (mut turns, mut longest, mut total) = (0, Duration::ZERO, Duration::ZERO);
  let mut job = Job::new(&parts, &[(level, root)], true, false);
  let done = loop {
    let t = Instant::now();
    let out = job.run(&mut parts, Some(t + slice));
    let spent = t.elapsed();
    turns += 1;
    longest = longest.max(spent);
    total += spent;
    if let Some(out) = out {
      break out;
    }
  };
  println!("a memo of {nodes} nodes ({} bytes): {} nodes kept; at once {:.1} ms; in {turns} turns of {:.2} ms at the longest, {:.1} ms in all", bytes, stats.nodes_after, at_once.as_secs_f64() * 1e3, longest.as_secs_f64() * 1e3, total.as_secs_f64() * 1e3);
  assert_eq!(done.1.nodes_after, stats.nodes_after);
  assert_eq!(parts.expand(done.0.node(level, root), level), kept, "the engine after a reclaim in parts holds the same universe");
  assert!(turns >= 4, "{nodes} nodes in {turns} turns");
  assert!(longest.as_secs_f64() < slice.as_secs_f64() + ms(1.5), "a turn took {:.2} ms for a slice of {:?}", longest.as_secs_f64() * 1e3, slice);
}

/// A soup of Life played by the recursion at full speed, its memo growing by millions of nodes a
/// second and reclaimed when it is full, at the memory limit as it is and at 1 GB: no frame comes
/// more than 20 ms after the one before (the UI's `run.max-memo`). The memo's tables are doubled
/// ahead of need in parts between strides, and a reclaim keeps what the last stride made, which
/// the next asks for again.
#[test]
#[ignore]
fn a_growing_memo_holds_no_frame_up() {
  let rule = Rule::named("B3/S23").unwrap();
  for (name, g) in [("a soup of Life, 512 x 512", soup(512, 512, 2, 1)), ("a soup of Life, 2560 x 1440", soup(2560, 1440, 2, 0x5EED))] {
    for limit in [None, Some(1u64 << 30)] {
      let config = Config { regime: Some(Regime::HostRecursion), host_memory_limit: limit.unwrap_or(Config::default().host_memory_limit), ..Config::default() };
      let s = session(&rule, &g, config, Duration::from_millis(2));
      // settled: two strides of 2^30 generations behind it (the first of the large soup take seconds)
      let t = Instant::now();
      while s.frame().generation < 1 << 31 && t.elapsed() < Duration::from_secs(60) {
        drive::play(&s, Speed::Max, Duration::from_millis(2), 0.5);
      }
      let before = s.with(|u| u.stats().reclaims);
      let p = drive::play(&s, Speed::Max, Duration::from_millis(2), 15.0);
      let reclaims = s.with(|u| u.stats().reclaims) - before;
      let what = format!("{name}, {}", limit.map_or("the memory limit as it is".to_string(), |l| format!("a memory limit of {} MB", l >> 20)));
      println!("{what}: {:.0} frames/s, {:.3e} generations/s; frame gaps {} ms; {reclaims} reclaims", p.fps(), p.rate(), p.gaps.ms());
      assert!(p.fps() > 300.0 / ms(1000.0), "{what}: {:.0} frames a second", p.fps());
      assert!(p.gaps.max < ms(20.0), "{what}: a frame came {:.2} ms after the one before", p.gaps.max * 1e3);
      if limit.is_some() {
        assert!(reclaims >= 3, "{what}: {reclaims} reclaims in fifteen seconds");
      }
    }
  }
}

/// While it plays, the engine stayed with is raced again, the GPU from its own grid, in the
/// background: a race's own work holds a stride up for its slice ([`ghl::CHASE_SLICE`], a
/// millisecond) and what cannot be cut in slices, twice the slice at most, and the frames come as
/// they come without races.
#[test]
#[ignore]
fn races_hold_no_frame_up() {
  for (name, rule, g) in cases() {
    for gpu in [false, true] {
      let s = session(&rule, &g, Config::default(), Duration::from_millis(2));
      #[cfg(feature = "gpu")]
      if gpu {
        s.attach_gpu(None);
        let t = Instant::now();
        while matches!(s.status().gpu, ghl::live::GpuState::Compiling) && t.elapsed() < Duration::from_secs(180) {
          std::thread::sleep(Duration::from_millis(20));
        }
        if !matches!(s.status().gpu, ghl::live::GpuState::Ready { .. }) {
          println!("{name}: no GPU ({:?})", s.status().gpu);
          continue;
        }
      }
      #[cfg(not(feature = "gpu"))]
      if gpu {
        continue;
      }
      drive::play(&s, Speed::Max, Duration::from_millis(2), 0.5);
      // seven seconds: the first winner's second, then two and four
      let p = drive::play(&s, Speed::Max, Duration::from_millis(2), 7.0);
      let races = s.status().races;
      println!("{name}{}: {:.0} frames/s, {:.3e} generations/s by {:?}; frame gaps {} ms; {races:?}", if gpu { ", with the GPU" } else { "" }, p.fps(), p.rate(), p.engine, p.gaps.ms());
      assert!(races.held + races.not_held >= 1 || p.engine == Some(ghl::EngineKind::Host), "{name}: no engine was raced again in seven seconds: {races:?}");
      assert!(races.longest_hold.as_secs_f64() < ms(2.0 * ghl::CHASE_SLICE.as_secs_f64() * 1e3), "{name}: a race held a stride up for {:?}", races.longest_hold);
      let (_, p99, max) = bounds();
      assert!(p.gaps.p99 < ms(p99) && p.gaps.max < ms(max), "{name}: frames came {} ms after the one before (median / p99 / max); {races:?}", p.gaps.ms());
    }
  }
}

/// A paced session keeps its pace to the generation, and its frames come evenly.
#[test]
#[ignore]
fn a_pace_is_kept() {
  for (name, rule, g) in cases() {
    let s = session(&rule, &g, Config::default(), Duration::from_micros(16_667));
    for (rate, frames) in [(10.0, 10.0), (60.0, 60.0), (1000.0, 62.5)] {
      drive::play(&s, Speed::PerSecond(rate), Duration::from_micros(16_667), 0.3);
      let p = drive::play(&s, Speed::PerSecond(rate), Duration::from_micros(16_667), 3.0);
      println!("{name}: asked {rate} generations/s: {:.2} generations/s, {:.1} frames/s; frame gaps {} ms", p.rate(), p.fps(), p.gaps.ms());
      assert!((p.rate() / rate - 1.0).abs() < 0.03, "{name}: {:.2} generations a second for {rate}", p.rate());
      assert!((p.fps() / frames - 1.0).abs() < 0.05, "{name}: {:.1} frames a second for {frames}", p.fps());
      assert!(p.gaps.p99 < 1.0 / frames + ms(3.0), "{name} at {rate}/s: one frame in a hundred came {:.2} ms after the one before", p.gaps.p99 * 1e3);
    }
  }
}

/// The speed changes while the session plays, within a frame or two.
#[test]
#[ignore]
fn the_speed_changes_while_it_plays() {
  for (name, rule, g) in cases() {
    let s = session(&rule, &g, Config::default(), Duration::from_micros(16_667));
    drive::play(&s, Speed::PerSecond(30.0), Duration::from_micros(16_667), 0.5);
    for speed in [Speed::PerSecond(240.0), Speed::Max, Speed::PerSecond(60.0), Speed::Stride(6), Speed::PerSecond(1.0)] {
      let t = Instant::now();
      s.set_speed(speed);
      s.settle();
      let took = t.elapsed().as_secs_f64();
      assert_eq!(s.status().speed, speed);
      // (counted from here: the strides of the speed before that were under way are not this one's)
      let before = s.status().generation;
      assert!(took < ms(40.0), "{name}: {speed:?} was in force after {:.2} ms", took * 1e3);
      std::thread::sleep(Duration::from_millis(400));
      let ran = s.status().generation - before;
      println!("{name}: {speed:?}: in force after {:.2} ms; {ran} generations in the next 0.4 s", took * 1e3);
      match speed {
        Speed::PerSecond(r) if r >= 10.0 => assert!((ran as f64 / (0.4 * r) - 1.0).abs() < 0.15, "{name}: {ran} generations in 0.4 s at {r} a second"),
        Speed::PerSecond(_) => assert!(ran <= 2),
        Speed::Stride(k) => assert!(ran >= 10 << k && ran % (1 << k) == 0, "{name}: {ran} generations in strides of {}", 1u64 << k),
        Speed::Max => assert!(ran > 100, "{name}: {ran} generations in 0.4 s at full speed"),
      }
    }
  }
}

/// A pause stops a session within a few milliseconds, whatever stride it is in.
#[test]
#[ignore]
fn a_pause_never_waits_for_a_stride() {
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(2048, 2048, 2, 5);
  for only in [None, Some(Regime::HostRecursion), Some(Regime::PlainCells)] {
    let s = session(&rule, &g, Config { regime: only, ..Config::default() }, Duration::from_millis(2));
    let mut worst = 0.0f64;
    for speed in [Speed::Max, Speed::Stride(30), Speed::PerSecond(1e6)] {
      for wait in [3u64, 40, 150] {
        s.set_speed(speed);
        s.play();
        std::thread::sleep(Duration::from_millis(wait));
        let dt = drive::pause(&s);
        worst = worst.max(dt);
        assert!(dt < ms(60.0), "{only:?}, {speed:?}: a pause took {:.2} ms", dt * 1e3);
      }
    }
    println!("a soup of 2048 x 2048, engines {only:?}: the slowest of nine pauses took {:.2} ms", worst * 1e3);
  }
}

/// A pause stops a long step where it is, as fast as it stops a run: a step of 2^40 generations
/// paused after 50 ms stays at the generation it reached, with nothing left of it to run. A
/// fresh soup, whose first strides the recursion takes seconds over.
#[test]
#[ignore]
fn a_pause_stops_a_long_step() {
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(2048, 2048, 2, 5);
  for (name, config) in [
    ("Config::cpu()", Config::cpu()),
    ("the recursion alone", Config { regime: Some(Regime::HostRecursion), ..Config::cpu() }),
    ("plain cells alone", Config { regime: Some(Regime::PlainCells), ..Config::cpu() }),
  ] {
    let s = session(&rule, &g, config, Duration::from_millis(2));
    let start = s.status().generation;
    s.step(1 << 40);
    std::thread::sleep(Duration::from_millis(50));
    // (the status follows the step stride by stride)
    assert!(s.status().pending_steps > 0, "{name}: no step under way 50 ms after it was asked for: {:?}", s.status());
    // from the pause to the frame of the generation the step stopped at (a settle alone would
    // wait for the step's end, were what is left of it not dropped)
    let t = Instant::now();
    s.pause();
    while s.status().pending_steps > 0 {
      assert!(t.elapsed() < Duration::from_secs(1), "{name}: steps left a second after a pause: {:?}", s.status());
      std::thread::sleep(Duration::from_micros(200));
    }
    s.settle();
    let dt = t.elapsed().as_secs_f64();
    let st = s.status();
    let f = s.frame();
    println!(
      "a soup of 2048 x 2048, {name}: a step of 2^40 generations paused after 50 ms at generation {} ({} run); its frame {:.2} ms after the pause",
      st.generation,
      st.generation - start,
      dt * 1e3
    );
    assert_eq!(st.pending_steps, 0, "{name}: steps left after a pause");
    assert!(st.generation < start + (1 << 40), "{name}: the step ran to its end ({}) in 50 ms", st.generation);
    assert_eq!(f.generation, st.generation, "{name}: the frame after the pause");
    // paused means paused: the step does not go on
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(s.status().generation, st.generation, "{name}: the step went on after the pause");
    assert_eq!(s.frame().generation, st.generation, "{name}: a frame of the step went out after the pause");
    assert!(dt < ms(60.0), "{name}: a pause of a long step took {:.2} ms", dt * 1e3);
  }
}

/// A long step on a 500 Hz display gets its frames as a run at full speed does, a moved view is
/// shown as while it plays, and its status follows it: plain cells alone, whose step of 2^40
/// generations runs as long as the test looks. Then a step to a generation far ahead by the
/// recursion alone, whose strides grow up to what is left: it ends there exactly, with frames on
/// the way.
#[test]
#[ignore]
fn a_long_step_shows_how_far_it_is() {
  for (name, rule, g) in cases() {
    let s = session(&rule, &g, Config { regime: Some(Regime::PlainCells), ..Config::default() }, Duration::from_millis(2));
    s.step(1 << 40);
    std::thread::sleep(Duration::from_millis(500));
    let (g0, p0) = (s.status().generation, s.status().pending_steps);
    let mut last = s.frame();
    let first = last.clone();
    let mut gaps = Vec::new();
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(3) {
      let Some(f) = s.frame_after(last.seq, Duration::from_millis(100)) else { continue };
      if f.seq == last.seq + 1 {
        gaps.push(f.at.duration_since(last.at).as_secs_f64());
      }
      assert!(f.generation >= last.generation, "{name}: frame at generation {} after one at {}", f.generation, last.generation);
      last = f;
    }
    let fps = (last.seq - first.seq) as f64 / last.at.duration_since(first.at).as_secs_f64();
    let st = s.status();
    assert!(
      st.generation > g0 && st.pending_steps < p0 && st.pending_steps + st.generation == g0 + p0,
      "{name}: the status of a long step: {st:?}, 3 s before at {g0} with {p0} left"
    );
    let gaps = drive::Dist::of(gaps);
    // views moved while it steps (drive::pans settles at its end, which a step of 2^40 never does)
    let home = s.frame().view;
    let mut pans = Vec::new();
    for i in 0..100 {
      let before = s.frame();
      let v = View { x: home.x + 8 * ((i as i64 % 9) - 4), y: home.y + 8 * ((i as i64 % 5) - 2), ..home };
      if v == before.view {
        continue;
      }
      let t = Instant::now();
      s.set_view(v);
      drive::frame_when(&s, before.seq, |f| f.view == v);
      pans.push(t.elapsed().as_secs_f64());
    }
    let pan = drive::Dist::of(pans);
    let pause = drive::pause(&s);
    println!(
      "{name}, plain cells alone: a step of 2^40 generations at {:.0} frames/s, {:.3e} generations/s; frame gaps {} ms; a moved view shown after {} ms; paused in {:.2} ms",
      fps,
      (st.generation - g0) as f64 / 3.0,
      gaps.ms(),
      pan.ms(),
      pause * 1e3
    );
    let (frames, p99, max) = bounds();
    assert!(fps > frames && gaps.p99 < ms(p99) && gaps.max < ms(max), "{name}: frames of a long step at {fps:.0} a second, gaps {} ms", gaps.ms());
    assert!(pan.median < ms(6.0) && pan.p99 < ms(60.0), "{name}: a moved view during a long step took {} ms", pan.ms());
    assert!(pause < ms(60.0), "{name}: a pause of a long step took {:.2} ms", pause * 1e3);
    // the recursion alone, to a generation far ahead (not squares.rle, which grows without
    // settling: plain cells run it faster than the recursion, whose steps cross nothing there)
    if name.contains("squares") {
      continue;
    }
    let s = session(&rule, &g, Config { regime: Some(Regime::HostRecursion), ..Config::default() }, Duration::from_millis(2));
    let target = (1u64 << 50) + 272;
    let t = Instant::now();
    s.step(target);
    let mut seq = s.frame().seq;
    let mut on_the_way = 0;
    loop {
      if let Some(f) = s.frame_after(seq, Duration::from_millis(100)) {
        seq = f.seq;
        if f.generation == target {
          break;
        }
        on_the_way += 1;
      }
      assert!(t.elapsed() < Duration::from_secs(60), "{name}: a step to 2^50 + 272 is at {:?} after a minute", s.status());
    }
    let took = t.elapsed().as_secs_f64();
    // (the status is refreshed just after the frame goes out)
    s.settle();
    let st = s.status();
    assert!(st.generation == target && st.pending_steps == 0, "{name}: {st:?}");
    println!("{name}, the recursion alone: a step to generation 2^50 + 272 in {took:.3} s, {on_the_way} frames on the way");
  }
}

/// A rewind is on the screen within a frame or two, and the run after it is at least as fast as
/// the run before: what the recursion learned is still there.
#[test]
#[ignore]
fn a_rewind_is_instant_and_keeps_what_was_learned() {
  let Some((g, rule)) = file("presets/hutton32b_8bit_counter.rle") else { return };
  // the recursion alone, so that the pace is the memo's
  let s = session(&rule, &g, Config { regime: Some(Regime::HostRecursion), ..Config::default() }, Duration::from_millis(4));
  let first = drive::play(&s, Speed::Stride(10), Duration::from_millis(4), 1.5);
  drive::pause(&s);
  let reached = s.status().generation;
  let rewind = drive::rewind(&s);
  // (the status follows the frame a moment later)
  s.settle();
  assert_eq!(s.status().generation, 0);
  assert!(rewind < ms(10.0), "a rewind took {:.2} ms", rewind * 1e3);
  // the same stretch again
  let t = Instant::now();
  s.step(reached);
  s.settle();
  let again = t.elapsed().as_secs_f64();
  println!("the counter: {reached} generations in {:.3} s at first; rewound in {:.2} ms; the same generations again in {:.3} s", first.seconds, rewind * 1e3, again);
  assert!(again < first.seconds * 0.5, "the run after a rewind took {again:.3} s, the first {:.3} s", first.seconds);
  // single generations at the far end, then the stretch a third time: still learned
  for _ in 0..5 {
    s.step(1);
  }
  s.settle();
  drive::rewind(&s);
  let t = Instant::now();
  s.step(reached);
  s.settle();
  let third = t.elapsed().as_secs_f64();
  println!("after five single generations and another rewind: {third:.3} s");
  assert!(third < first.seconds * 0.5, "the run after single generations took {third:.3} s, the first {:.3} s", first.seconds);
}

/// The view moves and zooms while the session plays: a new view is shown within a few frames,
/// and a zoomed-out frame costs its pixels.
#[test]
#[ignore]
fn the_view_follows_while_it_plays() {
  for (name, rule, g) in cases() {
    let s = session(&rule, &g, Config::default(), Duration::from_millis(2));
    drive::play(&s, Speed::Max, Duration::from_millis(2), 0.5);
    let pan = drive::pans(&s, 100);
    println!("{name}: a moved view is shown after {} ms (median / p99 / max)", pan.ms());
    assert!(pan.median < ms(6.0) && pan.p99 < ms(60.0), "{name}: a moved view took {} ms", pan.ms());
    for level in [3u32, 6] {
      let before = s.frame();
      let v = View { x: -40, y: -40, w: 512, h: 512, level };
      s.set_view(v);
      let f = drive::frame_when(&s, before.seq, |f| f.view == v);
      let again = drive::frame_when(&s, f.seq, |f| f.view == v);
      println!("{name}: a frame of 512 x 512 blocks of 2^{level} cells is cut in {:.3} ms (the first in {:.3} ms)", again.render.as_secs_f64() * 1e3, f.render.as_secs_f64() * 1e3);
      assert!(again.render.as_secs_f64() < ms(3.0), "{name}: a zoomed-out frame took {:.3} ms", again.render.as_secs_f64() * 1e3);
    }
  }
}

/// A relaunch finds the kernels compiled: a second device loads them from the file the first
/// one wrote, and makes its pipelines in a fraction of the time.
#[cfg(feature = "gpu")]
#[test]
#[ignore]
fn a_relaunch_loads_the_kernels() {
  let dir = std::env::temp_dir().join(format!("ghl-kernels-{}", std::process::id()));
  // (this test runs alone: see the head of the file)
  std::env::set_var("GHL_KERNEL_CACHE", &dir);
  let rule = Rule::named("Hutton32").unwrap();
  let run = || {
    let ctx = ghl::GpuContext::new()?;
    let t = Instant::now();
    let core = ghl::GpuCore::new(ctx.clone(), &rule, &Config::default())?;
    let ready = t.elapsed().as_secs_f64();
    let info = ctx.kernel_cache();
    drop(core);
    Ok::<_, ghl::Error>((ready, info))
  };
  let Ok((first, info)) = run() else {
    eprintln!("no GPU, skipping");
    return;
  };
  let Some(info) = info else {
    eprintln!("this backend keeps no pipeline cache, skipping");
    return;
  };
  assert_eq!(info.loaded, 0, "a first run finds no file");
  let size = std::fs::metadata(&info.path).expect("the cache's file was written").len();
  let (second, again) = run().unwrap();
  let again = again.unwrap();
  println!("Hutton32's kernels: ready in {first:.2} s ({:.2} s in pipelines) at first; a file of {size} bytes; on a new device ready in {second:.2} s ({:.3} s in pipelines)", info.seconds, again.seconds);
  assert_eq!(again.loaded, size, "the second device loaded the file");
  // (the driver keeps a cache of its own: where that one had the kernels already, the first run
  // compiled nothing either, and there is no time to compare with)
  if info.seconds > 0.5 {
    assert!(again.seconds < info.seconds / 4.0, "pipelines from the cache took {:.3} s, compiled {:.3} s", again.seconds, info.seconds);
  } else {
    assert!(again.seconds < info.seconds + 0.05, "pipelines from the cache took {:.3} s, at first {:.3} s", again.seconds, info.seconds);
  }
  std::fs::remove_dir_all(&dir).ok();
}
