//! The data of the visuals' mockups (`ui/tools/mock_vis.py`): a universe driven through GHL's public
//! interface as the front end will drive it, and what each visual would read of it, frame by frame.
//! Nothing here is drawn and nothing is computed a second time: every number is the engine's own
//! answer, and the time each answer took is written beside it (a visual's cost).
//!
//!     cargo run --release --manifest-path ui/tools/visdump/Cargo.toml --target-dir target/visdump [-- PART ...]
//!
//! Parts (all of them when none is named), each a folder of `research/out/visdump`:
//!
//! * `tiles`: `squares.rle` under Hutton32 with plain cells on the CPU's tiles holding the state, one
//!   generation a frame from generation 20,480: the cells, every tile's strips, and the signals of the
//!   rule's network for one word (`Network::trace`);
//! * `memo`: the same pattern with the recursion holding the state, in steps of 8 generations from
//!   generation 0: what every step asked of the memo, and from generation 20,480 a step a frame: the
//!   nodes' IDs level by level, what the step found, the table slot by slot, the step wave by wave and
//!   the windows it stepped at the floor;
//! * `race`: the engines raced at run lengths 2^10 to 2^20 (a duel a call of `Universe::step`): each
//!   engine's time and how far it got, who took the state, and the cells at each length;
//! * `session`: a session playing at full speed for a minute and a half, sampled twenty times a second:
//!   who holds the state, the rate, the races held;
//! * `events`: a turmite of Golly's collection on the event engine, a generation a frame: the cells and
//!   the cells the next generation evaluates.

mod tree;

use std::{
  fmt::Write as _,
  fs,
  path::{Path, PathBuf},
  time::{Duration, Instant},
};

use ghl::{
  inspect::{Outcome, SlotState},
  live::{GpuState, Session, SessionConfig, Speed, View},
  Config, EngineKind, Pattern, Rect, Regime, Rule, Universe,
};

/// the moment the mockups show: the generation of the paper's headline figure
const AT: u64 = 20_480;
/// the frame: the pattern's box with 64 free cells around it, on the lattice of the CPU's tiles
const FRAME: (i64, i64, u64, u64) = (-64, -64, 832, 576);
/// generations written of the run on the CPU's tiles: an epoch of the GPU's active tiles and one more
const TILE_FRAMES: usize = 514;
/// steps written of the recursion's run
const MEMO_FRAMES: usize = 64;
/// the word whose signals are traced (its first cell), and the node followed into its memo entry
const WORD: (i64, i64) = (544, 300);
const NODE: (i64, i64, u32) = (544, 288, 5);

fn us(t: Instant) -> f64 {
  t.elapsed().as_secs_f64() * 1e6
}

fn engine(e: EngineKind) -> &'static str {
  match e {
    EngineKind::Host => "recursion",
    EngineKind::HostCells => "cells",
    EngineKind::GpuPlain => "gpu-plain",
    EngineKind::GpuSharedTile => "gpu-tiles",
    EngineKind::GpuMemoHost => "gpu-memo-host",
    EngineKind::GpuMemo => "gpu-memo",
    EngineKind::Cycle => "cycle",
  }
}

fn put32(v: &mut Vec<u8>, x: u32) {
  v.extend(x.to_le_bytes());
}

/// The cells that differ from the frame before, each as `index << 8 | state`, after their count.
fn delta(out: &mut Vec<u8>, now: &[u8], before: &[u8]) -> usize {
  let at = out.len();
  put32(out, 0);
  let mut n = 0u32;
  for (i, (&a, &b)) in now.iter().zip(before).enumerate() {
    if a != b {
      put32(out, (i as u32) << 8 | a as u32);
      n += 1;
    }
  }
  out[at..at + 4].copy_from_slice(&n.to_le_bytes());
  n as usize
}

fn squares(root: &Path) -> (Rule, Pattern) {
  let loaded = Pattern::load(root.join("research/patterns/misc/squares.rle")).expect("squares.rle");
  assert_eq!(loaded.rule, "Hutton32");
  (Rule::named("Hutton32").expect("Hutton32"), loaded.pattern)
}

fn frame() -> Rect {
  Rect::new(FRAME.0, FRAME.1, FRAME.2, FRAME.3)
}

// ---- plain cells on the CPU's tiles, a generation a frame --------------------------------------------
fn tiles(root: &Path, out: &Path) {
  let (rule, pattern) = squares(root);
  let mut u = Universe::new(rule.clone(), Config { detect_cycles: false, ..Config::cpu() }).unwrap();
  u.load(&pattern, (0, 0)).unwrap();
  // a generation before the moment shown: which strips a generation steps follows from what the one before changed
  u.advance(AT - 5);
  // single generations: plain cells take the state
  for _ in 0..4 {
    u.advance(1);
  }
  assert_eq!(u.generation(), AT - 1);
  assert_eq!(u.holder(), EngineKind::HostCells, "plain cells hold the state");
  let net = rule.network().expect("the network of Hutton32");
  let obs = u.observer();
  let fr = frame();
  let n = (fr.w * fr.h) as usize;
  let (mut cells, mut before) = (vec![0u8; n], vec![0u8; n]);
  let (mut bin, mut tile_bin, mut trace_bin) = (Vec::new(), Vec::new(), Vec::new());
  let mut rows = String::new();
  let mut signals = 0usize;
  for f in 0..TILE_FRAMES {
    let t = Instant::now();
    u.read_region(fr, &mut cells);
    let t_cells = us(t);
    if f == 0 {
      fs::write(out.join("cells0.bin"), &cells).unwrap();
    } else {
      delta(&mut bin, &cells, &before);
    }
    std::mem::swap(&mut cells, &mut before);
    let t = Instant::now();
    let ct = u.cell_tiles(fr);
    let t_tiles = us(t);
    put32(&mut tile_bin, ct.len() as u32);
    for c in &ct {
      put32(&mut tile_bin, c.x as i32 as u32);
      put32(&mut tile_bin, c.y as i32 as u32);
      let (strips, mask) = c.stepped.unwrap_or((u32::MAX, 0));
      put32(&mut tile_bin, strips);
      put32(&mut tile_bin, mask as u32 | (c.active as u32) << 16);
    }
    let t = Instant::now();
    let planes = obs.read_planes(WORD.0, WORD.1).wait();
    let t_planes = us(t);
    let t = Instant::now();
    let tr = net.trace(&net.trace_inputs(&planes.words));
    let t_trace = us(t);
    signals = tr.len();
    for w in &tr {
      put32(&mut trace_bin, *w);
    }
    let t = Instant::now();
    let rep = u.advance(1);
    let _ = write!(
      rows,
      "{}{{\"generation\":{},\"holder\":\"{}\",\"tiles\":{},\"us_cells\":{t_cells:.1},\"us_tiles\":{t_tiles:.1},\"us_planes\":{t_planes:.1},\"us_trace\":{t_trace:.1},\"us_step\":{:.1},\"engine\":\"{}\"}}",
      if f > 0 { ",\n" } else { "" },
      AT - 1 + f as u64,
      engine(u.holder()),
      ct.len(),
      us(t),
      rep.by_engine.first().map_or("-", |e| engine(e.0)),
    );
  }
  fs::write(out.join("cells_delta.bin"), &bin).unwrap();
  fs::write(out.join("tiles.bin"), &tile_bin).unwrap();
  fs::write(out.join("trace.bin"), &trace_bin).unwrap();
  let pal: Vec<String> = rule.palette().iter().map(|c| format!("[{},{},{}]", c[0], c[1], c[2])).collect();
  let (not, and, or, xor) = net.counts();
  let json = format!(
    "{{\"pattern\":\"squares.rle\",\"rule\":\"{}\",\"states\":{},\"at\":{AT},\"from\":{},\"frame\":[{},{},{},{}],\"frames\":{TILE_FRAMES},\"word\":[{},{}],\"signals\":{signals},\"inputs\":{},\"gates\":{},\"counts\":{{\"and\":{and},\"or\":{or},\"not\":{not},\"xor\":{xor}}},\"depth\":{},\"palette\":[{}],\n\"rows\":[\n{rows}\n]}}\n",
    rule.name(),
    rule.states(),
    AT - 1,
    fr.x,
    fr.y,
    fr.w,
    fr.h,
    WORD.0,
    WORD.1,
    net.inputs().len(),
    net.gates().len(),
    net.depth(),
    pal.join(","),
  );
  fs::write(out.join("tiles.json"), json).unwrap();
  eprintln!("tiles: {TILE_FRAMES} generations from {}, {} bytes of changes, {signals} signals a word", AT - 1, bin.len());
}

// ---- the recursion, a step of 8 generations a frame -----------------------------------------------------
fn memo(root: &Path, out: &Path) {
  let (rule, pattern) = squares(root);
  let cfg = Config { regime: Some(Regime::HostRecursion), base_tile_log2: Some(3), host_step_log2: Some(3), trace: true, detect_cycles: false, ..Config::cpu() };
  let mut u = Universe::new(rule.clone(), cfg).unwrap();
  u.load(&pattern, (0, 0)).unwrap();
  let obs = u.observer();
  let fr = frame();
  const STEP: u64 = 8;
  const LEVELS: std::ops::RangeInclusive<u32> = 3..=12;
  // the run so far: what every step asked of the memo, level by level
  let mut hist = Vec::new();
  let t = Instant::now();
  let total = |hist: &mut Vec<u8>, u: &mut Universe| {
    let tr = u.trace_step();
    let tot = tr.totals();
    for l in LEVELS {
      let (d, m) = tot.iter().find(|x| x.0 == l).map_or((0, 0), |x| (x.1, x.2));
      put32(hist, d as u32);
      put32(hist, m as u32);
    }
    tr
  };
  for _ in 0..AT / STEP {
    u.step(STEP);
    total(&mut hist, &mut u);
  }
  assert_eq!(u.generation(), AT);
  eprintln!("memo: {} steps to generation {AT} in {:.1} s, held by {:?}", AT / STEP, t.elapsed().as_secs_f64(), u.holder());
  // the level of the sweep: the one whose tiles the outcomes are given for
  let pre0 = u.outcomes(fr);
  let lt = (3..=10u32).find(|&l| {
    let (_, _, nx, ny) = fr.tiles(l);
    nx * ny == pre0.len()
  });
  // the largest table among the levels
  let big = LEVELS.max_by_key(|&l| obs.memo_stats(l).entries).unwrap();
  let slots = obs.memo_stats(big).slots;
  let n = (fr.w * fr.h) as usize;
  let (mut cells, mut before) = (vec![0u8; n], vec![0u8; n]);
  let (mut cell_bin, mut ids_bin, mut out_bin, mut slot_bin, mut atlas_bin) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
  let mut slot_now = vec![0u8; slots as usize];
  let mut slot_before = vec![0u8; slots as usize];
  let mut rows = String::new();
  let node_key = |u: &mut Universe| -> [u32; 4] {
    let ids = u.node_ids(Rect::new(NODE.0, NODE.1, 1u64 << NODE.2, 1u64 << NODE.2), NODE.2 - 1);
    assert_eq!(ids.len(), 4, "the node lies on its level's lattice");
    [ids[0], ids[1], ids[2], ids[3]]
  };
  u.read_region(fr, &mut before);
  fs::write(out.join("cells0.bin"), &before).unwrap();
  for f in 0..MEMO_FRAMES {
    // before the step: what it will find
    let t = Instant::now();
    let pre = u.outcomes(fr);
    let t_out = us(t);
    for o in &pre {
      out_bin.push(match o {
        Outcome::Hit => 1,
        Outcome::Miss => 2,
        Outcome::Empty => 0,
      });
    }
    let key = node_key(&mut u);
    let found = obs.memo_lookup(NODE.2, key).wait().is_some_and(|e| e.result.is_some());
    let t = Instant::now();
    u.step(STEP);
    let t_step = us(t);
    let tr = total(&mut hist, &mut u);
    u.read_region(fr, &mut cells);
    delta(&mut cell_bin, &cells, &before);
    std::mem::swap(&mut cells, &mut before);
    // the nodes' IDs, level by level
    let t = Instant::now();
    let mut level_rows = String::new();
    for l in LEVELS {
      let ids = u.node_ids(fr, l);
      let (tx0, ty0, nx, ny) = fr.tiles(l);
      for id in &ids {
        put32(&mut ids_bin, *id);
      }
      let info = obs.level_info(l);
      let ms = obs.memo_stats(l);
      let _ = write!(
        level_rows,
        "{}{{\"level\":{l},\"side\":{},\"tx0\":{tx0},\"ty0\":{ty0},\"nx\":{nx},\"ny\":{ny},\"nonempty\":{},\"distinct\":{},\"entries\":{},\"results\":{},\"empty\":{},\"slots\":{},\"bytes\":{},\"load\":{:.6},\"avg_probes\":{:.4},\"displacement\":{:?}}}",
        if level_rows.is_empty() { "" } else { "," },
        1u64 << l,
        info.nonempty,
        info.distinct,
        info.entries,
        info.results,
        info.empty.map_or(-1, |e| e as i64),
        ms.slots,
        ms.bytes,
        ms.load,
        ms.avg_probes,
        ms.displacement,
      );
    }
    let t_ids = us(t);
    // the largest table, slot by slot: 0 an empty slot, else one more than how far its entry lies from home
    let t = Instant::now();
    let map = obs.memo_map(big, 0..slots).wait();
    let t_map = us(t);
    for (s, m) in map.iter().enumerate() {
      slot_now[s] = match m.state {
        SlotState::Empty => 0,
        _ => 1 + m.displacement.min(250) as u8,
      };
    }
    if f == 0 {
      fs::write(out.join("slots0.bin"), &slot_now).unwrap();
    } else {
      delta(&mut slot_bin, &slot_now, &slot_before);
    }
    slot_before.copy_from_slice(&slot_now);
    // the node followed: the entry the step found or made, before and after
    let entry = obs.memo_lookup(NODE.2, key).wait();
    let around = u.node_ids(Rect::new(NODE.0 - 16, NODE.1 - 16, 64, 64), NODE.2 - 1);
    let now_key = node_key(&mut u);
    // the step, wave by wave, and the windows it stepped at the floor
    let mut waves = String::new();
    for w in &tr.waves {
      let _ = write!(
        waves,
        "{}[{},{},{},{},{},{},{},{},{},{:.2},{}]",
        if waves.is_empty() { "" } else { "," },
        w.level,
        w.side,
        w.generations,
        w.requests,
        w.distinct,
        w.misses,
        w.inserts,
        w.dispatches,
        w.capacity,
        w.micros,
        w.parent.map_or(-1, |p| p as i64)
      );
    }
    let mut atl = String::new();
    for a in &tr.atlases {
      let _ = write!(atl, "{}[{},{},{},{},{}]", if atl.is_empty() { "" } else { "," }, a.wave, a.level, a.side, a.generations, a.windows.len());
      for w in &a.windows {
        put32(&mut atlas_bin, w.id);
        atlas_bin.extend(&w.cells);
        atlas_bin.extend(&w.result);
      }
    }
    let _ = write!(
      rows,
      "{}{{\"generation\":{},\"holder\":\"{}\",\"found\":{found},\"key\":{key:?},\"entry\":{},\"around\":{around:?},\"key_after\":{now_key:?},\"us_step\":{t_step:.1},\"us_outcomes\":{t_out:.1},\"us_ids\":{t_ids:.1},\"us_map\":{t_map:.1},\"levels\":[{level_rows}],\"waves\":[{waves}],\"atlases\":[{atl}]}}",
      if f > 0 { ",\n" } else { "" },
      u.generation(),
      engine(u.holder()),
      entry.map_or("null".into(), |e| format!("{{\"id\":{},\"result\":{},\"slot\":{}}}", e.id, e.result.map_or(-1, |r| r as i64), e.slot)),
    );
  }
  for (name, v) in [("cells_delta.bin", &cell_bin), ("ids.bin", &ids_bin), ("outcomes.bin", &out_bin), ("slots_delta.bin", &slot_bin), ("atlas.bin", &atlas_bin), ("history.bin", &hist)] {
    fs::write(out.join(name), v).unwrap();
  }
  let (_, _, onx, ony) = lt.map_or((0, 0, 0, 0), |l| fr.tiles(l));
  let json = format!(
    "{{\"pattern\":\"squares.rle\",\"rule\":\"{}\",\"at\":{AT},\"step\":{STEP},\"frame\":[{},{},{},{}],\"frames\":{MEMO_FRAMES},\"levels\":[{},{}],\"history_steps\":{},\"sweep_level\":{},\"outcomes\":[{onx},{ony}],\"table_level\":{big},\"table_slots\":{slots},\"node\":[{},{},{}],\n\"rows\":[\n{rows}\n]}}\n",
    rule.name(),
    fr.x,
    fr.y,
    fr.w,
    fr.h,
    LEVELS.start(),
    LEVELS.end(),
    AT / STEP + MEMO_FRAMES as u64,
    lt.map_or(-1, |l| l as i64),
    NODE.0,
    NODE.1,
    NODE.2,
  );
  fs::write(out.join("memo.json"), json).unwrap();
  eprintln!("memo: {MEMO_FRAMES} steps written; the sweep's level {lt:?}; the table of level {big}, {slots} slots");
}

/// A universe with the GPU's active tiles in its races, as a session gives it one; the host's engines
/// alone where there is no GPU.
fn with_gpu(rule: &Rule, u: &mut Universe) -> bool {
  match ghl::GpuContext::new().and_then(|c| ghl::GpuCore::new(c, rule, &u.config())) {
    Ok(gpu) => {
      u.attach_gpu(gpu);
      true
    }
    Err(e) => {
      eprintln!("no GPU ({e}): the host's engines alone");
      false
    }
  }
}

// ---- the engines raced at each run length ------------------------------------------------------------------
fn race(root: &Path, out: &Path) {
  let (rule, pattern) = squares(root);
  let mut u = Universe::new(rule.clone(), Config { detect_cycles: false, ..Config::default() }).unwrap();
  u.load(&pattern, (0, 0)).unwrap();
  let gpu = with_gpu(&rule, &mut u);
  let fr = frame();
  let mut cells = vec![0u8; (fr.w * fr.h) as usize];
  let mut rows = String::new();
  let mut since = Duration::ZERO;
  for k in 10..=20u32 {
    let n = (1u64 << k) - u.generation();
    let t = Instant::now();
    let rep = u.step(n);
    let wall = t.elapsed();
    since += wall;
    u.read_region(fr, &mut cells);
    fs::write(out.join(format!("state_{k}.bin")), &cells).unwrap();
    let by: Vec<String> = rep.by_engine.iter().map(|(e, t)| format!("{{\"engine\":\"{}\",\"generations\":{},\"seconds\":{:.6},\"cell_updates\":{:.4e}}}", engine(*e), t.generations, t.wall.as_secs_f64(), t.cell_updates)).collect();
    let races = u.races();
    let _ = write!(
      rows,
      "{}{{\"k\":{k},\"generation\":{},\"generations\":{n},\"seconds\":{:.6},\"report_seconds\":{:.6},\"since_start\":{:.6},\"holder\":\"{}\",\"population\":{},\"epochs\":{},\"by_engine\":[{}],\"races\":[{},{},{},{}]}}",
      if rows.is_empty() { "" } else { ",\n" },
      u.generation(),
      wall.as_secs_f64(),
      rep.wall.as_secs_f64(),
      since.as_secs_f64(),
      engine(u.holder()),
      u.population(),
      rep.epochs,
      by.join(","),
      races.held,
      races.changed,
      races.not_held,
      races.chased,
    );
    eprintln!("race: 2^{k}: {:.4} s, held by {:?}; {}", wall.as_secs_f64(), u.holder(), by.join(" "));
  }
  let mem = u.stats().memory;
  fs::write(out.join("race.json"), format!("{{\"pattern\":\"squares.rle\",\"gpu\":{gpu},\"frame\":[{},{},{},{}],\"memory\":\"{mem:?}\",\n\"rows\":[\n{rows}\n]}}\n", fr.x, fr.y, fr.w, fr.h)).unwrap();
}

// ---- a session at full speed ---------------------------------------------------------------------------------
fn session(root: &Path, out: &Path) {
  let (rule, pattern) = squares(root);
  let mut u = Universe::new(rule.clone(), Config::default()).unwrap();
  u.load(&pattern, (0, 0)).unwrap();
  let s = Session::new(u, SessionConfig { view: View::cells(0, 0, 650, 423), frame_interval: Duration::from_millis(2), ..Default::default() });
  s.settle();
  s.attach_gpu(None);
  let t = Instant::now();
  let gpu = loop {
    match s.status().gpu {
      GpuState::Ready { seconds } => break format!("{seconds:.2}"),
      GpuState::Failed(e) => {
        eprintln!("session: no GPU ({e})");
        break "null".into();
      }
      _ if t.elapsed() > Duration::from_secs(180) => break "null".into(),
      _ => std::thread::sleep(Duration::from_millis(5)),
    }
  };
  const SECONDS: f64 = 90.0;
  const EVERY: Duration = Duration::from_millis(50);
  s.set_speed(Speed::Max);
  s.play();
  let t0 = Instant::now();
  let mut rows = String::new();
  let mut i = 0u32;
  while t0.elapsed().as_secs_f64() < SECONDS {
    let st = s.status();
    let _ = write!(
      rows,
      "{}[{:.3},{},{:.4e},\"{}\",\"{}\",{},{:.6},{},{},{},{},{},{:.3}]",
      if rows.is_empty() { "" } else { ",\n" },
      t0.elapsed().as_secs_f64(),
      st.generation,
      st.rate,
      engine(st.holder),
      st.engine.map_or("-", engine),
      st.stride.0,
      st.stride.1.as_secs_f64(),
      st.races.held,
      st.races.changed,
      st.races.not_held,
      st.races.chased,
      st.races.leapt,
      st.frame_rate,
    );
    i += 1;
    let due = EVERY * i;
    if let Some(d) = due.checked_sub(t0.elapsed()) {
      std::thread::sleep(d);
    }
  }
  s.pause();
  let st = s.status();
  fs::write(
    out.join("session.json"),
    format!("{{\"pattern\":\"squares.rle\",\"seconds\":{SECONDS},\"every\":{},\"gpu_ready_s\":{gpu},\"longest_hold_ms\":{:.4},\"columns\":[\"t\",\"generation\",\"rate\",\"holder\",\"engine\",\"stride_generations\",\"stride_seconds\",\"held\",\"changed\",\"not_held\",\"chased\",\"leapt\",\"frame_rate\"],\n\"rows\":[\n{rows}\n]}}\n", EVERY.as_secs_f64(), st.races.longest_hold.as_secs_f64() * 1e3),
  )
  .unwrap();
  eprintln!("session: {i} samples, generation {}, races {:?}", st.generation, st.races);
}

// ---- a turmite on the event engine, a generation a frame ---------------------------------------------------
fn events(golly: &Path, out: &Path) {
  const FROM: u64 = 60_000;
  const FRAMES: usize = 512;
  let file = "Highway2074575.rle";
  let loaded = Pattern::load(golly.join("Patterns/Turmites").join(file)).unwrap_or_else(|e| panic!("{file} of Golly's collection: {e}"));
  let rule = Rule::load(golly.join("Rules").join(format!("{}.rule", loaded.rule))).unwrap_or_else(|e| panic!("rule {}: {e}", loaded.rule));
  assert!(rule.network().is_none(), "a rule file as loaded has no gate network");
  let mut u = Universe::new(rule.clone(), Config { detect_cycles: false, ..Config::cpu() }).unwrap();
  u.load(&loaded.pattern, (0, 0)).unwrap();
  u.advance(FROM - 4);
  for _ in 0..4 {
    u.advance(1);
  }
  assert_eq!(u.holder(), EngineKind::HostCells);
  // the box of the whole stretch written: the cells' box at its end, read at every frame
  let mut v = Universe::new(rule.clone(), Config { regime: Some(Regime::HostRecursion), ..Config::cpu() }).unwrap();
  v.load(&loaded.pattern, (0, 0)).unwrap();
  v.step(FROM + FRAMES as u64);
  let b = v.bounding_box().unwrap();
  let fr = Rect::new(b.x - 8, b.y - 8, b.w + 16, b.h + 16);
  let n = (fr.w * fr.h) as usize;
  let (mut cells, mut before) = (vec![0u8; n], vec![0u8; n]);
  let (mut bin, mut ev_bin) = (Vec::new(), Vec::new());
  let mut rows = String::new();
  for f in 0..FRAMES {
    u.read_region(fr, &mut cells);
    if f == 0 {
      fs::write(out.join("cells0.bin"), &cells).unwrap();
    } else {
      delta(&mut bin, &cells, &before);
    }
    std::mem::swap(&mut cells, &mut before);
    let t = Instant::now();
    let ev = u.events(fr);
    let t_ev = us(t);
    put32(&mut ev_bin, ev.len() as u32);
    for &(x, y) in &ev {
      put32(&mut ev_bin, ((y - fr.y) as u32) << 16 | (x - fr.x) as u32);
    }
    let _ = write!(rows, "{}[{},{},\"{}\",{t_ev:.1}]", if f > 0 { "," } else { "" }, u.generation(), ev.len(), engine(u.holder()));
    u.advance(1);
  }
  fs::write(out.join("cells_delta.bin"), &bin).unwrap();
  fs::write(out.join("events.bin"), &ev_bin).unwrap();
  let pal: Vec<String> = rule.palette().iter().map(|c| format!("[{},{},{}]", c[0], c[1], c[2])).collect();
  fs::write(
    out.join("events.json"),
    format!("{{\"pattern\":\"{file}\",\"rule\":\"{}\",\"states\":{},\"from\":{FROM},\"frames\":{FRAMES},\"frame\":[{},{},{},{}],\"palette\":[{}],\n\"rows\":[{rows}]}}\n", loaded.rule, rule.states(), fr.x, fr.y, fr.w, fr.h, pal.join(",")),
  )
  .unwrap();
  eprintln!("events: {file}, {FRAMES} generations from {FROM}, frame {}x{}", fr.w, fr.h);
}

fn main() {
  let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
  let parts: Vec<String> = std::env::args().skip(1).collect();
  let golly = std::env::var("GHL_GOLLY").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("C:/Program Files/golly-5.1-win-64bit"));
  let want = |p: &str| parts.is_empty() || parts.iter().any(|a| a == p);
  let dir = |p: &str| {
    let d = root.join("research/out/visdump").join(p);
    fs::create_dir_all(&d).unwrap();
    d
  };
  if want("tiles") {
    tiles(&root, &dir("tiles"));
  }
  if want("memo") {
    memo(&root, &dir("memo"));
  }
  if want("tree") {
    tree::tree(&root, &dir("tree"));
  }
  if want("race") {
    race(&root, &dir("race"));
  }
  if want("events") {
    events(&golly, &dir("events"));
  }
  if want("session") {
    session(&root, &dir("session"));
  }
}
