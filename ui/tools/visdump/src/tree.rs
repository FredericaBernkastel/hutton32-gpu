//! `tree`: the host's recursion itself (`ghl::cpu::Engine`, as `ghl/examples/figdata.rs` runs it for the
//! paper's figure), `squares.rle` from generation 0 in steps of 8 generations with base tiles of 8 x 8
//! cells. A policy records every request of every step with its place, which the universe's own
//! interface does not give yet: where a step found its windows in the memo and where it had to compute.
//!
//! Written, a step a frame from generation 20,480:
//!
//! * `cells0.bin`, `cells_delta.bin`: the frame's cells before the first step written, and what each step
//!   changed;
//! * `req.bin`: per step its requests, each `level u8, outcome u8 (0 hit, 1 descend, 2 brute), wave u8
//!   (of a floor window: 1 the first four generations, 2 the last four), 0, cx i16, cy i16, id u32`, the
//!   centre relative to the frame's first cell;
//! * `ids.bin`: per step, after it: the IDs of the non-empty nodes of levels 3 and 4 in row-major order of
//!   their absolute lattices (a count first), and of levels 5 and 6 with their places (`x i16, y i16`
//!   relative to the frame, `id u32`);
//! * `slots0.bin`, `slots_delta.bin`: the table of the floor's level slot by slot (0 an empty slot, else
//!   one more than how far its node lies from its home slot), and what each step changed in it;
//! * `history.bin`: every step of the run from generation 0, per level 4..=14: hits, descends, brutes;
//! * `tree.json`: the rest, a row a step.
//!
//! Checked here: the engine's cells are the universe's own after every step; a floor window that was
//! computed holds the frame's cells before the step (first wave), and gives the frame's cells after it
//! (second wave); the node followed gives the frame's cells 8 generations later.

use super::*;
use ghl::{
  cpu::{Engine, FloorPolicy, Outcome},
  Grid,
};

const A: usize = 3;
const K: usize = 3;
const STEP: u64 = 1 << K;
const FRAMES: usize = 64;
const LEVELS: std::ops::RangeInclusive<usize> = 4..=14;
/// the word under the cursor of the main window's drawing: the node followed is the window of 32 x 32
/// cells the recursion asks for whose centre is nearest to its middle
const NEAR: (i64, i64) = (560, 300);

struct Rec {
  last5: (i64, i64),
  seen: Vec<(u8, u8, u8, i64, i64, u32)>,
}

impl FloorPolicy for Rec {
  fn floor(&mut self, _: i64, _: i64, _: usize) -> usize {
    A
  }
  fn record(&mut self, _: i64, _: i64, _: usize, _: Outcome) {}
  fn record_node(&mut self, l: usize, id: u32, cx: i64, cy: i64, o: Outcome) {
    let o = match o {
      Outcome::Hit => 0,
      Outcome::Descend => 1,
      Outcome::Brute => 2,
    };
    let mut wave = 0;
    if l == A + 2 {
      self.last5 = (cx, cy);
    }
    if l == A + 1 {
      // a window of 32 asks for nine windows of 16 at its own centre and 8 cells from it, then for four
      // at 4 cells from it
      let (dx, dy) = ((cx - self.last5.0).abs(), (cy - self.last5.1).abs());
      assert!(dx <= 8 && dy <= 8 && dx % 4 == 0 && dy % 4 == 0, "a floor window lies in the window that asked for it");
      wave = if dx % 8 == 0 && dy % 8 == 0 { 1 } else { 2 };
      assert!(wave == 1 || (dx == 4 && dy == 4));
    }
    self.seen.push((l as u8, o, wave, cx, cy, id));
  }
}

/// The frame's cells of the engine's root.
fn frame_cells(e: &Engine, root: u32, level: usize, ox: i64, oy: i64, out: &mut [u8]) {
  let g = e.expand(root, level);
  let fr = frame();
  out.fill(0);
  let mut live = 0usize;
  for y in 0..g.h {
    for x in 0..g.w {
      let c = g.cells[y * g.w + x];
      if c != 0 {
        let (ax, ay) = (ox + x as i64 - fr.x, oy + y as i64 - fr.y);
        assert!(ax >= 0 && ay >= 0 && (ax as u64) < fr.w && (ay as u64) < fr.h, "a live cell outside the frame");
        out[ay as usize * fr.w as usize + ax as usize] = c;
        live += 1;
      }
    }
  }
  let _ = live;
}

/// The node followed: of the windows of 32 x 32 cells that nearly every step written asks for and that
/// are found in the memo in some steps and made in others, the one nearest the cursor's word. A first run
/// of the same engine finds it.
fn choose(rule: &Rule, gen0: &[u8]) -> (i64, i64) {
  let fr = frame();
  let mut e = Engine::new(rule, A, K);
  let (mut root, mut level) = e.from_grid(&Grid { w: fr.w as usize, h: fr.h as usize, cells: gen0.to_vec() });
  let (mut ox, mut oy) = (fr.x, fr.y);
  let mut pol = Rec { last5: (0, 0), seen: Vec::new() };
  let mut at: std::collections::HashMap<(i64, i64), (u32, u32)> = std::collections::HashMap::new();
  for i in 0..AT / STEP + FRAMES as u64 {
    pol.seen.clear();
    (root, level, ox, oy) = e.step_root_at(root, level, ox, oy, A + 3, &mut pol);
    if i >= AT / STEP {
      for s in pol.seen.iter().filter(|s| s.0 as usize == A + 2) {
        let v = at.entry((s.3, s.4)).or_default();
        v.0 += 1;
        v.1 += (s.1 != 0) as u32;
      }
    }
  }
  let n = FRAMES as u32;
  let (c, v) = at
    .iter()
    .filter(|(_, v)| v.0 >= n - n / 16 && v.1 * 4 >= n && v.1 * 4 <= n * 3)
    .min_by_key(|(c, _)| ((c.0 - NEAR.0).abs() + (c.1 - NEAR.1).abs(), c.0, c.1))
    .expect("a window asked for in nearly every step, found in some and made in others");
  eprintln!("tree: the node followed: centre ({}, {}), asked for in {} of {n} steps, made in {}", c.0, c.1, v.0, v.1);
  *c
}

pub fn tree(root_dir: &Path, out: &Path) {
  let (rule, pattern) = squares(root_dir);
  let fr = frame();
  let (fw, fh) = (fr.w as usize, fr.h as usize);
  // generation 0 on the frame, from the universe itself
  let mut u = Universe::new(rule.clone(), Config { regime: Some(Regime::HostRecursion), detect_cycles: false, ..Config::cpu() }).unwrap();
  u.load(&pattern, (0, 0)).unwrap();
  let mut gen0 = vec![0u8; fw * fh];
  u.read_region(fr, &mut gen0);
  let mut e = Engine::new(&rule, A, K);
  let (mut root, mut level) = e.from_grid(&Grid { w: fw, h: fh, cells: gen0.clone() });
  let (mut ox, mut oy) = (fr.x, fr.y);
  let mut pol = Rec { last5: (0, 0), seen: Vec::new() };
  let mut hist = Vec::new();
  let tally = |hist: &mut Vec<u8>, seen: &[(u8, u8, u8, i64, i64, u32)]| {
    for l in LEVELS {
      for o in 0..3u8 {
        put32(hist, seen.iter().filter(|s| s.0 as usize == l && s.1 == o).count() as u32);
      }
    }
  };
  let t = Instant::now();
  for _ in 0..AT / STEP {
    pol.seen.clear();
    (root, level, ox, oy) = e.step_root_at(root, level, ox, oy, A + 3, &mut pol);
    tally(&mut hist, &pol.seen);
  }
  eprintln!("tree: {} steps to generation {AT} in {:.1} s; the root of level {level} at ({ox}, {oy})", AT / STEP, t.elapsed().as_secs_f64());
  u.step(AT);
  let n = fw * fh;
  let (mut cells, mut before, mut want) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
  frame_cells(&e, root, level, ox, oy, &mut before);
  u.read_region(fr, &mut want);
  assert_eq!(before, want, "the engine's cells are the universe's at generation {AT}");
  fs::write(out.join("cells0.bin"), &before).unwrap();
  let cell = |s: &[u8], x: i64, y: i64| {
    let (ax, ay) = (x - fr.x, y - fr.y);
    if ax >= 0 && ay >= 0 && (ax as usize) < fw && (ay as usize) < fh {
      s[ay as usize * fw + ax as usize]
    } else {
      0
    }
  };
  let big = A + 1;
  let (mut cell_bin, mut req_bin, mut ids_bin, mut slot_bin) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
  let mut slot_before: Vec<u8> = Vec::new();
  let mut rows = String::new();
  let follow = choose(&rule, &gen0);
  for f in 0..FRAMES {
    pol.seen.clear();
    let t = Instant::now();
    (root, level, ox, oy) = e.step_root_at(root, level, ox, oy, A + 3, &mut pol);
    let t_step = us(t);
    tally(&mut hist, &pol.seen);
    u.step(STEP);
    frame_cells(&e, root, level, ox, oy, &mut cells);
    u.read_region(fr, &mut want);
    assert_eq!(cells, want, "the engine's cells are the universe's after step {f}");
    delta(&mut cell_bin, &cells, &before);
    // the requests, with their places
    put32(&mut req_bin, pol.seen.len() as u32);
    for &(l, o, w, cx, cy, id) in &pol.seen {
      req_bin.extend([l, o, w, 0]);
      let (rx, ry) = (cx - fr.x, cy - fr.y);
      assert!((-32768..32768).contains(&rx) && (-32768..32768).contains(&ry));
      req_bin.extend((rx as i16).to_le_bytes());
      req_bin.extend((ry as i16).to_le_bytes());
      put32(&mut req_bin, id);
      if l as usize == A + 1 && o == 2 {
        // a floor window that was computed
        let g = e.expand(id, A + 1);
        if w == 1 {
          for y in 0..16i64 {
            for x in 0..16i64 {
              assert_eq!(g.cells[(y * 16 + x) as usize], cell(&before, cx - 8 + x, cy - 8 + y), "a floor window of the first wave holds the cells before the step");
            }
          }
        } else {
          let r = e.tile_cells(e.levels[A + 1].nodes[id as usize].res);
          for y in 0..8i64 {
            for x in 0..8i64 {
              assert_eq!(r[(y * 8 + x) as usize], cell(&cells, cx - 4 + x, cy - 4 + y), "a floor window of the second wave gives the cells after the step");
            }
          }
        }
      }
    }
    // the node followed: the window of 32 asked for nearest the cursor's word, at the same place in every step
    let c = follow;
    let node = match pol.seen.iter().find(|s| s.0 as usize == A + 2 && (s.3, s.4) == c) {
      Some(&(_, o, _, cx, cy, id)) => {
        let ch = e.ch(A + 2, id);
        let res = e.levels[A + 2].nodes[id as usize].res;
        let rc = e.expand(res, A + 1);
        for y in 0..16i64 {
          for x in 0..16i64 {
            assert_eq!(rc.cells[(y * 16 + x) as usize], cell(&cells, cx - 8 + x, cy - 8 + y), "the node's result is the frame's cells 8 generations later");
          }
        }
        // the 4 x 4 windows of 16 around it, as IDs
        let mut g = Grid::new(64, 64);
        for y in 0..64 {
          for x in 0..64 {
            g.cells[y * 64 + x] = cell(&before, cx - 32 + x as i64, cy - 32 + y as i64);
          }
        }
        let (mut id6, mut lv) = e.from_grid(&g);
        while lv > A + 3 {
          id6 = e.ch(lv, id6)[0];
          lv -= 1;
        }
        let mut around = vec![0u32; 16];
        if lv == A + 3 {
          for (q, &b) in e.ch(lv, id6).iter().enumerate() {
            for (r, &c4) in e.ch(lv - 1, b).iter().enumerate() {
              around[((q / 2) * 2 + r / 2) * 4 + (q % 2) * 2 + r % 2] = c4;
            }
          }
          assert_eq!([around[5], around[6], around[9], around[10]], ch, "the node's four IDs are the windows' in the middle");
        }
        format!("{{\"id\":{id},\"outcome\":{o},\"key\":{ch:?},\"result\":{res},\"around\":{around:?},\"nodes\":{},\"asked\":{}}}", e.levels[A + 2].nodes.len(), pol.seen.iter().filter(|s| s.0 as usize == A + 2 && s.5 == id).count())
      }
      None => "null".into(),
    };
    // the tree after the step: the non-empty nodes of levels 3 to 6
    let mut nodes: Vec<(usize, i64, i64, u32)> = Vec::new();
    let empty: Vec<u32> = (0..=level).map(|l| if l >= A { e.empty(l) } else { 0 }).collect();
    let mut stack = vec![(level, ox, oy, root)];
    let mut placed = vec![0u32; level + 1];
    while let Some((l, x, y, id)) = stack.pop() {
      if id == empty[l] {
        continue;
      }
      placed[l] += 1;
      nodes.push((l, y, x, id));
      if l > A {
        let h = 1i64 << (l - 1);
        for (q, &c4) in e.ch(l, id).iter().enumerate() {
          stack.push((l - 1, x + (q as i64 % 2) * h, y + (q as i64 / 2) * h, c4));
        }
      }
    }
    nodes.sort_unstable();
    let mut distinct = vec![0usize; level + 1];
    for l in A..=level {
      let of: Vec<&(usize, i64, i64, u32)> = nodes.iter().filter(|n| n.0 == l).collect();
      distinct[l] = of.iter().map(|n| n.3).collect::<std::collections::HashSet<u32>>().len();
      if l > 6 {
        continue;
      }
      put32(&mut ids_bin, of.len() as u32);
      for n in of {
        if l >= 5 {
          ids_bin.extend(((n.2 - fr.x) as i16).to_le_bytes());
          ids_bin.extend(((n.1 - fr.y) as i16).to_le_bytes());
        } else {
          assert!(n.1.rem_euclid(1 << l) == 0 && n.2.rem_euclid(1 << l) == 0, "levels 3 and 4 lie on the absolute lattice");
        }
        put32(&mut ids_bin, n.3);
      }
    }
    // the tables: per level, nodes, results, slots, bytes, and how far the nodes lie from home
    let mut tables = String::new();
    for l in A + 1..e.levels.len() {
      let lv = &e.levels[l];
      if lv.nodes.is_empty() {
        continue;
      }
      let d = lv.slot_displacements();
      let mut hist32 = [0u64; 32];
      let mut sum = 0u64;
      for v in d.iter().flatten() {
        hist32[(*v as usize).min(31)] += 1;
        sum += *v as u64;
      }
      let (hit, desc, brute) = (0..3u8).map(|o| pol.seen.iter().filter(|s| s.0 as usize == l && s.1 == o).count()).fold((0, 0, 0), |a, c| (a.1, a.2, c));
      let asked: std::collections::HashSet<u32> = pol.seen.iter().filter(|s| s.0 as usize == l).map(|s| s.5).collect();
      let missed: std::collections::HashSet<u32> = pol.seen.iter().filter(|s| s.0 as usize == l && s.1 != 0).map(|s| s.5).collect();
      let _ = write!(
        tables,
        "{}{{\"level\":{l},\"side\":{},\"placed\":{},\"distinct\":{},\"nodes\":{},\"results\":{},\"slots\":{},\"bytes\":{},\"probes\":{:.4},\"displacement\":{:?},\"hit\":{hit},\"descend\":{desc},\"brute\":{brute},\"asked_distinct\":{},\"missed_distinct\":{}}}",
        if tables.is_empty() { "" } else { "," },
        1u64 << l,
        placed.get(l).copied().unwrap_or(0),
        distinct.get(l).copied().unwrap_or(0),
        lv.nodes.len(),
        e.results_at(l),
        d.len(),
        lv.memory_bytes(),
        1.0 + sum as f64 / lv.nodes.len() as f64,
        hist32,
        asked.len(),
        missed.len(),
      );
      if l == big {
        let now: Vec<u8> = d.iter().map(|v| v.map_or(0, |x| 1 + x.min(250) as u8)).collect();
        if f == 0 {
          fs::write(out.join("slots0.bin"), &now).unwrap();
        } else {
          assert_eq!(now.len(), slot_before.len(), "the table did not grow while it was written");
          delta(&mut slot_bin, &now, &slot_before);
        }
        slot_before = now;
      }
    }
    let _ = write!(
      rows,
      "{}{{\"generation\":{},\"root\":[{level},{ox},{oy}],\"us_step\":{t_step:.1},\"requests\":{},\"base\":{{\"placed\":{},\"distinct\":{},\"tiles\":{}}},\"node\":{node},\"tables\":[{tables}]}}",
      if f > 0 { ",\n" } else { "" },
      AT + (f as u64 + 1) * STEP,
      pol.seen.len(),
      placed[A],
      distinct[A],
      e.num_tiles(),
    );
    std::mem::swap(&mut cells, &mut before);
  }
  for (name, v) in [("cells_delta.bin", &cell_bin), ("req.bin", &req_bin), ("ids.bin", &ids_bin), ("slots_delta.bin", &slot_bin), ("history.bin", &hist)] {
    fs::write(out.join(name), v).unwrap();
  }
  let c = follow;
  fs::write(
    out.join("tree.json"),
    format!(
      "{{\"pattern\":\"squares.rle\",\"rule\":\"{}\",\"at\":{AT},\"step\":{STEP},\"base\":{A},\"frame\":[{},{},{},{}],\"frames\":{FRAMES},\"levels\":[{},{}],\"history_steps\":{},\"table_level\":{big},\"node_bytes\":{},\"follow\":[{},{}],\"kernel\":\"{}\",\n\"rows\":[\n{rows}\n]}}\n",
      rule.name(),
      fr.x,
      fr.y,
      fr.w,
      fr.h,
      LEVELS.start(),
      LEVELS.end(),
      AT / STEP + FRAMES as u64,
      std::mem::size_of::<ghl::cpu::hl::Node>(),
      c.0,
      c.1,
      e.window_kernel().unwrap_or_default(),
    ),
  )
  .unwrap();
  eprintln!("tree: {FRAMES} steps written; the node followed is centred at ({}, {})", c.0, c.1);
}
