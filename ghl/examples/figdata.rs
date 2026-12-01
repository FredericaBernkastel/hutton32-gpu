//! The data of the paper's headline figure (`research/tools/fig_overview.py`), computed by GHL on
//! one pattern, `squares.rle` under Hutton32: its state at each run length of the race
//! (`tests/fixtures/vs_golly_runlength.tsv`), and at one moment what each engine does with it.
//! Every part is checked before it is written:
//!
//! * the states come from the host recursion; at the moment shown, the rule's table applied to
//!   every cell of the frame gives the next state;
//! * the memo: the distinct 8×8 blocks of the frame are the base tiles the recursion interns when
//!   the frame is loaded;
//! * the CPU's tiles: the strips stepped in one generation are the engine's own report, and its
//!   cells end where the recursion's do;
//! * the GPU's active tiles: which tiles each dispatch of one epoch steps follows from the cells
//!   by the kernel's rule; the changes and live tiles so derived agree with the GPU's own record
//!   of that epoch, its last rectangle with the one computed here, and its cells with the host's;
//! * the GPU's active tiles on 2 × 2 Unit Life Cells (`ulc`, the figure's panel 4): the same, with
//!   one workgroup's tile and halo generation by generation;
//! * the quadtree and the memo (`quadtree`): the engine itself run from generation 0 in steps of 8
//!   generations; its nodes at the moment shown, the requests of the next step, the windows that
//!   missed and their tiles, the tables slot by slot; its cells before and after are the universe's;
//! * the light cone (`beam`): the r-pentomino under Life without death on the host one generation at
//!   a time (the live cells of every column), and on the GPU in epochs of 128 generations: each
//!   epoch's box and the rectangle of each of its dispatches, the last one equal to the engine's own,
//!   and the GPU's cells at the end equal to the host's. With `GHL_CANDIDATES` set, the seeds the
//!   author picked this one from (`candidates`).
//!
//!     cargo run --release -p ghl --example figdata [-- OUT_DIR]      (default research/out/figdata)

use std::{collections::HashMap, fmt::Write as _, fs, path::PathBuf};

use ghl::{
  cpu::{tiles::Tiles, Engine, FloorPolicy, Outcome},
  gpu::{
    brute::{DenseGrid, DenseKernels},
    GpuContext,
  },
  Config, Grid, Pattern, Rect, Regime, Rule, Universe,
};

/// the run lengths of the race whose states are shown (`research/logs/2026-11-29/ghl-squares-runlength.tsv`,
/// and for 2^22 generations `research/logs/2026-11-30/ghl-squares-runlength-4m.tsv`)
const LENGTHS: [u64; 7] = [1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 22];
/// the moment at which the engines are shown: the generation of the first design's overview
/// (`research/out/overview.json`, panels 1 and 2 of the headline figure)
const AT: u64 = 20_480;
/// one epoch of the GPU's active tiles: 32 dispatches of 16 generations, as the engine's epochs
/// start
const EPOCH: u64 = 512;
const K: u64 = 16;
/// free cells around the pattern's first bounding box in the frame, which is rounded out to the
/// CPU's 64×64 tiles
const MARGIN: i64 = 64;
/// where the frame sits in the GPU's grid: whole tiles of 64×48 cells, room for two epochs' reach
const GX: usize = 1024;
const GY: usize = 1056;

fn main() {
  let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
  let out = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| root.join("research/out/figdata"));
  fs::create_dir_all(&out).unwrap();
  let loaded = Pattern::load(root.join("research/patterns/misc/squares.rle")).expect("squares.rle");
  let rule = Rule::named(&loaded.rule).expect("the pattern's rule");
  let planes = rule.planes() as usize;
  let host = || Universe::new(rule.clone(), Config { regime: Some(Regime::HostRecursion), ..Config::cpu() }).expect("a universe");

  // ---- the states, from the host recursion -------------------------------------------------
  let mut u = host();
  u.load(&loaded.pattern, (0, 0)).unwrap();
  assert_eq!(u.base_tile_log2(), 3, "8x8 base tiles for a 32-state rule");
  let b0 = u.bounding_box().expect("live cells");
  let fx = (b0.x - MARGIN).div_euclid(64) * 64;
  let fy = (b0.y - MARGIN).div_euclid(64) * 64;
  let fw = ((b0.x + b0.w as i64 + MARGIN - fx + 63) / 64 * 64) as usize;
  let fh = ((b0.y + b0.h as i64 + MARGIN - fy + 63) / 64 * 64) as usize;
  let frame = Rect::new(fx, fy, fw as u64, fh as u64);
  let mut gen0 = vec![0u8; fw * fh];
  u.read_region(frame, &mut gen0);
  let mut wanted: Vec<u64> = LENGTHS.to_vec();
  wanted.extend([AT - EPOCH, AT - K, AT - 3, AT + 1, AT + 8]);
  wanted.extend((0..=EPOCH / K).map(|j| AT + K * j));
  wanted.sort_unstable();
  wanted.dedup();
  let mut snaps: HashMap<u64, Vec<u8>> = HashMap::new();
  let mut g = 0u64;
  let mut stats_at = None;
  for &w in &wanted {
    u.step(w - g);
    g = w;
    if let Some(b) = u.bounding_box() {
      assert!(b.x >= fx && b.y >= fy && b.x + b.w as i64 <= fx + fw as i64 && b.y + b.h as i64 <= fy + fh as i64, "generation {w}: cells left the frame");
    }
    let mut cells = vec![0u8; fw * fh];
    u.read_region(frame, &mut cells);
    snaps.insert(w, cells);
    if w == AT {
      stats_at = Some(u.stats());
    }
  }
  let stats_at = stats_at.unwrap();
  let at0 = &snaps[&AT];
  let at1 = &snaps[&(AT + 1)];
  let get = |s: &[u8], x: i64, y: i64| if x < 0 || y < 0 || x >= fw as i64 || y >= fh as i64 { 0 } else { s[y as usize * fw + x as usize] };
  // the rule's table (fields W, S, E, N, C) on every cell of the frame
  for y in 0..fh as i64 {
    for x in 0..fw as i64 {
      let next = rule.next(&[get(at0, x - 1, y), get(at0, x, y + 1), get(at0, x + 1, y), get(at0, x, y - 1), get(at0, x, y)]);
      assert_eq!(next, at1[y as usize * fw + x as usize], "the table and the recursion differ at ({x}, {y})");
    }
  }
  eprintln!("states: {} generations read; the table gives generation {} on all {} cells of the frame", wanted.len(), AT + 1, fw * fh);

  // ---- the memo's base tiles -----------------------------------------------------------------
  let (bw, bh) = (fw / 8, fh / 8);
  let mut ids: HashMap<[u8; 64], u32> = HashMap::new();
  let mut block_id: Vec<u32> = Vec::with_capacity(bw * bh);
  for by in 0..bh {
    for bx in 0..bw {
      let mut key = [0u8; 64];
      for r in 0..8 {
        let at = (by * 8 + r) * fw + bx * 8;
        key[r * 8..r * 8 + 8].copy_from_slice(&at0[at..at + 8]);
      }
      let n = ids.len() as u32;
      block_id.push(*ids.entry(key).or_insert(n));
    }
  }
  let empty_id = ids.get(&[0u8; 64]).copied();
  let mut v = host();
  v.load(&Pattern::Cells(Grid { w: fw, h: fh, cells: at0.clone() }), (fx, fy)).unwrap();
  let interned = v.stats().host_tiles;
  eprintln!("memo: {} blocks of 8x8, {} distinct (empty among them: {}); the recursion interned {} base tiles", bw * bh, ids.len(), empty_id.is_some(), interned);
  let non_empty = ids.len() - empty_id.is_some() as usize;
  assert!(interned as usize == ids.len() || interned as usize == non_empty + 1, "the recursion interned {interned} base tiles, the frame has {} distinct blocks", ids.len());

  // ---- the CPU's tiles: one generation ------------------------------------------------------
  let mut t = Tiles::new(&rule).expect("the CPU's tiles (AVX2 and a gate network)");
  fill(&mut t, &snaps[&(AT - 3)], fx, fy, fw, fh, planes);
  t.prepare();
  t.run(3, AT - 3, 1, None);
  assert_eq!(read_tiles(&t, fx, fy, fw, fh, planes), *at0, "the CPU's tiles reach the recursion's state");
  let (s0, t0) = (t.strip_gens, t.tile_gens);
  t.run(1, AT, 1, None);
  let last = t.last_generation();
  assert_eq!(last.len() as u64, t.tile_gens - t0);
  assert_eq!(last.iter().map(|l| l.1 as u64).sum::<u64>(), t.strip_gens - s0);
  assert_eq!(read_tiles(&t, fx, fy, fw, fh, planes), *at1, "the CPU's tiles end where the recursion does");
  eprintln!("CPU tiles: {} tiles held, {} stepped, {} strips of {} stepped", t.len(), last.len(), t.strip_gens - s0, 16 * last.len());

  // ---- the GPU's active tiles: one epoch ------------------------------------------------------
  let ctx = GpuContext::new().expect("a GPU");
  let k = DenseKernels::new(&ctx, &rule).expect("the kernels");
  assert_eq!(k.k_of(0), K);
  let (gx0, gy0) = (fx - GX as i64, fy - GY as i64);
  let (gw, gh) = (fw + 2 * GX, fh + 2 * GY);
  let mut first = Grid::new(gw, gh);
  first.blit(&Grid { w: fw, h: fh, cells: snaps[&(AT - EPOCH)].clone() }, GX, GY);
  let mut d = DenseGrid::new(&ctx, &k, gw as u64, gh as u64, gx0, gy0, Some(&first)).expect("a grid");
  let (tw, th) = d.tile_cells();
  assert_eq!((tw, th), (64, 48));
  assert!(GX % tw as usize == 0 && GY % th as usize == 0);
  d.set_variant(0);
  // the epoch before: its first dispatch steps every tile (nothing is known about the cells yet)
  d.step(&ctx, &k, EPOCH, AT - EPOCH, true);
  d.refresh(&ctx, &k);
  let live = d.live_box().expect("live cells");
  let (ntx, nty) = (d.ntx as usize, d.nty as usize);
  let rects: Vec<(u32, u32, u32, u32)> = (0..EPOCH / K).map(|j| within(live, (K * (j + 1)) as i64, gx0, gy0, tw as i64, th as i64, d.ntx, d.nty)).collect();
  d.step(&ctx, &k, EPOCH, AT, true);
  assert_eq!(d.region(), rects.last().copied(), "the last dispatch covered the rectangle computed here");
  d.refresh(&ctx, &k);
  let rec = d.activity;
  let end = d.download(&ctx);
  for y in 0..gh {
    for x in 0..gw {
      let inside = (GX..GX + fw).contains(&x) && (GY..GY + fh).contains(&y);
      let want = if inside { snaps[&(AT + EPOCH)][(y - GY) * fw + x - GX] } else { 0 };
      assert_eq!(end.cells[y * gw + x], want, "the GPU and the recursion differ at ({x}, {y}) of the grid");
    }
  }
  let flags_of = |a: &[u8], b: &[u8]| tile_flags(a, b, fw, fh, GX, GY, tw as usize, th as usize, ntx, nty, K as usize);
  let wakes = |f: &[u32], tx: i64, ty: i64| woken(f, ntx, nty, tx, ty);
  let mut prev = flags_of(&snaps[&(AT - K)], at0);
  let (mut sum_changed, mut sum_live) = (0u64, 0u64);
  let mut fbox: Option<(u32, u32, u32, u32)> = None;
  let mut dispatches = String::new();
  for j in 0..(EPOCH / K) as usize {
    let cur = flags_of(&snaps[&(AT + K * j as u64)], &snaps[&(AT + K * (j as u64 + 1))]);
    let r = rects[j];
    let mut woken = Vec::new();
    let (mut changed, mut lives) = (0u32, 0u32);
    for ty in 0..nty as u32 {
      for tx in 0..ntx as u32 {
        let i = ty as usize * ntx + tx as usize;
        let inside = (r.0..r.2).contains(&tx) && (r.1..r.3).contains(&ty);
        if !inside {
          assert_eq!(cur[i], 0, "dispatch {j}: tile ({tx}, {ty}) outside the light cone holds cells");
          continue;
        }
        let w = wakes(&prev, tx as i64, ty as i64);
        assert!(w || cur[i] & 1 == 0, "dispatch {j}: tile ({tx}, {ty}) changed without being stepped");
        if w {
          woken.push((tx, ty));
        }
        let f = cur[i];
        if f != 0 {
          fbox = Some(match fbox {
            None => (tx, ty, tx + 1, ty + 1),
            Some(b) => (b.0.min(tx), b.1.min(ty), b.2.max(tx + 1), b.3.max(ty + 1)),
          });
        }
        changed += f & 1;
        lives += f >> 1 & 1;
      }
    }
    sum_changed += changed as u64;
    sum_live += lives as u64;
    let tiles = (r.2 - r.0) * (r.3 - r.1);
    let list: Vec<String> = woken.iter().map(|(x, y)| format!("[{x},{y}]")).collect();
    let _ = write!(
      dispatches,
      "{}{{\"rect\":[{},{},{},{}],\"listed\":{},\"changed\":{changed},\"live\":{lives},\"stepped\":[{}]}}",
      if j > 0 { "," } else { "" },
      r.0,
      r.1,
      r.2,
      r.3,
      tiles >= d.list_from,
      list.join(",")
    );
    prev = cur;
  }
  let per = EPOCH / K;
  assert_eq!(rec.changed as u64, sum_changed / per, "changed tiles per dispatch: the GPU's record");
  assert_eq!(rec.live as u64, sum_live / per, "live tiles per dispatch: the GPU's record");
  assert_eq!(rec.tiles, fbox, "the box of flagged tiles: the GPU's record");
  eprintln!("GPU: {} dispatches, {} tile-steps of changed tiles, {} of live tiles; the GPU's record agrees; its cells equal the host's", per, sum_changed, sum_live);

  // ---- write ----------------------------------------------------------------------------------
  let mut files = String::new();
  for (i, &w) in wanted.iter().enumerate() {
    if LENGTHS.contains(&w) || w == AT || w == AT + 1 || w == AT - 3 {
      let name = format!("state_{w}.bin");
      fs::write(out.join(&name), &snaps[&w]).unwrap();
      let pop = snaps[&w].iter().filter(|&&c| c != 0).count();
      let _ = write!(files, "{}{{\"generation\":{w},\"file\":\"{name}\",\"population\":{pop}}}", if files.is_empty() { "" } else { "," });
      let _ = i;
    }
  }
  let blocks: Vec<u8> = block_id.iter().flat_map(|v| v.to_le_bytes()).collect();
  fs::write(out.join("blocks.bin"), blocks).unwrap();
  let palette: Vec<String> = rule.palette().iter().map(|c| format!("[{},{},{}]", c[0], c[1], c[2])).collect();
  let levels: Vec<String> = stats_at.levels.iter().map(|l| format!("[{},{},{}]", l.0, l.1, l.2)).collect();
  let cpu: Vec<String> = last.iter().map(|((x, y), s, m)| format!("[{x},{y},{s},{m}]")).collect();
  let json = format!(
    "{{\"pattern\":\"squares.rle\",\"rule\":\"{}\",\"states\":{},\"palette\":[{}],\n\
     \"frame\":{{\"x\":{fx},\"y\":{fy},\"w\":{fw},\"h\":{fh}}},\"at\":{AT},\"lengths\":[{}],\n\
     \"states_files\":[{files}],\n\
     \"table_checked\":{},\n\
     \"memo\":{{\"base\":8,\"blocks_w\":{bw},\"blocks_h\":{bh},\"file\":\"blocks.bin\",\"distinct\":{},\"empty_id\":{},\"interned\":{interned},\"nodes\":{},\"tiles\":{},\"levels\":[{}]}},\n\
     \"cpu_tiles\":{{\"side\":64,\"strip_rows\":4,\"held\":{},\"tiles\":[{}],\"tile_gens\":{},\"strip_gens\":{}}},\n\
     \"gpu\":{{\"tile_w\":{tw},\"tile_h\":{th},\"k\":{K},\"origin\":[{gx0},{gy0}],\"ntx\":{ntx},\"nty\":{nty},\"frame_at\":[{GX},{GY}],\"live_box\":[{},{},{},{}],\"list_from\":{},\n\
     \"record\":{{\"changed\":{},\"live\":{},\"box\":{}}},\"sum_changed\":{sum_changed},\"sum_live\":{sum_live},\"dispatches\":[{dispatches}]}}}}\n",
    rule.name(),
    rule.states(),
    palette.join(","),
    LENGTHS.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","),
    fw * fh,
    ids.len(),
    empty_id.map_or("null".to_string(), |v| v.to_string()),
    stats_at.host_nodes,
    stats_at.host_tiles,
    levels.join(","),
    t.len(),
    cpu.join(","),
    t.tile_gens - t0,
    t.strip_gens - s0,
    live.0,
    live.1,
    live.2,
    live.3,
    d.list_from,
    rec.changed,
    rec.live,
    rec.tiles.map_or("null".to_string(), |b| format!("[{},{},{},{}]", b.0, b.1, b.2, b.3)),
  );
  fs::write(out.join("figdata.json"), json).unwrap();
  eprintln!("written {}", out.join("figdata.json").display());
  ulc(&root, &out, &ctx);
  // panel 3's picture: the cells from the universe's (0, 0), the size of the first design's picture of them
  quadtree(&out, &rule, &gen0, at0, &snaps[&(AT + 8)], fx, fy, fw, fh, (650, 423));
  if std::env::var("GHL_CANDIDATES").is_ok() {
    candidates(&out);
  }
  // the light cone on a seed of a few cells that grows without end: the r-pentomino under Life without
  // death (the author's pick of the candidates below, 2026-11-30)
  let mut pent = Grid::new(3, 3);
  for (x, y) in [(1, 0), (2, 0), (0, 1), (1, 1), (1, 2)] {
    pent.cells[y * 3 + x] = 1;
  }
  beam(&out, &ctx, "lwod", "B3/S012345678", "the r-pentomino", &pent);
}

/// A policy that brute-forces at the floor only and, while `on`, records every request of a step.
struct Recorder {
  a: usize,
  on: bool,
  seen: Vec<(usize, u32, i64, i64, u8)>,
}

impl FloorPolicy for Recorder {
  fn floor(&mut self, _: i64, _: i64, _: usize) -> usize {
    self.a
  }
  fn record(&mut self, _: i64, _: i64, _: usize, _: Outcome) {}
  fn record_node(&mut self, l: usize, id: u32, cx: i64, cy: i64, o: Outcome) {
    if self.on {
      let o = match o {
        Outcome::Hit => 0,
        Outcome::Descend => 1,
        Outcome::Brute => 2,
      };
      self.seen.push((l, id, cx, cy, o));
    }
  }
}

/// The engine's cells (root of `level` at `(ox, oy)`) are the frame's, and nothing lies outside it.
#[allow(clippy::too_many_arguments)]
fn same_cells(e: &Engine, root: u32, level: usize, ox: i64, oy: i64, cells: &[u8], fx: i64, fy: i64, fw: usize, fh: usize) {
  let g = e.expand(root, level);
  let mut live = 0usize;
  for y in 0..g.h {
    for x in 0..g.w {
      let (ax, ay) = (ox + x as i64 - fx, oy + y as i64 - fy);
      let want = if ax >= 0 && ay >= 0 && (ax as usize) < fw && (ay as usize) < fh { cells[ay as usize * fw + ax as usize] } else { 0 };
      assert_eq!(g.cells[y * g.w + x], want, "the engine and the frame differ at ({}, {})", ox + x as i64, oy + y as i64);
      live += (want != 0) as usize;
    }
  }
  assert_eq!(live, cells.iter().filter(|&&c| c != 0).count(), "the engine's root holds every live cell of the frame");
}

/// The quadtree and the memo of the host's recursion at the moment shown, from a run of the engine itself:
/// `squares.rle` stepped from generation 0 in steps of 8 generations, base tiles of 8 x 8 cells, the floor
/// one level above them. Written: every node with a live cell at generation `AT` (as the engine holds
/// them: the root's place is the run's), and what the next step asked of the memo: the requests per level,
/// the floor windows that were not in it (brute-forced), and one missed node of 32 x 32 cells with the 64 x
/// 64 cells around it as IDs, and its result. Checked: the engine's cells before and after that step are
/// the universe's, the base tiles are the frame's cells, and the result's cells are the frame's 8
/// generations later.
#[allow(clippy::too_many_arguments)]
fn quadtree(out: &std::path::Path, rule: &Rule, gen0: &[u8], at: &[u8], next: &[u8], fx: i64, fy: i64, fw: usize, fh: usize, pic: (i64, i64)) {
  let (a, k) = (3usize, 3usize);
  let mut e = Engine::new(rule, a, k);
  let (mut root, mut level) = e.from_grid(&Grid { w: fw, h: fh, cells: gen0.to_vec() });
  let (mut ox, mut oy) = (fx, fy);
  let mut pol = Recorder { a, on: false, seen: Vec::new() };
  for _ in 0..AT >> k {
    (root, level, ox, oy) = e.step_root_at(root, level, ox, oy, a + 3, &mut pol);
  }
  same_cells(&e, root, level, ox, oy, at, fx, fy, fw, fh);
  let empty: Vec<u32> = (0..=level).map(|l| if l >= a { e.empty(l) } else { 0 }).collect();
  let mut nodes: Vec<(usize, i64, i64, u32)> = Vec::new();
  let mut stack = vec![(level, ox, oy, root)];
  while let Some((l, x, y, id)) = stack.pop() {
    if id == empty[l] {
      continue;
    }
    nodes.push((l, x, y, id));
    if l > a {
      let ch = e.ch(l, id);
      let h = 1i64 << (l - 1);
      for (q, &c) in ch.iter().enumerate() {
        stack.push((l - 1, x + (q as i64 % 2) * h, y + (q as i64 / 2) * h, c));
      }
    }
  }
  let cell = |s: &[u8], x: i64, y: i64| {
    let (ax, ay) = (x - fx, y - fy);
    if ax >= 0 && ay >= 0 && (ax as usize) < fw && (ay as usize) < fh { s[ay as usize * fw + ax as usize] } else { 0 }
  };
  for &(l, x, y, id) in nodes.iter().filter(|n| n.0 == a) {
    let t = e.tile_cells(id);
    let side = 1i64 << l;
    for j in 0..side {
      for i in 0..side {
        assert_eq!(t[(j * side + i) as usize], cell(at, x + i, y + j), "base tile at ({x}, {y}) differs from the frame");
      }
    }
  }
  let mut levels = String::new();
  for l in a..=level {
    let placed = nodes.iter().filter(|n| n.0 == l).count();
    let distinct: std::collections::HashSet<u32> = nodes.iter().filter(|n| n.0 == l).map(|n| n.3).collect();
    let _ = write!(levels, "{}{{\"level\":{l},\"side\":{},\"placed\":{placed},\"distinct\":{}}}", if l > a { "," } else { "" }, 1usize << l, distinct.len());
  }
  nodes.sort_unstable();
  let list: Vec<String> = nodes.iter().map(|&(l, x, y, id)| format!("[{l},{x},{y},{id}]")).collect();

  // the next step, recorded
  pol.on = true;
  let (r2, l2, x2, y2) = e.step_root_at(root, level, ox, oy, a + 3, &mut pol);
  same_cells(&e, r2, l2, x2, y2, next, fx, fy, fw, fh);
  let top = pol.seen.iter().map(|s| s.0).max().unwrap();
  let mut requests = String::new();
  for l in a + 1..=top {
    let n = |o: u8| pol.seen.iter().filter(|s| s.0 == l && s.4 == o).count();
    let _ = write!(requests, "{}[{l},{},{},{}]", if l > a + 1 { "," } else { "" }, n(0), n(1), n(2));
  }
  let brute: Vec<String> = pol.seen.iter().filter(|s| s.0 == a + 1 && s.4 == 2).map(|s| format!("[{},{}]", s.2, s.3)).collect();
  // the tables after that step: per level, how far the nodes lie from their home slots
  let mut tables = String::new();
  let mut biggest = (0usize, a + 1);
  for l in a + 1..e.levels.len() {
    let lv = &e.levels[l];
    if lv.nodes.is_empty() {
      continue;
    }
    let d = lv.slot_displacements();
    let n = |lo: u32, hi: u32| d.iter().flatten().filter(|&&x| x >= lo && x <= hi).count();
    let sum: u64 = d.iter().flatten().map(|&v| v as u64).sum();
    assert_eq!(d.iter().flatten().count(), lv.nodes.len(), "every node of the level has a slot");
    let _ = write!(
      tables,
      "{}{{\"level\":{l},\"nodes\":{},\"results\":{},\"slots\":{},\"home\":{},\"d1\":{},\"d2\":{},\"d3\":{},\"displacement\":{sum},\"bytes\":{}}}",
      if tables.is_empty() { "" } else { "," },
      lv.nodes.len(),
      lv.results(),
      d.len(),
      n(0, 0),
      n(1, 1),
      n(2, 2),
      n(3, u32::MAX),
      lv.memory_bytes()
    );
    if lv.nodes.len() > biggest.0 {
      biggest = (lv.nodes.len(), l);
    }
  }
  let table_map: String = e.levels[biggest.1].slot_displacements().iter().take(3840).map(|v| v.map_or('.', |x| char::from(b'0' + x.min(3) as u8))).collect();
  // the floor windows of the step that were not in the memo: their cells, and the tile each gave
  let mut seen_ids = std::collections::HashSet::new();
  let mut wins: Vec<(usize, i64, i64, u32)> = Vec::new();
  for s in pol.seen.iter().filter(|s| s.0 == a + 1 && s.4 == 2) {
    if seen_ids.insert(s.1) {
      let g = e.expand(s.1, a + 1);
      // the windows drawn are those with the most different states, then the most live cells
      let states: std::collections::HashSet<u8> = g.cells.iter().copied().collect();
      wins.push((states.len() * 1000 + g.cells.iter().filter(|&&c| c != 0).count(), s.2, s.3, s.1));
    }
  }
  let distinct_wins = wins.len();
  wins.sort_by(|x, y| y.0.cmp(&x.0).then(x.3.cmp(&y.3)));
  let mut floor = String::new();
  for &(_, wx, wy, id) in wins.iter().take(35) {
    let g = e.expand(id, a + 1);
    let res = e.levels[a + 1].nodes[id as usize].res;
    let t = e.tile_cells(res);
    // the rule's table on the window with nothing outside, 4 generations: its centre is the tile
    let mut cur = g.cells.clone();
    for _ in 0..4 {
      let at = |x: i64, y: i64| if x < 0 || y < 0 || x >= 16 || y >= 16 { 0 } else { cur[(y * 16 + x) as usize] };
      let mut nx = vec![0u8; 256];
      for y in 0..16i64 {
        for x in 0..16i64 {
          nx[(y * 16 + x) as usize] = rule.next(&[at(x - 1, y), at(x, y + 1), at(x + 1, y), at(x, y - 1), at(x, y)]);
        }
      }
      cur = nx;
    }
    for y in 0..8 {
      for x in 0..8 {
        assert_eq!(cur[(y + 4) * 16 + x + 4], t[y * 8 + x], "a floor window's tile is not its centre 4 generations later");
      }
    }
    let _ = write!(floor, "{}{{\"x\":{},\"y\":{},\"cells\":{:?},\"result\":{:?}}}", if floor.is_empty() { "" } else { "," }, wx - 8, wy - 8, g.cells, t);
  }
  let kernel = e.window_kernel().unwrap_or_default();
  // one missed node two levels above the base tiles, inside the picture, with the most different squares around it
  let ids16 = |e: &mut Engine, x0: i64, y0: i64| -> Option<Vec<u32>> {
    let mut g = Grid::new(64, 64);
    for y in 0..64 {
      for x in 0..64 {
        g.cells[y * 64 + x] = cell(at, x0 + x as i64, y0 + y as i64);
      }
    }
    let (mut id, mut lv) = e.from_grid(&g);
    while lv > a + 3 {
      id = e.ch(lv, id)[0];
      lv -= 1;
    }
    if lv != a + 3 {
      return None;
    }
    let big = e.ch(lv, id);
    let mut ids = vec![0u32; 16];
    for (q, &b) in big.iter().enumerate() {
      for (r, &c) in e.ch(lv - 1, b).iter().enumerate() {
        ids[((q / 2) * 2 + r / 2) * 4 + (q % 2) * 2 + r % 2] = c;
      }
    }
    Some(ids)
  };
  let mut best: Option<(i64, u32, i64, i64, Vec<u32>)> = None;
  let missed: Vec<(u32, i64, i64)> = pol.seen.iter().filter(|s| s.0 == a + 2 && s.4 == 1).map(|s| (s.1, s.2, s.3)).collect();
  let e4 = e.empty(a + 1);
  for (id, cx, cy) in missed {
    if cx - 32 < 0 || cy - 32 < 0 || cx + 32 > pic.0 || cy + 32 > pic.1 {
      continue;
    }
    let Some(ids) = ids16(&mut e, cx - 32, cy - 32) else { continue };
    let ch = e.ch(a + 2, id);
    assert_eq!([ids[5], ids[6], ids[9], ids[10]], ch, "the node's four IDs are the squares' in the middle");
    let distinct: std::collections::HashSet<u32> = ids.iter().copied().collect();
    let score = 100 * (distinct.len() as i64 - 3 * ids.iter().filter(|&&v| v == e4).count() as i64) - (cx - pic.0 / 2).abs() / 16 - (cy - pic.1 / 2).abs() / 16;
    if best.as_ref().is_none_or(|b| score > b.0) {
      best = Some((score, id, cx, cy, ids));
    }
  }
  let (_, wid, cx, cy, ids) = best.expect("a missed node inside the picture");
  let res = e.levels[a + 2].nodes[wid as usize].res;
  let rc = e.expand(res, a + 1);
  assert_eq!((rc.w, rc.h), (16, 16));
  for y in 0..16 {
    for x in 0..16 {
      assert_eq!(rc.cells[y * 16 + x], cell(next, cx - 8 + x as i64, cy - 8 + y as i64), "the node's result is the frame's cells 8 generations later");
    }
  }
  let json = format!(
    "{{\"generation\":{AT},\"step\":{},\"base_level\":{a},\"root_level\":{level},\"origin\":[{ox},{oy}],\"node_bytes\":{},\"levels\":[{levels}],\"nodes\":[{}],\n\
     \"requests\":[{requests}],\"brute\":[{}],\n\
     \"zoom\":{{\"x\":{},\"y\":{},\"ids\":{:?},\"empty\":{e4},\"node\":{wid},\"result\":{res},\"result_cells\":{:?}}},\n\
     \"tables\":[{tables}],\"table_level\":{},\"table_map\":\"{table_map}\",\n\
     \"floor\":{{\"count\":{},\"distinct\":{distinct_wins},\"gens\":4,\"kernel\":\"{kernel}\",\"windows\":[{floor}]}}}}\n",
    1usize << k,
    std::mem::size_of::<ghl::cpu::hl::Node>(),
    list.join(","),
    brute.join(","),
    cx - 32,
    cy - 32,
    ids,
    rc.cells,
    biggest.1,
    brute.len()
  );
  fs::write(out.join("quadtree.json"), json).unwrap();
  eprintln!("quadtree: root of level {level} at ({ox}, {oy}), {} nodes with cells; the step from {AT}: {} requests, {} floor windows brute-forced", nodes.len(), pol.seen.len(), brute.len());
}

/// Candidates for the light cone's example: seeds under Life-like rules, run on the host for `BEAM_GENS`
/// generations inside a window that holds everything spreading at no more than 0.3 cells a generation.
/// A candidate is dropped when its cells die, or spread faster than that; a named pattern, when it does
/// not end with its known population. Written per candidate: the live cells of every column and
/// generation, the box per generation.
fn candidates(out: &std::path::Path) {
  let pat = |rows: &[&str]| -> Grid {
    let mut g = Grid::new(rows[0].len(), rows.len());
    for (y, r) in rows.iter().enumerate() {
      for (x, c) in r.bytes().enumerate() {
        g.cells[y * g.w + x] = (c == b'O') as u8;
      }
    }
    g
  };
  let rpent = pat(&[".OO", "OO.", ".O."]);
  let acorn = pat(&[".O.....", "...O...", "OO..OOO"]);
  let rabbits = pat(&["O...OOO", "OOO..O.", ".O....."]);
  let bunnies = pat(&["O.....O.", "..O...O.", "..O..O.O", ".O.O...."]);
  // (name, rule, what it is, the seed, for a named pattern: a generation by which it has settled and its population then)
  let list: Vec<(&str, &str, &str, Grid, Option<(u64, u64)>)> = vec![
    ("life-rpentomino", "B3/S23", "the r-pentomino", rpent.clone(), Some((1200, 116))),
    ("life-acorn", "B3/S23", "the acorn", acorn, Some((6000, 633))),
    ("life-rabbits", "B3/S23", "rabbits", rabbits, Some((18000, 1744))),
    ("life-bunnies", "B3/S23", "bunnies", bunnies, Some((18000, 1744))),
    ("life-soup16", "B3/S23", "a random 16 x 16 soup", soup(16, 1), None),
    ("life-soup24", "B3/S23", "a random 24 x 24 soup", soup(24, 1), None),
    ("life-soup32", "B3/S23", "a random 32 x 32 soup", soup(32, 1), None),
    ("life-soup32b", "B3/S23", "a random 32 x 32 soup (seed 2)", soup(32, 2), None),
    ("highlife-rpentomino", "B36/S23", "the r-pentomino", rpent.clone(), None),
    ("highlife-soup24", "B36/S23", "a random 24 x 24 soup", soup(24, 1), None),
    ("drylife-soup24", "B37/S23", "a random 24 x 24 soup", soup(24, 1), None),
    ("pedestrian-soup24", "B38/S23", "a random 24 x 24 soup", soup(24, 1), None),
    ("honeylife-soup24", "B38/S238", "a random 24 x 24 soup", soup(24, 1), None),
    ("pseudolife-soup24", "B357/S238", "a random 24 x 24 soup", soup(24, 1), None),
    ("maze-soup16", "B3/S12345", "a random 16 x 16 soup", soup(16, 1), None),
    ("mazectric-soup16", "B3/S1234", "a random 16 x 16 soup", soup(16, 1), None),
    ("coral-soup32", "B3/S45678", "a random 32 x 32 soup", soup(32, 1), None),
    ("stains-soup24", "B3678/S235678", "a random 24 x 24 soup", soup(24, 1), None),
    ("coagulations-soup24", "B378/S235678", "a random 24 x 24 soup", soup(24, 1), None),
    ("amoeba-soup24", "B357/S1358", "a random 24 x 24 soup", soup(24, 1), None),
    ("morley-soup24", "B368/S245", "a random 24 x 24 soup", soup(24, 1), None),
    ("2x2-soup24", "B36/S125", "a random 24 x 24 soup", soup(24, 1), None),
    ("daynight-soup32", "B3678/S34678", "a random 32 x 32 soup", soup(32, 1), None),
    ("diamoeba-soup32", "B35678/S5678", "a random 32 x 32 soup", soup(32, 1), None),
    ("lwod-rpentomino", "B3/S012345678", "the r-pentomino", rpent, None),
    ("flock-soup24", "B3/S12", "a random 24 x 24 soup", soup(24, 1), None),
    ("gems-soup32", "B3457/S4568", "a random 32 x 32 soup", soup(32, 1), None),
    ("assimilation-soup32", "B345/S4567", "a random 32 x 32 soup", soup(32, 1), None),
  ];
  let (lo, hi) = (-400i64, 432i64);
  let side = (hi - lo) as usize;
  let window = Rect::new(lo, lo, side as u64, side as u64);
  let mut cells = vec![0u8; side * side];
  let mut meta = String::new();
  for (name, rule_name, what, seed, known) in list {
    let rule = match Rule::named(rule_name) {
      Ok(r) => r,
      Err(_) => {
        eprintln!("candidate {name}: the rule {rule_name} is not read");
        continue;
      }
    };
    let host = || {
      let mut u = Universe::new(rule.clone(), Config { regime: Some(Regime::HostRecursion), ..Config::cpu() }).unwrap();
      u.load(&Pattern::Cells(seed.clone()), (0, 0)).unwrap();
      u
    };
    if let Some((g, p)) = known {
      let mut v = host();
      v.step(g);
      if v.stats().population != p {
        eprintln!("candidate {name}: population {} at generation {g}, not {p}: not the pattern of that name", v.stats().population);
        continue;
      }
    }
    let mut u = host();
    let mut counts: Vec<u8> = Vec::with_capacity((BEAM_GENS as usize + 1) * side * 2);
    let mut boxes = String::new();
    let mut verdict = String::from("ok");
    let (mut last, mut pop_end) = ((0i64, 0i64), 0u64);
    for g in 0..=BEAM_GENS {
      let Some(b) = u.bounding_box() else {
        verdict = format!("died at generation {g}");
        break;
      };
      let (x0, x1, y0, y1) = (b.x, b.x + b.w as i64, b.y, b.y + b.h as i64);
      let reach = (0.3 * g as f64) as i64 + 40;
      if x0 < -reach || y0 < -reach || x1 > seed.w as i64 + reach || y1 > seed.h as i64 + reach {
        verdict = format!("too fast at generation {g}");
        break;
      }
      last = (x0, x1);
      let _ = write!(boxes, "{}[{x0},{x1}]", if g > 0 { "," } else { "" });
      u.read_region(window, &mut cells);
      pop_end = 0;
      for x in 0..side {
        let n = (0..side).filter(|&y| cells[y * side + x] != 0).count() as u16;
        pop_end += n as u64;
        counts.extend_from_slice(&n.to_le_bytes());
      }
      if g < BEAM_GENS {
        u.step(1);
      }
    }
    eprintln!("candidate {name} ({rule_name}): {verdict}");
    if verdict == "ok" {
      fs::write(out.join(format!("cand_{name}.bin")), &counts).unwrap();
      let _ = write!(
        meta,
        "{}{{\"name\":\"{name}\",\"rule\":\"{}\",\"seed\":\"{what}\",\"seed_size\":[{},{}],\"seed_cells\":{},\"x\":[{lo},{hi}],\"gens\":{BEAM_GENS},\"population\":{pop_end},\"end\":[{},{}],\"boxes\":[{boxes}],\"counts\":\"cand_{name}.bin\"}}",
        if meta.is_empty() { "" } else { ",\n" },
        rule.name(),
        seed.w,
        seed.h,
        seed.cells.iter().filter(|&&c| c != 0).count(),
        last.0,
        last.1
      );
    }
  }
  fs::write(out.join("candidates.json"), format!("[{meta}]\n")).unwrap();
}

/// generations of the beam, the GPU's epochs in it, and what the seed can reach: the window counted
const BEAM_GENS: u64 = 1024;
const BEAM_EPOCH: u64 = 128;
const BEAM_X: (i64, i64) = (-1088, 1104);

/// The light cone on a seed that spreads: `seed` under `rule` on the host one generation at a time (the
/// live cells of every column), and on the GPU in epochs: each epoch's box and the rectangle of each of
/// its dispatches, the last one equal to the engine's own, and the GPU's cells at the end the host's.
fn beam(out: &std::path::Path, ctx: &GpuContext, name: &str, rule_name: &str, what: &str, seed: &Grid) {
  assert!(seed.w <= 16 && seed.h <= 16);
  let rule = Rule::named(rule_name).expect("the rule");
  let mut u = Universe::new(rule.clone(), Config { regime: Some(Regime::HostRecursion), ..Config::cpu() }).unwrap();
  u.load(&Pattern::Cells(seed.clone()), (0, 0)).unwrap();
  let side = (BEAM_X.1 - BEAM_X.0) as usize;
  let window = Rect::new(BEAM_X.0, BEAM_X.0, side as u64, side as u64);
  let mut counts: Vec<u8> = Vec::with_capacity((BEAM_GENS as usize + 1) * side * 2);
  let mut boxes = String::new();
  let mut cells = vec![0u8; side * side];
  let mut population = Vec::new();
  for g in 0..=BEAM_GENS {
    let b = u.bounding_box().expect("live cells");
    assert!(b.x >= BEAM_X.0 && b.y >= BEAM_X.0 && b.x + b.w as i64 <= BEAM_X.1 && b.y + b.h as i64 <= BEAM_X.1, "generation {g}: cells beyond the window");
    let _ = write!(boxes, "{}[{},{}]", if g > 0 { "," } else { "" }, b.x, b.x + b.w as i64);
    u.read_region(window, &mut cells);
    let mut pop = 0u64;
    for x in 0..side {
      let n = (0..side).filter(|&y| cells[y * side + x] != 0).count() as u16;
      pop += n as u64;
      counts.extend_from_slice(&n.to_le_bytes());
    }
    population.push(pop.to_string());
    if g < BEAM_GENS {
      u.step(1);
    }
  }
  let k = DenseKernels::new(ctx, &rule).expect("the kernels");
  assert_eq!(k.k_of(0), K);
  let (gx0, gy0) = (-1280i64, -1296i64);
  let (gw, gh) = (2560usize, 2592usize);
  let mut first = Grid::new(gw, gh);
  first.blit(seed, (-gx0) as usize, (-gy0) as usize);
  let mut d = DenseGrid::new(ctx, &k, gw as u64, gh as u64, gx0, gy0, Some(&first)).expect("a grid");
  let (tw, th) = d.tile_cells();
  d.set_variant(0);
  let mut epochs = String::new();
  for e in 0..BEAM_GENS / BEAM_EPOCH {
    let live = d.live_box().expect("live cells");
    let rects: Vec<(u32, u32, u32, u32)> = (0..BEAM_EPOCH / K).map(|j| within(live, (K * (j + 1)) as i64, gx0, gy0, tw as i64, th as i64, d.ntx, d.nty)).collect();
    d.step(ctx, &k, BEAM_EPOCH, e * BEAM_EPOCH, true);
    assert_eq!(d.region(), rects.last().copied(), "epoch {e}: the last dispatch covered the rectangle computed here");
    d.refresh(ctx, &k);
    let r: Vec<String> = rects.iter().map(|r| format!("[{},{},{},{}]", r.0, r.1, r.2, r.3)).collect();
    let _ = write!(epochs, "{}{{\"live\":[{},{},{},{}],\"rects\":[{}]}}", if e > 0 { "," } else { "" }, live.0, live.1, live.2, live.3, r.join(","));
  }
  let end = d.download(ctx);
  for y in 0..side {
    for x in 0..side {
      let (gx, gy) = ((BEAM_X.0 + x as i64 - gx0) as usize, (BEAM_X.0 + y as i64 - gy0) as usize);
      assert_eq!(end.cells[gy * gw + gx], cells[y * side + x], "the GPU and the host differ at ({}, {})", BEAM_X.0 + x as i64, BEAM_X.0 + y as i64);
    }
  }
  fs::write(out.join(format!("beam_{name}_counts.bin")), &counts).unwrap();
  let seed_rows: Vec<String> = (0..seed.h).map(|y| format!("\"{}\"", (0..seed.w).map(|x| if seed.cells[y * seed.w + x] != 0 { 'o' } else { '.' }).collect::<String>())).collect();
  let json = format!(
    "{{\"name\":\"{name}\",\"seed\":\"{what}\",\"seed_rows\":[{}],\"rule\":\"{}\",\"gens\":{BEAM_GENS},\"epoch\":{BEAM_EPOCH},\"k\":{K},\"tile_w\":{tw},\"tile_h\":{th},\
     \"origin\":[{gx0},{gy0}],\"x\":[{},{}],\"counts\":\"beam_{name}_counts.bin\",\"population\":[{}],\"boxes\":[{boxes}],\"epochs\":[{epochs}]}}\n",
    seed_rows.join(","),
    rule.name(),
    BEAM_X.0,
    BEAM_X.1,
    population.join(",")
  );
  fs::write(out.join(format!("beam_{name}.json")), json).unwrap();
  eprintln!("beam {name}: {} generations on the host, population {} at the end; {} epochs on the GPU, its cells equal the host's", BEAM_GENS, population.last().unwrap(), BEAM_GENS / BEAM_EPOCH);
}

/// The flag a dispatch from cells `a` to cells `b` writes per tile of the grid (kernels::active_tile):
/// bit 0 the tile's cells changed, bit 1 one of them is live, bits 2 to 5 a change within `k` cells
/// of its top, bottom, left and right edge. `a` and `b` are a frame of `fw` × `fh` cells at (`gx`,
/// `gy`) in a grid of `ntx` × `nty` tiles of `tw` × `th` cells; outside the frame the grid is empty.
#[allow(clippy::too_many_arguments)]
fn tile_flags(a: &[u8], b: &[u8], fw: usize, fh: usize, gx: usize, gy: usize, tw: usize, th: usize, ntx: usize, nty: usize, k: usize) -> Vec<u32> {
  let mut f = vec![0u32; ntx * nty];
  for y in 0..fh {
    for x in 0..fw {
      let (cx, cy) = (x + gx, y + gy);
      let i = (cy / th) * ntx + cx / tw;
      let (ix, iy) = (cx % tw, cy % th);
      let (va, vb) = (a[y * fw + x], b[y * fw + x]);
      if vb != 0 {
        f[i] |= 2;
      }
      if va != vb {
        f[i] |= 1;
        if iy < k {
          f[i] |= 4;
        }
        if iy >= th - k {
          f[i] |= 8;
        }
        if ix < k {
          f[i] |= 16;
        }
        if ix >= tw - k {
          f[i] |= 32;
        }
      }
    }
  }
  f
}

/// Cells of tile (`tx`, `ty`) of the grid that differ between frames `a` and `b` (as in `tile_flags`).
#[allow(clippy::too_many_arguments)]
fn changed_cells(a: &[u8], b: &[u8], fw: usize, fh: usize, gx: usize, gy: usize, tx: usize, ty: usize, tw: usize, th: usize) -> usize {
  let mut n = 0;
  for y in ty * th..(ty + 1) * th {
    for x in tx * tw..(tx + 1) * tw {
      if (gx..gx + fw).contains(&x) && (gy..gy + fh).contains(&y) {
        let i = (y - gy) * fw + x - gx;
        n += (a[i] != b[i]) as usize;
      }
    }
  }
  n
}

/// One generation of Life on `w` × `h` cells with nothing outside them.
fn life_step(c: &[u8], w: usize, h: usize) -> Vec<u8> {
  let at = |x: i64, y: i64| if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 { 0 } else { (c[y as usize * w + x as usize] != 0) as u8 };
  let mut n = vec![0u8; w * h];
  for y in 0..h as i64 {
    for x in 0..w as i64 {
      let s: u8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)].iter().map(|&(dx, dy)| at(x + dx, y + dy)).sum();
      n[y as usize * w + x as usize] = (s == 3 || (s == 2 && at(x, y) == 1)) as u8;
    }
  }
  n
}

/// Whether the active tile kernel steps tile (`tx`, `ty`), from the flags `f` the dispatch before
/// wrote (kernels::ACTIVE_FN): its own change, the facing edge strip of a neighbour beside it, or
/// both facing strips of a neighbour across a corner.
fn woken(f: &[u32], ntx: usize, nty: usize, tx: i64, ty: i64) -> bool {
  let fl = |x: i64, y: i64| if x < 0 || y < 0 || x >= ntx as i64 || y >= nty as i64 { 0 } else { f[y as usize * ntx + x as usize] };
  let (own, n, s, w, e) = (fl(tx, ty), fl(tx, ty - 1), fl(tx, ty + 1), fl(tx - 1, ty), fl(tx + 1, ty));
  let (nw, ne, sw, se) = (fl(tx - 1, ty - 1), fl(tx + 1, ty - 1), fl(tx - 1, ty + 1), fl(tx + 1, ty + 1));
  (own | (n >> 3) | (s >> 2) | (w >> 5) | (e >> 4) | ((nw >> 3) & (nw >> 5)) | ((ne >> 3) & (ne >> 4)) | ((sw >> 2) & (sw >> 5)) | ((se >> 2) & (se >> 4))) & 1 == 1
}

/// panel 4's universe: `ULC_N` × `ULC_N` Unit Life Cells at their pitch, in a square frame of
/// `ULC_FRAME` cells centred on them, which holds every cell they send out until the epoch shown ends
const ULC_N: usize = 2;
const ULC_PITCH: usize = 512;
const ULC_FRAME: usize = 2048;
/// the epoch shown: 32 dispatches of 16 generations from this generation (the cells sent out go
/// mostly up: at its end they reach row -510 of the frame's -512, and leave the frame 16 generations later)
const ULC_AT: u64 = 2560;
/// the frame's density raster: live cells per square of this side
const ULC_BLOCK: usize = 4;

/// The GPU's active tiles on 2 × 2 Unit Life Cells through one epoch, checked as for `squares.rle`:
/// which tiles each dispatch steps follows from the host's cells by the kernel's rule, the changes
/// and live tiles so derived agree with the GPU's record, its last rectangle with the one computed
/// here, and its cells at the end with the host's. Written: the frame's cells at the epoch's start,
/// its density at the start of every dispatch, every dispatch's flags, and the cells of one tile's
/// neighbourhood at every generation of the dispatch that wakes it and the one before.
fn ulc(root: &std::path::Path, out: &std::path::Path, ctx: &GpuContext) {
  let loaded = Pattern::load(root.join("research/patterns/life/Unit-Life-Cell-512x512.rle")).expect("the Unit Life Cell");
  let rule = Rule::named(&loaded.rule).expect("its rule");
  let one = match &loaded.pattern {
    Pattern::Cells(g) => g.clone(),
    _ => panic!("the Unit Life Cell as cells"),
  };
  assert!(one.w <= ULC_PITCH && one.h <= ULC_PITCH, "copies at the pitch do not overlap");
  let mut block = Grid::new(ULC_PITCH * (ULC_N - 1) + one.w, ULC_PITCH * (ULC_N - 1) + one.h);
  for i in 0..ULC_N {
    for j in 0..ULC_N {
      block.blit(&one, ULC_PITCH * i, ULC_PITCH * j);
    }
  }
  let population0 = block.cells.iter().filter(|&&c| c != 0).count();
  let c = (ULC_PITCH * ULC_N / 2) as i64;
  let (fx, fy) = (c - ULC_FRAME as i64 / 2, c - ULC_FRAME as i64 / 2);
  let (fw, fh) = (ULC_FRAME, ULC_FRAME);
  let frame = Rect::new(fx, fy, fw as u64, fh as u64);
  let host = || {
    let mut u = Universe::new(rule.clone(), Config { regime: Some(Regime::HostRecursion), ..Config::cpu() }).expect("a universe");
    u.load(&Pattern::Cells(block.clone()), (0, 0)).unwrap();
    u
  };
  let mut u = host();
  let mut wanted: Vec<u64> = vec![ULC_AT - EPOCH, ULC_AT - K];
  wanted.extend((0..=EPOCH / K).map(|j| ULC_AT + K * j));
  let mut snaps: HashMap<u64, Vec<u8>> = HashMap::new();
  let mut boxes = String::new();
  let mut g = 0u64;
  for &w in &wanted {
    u.step(w - g);
    g = w;
    let b = u.bounding_box().expect("live cells");
    assert!(b.x >= fx && b.y >= fy && b.x + b.w as i64 <= fx + fw as i64 && b.y + b.h as i64 <= fy + fh as i64, "generation {w}: cells left the frame ({}, {}, {} x {})", b.x, b.y, b.w, b.h);
    let mut cells = vec![0u8; fw * fh];
    u.read_region(frame, &mut cells);
    let _ = write!(boxes, "{}[{w},{},{},{},{},{}]", if boxes.is_empty() { "" } else { "," }, b.x, b.y, b.w, b.h, cells.iter().filter(|&&c| c != 0).count());
    snaps.insert(w, cells);
  }

  // the GPU: the epoch before (its first dispatch steps every tile), then the epoch shown
  let k = DenseKernels::new(ctx, &rule).expect("the kernels");
  assert_eq!(k.k_of(0), K);
  let (gx0, gy0) = (fx - GX as i64, fy - GY as i64);
  let (gw, gh) = (fw + 2 * GX, fh + 2 * GY);
  let mut first = Grid::new(gw, gh);
  first.blit(&Grid { w: fw, h: fh, cells: snaps[&(ULC_AT - EPOCH)].clone() }, GX, GY);
  let mut d = DenseGrid::new(ctx, &k, gw as u64, gh as u64, gx0, gy0, Some(&first)).expect("a grid");
  let (tw, th) = d.tile_cells();
  assert_eq!((tw, th), (64, 48), "the active tile of a one-plane rule");
  d.set_variant(0);
  d.step(ctx, &k, EPOCH, ULC_AT - EPOCH, true);
  d.refresh(ctx, &k);
  let live = d.live_box().expect("live cells");
  let rects: Vec<(u32, u32, u32, u32)> = (0..EPOCH / K).map(|j| within(live, (K * (j + 1)) as i64, gx0, gy0, tw as i64, th as i64, d.ntx, d.nty)).collect();
  d.step(ctx, &k, EPOCH, ULC_AT, true);
  assert_eq!(d.region(), rects.last().copied(), "the last dispatch covered the rectangle computed here");
  d.refresh(ctx, &k);
  let rec = d.activity;
  let end = d.download(ctx);
  for y in 0..gh {
    for x in 0..gw {
      let inside = (GX..GX + fw).contains(&x) && (GY..GY + fh).contains(&y);
      let want = if inside { snaps[&(ULC_AT + EPOCH)][(y - GY) * fw + x - GX] } else { 0 };
      assert_eq!(end.cells[y * gw + x], want, "the GPU and the recursion differ at ({x}, {y}) of the grid");
    }
  }
  let (ntx, nty) = (d.ntx as usize, d.nty as usize);
  let (tw, th) = (tw as usize, th as usize);
  let flags_of = |a: u64, b: u64| tile_flags(&snaps[&a], &snaps[&b], fw, fh, GX, GY, tw, th, ntx, nty, K as usize);
  // flags[0]: the dispatch before the epoch; flags[j + 1]: dispatch j
  let mut flags = vec![flags_of(ULC_AT - K, ULC_AT)];
  flags.extend((0..EPOCH / K).map(|j| flags_of(ULC_AT + K * j, ULC_AT + K * (j + 1))));
  let (mut sum_changed, mut sum_live) = (0u64, 0u64);
  let mut fbox: Option<(u32, u32, u32, u32)> = None;
  let mut dispatches = String::new();
  let mut wakes: Vec<Vec<bool>> = Vec::new();
  for j in 0..(EPOCH / K) as usize {
    let (prev, cur) = (&flags[j], &flags[j + 1]);
    let r = rects[j];
    let mut woke = vec![false; ntx * nty];
    let mut list = Vec::new();
    let (mut changed, mut lives) = (0u32, 0u32);
    for ty in 0..nty as u32 {
      for tx in 0..ntx as u32 {
        let i = ty as usize * ntx + tx as usize;
        if !((r.0..r.2).contains(&tx) && (r.1..r.3).contains(&ty)) {
          assert_eq!(cur[i], 0, "dispatch {j}: tile ({tx}, {ty}) outside the light cone holds cells");
          continue;
        }
        let w = woken(prev, ntx, nty, tx as i64, ty as i64);
        assert!(w || cur[i] & 1 == 0, "dispatch {j}: tile ({tx}, {ty}) changed without being stepped");
        if w {
          woke[i] = true;
          list.push(format!("[{tx},{ty}]"));
        }
        if cur[i] != 0 {
          fbox = Some(match fbox {
            None => (tx, ty, tx + 1, ty + 1),
            Some(b) => (b.0.min(tx), b.1.min(ty), b.2.max(tx + 1), b.3.max(ty + 1)),
          });
        }
        changed += cur[i] & 1;
        lives += cur[i] >> 1 & 1;
      }
    }
    sum_changed += changed as u64;
    sum_live += lives as u64;
    let tiles = (r.2 - r.0) * (r.3 - r.1);
    let _ = write!(
      dispatches,
      "{}{{\"rect\":[{},{},{},{}],\"listed\":{},\"changed\":{changed},\"live\":{lives},\"stepped\":[{}]}}",
      if j > 0 { "," } else { "" },
      r.0,
      r.1,
      r.2,
      r.3,
      tiles >= d.list_from,
      list.join(",")
    );
    wakes.push(woke);
  }
  let per = EPOCH / K;
  assert_eq!(rec.changed as u64, sum_changed / per, "changed tiles per dispatch: the GPU's record");
  assert_eq!(rec.live as u64, sum_live / per, "live tiles per dispatch: the GPU's record");
  assert_eq!(rec.tiles, fbox, "the box of flagged tiles: the GPU's record");
  eprintln!("ULC: {} dispatches, {} tile-steps of changed tiles, {} of live tiles; the GPU's record agrees; its cells equal the host's", per, sum_changed, sum_live);

  // one tile to show in full: empty and unchanged in the dispatch before, woken by a neighbour's
  // strip, and changed by the dispatch that wakes it; of those, the farthest from the cells' centre
  let centre = ((GX as i64 + c - fx) as f64, (GY as i64 + c - fy) as f64);
  let mut pick: Option<(f64, usize, usize, usize)> = None;
  for j in 1..(EPOCH / K) as usize {
    for ty in 1..nty - 1 {
      for tx in 1..ntx - 1 {
        let i = ty * ntx + tx;
        if wakes[j][i] && flags[j][i] == 0 && flags[j + 1][i] & 1 == 1 {
          let dist = (((tx * tw + tw / 2) as f64 - centre.0).powi(2) + ((ty * th + th / 2) as f64 - centre.1).powi(2)).sqrt();
          if pick.is_none_or(|p| dist > p.0) {
            pick = Some((dist, j, tx, ty));
          }
        }
      }
    }
  }
  let (_, sj, stx, sty) = pick.expect("a tile woken by its neighbour");
  // its three by three tiles, in absolute cells, from the start of the dispatch before to the end of its own
  let window = Rect::new(gx0 + ((stx - 1) * tw) as i64, gy0 + ((sty - 1) * th) as i64, (3 * tw) as u64, (3 * th) as u64);
  let from = ULC_AT + K * (sj as u64 - 1);
  let mut v = host();
  v.step(from);
  let mut win = Vec::new();
  for s in 0..=2 * K {
    if s > 0 {
      v.step(1);
    }
    let mut cells = vec![0u8; 9 * tw * th];
    v.read_region(window, &mut cells);
    win.extend(cells);
  }
  // the window at the dispatch boundaries is the frame's, read from the snapshots
  for (s, at) in [(0u64, from), (K, from + K), (2 * K, from + 2 * K)] {
    let got = &win[(s as usize) * 9 * tw * th..(s as usize + 1) * 9 * tw * th];
    for y in 0..3 * th {
      for x in 0..3 * tw {
        let (gx, gy) = ((stx - 1) * tw + x, (sty - 1) * th + y);
        let want = if (GX..GX + fw).contains(&gx) && (GY..GY + fh).contains(&gy) { snaps[&at][(gy - GY) * fw + gx - GX] } else { 0 };
        assert_eq!(got[y * 3 * tw + x], want, "the window and the frame differ");
      }
    }
  }

  // one busy tile as its workgroup holds it: the tile with the most cells changed in the epoch's middle
  // dispatch, with a halo of K rows and one word, at every generation of that dispatch. Stepped alone
  // with nothing outside, the halo still gives the tile exactly: what is wrong moves in one cell a generation.
  let jw = (EPOCH / K / 2) as usize;
  let (mut best, mut wt) = (0usize, (0usize, 0usize));
  for ty in GY / th..(GY + fh) / th {
    for tx in GX / tw..(GX + fw) / tw {
      let n = changed_cells(&snaps[&(ULC_AT + K * jw as u64)], &snaps[&(ULC_AT + K * (jw as u64 + 1))], fw, fh, GX, GY, tx, ty, tw, th);
      if n > best {
        (best, wt) = (n, (tx, ty));
      }
    }
  }
  let (hw, hh) = (tw + 64, th + 2 * K as usize);
  let wg = Rect::new(gx0 + (wt.0 * tw) as i64 - 32, gy0 + (wt.1 * th) as i64 - K as i64, hw as u64, hh as u64);
  let wg_from = ULC_AT + K * jw as u64;
  let mut v = host();
  v.step(wg_from);
  let mut wg_cells = Vec::new();
  for s in 0..=K {
    if s > 0 {
      v.step(1);
    }
    let mut cells = vec![0u8; hw * hh];
    v.read_region(wg, &mut cells);
    wg_cells.push(cells);
  }
  let mut alone = wg_cells[0].clone();
  for _ in 0..K {
    alone = life_step(&alone, hw, hh);
  }
  for y in K as usize..K as usize + th {
    for x in 32..32 + tw {
      assert_eq!(alone[y * hw + x], wg_cells[K as usize][y * hw + x], "the halo does not give the tile");
    }
  }
  // one floor window of the host recursion: 32 x 32 cells on base tiles of 16, stepped 8 generations
  // with nothing outside (as `cpu::win` does in registers); its centre is the host's
  let base = 16i64;
  let (mut fbest, mut fwin) = (0usize, (0i64, 0i64));
  for wy in (0..ULC_PITCH as i64 * ULC_N as i64).step_by(base as usize) {
    for wx in (0..ULC_PITCH as i64 * ULC_N as i64).step_by(base as usize) {
      let (ox, oy) = ((wx - fx) as usize, (wy - fy) as usize);
      if ox + 32 > fw || oy + 32 > fh {
        continue;
      }
      let s = &snaps[&ULC_AT];
      let live = (16..32).flat_map(|y| (8..24).map(move |x| (x, y))).filter(|&(x, y)| s[(oy + y - 8) * fw + ox + x] != 0).count();
      if live > fbest {
        (fbest, fwin) = (live, (wx, wy));
      }
    }
  }
  let floor_rect = Rect::new(fwin.0, fwin.1, 32, 32);
  let mut v = host();
  v.step(ULC_AT);
  let mut floor_cells = Vec::new();
  for s in 0..=8 {
    if s > 0 {
      v.step(1);
    }
    let mut cells = vec![0u8; 32 * 32];
    v.read_region(floor_rect, &mut cells);
    floor_cells.push(cells);
  }
  let mut alone = floor_cells[0].clone();
  for _ in 0..8 {
    alone = life_step(&alone, 32, 32);
  }
  for y in 8..24 {
    for x in 8..24 {
      assert_eq!(alone[y * 32 + x], floor_cells[8][y * 32 + x], "the floor window does not give its centre");
    }
  }
  // the host recursion alone over 2^14 generations from the start: its memo per level
  let mut v = host();
  v.step(1 << 14);
  let st = v.stats();
  let levels: Vec<String> = st.levels.iter().map(|l| format!("[{},{},{}]", l.0, l.1, l.2)).collect();
  // the universe as a pattern file, for the runs of the engines on it
  fs::write(out.join("ulc2x2.rle"), ghl::io::write_rle(&block, &rule.name(), true)).unwrap();
  let back = Pattern::load(out.join("ulc2x2.rle")).expect("the universe written");
  assert!(matches!(&back.pattern, Pattern::Cells(g) if g.cells == block.cells && g.w == block.w), "the pattern file holds the universe");
  eprintln!("ULC: workgroup tile ({}, {}) with {best} cells changed; floor window at ({}, {}); host: {} levels, {} nodes", wt.0, wt.1, fwin.0, fwin.1, levels.len(), st.host_nodes);

  // ---- write ----------------------------------------------------------------------------------
  fs::write(out.join("ulc_workgroup.bin"), wg_cells.concat()).unwrap();
  fs::write(out.join("ulc_floor.bin"), floor_cells.concat()).unwrap();
  fs::write(out.join("ulc_frame.bin"), &snaps[&ULC_AT]).unwrap();
  let (dw, dh) = (fw / ULC_BLOCK, fh / ULC_BLOCK);
  let mut density = Vec::with_capacity(33 * dw * dh);
  for j in 0..=EPOCH / K {
    let s = &snaps[&(ULC_AT + K * j)];
    for by in 0..dh {
      for bx in 0..dw {
        let mut n = 0u8;
        for y in 0..ULC_BLOCK {
          for x in 0..ULC_BLOCK {
            n += (s[(by * ULC_BLOCK + y) * fw + bx * ULC_BLOCK + x] != 0) as u8;
          }
        }
        density.push(n);
      }
    }
  }
  fs::write(out.join("ulc_density.bin"), density).unwrap();
  let fl: Vec<u8> = flags.iter().flat_map(|f| f.iter().map(|&v| v as u8)).collect();
  fs::write(out.join("ulc_flags.bin"), fl).unwrap();
  // per dispatch and tile, how many of its cells the dispatch changed (some exactly when bit 0 is set)
  let mut changes: Vec<u8> = Vec::with_capacity(32 * ntx * nty * 2);
  for j in 0..(EPOCH / K) as usize {
    let (a, b) = (&snaps[&(ULC_AT + K * j as u64)], &snaps[&(ULC_AT + K * (j as u64 + 1))]);
    let mut n = vec![0u16; ntx * nty];
    for y in 0..fh {
      for x in 0..fw {
        if a[y * fw + x] != b[y * fw + x] {
          n[((y + GY) / th) * ntx + (x + GX) / tw] += 1;
        }
      }
    }
    for (i, &v) in n.iter().enumerate() {
      assert_eq!(v > 0, flags[j + 1][i] & 1 == 1, "dispatch {j}: changed cells and bit 0 of tile {i}");
    }
    changes.extend(n.iter().flat_map(|v| v.to_le_bytes()));
  }
  fs::write(out.join("ulc_changes.bin"), changes).unwrap();
  fs::write(out.join("ulc_window.bin"), win).unwrap();
  let json = format!(
    "{{\"pattern\":\"Unit-Life-Cell-512x512.rle\",\"copies\":{ULC_N},\"pitch\":{ULC_PITCH},\"one\":[{},{}],\"population0\":{population0},\"rule\":\"{}\",\n\
     \"frame\":{{\"x\":{fx},\"y\":{fy},\"w\":{fw},\"h\":{fh}}},\"at\":{ULC_AT},\"k\":{K},\"epoch\":{EPOCH},\"boxes\":[{boxes}],\n\
     \"frame_file\":\"ulc_frame.bin\",\"density\":{{\"file\":\"ulc_density.bin\",\"block\":{ULC_BLOCK},\"w\":{dw},\"h\":{dh},\"count\":{}}},\"flags_file\":\"ulc_flags.bin\",\"changes_file\":\"ulc_changes.bin\",\n\
     \"gpu\":{{\"tile_w\":{tw},\"tile_h\":{th},\"origin\":[{gx0},{gy0}],\"ntx\":{ntx},\"nty\":{nty},\"frame_at\":[{GX},{GY}],\"live_box\":[{},{},{},{}],\"list_from\":{},\n\
     \"record\":{{\"changed\":{},\"live\":{},\"box\":{}}},\"sum_changed\":{sum_changed},\"sum_live\":{sum_live},\"dispatches\":[{dispatches}]}},\n\
     \"showcase\":{{\"dispatch\":{sj},\"tile\":[{stx},{sty}],\"window\":{{\"x\":{},\"y\":{},\"w\":{},\"h\":{}}},\"from\":{from},\"gens\":{},\"file\":\"ulc_window.bin\"}},\n\
     \"workgroup\":{{\"dispatch\":{jw},\"tile\":[{},{}],\"changed\":{best},\"window\":{{\"x\":{},\"y\":{},\"w\":{hw},\"h\":{hh}}},\"halo\":[32,{K}],\"from\":{wg_from},\"gens\":{},\"file\":\"ulc_workgroup.bin\"}},\n\
     \"floor\":{{\"window\":{{\"x\":{},\"y\":{},\"w\":32,\"h\":32}},\"base\":{base},\"from\":{ULC_AT},\"gens\":9,\"file\":\"ulc_floor.bin\"}},\n\
     \"host\":{{\"gens\":{},\"levels\":[{}],\"nodes\":{},\"tiles\":{},\"step\":{},\"base_tile\":{}}},\"rle\":\"ulc2x2.rle\"}}\n",
    one.w,
    one.h,
    rule.name(),
    EPOCH / K + 1,
    live.0,
    live.1,
    live.2,
    live.3,
    d.list_from,
    rec.changed,
    rec.live,
    rec.tiles.map_or("null".to_string(), |b| format!("[{},{},{},{}]", b.0, b.1, b.2, b.3)),
    window.x,
    window.y,
    window.w,
    window.h,
    2 * K + 1,
    wt.0,
    wt.1,
    wg.x,
    wg.y,
    K + 1,
    fwin.0,
    fwin.1,
    1u64 << 14,
    levels.join(","),
    st.host_nodes,
    st.host_tiles,
    st.step,
    st.base_tile,
  );
  fs::write(out.join("ulc.json"), json).unwrap();
  eprintln!("written {} (showcase: tile ({stx}, {sty}) woken in dispatch {sj})", out.join("ulc.json").display());
}

/// The soup of `tests/fixtures/vs_golly.py` (`soup(side, seed)`: density one half, xorshift).
fn soup(side: usize, seed: u32) -> Grid {
  let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
  if s == 0 {
    s = 1;
  }
  let mut g = Grid::new(side, side);
  for c in g.cells.iter_mut() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *c = (s & 0x10000 != 0) as u8;
  }
  g
}

/// The light cone on the suite's Life soup: the live cells of each column per generation (host), and
/// the GPU's epochs with the rectangle of every dispatch. Writes `cone.json` and `cone_counts.bin`.
/// The tiles that hold a cell within `reach` cells of `live`: `DenseGrid::tiles_within`, which
/// sets the rectangle of each dispatch of an epoch.
#[allow(clippy::too_many_arguments)]
fn within(live: (i64, i64, i64, i64), reach: i64, gx0: i64, gy0: i64, tw: i64, th: i64, ntx: u32, nty: u32) -> (u32, u32, u32, u32) {
  let (x0, y0, x1, y1) = live;
  let lo = |v: i64, t: i64, n: u32| (v - reach).div_euclid(t).clamp(0, n as i64 - 1) as u32;
  let hi = |v: i64, t: i64, n: u32| ((v + reach - 1).div_euclid(t) + 1).clamp(1, n as i64) as u32;
  let (ax, ay) = (lo(x0 - gx0, tw, ntx), lo(y0 - gy0, th, nty));
  (ax, ay, hi(x1 - gx0, tw, ntx).max(ax + 1), hi(y1 - gy0, th, nty).max(ay + 1))
}

/// The frame's cells into the CPU's tiles (rows of 64 bits, bit `x mod 64` for column `x`).
fn fill(t: &mut Tiles, cells: &[u8], fx: i64, fy: i64, fw: usize, fh: usize, planes: usize) {
  for y in 0..fh {
    for x in 0..fw {
      let s = cells[y * fw + x];
      if s == 0 {
        continue;
      }
      let (ax, ay) = (fx + x as i64, fy + y as i64);
      let id = t.tile_at((ax >> 6) as i32, (ay >> 6) as i32);
      for k in 0..planes {
        if s >> k & 1 == 1 {
          t.plane_mut(id, k)[(ay & 63) as usize] |= 1u64 << (ax & 63);
        }
      }
    }
  }
}

/// The CPU's tiles as the frame's cells; a live cell outside the frame fails.
fn read_tiles(t: &Tiles, fx: i64, fy: i64, fw: usize, fh: usize, planes: usize) -> Vec<u8> {
  let mut out = vec![0u8; fw * fh];
  for id in 0..t.len() as u32 {
    let (tx, ty) = t.position(id);
    for r in 0..64usize {
      for k in 0..planes {
        let row = t.plane(id, k)[r];
        for i in 0..64i64 {
          if row >> i & 1 == 1 {
            let (x, y) = (tx as i64 * 64 + i - fx, ty as i64 * 64 + r as i64 - fy);
            assert!(x >= 0 && y >= 0 && x < fw as i64 && y < fh as i64, "a live cell of the CPU's tiles outside the frame");
            out[y as usize * fw + x as usize] |= 1 << k;
          }
        }
      }
    }
  }
  out
}
