//! The data of three figures of the paper (`research/tools/fig_rule.py`, `fig_cpu.py`), computed by
//! GHL's own rule tables and engines. Nothing here is timed: every number is a count, the same on
//! every run. Every part is checked before it is written:
//!
//! * `footprint`: how much of the 2^25-entry table of Hutton32b a byte-table kernel addresses on
//!   the contents that the first design's kernels were measured on (`research/logs/2026-11-25/
//!   bitplane-content.txt`, `research/bitslice/bench_*.txt`): a pattern tiled with four empty cells
//!   around every copy is counted on one copy with that margin, wrapped (the tiling's unit cell),
//!   over the generations of one timed run; random states on a grid of the measured side. Entries
//!   are bytes, so 64 of them share a cache line and 4,096 a page. The table is the rule's own
//!   (`Rule::table`), its index checked against `Rule::index`;
//! * `tiles`: the CPU's tiles one generation at a time on a random soup of Life and on
//!   `squares.rle`: per generation the tiles held and stepped and the strips stepped and changed, the
//!   engine's own report; which strips were stepped follows from the changes of the generation
//!   before by the engine's rule, and their number is compared with the engine's for every tile of
//!   every generation; the cells at the moments shown are compared with the host recursion's;
//! * `events`: the event engine on a turmite of Golly's collection: the cells evaluated in every
//!   generation and the grid it grew; the cells at the end are compared with the host recursion's.
//!
//!     cargo run --release -p ghl --example figparts [-- OUT_DIR [GOLLY_DIR]]
//!
//! (default `research/out/figparts`; Golly's folder holds the turmite and its rule file)

use std::{collections::HashMap, fmt::Write as _, fs, path::PathBuf};

use ghl::{
  cpu::{sparse::Sparse, tiles::Tiles},
  Config, Grid, Neighbourhood, Pattern, Rect, Regime, Rule, Universe,
};

/// generations of one timed run of the GPU's kernels in `bitplane-content.txt`
const GPU_GENS: u32 = 64;
/// the empty cells that both harnesses leave around every copy of a tiled pattern
const GAP: usize = 4;
/// the run of the suite's soup and of the turmite of Golly's collection
const RUN: u64 = 65_536;
/// the moments of the soup that are written as cells (the figure picks among them by a rule)
const SOUP_AT: [u64; 9] = [4, 16, 64, 256, 1024, 4096, 16_384, 32_768, 65_536];
/// the moment of `squares.rle` shown in the paper's headline figure
const SQUARES_AT: u64 = 20_480;

fn main() {
  let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
  let out = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| root.join("research/out/figparts"));
  let golly = std::env::args().nth(2).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("C:/Program Files/golly-5.1-win-64bit"));
  fs::create_dir_all(&out).unwrap();
  let pat = |p: &str| root.join("research/patterns").join(p);
  let mut json = String::from("{\n");

  // ---- how much of the table a kernel addresses ------------------------------------------------
  let h32b = Rule::named("Hutton32b").expect("Hutton32b");
  let table = h32b.table().expect("the table of Hutton32b");
  assert_eq!(table.len(), 1 << 25);
  for probe in [[1u8, 2, 3, 4, 5], [31, 0, 7, 19, 24], [0, 0, 0, 0, 9]] {
    let [w, s, e, n, c] = probe.map(|v| v as usize);
    assert_eq!(h32b.index(&probe), w | s << 5 | e << 10 | n << 15 | c << 20, "the table's index is W, S, E, N, C at five bits each");
  }
  let mut rows = String::new();
  // the CPU's bench times 16 generations on its 4096 x 4096 grid and 1,024 on its 512 x 512 grid
  let tiled: [(&str, &str, u32, &str); 6] = [
    ("presets/hutton32b_8bit_counter.rle", "counter", GPU_GENS, "show"),
    ("presets/hutton32b_8bit_counter.rle", "counter", 16, "cpu"),
    ("presets/hutton32b_8bit_counter.rle", "counter", 1024, "cpu"),
    ("advanced counter v2.rle", "counter-gpu", GPU_GENS, "gpu"),
    ("misc/chaotic.rle", "chaotic", GPU_GENS, "gpu"),
    ("misc/extra/lotr1.ANSI-1M.rle", "rom", GPU_GENS, "gpu"),
  ];
  for (file, key, gens, used) in tiled {
    let loaded = Pattern::load(pat(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
    let Pattern::Cells(g) = &loaded.pattern else { panic!("{file}: a grid of cells") };
    let g = trimmed(g);
    let (w, h) = (g.w + 2 * GAP, g.h + 2 * GAP);
    let mut cells = vec![0u8; w * h];
    for y in 0..g.h {
      cells[(y + GAP) * w + GAP..(y + GAP) * w + GAP + g.w].copy_from_slice(&g.cells[y * g.w..(y + 1) * g.w]);
    }
    let first = cells.clone();
    let mut second = Vec::new();
    let mut seen = vec![0u64; 1 << 19];
    let mut next = vec![0u8; w * h];
    for g in 0..gens {
      if g == 1 {
        second = cells.clone();
      }
      for y in 0..h {
        let (up, down) = ((y + h - 1) % h * w, (y + 1) % h * w);
        for x in 0..w {
          let i = cells[y * w + (x + w - 1) % w] as usize | (cells[down + x] as usize) << 5 | (cells[y * w + (x + 1) % w] as usize) << 10 | (cells[up + x] as usize) << 15 | (cells[y * w + x] as usize) << 20;
          seen[i >> 6] |= 1 << (i & 63);
          next[y * w + x] = table[i];
        }
      }
      std::mem::swap(&mut cells, &mut next);
    }
    let f = count(&seen);
    eprintln!("footprint {key} ({file}), {w}x{h} wrapped, {gens} generations: {} entries, {} lines, {} pages", f.0, f.1, f.2);
    if key == "counter" && gens == GPU_GENS {
      // the showcase: its cells, and every entry it addresses
      fs::write(out.join("counter.bin"), &first).unwrap();
      fs::write(out.join("counter_next.bin"), &second).unwrap();
      let mut idx = Vec::new();
      for (k, &word) in seen.iter().enumerate() {
        for b in 0..64 {
          if word >> b & 1 == 1 {
            idx.extend(((k * 64 + b) as u32).to_le_bytes());
          }
        }
      }
      fs::write(out.join("counter_entries.bin"), idx).unwrap();
      let palette: Vec<String> = h32b.palette().iter().map(|c| format!("[{},{},{}]", c[0], c[1], c[2])).collect();
      write!(json, "\"counter\":{{\"file\":\"{}\",\"w\":{w},\"h\":{h},\"gap\":{GAP},\"cells\":\"counter.bin\",\"next\":\"counter_next.bin\",\"entries\":\"counter_entries.bin\",\"palette\":[{}]}},\n", file.rsplit('/').next().unwrap(), palette.join(",")).unwrap();
    }
    write!(rows, "{}{{\"key\":\"{key}\",\"file\":\"{}\",\"kind\":\"tiled\",\"used\":\"{used}\",\"w\":{w},\"h\":{h},\"cells\":{},\"gens\":{gens},\"entries\":{},\"lines\":{},\"pages\":{}}}", if rows.is_empty() { "" } else { ",\n  " }, file.rsplit('/').next().unwrap(), w * h, f.0, f.1, f.2).unwrap();
  }
  // uniform random states, the same grid in every generation as both harnesses step them:
  // research/src/cmd_bitslice.rs (`rnd`, the GPU's grids) and research/bitslice/bench (`Rng`)
  for (side, kind, used) in [(16_384usize, "hash", "gpu"), (512, "xorshift", "cpu"), (4096, "xorshift", "cpu")] {
    let mut g = vec![0u8; side * side];
    if kind == "hash" {
      for (i, c) in g.iter_mut().enumerate() {
        *c = (rnd(i as u32 ^ 0xABCDEF) & 31) as u8;
      }
    } else {
      let mut r = 0x9E37_79B9_7F4A_7C15u64 ^ side as u64;
      for c in g.iter_mut() {
        r ^= r >> 12;
        r ^= r << 25;
        r ^= r >> 27;
        *c = ((r.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) & 31) as u8;
      }
    }
    let mut seen = vec![0u64; 1 << 19];
    let at = |x: i64, y: i64| if x < 0 || y < 0 || x >= side as i64 || y >= side as i64 { 0 } else { g[y as usize * side + x as usize] as usize };
    for y in 0..side as i64 {
      for x in 0..side as i64 {
        let i = at(x - 1, y) | at(x, y + 1) << 5 | at(x + 1, y) << 10 | at(x, y - 1) << 15 | at(x, y) << 20;
        seen[i >> 6] |= 1 << (i & 63);
      }
    }
    let f = count(&seen);
    eprintln!("footprint random {side}x{side}: {} entries, {} lines, {} pages", f.0, f.1, f.2);
    write!(rows, ",\n  {{\"key\":\"random\",\"file\":\"\",\"kind\":\"random\",\"used\":\"{used}\",\"w\":{side},\"h\":{side},\"cells\":{},\"gens\":1,\"entries\":{},\"lines\":{},\"pages\":{}}}", side * side, f.0, f.1, f.2).unwrap();
  }
  write!(json, "\"footprint\":{{\"rule\":\"Hutton32b\",\"table_entries\":{},\"line\":64,\"page\":4096,\"rows\":[\n  {rows}]}},\n", table.len()).unwrap();

  // ---- the CPU's tiles, generation by generation -------------------------------------------------
  let life = Rule::named("B3/S23").expect("Life");
  let soup = soup(256, 1);
  let soup_frame = (-128i64, -128i64, 512usize, 512usize);
  let a = trace_tiles(&out, "soup", &life, &soup, (0, 0), RUN, &SOUP_AT, soup_frame);
  let sq = Pattern::load(pat("misc/squares.rle")).expect("squares.rle");
  let sq_rule = Rule::named(&sq.rule).expect("the rule of squares.rle");
  let Pattern::Cells(sqg) = &sq.pattern else { panic!("squares.rle: a grid of cells") };
  let b = trace_tiles(&out, "squares", &sq_rule, sqg, (0, 0), RUN, &[SQUARES_AT], (-64, -64, 832, 576));
  let palette = |r: &Rule| r.palette().iter().map(|c| format!("[{},{},{}]", c[0], c[1], c[2])).collect::<Vec<_>>().join(",");
  write!(
    json,
    "\"tiles\":{{\"side\":64,\"strip_rows\":4,\n \"soup\":{{\"name\":\"soup:256:1\",\"rule\":\"B3/S23\",\"side\":256,\"seed\":1,\"palette\":[{}],{a}}},\n \"squares\":{{\"name\":\"squares.rle\",\"rule\":\"{}\",\"palette\":[{}],{b}}}}},\n",
    palette(&life),
    sq.rule,
    palette(&sq_rule)
  )
  .unwrap();

  // ---- events: a turmite ---------------------------------------------------------------------------
  let file = "Highway2074575.rle";
  let loaded = Pattern::load(golly.join("Patterns/Turmites").join(file)).unwrap_or_else(|e| panic!("{file} of Golly's collection: {e}"));
  let rule = Rule::load(golly.join("Rules").join(format!("{}.rule", loaded.rule))).unwrap_or_else(|e| panic!("rule {}: {e}", loaded.rule));
  assert!(rule.network().is_none(), "a rule file as loaded has no gate network");
  let Pattern::Cells(g) = &loaded.pattern else { panic!("{file}: a grid of cells") };
  let mut ev = Sparse::new(&rule).expect("the event engine");
  ev.load((0, 0, g.w as i64, g.h as i64), &mut |put| {
    for y in 0..g.h {
      for x in 0..g.w {
        if g.cells[y * g.w + x] != 0 {
          put(x as i64, y as i64, g.cells[y * g.w + x]);
        }
      }
    }
  });
  let mut series = Vec::with_capacity(RUN as usize * 8);
  for _ in 0..RUN {
    series.extend((ev.active() as u32).to_le_bytes());
    series.extend((ev.area() as u32).to_le_bytes());
    assert_eq!(ev.run(1, None), 1);
  }
  fs::write(out.join("events_series.bin"), &series).unwrap();
  let (x0, y0, w, h, cells) = ev.grid();
  fs::write(out.join("events_grid.bin"), cells).unwrap();
  let mut u = Universe::new(rule.clone(), Config { regime: Some(Regime::HostRecursion), ..Config::cpu() }).expect("a universe");
  u.load(&loaded.pattern, (0, 0)).unwrap();
  u.step(RUN);
  let mut want = vec![0u8; w * h];
  u.read_region(Rect::new(x0, y0, w as u64, h as u64), &mut want);
  assert_eq!(want, cells, "the events end where the recursion does");
  assert_eq!(u.population(), ev.population(), "no live cell outside the events' grid");
  eprintln!("events: {file} under {}, {RUN} generations, {} cells evaluated in all, grid {w}x{h}, population {}", loaded.rule, ev.events, ev.population());
  write!(
    json,
    "\"events\":{{\"file\":\"{file}\",\"rule\":\"{}\",\"states\":{},\"gens\":{RUN},\"evaluated\":{},\"x\":{x0},\"y\":{y0},\"w\":{w},\"h\":{h},\"population\":{},\"start\":[{},{}],\"grid\":\"events_grid.bin\",\"series\":\"events_series.bin\",\"palette\":[{}],\"checked\":\"the cells after {RUN} generations equal the host recursion's\"}}\n}}\n",
    loaded.rule,
    rule.states(),
    ev.events,
    ev.population(),
    g.w,
    g.h,
    palette(&rule)
  )
  .unwrap();
  fs::write(out.join("figparts.json"), json).unwrap();
  eprintln!("written to {}", out.display());
}

/// Entries, cache lines of 64 entries and pages of 4,096 entries with a bit set.
fn count(seen: &[u64]) -> (u64, u64, u64) {
  let entries = seen.iter().map(|w| w.count_ones() as u64).sum();
  let lines = seen.iter().filter(|&&w| w != 0).count() as u64;
  let pages = seen.chunks(64).filter(|c| c.iter().any(|&w| w != 0)).count() as u64;
  (entries, lines, pages)
}

/// The grid cut to the box of its live cells.
fn trimmed(g: &Grid) -> Grid {
  match g.bbox() {
    Some((x0, y0, x1, y1)) => g.crop(x0, y0, x1, y1),
    None => g.clone(),
  }
}

/// The hash of the first design's harness (`research/src/cmd_bitslice.rs`).
fn rnd(x0: u32) -> u32 {
  let mut x = x0;
  x ^= x >> 16;
  x = x.wrapping_mul(0x7FEB352D);
  x ^= x >> 15;
  x = x.wrapping_mul(0x846CA68B);
  x ^= x >> 16;
  x
}

/// The random two-state soup of the suite (`soup:<side>:<seed>` of `tests/fixtures/vs_golly.py`).
fn soup(side: usize, seed: u32) -> Grid {
  let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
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

/// Run the CPU's tiles on `start` for `gens` generations, one at a time. Written: per generation
/// four numbers (tiles held, tiles stepped, strips stepped, strips changed) as `NAME_series.bin`;
/// at every moment of `at` the cells of `frame` then and two generations before, and per tile of
/// the frame the strips stepped in the generation that led there and the strips that changed.
/// Returns the JSON fields.
#[allow(clippy::too_many_arguments)]
fn trace_tiles(out: &std::path::Path, name: &str, rule: &Rule, start: &Grid, origin: (i64, i64), gens: u64, at: &[u64], frame: (i64, i64, usize, usize)) -> String {
  let planes = rule.planes() as usize;
  let diag = matches!(rule.neighbourhood(), Neighbourhood::Moore);
  let (fx, fy, fw, fh) = frame;
  assert!(fx % 64 == 0 && fy % 64 == 0 && fw % 64 == 0 && fh % 64 == 0, "the frame is whole tiles");
  let mut t = Tiles::new(rule).expect("the CPU's tiles (AVX2 and a gate network)");
  for y in 0..start.h {
    for x in 0..start.w {
      let s = start.cells[y * start.w + x];
      if s == 0 {
        continue;
      }
      let (ax, ay) = (origin.0 + x as i64, origin.1 + y as i64);
      let id = t.tile_at((ax >> 6) as i32, (ay >> 6) as i32);
      for k in 0..planes {
        if s >> k & 1 == 1 {
          t.plane_mut(id, k)[(ay & 63) as usize] |= 1u64 << (ax & 63);
        }
      }
    }
  }
  t.prepare();
  let mut u = Universe::new(rule.clone(), Config { regime: Some(Regime::HostRecursion), ..Config::cpu() }).expect("a universe");
  u.load(&Pattern::Cells(start.clone()), origin).unwrap();
  let mut ug = 0u64;
  let mut prev: HashMap<(i32, i32), u16> = HashMap::new();
  let mut series: Vec<u8> = Vec::with_capacity(gens as usize * 16);
  let mut before: Option<Vec<u8>> = None;
  let mut snaps = String::new();
  let (mut total_tiles, mut total_strips) = (0u64, 0u64);
  let in_frame = |pos: (i32, i32)| {
    let (px, py) = (pos.0 as i64 * 64, pos.1 as i64 * 64);
    px >= fx && py >= fy && px < fx + fw as i64 && py < fy + fh as i64
  };
  // the live tiles outside the frame two generations before a moment shown, and what was stepped there
  let mut far_before: HashMap<(i32, i32), Vec<u8>> = HashMap::new();
  for g in 1..=gens {
    assert_eq!(t.run(1, g - 1, 1, None), 1);
    let last = t.last_generation();
    let mut cur = HashMap::with_capacity(last.len());
    let (mut stepped, mut changed) = (0u32, 0u32);
    let mut marks = String::new();
    let mut far: Vec<((i32, i32), u16, u16)> = Vec::new();
    for &(pos, n, mask) in &last {
      let m = |dx: i32, dy: i32| prev.get(&(pos.0 + dx, pos.1 + dy)).copied().unwrap_or(0) as u32;
      let wide = |m: u32| (m | m << 1 | m >> 1) & 0xFFFF;
      // the engine's rule (`Strips::need`): every strip while a state has no history, then a strip
      // that changed, the strips beside it, the strips beside a changed strip of the tiles east
      // and west, and the first or last strip where the facing strip above or below changed
      let mut need = if g <= 2 { 0xFFFF } else { wide(m(0, 0)) | wide(m(1, 0)) | wide(m(-1, 0)) | m(0, -1) >> 15 | (m(0, 1) & 1) << 15 };
      if diag && g > 2 {
        need |= m(1, -1) >> 15 | m(-1, -1) >> 15 | (m(1, 1) & 1) << 15 | (m(-1, 1) & 1) << 15;
      }
      assert_eq!(need.count_ones(), n, "{name}, generation {g}, tile {pos:?}: the strips that follow from the last changes are not the engine's");
      stepped += n;
      changed += mask.count_ones();
      cur.insert(pos, mask);
      if at.contains(&g) {
        let (px, py) = (pos.0 as i64 * 64, pos.1 as i64 * 64);
        if in_frame(pos) {
          write!(marks, "{}[{},{},{need},{mask}]", if marks.is_empty() { "" } else { "," }, (px - fx) / 64, (py - fy) / 64).unwrap();
        } else {
          far.push((pos, need as u16, mask));
        }
      }
    }
    total_tiles += last.len() as u64;
    total_strips += stepped as u64;
    for v in [t.len() as u32, last.len() as u32, stepped, changed] {
      series.extend(v.to_le_bytes());
    }
    prev = cur;
    // the state of generation g, kept where generation g + 2 is a moment shown
    if at.contains(&(g + 2)) {
      before = Some(read_frame(&t, frame, planes).0);
      far_before.clear();
      for id in 0..t.len() as u32 {
        if t.is_live(id) && !in_frame(t.position(id)) {
          far_before.insert(t.position(id), tile_cells(&t, id, planes));
        }
      }
    }
    if at.contains(&g) {
      let (cells, outside) = read_frame(&t, frame, planes);
      u.step(g - ug);
      ug = g;
      let mut want = vec![0u8; fw * fh];
      u.read_region(Rect::new(fx, fy, fw as u64, fh as u64), &mut want);
      assert_eq!(cells, want, "{name}, generation {g}: the tiles' cells in the frame are the recursion's");
      assert_eq!(t.population(), u.population(), "{name}, generation {g}: the same number of live cells");
      fs::write(out.join(format!("{name}_{g}.bin")), &cells).unwrap();
      fs::write(out.join(format!("{name}_{g}_before.bin")), before.take().expect("the cells two generations before")).unwrap();
      let bbox = u.bounding_box().map(|b| format!("[{},{},{},{}]", b.x, b.y, b.w, b.h)).unwrap_or_else(|| "null".into());
      // the stepped tiles outside the frame, nearest to the origin first; those with live cells
      // are written as cells, now and two generations before, in that order
      far.sort_by_key(|&(p, _, _)| (p.0 as i64).abs() + (p.1 as i64).abs());
      let mut far_json = String::new();
      let (mut far_now, mut far_then) = (Vec::new(), Vec::new());
      for &(pos, need, mask) in &far {
        let id = t.tile_at(pos.0, pos.1);
        let live = t.is_live(id);
        write!(far_json, "{}[{},{},{need},{mask},{}]", if far_json.is_empty() { "" } else { "," }, pos.0, pos.1, live as u8).unwrap();
        if live {
          far_now.extend(tile_cells(&t, id, planes));
          far_then.extend(far_before.get(&pos).cloned().unwrap_or_else(|| vec![0u8; 4096]));
        }
      }
      if !far_now.is_empty() {
        fs::write(out.join(format!("{name}_{g}_far.bin")), far_now).unwrap();
        fs::write(out.join(format!("{name}_{g}_far_before.bin")), far_then).unwrap();
      }
      write!(snaps, "{}{{\"g\":{g},\"cells\":\"{name}_{g}.bin\",\"before\":\"{name}_{g}_before.bin\",\"population\":{},\"outside\":{outside},\"bbox\":{bbox},\"held\":{},\"stepped\":{},\"strips\":{stepped},\"changed\":{changed},\"tiles\":[{marks}],\"far\":[{far_json}]}}", if snaps.is_empty() { "" } else { ",\n   " }, t.population(), t.len(), last.len()).unwrap();
      eprintln!("{name} at generation {g}: {} tiles held, {} stepped, {stepped} strips stepped, {changed} changed, population {}", t.len(), last.len(), t.population());
    }
  }
  assert_eq!((total_tiles, total_strips), (t.tile_gens, t.strip_gens), "the sums of the engine's own counters");
  fs::write(out.join(format!("{name}_series.bin")), &series).unwrap();
  format!(
    "\"gens\":{gens},\"frame\":[{fx},{fy},{fw},{fh}],\"series\":\"{name}_series.bin\",\"tile_gens\":{},\"strip_gens\":{},\"checked\":\"the strips stepped follow from the last generation's changes in every tile of every generation; the cells at the moments shown equal the host recursion's\",\n  \"snaps\":[\n   {snaps}]",
    t.tile_gens, t.strip_gens
  )
}

/// The cells of the tiles inside the frame, and the number of live cells outside it.
fn read_frame(t: &Tiles, frame: (i64, i64, usize, usize), planes: usize) -> (Vec<u8>, u64) {
  let (fx, fy, fw, fh) = frame;
  let mut out = vec![0u8; fw * fh];
  let mut outside = 0u64;
  for id in 0..t.len() as u32 {
    let (tx, ty) = t.position(id);
    let (px, py) = (tx as i64 * 64 - fx, ty as i64 * 64 - fy);
    let inside = px >= 0 && py >= 0 && px < fw as i64 && py < fh as i64;
    for r in 0..64usize {
      let mut any = 0u64;
      for k in 0..planes {
        let row = t.plane(id, k)[r];
        any |= row;
        if inside && row != 0 {
          for i in 0..64usize {
            if row >> i & 1 == 1 {
              out[(py as usize + r) * fw + px as usize + i] |= 1 << k;
            }
          }
        }
      }
      if !inside {
        outside += any.count_ones() as u64;
      }
    }
  }
  (out, outside)
}

/// The 64 x 64 cells of one tile, row by row.
fn tile_cells(t: &Tiles, id: u32, planes: usize) -> Vec<u8> {
  let mut out = vec![0u8; 4096];
  for k in 0..planes {
    for (r, &row) in t.plane(id, k).iter().enumerate() {
      for i in 0..64usize {
        if row >> i & 1 == 1 {
          out[r * 64 + i] |= 1 << k;
        }
      }
    }
  }
  out
}
