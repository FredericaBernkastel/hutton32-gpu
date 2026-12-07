//! A rule's forms against one another on the same contents: its gate network against its LUT (or
//! its rule tree where no LUT fits) in the GPU's dense kernels, and on one CPU core the compiled
//! network, the same network interpreted gate by gate, and the LUT and the tree looked up cell by
//! cell. The contents: each pattern repeated over the grid (`pattern0`, `pattern1`, ...), and uniform
//! random states (`random`).
//!
//!     GHL_THREADS=1 cargo run --release -p ghl --example formbench -- --rule NAME|FILE
//!         [--pattern FILE]... [--gpu-side 4096] [--cpu-side 1024] [--no-gpu] [--no-cpu]
//!
//! Prints one line per measurement, `form content side kernel cups` (cell-updates per second, the
//! best of three timed runs of a stride of generations that takes some 0.2 s), and a verdict line
//! per content that the forms agree after a few generations. `GHL_THREADS=1` keeps the CPU's grid
//! on one core.

use std::{path::Path, time::Instant};

use ghl::{
  cpu::{Leaf, PlaneGrid},
  io::Grid,
  rule::{Network, Platforms, RuleTree},
  Config, Pattern, Rect, Rule, Universe,
};

/// The cells of `pattern` under `rule`, cut to at most `side` a side.
fn raster(pattern: &Pattern, rule: &Rule, side: usize) -> Grid {
  let mut u = Universe::new(rule.clone(), Config::cpu()).expect("a universe");
  u.load(pattern, (0, 0)).expect("the pattern");
  let Some(bb) = u.bounding_box() else { return Grid::new(1, 1) };
  let (w, h) = ((bb.w as usize).min(side), (bb.h as usize).min(side));
  let mut g = Grid::new(w, h);
  u.read_region(Rect::new(bb.x, bb.y, w as u64, h as u64), &mut g.cells);
  g
}

/// `tile` repeated over a grid of `side` a side, a margin of 8 cells between copies.
fn repeated(tile: &Grid, side: usize) -> Grid {
  let mut g = Grid::new(side, side);
  let (pw, ph) = (tile.w + 8, tile.h + 8);
  for y in 0..side {
    for x in 0..side {
      let (tx, ty) = (x % pw, y % ph);
      if tx < tile.w && ty < tile.h {
        g.cells[y * side + x] = tile.get(tx, ty);
      }
    }
  }
  g
}

fn random(side: usize, states: u32, seed: u64) -> Grid {
  let mut g = Grid::new(side, side);
  let mut s = seed | 1;
  for c in g.cells.iter_mut() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    *c = ((s >> 24) % states as u64) as u8;
  }
  g
}

/// Cell-updates per second of `run(gens)` on `cells` cells: a stride of generations that takes
/// some 0.2 s, the best of three.
fn rate(cells: f64, mut run: impl FnMut(u64) -> f64) -> f64 {
  let mut gens = 2u64;
  run(gens);
  loop {
    let t = run(gens);
    if t > 0.05 || gens >= 1 << 16 {
      gens = ((gens as f64 * 0.2 / t.max(1e-6)).ceil() as u64).clamp(1, 1 << 16);
      break;
    }
    gens *= 4;
  }
  let best = (0..3).map(|_| run(gens)).fold(f64::INFINITY, f64::min);
  cells * gens as f64 / best
}


/// A grid of bytes stepped cell by cell, as the plain cells of a rule without a network are
/// (`cpu::sparse`): the LUT indexed by the neighbourhood's states, or the tree walked.
struct ByteGrid {
  side: usize,
  /// the cells with a ring of zeros, `side + 2` a row
  cur: Vec<u8>,
  nxt: Vec<u8>,
}

impl ByteGrid {
  fn new(g: &Grid) -> ByteGrid {
    let w = g.w + 2;
    let mut cur = vec![0u8; w * (g.h + 2)];
    for y in 0..g.h {
      cur[(y + 1) * w + 1..(y + 1) * w + 1 + g.w].copy_from_slice(&g.cells[y * g.w..(y + 1) * g.w]);
    }
    ByteGrid { side: g.w, nxt: cur.clone(), cur }
  }
  fn offsets(&self, order: &[ghl::Pos]) -> Vec<isize> {
    let w = (self.side + 2) as isize;
    order.iter().map(|p| p.offset()).map(|(dx, dy)| dy as isize * w + dx as isize).collect()
  }
  /// `gens` generations from generation `gen0` (a rule whose generations alternate takes the LUT
  /// of each).
  fn lut(&mut self, rule: &Rule, gen0: u64, gens: u64) {
    let offs = self.offsets(rule.neighbourhood().fields());
    let bits = rule.planes();
    let w = self.side + 2;
    for g in gen0..gen0 + gens {
      let table = rule.for_generation(g).table().expect("a LUT");
      for y in 1..=self.side {
        for x in 1..=self.side {
          let i = y * w + x;
          let mut index = 0usize;
          for (f, &o) in offs.iter().enumerate() {
            index |= (self.cur[(i as isize + o) as usize] as usize) << (bits as usize * f);
          }
          self.nxt[i] = table[index];
        }
      }
      std::mem::swap(&mut self.cur, &mut self.nxt);
    }
  }
  fn tree(&mut self, tree: &RuleTree, gens: u64) {
    let offs = self.offsets(RuleTree::order(tree.neighbours()));
    let w = self.side + 2;
    let mut vars = [0u8; 9];
    let n = offs.len();
    for _ in 0..gens {
      for y in 1..=self.side {
        for x in 1..=self.side {
          let i = y * w + x;
          for (f, &o) in offs.iter().enumerate() {
            vars[f] = self.cur[(i as isize + o) as usize];
          }
          self.nxt[i] = tree.eval(&vars[..n]);
        }
      }
      std::mem::swap(&mut self.cur, &mut self.nxt);
    }
  }
  fn cells(&self) -> Vec<u8> {
    let w = self.side + 2;
    (0..self.side).flat_map(|y| self.cur[(y + 1) * w + 1..(y + 1) * w + 1 + self.side].to_vec()).collect()
  }
}

fn planes_of(g: &Grid, planes: usize) -> PlaneGrid {
  let mut p = PlaneGrid::new(planes, g.w, g.h);
  for y in 0..g.h {
    for x in 0..g.w {
      let v = g.get(x, y);
      if v != 0 {
        p.set(x, y, v);
      }
    }
  }
  p
}

fn cells_of(p: &PlaneGrid, side: usize) -> Vec<u8> {
  (0..side).flat_map(|y| (0..side).map(move |x| (x, y))).map(|(x, y)| p.get(x, y)).collect()
}

fn main() {
  let mut args: Vec<String> = std::env::args().skip(1).collect();
  let mut take = |name: &str| -> Option<String> {
    let i = args.iter().position(|a| a == name)?;
    let v = args.remove(i + 1);
    args.remove(i);
    Some(v)
  };
  let rule_arg = take("--rule").expect("--rule NAME|FILE");
  // the patterns, each repeated over the grid: `pattern0`, `pattern1`, ... in the order given
  let mut patterns = Vec::new();
  while let Some(p) = take("--pattern") {
    patterns.push(p);
  }
  let gpu_side: usize = take("--gpu-side").map_or(4096, |s| s.parse().unwrap());
  let cpu_side: usize = take("--cpu-side").map_or(1024, |s| s.parse().unwrap());
  let (no_gpu, no_cpu) = (args.iter().any(|a| a == "--no-gpu"), args.iter().any(|a| a == "--no-cpu"));
  let rule = if Path::new(&rule_arg).is_file() { Rule::load(&rule_arg) } else { Rule::named(&rule_arg) }.unwrap_or_else(|e| panic!("{rule_arg}: {e}"));
  let net = rule.network().unwrap_or_else(|| panic!("{}: no gate network", rule.name())).clone();
  let with_net = rule.with_network_on(Platforms { cpu: true, gpu: true });
  let without = rule.with_network_on(Platforms { cpu: false, gpu: false });
  // a Life-like rule: its adder tree as well (the interpreter would not run: Life-like rules run
  // on their adder trees or compiled networks); a rule whose generations alternate has no LUT
  // kernel on the GPU
  let life = rule.life_like_masks().is_some();
  let adder = life.then(|| rule.with_adder_tree());
  let interpreted = (!life).then(|| rule.with_network(Network::parse(&net.to_netlist()).unwrap()).unwrap());
  println!("rule {} states {} planes {} gates {} kind {:?} lut {}", rule.name(), rule.states(), rule.planes(), net.gates().len(), net.kind(), rule.table().map_or(0, |t| t.len()));
  let tiles: Vec<Grid> = patterns.iter().map(|p| raster(&Pattern::load(p).unwrap_or_else(|e| panic!("{p}: {e}")).pattern, &rule, gpu_side)).collect();
  for (i, (p, t)) in patterns.iter().zip(&tiles).enumerate() {
    println!("content pattern{i} {}x{} {p}", t.w, t.h);
  }
  let contents = |side: usize| -> Vec<(String, Grid)> {
    let mut v: Vec<(String, Grid)> = tiles.iter().enumerate().map(|(i, t)| (format!("pattern{i}"), repeated(t, side))).collect();
    v.push(("random".into(), random(side, rule.states(), 0x9E37_79B9 ^ side as u64)));
    v
  };

  #[cfg(feature = "gpu")]
  if !no_gpu {
    use ghl::gpu::{brute::DenseGrid, brute::DenseKernels, GpuContext};
    let ctx = GpuContext::new().expect("a GPU");
    let kernels = |r: &Rule, form: &str| match DenseKernels::new(&ctx, r) {
      Ok(k) => Some(k),
      Err(e) => {
        println!("skip gpu {form}: {}", e.to_string().replace('\n', " "));
        None
      }
    };
    let (kn, kl) = (kernels(&with_net, "network"), if rule.alternates() { None } else { kernels(&without, "lookups") });
    let ka = adder.as_ref().and_then(|a| kernels(a, "adder"));
    println!("gpu {} | network: {} | adder: {} | lookups: {}", ctx.describe(), kn.as_ref().map_or("-".into(), |k| k.name()), ka.as_ref().map_or("-".into(), |k| k.name()), kl.as_ref().map_or("-".into(), |k| k.name()));
    for (content, cells) in contents(gpu_side) {
      let s = gpu_side as u64;
      // the forms agree after a few generations
      if let (Some(kn), Some(kl)) = (&kn, &kl) {
        let mut a = DenseGrid::new(&ctx, kn, s, s, 0, 0, Some(&cells)).unwrap();
        let mut b = DenseGrid::new(&ctx, kl, s, s, 0, 0, Some(&cells)).unwrap();
        a.step(&ctx, kn, 8, 0, false);
        b.step(&ctx, kl, 8, 0, false);
        let same = a.download(&ctx).cells == b.download(&ctx).cells;
        println!("agree gpu {content} {same}");
      }
      if let (Some(kn), Some(ka)) = (&kn, &ka) {
        let mut a = DenseGrid::new(&ctx, kn, s, s, 0, 0, Some(&cells)).unwrap();
        let mut b = DenseGrid::new(&ctx, ka, s, s, 0, 0, Some(&cells)).unwrap();
        a.step(&ctx, kn, 8, 0, false);
        b.step(&ctx, ka, 8, 0, false);
        println!("agree gpu adder {content} {}", a.download(&ctx).cells == b.download(&ctx).cells);
      }
      for (form, k) in [("network", &kn), ("adder", &ka), ("lookups", &kl)] {
        let Some(k) = k else { continue };
        for shared in [false, true] {
          let mut g = DenseGrid::new(&ctx, k, s, s, 0, 0, Some(&cells)).unwrap();
          let mut gen0 = 0u64;
          let cups = rate((s * s) as f64, |gens| {
            let t = ctx.timed(|| g.step(&ctx, k, gens, gen0, shared));
            gen0 += gens;
            t
          });
          println!("measure gpu {form} {content} {gpu_side} {} {cups:.4e}", if shared { "shared" } else { "plain" });
        }
      }
    }
  }
  #[cfg(not(feature = "gpu"))]
  let _ = no_gpu;

  if !no_cpu {
    let planes = rule.planes() as usize;
    for (content, cells) in contents(cpu_side) {
      // the forms agree after a few generations
      let mut want = ByteGrid::new(&cells);
      match rule.table() {
        Some(_) => want.lut(&rule, 0, 4),
        None => want.tree(rule.tree().unwrap(), 4),
      }
      let want = want.cells();
      let forms = [("compiled", Some(&with_net)), ("adder", adder.as_ref()), ("interpreted", interpreted.as_ref())];
      for (form, r) in forms.into_iter().filter_map(|(f, r)| Some((f, r?))) {
        let leaf = Leaf::new(r);
        let mut g = planes_of(&cells, planes);
        let mut tmp = g.clone();
        leaf.step(&mut g, &mut tmp, 4, 0);
        println!("agree cpu {form} {content} {}", cells_of(&g, cpu_side) == want);
        let mut g = planes_of(&cells, planes);
        let cups = rate((cpu_side * cpu_side) as f64, |gens| {
          let t = Instant::now();
          leaf.step(&mut g, &mut tmp, gens as usize, 0);
          t.elapsed().as_secs_f64()
        });
        println!("measure cpu {form} {content} {cpu_side} leaf {cups:.4e}");
      }
      let mut g = ByteGrid::new(&cells);
      if rule.table().is_some() {
        let mut gen0 = 0u64;
        let cups = rate((cpu_side * cpu_side) as f64, |gens| {
          let t = Instant::now();
          g.lut(&rule, gen0, gens);
          gen0 += gens;
          t.elapsed().as_secs_f64()
        });
        println!("measure cpu lut {content} {cpu_side} cells {cups:.4e}");
      }
      if let Some(tree) = rule.tree() {
        let mut g = ByteGrid::new(&cells);
        let cups = rate((cpu_side * cpu_side) as f64, |gens| {
          let t = Instant::now();
          g.tree(tree, gens);
          t.elapsed().as_secs_f64()
        });
        println!("measure cpu tree {content} {cpu_side} cells {cups:.4e}");
      }
    }
  }
}
