//! Zoomed-out views of a rule of many states from every holder of the state: the live cells per
//! block and the mean of their colours (`Universe::colours`) equal those counted in the cells
//! (`read_region`), at levels below the base tile, at a tile's size and far beyond, for views that
//! start anywhere, while the universe steps on and when the palette changes.

use std::path::PathBuf;

use ghl::{
  blocks::{rgb9e5, rgb9e5_to_rgb},
  io::read_rle,
  Config, EngineKind, Grid, Pattern, Rect, Regime, Rule, Universe,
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

fn load(rel: &str) -> (Grid, Rule) {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../research/patterns").join(rel);
  let (g, rule) = read_rle(&std::fs::read_to_string(path).unwrap()).unwrap();
  (g, Rule::named(if rule.is_empty() { "Hutton32b" } else { &rule }).unwrap())
}

/// WireWorld as a table: a rule without a gate network, whose plain cells are a grid of bytes.
fn wireworld() -> Rule {
  let text = "@RULE WireWorldT\n@TABLE\nn_states:4\nneighborhood:Moore\nsymmetries:permute\nvar a={0,1,2,3}\nvar b={0,1,2,3}\nvar c={0,1,2,3}\nvar d={0,1,2,3}\nvar e={0,1,2,3}\nvar f={0,1,2,3}\nvar g={0,1,2,3}\nvar h={0,2,3}\nvar i={0,2,3}\nvar j={0,2,3}\nvar k={0,2,3}\nvar l={0,2,3}\nvar m={0,2,3}\nvar n={0,2,3}\n1,a,b,c,d,e,f,g,h,2\n2,a,b,c,d,e,f,g,h,3\n3,1,h,i,j,k,l,m,n,1\n3,1,1,i,j,k,l,m,n,1\n";
  Rule::from_rule_text(text, "WireWorldT", "rule").unwrap()
}

/// A colour per state, each its own; `shift` makes another palette.
fn palette(shift: usize) -> Vec<[f32; 3]> {
  (0..256).map(|s| [((s + shift) % 7) as f32 / 6.0, ((s * 3 + shift) % 11) as f32 / 10.0, ((s * 5 + shift) % 13) as f32 / 12.0]).collect()
}

/// The blocks counted in the live cells, which lie in `bounds`: counts and mean colours.
#[expect(clippy::too_many_arguments, reason = "a view's corner, level and size, as Universe::colours takes them")]
fn reference(u: &Universe, bounds: Rect, bx0: i64, by0: i64, level: u32, nx: usize, ny: usize, pal: &[[f32; 3]]) -> (Vec<u32>, Vec<[f64; 3]>) {
  let mut cells = vec![0u8; bounds.area() as usize];
  u.read_region(bounds, &mut cells);
  let (mut live, mut sum) = (vec![0u32; nx * ny], vec![[0f64; 3]; nx * ny]);
  for (i, &c) in cells.iter().enumerate().filter(|e| *e.1 != 0) {
    let (x, y) = (bounds.x + (i as u64 % bounds.w) as i64, bounds.y + (i as u64 / bounds.w) as i64);
    let (bi, bj) = ((x >> level) - bx0, (y >> level) - by0);
    if bi >= 0 && bj >= 0 && (bi as usize) < nx && (bj as usize) < ny {
      let k = bj as usize * nx + bi as usize;
      live[k] += 1;
      for ch in 0..3 {
        sum[k][ch] += pal[c as usize][ch] as f64;
      }
    }
  }
  let mean = sum.iter().zip(&live).map(|(s, &n)| if n == 0 { [0.0; 3] } else { s.map(|v| v / n as f64) }).collect();
  (live, mean)
}

/// Every level's blocks from `u` against the reference, for views from several corners.
fn check(what: &str, u: &mut Universe, pal: &[[f32; 3]]) {
  let bb = u.bounding_box().expect("live cells");
  let bounds = Rect::new(bb.x - 1, bb.y - 1, bb.w + 2, bb.h + 2);
  for level in [1u32, 2, 3, 4, 5, 6, 7, 9, 12] {
    let (nx, ny) = (((bb.w >> level) + 5) as usize, ((bb.h >> level) + 4) as usize);
    for (dx, dy) in [(-2i64, -1i64), (1, 2), (-1, 0)] {
      let (bx0, by0) = ((bb.x >> level) + dx, (bb.y >> level) + dy);
      let (want_live, want_mean) = reference(u, bounds, bx0, by0, level, nx, ny, pal);
      let (mut live, mut mean) = (vec![7u32; nx * ny], vec![0u32; nx * ny]);
      u.colours(bx0, by0, level, nx, ny, pal, &mut live, &mut mean);
      assert_eq!(live, want_live, "{what}: live cells per block at level {level} from ({bx0}, {by0})");
      // the counts are those of coverage
      let mut counts = vec![0u32; nx * ny];
      u.coverage(bx0, by0, level, nx, ny, &mut counts);
      assert_eq!(counts, live, "{what}: coverage at level {level}");
      for k in (0..nx * ny).filter(|&k| live[k] > 0) {
        let got = rgb9e5_to_rgb(mean[k]);
        let w = want_mean[k];
        // RGB9E5's step: 1/512 of the largest channel
        let tol = w.iter().fold(0f64, |a, &b| a.max(b)) / 400.0 + 1e-6;
        assert!((0..3).all(|c| (got[c] as f64 - w[c]).abs() <= tol), "{what}: block {k} at level {level} from ({bx0}, {by0}): {got:?} for {w:?} ({} live)", live[k]);
      }
    }
  }
}

fn universe(rule: &Rule, g: &Grid, config: Config, gens: u64) -> Universe {
  let mut u = Universe::new(rule.clone(), config).unwrap();
  u.load(&Pattern::Cells(g.clone()), (-40, 13)).unwrap();
  u.step(gens);
  u
}

fn cases() -> Vec<(Rule, Grid, &'static str)> {
  let (counter, hutton) = load("presets/hutton32b_8bit_counter.rle");
  vec![(hutton.clone(), counter, "the counter (Hutton32b)"), (hutton, soup(300, 220, 32, 30, 5), "a Hutton32b soup"), (wireworld(), soup(260, 200, 4, 50, 11), "a WireWorld soup")]
}

#[test]
fn colours_of_the_recursion() {
  for (rule, g, what) in cases() {
    let mut u = universe(&rule, &g, Config { regime: Some(Regime::HostRecursion), detect_cycles: false, ..Config::cpu() }, 64);
    assert_eq!(u.holder(), EngineKind::Host);
    check(&format!("{what}, the recursion"), &mut u, &palette(0));
    // the nodes' colours are of the palette: another palette, other colours
    check(&format!("{what}, the recursion, another palette"), &mut u, &palette(3));
    // and of the state: on, the same
    u.step(100);
    check(&format!("{what}, the recursion, stepped on"), &mut u, &palette(3));
  }
}

#[test]
fn colours_of_plain_cells() {
  // the tiles (rules with a gate network) and the grid of bytes (WireWorld)
  for (rule, g, what) in cases() {
    let mut u = universe(&rule, &g, Config { regime: Some(Regime::PlainCells), detect_cycles: false, ..Config::cpu() }, 3);
    assert_eq!(u.holder(), EngineKind::HostCells, "{what}");
    check(&format!("{what}, plain cells"), &mut u, &palette(0));
    check(&format!("{what}, plain cells, another palette"), &mut u, &palette(5));
    // a tile's colour is kept while it does not change: stepped, the changed ones are summed again
    for _ in 0..3 {
      u.step(1);
      assert_eq!(u.holder(), EngineKind::HostCells, "{what}");
      check(&format!("{what}, plain cells, a generation on"), &mut u, &palette(5));
    }
  }
}

#[cfg(feature = "gpu")]
#[test]
fn colours_of_the_gpu() {
  let Ok(ctx) = ghl::GpuContext::new() else {
    eprintln!("no GPU, skipping");
    return;
  };
  let config = Config { engines: ghl::Engines::Gpu, calibrate: false, regime: Some(Regime::PlainCells), detect_cycles: false, ..Config::default() };
  for (rule, g, what) in cases().into_iter().take(2) {
    let mut u = Universe::with_gpu(rule.clone(), config.clone(), ctx.clone()).unwrap();
    u.load(&Pattern::Cells(g.clone()), (-40, 13)).unwrap();
    u.step(256);
    assert!(u.holder().on_gpu(), "{what}: held by {:?}", u.holder());
    check(&format!("{what}, the GPU"), &mut u, &palette(1));
  }
}

/// The packing the frames use: wgpu's RGB9E5 for (1, 0.5, 0.25), and black.
#[test]
fn rgb9e5_is_the_graphics_apis() {
  assert_eq!(rgb9e5([1.0, 0.5, 0.25]), 256 | 128 << 9 | 64 << 18 | 16 << 27);
  assert_eq!(rgb9e5([0.0; 3]), 0);
  assert_eq!(rgb9e5_to_rgb(rgb9e5([0.25, 0.0, 1.0])), [0.25, 0.0, 1.0]);
}
