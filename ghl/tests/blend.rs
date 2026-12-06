//! The generations within a frame, counted where plain cells step them: after a run of up to 64
//! generations, each cell's counts (`Universe::blend_take`) equal those of the same cells read a
//! generation at a time from a reference; the next run is counted from where the last ended; a run
//! of more generations, one the recursion leapt, no run at all and an edit say why there are none.

use std::path::PathBuf;

use ghl::{
  blend::{Blend, BlendCells, NoBlend},
  blocks::rgb9e5_to_rgb,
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

fn wireworld() -> Rule {
  let text = "@RULE WireWorldT\n@TABLE\nn_states:4\nneighborhood:Moore\nsymmetries:permute\nvar a={0,1,2,3}\nvar b={0,1,2,3}\nvar c={0,1,2,3}\nvar d={0,1,2,3}\nvar e={0,1,2,3}\nvar f={0,1,2,3}\nvar g={0,1,2,3}\nvar h={0,2,3}\nvar i={0,2,3}\nvar j={0,2,3}\nvar k={0,2,3}\nvar l={0,2,3}\nvar m={0,2,3}\nvar n={0,2,3}\n1,a,b,c,d,e,f,g,h,2\n2,a,b,c,d,e,f,g,h,3\n3,1,h,i,j,k,l,m,n,1\n3,1,1,i,j,k,l,m,n,1\n";
  Rule::from_rule_text(text, "WireWorldT", "rule").unwrap()
}

fn palette() -> Vec<[f32; 3]> {
  (0..256).map(|s| [(s % 7) as f32 / 6.0, (s % 5) as f32 / 4.0, (s % 3) as f32 / 2.0]).collect()
}

fn universe(rule: &Rule, g: &Grid, regime: Regime) -> Universe {
  let mut u = Universe::new(rule.clone(), Config { regime: Some(regime), detect_cycles: false, ..Config::cpu() }).unwrap();
  u.load(&Pattern::Cells(g.clone()), (-30, 17)).unwrap();
  u
}

/// The counts of `rect`'s cells over the next `k` generations of `reference`, read one at a time:
/// per cell, the generations in each state.
fn counted(reference: &mut Universe, rect: Rect, k: u64) -> Vec<Vec<(u8, u32)>> {
  let mut hist: Vec<Vec<(u8, u32)>> = vec![Vec::new(); rect.area() as usize];
  let mut cells = vec![0u8; rect.area() as usize];
  for _ in 0..k {
    reference.step(1);
    reference.read_region(rect, &mut cells);
    for (h, &c) in hist.iter_mut().zip(&cells) {
      match h.iter_mut().find(|e| e.0 == c) {
        Some(e) => e.1 += 1,
        None => h.push((c, 1)),
      }
    }
  }
  hist
}

fn compare(what: &str, b: &Blend, want: &[Vec<(u8, u32)>], k: u64, pal: &[[f32; 3]]) {
  assert_eq!(b.generations as u64, k, "{what}");
  // a cell not listed held one state throughout
  let mut listed = vec![false; want.len()];
  for &c in &b.changed {
    listed[c as usize] = true;
  }
  for (i, h) in want.iter().enumerate().filter(|e| !listed[e.0]) {
    assert_eq!(h.len(), 1, "{what}: cell {i} changed but is not listed: {h:?}");
  }
  match &b.counts {
    BlendCells::Live(live) => {
      assert_eq!(live.len(), b.changed.len(), "{what}");
      for (&c, &n) in b.changed.iter().zip(live) {
        let h = &want[c as usize];
        let want_n: u32 = h.iter().filter(|e| e.0 != 0).map(|e| e.1).sum();
        assert_eq!(n as u32, want_n, "{what}: cell {c}: {h:?}");
      }
    }
    BlendCells::Lifted(colours) => {
      assert_eq!(colours.len(), b.changed.len(), "{what}");
      for (&c, &v) in b.changed.iter().zip(colours) {
        let h = &want[c as usize];
        let w: f64 = h.iter().map(|e| (e.1 as f64).sqrt()).sum();
        let mean: Vec<f64> = (0..3).map(|ch| h.iter().map(|e| (e.1 as f64).sqrt() * pal[e.0 as usize][ch] as f64).sum::<f64>() / w).collect();
        let got = rgb9e5_to_rgb(v);
        assert!((0..3).all(|ch| (got[ch] as f64 - mean[ch]).abs() <= 1.0 / 400.0), "{what}: cell {c}: {got:?} for {mean:?} ({h:?})");
      }
    }
  }
}

fn cases() -> Vec<(Rule, Grid, &'static str)> {
  let (counter, hutton) = load("presets/hutton32b_8bit_counter.rle");
  vec![
    (Rule::named("B3/S23").unwrap(), soup(160, 120, 2, 35, 3), "a Life soup (tiles)"),
    (hutton.clone(), counter, "the counter (tiles)"),
    (hutton, soup(120, 100, 32, 25, 7), "a Hutton32b soup (tiles)"),
    (wireworld(), soup(110, 90, 4, 50, 9), "a WireWorld soup (a grid of bytes)"),
  ]
}

#[test]
fn plain_cells_count_their_generations() {
  let pal = palette();
  for (rule, g, what) in cases() {
    let mut u = universe(&rule, &g, Regime::PlainCells);
    let mut reference = universe(&rule, &g, Regime::HostRecursion);
    // plain cells hold the state from the first generation on
    u.step(1);
    reference.step(1);
    assert_eq!(u.holder(), EngineKind::HostCells, "{what}");
    let bb = u.bounding_box().unwrap();
    // a view that cuts tiles and the pattern, from a corner off the tiles' lattice
    let rect = Rect::new(bb.x + 13, bb.y - 9, bb.w - 20, bb.h / 2 + 30);
    u.blend_begin(rect);
    assert_eq!(u.blend_take(Some(&pal)), Err(NoBlend::Still), "{what}: nothing run yet");
    // runs one after another, each counted from where the last ended
    for k in [1u64, 7, 64, 3] {
      u.step(k);
      let want = counted(&mut reference, rect, k);
      let b = u.blend_take(Some(&pal)).unwrap_or_else(|e| panic!("{what}: {k} generations: {e:?}"));
      compare(&format!("{what}: {k} generations"), &b, &want, k, &pal);
    }
    // more than 64 generations
    u.step(65);
    reference.step(65);
    assert_eq!(u.blend_take(Some(&pal)), Err(NoBlend::Long), "{what}");
    // and counted again from there
    u.step(5);
    let want = counted(&mut reference, rect, 5);
    compare(&format!("{what}: after a long run"), &u.blend_take(Some(&pal)).unwrap(), &want, 5, &pal);
    // an edit ends the counting: the frame after has none, the next is counted again
    let edit = [((rect.x + 2, rect.y + 3), 1u8)];
    u.set_cells(&edit);
    reference.set_cells(&edit);
    u.step(2);
    reference.step(2);
    assert_eq!(u.blend_take(Some(&pal)), Err(NoBlend::Edited), "{what}: across an edit");
    u.step(9);
    let want = counted(&mut reference, rect, 9);
    compare(&format!("{what}: after an edit"), &u.blend_take(Some(&pal)).unwrap(), &want, 9, &pal);
  }
}

#[test]
fn the_recursion_leaps() {
  let (g, rule) = load("presets/hutton32b_8bit_counter.rle");
  let mut u = universe(&rule, &g, Regime::HostRecursion);
  u.step(64);
  let rect = u.bounding_box().unwrap();
  u.blend_begin(rect);
  u.step(16);
  assert_eq!(u.holder(), EngineKind::Host);
  assert_eq!(u.blend_take(None), Err(NoBlend::Leapt));
}

/// A session asked for blends: each frame of single cells carries the counts of the generations
/// since the frame before, while it steps and while it plays; a zoomed-out frame and a frame the
/// recursion leapt to say why they have none.
#[test]
fn a_sessions_frames_carry_their_generations() {
  use ghl::live::{Session, SessionConfig, Speed, View};
  use std::time::{Duration, Instant};
  let pal = palette();
  for (rule, g, what) in cases() {
    let u = universe(&rule, &g, Regime::PlainCells);
    let bb = u.bounding_box().unwrap();
    let view = View::cells(bb.x - 5, bb.y - 4, bb.w as u32 + 10, bb.h as u32 + 8);
    let rect = view.rect();
    let config = SessionConfig { view, speed: Speed::PerSecond(150.0), frame_interval: Duration::from_millis(4), palette: Some(pal.clone()), blend: true, ..Default::default() };
    let s = Session::new(u, config);
    // the reference, a generation at a time, replayed from the start when behind
    let mut reference = universe(&rule, &g, Regime::HostRecursion);
    let mut check = |f: &ghl::live::Frame, label: &str| {
      let Some(Ok(b)) = &f.blend else { return false };
      let k = b.generations as u64;
      let from = f.generation - k;
      if reference.generation() > from {
        reference = universe(&rule, &g, Regime::HostRecursion);
      }
      let d = from - reference.generation();
      reference.step(d);
      let want = counted(&mut reference, rect, k);
      compare(&format!("{what}: {label}, frame {} at generation {}", f.seq, f.generation), b, &want, k, &pal);
      true
    };
    s.settle();
    for k in [1u64, 6, 30] {
      s.step(k);
      s.settle();
      let f = s.frame();
      assert!(f.blend.is_some(), "{what}: a frame without its blend");
      check(&f, &format!("a step of {k}"));
    }
    // playing: every frame with a blend is counted right, and most have one
    s.play();
    let (t, mut seq, mut counted_frames, mut frames) = (Instant::now(), s.frame().seq, 0, 0);
    while t.elapsed() < Duration::from_millis(300) {
      if let Some(f) = s.frame_after(seq, Duration::from_millis(100)) {
        seq = f.seq;
        frames += 1;
        counted_frames += check(&f, "playing") as u32;
      }
    }
    s.pause();
    assert!(counted_frames * 2 >= frames, "{what}: {counted_frames} of {frames} frames counted");
    // zoomed out: none
    s.set_view(View { level: 2, ..view });
    s.step(3);
    s.settle();
    assert_eq!(s.frame().blend, Some(Err(NoBlend::Zoomed)), "{what}");
  }
  // the recursion leaps
  let (g, rule) = load("presets/hutton32b_8bit_counter.rle");
  let u = universe(&rule, &g, Regime::HostRecursion);
  let view = View::cells(-40, 0, 300, 200);
  let s = Session::new(u, SessionConfig { view, blend: true, ..Default::default() });
  s.settle();
  s.step(16);
  s.settle();
  assert_eq!(s.frame().blend, Some(Err(NoBlend::Leapt)));
}
