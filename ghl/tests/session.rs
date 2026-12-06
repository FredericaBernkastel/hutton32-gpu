//! A session driven as a front end drives one: every frame it publishes is the universe at the
//! frame's generation, whatever was played, paused, stepped, edited or rewound before. Times are
//! checked only loosely here (`tests/latency.rs` measures them).

use std::{
  sync::Arc,
  time::{Duration, Instant},
};

use ghl::{
  live::{Frame, Layer, Mark, Overlay, Pixels, Session, SessionConfig, Speed, View},
  Config, EngineKind, Grid, Pattern, Rect, Regime, Rule, Universe,
};

fn soup(w: usize, h: usize, states: u32, density: u64, seed: u64) -> Grid {
  let mut g = Grid::new(w, h);
  let mut s = seed | 1;
  for c in g.cells.iter_mut() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    *c = if s % 100 < density { 1 + (s >> 32) as u8 % (states as u8 - 1) } else { 0 };
  }
  g
}

fn universe(rule: &Rule, g: &Grid, config: Config) -> Universe {
  let mut u = Universe::new(rule.clone(), config).unwrap();
  u.load(&Pattern::Cells(g.clone()), (0, 0)).unwrap();
  u
}

/// The recursion alone, by plain steps: what every frame is compared with.
struct Reference {
  u: Universe,
  rule: Rule,
  g: Grid,
  /// the edits made so far, with their generations
  edits: Vec<(u64, Vec<((i64, i64), u8)>)>,
}

impl Reference {
  fn new(rule: &Rule, g: &Grid) -> Reference {
    Reference { u: universe(rule, g, Config { regime: Some(Regime::HostRecursion), detect_cycles: false, ..Config::cpu() }), rule: rule.clone(), g: g.clone(), edits: Vec::new() }
  }
  /// The universe at `generation`, replayed from the start when that lies behind.
  fn at(&mut self, generation: u64) -> &Universe {
    if generation < self.u.generation() {
      self.u = universe(&self.rule, &self.g, Config { regime: Some(Regime::HostRecursion), detect_cycles: false, ..Config::cpu() });
      let edits = self.edits.clone();
      for (at, cells) in edits.iter().filter(|e| e.0 <= generation) {
        let d = at - self.u.generation();
        self.u.step(d);
        self.u.set_cells(cells);
      }
    }
    let d = generation - self.u.generation();
    self.u.step(d);
    &self.u
  }
  fn edit(&mut self, generation: u64, cells: &[((i64, i64), u8)]) {
    self.at(generation);
    self.u.set_cells(cells);
    self.edits.push((generation, cells.to_vec()));
  }
  /// Forget the edits made after `generation` (a rewind dropped them).
  fn rewind(&mut self, generation: u64) {
    self.edits.retain(|e| e.0 <= generation);
    self.u = universe(&self.rule, &self.g, Config { regime: Some(Regime::HostRecursion), detect_cycles: false, ..Config::cpu() });
    self.at(generation);
  }
}

/// The frame shows the reference's cells at its generation.
fn check(frame: &Frame, reference: &mut Reference, what: &str) {
  let u = reference.at(frame.generation);
  let rect = frame.view.rect();
  match &frame.pixels {
    Pixels::Cells(cells) => {
      let mut want = vec![0u8; rect.area() as usize];
      u.read_region(rect, &mut want);
      assert_eq!(cells.len(), want.len(), "{what}: the frame's size");
      if *cells != want {
        let bad = cells.iter().zip(&want).position(|(a, b)| a != b).unwrap();
        panic!("{what}: frame {} at generation {}: cell ({}, {}) shows {} for {} (cut from {:?})", frame.seq, frame.generation, rect.x + (bad as u64 % rect.w) as i64, rect.y + (bad as u64 / rect.w) as i64, cells[bad], want[bad], frame.holder);
      }
    }
    Pixels::Counts(counts) => {
      let mut cells = vec![0u8; rect.area() as usize];
      u.read_region(rect, &mut cells);
      let mut want = vec![0u32; frame.view.pixels()];
      for (i, &c) in cells.iter().enumerate() {
        if c != 0 {
          let (x, y) = (i % rect.w as usize, i / rect.w as usize);
          want[(y >> frame.view.level) * frame.view.w as usize + (x >> frame.view.level)] += 1;
        }
      }
      assert_eq!(*counts, want, "{what}: frame {} at generation {}: live cells per block", frame.seq, frame.generation);
    }
    Pixels::Colours { live, mean } => {
      let mut cells = vec![0u8; rect.area() as usize];
      u.read_region(rect, &mut cells);
      let (n, pal) = (frame.view.pixels(), palette());
      let (mut want, mut sum) = (vec![0u32; n], vec![[0f64; 3]; n]);
      for (i, &c) in cells.iter().enumerate().filter(|e| *e.1 != 0) {
        let (x, y) = (i % rect.w as usize, i / rect.w as usize);
        let k = (y >> frame.view.level) * frame.view.w as usize + (x >> frame.view.level);
        want[k] += 1;
        (0..3).for_each(|ch| sum[k][ch] += pal[c as usize][ch] as f64);
      }
      assert_eq!(*live, want, "{what}: frame {} at generation {}: live cells per block", frame.seq, frame.generation);
      for k in (0..n).filter(|&k| want[k] > 0) {
        let (got, w) = (ghl::blocks::rgb9e5_to_rgb(mean[k]), sum[k].map(|v| v / want[k] as f64));
        assert!((0..3).all(|ch| (got[ch] as f64 - w[ch]).abs() <= 1.0 / 400.0), "{what}: frame {}: block {k}'s colour {got:?} for {w:?}", frame.seq);
      }
    }
  }
}

/// The front end's colours, linear light: one of its own a state.
fn palette() -> Vec<[f32; 3]> {
  (0..32).map(|s| [(s % 7) as f32 / 6.0, (s % 5) as f32 / 4.0, (s % 3) as f32 / 2.0]).collect()
}

/// The frame after everything sent so far was carried out.
fn settled(s: &Session) -> Arc<Frame> {
  s.settle();
  // the frame of the settled state: published with the command that changed it
  let generation = s.status().generation;
  let t = Instant::now();
  loop {
    let f = s.frame();
    if f.seq > 0 && f.generation == generation {
      return f;
    }
    assert!(t.elapsed() < Duration::from_secs(10), "no frame of generation {generation}");
    std::thread::sleep(Duration::from_micros(200));
  }
}

fn rules() -> Vec<(Rule, Grid)> {
  let wire = "@RULE WireWorldT\n@TABLE\nn_states:4\nneighborhood:Moore\nsymmetries:permute\nvar a={0,1,2,3}\nvar b={0,1,2,3}\nvar c={0,1,2,3}\nvar d={0,1,2,3}\nvar e={0,1,2,3}\nvar f={0,1,2,3}\nvar g={0,1,2,3}\nvar h={0,2,3}\nvar i={0,2,3}\nvar j={0,2,3}\nvar k={0,2,3}\nvar l={0,2,3}\nvar m={0,2,3}\nvar n={0,2,3}\n1,a,b,c,d,e,f,g,h,2\n2,a,b,c,d,e,f,g,h,3\n3,1,h,i,j,k,l,m,n,1\n3,1,1,i,j,k,l,m,n,1\n";
  vec![
    (Rule::named("B3/S23").unwrap(), soup(180, 150, 2, 35, 51)),
    (Rule::named("Hutton32b").unwrap(), soup(120, 100, 32, 25, 52)),
    (Rule::from_rule_text(wire, "WireWorldT", "rule").unwrap(), soup(90, 80, 4, 60, 53)),
  ]
}

/// Steps by keypress, playing at a pace, pausing, edits, a rewind, a change of speed: every frame
/// on the way is the universe at its generation.
#[test]
fn a_session_shows_the_universe_it_drives() {
  for (rule, g) in rules() {
    let name = rule.name().to_string();
    let mut reference = Reference::new(&rule, &g);
    let view = View::cells(-20, -20, g.w as u32 + 40, g.h as u32 + 40);
    let s = Session::new(universe(&rule, &g, Config { detect_cycles: false, ..Config::default() }), SessionConfig { view, speed: Speed::PerSecond(200.0), frame_interval: Duration::from_millis(4), ..Default::default() });
    let f = settled(&s);
    assert_eq!((f.generation, f.view), (0, view));
    check(&f, &mut reference, &format!("{name}: the first frame"));
    // a generation per keypress
    for k in 1..=3u64 {
      s.step(1);
      let f = settled(&s);
      assert_eq!(f.generation, k, "{name}: a step is one generation");
      check(&f, &mut reference, &format!("{name}: step {k}"));
    }
    // playing at 200 generations a second, frame by frame
    s.play();
    let t = Instant::now();
    let mut seq = s.frame().seq;
    let mut frames = 0;
    while t.elapsed() < Duration::from_millis(300) {
      if let Some(f) = s.frame_after(seq, Duration::from_millis(100)) {
        seq = f.seq;
        frames += 1;
        check(&f, &mut reference, &format!("{name}: playing"));
      }
    }
    s.pause();
    let f = settled(&s);
    let st = s.status();
    assert!(!st.running && st.generation == f.generation);
    // frames came while it played; how many a display gets is measured on an idle machine, by
    // tests/latency.rs, and not asserted here, where the other tests share the cores
    assert!(frames >= 3, "{name}: {frames} frames in 0.3 s of playing");
    assert!((20..=75).contains(&(f.generation - 3)), "{name}: {} generations in 0.3 s at 200 a second", f.generation - 3);
    check(&f, &mut reference, &format!("{name}: paused"));
    // paused means paused
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(s.status().generation, f.generation);
    // an edit shows at once, and the universe goes on from it
    let paused_at = f.generation;
    let cells = vec![((5, 5), 1u8), ((6, 5), 1), ((7, 6), 1), ((200, 3), 1)];
    s.edit(cells.clone());
    reference.edit(paused_at, &cells);
    let f = settled(&s);
    assert_eq!(f.generation, paused_at);
    check(&f, &mut reference, &format!("{name}: after an edit"));
    s.step(40);
    check(&settled(&s), &mut reference, &format!("{name}: 40 generations after an edit"));
    // back to the start: the state the session began with, without the later edit
    s.rewind();
    reference.rewind(0);
    let f = settled(&s);
    assert_eq!(f.generation, 0, "{name}: a rewind");
    check(&f, &mut reference, &format!("{name}: rewound"));
    // an edit at the start changes the start
    let cells = vec![((1, 1), 1u8), ((2, 2), 1), ((3, 1), 0)];
    s.edit(cells.clone());
    reference.edit(0, &cells);
    s.step(17);
    check(&settled(&s), &mut reference, &format!("{name}: from the edited start"));
    s.rewind();
    let f = settled(&s);
    assert_eq!(f.generation, 0);
    check(&f, &mut reference, &format!("{name}: rewound to the edited start"));
    // as fast as it goes, then strides of 64, changed while it plays
    s.set_speed(Speed::Max);
    s.play();
    std::thread::sleep(Duration::from_millis(150));
    let reached = s.status().generation;
    s.set_speed(Speed::Stride(6));
    std::thread::sleep(Duration::from_millis(100));
    s.pause();
    let f = settled(&s);
    assert!(reached > 0 && f.generation > reached, "{name}: it ran at full speed ({reached}) and in strides ({})", f.generation);
    check(&f, &mut reference, &format!("{name}: after a run at two speeds"));
    // a zoomed-out view of the same state: live cells per block
    s.set_view(View { x: -8, y: -8, w: 60, h: 50, level: 3 });
    let f = settled(&s);
    assert_eq!(f.view.level, 3);
    check(&f, &mut reference, &format!("{name}: zoomed out"));
    // and the universe comes back as it is shown
    let generation = f.generation;
    let u = s.close();
    assert_eq!(u.generation(), generation);
    assert_eq!(u.fingerprint(), reference.at(generation).fingerprint(), "{name}: the universe handed back");
  }
}

/// A front end that gives a palette gets zoomed-out frames of a rule of many states with the mean
/// colour of each block's live cells, from the recursion and from plain cells, while it plays and
/// when it zooms; a rule of two states keeps its counts; without the palette, counts again.
#[test]
fn zoomed_out_frames_carry_colours() {
  for (rule, g) in rules() {
    for regime in [Regime::HostRecursion, Regime::PlainCells] {
      let name = format!("{}, {regime:?}", rule.name());
      let mut reference = Reference::new(&rule, &g);
      let view = View { x: -9, y: -7, w: 70, h: 60, level: 2 };
      let config = SessionConfig { view, speed: Speed::PerSecond(300.0), frame_interval: Duration::from_millis(4), palette: Some(palette()), ..Default::default() };
      let s = Session::new(universe(&rule, &g, Config { regime: Some(regime), detect_cycles: false, ..Config::cpu() }), config);
      let colours = rule.states() > 2;
      let f = settled(&s);
      assert_eq!(matches!(f.pixels, Pixels::Colours { .. }), colours, "{name}: the first frame");
      check(&f, &mut reference, &format!("{name}: the first frame"));
      s.play();
      let t = Instant::now();
      let mut seq = f.seq;
      while t.elapsed() < Duration::from_millis(150) {
        if let Some(f) = s.frame_after(seq, Duration::from_millis(100)) {
          seq = f.seq;
          check(&f, &mut reference, &format!("{name}: playing"));
        }
      }
      s.pause();
      for level in [1, 3, 5, 8] {
        s.set_view(View { x: -3, y: -2, w: 50, h: 40, level });
        let f = settled(&s);
        assert_eq!(matches!(f.pixels, Pixels::Colours { .. }), colours, "{name}: level {level}");
        check(&f, &mut reference, &format!("{name}: at level {level}"));
      }
      s.set_palette(None);
      let f = settled(&s);
      assert!(matches!(f.pixels, Pixels::Counts(_)), "{name}: without the palette");
      check(&f, &mut reference, &format!("{name}: without the palette"));
    }
  }
}

/// A stride that would take hours is cut short by a pause, by a step, by an edit and by a new
/// view, and the universe is where its last finished stride left it.
#[test]
fn commands_interrupt_a_long_stride() {
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(900, 900, 2, 35, 61);
  let mut reference = Reference::new(&rule, &g);
  let view = View::cells(300, 300, 200, 200);
  let s = Session::new(universe(&rule, &g, Config { detect_cycles: false, ..Config::cpu() }), SessionConfig { view, speed: Speed::Stride(40), frame_interval: Duration::from_millis(4), view_patience: Duration::from_millis(40), ..Default::default() });
  settled(&s);
  s.play();
  std::thread::sleep(Duration::from_millis(120));
  // a new view arrives although the stride never ends
  let moved = View::cells(100, 500, 220, 180);
  let seq = s.frame().seq;
  s.set_view(moved);
  let t = Instant::now();
  let f = loop {
    let f = s.frame_after(seq, Duration::from_millis(20)).unwrap_or_else(|| s.frame());
    if f.view == moved {
      break f;
    }
    assert!(t.elapsed() < Duration::from_secs(10), "the new view never came");
  };
  check(&f, &mut reference, "a view during a long stride");
  // a pause is obeyed
  let t = Instant::now();
  s.pause();
  s.settle();
  assert!(t.elapsed() < Duration::from_secs(5), "a pause took {:?}", t.elapsed());
  let st = s.status();
  assert!(!st.running && st.interrupts >= 1);
  // what was not finished was not half done either
  let f = settled(&s);
  check(&f, &mut reference, "after an interrupted stride");
  // steps and edits go through as on any paused session
  s.step(2);
  let g2 = settled(&s);
  assert_eq!(g2.generation, f.generation + 2);
  check(&g2, &mut reference, "a step after an interrupted stride");
}

/// A step that would take hours stops where it is at a pause: nothing of it is left to run, and
/// the universe stays at the generation it reached (plain cells alone, which never cross 2^40
/// generations in a test's time, whatever the memo knows).
#[test]
fn a_pause_drops_what_is_left_of_a_step() {
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(600, 600, 2, 35, 83);
  let mut reference = Reference::new(&rule, &g);
  let view = View::cells(200, 200, 200, 200);
  let s = Session::new(
    universe(&rule, &g, Config { regime: Some(Regime::PlainCells), detect_cycles: false, ..Config::cpu() }),
    SessionConfig { view, frame_interval: Duration::from_millis(4), ..Default::default() },
  );
  settled(&s);
  s.step(1 << 40);
  std::thread::sleep(Duration::from_millis(60));
  assert!(s.status().pending_steps > 0, "no step under way: {:?}", s.status());
  let t = Instant::now();
  s.pause();
  // (a settle would wait for the step's end, were what is left of it not dropped)
  while s.status().pending_steps > 0 {
    assert!(t.elapsed() < Duration::from_secs(5), "steps left {:?} after a pause: {:?}", t.elapsed(), s.status());
    std::thread::sleep(Duration::from_millis(1));
  }
  let f = settled(&s);
  assert!(t.elapsed() < Duration::from_secs(5), "a pause of a long step took {:?}", t.elapsed());
  let st = s.status();
  assert!(st.generation > 0 && st.generation < 1 << 40, "the step stopped at {}", st.generation);
  assert_eq!(f.generation, st.generation);
  check(&f, &mut reference, "a long step stopped by a pause");
  // paused means paused
  std::thread::sleep(Duration::from_millis(50));
  assert_eq!(s.status().generation, f.generation, "the step went on after the pause");
  // and a step after it runs as many generations as it asks for, no more
  s.step(3);
  let f3 = settled(&s);
  assert_eq!(f3.generation, f.generation + 3);
  check(&f3, &mut reference, "a step after a pause of a long step");
}

/// A long step shows how far it is: frames come while it runs, their generations rising, and the
/// status follows them, what has run and what is left adding up to the step. A new view is shown
/// meanwhile, a pause stops the step where it is, and a short step after it lands exactly (plain
/// cells alone, whose step of 2^40 generations runs for as long as the test looks).
#[test]
fn a_long_step_shows_how_far_it_is() {
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(600, 600, 2, 35, 89);
  let mut reference = Reference::new(&rule, &g);
  let view = View::cells(200, 200, 200, 200);
  let s = Session::new(
    universe(&rule, &g, Config { regime: Some(Regime::PlainCells), detect_cycles: false, ..Config::cpu() }),
    SessionConfig { view, frame_interval: Duration::from_millis(4), ..Default::default() },
  );
  let start = settled(&s).generation;
  let step = 1u64 << 40;
  s.step(step);
  let t = Instant::now();
  let mut seq = s.frame().seq;
  let (mut last, mut rising, mut checked) = (start, 0, 0);
  let mut moved = None;
  while t.elapsed() < Duration::from_millis(400) {
    let st = s.status();
    // (until the step's command is carried out the status is the one before it)
    if st.pending_steps > 0 {
      assert_eq!(st.generation - start + st.pending_steps, step, "what has run and what is left: {st:?}");
    }
    let Some(f) = s.frame_after(seq, Duration::from_millis(100)) else { continue };
    seq = f.seq;
    assert!(f.generation >= last, "frame {} at generation {} after one at {last}", f.seq, f.generation);
    if f.generation > last {
      rising += 1;
    }
    last = f.generation;
    // a few frames of the step against the reference, one of them in a new view
    if rising == 3 && checked == 0 || rising >= 8 && checked == 1 {
      checked += 1;
      check(&f, &mut reference, &format!("frame {} of a long step", f.seq));
      if moved.is_none() {
        let v = View::cells(100, 300, 180, 160);
        s.set_view(v);
        moved = Some(v);
      }
    }
    if moved.is_some_and(|v| f.view == v) && checked == 2 {
      checked += 1;
      check(&f, &mut reference, "a new view during a long step");
    }
  }
  assert!(rising >= 10, "{rising} frames with a new generation in 0.4 s of a long step");
  assert_eq!(checked, 3, "the new view during the step never came");
  s.pause();
  while s.status().pending_steps > 0 {
    assert!(t.elapsed() < Duration::from_secs(5), "steps left after a pause: {:?}", s.status());
    std::thread::sleep(Duration::from_millis(1));
  }
  let f = settled(&s);
  assert!(f.generation >= last && f.generation < start + step);
  check(&f, &mut reference, "a long step stopped by a pause");
  s.step(5);
  let f5 = settled(&s);
  assert_eq!(f5.generation, f.generation + 5);
  check(&f5, &mut reference, "a short step after a long one");
}

/// A step to a generation far ahead ends there exactly, after frames on the way: the recursion's
/// strides grow up to what is left (beyond 2^30), and the last of them make up the odd rest.
#[test]
fn a_far_step_ends_where_it_was_asked() {
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(256, 256, 2, 35, 97);
  let mut reference = Reference::new(&rule, &g);
  let view = View::cells(0, 0, 256, 256);
  let s = Session::new(
    universe(&rule, &g, Config { regime: Some(Regime::HostRecursion), detect_cycles: false, ..Config::cpu() }),
    SessionConfig { view, frame_interval: Duration::from_millis(4), ..Default::default() },
  );
  settled(&s);
  let target = (1u64 << 44) + 12345;
  s.step(target);
  let t = Instant::now();
  let mut seq = s.frame().seq;
  let mut seen = Vec::new();
  let f = loop {
    if let Some(f) = s.frame_after(seq, Duration::from_millis(100)) {
      seq = f.seq;
      assert!(seen.last().is_none_or(|&g| f.generation >= g) && f.generation <= target, "frame at generation {} after {seen:?}", f.generation);
      seen.push(f.generation);
      if f.generation == target {
        break f;
      }
    }
    assert!(t.elapsed() < Duration::from_secs(60), "the step is at {:?} after a minute (frames at {seen:?})", s.status());
  };
  seen.dedup();
  assert!(seen.len() >= 3, "frames on the way to {target}: {seen:?}");
  // (the status is refreshed just after the frame goes out)
  s.settle();
  let st = s.status();
  assert!(st.pending_steps == 0 && st.generation == target, "{st:?}");
  check(&f, &mut reference, "the end of a far step");
}

/// What the engines show of themselves, frame by frame.
#[test]
fn overlays_come_with_the_frames() {
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(300, 200, 2, 35, 71);
  let view = View::cells(0, 0, 300, 200);
  let custom: Arc<dyn Fn(&mut Universe, &View) -> Layer + Send + Sync> = Arc::new(|u, v| Layer { name: "custom".into(), marks: vec![Mark { rect: v.rect(), kind: 7, value: u.generation() }], text: vec![format!("{:?}", u.holder())] });
  let overlays = vec![Overlay::BoundingBox, Overlay::CellTiles, Overlay::Nodes { level: 6 }, Overlay::Events, Overlay::Custom(custom)];
  let s = Session::new(universe(&rule, &g, Config { detect_cycles: false, ..Config::cpu() }), SessionConfig { view, overlays, ..Default::default() });
  s.step(5);
  let f = settled(&s);
  assert_eq!(f.layers.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["bounding box", "cell tiles", "nodes", "events", "custom"]);
  let bbox = &f.layers[0];
  assert_eq!(bbox.marks.len(), 1);
  let b = bbox.marks[0].rect;
  assert!(b.w >= 290 && b.h >= 190, "the soup's bounding box: {b:?}");
  // the soup's tiles: every tile of the view exists, and a soup steps them all
  let tiles = &f.layers[1];
  assert!(tiles.marks.len() >= 5 * 4, "{} tiles", tiles.marks.len());
  assert!(tiles.marks.iter().filter(|m| m.kind == 1 || m.kind == 2).count() >= 12, "tiles stepped in the last generation: {:?}", tiles.text);
  assert!(tiles.marks.iter().all(|m| m.rect.w == 64 && m.rect.x % 64 == 0));
  // the quadtree's nodes of 64 cells: the view's lattice, each non-empty one with its ID
  let nodes = &f.layers[2];
  assert_eq!(nodes.marks.len(), 5 * 4);
  assert!(nodes.marks.iter().all(|m| m.kind == 1 && m.rect.w == 64));
  // Life has a network: no events
  assert!(f.layers[3].marks.is_empty());
  assert_eq!(f.layers[4].marks[0], Mark { rect: view.rect(), kind: 7, value: 5 });
  // none asked for, none cut
  s.set_overlays(Vec::new());
  s.step(1);
  assert!(settled(&s).layers.is_empty());
  // a rule stepped by events lists the cells it evaluates next
  let wire = rules().remove(2);
  let s = Session::new(universe(&wire.0, &wire.1, Config { detect_cycles: false, ..Config::cpu() }), SessionConfig { view: View::cells(0, 0, 90, 80), overlays: vec![Overlay::Events], ..Default::default() });
  s.step(3);
  let f = settled(&s);
  assert_eq!(f.holder, EngineKind::HostCells);
  assert!(!f.layers[0].marks.is_empty(), "the events' list: {:?}", f.layers[0].text);
  assert!(f.layers[0].marks.iter().all(|m| Rect::new(0, 0, 90, 80).contains(m.rect.x, m.rect.y)));
}

/// The GPU's grid and the flags of its tiles, once a long stride left the state there.
#[cfg(feature = "gpu")]
#[test]
fn the_gpus_tiles_as_an_overlay() {
  if ghl::GpuContext::new().is_err() {
    eprintln!("no GPU, skipping");
    return;
  }
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(700, 600, 2, 35, 81);
  let mut reference = Reference::new(&rule, &g);
  let view = View::cells(-50, -50, 800, 700);
  let s = Session::new(universe(&rule, &g, Config { engines: ghl::Engines::Gpu, calibrate: false, detect_cycles: false, ..Config::default() }), SessionConfig { view, overlays: vec![Overlay::GpuTiles], ..Default::default() });
  let mut seen = false;
  for _ in 0..6 {
    s.step(4096);
    let f = settled(&s);
    check(&f, &mut reference, "a stride with the GPU in the duel");
    if f.holder.on_gpu() {
      let layer = &f.layers[0];
      assert!(layer.marks.iter().any(|m| m.kind == 0) && layer.marks.iter().any(|m| m.kind == 3), "the grid and its flagged tiles: {:?}", layer.text);
      // every live cell lies in a tile flagged as live
      let Pixels::Cells(cells) = &f.pixels else { unreachable!() };
      let rect = f.view.rect();
      for (i, &c) in cells.iter().enumerate() {
        if c != 0 {
          let (x, y) = (rect.x + (i as u64 % rect.w) as i64, rect.y + (i as u64 / rect.w) as i64);
          assert!(layer.marks.iter().any(|m| m.kind == 3 && m.value & 2 != 0 && m.rect.contains(x, y)), "the live cell ({x}, {y}) lies in no tile flagged live");
        }
      }
      seen = true;
      break;
    }
  }
  if !seen {
    eprintln!("the GPU won no duel on this machine: its overlay was not checked");
  }
}

/// A session that started on the host's engines gets the GPU's while it plays: the kernels are
/// compiled on a thread of their own, frames keep coming meanwhile, and the duels after it have
/// the GPU in them.
#[cfg(feature = "gpu")]
#[test]
fn a_session_gets_its_gpu_while_it_plays() {
  let rule = Rule::named("B3/S23").unwrap();
  let g = soup(700, 600, 2, 35, 91);
  let mut reference = Reference::new(&rule, &g);
  let s = Session::new(universe(&rule, &g, Config { detect_cycles: false, ..Config::default() }), SessionConfig { view: View::cells(-50, -50, 800, 700), speed: Speed::PerSecond(100.0), frame_interval: Duration::from_millis(8), ..Default::default() });
  assert_eq!(s.status().gpu, ghl::live::GpuState::None);
  s.play();
  s.attach_gpu(None);
  let t = Instant::now();
  let before = s.frame().seq;
  let state = loop {
    match s.status().gpu {
      ghl::live::GpuState::Compiling => std::thread::sleep(Duration::from_millis(2)),
      other => break other,
    }
    assert!(t.elapsed() < Duration::from_secs(300), "the kernels never got ready");
  };
  if let ghl::live::GpuState::Failed(e) = &state {
    eprintln!("no GPU, skipping: {e}");
    return;
  }
  assert!(matches!(state, ghl::live::GpuState::Ready { .. }));
  // the session did not wait for the compiler
  let waited = t.elapsed().as_secs_f64();
  let frames = s.frame().seq - before;
  // (a session that waited would show none; the pace itself is the latency suite's to hold)
  assert!(frames as f64 >= 10.0 * waited - 2.0, "{frames} frames in the {waited:.2} s the kernels took");
  s.pause();
  s.settle();
  assert!(s.with(|u| u.has_gpu()));
  check(&settled(&s), &mut reference, "after the GPU came");
  for _ in 0..4 {
    s.step(4096);
    check(&settled(&s), &mut reference, "a stride with the GPU that came later");
  }
}

/// The recursion's memo is reclaimed in parts, between the strides of a session at full speed:
/// with a limit far below what the strides create, every frame is still the universe at its
/// generation, edits made between runs and a rewind land on the memo as it was renumbered, and
/// the universe handed back is the reference's.
#[test]
fn a_memo_reclaimed_in_parts_keeps_the_universe() {
  let mut in_parts = 0;
  for (rule, g) in rules() {
    let name = rule.name().to_string();
    let mut reference = Reference::new(&rule, &g);
    let view = View::cells(-20, -20, g.w as u32 + 40, g.h as u32 + 40);
    // an eighth of this is where a reclaim begins: a few thousand nodes
    let config = Config { detect_cycles: false, host_memory_limit: 16 << 20, ..Config::default() };
    let s = Session::new(universe(&rule, &g, config), SessionConfig { view, speed: Speed::Max, frame_interval: Duration::from_millis(2), ..Default::default() });
    let play = |s: &Session, reference: &mut Reference, what: &str, secs: f64| {
        s.play();
        let t = Instant::now();
        let mut seq = s.frame().seq;
        let mut frames = 0;
        while t.elapsed().as_secs_f64() < secs {
          if let Some(f) = s.frame_after(seq, Duration::from_millis(100)) {
            seq = f.seq;
            frames += 1;
            check(&f, reference, what);
          }
        }
        s.pause();
        frames
    };
    let frames = play(&s, &mut reference, &format!("{name}: a run at full speed"), 1.0);
    assert!(frames >= 5, "{name}: {frames} frames in a second");
    let f = settled(&s);
    check(&f, &mut reference, &format!("{name}: paused"));
    // an edit, and the run goes on from it
    let at = f.generation;
    let cells = vec![((5, 5), 1u8), ((6, 5), 1), ((7, 6), 1)];
    s.edit(cells.clone());
    reference.edit(at, &cells);
    check(&settled(&s), &mut reference, &format!("{name}: after an edit"));
    play(&s, &mut reference, &format!("{name}: a run after an edit"), 0.6);
    // back to the start, and the same run again
    s.rewind();
    reference.rewind(0);
    check(&settled(&s), &mut reference, &format!("{name}: rewound"));
    play(&s, &mut reference, &format!("{name}: a run after a rewind"), 0.6);
    let f = settled(&s);
    let u = s.close();
    assert_eq!(u.generation(), f.generation);
    assert_eq!(u.fingerprint(), reference.at(f.generation).fingerprint(), "{name}: the universe handed back");
    in_parts += u.stats().reclaims_in_parts;
  }
  // (where plain cells run a rule faster, the recursion has no memo to reclaim)
  assert!(in_parts > 0, "the memo was reclaimed in parts");
}
