//! A session driven as a front end drives one, timed: keypress steps, edits, playing for a
//! display of 500 and of 60 frames a second, pacing, pauses, a rewind and the run after it, moves
//! of the view, zoomed-out frames. One block per pattern and configuration, and with `--tsv FILE`
//! a line each for the logs.
//!
//!     cargo run --release -p ghl --example uibench -- <pattern|soup:SIDE[:RULE]> [...]
//!         [--rule NAME|FILE] [--config cpu|gpu] [--view N] [--seconds S] [--limit-mb N] [--tsv FILE]
//!
//! `soup:512` is a random soup of 512×512 cells under Life, `soup:512:Hutton32b` under that rule.
//! With `--config gpu` the session starts on the host and gets the GPU's kernels when they are
//! compiled, as a front end would start it ([`Session::attach_gpu`]); the time that takes is on
//! the first line.

#[path = "../tests/support/drive.rs"]
mod drive;

use std::{
  io::Write,
  path::Path,
  time::{Duration, Instant},
};

use ghl::{
  live::{GpuState, Session, SessionConfig, Speed, View},
  Config, Grid, Pattern, Rule, Universe,
};

fn soup(side: usize, states: u32, seed: u64) -> Grid {
  let mut g = Grid::new(side, side);
  let mut s = seed | 1;
  for c in g.cells.iter_mut() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    *c = if s % 100 < 35 { 1 + (s >> 32) as u8 % (states as u8 - 1) } else { 0 };
  }
  g
}

fn main() {
  let mut args: Vec<String> = std::env::args().skip(1).collect();
  let mut take = |name: &str| -> Option<String> {
    let i = args.iter().position(|a| a == name)?;
    let v = args.remove(i + 1);
    args.remove(i);
    Some(v)
  };
  let rule_arg = take("--rule");
  let config_arg = take("--config").unwrap_or_else(|| "cpu".into());
  let view_side: u32 = take("--view").map(|s| s.parse().unwrap()).unwrap_or(512);
  let seconds: f64 = take("--seconds").map(|s| s.parse().unwrap()).unwrap_or(2.0);
  let limit_mb: Option<u64> = take("--limit-mb").map(|s| s.parse().unwrap());
  let tsv = take("--tsv");
  let mut log = tsv.map(|p| {
    let new = !Path::new(&p).exists();
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
    if new {
      writeln!(f, "pattern\trule\tconfig\tcells\tkey_step_ms\tkey_step_p99_ms\tedit_ms\tedit_p99_ms\tfps_500\tgap_500_p99_ms\tgap_500_max_ms\trate_max\tengine_max\trate_60\tgap_60_p99_ms\trate_1000\tpause_ms\tpause_stride_ms\trewind_ms\trate_after_rewind\tpan_ms\tpan_p99_ms\tframe_cells_ms\tframe_zoom3_ms\tframe_zoom6_ms\traces_held\traces_from_gpu\traces_changed\traces_not_held\traces_chased\trace_hold_max_ms\traces_leapt").unwrap();
    }
    f
  });
  for arg in args.clone() {
    // the pattern and its rule
    let (pattern, rule, name) = if let Some(spec) = arg.strip_prefix("soup:") {
      let mut it = spec.split(':');
      let side: usize = it.next().unwrap().parse().expect("soup:SIDE");
      let rule = Rule::named(rule_arg.as_deref().or(it.next()).unwrap_or("B3/S23")).unwrap();
      (Pattern::Cells(soup(side, rule.states(), 0x5EED)), rule, arg.clone())
    } else {
      let loaded = Pattern::load(&arg).unwrap_or_else(|e| panic!("{arg}: {e}"));
      let rule_name = rule_arg.clone().unwrap_or_else(|| if loaded.rule.is_empty() { "Hutton32b".into() } else { loaded.rule.clone() });
      let rule = if Path::new(&rule_name).is_file() { Rule::load(&rule_name) } else { Rule::named(&rule_name) }.unwrap_or_else(|e| panic!("rule {rule_name}: {e}"));
      (loaded.pattern, rule, Path::new(&arg).file_name().unwrap().to_string_lossy().into_owned())
    };
    let mut u = Universe::new(rule.clone(), Config { host_memory_limit: limit_mb.map_or(Config::default().host_memory_limit, |m| m << 20), ..Config::default() }).unwrap();
    u.load(&pattern, (0, 0)).unwrap();
    let bbox = u.bounding_box().unwrap_or(ghl::Rect::new(0, 0, 1, 1));
    let population = u.population();
    let view = View::cells(bbox.x + (bbox.w as i64 - view_side as i64) / 2, bbox.y + (bbox.h as i64 - view_side as i64) / 2, view_side, view_side);
    let s = Session::new(u, SessionConfig { view, frame_interval: Duration::from_millis(2), ..Default::default() });
    s.settle();
    println!("{name}: rule {} ({} states), {} x {} cells, population {population}; view {view_side} x {view_side}; {config_arg}", rule.name(), rule.states(), bbox.w, bbox.h);
    if config_arg == "gpu" {
      // as a front end starts it: on the host at once, the GPU's kernels when they are compiled
      let t = Instant::now();
      s.attach_gpu(None);
      loop {
        match s.status().gpu {
          GpuState::Ready { seconds } => {
            println!("  GPU kernels ready after {:.2} s ({:.2} s on their thread)", t.elapsed().as_secs_f64(), seconds);
            break;
          }
          GpuState::Failed(e) => panic!("GPU: {e}"),
          _ => std::thread::sleep(Duration::from_millis(5)),
        }
      }
    }
    // a generation per keypress, and a cell per stroke
    let key = drive::key_steps(&s, 100);
    println!("  key step, to its frame       median / p99 / max  {} ms", key.ms());
    let edit = drive::edits(&s, 100);
    println!("  edit of a cell, to its frame median / p99 / max  {} ms", edit.ms());
    // a display of 500 frames a second, at full speed
    let fast = drive::play(&s, Speed::Max, Duration::from_millis(2), seconds);
    println!("  full speed, 500 Hz display   {:.0} frames/s, {:.3e} generations/s by {:?}; frame gaps {} ms; frames cut in {} ms", fast.fps(), fast.rate(), fast.engine, fast.gaps.ms(), fast.render.ms());
    let pan = drive::pans(&s, 60);
    println!("  view moved while playing     median / p99 / max  {} ms", pan.ms());
    let pause_max = drive::pause(&s);
    // paced: 60 generations a second on a display of 60, then 1000 a second
    let sixty = drive::play(&s, Speed::PerSecond(60.0), Duration::from_micros(16_667), seconds);
    println!("  60 generations/s, 60 Hz      {:.1} generations/s, {:.1} frames/s; frame gaps {} ms", sixty.rate(), sixty.fps(), sixty.gaps.ms());
    let thousand = drive::play(&s, Speed::PerSecond(1000.0), Duration::from_micros(16_667), seconds);
    println!("  1000 generations/s, 60 Hz    {:.1} generations/s, {:.1} frames/s; frame gaps {} ms", thousand.rate(), thousand.fps(), thousand.gaps.ms());
    drive::pause(&s);
    // strides of 2^30 generations: a pause must not wait for one
    s.set_frame_interval(Duration::from_millis(2));
    s.set_speed(Speed::Stride(30));
    s.play();
    std::thread::sleep(Duration::from_millis(300));
    let pause_stride = drive::pause(&s);
    println!("  pause                        {:.2} ms from full speed, {:.2} ms out of a stride of 2^30 generations", pause_max * 1e3, pause_stride * 1e3);
    // back to the start, and the same run again: what was learned is still there
    let rewind = drive::rewind(&s);
    let again = drive::play(&s, Speed::Max, Duration::from_millis(2), seconds);
    drive::pause(&s);
    println!("  rewind                       {:.2} ms; then {:.3e} generations/s by {:?} ({:.0} frames/s)", rewind * 1e3, again.rate(), again.engine, again.fps());
    // frames of other scales, from whatever holds the state now
    let mut cut = [0.0f64; 3];
    for (i, level) in [0u32, 3, 6].into_iter().enumerate() {
      let v = View { x: view.x >> level, y: view.y >> level, w: view_side, h: view_side, level };
      let mut times = Vec::new();
      for k in 0..20 {
        let before = s.frame();
        s.set_view(View { x: v.x + 1 + k % 2, ..v });
        let f = drive::frame_when(&s, before.seq, |f| f.view.level == level && f.view.x == v.x + 1 + k % 2);
        times.push(f.render.as_secs_f64());
      }
      cut[i] = drive::Dist::of(times).median;
    }
    println!("  a frame of {view_side} x {view_side} pixels    {:.3} ms of cells, {:.3} ms of blocks of 8 x 8, {:.3} ms of blocks of 64 x 64 (state held by {:?})", cut[0] * 1e3, cut[1] * 1e3, cut[2] * 1e3, s.status().holder);
    let races = s.status().races;
    println!("  engines raced again          {} times ({} in the background, {} from the GPU's grid, {} won by another engine, {} of them by a leap of the recursion); {} not held; a race held a stride up for {:.3} ms at most", races.held, races.chased, races.from_gpu, races.changed, races.leapt, races.not_held, races.longest_hold.as_secs_f64() * 1e3);
    let reclaims = s.with(|u| u.stats().reclaims);
    println!("  memo reclaimed               {reclaims} times");
    if let Some(f) = log.as_mut() {
      writeln!(
        f,
        "{name}\t{}\t{config_arg}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.1}\t{:.3}\t{:.3}\t{:.4e}\t{:?}\t{:.2}\t{:.3}\t{:.1}\t{:.3}\t{:.3}\t{:.3}\t{:.4e}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}",
        rule.name(),
        bbox.area(),
        key.median * 1e3,
        key.p99 * 1e3,
        edit.median * 1e3,
        edit.p99 * 1e3,
        fast.fps(),
        fast.gaps.p99 * 1e3,
        fast.gaps.max * 1e3,
        fast.rate(),
        fast.engine,
        sixty.rate(),
        sixty.gaps.p99 * 1e3,
        thousand.rate(),
        pause_max * 1e3,
        pause_stride * 1e3,
        rewind * 1e3,
        again.rate(),
        pan.median * 1e3,
        pan.p99 * 1e3,
        cut[0] * 1e3,
        cut[1] * 1e3,
        cut[2] * 1e3,
        races.held,
        races.from_gpu,
        races.changed,
        races.not_held,
        races.chased,
        races.longest_hold.as_secs_f64() * 1e3,
        races.leapt
      )
      .unwrap();
    }
    drop(s);
  }
}
