//! Frames of a display's size, timed: a session at full speed with a view of 512×512 and of
//! 2560×1440 cells, its frames made on the front end's device (`SessionConfig::frame_device`)
//! or cut cell by cell on the session's thread as before. A window thread takes every new frame
//! as a front end does: it draws it with the frame shader (here a dispatch of `frame_wgsl` into a
//! buffer of the view's size) on the device's queue, and lets the frame before go; a frame of
//! cells it sends to the device a byte a cell, as the UI's spike does. Frames drawn a second are
//! those the window took, frames made those the session published.
//!
//!     cargo run --release -p ghl --example framebench -- [--seconds S] [--log FILE]
//!
//! The universes are those of the UI's `spike-view session`: the counter, the metapixel galaxy,
//! the ROM, a Life soup of 2560×1440 cells, `squares.rle` with the GPU, and the soup with the GPU
//! (on the same device as the frames).

use std::{
  io::Write,
  path::PathBuf,
  sync::Arc,
  time::{Duration, Instant},
};

use ghl::{
  live::{Frame, Pixels, Session, SessionConfig, Speed, View},
  Config, GpuContext, Grid, Pattern, Rule, Universe,
};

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

fn file(rel: &str) -> (String, Pattern, Rule) {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../research/patterns").join(rel);
  let loaded = Pattern::load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
  let rule = Rule::named(if loaded.rule.is_empty() { "Hutton32b" } else { &loaded.rule }).unwrap();
  (path.file_name().unwrap().to_string_lossy().into_owned(), loaded.pattern, rule)
}

fn shared() -> GpuContext {
  let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
  desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
  let instance = wgpu::Instance::new(desc);
  let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("an adapter");
  let info = adapter.get_info();
  let required_features = adapter.features() & wgpu::Features::PIPELINE_CACHE;
  let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("the window's"), required_features, required_limits: adapter.limits(), ..Default::default() })).expect("a device");
  GpuContext::from_device(device, queue, info)
}

const DRAW: &str = r#"
struct D { w: u32, h: u32, p2: u32, p3: u32 }
@group(1) @binding(0) var<uniform> d: D;
@group(1) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= d.w || gid.y >= d.h) { return; }
  out[gid.y * d.w + gid.x] = ghl_state(i32(gid.x), i32(gid.y));
}
"#;

fn dist(mut v: Vec<f64>) -> (f64, f64, f64) {
  if v.is_empty() {
    return (0.0, 0.0, 0.0);
  }
  v.sort_by(|a, b| a.partial_cmp(b).unwrap());
  let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
  (at(0.5), at(0.99), *v.last().unwrap())
}

struct Run {
  fps: f64,
  /// frames the session made a second, the window taking them or not
  published: f64,
  gens: f64,
  holder: String,
  render: (f64, f64, f64),
  bytes: (f64, f64, f64),
  tiles: f64,
  on_device: f64,
}

#[allow(clippy::too_many_arguments)]
fn run(ctx: &GpuContext, draw: &wgpu::ComputePipeline, pattern: &Pattern, rule: &Rule, gpu: bool, w: u32, h: u32, device_frames: bool, seconds: f64) -> Run {
  let mut u = if gpu { Universe::with_gpu(rule.clone(), Config::default(), ctx.clone()).unwrap() } else { Universe::new(rule.clone(), Config::cpu()).unwrap() };
  u.load(pattern, (0, 0)).unwrap();
  let b = u.bounding_box().unwrap();
  let view = View::cells(b.x + (b.w as i64 - w as i64) / 2, b.y + (b.h as i64 - h as i64) / 2, w, h);
  let s = Session::new(u, SessionConfig { view, speed: Speed::Max, frame_interval: Duration::from_millis(2), frame_device: device_frames.then(|| ctx.clone()), ..Default::default() });
  s.settle();
  // the window: a buffer of the view's states, drawn into from every new frame
  let out = ctx.storage("window", w as u64 * h as u64 * 4);
  let dims = ctx.uniform("window", &[w, h, 0, 0]);
  let g1 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &draw.get_bind_group_layout(1), entries: &[wgpu::BindGroupEntry { binding: 0, resource: dims.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() }] });
  let layout0 = draw.get_bind_group_layout(0);
  let show = |f: &Frame| {
    if let Some(g) = f.gpu.as_ref() {
      let g0 = g.bind_group(&ctx.device, &layout0);
      let mut enc = ctx.device.create_command_encoder(&Default::default());
      {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(draw);
        pass.set_bind_group(0, &g0, &[]);
        pass.set_bind_group(1, &g1, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
      }
      ctx.queue.submit(Some(enc.finish()));
    } else if let Pixels::Cells(c) = &f.pixels {
      // what a window did before (the UI's spike): the states as they are, a byte a cell, sent to
      // the device (there into an R8Uint texture, here into the window's buffer)
      if c.len() == (w * h) as usize && c.len() % 4 == 0 {
        ctx.queue.write_buffer(&out, 0, c);
        ctx.queue.submit(None);
      }
    }
  };
  s.play();
  let mut seq = s.frame().seq;
  let mut held: Option<Arc<Frame>> = None;
  let warm = Instant::now();
  while warm.elapsed() < Duration::from_secs(1) {
    if let Some(f) = s.frame_after(seq, Duration::from_millis(100)) {
      seq = f.seq;
      show(&f);
      held = Some(f);
    }
  }
  let (mut renders, mut bytes, mut tiles, mut on_device) = (Vec::new(), Vec::new(), 0u64, 0u64);
  let mut holders: std::collections::BTreeMap<String, u32> = Default::default();
  let (mut first, mut last) = (None, None);
  let (mut first_seq, mut last_seq) = (None, 0u64);
  let mut frames = 0u64;
  let t0 = Instant::now();
  while t0.elapsed().as_secs_f64() < seconds {
    let Some(f) = s.frame_after(seq, Duration::from_millis(100)) else { continue };
    seq = f.seq;
    frames += 1;
    renders.push(f.render.as_secs_f64() * 1e3);
    if let Some(g) = f.gpu.as_ref() {
      bytes.push(g.bytes_sent as f64);
      tiles += g.tiles_sent as u64;
      on_device += 1;
    }
    *holders.entry(format!("{:?}", f.holder)).or_default() += 1;
    first.get_or_insert((f.at, f.generation));
    last = Some((f.at, f.generation));
    first_seq.get_or_insert(f.seq);
    last_seq = f.seq;
    // drawn, then the frame before is let go of
    show(&f);
    held = Some(f);
  }
  drop(held);
  s.pause();
  let elapsed = t0.elapsed().as_secs_f64();
  let gens = match (first, last) {
    (Some((t1, g1)), Some((t2, g2))) if t2 > t1 => (g2 - g1) as f64 / (t2 - t1).as_secs_f64(),
    _ => 0.0,
  };
  let holder = holders.iter().max_by_key(|e| e.1).map(|e| e.0.clone()).unwrap_or_default();
  let published = match (first, last) {
    (Some((t1, _)), Some((t2, _))) if t2 > t1 => (last_seq - first_seq.unwrap_or(last_seq)) as f64 / (t2 - t1).as_secs_f64(),
    _ => 0.0,
  };
  Run { fps: frames as f64 / elapsed, published, gens, holder, render: dist(renders), bytes: dist(bytes), tiles: tiles as f64 / frames.max(1) as f64, on_device: on_device as f64 / frames.max(1) as f64 }
}

fn main() {
  let mut args: Vec<String> = std::env::args().skip(1).collect();
  let mut take = |name: &str| -> Option<String> {
    let i = args.iter().position(|a| a == name)?;
    let v = args.remove(i + 1);
    args.remove(i);
    Some(v)
  };
  let seconds: f64 = take("--seconds").map(|s| s.parse().unwrap()).unwrap_or(3.0);
  let log = take("--log");
  // `--only NAME`: the universes whose name holds NAME; `--views 512,2560c`: which runs (c: cut)
  let only = take("--only");
  let views: Vec<(u32, u32, bool)> = take("--views").map_or_else(
    || vec![(512, 512, true), (2560, 1440, true), (2560, 1440, false)],
    |v| v.split(',').map(|x| {
      let cut = x.ends_with('c');
      let side: u32 = x.trim_end_matches('c').parse().unwrap();
      if side == 2560 { (2560, 1440, !cut) } else { (side, side, !cut) }
    }).collect(),
  );
  let ctx = shared();
  let src = format!("{}\n{DRAW}", ghl::frame_wgsl(0));
  let draw = ctx.pipeline("window draw", &src, "main", false).unwrap();
  let life = Rule::named("B3/S23").unwrap();
  let soup_pattern = Pattern::Cells(soup(2560, 1440, 2, 0x5EED));
  let mut cases: Vec<(String, Pattern, Rule, bool)> = Vec::new();
  for rel in ["presets/hutton32b_8bit_counter.rle", "life/metapixel-galaxy.mc", "misc/extra/lotr1.ANSI-1M.rle"] {
    let (name, p, r) = file(rel);
    cases.push((name, p, r, false));
  }
  cases.push(("soup 2560x1440".into(), soup_pattern.clone(), life.clone(), false));
  let (name, p, r) = file("misc/squares.rle");
  cases.push((name, p, r, true));
  cases.push(("soup 2560x1440".into(), soup_pattern, life, true));
  let mut text = format!("framebench: {} s a run, Speed::Max, frames every 2 ms at most, a window thread drawing every new frame; {}\n", seconds, ctx.describe());
  text += "universe | GPU | view | frames | frames/s drawn | made | generations/s | holder | session thread a frame, ms: median / p99 / max | bytes sent a frame: median / p99 / max | tiles sent a frame\n";
  print!("{text}");
  let mut rows = String::new();
  for (name, pattern, rule, gpu) in &cases {
    if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
      continue;
    }
    for &(w, h, device) in &views {
      let r = run(&ctx, &draw, pattern, rule, *gpu, w, h, device, seconds);
      let line = format!("{name} | {} | {w}x{h} | {} | {:.0} | {:.0} | {:.3e} | {} | {:.3} / {:.3} / {:.3} | {:.0} / {:.0} / {:.0} | {:.1}\n", if *gpu { "yes" } else { "no" }, if device { format!("device ({:.0} %)", r.on_device * 100.0) } else { "cut".into() }, r.fps, r.published, r.gens, r.holder, r.render.0, r.render.1, r.render.2, r.bytes.0, r.bytes.1, r.bytes.2, r.tiles);
      print!("{line}");
      text += &line;
      rows += &format!("{name}\t{gpu}\t{w}x{h}\t{}\t{:.1}\t{:.1}\t{:.4e}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.0}\t{:.0}\t{:.0}\t{:.2}\t{:.3}\n", if device { "device" } else { "cut" }, r.fps, r.published, r.gens, r.holder, r.render.0, r.render.1, r.render.2, r.bytes.0, r.bytes.1, r.bytes.2, r.tiles, r.on_device);
    }
  }
  if let Some(p) = log {
    let tsv = PathBuf::from(&p).with_extension("tsv");
    let new = !tsv.exists();
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&tsv).unwrap();
    if new {
      writeln!(f, "universe\tgpu\tview\tframes\tframes_s\tmade_s\tgens_s\tholder\trender_median_ms\trender_p99_ms\trender_max_ms\tbytes_median\tbytes_p99\tbytes_max\ttiles_sent\ton_device").unwrap();
    }
    f.write_all(rows.as_bytes()).unwrap();
    std::fs::OpenOptions::new().create(true).append(true).open(PathBuf::from(&p).with_extension("txt")).unwrap().write_all(text.as_bytes()).unwrap();
    println!("logs: {}", tsv.display());
  }
}
