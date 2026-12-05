//! The generations within one frame, averaged (ui/spec.html, work `eng-time-blend`).
//!
//!     cargo run --release -p spike-blend -- pictures   # the counter at strides 1 to 64, three ways
//!     cargo run --release -p spike-blend -- cost       # what averaging costs each engine
//!
//! `pictures`: the counter (Hutton32b, a tick of 272 generations), generation by generation on
//! the host, its box read every generation and counted per cell and state. A frame of a stride of
//! `k` generations is then drawn three ways: its last generation (what a frame shows now); the
//! mean of the colours of the states each cell had during the frame, in linear light; and the
//! same mean with each state's share lifted by a square root, so that a state held for one
//! generation of 64 weighs an eighth of the frame rather than a sixty-fourth. Writes
//! `research/logs/<date>/blend/` : a still of each (`blend-strides.png`, rows the strides, columns
//! the three ways) and `blend.html`, which plays them.
//!
//! `cost`: for each engine and stride, a frame as the session makes one (the stride in one step,
//! then the view read) against the same stride a generation at a time with the view read and
//! averaged after each; on the GPU also averaged on the device, a dispatch a generation reading
//! the engine's own grid (`Universe::gpu_view`). Appends to `research/logs/<date>/blend/cost.txt`.

use std::{
  fmt::Write as _,
  io::Write as _,
  path::PathBuf,
  time::{Duration, Instant},
};

use ghl::{Config, Engines, GpuContext, GpuView, Pattern, Rect, Regime, Rule, Universe};
use spike_common::{date, root};

fn lin(v: u8) -> f32 {
  let s = v as f32 / 255.0;
  if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

fn enc(v: f32) -> u8 {
  let v = v.clamp(0.0, 1.0);
  let s = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
  (s * 255.0 + 0.5) as u8
}

fn palette(rule: &Rule) -> Vec<[f32; 3]> {
  (0..256).map(|s| if s == 0 { [0.0; 3] } else { let c = rule.palette().get(s).copied().unwrap_or([255, 255, 255]); [lin(c[0]), lin(c[1]), lin(c[2])] }).collect()
}

fn out_dir() -> PathBuf {
  let d = root().join("research/logs").join(date()).join("blend");
  std::fs::create_dir_all(&d).unwrap();
  d
}

fn counter() -> (Rule, Pattern) {
  let path = root().join("research/patterns/presets/hutton32b_8bit_counter.rle");
  let loaded = Pattern::load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
  (Rule::named(if loaded.rule.is_empty() { "Hutton32b" } else { &loaded.rule }).unwrap(), loaded.pattern)
}

fn png(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
  let mut out = Vec::new();
  image::ImageEncoder::write_image(image::codecs::png::PngEncoder::new(&mut out), rgb, w, h, image::ExtendedColorType::Rgb8).unwrap();
  out
}

fn base64(b: &[u8]) -> String {
  const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  let mut s = String::with_capacity(b.len() * 4 / 3 + 4);
  for c in b.chunks(3) {
    let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
    for i in 0..4 {
      if i <= c.len() {
        s.push(T[(n >> (18 - 6 * i)) as usize & 63] as char);
      } else {
        s.push('=');
      }
    }
  }
  s
}

/// Nearest-neighbour enlargement of an RGB picture.
fn zoom(w: u32, h: u32, rgb: &[u8], z: u32) -> Vec<u8> {
  let mut o = vec![0u8; (w * h * z * z * 3) as usize];
  for y in 0..h * z {
    for x in 0..w * z {
      let s = (((y / z) * w + x / z) * 3) as usize;
      let d = ((y * w * z + x) * 3) as usize;
      o[d..d + 3].copy_from_slice(&rgb[s..s + 3]);
    }
  }
  o
}

const WAYS: [&str; 3] = ["last generation", "mean", "mean, shares lifted"];

fn pictures() {
  let (rule, pattern) = counter();
  let pal = palette(&rule);
  let strides = [1u64, 4, 16, 64];
  let frames = 24usize;
  let start = 2 * 272;
  let z = 3u32;
  let mut u = Universe::new(rule.clone(), Config::default()).unwrap();
  u.load(&pattern, (0, 0)).unwrap();
  let b = u.bounding_box().unwrap();
  let rect = Rect::new(b.x - 4, b.y - 4, b.w + 8, b.h + 8);
  let (w, h) = (rect.w as u32, rect.h as u32);
  let n = (w * h) as usize;
  let mut cells = vec![0u8; n];
  // per stride, per way, the frames as PNG
  let mut shots: Vec<[Vec<Vec<u8>>; 3]> = Vec::new();
  let mut stills: Vec<[Vec<u8>; 3]> = Vec::new();
  for &k in &strides {
    let mut u = Universe::new(rule.clone(), Config::default()).unwrap();
    u.load(&pattern, (0, 0)).unwrap();
    u.step(start);
    let mut ways: [Vec<Vec<u8>>; 3] = Default::default();
    let mut still: [Vec<u8>; 3] = Default::default();
    let mut counts = vec![0u16; n * 32];
    for f in 0..frames {
      counts.fill(0);
      for _ in 0..k {
        u.step(1);
        u.read_region(rect, &mut cells);
        for (i, &c) in cells.iter().enumerate() {
          counts[i * 32 + (c as usize & 31)] += 1;
        }
      }
      let mut pics = [vec![0u8; n * 3], vec![0u8; n * 3], vec![0u8; n * 3]];
      for i in 0..n {
        let last = pal[cells[i] as usize];
        let (mut mean, mut lift, mut wsum) = ([0f32; 3], [0f32; 3], 0f32);
        for s in 0..32 {
          let c = counts[i * 32 + s];
          if c == 0 {
            continue;
          }
          let r = (c as f32).sqrt();
          wsum += r;
          for j in 0..3 {
            mean[j] += pal[s][j] * c as f32 / k as f32;
            lift[j] += pal[s][j] * r;
          }
        }
        for j in 0..3 {
          pics[0][i * 3 + j] = enc(last[j]);
          pics[1][i * 3 + j] = enc(mean[j]);
          pics[2][i * 3 + j] = enc(lift[j] / wsum.max(1e-9));
        }
      }
      for wi in 0..3 {
        // the player enlarges them itself (pixelated): a twelfth of the bytes
        ways[wi].push(png(w, h, &pics[wi]));
        if f == frames / 2 {
          still[wi] = pics[wi].clone();
        }
      }
    }
    println!("stride {k}: {frames} frames from generation {start}");
    shots.push(ways);
    stills.push(still);
  }
  let d = out_dir();
  // the still: rows the strides, columns the three ways, 8 pixels apart
  let gap = 8u32;
  let (sw, sh) = (3 * w * z + 2 * gap, strides.len() as u32 * h * z + (strides.len() as u32 - 1) * gap);
  let mut sheet = vec![24u8; (sw * sh * 3) as usize];
  for (ri, st) in stills.iter().enumerate() {
    for (wi, pic) in st.iter().enumerate() {
      let big = zoom(w, h, pic, z);
      let (ox, oy) = (wi as u32 * (w * z + gap), ri as u32 * (h * z + gap));
      for y in 0..h * z {
        let s = (y * w * z * 3) as usize;
        let t = (((oy + y) * sw + ox) * 3) as usize;
        sheet[t..t + (w * z * 3) as usize].copy_from_slice(&big[s..s + (w * z * 3) as usize]);
      }
    }
  }
  std::fs::write(d.join("blend-strides.png"), png(sw, sh, &sheet)).unwrap();
  // the player
  let mut html = String::from("<!doctype html><meta charset=utf-8><title>The generations within one frame, averaged</title>\n<style>body{background:#081419;color:#c8d6dc;font:14px system-ui;margin:24px}h1{font-size:18px;font-weight:600}table{border-spacing:12px 6px}td{vertical-align:top}th{font-weight:500;text-align:left;color:#82bee9}img{image-rendering:pixelated;display:block}p{max-width:900px}</style>\n");
  let _ = write!(
    html,
    "<h1>The counter at strides of 1 to 64 generations a frame, drawn three ways</h1>\n<p>Hutton32b's 8-bit counter (a tick of 272 generations), from generation {start}, {frames} frames a stride, each cell {z} pixels. <b>Last generation</b>: what a frame shows now. <b>Mean</b>: the mean colour, in linear light, of the states each cell had during the frame. <b>Mean, shares lifted</b>: the same with each state's share of the frame lifted by a square root. Frames a second: <input id=fps type=range min=1 max=60 value=12> <span id=fpsv>12</span>. The program would show 500.</p>\n<table><tr><th>stride</th>"
  );
  for wname in WAYS {
    let _ = write!(html, "<th>{wname}</th>");
  }
  html += "</tr>\n";
  for (si, &k) in strides.iter().enumerate() {
    let _ = write!(html, "<tr><td>{k}</td>");
    for wi in 0..3 {
      let _ = write!(html, "<td><img id=i{si}_{wi} width={} height={}></td>", w * z, h * z);
    }
    html += "</tr>\n";
  }
  html += "</table>\n<script>\nconst F={";
  for (si, ways) in shots.iter().enumerate() {
    for (wi, fr) in ways.iter().enumerate() {
      let _ = write!(html, "'{si}_{wi}':[");
      for p in fr {
        let _ = write!(html, "'data:image/png;base64,{}',", base64(p));
      }
      html += "],";
    }
  }
  let _ = write!(
    html,
    "}};\nlet f=0,fps=12;const fe=document.getElementById('fps'),fv=document.getElementById('fpsv');fe.oninput=()=>{{fps=+fe.value;fv.textContent=fps}};\nfunction tick(){{for(const k in F){{document.getElementById('i'+k).src=F[k][f%F[k].length]}}f++;setTimeout(tick,1000/fps)}}tick();\n</script>\n"
  );
  std::fs::write(d.join("blend.html"), html).unwrap();
  println!("wrote {} and {}", d.join("blend-strides.png").display(), d.join("blend.html").display());
}

// ---------------------------------------------------------------------------------------------

const ACCUMULATE: &str = r#"
struct P { ox: i32, oy: i32, ww: u32, planes: u32, w: u32, h: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var<storage, read> pal: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> acc: array<vec4<f32>>;

fn dense(x: i32, y: i32) -> u32 {
  if (x < 0 || y < 0) { return 0u; }
  let grp = u32(x) / 32u + 1u;
  if (grp >= p.ww) { return 0u; }
  let base = ((u32(y) + 1u) * p.ww + grp) * p.planes;
  if (base + p.planes > arrayLength(&grid)) { return 0u; }
  let bit = u32(x) % 32u;
  var s = 0u;
  for (var k = 0u; k < p.planes; k++) { s |= ((grid[base + k] >> bit) & 1u) << k; }
  return s;
}

@compute @workgroup_size(16, 16) fn add(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.w || g.y >= p.h) { return; }
  let i = g.y * p.w + g.x;
  acc[i] += pal[dense(i32(g.x) + p.ox, i32(g.y) + p.oy)];
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
  ox: i32,
  oy: i32,
  ww: u32,
  planes: u32,
  w: u32,
  h: u32,
  pad: [u32; 2],
}

struct Dev {
  device: wgpu::Device,
  queue: wgpu::Queue,
  info: wgpu::AdapterInfo,
}

fn shared_device() -> Dev {
  let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
  desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
  desc.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
  let instance = wgpu::Instance::new(desc);
  let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("an adapter");
  let info = adapter.get_info();
  let features = adapter.features() & wgpu::Features::PIPELINE_CACHE;
  let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("shared"), required_features: features, required_limits: adapter.limits(), ..Default::default() })).expect("a device");
  Dev { device, queue, info }
}

fn med(v: &mut [f64]) -> f64 {
  v.sort_by(|a, b| a.partial_cmp(b).unwrap());
  v[v.len() / 2]
}

fn cost() {
  let (rule, pattern) = counter();
  let lotr = {
    let path = root().join("research/patterns/misc/extra/lotr1.ANSI-1M.rle");
    let l = Pattern::load(&path).unwrap();
    (Rule::named(if l.rule.is_empty() { "Hutton32b" } else { &l.rule }).unwrap(), l.pattern)
  };
  let dev = shared_device();
  let mut text = format!("{} spike-blend cost: ms a frame, the stride in one step and the view read (as the session does) against a generation at a time with the view read and averaged after each\n", date());
  let strides = [1u64, 2, 4, 8, 16, 32, 64];
  type Make<'a> = Box<dyn Fn() -> Universe + 'a>;
  let cases: Vec<(&str, (u32, u32), Make)> = vec![
    ("counter, host engines (Config::default)", (512, 512), Box::new(|| Universe::new(rule.clone(), Config::default()).unwrap())),
    ("counter, the recursion alone (Config::cpu)", (512, 512), Box::new(|| Universe::new(rule.clone(), Config::cpu()).unwrap())),
    (
      "counter, the GPU's dense grid (shared device)",
      (512, 512),
      Box::new(|| Universe::with_gpu(rule.clone(), Config { engines: Engines::Gpu, calibrate: false, regime: Some(Regime::PlainCells), detect_cycles: false, ..Config::default() }, GpuContext::from_device(dev.device.clone(), dev.queue.clone(), dev.info.clone())).unwrap()),
    ),
    ("lotr1.ANSI-1M.rle, host engines (plain cells)", (2560, 1440), Box::new(|| Universe::new(lotr.0.clone(), Config::default()).unwrap())),
  ];
  for (name, (w, h), make) in &cases {
    let pat = if name.starts_with("lotr") { &lotr.1 } else { &pattern };
    let r = if name.starts_with("lotr") { &lotr.0 } else { &rule };
    let pal = palette(r);
    let pal4: Vec<[f32; 4]> = pal.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect();
    let mut u = make();
    u.load(pat, (0, 0)).unwrap();
    u.step(2 * 272);
    let b = u.bounding_box().unwrap();
    let rect = Rect::new(b.x + (b.w as i64 - *w as i64) / 2, b.y + (b.h as i64 - *h as i64) / 2, *w as u64, *h as u64);
    let n = (*w * *h) as usize;
    let mut cells = vec![0u8; n];
    let mut acc = vec![[0f32; 3]; n];
    let gpu = u.has_gpu();
    let _ = writeln!(text, "{name}, view {w}x{h}:");
    for &k in &strides {
      let reps = if name.starts_with("lotr") { 4 } else if k <= 16 { 20 } else { 8 };
      let (mut base, mut blend, mut device) = (Vec::new(), Vec::new(), Vec::new());
      for _ in 0..reps {
        let t = Instant::now();
        u.step(k);
        u.read_region(rect, &mut cells);
        base.push(t.elapsed().as_secs_f64() * 1e3);
      }
      let holder_base = u.holder().name();
      for _ in 0..reps {
        let t = Instant::now();
        for a in acc.iter_mut() {
          *a = [0.0; 3];
        }
        for _ in 0..k {
          u.step(1);
          u.read_region(rect, &mut cells);
          for (a, &c) in acc.iter_mut().zip(cells.iter()) {
            let p = &pal[c as usize];
            a[0] += p[0];
            a[1] += p[1];
            a[2] += p[2];
          }
        }
        blend.push(t.elapsed().as_secs_f64() * 1e3);
      }
      let holder_blend = u.holder().name();
      if gpu {
        for _ in 0..reps {
          let t = Instant::now();
          gpu_average(&dev, &mut u, rect, k, &pal4);
          device.push(t.elapsed().as_secs_f64() * 1e3);
        }
      }
      let (mb, ml) = (med(&mut base), med(&mut blend));
      let mut line = format!(
        "  stride {k:>2}: as now {mb:.3} ms ({holder_base}); averaged on the host {ml:.3} ms ({holder_blend}), {:.1} times",
        ml / mb
      );
      if gpu {
        let md = med(&mut device);
        let _ = write!(line, "; averaged on the device {md:.3} ms, {:.1} times", md / mb);
      }
      println!("{name} {line}");
      text += &line;
      text.push('\n');
    }
  }
  let p = out_dir().join("cost.txt");
  std::fs::OpenOptions::new().create(true).append(true).open(&p).unwrap().write_all(text.as_bytes()).unwrap();
  println!("logs: {}", p.display());
}

/// `k` generations a step at a time, each followed by a dispatch that adds every cell's colour of
/// the view to a buffer on the device, read from the engine's grid; waits for the last.
fn gpu_average(dev: &Dev, u: &mut Universe, rect: Rect, k: u64, pal: &[[f32; 4]]) {
  use wgpu::util::DeviceExt;
  let d = &dev.device;
  let (w, h) = (rect.w as u32, rect.h as u32);
  let acc = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (w * h * 16) as u64, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
  let pbuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(pal), usage: wgpu::BufferUsages::STORAGE });
  let ubuf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 32, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
  let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(ACCUMULATE.into()) });
  let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("add"), compilation_options: Default::default(), cache: None });
  for _ in 0..k {
    u.step(1);
    let Some(GpuView::Cells { buffer, ww, planes, x0, y0, .. }) = u.gpu_view() else { continue };
    dev.queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(&Params { ox: (rect.x - x0) as i32, oy: (rect.y - y0) as i32, ww, planes, w, h, pad: [0; 2] }));
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
      label: None,
      layout: &pipe.get_bind_group_layout(0),
      entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: buffer.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: pbuf.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 3, resource: acc.as_entire_binding() },
      ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
      let mut cp = enc.begin_compute_pass(&Default::default());
      cp.set_pipeline(&pipe);
      cp.set_bind_group(0, &bg, &[]);
      cp.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }
    dev.queue.submit([enc.finish()]);
  }
  let _ = d.poll(wgpu::PollType::wait_indefinitely());
  let _ = Duration::ZERO;
}

fn main() {
  match std::env::args().nth(1).as_deref() {
    Some("pictures") => pictures(),
    Some("cost") => cost(),
    _ => eprintln!("spike-blend pictures | cost"),
  }
}
