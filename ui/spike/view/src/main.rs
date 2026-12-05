//! A view of the display's own size (ui/spec.html, work `eng-view-full`): what a frame of
//! 1920×1080 and of 2560×1440 cells costs from each holder of the state, against the 512×512 the
//! session was measured with, and whether a GPU that holds the state is better drawn from its own
//! buffers on a shared device (`Universe::gpu_view`) than read back and uploaded.
//!
//!     cargo run --release -p spike-view -- session [--seconds S]   # about 3 minutes
//!     cargo run --release -p spike-view -- gpu                     # about 1 minute
//!
//! `session`: a session per pattern and view size at full speed, as the program will run one;
//! from each frame its cut on the session's thread (`Frame::render`), its holder, the frames and
//! generations a second, and on this thread what the window then does with it: the states as one
//! byte a cell into a texture (`Queue::write_texture`), and on every tenth frame the same as
//! colours (four bytes a cell), the way the spike's windows do it.
//!
//! `gpu`: universes held by the GPU (its dense grid, its memo's ID grid) on a device this program
//! made and shares; a view of 2560×1440 cells read back (`Universe::read_region`), and drawn by a
//! fragment shader straight from the buffers `gpu_view` names, timed on the GPU with timestamps.
//! The shader's states are read back once and compared with the read-back, cell by cell.
//!
//! Both append to `research/logs/<date>/spike/view.txt` and `view.tsv`.

use std::{
  collections::BTreeMap,
  fmt::Write as _,
  io::Write as _,
  path::Path,
  time::{Duration, Instant},
};

use ghl::{
  live::{GpuState, Pixels, Session, SessionConfig, Speed, View},
  Config, Engines, GpuContext, GpuView, Grid, Pattern, Rect, Regime, Rule, Universe,
};
use spike_common::{date, root};

const SIZES: [(u32, u32); 3] = [(512, 512), (1920, 1080), (2560, 1440)];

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

struct Case {
  name: String,
  rule: Rule,
  pattern: Pattern,
}

fn file(rel: &str) -> Case {
  let path = root().join("research/patterns").join(rel);
  let loaded = Pattern::load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
  let rule_name = if loaded.rule.is_empty() { "Hutton32b".to_string() } else { loaded.rule.clone() };
  let rule = Rule::named(&rule_name).unwrap_or_else(|e| panic!("rule {rule_name}: {e}"));
  Case { name: Path::new(rel).file_name().unwrap().to_string_lossy().into_owned(), rule, pattern: loaded.pattern }
}

fn soup_case(w: usize, h: usize, rule: &str) -> Case {
  let rule = Rule::named(rule).unwrap();
  Case { name: format!("soup {w}x{h} {}", rule.name()), pattern: Pattern::Cells(soup(w, h, rule.states(), 0x5EED)), rule }
}

fn ms(t: Instant) -> f64 {
  t.elapsed().as_secs_f64() * 1e3
}

fn q(v: &[f64], p: f64) -> f64 {
  if v.is_empty() {
    return f64::NAN;
  }
  let mut s = v.to_vec();
  s.sort_by(|a, b| a.partial_cmp(b).unwrap());
  s[((s.len() - 1) as f64 * p).round() as usize]
}

fn palette(rule: &Rule) -> Vec<[u8; 4]> {
  (0..256).map(|s| if s == 0 { [0, 0, 0, 255] } else { let c = rule.palette().get(s).copied().unwrap_or([255, 255, 255]); [c[0], c[1], c[2], 255] }).collect()
}

fn log_paths() -> (std::path::PathBuf, std::path::PathBuf) {
  let dir = root().join("research/logs").join(date()).join("spike");
  std::fs::create_dir_all(&dir).unwrap();
  (dir.join("view.txt"), dir.join("view.tsv"))
}

fn append(text: &str, rows: &[String], header: &str) {
  let (txt, tsv) = log_paths();
  let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&txt).unwrap();
  f.write_all(text.as_bytes()).unwrap();
  let new = !tsv.exists();
  let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&tsv).unwrap();
  if new {
    writeln!(f, "{header}").unwrap();
  }
  for r in rows {
    writeln!(f, "{r}").unwrap();
  }
  println!("logs: {} and {}", txt.display(), tsv.display());
}

const HEADER: &str = "mode\tcase\tconfig\tview\tholder\tframes_s\tgens_s\tcut_median_ms\tcut_p99_ms\tcut_max_ms\tupload_median_ms\tupload_p99_ms\tcolours_median_ms\tdraw_gpu_median_ms\tdraw_gpu_p99_ms\tmismatches\tblocks_changed";

// ---------------------------------------------------------------------------------------------
// session: frames as the program will take them

fn session_mode(seconds: f64) {
  let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
  let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("an adapter");
  let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("a device");
  let mut text = format!("{} spike-view session, {} s a run, Speed::Max, frames every 2 ms at most; window side on {}\n", date(), seconds, adapter.get_info().name);
  let mut rows = Vec::new();
  let cases: Vec<(Case, bool)> = vec![
    (file("presets/hutton32b_8bit_counter.rle"), false),
    (file("life/metapixel-galaxy.mc"), false),
    (file("misc/extra/lotr1.ANSI-1M.rle"), false),
    (soup_case(2560, 1440, "B3/S23"), false),
    (file("misc/squares.rle"), true),
    (soup_case(2560, 1440, "B3/S23"), true),
  ];
  for (case, gpu) in &cases {
    for &(w, h) in &SIZES {
      let line = run_session(case, *gpu, w, h, seconds, &device, &queue, &mut rows);
      print!("{line}");
      text += &line;
    }
  }
  append(&text, &rows, HEADER);
}

#[allow(clippy::too_many_arguments)]
fn run_session(case: &Case, gpu: bool, w: u32, h: u32, seconds: f64, device: &wgpu::Device, queue: &wgpu::Queue, rows: &mut Vec<String>) -> String {
  let mut u = Universe::new(case.rule.clone(), Config::default()).unwrap();
  u.load(&case.pattern, (0, 0)).unwrap();
  let b = u.bounding_box().unwrap();
  let view = View::cells(b.x + (b.w as i64 - w as i64) / 2, b.y + (b.h as i64 - h as i64) / 2, w, h);
  let s = Session::new(u, SessionConfig { view, speed: Speed::Max, frame_interval: Duration::from_millis(2), ..Default::default() });
  s.settle();
  if gpu {
    s.attach_gpu(None);
    let t = Instant::now();
    loop {
      match s.status().gpu {
        GpuState::Ready { .. } => break,
        GpuState::Failed(e) => panic!("GPU: {e}"),
        _ if t.elapsed() > Duration::from_secs(180) => panic!("GPU kernels not ready after 3 minutes"),
        _ => std::thread::sleep(Duration::from_millis(5)),
      }
    }
  }
  s.play();
  let mut seq = s.frame().seq;
  let warm = Instant::now();
  while warm.elapsed() < Duration::from_secs(1) {
    if let Some(f) = s.frame_after(seq, Duration::from_millis(100)) {
      seq = f.seq;
    }
  }
  let tex = device.create_texture(&wgpu::TextureDescriptor {
    label: Some("states"),
    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    mip_level_count: 1,
    sample_count: 1,
    dimension: wgpu::TextureDimension::D2,
    format: wgpu::TextureFormat::R8Uint,
    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    view_formats: &[],
  });
  let pal = palette(&case.rule);
  let mut rgba = vec![0u8; (w * h * 4) as usize];
  let (mut cuts, mut uploads, mut colours, mut changed) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
  let mut prev: Vec<u8> = Vec::new();
  let mut holders: BTreeMap<&'static str, u32> = BTreeMap::new();
  let (mut first, mut last) = (None, None);
  let mut frames = 0u64;
  let t0 = Instant::now();
  while t0.elapsed().as_secs_f64() < seconds {
    let Some(f) = s.frame_after(seq, Duration::from_millis(100)) else { continue };
    seq = f.seq;
    frames += 1;
    cuts.push(f.render.as_secs_f64() * 1e3);
    *holders.entry(f.holder.name()).or_default() += 1;
    if first.is_none() {
      first = Some((f.at, f.generation));
    }
    last = Some((f.at, f.generation));
    if let Pixels::Cells(c) = &f.pixels {
      if c.len() == (w * h) as usize {
        let t = Instant::now();
        queue.write_texture(
          wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
          c,
          wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w), rows_per_image: Some(h) },
          wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([]);
        uploads.push(ms(t));
        let _ = device.poll(wgpu::PollType::Poll);
        // the blocks of 64 x 64 cells that differ from the last frame: what an upload of changed
        // tiles would carry
        if prev.len() == c.len() {
          let (bw, bh) = (w.div_ceil(64) as usize, h.div_ceil(64) as usize);
          let mut diff = vec![false; bw * bh];
          for y in 0..h as usize {
            let row = &c[y * w as usize..(y + 1) * w as usize];
            let old = &prev[y * w as usize..(y + 1) * w as usize];
            for bx in 0..bw {
              let (a, z) = (bx * 64, ((bx + 1) * 64).min(w as usize));
              if !diff[(y / 64) * bw + bx] && row[a..z] != old[a..z] {
                diff[(y / 64) * bw + bx] = true;
              }
            }
          }
          changed.push(diff.iter().filter(|&&d| d).count() as f64 / diff.len() as f64);
        }
        prev.clear();
        prev.extend_from_slice(c);
        if frames % 10 == 0 {
          let t = Instant::now();
          for (i, &st) in c.iter().enumerate() {
            rgba[4 * i..4 * i + 4].copy_from_slice(&pal[st as usize]);
          }
          colours.push(ms(t));
        }
      }
    }
  }
  s.pause();
  let wall = t0.elapsed().as_secs_f64();
  drop(s.close());
  let gens = match (first, last) {
    (Some((a, ga)), Some((b, gb))) if b > a => (gb - ga) as f64 / (b - a).as_secs_f64(),
    _ => 0.0,
  };
  let holder = holders.iter().map(|(k, v)| format!("{k} {:.0} %", 100.0 * *v as f64 / frames.max(1) as f64)).collect::<Vec<_>>().join(", ");
  let config = if gpu { "with GPU" } else { "host" };
  rows.push(format!(
    "session\t{}\t{config}\t{w}x{h}\t{holder}\t{:.1}\t{:.3e}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t\t\t\t{:.3}",
    case.name,
    frames as f64 / wall,
    gens,
    q(&cuts, 0.5),
    q(&cuts, 0.99),
    q(&cuts, 1.0),
    q(&uploads, 0.5),
    q(&uploads, 0.99),
    q(&colours, 0.5),
    q(&changed, 0.5)
  ));
  format!(
    "{} ({config}), view {w}x{h}: {:.1} frames a second, {:.3e} generations a second; held by {holder}; cut ms median {:.3}, p99 {:.3}, worst {:.3}; into a texture as bytes ms median {:.3}, p99 {:.3}; as colours ms median {:.3}; blocks of 64 x 64 changed from the last frame, median {:.0} %\n",
    case.name,
    frames as f64 / wall,
    gens,
    q(&cuts, 0.5),
    q(&cuts, 0.99),
    q(&cuts, 1.0),
    q(&uploads, 0.5),
    q(&uploads, 0.99),
    q(&colours, 0.5),
    100.0 * q(&changed, 0.5)
  )
}

// ---------------------------------------------------------------------------------------------
// gpu: drawn from the engine's own buffers

const SHADER: &str = r#"
struct P { ox: i32, oy: i32, a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, a6: u32, a7: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var<storage, read> nodes: array<u32>;
@group(0) @binding(3) var<storage, read> store: array<u32>;
@group(0) @binding(4) var<storage, read> pal: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> nodes1: array<u32>;
@group(0) @binding(6) var<storage, read> nodes2: array<u32>;
@group(0) @binding(7) var<storage, read> nodes3: array<u32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

// a dense grid: a0 = groups a row (ww), a1 = planes; rows and groups have a ring of zeros, the
// first interior cell at the grid's (x0, y0)
fn dense(x: i32, y: i32) -> u32 {
  if (x < 0 || y < 0) { return 0u; }
  let grp = u32(x) / 32u + 1u;
  if (grp >= p.a0) { return 0u; }
  let base = ((u32(y) + 1u) * p.a0 + grp) * p.a1;
  if (base + p.a1 > arrayLength(&grid)) { return 0u; }
  let bit = u32(x) % 32u;
  var s = 0u;
  for (var k = 0u; k < p.a1; k++) { s |= ((grid[base + k] >> bit) & 1u) << k; }
  return s;
}

// a child of a node: the node table in up to four shards of 2^a6 entries (a7 of them), a slot's
// shard its top bits
fn child(id: u32, quad: u32) -> u32 {
  if (p.a7 <= 1u) { return nodes[id * 8u + quad]; }
  let i = (id & ((1u << p.a6) - 1u)) * 8u + quad;
  switch (id >> p.a6) {
    case 0u: { return nodes[i]; }
    case 1u: { return nodes1[i]; }
    case 2u: { return nodes2[i]; }
    default: { return nodes3[i]; }
  }
}

// the memo's ID grid: a0 = nx, a1 = ny, a2 = lt (log2 of a grid tile's side), a3 = base tile's
// log2 side, a4 = words a base tile, a5 = words a plane; a node is eight words, its children
// first; a base tile's planes at its slot times a4 in the store
fn ids(x: i32, y: i32) -> u32 {
  if (x < 0 || y < 0) { return 0u; }
  let ux = u32(x);
  let uy = u32(y);
  let tx = ux >> p.a2;
  let ty = uy >> p.a2;
  if (tx >= p.a0 || ty >= p.a1) { return 0u; }
  var id = grid[ty * p.a0 + tx];
  var level = p.a2;
  loop {
    if (level <= p.a3 || id == 0xFFFFFFFFu) { break; }
    let half = level - 1u;
    let quad = ((uy >> half) & 1u) * 2u + ((ux >> half) & 1u);
    id = child(id, quad);
    level = half;
  }
  if (id == 0xFFFFFFFFu) { return 0u; }
  let side = 1u << p.a3;
  let bit = (uy & (side - 1u)) * side + (ux & (side - 1u));
  let planes = p.a4 / p.a5;
  var s = 0u;
  for (var k = 0u; k < planes; k++) { s |= ((store[id * p.a4 + k * p.a5 + bit / 32u] >> (bit % 32u)) & 1u) << k; }
  return s;
}

fn state_dense(pos: vec4<f32>) -> u32 { return dense(i32(pos.x) + p.ox, i32(pos.y) + p.oy); }
fn state_ids(pos: vec4<f32>) -> u32 { return ids(i32(pos.x) + p.ox, i32(pos.y) + p.oy); }

@fragment fn fs_dense_state(@builtin(position) pos: vec4<f32>) -> @location(0) u32 { return state_dense(pos); }
@fragment fn fs_dense_colour(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> { return pal[state_dense(pos)]; }
@fragment fn fs_ids_state(@builtin(position) pos: vec4<f32>) -> @location(0) u32 { return state_ids(pos); }
@fragment fn fs_ids_colour(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> { return pal[state_ids(pos)]; }
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
  ox: i32,
  oy: i32,
  a: [u32; 10],
}

fn gpu_mode() {
  let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
  desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
  desc.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
  let instance = wgpu::Instance::new(desc);
  let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("an adapter");
  let info = adapter.get_info();
  let features = adapter.features() & (wgpu::Features::PIPELINE_CACHE | wgpu::Features::TIMESTAMP_QUERY);
  assert!(features.contains(wgpu::Features::TIMESTAMP_QUERY), "the adapter has no timestamp queries");
  let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("shared"), required_features: features, required_limits: adapter.limits(), ..Default::default() })).expect("a device");
  let period = queue.get_timestamp_period() as f64;
  let mut text = format!("{} spike-view gpu, a view of 2560x1440 cells on one device shared with the engines: {} ({:?})\n", date(), info.name, info.backend);
  let mut rows = Vec::new();
  let cases: Vec<(Case, Regime, u64)> = vec![
    (soup_case(2560, 1440, "B3/S23"), Regime::PlainCells, 64),
    (soup_case(2560, 1440, "Hutton32b"), Regime::PlainCells, 64),
    (file("presets/hutton32b_8bit_counter.rle"), Regime::Memo, 1024),
    (file("misc/extra/lotr1.ANSI-1M.rle"), Regime::Memo, 64),
    (file("life/metapixel-galaxy.mc"), Regime::Memo, 1024),
  ];
  for (case, regime, steps) in &cases {
    let line = gpu_case(case, *regime, *steps, &device, &queue, &info, period, &mut rows);
    print!("{line}");
    text += &line;
  }
  append(&text, &rows, HEADER);
}

#[allow(clippy::too_many_arguments)]
fn gpu_case(case: &Case, regime: Regime, steps: u64, device: &wgpu::Device, queue: &wgpu::Queue, info: &wgpu::AdapterInfo, period: f64, rows: &mut Vec<String>) -> String {
  let (w, h) = (2560u32, 1440u32);
  let ctx = GpuContext::from_device(device.clone(), queue.clone(), info.clone());
  let config = Config { engines: Engines::Gpu, calibrate: false, regime: Some(regime), detect_cycles: false, ..Config::default() };
  let mut u = match Universe::with_gpu(case.rule.clone(), config, ctx) {
    Ok(u) => u,
    Err(e) => return format!("{}: no universe on the GPU: {e}\n", case.name),
  };
  u.load(&case.pattern, (0, 0)).unwrap();
  let t = Instant::now();
  u.step(steps);
  let stepped = ms(t);
  let holder = u.holder();
  let b = u.bounding_box().unwrap_or(Rect::new(0, 0, 1, 1));
  let rect = Rect::new(b.x + (b.w as i64 - w as i64) / 2, b.y + (b.h as i64 - h as i64) / 2, w as u64, h as u64);
  let Some(view) = u.gpu_view() else {
    return format!("{} ({}): held by {}, no GPU view\n", case.name, regime.name(), holder.name());
  };
  // the host's way: read back, as a session cuts a frame
  let mut cells = vec![0u8; (w * h) as usize];
  let mut reads = Vec::new();
  for _ in 0..10 {
    let t = Instant::now();
    u.read_region(rect, &mut cells);
    reads.push(ms(t));
  }
  // the shared device's way
  let empty = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
  let (kind, params, grid, shards, store) = match &view {
    GpuView::Cells { buffer, ww, planes, x0, y0, .. } => ("dense", Params { ox: (rect.x - x0) as i32, oy: (rect.y - y0) as i32, a: [*ww, *planes, 0, 0, 0, 0, 0, 0, 0, 0] }, buffer.clone(), vec![empty.clone()], empty.clone()),
    GpuView::Ids { ids, nx, ny, lt, x0, y0, nodes, shard_log2, tile_store, base_tile, tile_words, .. } => {
      if nodes.len() > 4 {
        return format!("{}: the node table is in {} shards; this shader reads four at most\n", case.name, nodes.len());
      }
      let wpp = ((1u32 << (2 * base_tile)) / 32).max(1);
      ("ids", Params { ox: (rect.x - x0) as i32, oy: (rect.y - y0) as i32, a: [*nx, *ny, *lt, *base_tile, *tile_words, wpp, *shard_log2, nodes.len() as u32, 0, 0] }, ids.clone(), nodes.clone(), tile_store.clone())
    }
  };
  let shard = |i: usize| shards.get(i).unwrap_or(&empty).clone();
  let (nodes, nodes1, nodes2, nodes3) = (shard(0), shard(1), shard(2), shard(3));
  let detail = match &view {
    GpuView::Cells { ww, h: gh, planes, .. } => format!("dense grid of {} x {} groups of {planes} planes", ww, gh),
    GpuView::Ids { nx, ny, lt, base_tile, nodes, .. } => format!("ID grid of {nx} x {ny} tiles of {} cells, base tiles of {}, the node table in {} shard(s)", 1u64 << lt, 1u32 << base_tile, nodes.len()),
  };
  let pal: Vec<[f32; 4]> = palette(&case.rule).iter().map(|c| {
    let lin = |v: u8| { let s = v as f32 / 255.0; if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) } };
    [lin(c[0]), lin(c[1]), lin(c[2]), 1.0]
  }).collect();
  use wgpu::util::DeviceExt;
  let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(&params), usage: wgpu::BufferUsages::UNIFORM });
  let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&pal), usage: wgpu::BufferUsages::STORAGE });
  let entry = |b: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry { binding: b, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
  let ro = wgpu::BufferBindingType::Storage { read_only: true };
  let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, ro), entry(3, ro), entry(4, ro), entry(5, ro), entry(6, ro), entry(7, ro)] });
  let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
    label: None,
    layout: &bgl,
    entries: &[
      wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
      wgpu::BindGroupEntry { binding: 1, resource: grid.as_entire_binding() },
      wgpu::BindGroupEntry { binding: 2, resource: nodes.as_entire_binding() },
      wgpu::BindGroupEntry { binding: 3, resource: store.as_entire_binding() },
      wgpu::BindGroupEntry { binding: 4, resource: pbuf.as_entire_binding() },
      wgpu::BindGroupEntry { binding: 5, resource: nodes1.as_entire_binding() },
      wgpu::BindGroupEntry { binding: 6, resource: nodes2.as_entire_binding() },
      wgpu::BindGroupEntry { binding: 7, resource: nodes3.as_entire_binding() },
    ],
  });
  let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
  let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
  let pipeline = |fs: &str, format: wgpu::TextureFormat| {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: None,
      layout: Some(&layout),
      vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
      fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(fs), targets: &[Some(format.into())], compilation_options: Default::default() }),
      primitive: Default::default(),
      depth_stencil: None,
      multisample: Default::default(),
      multiview_mask: None,
      cache: None,
    })
  };
  let target = |format: wgpu::TextureFormat| {
    device.create_texture(&wgpu::TextureDescriptor {
      label: None,
      size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
      mip_level_count: 1,
      sample_count: 1,
      dimension: wgpu::TextureDimension::D2,
      format,
      usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
      view_formats: &[],
    })
  };
  let pass = |enc: &mut wgpu::CommandEncoder, pipe: &wgpu::RenderPipeline, view: &wgpu::TextureView, ts: Option<(&wgpu::QuerySet, u32)>| {
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
      label: None,
      color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
      depth_stencil_attachment: None,
      timestamp_writes: ts.map(|(qs, i)| wgpu::RenderPassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) }),
      occlusion_query_set: None,
      multiview_mask: None,
    });
    rp.set_pipeline(pipe);
    rp.set_bind_group(0, &bg, &[]);
    rp.draw(0..3, 0..1);
  };
  // the states, read back once and compared with the host's read
  let st_tex = target(wgpu::TextureFormat::R32Uint);
  let st_view = st_tex.create_view(&Default::default());
  let st_pipe = pipeline(&format!("fs_{kind}_state"), wgpu::TextureFormat::R32Uint);
  let rb = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (w * h * 4) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
  let mut enc = device.create_command_encoder(&Default::default());
  pass(&mut enc, &st_pipe, &st_view, None);
  enc.copy_texture_to_buffer(
    wgpu::TexelCopyTextureInfo { texture: &st_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
    wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) } },
    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
  );
  queue.submit([enc.finish()]);
  rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
  let _ = device.poll(wgpu::PollType::wait_indefinitely());
  let (mismatches, first_bad) = {
    let data = rb.slice(..).get_mapped_range().expect("the states map");
    let got: &[u32] = bytemuck::cast_slice(&data);
    let mut n = 0u64;
    let mut first = None;
    for (i, (&g, &c)) in got.iter().zip(cells.iter()).enumerate() {
      if g != c as u32 {
        n += 1;
        first.get_or_insert((i as u32 % w, i as u32 / w, g, c));
      }
    }
    (n, first)
  };
  rb.unmap();
  // the colours, timed on the GPU: a hundred frames' passes
  let col_tex = target(wgpu::TextureFormat::Rgba16Float);
  let col_view = col_tex.create_view(&Default::default());
  let col_pipe = pipeline(&format!("fs_{kind}_colour"), wgpu::TextureFormat::Rgba16Float);
  let n = 100u32;
  let qs = device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 * n });
  let qbuf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16 * n as u64, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
  let qrb = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16 * n as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
  let mut enc = device.create_command_encoder(&Default::default());
  for i in 0..n {
    pass(&mut enc, &col_pipe, &col_view, Some((&qs, 2 * i)));
  }
  enc.resolve_query_set(&qs, 0..2 * n, &qbuf, 0);
  enc.copy_buffer_to_buffer(&qbuf, 0, &qrb, 0, 16 * n as u64);
  queue.submit([enc.finish()]);
  qrb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
  let _ = device.poll(wgpu::PollType::wait_indefinitely());
  let draws: Vec<f64> = {
    let data = qrb.slice(..).get_mapped_range().expect("the timestamps map");
    let t: &[u64] = bytemuck::cast_slice(&data);
    (0..n as usize).map(|i| t[2 * i + 1].saturating_sub(t[2 * i]) as f64 * period * 1e-6).collect()
  };
  qrb.unmap();
  let live = cells.iter().filter(|&&c| c != 0).count();
  rows.push(format!(
    "gpu\t{}\t{}\t{w}x{h}\t{}\t\t\t{:.3}\t{:.3}\t{:.3}\t\t\t\t{:.4}\t{:.4}\t{mismatches}",
    case.name,
    regime.name(),
    holder.name(),
    q(&reads, 0.5),
    q(&reads, 0.99),
    q(&reads, 1.0),
    q(&draws, 0.5),
    q(&draws, 0.99)
  ));
  let mut s = format!(
    "{} ({}, {steps} generations in {stepped:.0} ms): held by {}, {detail}; {live} live cells in view. Read back: ms median {:.3}, worst {:.3}. Drawn from the GPU's buffers: GPU ms median {:.4}, p99 {:.4}; cells that differ from the read-back: {mismatches}",
    case.name,
    regime.name(),
    holder.name(),
    q(&reads, 0.5),
    q(&reads, 1.0),
    q(&draws, 0.5),
    q(&draws, 0.99)
  );
  if let Some((x, y, g, c)) = first_bad {
    let _ = write!(s, " (first at {x}, {y}: shader {g}, read-back {c})");
  }
  s.push('\n');
  s
}

fn main() {
  let args: Vec<String> = std::env::args().skip(1).collect();
  let seconds = args.iter().position(|a| a == "--seconds").map(|i| args[i + 1].parse().expect("--seconds S")).unwrap_or(3.0);
  match args.first().map(String::as_str) {
    Some("session") => session_mode(seconds),
    Some("gpu") => gpu_mode(),
    _ => eprintln!("spike-view session [--seconds S] | gpu"),
  }
}
