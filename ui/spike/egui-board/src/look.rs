//! The hologram's passes (ui/spec.html, The look; work `look-cost`), each switched on by itself
//! with `--look glow,plates,dust,sparks` (or `all`), and their time on the GPU read with timestamps.
//!
//! With any of them on, the board is drawn into a scene of half floats the size of the window, and
//! a last pass puts the scene on the surface; that pass is what any of them costs before its own.
//!
//! * `glow`: what is brighter than 83 % of paper white spreads about 200 pixels at 3.4 times, in
//!   #C6DBE0 (the reference's master composition): a bright pass at half size with the universe
//!   masked out (its cells do not bloom), five more halvings to a sixty-fourth (13 taps each), and
//!   back up with a 9-tap tent added at every level;
//! * `plates`: the soft copies of plates behind others, 3 to 4 pixels soft: a 9-tap Gaussian blur
//!   across and down the whole scene at full size, mixed in half outside the universe (the upper
//!   bound: every plate behind another);
//! * `dust`: 1,500 faint motes of 4 to 16 pixels drifting, added;
//! * `sparks`: the cells that changed since the last frame (the 512 × 512 frame against the one
//!   before, on the GPU), one in eight at most and 256 a frame at most, each a spark that drifts
//!   off its cell and fades in half a second, from a ring of 262,144 drawn every frame (64,000 of
//!   them alive at 500 frames a second).

use std::sync::{
  atomic::{AtomicBool, Ordering},
  Arc,
};

pub const SPARKS: u64 = 1 << 18;
pub const SPARK_BUDGET: u32 = 256;
pub const DUST: u32 = 1500;
const LEVELS: usize = 6;
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// timestamps a frame: board, sparks (spawn, draw), dust, glow, plates, composite
const QUERIES: u32 = 14;
const RING: usize = 4;

#[derive(Clone, Copy, Default, Debug)]
pub struct Flags {
  pub glow: bool,
  pub plates: bool,
  pub dust: bool,
  pub sparks: bool,
}

impl Flags {
  pub fn parse(s: &str) -> Flags {
    let has = |w: &str| s.split(',').any(|p| p == w || p == "all");
    Flags { glow: has("glow"), plates: has("plates"), dust: has("dust"), sparks: has("sparks") }
  }
  pub fn any(&self) -> bool {
    self.glow || self.plates || self.dust || self.sparks
  }
  pub fn name(&self) -> String {
    let v: Vec<&str> = [(self.glow, "glow"), (self.plates, "plates"), (self.dust, "dust"), (self.sparks, "sparks")].iter().filter(|p| p.0).map(|p| p.1).collect();
    if v.is_empty() { "none".into() } else { v.join("+") }
  }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct U {
  size: [f32; 2],
  time: f32,
  paper: f32,
  cells: [f32; 4],
  tint: [f32; 4],
  frame: u32,
  budget: u32,
  flags: u32,
  threshold: f32,
  strength: f32,
  pad: [f32; 3],
}

const WGSL: &str = r#"
struct U { size: vec2f, time: f32, paper: f32, cells: vec4f, tint: vec4f, frame: u32, budget: u32, flags: u32, threshold: f32, strength: f32, p0: f32, p1: f32, p2: f32 };
struct Spark { pos: vec2f, born: f32, seed: u32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var src2: texture_2d<f32>;
@group(0) @binding(4) var src3: texture_2d<f32>;

struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs_full(@builtin(vertex_index) i: u32) -> VO {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VO;
  o.pos = vec4f(uv.x * 2. - 1., 1. - uv.y * 2., 0., 1.);
  o.uv = uv;
  return o;
}
fn s(uv: vec2f) -> vec3f { return textureSampleLevel(src, smp, uv, 0.).rgb; }
// 13 taps (Jimenez 2014): a halving that does not shimmer
fn down13(uv: vec2f, t: vec2f) -> vec3f {
  let a = s(uv + t * vec2f(-2., -2.)); let b = s(uv + t * vec2f(0., -2.)); let c = s(uv + t * vec2f(2., -2.));
  let d = s(uv + t * vec2f(-1., -1.)); let e = s(uv + t * vec2f(1., -1.));
  let f = s(uv + t * vec2f(-2., 0.)); let g = s(uv); let h = s(uv + t * vec2f(2., 0.));
  let i = s(uv + t * vec2f(-1., 1.)); let j = s(uv + t * vec2f(1., 1.));
  let k = s(uv + t * vec2f(-2., 2.)); let l = s(uv + t * vec2f(0., 2.)); let m = s(uv + t * vec2f(2., 2.));
  return (d + e + i + j) * 0.125 + (a + b + f + g) * 0.03125 + (b + c + g + h) * 0.03125 + (f + g + k + l) * 0.03125 + (g + h + l + m) * 0.03125;
}
@fragment fn fs_bright(i: VO) -> @location(0) vec4f {
  let t = 1. / vec2f(textureDimensions(src));
  var c = down13(i.uv, t);
  let px = i.uv * u.size;
  if (px.x >= u.cells.x && px.y >= u.cells.y && px.x < u.cells.z && px.y < u.cells.w) { c = vec3f(0.); }
  let l = max(c.r, max(c.g, c.b));
  return vec4f(c * (max(l - u.threshold, 0.) / max(l, 1e-4)), 1.);
}
@fragment fn fs_down(i: VO) -> @location(0) vec4f { return vec4f(down13(i.uv, 1. / vec2f(textureDimensions(src))), 1.); }
@fragment fn fs_up(i: VO) -> @location(0) vec4f {
  let t = 1. / vec2f(textureDimensions(src));
  let c = s(uv_(i, t, -1., -1.)) + 2. * s(uv_(i, t, 0., -1.)) + s(uv_(i, t, 1., -1.))
        + 2. * s(uv_(i, t, -1., 0.)) + 4. * s(i.uv) + 2. * s(uv_(i, t, 1., 0.))
        + s(uv_(i, t, -1., 1.)) + 2. * s(uv_(i, t, 0., 1.)) + s(uv_(i, t, 1., 1.));
  return vec4f(c / 16., 1.);
}
fn uv_(i: VO, t: vec2f, x: f32, y: f32) -> vec2f { return i.uv + t * vec2f(x, y); }
const W9 = array<f32, 5>(0.2270, 0.1945, 0.1216, 0.0540, 0.0162);
fn blur(uv: vec2f, d: vec2f) -> vec3f {
  var c = s(uv) * W9[0];
  for (var k = 1; k < 5; k++) { c += (s(uv + d * f32(k)) + s(uv - d * f32(k))) * W9[k]; }
  return c;
}
@fragment fn fs_blur_h(i: VO) -> @location(0) vec4f { return vec4f(blur(i.uv, vec2f(1. / u.size.x, 0.)), 1.); }
@fragment fn fs_blur_v(i: VO) -> @location(0) vec4f { return vec4f(blur(i.uv, vec2f(0., 1. / u.size.y)), 1.); }
@fragment fn fs_composite(i: VO) -> @location(0) vec4f {
  var c = s(i.uv);
  let px = i.uv * u.size;
  let in_cells = px.x >= u.cells.x && px.y >= u.cells.y && px.x < u.cells.z && px.y < u.cells.w;
  if ((u.flags & 2u) != 0u && !in_cells) { c = mix(c, textureSampleLevel(src3, smp, i.uv, 0.).rgb, 0.5); }
  if ((u.flags & 1u) != 0u) { c += textureSampleLevel(src2, smp, i.uv, 0.).rgb * u.strength * u.tint.rgb; }
  return vec4f(c, 1.);
}

fn ndc(p: vec2f) -> vec4f { return vec4f(p.x / u.size.x * 2. - 1., 1. - p.y / u.size.y * 2., 0., 1.); }
fn hash(n: u32) -> u32 { var x = n * 747796405u + 2891336453u; x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (x >> 22u) ^ x; }
fn rnd(n: u32) -> f32 { return f32(hash(n)) / 4294967295.0; }
struct DO { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) a: f32 };
@vertex fn vs_dust(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> DO {
  let corner = vec2f(f32(v & 1u), f32((v >> 1u) & 1u)) * 2. - 1.;
  let base = vec2f(rnd(k * 5u), rnd(k * 5u + 1u)) * u.size;
  let vel = (vec2f(rnd(k * 5u + 2u), rnd(k * 5u + 3u)) - 0.5) * 16.;
  let p0 = base + vel * u.time;
  let p = p0 - floor(p0 / u.size) * u.size;
  let r = 2. + 6. * rnd(k * 5u + 4u);
  var o: DO;
  o.pos = ndc(p + corner * r);
  o.q = corner;
  o.a = 0.01 + 0.04 * rnd(k * 13u);
  return o;
}
@fragment fn fs_soft(i: DO) -> @location(0) vec4f {
  let d = 1. - dot(i.q, i.q);
  if (d <= 0.) { discard; }
  return vec4f(u.tint.rgb * u.paper * d * i.a, 0.);
}
@group(0) @binding(5) var<storage, read> sparks_r: array<Spark>;
@vertex fn vs_spark(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> DO {
  let sp = sparks_r[k];
  let age = u.time - sp.born;
  var o: DO;
  o.q = vec2f(0.);
  o.a = 0.;
  if (sp.born <= 0. || age < 0. || age > 0.5) { o.pos = vec4f(2., 2., 2., 1.); return o; }
  let corner = vec2f(f32(v & 1u), f32((v >> 1u) & 1u)) * 2. - 1.;
  let dir = (vec2f(rnd(sp.seed), rnd(sp.seed + 1u)) - 0.5) * 80.;
  o.pos = ndc(sp.pos + dir * age + corner * 1.2);
  o.q = corner;
  o.a = 0.5 * (1. - age / 0.5);
  return o;
}
"#;

const SPAWN: &str = r#"
struct U { size: vec2f, time: f32, paper: f32, cells: vec4f, tint: vec4f, frame: u32, budget: u32, flags: u32, threshold: f32, strength: f32, p0: f32, p1: f32, p2: f32 };
struct Spark { pos: vec2f, born: f32, seed: u32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var prev: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> sparks: array<Spark>;
@group(0) @binding(4) var<storage, read_write> head: array<atomic<u32>, 2>;
fn hash(n: u32) -> u32 { var x = n * 747796405u + 2891336453u; x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (x >> 22u) ^ x; }
@compute @workgroup_size(16, 16) fn spawn(@builtin(global_invocation_id) g: vec3u) {
  let n = textureDimensions(cur);
  if (g.x >= n.x || g.y >= n.y) { return; }
  let a = textureLoad(cur, vec2i(g.xy), 0);
  let b = textureLoad(prev, vec2i(g.xy), 0);
  if (all(a == b)) { return; }
  if (hash(g.x * 7919u + g.y * 104729u + u.frame * 31u) % 8u != 0u) { return; }
  if (atomicAdd(&head[1], 1u) >= u.budget) { return; }
  let i = atomicAdd(&head[0], 1u) % arrayLength(&sparks);
  let px = u.cells.xy + (vec2f(g.xy) + 0.5) * (u.cells.zw - u.cells.xy) / vec2f(n);
  sparks[i] = Spark(px, u.time, hash(i ^ (u.frame * 2654435761u)));
}
"#;

struct Level {
  view: wgpu::TextureView,
  size: [u32; 2],
}

pub struct Look {
  pub flags: Flags,
  pub scene_view: wgpu::TextureView,
  size: [u32; 2],
  ubuf: wgpu::Buffer,
  // glow
  levels: Vec<Level>,
  bright: wgpu::RenderPipeline,
  down: wgpu::RenderPipeline,
  up: wgpu::RenderPipeline,
  glow_groups: Vec<wgpu::BindGroup>,
  up_groups: Vec<wgpu::BindGroup>,
  // plates
  blur_h: wgpu::RenderPipeline,
  blur_v: wgpu::RenderPipeline,
  tmp_view: wgpu::TextureView,
  soft_view: wgpu::TextureView,
  blur_groups: [wgpu::BindGroup; 2],
  // composite
  composite: wgpu::RenderPipeline,
  comp_group: wgpu::BindGroup,
  // dust and sparks
  dust: wgpu::RenderPipeline,
  spark_draw: wgpu::RenderPipeline,
  draw_group: wgpu::BindGroup,
  spawn: wgpu::ComputePipeline,
  spawn_group: wgpu::BindGroup,
  head: wgpu::Buffer,
  prev: wgpu::Texture,
  // timestamps
  qs: Option<wgpu::QuerySet>,
  qbuf: Option<wgpu::Buffer>,
  /// a buffer, whether it has mapped, its state: 0 free, 1 written this frame, 2 being mapped
  ring: Vec<(wgpu::Buffer, Arc<AtomicBool>, u8)>,
  period: f64,
  pub times: Vec<[f64; 7]>,
  frame: u32,
  start: std::time::Instant,
}

fn tex(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
  device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[] })
}

impl Look {
  pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, out_format: wgpu::TextureFormat, size: [u32; 2], flags: Flags, cells: &wgpu::Texture) -> Look {
    let rt = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let scene = tex(device, size[0], size[1], out_format, rt);
    let scene_view = scene.create_view(&Default::default());
    let ubuf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("look"), size: std::mem::size_of::<U>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let smp = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, address_mode_u: wgpu::AddressMode::ClampToEdge, address_mode_v: wgpu::AddressMode::ClampToEdge, ..Default::default() });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("look"), source: wgpu::ShaderSource::Wgsl(WGSL.into()) });
    let tex_entry = |b: u32| wgpu::BindGroupLayoutEntry { binding: b, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
    let ub_entry = wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
    let full_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("look full"),
      entries: &[ub_entry, tex_entry(1), wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }, tex_entry(3), tex_entry(4)],
    });
    let full_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&full_bgl)], immediate_size: 0 });
    let add = wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add }, alpha: wgpu::BlendComponent::OVER };
    let full = |fs: &str, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>| {
      device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fs),
        layout: Some(&full_layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_full"), buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(fs), targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })], compilation_options: Default::default() }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
      })
    };
    let group = |a: &wgpu::TextureView, b: &wgpu::TextureView, c: &wgpu::TextureView| {
      device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &full_bgl,
        entries: &[
          wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
          wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(a) },
          wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&smp) },
          wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(b) },
          wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(c) },
        ],
      })
    };
    // glow: half size down to a sixty-fourth
    let mut levels = Vec::new();
    for i in 1..=LEVELS {
      let (w, h) = ((size[0] >> i).max(1), (size[1] >> i).max(1));
      levels.push(Level { view: tex(device, w, h, HDR, rt).create_view(&Default::default()), size: [w, h] });
    }
    let bright = full("fs_bright", HDR, None);
    let down = full("fs_down", HDR, None);
    let up = full("fs_up", HDR, Some(add));
    // glow_groups[0] reads the scene; [i] reads level i - 1
    let mut glow_groups = vec![group(&scene_view, &scene_view, &scene_view)];
    for i in 1..LEVELS {
      glow_groups.push(group(&levels[i - 1].view, &scene_view, &scene_view));
    }
    // up_groups[i] reads level i + 1, drawn into level i
    let up_groups: Vec<_> = (0..LEVELS - 1).map(|i| group(&levels[i + 1].view, &scene_view, &scene_view)).collect();
    // plates
    let tmp_view = tex(device, size[0], size[1], HDR, rt).create_view(&Default::default());
    let soft_view = tex(device, size[0], size[1], HDR, rt).create_view(&Default::default());
    let blur_h = full("fs_blur_h", HDR, None);
    let blur_v = full("fs_blur_v", HDR, None);
    let blur_groups = [group(&scene_view, &scene_view, &scene_view), group(&tmp_view, &scene_view, &scene_view)];
    let composite = full("fs_composite", out_format, None);
    let comp_group = group(&scene_view, &levels[0].view, &soft_view);
    // dust and sparks, added into the scene
    let sparks = device.create_buffer(&wgpu::BufferDescriptor { label: Some("sparks"), size: SPARKS * 16, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
    let head = device.create_buffer(&wgpu::BufferDescriptor { label: Some("spark head"), size: 8, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("look draw"),
      entries: &[ub_entry, wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None }],
    });
    let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&draw_bgl)], immediate_size: 0 });
    let instanced = |vs: &str| {
      device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(vs),
        layout: Some(&draw_layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_soft"), targets: &[Some(wgpu::ColorTargetState { format: out_format, blend: Some(add), write_mask: wgpu::ColorWrites::ALL })], compilation_options: Default::default() }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
      })
    };
    let dust = instanced("vs_dust");
    let spark_draw = instanced("vs_spark");
    let draw_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &draw_bgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 5, resource: sparks.as_entire_binding() }] });
    let prev = tex(device, cells.width(), cells.height(), cells.format(), wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
    let spawn_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("spawn"), source: wgpu::ShaderSource::Wgsl(SPAWN.into()) });
    let spawn = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("spawn"), layout: None, module: &spawn_mod, entry_point: Some("spawn"), compilation_options: Default::default(), cache: None });
    let cur_view = cells.create_view(&Default::default());
    let prev_view = prev.create_view(&Default::default());
    let spawn_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: None,
      layout: &spawn.get_bind_group_layout(0),
      entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&cur_view) },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&prev_view) },
        wgpu::BindGroupEntry { binding: 3, resource: sparks.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 4, resource: head.as_entire_binding() },
      ],
    });
    let ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let qs = ts.then(|| device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("look"), ty: wgpu::QueryType::Timestamp, count: QUERIES }));
    let qbuf = ts.then(|| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: QUERIES as u64 * 8, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }));
    let ring = if ts { (0..RING).map(|_| (device.create_buffer(&wgpu::BufferDescriptor { label: None, size: QUERIES as u64 * 8, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false }), Arc::new(AtomicBool::new(false)), 0u8)).collect() } else { Vec::new() };
    Look {
      flags, scene_view, size, ubuf, levels, bright, down, up, glow_groups, up_groups, blur_h, blur_v, tmp_view, soft_view, blur_groups, composite, comp_group,
      dust, spark_draw, draw_group, spawn, spawn_group, head, prev, qs, qbuf, ring, period: queue.get_timestamp_period() as f64, times: Vec::new(), frame: 0, start: std::time::Instant::now(),
    }
  }

  /// the timestamps of the board's own pass, where it is drawn (the scene or the surface)
  pub fn board_timestamps(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
    self.qs.as_ref().map(|qs| wgpu::RenderPassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1) })
  }

  fn ts(&self, i: u32) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
    self.qs.as_ref().map(|qs| wgpu::RenderPassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) })
  }

  fn ts_part(&self, begin: Option<u32>, end: Option<u32>) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
    self.qs.as_ref().map(|qs| wgpu::RenderPassTimestampWrites { query_set: qs, beginning_of_pass_write_index: begin, end_of_pass_write_index: end })
  }

  fn pass<'a>(enc: &'a mut wgpu::CommandEncoder, view: &wgpu::TextureView, load: wgpu::LoadOp<wgpu::Color>, ts: Option<wgpu::RenderPassTimestampWrites<'_>>) -> wgpu::RenderPass<'a> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
      label: None,
      color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })],
      depth_stencil_attachment: None,
      timestamp_writes: ts,
      occlusion_query_set: None,
      multiview_mask: None,
    })
  }

  /// after the board was drawn into the scene: the passes, then the scene onto `out`
  pub fn run(&mut self, enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, out: &wgpu::TextureView, cells_px: [f32; 4], cells: &wgpu::Texture, paper: f32) {
    self.frame += 1;
    let f = self.flags;
    let tint = [0.565, 0.701, 0.745, 1.0]; // #C6DBE0 in linear light
    let u = U {
      size: [self.size[0] as f32, self.size[1] as f32],
      time: 1.0 + self.start.elapsed().as_secs_f32(),
      paper,
      cells: cells_px,
      tint,
      frame: self.frame,
      budget: SPARK_BUDGET,
      flags: (f.glow as u32) | (f.plates as u32) << 1,
      threshold: 0.83 * paper,
      strength: 3.4,
      pad: [0.0; 3],
    };
    // SAFETY: U is plain old data of f32 and u32 fields, no padding the shader reads
    queue.write_buffer(&self.ubuf, 0, unsafe { std::slice::from_raw_parts(&u as *const U as *const u8, std::mem::size_of::<U>()) });
    if f.sparks {
      enc.clear_buffer(&self.head, 4, Some(4));
      {
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("spawn"), timestamp_writes: self.qs.as_ref().map(|qs| wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(2), end_of_pass_write_index: Some(3) }) });
        cp.set_pipeline(&self.spawn);
        cp.set_bind_group(0, &self.spawn_group, &[]);
        cp.dispatch_workgroups(cells.width().div_ceil(16), cells.height().div_ceil(16), 1);
      }
      enc.copy_texture_to_texture(cells.as_image_copy(), self.prev.as_image_copy(), wgpu::Extent3d { width: cells.width(), height: cells.height(), depth_or_array_layers: 1 });
      let ts = self.ts(4);
      let mut p = Self::pass(enc, &self.scene_view, wgpu::LoadOp::Load, ts);
      p.set_pipeline(&self.spark_draw);
      p.set_bind_group(0, &self.draw_group, &[]);
      p.draw(0..4, 0..SPARKS as u32);
    }
    if f.dust {
      let ts = self.ts(6);
      let mut p = Self::pass(enc, &self.scene_view, wgpu::LoadOp::Load, ts);
      p.set_pipeline(&self.dust);
      p.set_bind_group(0, &self.draw_group, &[]);
      p.draw(0..4, 0..DUST);
    }
    if f.glow {
      let clear = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
      {
        let ts = self.ts_part(Some(8), None);
        let mut p = Self::pass(enc, &self.levels[0].view, clear, ts);
        p.set_pipeline(&self.bright);
        p.set_bind_group(0, &self.glow_groups[0], &[]);
        p.draw(0..3, 0..1);
      }
      for i in 1..LEVELS {
        let mut p = Self::pass(enc, &self.levels[i].view, clear, None);
        p.set_pipeline(&self.down);
        p.set_bind_group(0, &self.glow_groups[i], &[]);
        p.draw(0..3, 0..1);
      }
      for i in (0..LEVELS - 1).rev() {
        let ts = if i == 0 { self.ts_part(None, Some(9)) } else { None };
        let mut p = Self::pass(enc, &self.levels[i].view, wgpu::LoadOp::Load, ts);
        p.set_pipeline(&self.up);
        p.set_bind_group(0, &self.up_groups[i], &[]);
        p.draw(0..3, 0..1);
      }
    }
    if f.plates {
      {
        let ts = self.ts_part(Some(10), None);
        let mut p = Self::pass(enc, &self.tmp_view, wgpu::LoadOp::Clear(wgpu::Color::BLACK), ts);
        p.set_pipeline(&self.blur_h);
        p.set_bind_group(0, &self.blur_groups[0], &[]);
        p.draw(0..3, 0..1);
      }
      let ts = self.ts_part(None, Some(11));
      let mut p = Self::pass(enc, &self.soft_view, wgpu::LoadOp::Clear(wgpu::Color::BLACK), ts);
      p.set_pipeline(&self.blur_v);
      p.set_bind_group(0, &self.blur_groups[1], &[]);
      p.draw(0..3, 0..1);
    }
    {
      let ts = self.ts(12);
      let mut p = Self::pass(enc, out, wgpu::LoadOp::Clear(wgpu::Color::BLACK), ts);
      p.set_pipeline(&self.composite);
      p.set_bind_group(0, &self.comp_group, &[]);
      p.draw(0..3, 0..1);
    }
    let _ = (&self.tmp_view, &self.soft_view, self.levels.iter().map(|l| l.size).count());
  }

  /// after the frame's passes are recorded: the timestamps resolved into a free buffer of the
  /// ring, and the buffers mapped since read out (nothing waits)
  pub fn collect(&mut self, enc: &mut wgpu::CommandEncoder) {
    let (Some(qs), Some(qbuf)) = (&self.qs, &self.qbuf) else { return };
    // read what has arrived
    for (buf, done, state) in self.ring.iter_mut() {
      if *state == 2 && done.load(Ordering::Acquire) {
        {
          let data = buf.slice(..).get_mapped_range().expect("mapped");
          let t: Vec<u64> = data.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
          let d = |a: usize, b: usize| if t[b] > t[a] && t[a] != 0 { (t[b] - t[a]) as f64 * self.period * 1e-6 } else { 0.0 };
          let f = self.flags;
          let board = d(0, 1);
          let sparks = if f.sparks { d(2, 3) + d(4, 5) } else { 0.0 };
          let dust = if f.dust { d(6, 7) } else { 0.0 };
          let glow = if f.glow { d(8, 9) } else { 0.0 };
          let plates = if f.plates { d(10, 11) } else { 0.0 };
          let comp = if f.any() { d(12, 13) } else { 0.0 };
          let last = if f.any() { 13 } else { 1 };
          self.times.push([board, sparks, dust, glow, plates, comp, d(0, last)]);
        }
        buf.unmap();
        *state = 0;
        done.store(false, Ordering::Release);
      }
    }
    let Some(i) = self.ring.iter().position(|r| r.2 == 0) else { return };
    let n = if self.flags.any() { QUERIES } else { 2 };
    enc.resolve_query_set(qs, 0..n, qbuf, 0);
    enc.copy_buffer_to_buffer(qbuf, 0, &self.ring[i].0, 0, n as u64 * 8);
    self.ring[i].2 = 1;
  }

  /// after the submit: map the buffer the frame's timestamps went to
  pub fn after_submit(&mut self) {
    for (buf, done, state) in self.ring.iter_mut() {
      if *state == 1 {
        *state = 2;
        let d = done.clone();
        buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
          if r.is_ok() {
            d.store(true, Ordering::Release);
          }
        });
      }
    }
  }
}
