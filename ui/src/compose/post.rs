//! What happens to a frame after egui drew it (ui/spec.html, Light: how a frame is lit). egui and
//! the universe draw into a scene of half floats in linear light, paper white at the value the
//! levels give it; this module spreads the instruments' glow from it and writes it to the
//! swapchain in the swapchain's own encoding: scRGB on a display in HDR, held under the peak with
//! each colour's hue kept; sRGB clipped at paper white on one without.
//!
//! The glow comes from the chrome alone: what is brighter than the threshold inside the chrome's
//! rectangles (the strip, the panels) spreads over a chain of ever smaller copies, about 200
//! pixels wide, tinted with the glow's colour. The cells of the universe never glow.

use super::theme;

/// The format of the scene: half floats in linear light.
pub const SCENE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The steps of the glow's chain: half the size each, from half the window's.
const STEPS: u32 = 6;
/// The chrome's rectangles the glow takes its light from, at most.
const RECTS: usize = 16;

const POST_WGSL: &str = r#"
struct U {
  // the target's encoding: 0 linear (scRGB or an sRGB format), 1 sRGB written as it is
  encode: u32, count: u32, hdr: u32, pad0: u32,
  paper: f32, peak: f32, glow: f32, threshold: f32,
  tint: vec4f,
  size: vec4f,
  rects: array<vec4f, 16>,
}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var glow: texture_2d<f32>;

struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let x = f32((i << 1u) & 2u);
  let y = f32(i & 2u);
  var o: V;
  o.pos = vec4f(x * 2. - 1., 1. - y * 2., 0., 1.);
  o.uv = vec2f(x, y);
  return o;
}

fn in_chrome(px: vec2f) -> bool {
  for (var k = 0u; k < u.count; k++) {
    let r = u.rects[k];
    if (px.x >= r.x && px.y >= r.y && px.x < r.z && px.y < r.w) { return true; }
  }
  return false;
}

// the first step: what is brighter than the threshold in the chrome, at half the size
@fragment fn bright(v: V) -> @location(0) vec4f {
  let t = 1.0 / u.size.xy;
  var c = vec3f(0.);
  for (var k = 0; k < 4; k++) {
    let o = vec2f(f32(k & 1) - 0.5, f32(k >> 1) - 0.5) * t;
    let px = (v.uv + o) * u.size.xy;
    if (in_chrome(px)) {
      let s = textureSampleLevel(src, samp, v.uv + o, 0.0).rgb;
      c += max(s - vec3f(u.threshold * u.paper), vec3f(0.));
    }
  }
  return vec4f(c * 0.25, 1.);
}

// a step down: the average of sixteen texels about the point
@fragment fn down(v: V) -> @location(0) vec4f {
  let t = 1.0 / vec2f(textureDimensions(src));
  var c = vec3f(0.);
  for (var k = 0; k < 4; k++) {
    let o = vec2f(f32(k & 1) * 2. - 1., f32(k >> 1) * 2. - 1.) * t;
    c += textureSampleLevel(src, samp, v.uv + o, 0.0).rgb;
  }
  return vec4f(c * 0.25, 1.);
}

// a step up: the smaller step, spread by a tent, added to this one
@fragment fn up(v: V) -> @location(0) vec4f {
  let t = 1.0 / vec2f(textureDimensions(src));
  var c = vec3f(0.);
  let w = array<f32, 9>(1., 2., 1., 2., 4., 2., 1., 2., 1.);
  for (var k = 0; k < 9; k++) {
    let o = vec2f(f32(k % 3) - 1., f32(k / 3) - 1.) * t;
    c += textureSampleLevel(src, samp, v.uv + o, 0.0).rgb * w[k];
  }
  return vec4f(c / 16., 1.);
}

// the scene and its glow, in the target's encoding
@fragment fn finish(v: V) -> @location(0) vec4f {
  var c = textureLoad(src, vec2i(v.pos.xy), 0).rgb;
  if (u.glow > 0.0) {
    c += textureSampleLevel(glow, samp, v.uv, 0.0).rgb * u.tint.rgb * u.glow;
  }
  if (u.hdr == 1u) {
    // held under the peak, all three primaries by one factor
    let m = max(c.r, max(c.g, c.b));
    if (m > u.peak) { c *= u.peak / m; }
    if (u.encode == 2u) {
      // HDR10: BT.2020 primaries, the perceptual quantizer of SMPTE ST 2084 over 10,000 nits
      let r2020 = mat3x3f(vec3f(0.6274, 0.0691, 0.0164), vec3f(0.3293, 0.9195, 0.0880), vec3f(0.0433, 0.0114, 0.8956)) * c;
      let y = clamp(r2020 * 80.0 / 10000.0, vec3f(0.), vec3f(1.));
      let ym = pow(y, vec3f(0.1593017578125));
      return vec4f(pow((0.8359375 + 18.8515625 * ym) / (1.0 + 18.6875 * ym), vec3f(78.84375)), 1.);
    }
    return vec4f(c, 1.);
  }
  let x = clamp(c / u.paper, vec3f(0.), vec3f(1.));
  if (u.encode == 0u) { return vec4f(x, 1.); }
  let lo = x * 12.92;
  let hi = 1.055 * pow(x, vec3f(1. / 2.4)) - 0.055;
  return vec4f(select(hi, lo, x <= vec3f(0.0031308)), 1.);
}
"#;

/// A picture in scRGB as standard range: paper white is white, what is brighter clips, eight
/// bits of sRGB a channel, opaque (`own.shot`'s PNG; ui/spec.html, Light: without HDR nothing is
/// lost but the light).
pub fn standard_range(rgb: &[[f32; 3]], paper: f32) -> Vec<u8> {
  let enc = |v: f32| {
    let x = (v / paper.max(1e-6)).clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
  };
  rgb.iter().flat_map(|c| [enc(c[0]), enc(c[1]), enc(c[2]), 255]).collect()
}

/// What a frame's last pass is told.
#[derive(Clone, Debug, PartialEq)]
pub struct PostParams {
  /// the target takes light past paper white (HDR10, or scRGB): written held under the peak, in
  /// linear light or through HDR10's quantizer; else clipped at paper white and encoded as the
  /// target wants
  pub hdr: bool,
  /// paper white and the peak as the scene has them (scRGB values; with HDR output off the peak
  /// is paper white)
  pub paper: f32,
  pub peak: f32,
  /// the instruments' glow, 0 to 3.4
  pub glow: f32,
  /// the chrome's rectangles, in pixels: `[x0, y0, x1, y1]`
  pub chrome: Vec<[f32; 4]>,
  /// spread the glow anew this frame; else the last frame's is used (the chrome's numbers change
  /// every frame, and a glow a few frames old is not seen)
  pub refresh: bool,
}

/// The scene a frame is drawn into, the glow's chain, and the passes between them and the target.
pub struct Post {
  scene: wgpu::Texture,
  scene_view: wgpu::TextureView,
  chain: Vec<(wgpu::Texture, wgpu::TextureView)>,
  /// the bind groups of the passes, made with the textures: the first step, the steps down, the
  /// steps up, the last pass
  bright_group: Option<wgpu::BindGroup>,
  down_groups: Vec<wgpu::BindGroup>,
  up_groups: Vec<wgpu::BindGroup>,
  finish_group: Option<wgpu::BindGroup>,
  sampler: wgpu::Sampler,
  uniform: wgpu::Buffer,
  layout: wgpu::BindGroupLayout,
  module: wgpu::ShaderModule,
  pipeline_layout: wgpu::PipelineLayout,
  steps: Vec<(&'static str, wgpu::RenderPipeline)>,
  finishes: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
  size: [u32; 2],
}

fn texture(device: &wgpu::Device, label: &str, size: [u32; 2], usage: wgpu::TextureUsages) -> (wgpu::Texture, wgpu::TextureView) {
  let t = device.create_texture(&wgpu::TextureDescriptor {
    label: Some(label),
    size: wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 },
    mip_level_count: 1,
    sample_count: 1,
    dimension: wgpu::TextureDimension::D2,
    format: SCENE,
    usage,
    view_formats: &[],
  });
  let v = t.create_view(&Default::default());
  (t, v)
}

impl Post {
  pub fn new(device: &wgpu::Device, size: [u32; 2]) -> Post {
    let fs = wgpu::ShaderStages::FRAGMENT;
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("post"),
      entries: &[
        wgpu::BindGroupLayoutEntry {
          binding: 0,
          visibility: fs,
          ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 1,
          visibility: fs,
          ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
          count: None,
        },
        wgpu::BindGroupLayoutEntry { binding: 2, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
        wgpu::BindGroupLayoutEntry {
          binding: 3,
          visibility: fs,
          ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
          count: None,
        },
      ],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(POST_WGSL.into()) });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("post"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
      mag_filter: wgpu::FilterMode::Linear,
      min_filter: wgpu::FilterMode::Linear,
      address_mode_u: wgpu::AddressMode::ClampToEdge,
      address_mode_v: wgpu::AddressMode::ClampToEdge,
      ..Default::default()
    });
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("post"),
      size: 64 + 16 * RECTS as u64,
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let mut p = Post {
      scene: texture(device, "scene", [1, 1], wgpu::TextureUsages::RENDER_ATTACHMENT).0,
      scene_view: texture(device, "scene", [1, 1], wgpu::TextureUsages::RENDER_ATTACHMENT).1,
      chain: Vec::new(),
      bright_group: None,
      down_groups: Vec::new(),
      up_groups: Vec::new(),
      finish_group: None,
      sampler,
      uniform,
      layout,
      module,
      pipeline_layout,
      steps: Vec::new(),
      finishes: Vec::new(),
      size: [0, 0],
    };
    for e in ["bright", "down", "up"] {
      let blend = (e == "up").then_some(wgpu::BlendState {
        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        alpha: wgpu::BlendComponent::REPLACE,
      });
      let pl = p.pipeline(device, e, SCENE, blend);
      p.steps.push((e, pl));
    }
    p.resize(device, size);
    p
  }

  fn pipeline(&self, device: &wgpu::Device, entry: &str, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: Some(entry),
      layout: Some(&self.pipeline_layout),
      vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
      primitive: wgpu::PrimitiveState::default(),
      depth_stencil: None,
      multisample: Default::default(),
      fragment: Some(wgpu::FragmentState {
        module: &self.module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
      }),
      multiview_mask: None,
      cache: None,
    })
  }

  /// The scene and the chain at the window's new size.
  pub fn resize(&mut self, device: &wgpu::Device, size: [u32; 2]) {
    if size == self.size {
      return;
    }
    self.size = size;
    let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
    let (t, v) = texture(device, "scene", size, usage);
    self.scene = t;
    self.scene_view = v;
    self.chain = (1..=STEPS).map(|k| texture(device, "glow", [(size[0] >> k).max(1), (size[1] >> k).max(1)], usage)).collect();
    // the passes' bind groups, once a size: a frame makes none
    self.bright_group = Some(self.group(device, &self.scene_view, &self.scene_view));
    self.down_groups = (1..self.chain.len()).map(|k| self.group(device, &self.chain[k - 1].1, &self.chain[k - 1].1)).collect();
    self.up_groups = (0..self.chain.len() - 1).map(|k| self.group(device, &self.chain[k + 1].1, &self.chain[k + 1].1)).collect();
    self.finish_group = Some(self.group(device, &self.scene_view, &self.chain[0].1));
  }

  /// Where egui and the universe draw.
  pub fn scene_view(&self) -> &wgpu::TextureView {
    &self.scene_view
  }
  pub fn scene(&self) -> &wgpu::Texture {
    &self.scene
  }

  fn group(&self, device: &wgpu::Device, src: &wgpu::TextureView, glow: &wgpu::TextureView) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("post"),
      layout: &self.layout,
      entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(glow) },
      ],
    })
  }

  fn pass(enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, clear: bool, pipeline: &wgpu::RenderPipeline, group: &wgpu::BindGroup) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
      label: Some("post"),
      color_attachments: &[Some(wgpu::RenderPassColorAttachment {
        view: target,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load: if clear { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store },
      })],
      ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
  }

  /// The glow and the last pass, from the scene into `target` (of `format`); in a timing run,
  /// the last pass's time on the GPU into `timing`'s 6 and 7.
  pub fn run(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, format: wgpu::TextureFormat, p: &PostParams) {
    self.run_timed(device, queue, enc, target, format, p, None)
  }

  #[allow(clippy::too_many_arguments, reason = "the pass and what it is timed by")]
  pub fn run_timed(
    &mut self,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    enc: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    p: &PostParams,
    timing: Option<&wgpu::QuerySet>,
  ) {
    let tint = theme::color("--c-glow");
    let lin = |u: u8| {
      let c = u as f32 / 255.0;
      if c <= 0.04045 {
        c / 12.92
      } else {
        ((c + 0.055) / 1.055).powf(2.4)
      }
    };
    let threshold = theme::tokens().get("--c-glow-threshold").and_then(|t| t.trim().parse::<f32>().ok()).unwrap_or(0.83);
    // linear (an sRGB format encodes, scRGB keeps it), HDR10's perceptual quantizer, or sRGB by hand
    let encode = if format == wgpu::TextureFormat::Rgb10a2Unorm {
      2u32
    } else if format.is_srgb() || format == SCENE {
      0
    } else {
      1
    };
    let glowing = p.glow > 0.0 && !p.chrome.is_empty();
    let mut w: Vec<u32> = vec![encode, p.chrome.len().min(RECTS) as u32, p.hdr as u32, 0];
    // the steps of the chain together add up to about four times the light that passed the
    // threshold: a quarter of the strength each
    for f in [p.paper, p.peak, if glowing { p.glow * 0.25 } else { 0.0 }, threshold] {
      w.push(f.to_bits());
    }
    for f in [lin(tint.r()), lin(tint.g()), lin(tint.b()), 1.0, self.size[0] as f32, self.size[1] as f32, 0.0, 0.0] {
      w.push(f.to_bits());
    }
    for k in 0..RECTS {
      let r = p.chrome.get(k).copied().unwrap_or([0.0; 4]);
      w.extend(r.iter().map(|f| f.to_bits()));
    }
    let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    queue.write_buffer(&self.uniform, 0, &b);
    if let (true, true, Some(g)) = (glowing, p.refresh, &self.bright_group) {
      let (bright, down, up) = (&self.steps[0].1, &self.steps[1].1, &self.steps[2].1);
      Self::pass(enc, &self.chain[0].1, true, bright, g);
      for k in 1..self.chain.len() {
        Self::pass(enc, &self.chain[k].1, true, down, &self.down_groups[k - 1]);
      }
      for k in (0..self.chain.len() - 1).rev() {
        Self::pass(enc, &self.chain[k].1, false, up, &self.up_groups[k]);
      }
    }
    if !self.finishes.iter().any(|(f, _)| *f == format) {
      let pl = self.pipeline(device, "finish", format, None);
      self.finishes.push((format, pl));
    }
    let finish = &self.finishes.iter().find(|(f, _)| *f == format).expect("made above").1;
    if let Some(g) = &self.finish_group {
      let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("post"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
          view: target,
          depth_slice: None,
          resolve_target: None,
          ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        timestamp_writes: timing.map(|q| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(6), end_of_pass_write_index: Some(7) }),
        ..Default::default()
      });
      pass.set_pipeline(finish);
      pass.set_bind_group(0, g, &[]);
      pass.draw(0..3, 0..1);
    }
  }
}
