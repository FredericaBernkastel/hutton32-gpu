//! The program's own drawing, in egui's pass and in egui's order: the universe's cells under
//! everything, and the slots' numbers where the chrome left them (ui/spec.html, How it is built
//! and held: the toolkit). Both are paint callbacks; what they draw is in [`Resources`], which
//! the frame's thread (or a test) fills with [`Resources::upload`] before each render.
//!
//! The cells come from the session's frame as it is: on the device, one shader reads every holder
//! ([`ghl::frame_wgsl`]); cut on the host, its states (or, zoomed out, its counts) are sent in a
//! buffer. Either way a pixel of the viewport takes its cell's state through the rule's palette.

use std::{collections::HashMap, sync::Arc};

use egui::PaintCallbackInfo;
use egui::Rect;
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use ghl::live::{Frame, Pixels};

use super::chrome::{Face, SlotPlace};
use crate::app::{
  scene::{Dynamic, Slot},
  view::Placed,
};

/// How the target wants its colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
  /// linear light, the target encodes (an `*Srgb` format) or keeps it (scRGB, `Rgba16Float`)
  Linear,
  /// sRGB-encoded values written as they are (a plain `Unorm` target)
  Gamma,
}

impl Encoding {
  pub fn of(format: wgpu::TextureFormat) -> Encoding {
    if format.is_srgb() || matches!(format, wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float) {
      Encoding::Linear
    } else {
      Encoding::Gamma
    }
  }
}

/// What one frame draws: the session's frame and how it lies on the viewport, the palette, the
/// slots' texts.
#[derive(Clone)]
pub struct Live {
  pub frame: Arc<Frame>,
  pub placed: Placed,
  /// the rule's colours, sRGB
  pub palette: Arc<Vec<[u8; 4]>>,
  pub dynamic: Dynamic,
}

const CELLS_WGSL: &str = r#"
struct P {
  mode: u32, w: u32, h: u32, encode: u32,
  px0: f32, py0: f32, cell: f32, paper: f32,
  level: u32, pad0: u32, pad1: u32, pad2: u32,
}
@group(1) @binding(0) var<uniform> p: P;
@group(1) @binding(1) var<storage, read> palette: array<vec4f, 256>;
@group(1) @binding(2) var<storage, read> host: array<u32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let x = f32((i << 1u) & 2u);
  let y = f32(i & 2u);
  return vec4f(x * 2. - 1., 1. - y * 2., 0., 1.);
}

fn out(c: vec3f) -> vec4f {
  if (p.encode == 0u) { return vec4f(c * p.paper, 1.); }
  // to sRGB
  let lo = c * 12.92;
  let hi = 1.055 * pow(max(c, vec3f(0.)), vec3f(1. / 2.4)) - 0.055;
  return vec4f(select(hi, lo, c <= vec3f(0.0031308)), 1.);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let fx = (pos.x - p.px0) / p.cell;
  let fy = (pos.y - p.py0) / p.cell;
  if (fx < 0. || fy < 0.) { return out(palette[0].rgb); }
  let i = u32(floor(fx));
  let j = u32(floor(fy));
  if (i >= p.w || j >= p.h) { return out(palette[0].rgb); }
  var s = 0u;
  if (p.mode == 0u) {
    s = ghl_state(i32(i), i32(j));
  } else if (p.mode == 1u) {
    let k = j * p.w + i;
    s = (host[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu;
  } else {
    // zoomed out: the live cells of a block, as a share of the block lit in the first state's colour
    let n = f32(host[j * p.w + i]);
    let all = pow(4., f32(p.level));
    let t = select(0., sqrt(clamp(n / all, 0., 1.)) * 0.85 + 0.15, n > 0.);
    return out(mix(palette[0].rgb, palette[1].rgb, t));
  }
  return out(palette[s & 255u].rgb);
}
"#;

const TEXT_WGSL: &str = r#"
struct S { size: vec2f, paper: f32, encode: f32 };
@group(0) @binding(0) var<uniform> screen: S;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
struct O { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) color: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) rect: vec4f, @location(1) uvr: vec4f, @location(2) color: vec4f) -> O {
  let c = array<vec2f, 6>(vec2f(0., 0.), vec2f(1., 0.), vec2f(0., 1.), vec2f(1., 0.), vec2f(1., 1.), vec2f(0., 1.))[i];
  let q = rect.xy + c * rect.zw;
  var o: O;
  o.pos = vec4f(q.x / screen.size.x * 2. - 1., 1. - q.y / screen.size.y * 2., 0., 1.);
  o.uv = mix(uvr.xy, uvr.zw, c);
  o.color = color;
  return o;
}
fn lin1(c: f32) -> f32 { return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045); }
// as egui's own shader blends text: the sRGB colour times the coverage, premultiplied
@fragment fn fs(i: O) -> @location(0) vec4f {
  let a = textureSample(atlas, samp, i.uv).a * i.color.a;
  let g = i.color.rgb * a;
  if (screen.encode > 0.5) { return vec4f(g, a); }
  return vec4f(vec3f(lin1(g.r), lin1(g.g), lin1(g.b)) * screen.paper, a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Quad {
  rect: [f32; 4],
  uv: [f32; 4],
  color: [f32; 4],
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
  // SAFETY: `T` is a #[repr(C)] struct of f32 or a plain number with no padding, and the slice
  // is borrowed for the returned lifetime
  unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn srgb_to_linear(u: u8) -> f32 {
  let c = u as f32 / 255.0;
  if c <= 0.04045 {
    c / 12.92
  } else {
    ((c + 0.055) / 1.055).powf(2.4)
  }
}

/// Everything the program draws with, kept in egui's callback resources.
pub struct Resources {
  encoding: Encoding,
  paper: f32,
  cells: wgpu::RenderPipeline,
  group0_layout: wgpu::BindGroupLayout,
  group1_layout: wgpu::BindGroupLayout,
  dummy0: wgpu::BindGroup,
  frame0: Option<wgpu::BindGroup>,
  params: wgpu::Buffer,
  palette: wgpu::Buffer,
  host: wgpu::Buffer,
  group1: wgpu::BindGroup,
  /// the frame drawn: kept until the next, so that its buffers are not written meanwhile
  held: Option<Arc<Frame>>,
  text: wgpu::RenderPipeline,
  text_layout: wgpu::BindGroupLayout,
  text_uniform: wgpu::Buffer,
  sampler: wgpu::Sampler,
  atlas: Option<(wgpu::BindGroup, [f32; 2])>,
  quads: wgpu::Buffer,
  quad_cap: usize,
  ranges: HashMap<Slot, std::ops::Range<u32>>,
  /// how the last build placed the slots, and its faces
  pub slots: Vec<SlotPlace>,
  pub faces: Vec<Face>,
}

impl Resources {
  pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, paper: f32) -> Resources {
    let src = format!("{}\n{CELLS_WGSL}", ghl::frame_wgsl(0));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("cells"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    let target = [Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })];
    let cells = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: Some("cells"),
      layout: None,
      vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
      primitive: wgpu::PrimitiveState::default(),
      depth_stencil: None,
      multisample: Default::default(),
      fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &target }),
      multiview_mask: None,
      cache: None,
    });
    let group0_layout = cells.get_bind_group_layout(0);
    let group1_layout = cells.get_bind_group_layout(1);
    let storage = |label: &str, size: u64| {
      device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    };
    let uniform0 = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("no frame"),
      size: 64,
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let empties: Vec<wgpu::Buffer> = (0..6).map(|_| storage("no frame", 16)).collect();
    let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: uniform0.as_entire_binding() }];
    entries.extend(empties.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.as_entire_binding() }));
    let dummy0 = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("no frame"), layout: &group0_layout, entries: &entries });
    let params = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("cells params"),
      size: 48,
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let palette = storage("palette", 256 * 16);
    let host = storage("host cells", 4 * 1024 * 1024);
    let group1 = Self::make_group1(device, &group1_layout, &params, &palette, &host);

    let tmodule = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("slots"), source: wgpu::ShaderSource::Wgsl(TEXT_WGSL.into()) });
    let text_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("slots"),
      entries: &[
        wgpu::BindGroupLayoutEntry {
          binding: 0,
          visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
          ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 1,
          visibility: wgpu::ShaderStages::FRAGMENT,
          ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
          count: None,
        },
        wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
      ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("slots"), bind_group_layouts: &[Some(&text_layout)], immediate_size: 0 });
    let ttarget = [Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })];
    let text = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: Some("slots"),
      layout: Some(&pl),
      vertex: wgpu::VertexState {
        module: &tmodule,
        entry_point: Some("vs"),
        compilation_options: Default::default(),
        buffers: &[Some(wgpu::VertexBufferLayout {
          array_stride: std::mem::size_of::<Quad>() as u64,
          step_mode: wgpu::VertexStepMode::Instance,
          attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4],
        })],
      },
      primitive: wgpu::PrimitiveState::default(),
      depth_stencil: None,
      multisample: Default::default(),
      fragment: Some(wgpu::FragmentState { module: &tmodule, entry_point: Some("fs"), compilation_options: Default::default(), targets: &ttarget }),
      multiview_mask: None,
      cache: None,
    });
    let text_uniform = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("slots"),
      size: 16,
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
    let quad_cap = 4096;
    let quads = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("slot glyphs"),
      size: (quad_cap * std::mem::size_of::<Quad>()) as u64,
      usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    Resources {
      encoding: Encoding::of(format),
      paper,
      cells,
      group0_layout,
      group1_layout,
      dummy0,
      frame0: None,
      params,
      palette,
      host,
      group1,
      held: None,
      text,
      text_layout,
      text_uniform,
      sampler,
      atlas: None,
      quads,
      quad_cap,
      ranges: HashMap::new(),
      slots: Vec::new(),
      faces: Vec::new(),
    }
  }

  fn make_group1(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, params: &wgpu::Buffer, palette: &wgpu::Buffer, host: &wgpu::Buffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("cells"),
      layout,
      entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: palette.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: host.as_entire_binding() },
      ],
    })
  }

  pub fn set_paper(&mut self, paper: f32) {
    self.paper = paper;
  }

  /// egui's font atlas, bound again whenever egui makes it anew.
  pub fn bind_atlas(&mut self, device: &wgpu::Device, renderer: &egui_wgpu::Renderer) {
    let Some(t) = renderer.texture(&egui::TextureId::default()).and_then(|t| t.texture.as_ref()) else { return };
    let view = t.create_view(&Default::default());
    let size = [t.width() as f32, t.height() as f32];
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("slots"),
      layout: &self.text_layout,
      entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: self.text_uniform.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
      ],
    });
    self.atlas = Some((group, size));
  }

  /// This frame's cells and numbers, into the buffers: `size` the target in pixels, `ppp`
  /// pixels a point.
  pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, live: &Live, size: [u32; 2], ppp: f32) {
    let f = &live.frame;
    let v = f.view;
    let (mode, w, h) = match (&f.gpu, &f.pixels) {
      (Some(g), _) => {
        self.frame0 = Some(g.bind_group(device, &self.group0_layout));
        (0u32, (g.rect.w as u32).min(v.w), (g.rect.h as u32).min(v.h))
      }
      (None, Pixels::Cells(c)) if !c.is_empty() => {
        self.frame0 = None;
        let mut b = c.clone();
        b.resize(c.len().div_ceil(4) * 4, 0);
        self.write_host(device, queue, &b);
        (1, v.w, v.h)
      }
      (None, Pixels::Counts(c)) if !c.is_empty() => {
        self.frame0 = None;
        self.write_host(device, queue, bytes(c));
        (2, v.w, v.h)
      }
      _ => {
        self.frame0 = None;
        (1, 0, 0)
      }
    };
    self.held = Some(f.clone());
    let p = &live.placed;
    // the frame's view may lag the placed one by a frame: draw the frame where its own view lies
    let (dx, dy) = ((v.x as i128 - p.view.x as i128) as f64, (v.y as i128 - p.view.y as i128) as f64);
    let same_level = v.level == p.view.level;
    let (px0, py0) = if same_level { (p.px0 + dx * p.cell_px, p.py0 + dy * p.cell_px) } else { (p.px0, p.py0) };
    let enc = if self.encoding == Encoding::Linear { 0u32 } else { 1 };
    let mut params = [0u8; 48];
    let words: [u32; 12] = [mode, w, h, enc, (px0 as f32).to_bits(), (py0 as f32).to_bits(), (p.cell_px as f32).to_bits(), self.paper.to_bits(), v.level, 0, 0, 0];
    for (i, wd) in words.iter().enumerate() {
      params[i * 4..i * 4 + 4].copy_from_slice(&wd.to_le_bytes());
    }
    queue.write_buffer(&self.params, 0, &params);
    let pal: Vec<f32> = live.palette.iter().take(256).flat_map(|c| [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]), 1.0]).collect();
    queue.write_buffer(&self.palette, 0, bytes(&pal));
    self.write_slots(queue, &live.dynamic, size, ppp);
  }

  fn write_host(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, b: &[u8]) {
    if b.len() as u64 > self.host.size() {
      self.host = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("host cells"),
        size: (b.len() as u64).next_power_of_two(),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
      });
      self.group1 = Self::make_group1(device, &self.group1_layout, &self.params, &self.palette, &self.host);
    }
    queue.write_buffer(&self.host, 0, b);
  }

  /// The slots' texts as glyph quads from egui's atlas, a range of them a slot.
  fn write_slots(&mut self, queue: &wgpu::Queue, d: &Dynamic, size: [u32; 2], ppp: f32) {
    self.ranges.clear();
    let Some((_, [aw, ah])) = self.atlas else { return };
    let mut q: Vec<Quad> = Vec::new();
    for s in &self.slots {
      let Some(text) = d.get(s.slot) else { continue };
      let Some(face) = self.faces.get(s.face as usize) else { continue };
      let small = self.faces.get(1).unwrap_or(face);
      let start = q.len() as u32;
      let c = s.color.to_srgba_unmultiplied();
      let color = [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, c[3] as f32 / 255.0];
      // the text's width, raised digits in the smaller face, to place it at the slot's right
      let width: f32 = {
        let mut raised = false;
        text
          .chars()
          .filter_map(|ch| {
            if ch == '^' {
              raised = true;
              return None;
            }
            if raised && !ch.is_ascii_digit() {
              raised = false;
            }
            let f = if raised { small } else { face };
            f.glyph(ch).map(|g| g.advance)
          })
          .sum()
      };
      let mut x = if s.align == egui::Align::Max { (s.rect.max.x - width).max(s.rect.min.x) } else { s.rect.min.x };
      let top = s.rect.min.y + face.baseline;
      let mut raised = false;
      for ch in text.chars() {
        if ch == '^' {
          raised = true;
          continue;
        }
        if raised && !ch.is_ascii_digit() {
          raised = false;
        }
        let (f, lift) = if raised && !std::ptr::eq(small, face) {
          (small, face.height * 0.35)
        } else if raised {
          (face, face.height * 0.35)
        } else {
          (face, 0.0)
        };
        let Some(g) = f.glyph(ch).or_else(|| f.glyph('?')) else { continue };
        if x + g.advance > s.rect.max.x + 0.5 {
          break;
        }
        if g.uv_max[0] > g.uv_min[0] && q.len() < self.quad_cap {
          let (px, py) = (((x + g.offset.x) * ppp).round(), ((top - lift + g.offset.y) * ppp).round());
          let (gw, gh) = ((g.uv_max[0] - g.uv_min[0]) as f32, (g.uv_max[1] - g.uv_min[1]) as f32);
          q.push(Quad { rect: [px, py, gw, gh], uv: [g.uv_min[0] as f32 / aw, g.uv_min[1] as f32 / ah, g.uv_max[0] as f32 / aw, g.uv_max[1] as f32 / ah], color });
        }
        x += g.advance;
      }
      self.ranges.insert(s.slot, start..q.len() as u32);
    }
    let enc = if self.encoding == Encoding::Linear { 0.0 } else { 1.0 };
    queue.write_buffer(&self.text_uniform, 0, bytes(&[size[0] as f32, size[1] as f32, self.paper, enc]));
    if !q.is_empty() {
      queue.write_buffer(&self.quads, 0, bytes(&q));
    }
  }

  /// The texts of the slots as they would be drawn, for tests: where each slot is and what it
  /// says.
  pub fn slot_texts(&self, d: &Dynamic) -> Vec<(Slot, Rect, String)> {
    self.slots.iter().filter_map(|s| d.get(s.slot).map(|t| (s.slot, s.rect, t.to_string()))).collect()
  }
}

/// The universe, under everything.
pub struct CellsCallback;

impl CallbackTrait for CellsCallback {
  fn prepare(&self, _: &wgpu::Device, _: &wgpu::Queue, _: &ScreenDescriptor, _: &mut wgpu::CommandEncoder, _: &mut CallbackResources) -> Vec<wgpu::CommandBuffer> {
    Vec::new()
  }

  fn paint(&self, info: PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, res: &CallbackResources) {
    let Some(r) = res.get::<Resources>() else { return };
    // the whole target: the fragment shader takes framebuffer coordinates
    let vp = info.screen_size_px;
    pass.set_viewport(0.0, 0.0, vp[0] as f32, vp[1] as f32, 0.0, 1.0);
    pass.set_pipeline(&r.cells);
    pass.set_bind_group(0, r.frame0.as_ref().unwrap_or(&r.dummy0), &[]);
    pass.set_bind_group(1, &r.group1, &[]);
    pass.draw(0..3, 0..1);
  }
}

/// A slot's number, where the chrome left room for it.
pub struct SlotCallback {
  pub slot: Slot,
}

impl CallbackTrait for SlotCallback {
  fn paint(&self, info: PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, res: &CallbackResources) {
    let Some(r) = res.get::<Resources>() else { return };
    let (Some((group, _)), Some(range)) = (&r.atlas, r.ranges.get(&self.slot)) else { return };
    if range.is_empty() {
      return;
    }
    let vp = info.screen_size_px;
    pass.set_viewport(0.0, 0.0, vp[0] as f32, vp[1] as f32, 0.0, 1.0);
    pass.set_pipeline(&r.text);
    pass.set_bind_group(0, group, &[]);
    pass.set_vertex_buffer(0, r.quads.slice(..));
    pass.draw(0..6, range.clone());
  }
}
