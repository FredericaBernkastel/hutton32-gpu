//! Option B of ui/docs/egui-fork.md, as a prototype: egui draws straight into an scRGB surface
//! (Rgba16Float, extended linear sRGB, where 1.0 is 80 nits), through egui-wgpu with egui's pull
//! request #8703 and a paper-white factor of ours (our fork of egui, branch hdr-0.38: see the
//! workspace's Cargo.toml). Everything egui
//! draws stands at paper white; what is brighter is a paint callback, a pipeline of our own drawn
//! in egui's pass, in egui's order.
//!
//!     cd ui/spike && cargo run --release -p spike-egui-hdr
//!
//! The window is a grid of every level to look at:
//! * the kit's colours (ui/spec.html, product tokens) at the kit's levels, as multiples of paper
//!   white (chrome 0.6, paper 1, lit 3, peak 5) and at the top of the display's range (the colour's
//!   strongest primary at the display's peak); beside them each colour as egui draws it itself,
//!   which must look the same as the column "paper";
//! * white at absolute levels, 80 nits to the display's peak.
//!
//! A level past the display's peak is held at the peak as a whole colour, its primaries in the same
//! ratios, so it keeps its hue; sent as asked instead, the display clips each primary on its own and
//! the colour fades toward white (seen on the evaluation machine, 2026-12-05).
//!
//! Keys: Up and Down move paper white by 10 nits; R puts it back to the display's SDR white (on
//! Windows, the SDR content brightness of the display's HDR settings); S swaps the columns "egui
//! itself" and "paper 1×", so a difference the eye sees can be told from its neighbours' effect; H
//! holds levels at the peak or sends them as asked; Escape closes.
//!
//! `--check`: draw the grid, read the surface back, print every patch's value (the mean of its
//! pixels, and their spread) beside the value it is meant to have (scRGB), and close: what the eye
//! is asked to confirm, confirmed in numbers. `--no-hold` starts with levels sent as asked.

use std::sync::Arc;

use winit::{
  application::ApplicationHandler,
  dpi::PhysicalSize,
  event::WindowEvent,
  event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
  window::{Window, WindowId},
};

/// The kit's colours, as the specification's product tokens give them
const COLOURS: [(&str, &str); 16] = [
  ("white", "#FFFFFF"), ("ink", "#DCEBF2"), ("glow", "#C6DBE0"), ("hot", "#DA8B64"), ("focus (accent)", "#45E6D6"), ("hologram", "#6C8DE0"),
  ("hologram, light", "#82BEE9"), ("cool", "#45BACB"), ("recursion", "#CC79A7"), ("CPU tiles", "#E69F00"), ("events", "#56B4E9"), ("GPU", "#D55E00"),
  ("state 25", "#00FF80"), ("state 9", "#5959FF"), ("warn", "#FF4D6A"), ("good", "#8EE86B"),
];
/// The kit's levels as multiples of paper white (ui/spec.html: 120, 200, 600 and 1000 nits at a paper white of 200)
const LEVELS: [(&str, f32); 4] = [("chrome", 0.6), ("paper", 1.0), ("lit", 3.0), ("peak", 5.0)];
/// White at absolute levels, in nits; the display's peak is added at the end
const NITS: [f32; 14] = [80.0, 120.0, 160.0, 200.0, 240.0, 280.0, 320.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0];

const LIT_SHADER: &str = r#"
struct V { @builtin(position) p: vec4f, @location(0) c: vec4f };
// a triangle over the callback's viewport, which egui-wgpu sets to the callback's rectangle
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) c: vec4f) -> V {
  let p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0))[i];
  return V(vec4f(p, 0.0, 1.0), c);
}
@fragment fn fs(v: V) -> @location(0) vec4f { return v.c; }
"#;
const MAX_PATCHES: u64 = 1024;

fn linear(hex: &str) -> [f32; 3] {
  let v = u32::from_str_radix(hex.trim_start_matches('#'), 16).unwrap();
  let f = |c: u32| {
    let u = (c & 255) as f32 / 255.0;
    if u <= 0.04045 { u / 12.92 } else { ((u + 0.055) / 1.055).powf(2.4) }
  };
  [f(v >> 16), f(v >> 8), f(v)]
}

fn colour32(hex: &str) -> egui::Color32 {
  let v = u32::from_str_radix(hex.trim_start_matches('#'), 16).unwrap();
  egui::Color32::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
}

/// the pipeline the patches are drawn with, kept in the renderer's callback resources
struct LitPipeline {
  pipeline: wgpu::RenderPipeline,
  values: wgpu::Buffer,
}

/// one patch: its colour in scRGB (linear, 1.0 is 80 nits), written at its slot of the buffer
struct Lit {
  slot: u64,
  value: [f32; 4],
}

impl egui_wgpu::CallbackTrait for Lit {
  fn prepare(&self, _: &wgpu::Device, queue: &wgpu::Queue, _: &egui_wgpu::ScreenDescriptor, _: &mut wgpu::CommandEncoder, res: &mut egui_wgpu::CallbackResources) -> Vec<wgpu::CommandBuffer> {
    let p: &LitPipeline = res.get().unwrap();
    queue.write_buffer(&p.values, self.slot * 16, &self.value.iter().flat_map(|f| f.to_ne_bytes()).collect::<Vec<u8>>());
    Vec::new()
  }
  fn paint(&self, _: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, res: &egui_wgpu::CallbackResources) {
    let p: &LitPipeline = res.get().unwrap();
    pass.set_pipeline(&p.pipeline);
    pass.set_vertex_buffer(0, p.values.slice(self.slot * 16..self.slot * 16 + 16));
    pass.draw(0..3, 0..1);
  }
}

struct Gpu {
  window: Arc<Window>,
  surface: wgpu::Surface<'static>,
  device: wgpu::Device,
  queue: wgpu::Queue,
  ctx: egui::Context,
  state: egui_winit::State,
  renderer: egui_wgpu::Renderer,
  hdr: bool,
  /// what the surface and the display are, for the window's own readout
  about: Vec<String>,
  sdr_white: f32,
  max_nits: f32,
  paper: f32,
  /// `--check`: frames to draw before the one read back
  check: Option<u32>,
  format: wgpu::TextureFormat,
  /// S: the columns "egui itself" and "paper 1×" change places, to tell a patch's own light from
  /// what its neighbours do to the eye
  swap: bool,
  /// H: a level past the display's peak is held at the peak with its hue kept (on), or sent as
  /// asked and left to the display, which clips each primary on its own (off)
  hold: bool,
}

/// a patch drawn, for `--check`: what it is, where, and the scRGB value it is meant to have
struct Meant {
  what: String,
  rect: egui::Rect,
  value: [f32; 3],
}

#[derive(Default)]
struct App {
  gpu: Option<Gpu>,
}

impl Gpu {
  fn new(window: Arc<Window>) -> Gpu {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12);
    let instance = wgpu::Instance::new(desc);
    let surface = instance.create_surface(window.clone()).expect("a surface");
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), ..Default::default() })).expect("an adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("egui-hdr"), ..Default::default() })).expect("a device");
    let caps = surface.get_capabilities(&adapter);
    let info = surface.display_hdr_info(&adapter);
    let lum = info.luminance.unwrap_or_default();
    // the pull request's choice: Rgba16Float when the surface offers it as scRGB
    let hdr_format = egui_wgpu::preferred_hdr_framebuffer_format(&caps);
    let hdr = hdr_format.is_some();
    let (format, color_space) = match hdr_format {
      Some(f) => (f, wgpu::SurfaceColorSpace::ExtendedSrgbLinear),
      None => (egui_wgpu::preferred_framebuffer_format(&caps.formats).expect("a format"), wgpu::SurfaceColorSpace::Auto),
    };
    let size = window.inner_size();
    surface.configure(&device, &wgpu::SurfaceConfiguration {
      usage: wgpu::TextureUsages::RENDER_ATTACHMENT | (caps.usages & wgpu::TextureUsages::COPY_SRC),
      format,
      color_space,
      width: size.width,
      height: size.height,
      present_mode: wgpu::PresentMode::Fifo,
      desired_maximum_frame_latency: 2,
      alpha_mode: wgpu::CompositeAlphaMode::Opaque,
      view_formats: vec![],
    });
    let sdr_white = lum.sdr_white_nits.filter(|&n| n > 0.0).unwrap_or(80.0);
    let max_nits = lum.max_nits.filter(|&n| n > 0.0).unwrap_or(sdr_white);
    let about = vec![
      format!("surface {format:?}, {color_space:?}, on {:?} ({})", adapter.get_info().backend, adapter.get_info().name),
      format!("display: peak {} nits, full frame {} nits, SDR white {} nits, {} bits a colour",
        lum.max_nits.map_or("?".into(), |n| format!("{n:.0}")), lum.max_full_frame_nits.map_or("?".into(), |n| format!("{n:.0}")),
        lum.sdr_white_nits.map_or("?".into(), |n| format!("{n:.0}")), info.bits_per_color.map_or("?".into(), |b| b.to_string())),
    ];
    let mut renderer = egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions { dithering: !hdr, ..Default::default() });
    // the patches' pipeline draws in egui's own pass: the same target, no depth, no MSAA
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lit"), source: wgpu::ShaderSource::Wgsl(LIT_SHADER.into()) });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: Some("lit"),
      layout: None,
      vertex: wgpu::VertexState {
        module: &module,
        entry_point: Some("vs"),
        compilation_options: Default::default(),
        buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![0 => Float32x4] })],
      },
      primitive: Default::default(),
      depth_stencil: None,
      multisample: Default::default(),
      fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(format.into())] }),
      multiview_mask: None,
      cache: None,
    });
    let values = device.create_buffer(&wgpu::BufferDescriptor { label: Some("lit values"), size: MAX_PATCHES * 16, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    renderer.callback_resources.insert(LitPipeline { pipeline, values });
    let ctx = egui::Context::default();
    ctx.set_visuals(egui::Visuals::dark());
    let state = egui_winit::State::new(ctx.clone(), egui::ViewportId::ROOT, &window, Some(window.scale_factor() as f32), None, Some(device.limits().max_texture_dimension_2d as usize));
    let check = std::env::args().any(|a| a == "--check").then_some(3);
    let hold = !std::env::args().any(|a| a == "--no-hold");
    let mut g = Gpu { window, surface, device, queue, ctx, state, renderer, hdr, about, sdr_white, max_nits, paper: sdr_white, check, format, swap: false, hold };
    g.set_paper(sdr_white);
    g
  }

  fn set_paper(&mut self, nits: f32) {
    self.paper = nits.clamp(80.0, 480.0);
    // scRGB's 1.0 is 80 nits; an 8-bit surface has no paper white of its own
    self.renderer.set_paper_white(if self.hdr { self.paper / 80.0 } else { 1.0 });
  }

  /// the frame, copied to a buffer that can be read: (the buffer, bytes a row)
  fn copy_out(&self, enc: &mut wgpu::CommandEncoder, tex: &wgpu::Texture) -> (wgpu::Buffer, u32) {
    let (w, h) = (tex.width(), tex.height());
    let px = self.format.block_copy_size(None).unwrap();
    let row = (w * px).div_ceil(256) * 256;
    let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("check"), size: (row * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    enc.copy_texture_to_buffer(
      wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
      wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
      wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    (buf, row)
  }

  /// every patch's value read back beside the value it is meant to have
  fn report(&self, buf: &wgpu::Buffer, row: u32, meant: &[Meant], ppp: f32) {
    assert_eq!(self.format, wgpu::TextureFormat::Rgba16Float, "--check reads an scRGB surface");
    buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    let data = buf.slice(..).get_mapped_range().expect("the check buffer maps");
    let f16 = |b: u16| {
      let (s, e, m) = (b >> 15, ((b >> 10) & 31) as i32, (b & 1023) as f32);
      let v = if e == 0 { m * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
      if s == 1 { -v } else { v }
    };
    let px = |x: u32, y: u32| {
      let o = (y * row + x * 8) as usize;
      let c = |k: usize| f16(u16::from_le_bytes([data[o + 2 * k], data[o + 2 * k + 1]]));
      [c(0), c(1), c(2)]
    };
    // every pixel of the patch but its outermost two (the edges egui feathers): the mean, and the
    // largest difference between two pixels of the same patch
    let area = |r: egui::Rect| {
      let (x0, y0, x1, y1) = ((r.min.x * ppp).ceil() as u32 + 2, (r.min.y * ppp).ceil() as u32 + 2, (r.max.x * ppp).floor() as u32 - 2, (r.max.y * ppp).floor() as u32 - 2);
      let (mut sum, mut lo, mut hi, mut n) = ([0f64; 3], [f32::MAX; 3], [f32::MIN; 3], 0f64);
      for y in y0..y1 {
        for x in x0..x1 {
          let v = px(x, y);
          for k in 0..3 {
            sum[k] += v[k] as f64;
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
          }
          n += 1.0;
        }
      }
      ([(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32], (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f32::max), n as u32)
    };
    println!("paper white {:.0} nits (scRGB {:.3}); display peak {:.0} nits; levels {}", self.paper, self.paper / 80.0, self.max_nits, if self.hold { "held at the peak, hue kept" } else { "as asked, past the peak" });
    println!("{:<40} {:>26} {:>26} {:>7} {:>7} {:>6}", "patch", "meant (scRGB r g b)", "read back (mean)", "worst", "spread", "pixels");
    let (mut worst, mut spread) = (0f32, 0f32);
    for m in meant {
      let (got, s, n) = area(m.rect);
      let err = (0..3).map(|k| (got[k] - m.value[k]).abs() / m.value[k].max(1e-3)).fold(0.0, f32::max);
      worst = worst.max(err);
      spread = spread.max(s);
      println!("{:<40} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>6.2}% {:>7.4} {:>6}", m.what, m.value[0], m.value[1], m.value[2], got[0], got[1], got[2], 100.0 * err, s, n);
    }
    println!("{} patches, every pixel inside each; the largest difference of a mean {:.2} % (a half float holds about three digits); the largest spread inside a patch {:.4}", meant.len(), 100.0 * worst, spread);
  }

  fn render(&mut self, el: &ActiveEventLoop) {
    let raw = self.state.take_egui_input(&self.window);
    let view = View { hdr: self.hdr, paper: self.paper, max_nits: self.max_nits, sdr_white: self.sdr_white, swap: self.swap, hold: self.hold };
    let about = self.about.clone();
    let mut keys = [false; 6];
    let mut meant = Vec::new();
    let out = self.ctx.run_ui(raw, |ui| {
      keys = ui.input(|i| [egui::Key::ArrowUp, egui::Key::ArrowDown, egui::Key::R, egui::Key::Escape, egui::Key::S, egui::Key::H].map(|k| i.key_pressed(k)));
      meant = grid(ui, &view, &about);
    });
    if keys[0] { self.set_paper(self.paper + 10.0); }
    if keys[1] { self.set_paper(self.paper - 10.0); }
    if keys[2] { self.set_paper(self.sdr_white); }
    if keys[3] { el.exit(); return; }
    if keys[4] { self.swap = !self.swap; }
    if keys[5] { self.hold = !self.hold; }
    if keys.iter().any(|&k| k) { self.window.request_redraw(); }
    self.state.handle_platform_output(&self.window, out.platform_output);
    let ppp = out.pixels_per_point;
    let tris = self.ctx.tessellate(out.shapes, ppp);
    for (id, deltas) in &out.textures_delta.set {
      for d in deltas {
        self.renderer.update_texture(&self.device, &self.queue, *id, d);
      }
    }
    let size = self.window.inner_size();
    let sd = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.width, size.height], pixels_per_point: ppp };
    let mut enc = self.device.create_command_encoder(&Default::default());
    let mut cmds = self.renderer.update_buffers(&self.device, &self.queue, &mut enc, &tris, &sd);
    let frame = match self.surface.get_current_texture() {
      wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
      other => { eprintln!("no surface texture: {other:?}"); return; }
    };
    let view = frame.texture.create_view(&Default::default());
    {
      let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("egui"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
        ..Default::default()
      }).forget_lifetime();
      self.renderer.render(&mut pass, &tris, &sd);
    }
    let readback = match self.check {
      Some(0) => Some(self.copy_out(&mut enc, &frame.texture)),
      _ => None,
    };
    cmds.push(enc.finish());
    self.queue.submit(cmds);
    if let Some((buf, row)) = readback {
      self.report(&buf, row, &meant, ppp);
      el.exit();
      return;
    }
    if let Some(n) = self.check.as_mut() {
      *n -= 1;
      self.window.request_redraw();
    }
    self.window.pre_present_notify();
    self.queue.present(frame);
    for id in &out.textures_delta.free {
      self.renderer.free_texture(id);
    }
  }
}

/// a patch of `value` (scRGB, linear) through a paint callback, in a rectangle of the layout
fn lit(ui: &mut egui::Ui, slot: &mut u64, size: egui::Vec2, value: [f32; 3]) -> egui::Rect {
  let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
  ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, Lit { slot: *slot, value: [value[0], value[1], value[2], 1.0] }));
  *slot = (*slot + 1).min(MAX_PATCHES - 1);
  rect
}

/// what one frame of the grid is drawn for
#[derive(Clone, Copy)]
struct View {
  hdr: bool,
  paper: f32,
  max_nits: f32,
  sdr_white: f32,
  swap: bool,
  hold: bool,
}

/// a column of the grid
#[derive(Clone, Copy)]
enum Col {
  /// the colour as egui draws it itself
  Egui,
  /// a callback at a level, a multiple of paper white
  Level(&'static str, f32),
  /// a callback with the colour's strongest primary at the display's peak
  Top,
}

/// scRGB of a colour at a level (a multiple of paper white); held, a level past the display's peak
/// comes down to it as a whole, so the primaries keep their ratios and the colour its hue
fn at_level(c: [f32; 3], k: f32, v: &View) -> [f32; 3] {
  let top = v.max_nits / 80.0 / c[0].max(c[1]).max(c[2]).max(1e-6);
  let s = k * v.paper / 80.0;
  let s = if v.hold { s.min(top) } else { s };
  [c[0] * s, c[1] * s, c[2] * s]
}

fn grid(ui: &mut egui::Ui, view: &View, about: &[String]) -> Vec<Meant> {
  let View { hdr, paper, max_nits, sdr_white, .. } = *view;
  let mut slot = 0u64;
  let mut meant = Vec::new();
  let ink = egui::Color32::from_rgb(220, 235, 242);
  let dim = egui::Color32::from_rgb(143, 169, 201);
  let small = |t: String| egui::RichText::new(t).size(11.0).color(dim);
  let patch = egui::vec2(96.0, 30.0);
  egui::Frame::NONE.fill(egui::Color32::from_rgb(3, 8, 13)).inner_margin(18.0).show(ui, |ui| {
    // the background reaches the window's edges, not only the grid's
    ui.set_min_size(ui.available_size());
    ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
    ui.label(egui::RichText::new("egui on an scRGB surface: every level").size(22.0).color(ink));
    for l in about {
      ui.label(small(l.clone()));
    }
    ui.label(egui::RichText::new(if hdr {
      format!("paper white {paper:.0} nits (scRGB {:.3}); the display's SDR white is {sdr_white:.0}. Up / Down: ±10 nits, R: back to {sdr_white:.0}, Esc: close\n\
        S: \"egui itself\" and \"paper 1×\" change places ({}). H: levels past the peak {}",
        paper / 80.0, if view.swap { "swapped" } else { "as made" },
        if view.hold { "held at it, hue kept (H: send them as asked)" } else { "sent as asked, the display clips (H: hold them)" })
    } else {
      "no scRGB surface: the display is not in HDR, and everything above paper white clips".into()
    }).size(13.0).color(ink));
    ui.add_space(10.0);

    // the kit's colours at the kit's levels
    ui.label(egui::RichText::new("The kit's colours at the kit's levels: each patch is the colour times the level, in linear light").size(14.0).color(ink));
    let mut cols = vec![Col::Egui];
    cols.extend(LEVELS.map(|(name, k)| Col::Level(name, k)));
    cols.push(Col::Top);
    if view.swap {
      cols.swap(0, 2);
    }
    egui::Grid::new("levels").spacing(egui::vec2(8.0, 6.0)).show(ui, |ui| {
      ui.label("");
      for col in &cols {
        ui.label(small(match *col {
          Col::Egui => "egui itself".into(),
          Col::Level(name, k) => {
            let n = k * paper;
            let past = if n <= max_nits + 0.5 { "" } else if view.hold { " (held)" } else { " (clips)" };
            format!("{name} {k}× · {n:.0} nits{past}")
          }
          Col::Top => format!("top: as bright as {max_nits:.0} nits lets it"),
        }));
      }
      ui.end_row();
      for (name, hex) in COLOURS {
        ui.label(egui::RichText::new(format!("{name}  {hex}")).size(12.0).color(dim));
        let c = linear(hex);
        for col in &cols {
          match *col {
            Col::Egui => {
              // egui's own: an 8-bit colour, which the renderer puts at paper white
              let (r, _) = ui.allocate_exact_size(patch, egui::Sense::hover());
              ui.painter().rect_filled(r, 0.0, colour32(hex));
              let unit = paper / 80.0;
              meant.push(Meant { what: format!("{name}: egui itself"), rect: r, value: [c[0] * unit, c[1] * unit, c[2] * unit] });
            }
            Col::Level(level, k) => {
              let v = at_level(c, k, view);
              let r = lit(ui, &mut slot, patch, v);
              meant.push(Meant { what: format!("{name}: {level} {k}x"), rect: r, value: v });
            }
            Col::Top => {
              // the strongest primary at the display's peak: the brightest the colour gets without turning white
              let v = at_level(c, f32::INFINITY, &View { hold: true, ..*view });
              let r = lit(ui, &mut slot, patch, v);
              meant.push(Meant { what: format!("{name}: top"), rect: r, value: v });
            }
          }
        }
        ui.end_row();
      }
    });
    ui.add_space(14.0);

    // white at absolute levels
    ui.label(egui::RichText::new("White at absolute levels, in nits (scRGB: nits / 80); the outlined one is paper white").size(14.0).color(ink));
    ui.horizontal(|ui| {
      for n in NITS.iter().copied().chain(std::iter::once(max_nits)) {
        ui.vertical(|ui| {
          let r = lit(ui, &mut slot, egui::vec2(58.0, 40.0), [n / 80.0; 3]);
          meant.push(Meant { what: format!("white {n:.0} nits"), rect: r, value: [n / 80.0; 3] });
          if (n - paper).abs() < 0.5 {
            ui.painter().rect_stroke(r.expand(2.0), 0.0, egui::Stroke::new(1.0, egui::Color32::from_rgb(69, 230, 214)), egui::StrokeKind::Outside);
          }
          ui.label(small(format!("{n:.0}{}", if n > max_nits + 0.5 { " clips" } else { "" })));
        });
      }
    });
    ui.add_space(8.0);
    ui.horizontal(|ui| {
      ui.label(egui::RichText::new("egui's text and this patch at paper white should be the same white:").size(13.0).color(egui::Color32::WHITE));
      let r = lit(ui, &mut slot, egui::vec2(58.0, 18.0), [paper / 80.0; 3]);
      meant.push(Meant { what: "white at paper white: a callback".into(), rect: r, value: [paper / 80.0; 3] });
      let (r, _) = ui.allocate_exact_size(egui::vec2(58.0, 18.0), egui::Sense::hover());
      ui.painter().rect_filled(r, 0.0, egui::Color32::WHITE);
      meant.push(Meant { what: "white at paper white: egui itself".into(), rect: r, value: [paper / 80.0; 3] });
      ui.label(small("(left: a callback at paper white; right: egui's own white)".into()));
    });
  });
  meant
}

impl ApplicationHandler for App {
  fn resumed(&mut self, el: &ActiveEventLoop) {
    if self.gpu.is_some() {
      return;
    }
    let window = Arc::new(el.create_window(Window::default_attributes().with_title("GHL: egui HDR levels").with_inner_size(PhysicalSize::new(1240, 940))).expect("a window"));
    self.gpu = Some(Gpu::new(window.clone()));
    window.request_redraw();
  }

  fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
    let Some(g) = self.gpu.as_mut() else { return };
    let r = g.state.on_window_event(&g.window, &event);
    match event {
      WindowEvent::CloseRequested => el.exit(),
      WindowEvent::Resized(s) if s.width > 0 && s.height > 0 => {
        let mut c = g.surface.get_configuration().expect("configured");
        c.width = s.width;
        c.height = s.height;
        g.surface.configure(&g.device, &c);
        g.window.request_redraw();
      }
      WindowEvent::RedrawRequested => g.render(el),
      _ => {
        if r.repaint {
          g.window.request_redraw();
        }
      }
    }
  }
}

fn main() {
  let el = EventLoop::new().expect("an event loop");
  el.set_control_flow(ControlFlow::Wait);
  el.run_app(&mut App::default()).expect("the event loop");
}
