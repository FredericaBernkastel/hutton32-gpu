//! The spike window in egui 0.38 (egui-winit and egui-wgpu on wgpu 30), as an egui application
//! would build it: the counter's cells a native wgpu texture shown by an `Image`, the readout
//! labels, the chart painted bar by bar, the `.` key read from egui's input in the frame after it
//! came.
//!
//!     cargo run --release -p spike-egui -- [--seconds S] [--keys N] [--present fifo|mailbox|immediate] [--sdr]
//!
//! egui's shader writes sRGB-encoded colours, or linear ones into an `*Srgb` target: it cannot draw
//! straight into a surface of half floats in scRGB. On a display in HDR egui draws into a layer of
//! the window's size (Rgba8UnormSrgb), and one pass of our own puts that layer on the scRGB
//! surface at paper white and lights the chart's newest bar at the peak. That pass is what HDR
//! costs an egui window, and it is in the frame times.

use std::sync::Arc;

use spike_common::{Spike, CHART, SIDE};
use winit::{
  application::ApplicationHandler,
  dpi::PhysicalSize,
  event::WindowEvent,
  event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
  raw_window_handle::{HasWindowHandle, RawWindowHandle},
  window::{Window, WindowId},
};

const WIN: (u32, u32) = (16 + SIDE + 16 + 440 + 16, 16 + SIDE + 16);

const SHADER: &str = r#"
struct Screen { size: vec2f, pad: vec2f };
@group(0) @binding(0) var<uniform> screen: Screen;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;
struct Out { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) gain: f32 };
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) rect: vec4f, @location(1) uvr: vec4f, @location(2) gain: f32) -> Out {
  let c = array<vec2f, 6>(vec2f(0., 0.), vec2f(1., 0.), vec2f(0., 1.), vec2f(1., 0.), vec2f(1., 1.), vec2f(0., 1.))[i];
  let p = rect.xy + c * rect.zw;
  var o: Out;
  o.pos = vec4f(p.x / screen.size.x * 2. - 1., 1. - p.y / screen.size.y * 2., 0., 1.);
  o.uv = uvr.xy + c * uvr.zw;
  o.gain = gain;
  return o;
}
@fragment fn fs(i: Out) -> @location(0) vec4f {
  let c = textureSample(tex, samp, i.uv);
  return vec4f(c.rgb * i.gain, 1.);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Quad {
  rect: [f32; 4],
  uv: [f32; 4],
  gain: f32,
}

/// the pass that puts egui's layer on an scRGB surface
struct Composite {
  pipeline: wgpu::RenderPipeline,
  screen: wgpu::BindGroup,
  layer: wgpu::Texture,
  layer_group: wgpu::BindGroup,
  white: wgpu::BindGroup,
  quads: wgpu::Buffer,
}

struct Gpu {
  window: Arc<Window>,
  surface: wgpu::Surface<'static>,
  device: wgpu::Device,
  queue: wgpu::Queue,
  cells: wgpu::Texture,
  cells_id: egui::TextureId,
  ctx: egui::Context,
  state: egui_winit::State,
  renderer: egui_wgpu::Renderer,
  composite: Option<Composite>,
  paper: f32,
  peak: f32,
}

struct App {
  spike: Spike,
  gpu: Option<Gpu>,
}

fn tex(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
  device.create_texture(&wgpu::TextureDescriptor {
    label: None,
    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    mip_level_count: 1,
    sample_count: 1,
    dimension: wgpu::TextureDimension::D2,
    format,
    usage,
    view_formats: &[],
  })
}

impl Gpu {
  fn new(window: Arc<Window>, spike: &mut Spike) -> Gpu {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12);   // WGPU_BACKEND=vulkan to compare
    let instance = wgpu::Instance::new(desc);
    let surface = instance.create_surface(window.clone()).expect("a surface");
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), ..Default::default() })).expect("an adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("spike"), ..Default::default() })).expect("a device");
    let caps = surface.get_capabilities(&adapter);
    let hdr_info = surface.display_hdr_info(&adapter);
    let lum = hdr_info.luminance.unwrap_or_default();
    let hdr = spike.args.hdr && caps.color_spaces(wgpu::TextureFormat::Rgba16Float).contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR);
    let (format, color_space) = if hdr { (wgpu::TextureFormat::Rgba16Float, wgpu::SurfaceColorSpace::ExtendedSrgbLinear) } else { (wgpu::TextureFormat::Bgra8UnormSrgb, wgpu::SurfaceColorSpace::Srgb) };
    let present_mode = match spike.args.present.as_str() {
      "mailbox" => wgpu::PresentMode::Mailbox,
      "immediate" => wgpu::PresentMode::Immediate,
      _ => wgpu::PresentMode::Fifo,
    };
    let size = window.inner_size();
    surface.configure(&device, &wgpu::SurfaceConfiguration {
      usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
      format,
      color_space,
      width: size.width,
      height: size.height,
      present_mode,
      desired_maximum_frame_latency: 1,
      alpha_mode: wgpu::CompositeAlphaMode::Opaque,
      view_formats: vec![],
    });
    let sdr_white = lum.sdr_white_nits.filter(|&n| n > 0.0).unwrap_or(200.0);
    let max = lum.max_nits.filter(|&n| n > 0.0).unwrap_or(1000.0);
    let (paper, peak) = if hdr { (sdr_white / 80.0, max.min(1000.0) / 80.0) } else { (1.0, 1.0) };
    spike.surface.format = format!("{format:?}");
    spike.surface.color_space = format!("{color_space:?}") + if hdr { " (egui in an Rgba8UnormSrgb layer, composited)" } else { "" };
    spike.surface.present_mode = format!("{present_mode:?} {:?}", adapter.get_info().backend);
    spike.surface.hdr = hdr;
    spike.surface.display = format!("max {:?} nits, full frame {:?}, SDR white {:?}", lum.max_nits, lum.max_full_frame_nits, lum.sdr_white_nits);
    println!("surface: {} / {} ({}); scale factor {}", spike.surface.format, spike.surface.color_space, spike.surface.present_mode, window.scale_factor());

    // egui samples a texture as sRGB-encoded and decodes it itself: an `*Srgb` texture would be
    // decoded twice, its colours darker and more saturated (egui-wgpu: Rgba8Unorm, not sRGB-aware)
    let cells = tex(&device, SIDE, SIDE, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
    let egui_format = if hdr { wgpu::TextureFormat::Rgba8UnormSrgb } else { format };
    let mut renderer = egui_wgpu::Renderer::new(&device, egui_format, egui_wgpu::RendererOptions::default());
    let cells_id = renderer.register_native_texture(&device, &cells.create_view(&Default::default()), wgpu::FilterMode::Nearest);
    let ctx = egui::Context::default();
    ctx.set_visuals(egui::Visuals::dark());
    let state = egui_winit::State::new(ctx.clone(), egui::ViewportId::ROOT, &window, Some(window.scale_factor() as f32), None, Some(device.limits().max_texture_dimension_2d as usize));

    let composite = hdr.then(|| {
      let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
      let screen_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }],
      });
      let tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
          wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
          wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
        ],
      });
      let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&screen_layout), Some(&tex_layout)], immediate_size: 0 });
      let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        vertex: wgpu::VertexState {
          module: &module,
          entry_point: Some("vs"),
          compilation_options: Default::default(),
          buffers: &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Quad>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32] })],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(format.into())] }),
        multiview_mask: None,
        cache: None,
      });
      let ubuf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
      queue.write_buffer(&ubuf, 0, &[size.width as f32, size.height as f32, 0.0, 0.0].map(f32::to_ne_bytes).concat());
      let screen = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &screen_layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }] });
      let sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Nearest, min_filter: wgpu::FilterMode::Nearest, ..Default::default() });
      let group = |t: &wgpu::Texture| {
        let v = t.create_view(&Default::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
          label: None,
          layout: &tex_layout,
          entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&v) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) }],
        })
      };
      let layer = tex(&device, size.width, size.height, wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT);
      let wt = tex(&device, 1, 1, wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
      queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &wt, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &[255, 255, 255, 255],
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
      );
      let quads = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 2 * std::mem::size_of::<Quad>() as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
      Composite { pipeline, screen, layer_group: group(&layer), layer, white: group(&wt), quads }
    });
    Gpu { window, surface, device, queue, cells, cells_id, ctx, state, renderer, composite, paper, peak }
  }

  fn render(&mut self, spike: &mut Spike) {
    if spike.frame() {
      self.queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &self.cells, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &spike.rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * SIDE), rows_per_image: Some(SIDE) },
        wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 },
      );
    }
    let raw = self.state.take_egui_input(&self.window);
    let (lines, chart, cells_id) = (spike.readout(), spike.chart.clone(), self.cells_id);
    let mut key = false;
    let mut spark = egui::Rect::NOTHING;
    let out = self.ctx.run_ui(raw, |ui| {
      key = ui.input(|i| i.key_pressed(egui::Key::Period));
      let ppp = ui.ctx().pixels_per_point();
      egui::Frame::NONE.fill(egui::Color32::from_rgb(1, 2, 3)).inner_margin(16.0 / ppp).show(ui, |ui| {
        ui.horizontal_top(|ui| {
          ui.spacing_mut().item_spacing = egui::vec2(16.0 / ppp, 6.0 / ppp);
          ui.add(egui::Image::from_texture(egui::load::SizedTexture::new(cells_id, egui::vec2(SIDE as f32 / ppp, SIDE as f32 / ppp))));
          ui.vertical(|ui| {
            for (i, l) in lines.iter().enumerate() {
              ui.label(egui::RichText::new(l).size(if i == 0 { 26.0 } else { 13.0 }).color(if i == 0 { egui::Color32::from_rgb(235, 242, 245) } else { egui::Color32::from_rgb(170, 190, 200) }));
            }
            ui.add_space(12.0 / ppp);
            let (resp, painter) = ui.allocate_painter(egui::vec2(2.0 * CHART as f32 / ppp, 160.0 / ppp), egui::Sense::hover());
            let r = resp.rect;
            painter.rect_filled(r, 0.0, egui::Color32::from_rgb(10, 14, 20));
            for ms in [2.0f32, 4.0, 6.0] {
              let y = r.bottom() - ms / 8.0 * r.height();
              painter.hline(r.x_range(), y, egui::Stroke::new(1.0 / ppp, egui::Color32::from_rgb(40, 55, 70)));
            }
            let n = chart.len();
            let bw = 2.0 / ppp;
            for (i, &ms) in chart.iter().enumerate() {
              let x = r.left() + (CHART - n + i) as f32 * bw;
              let h = ((ms / 8.0).min(1.0) * r.height()).max(1.0 / ppp);
              let bar = egui::Rect::from_min_max(egui::pos2(x, r.bottom() - h), egui::pos2(x + bw * 0.5, r.bottom()));
              painter.rect_filled(bar, 0.0, if ms > 3.0 { egui::Color32::from_rgb(218, 139, 100) } else { egui::Color32::from_rgb(108, 141, 224) });
              if i + 1 == n {
                spark = bar;
              }
            }
          });
        });
      });
    });
    if key {
      spike.on_key();
    }
    self.state.handle_platform_output(&self.window, out.platform_output);
    let ppp = out.pixels_per_point;
    let tris = self.ctx.tessellate(out.shapes, ppp);
    for (id, deltas) in &out.textures_delta.set {
      for delta in deltas {
        self.renderer.update_texture(&self.device, &self.queue, *id, delta);
      }
    }
    let size = self.window.inner_size();
    let sd = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.width, size.height], pixels_per_point: ppp };
    let mut enc = self.device.create_command_encoder(&Default::default());
    let mut cmds = self.renderer.update_buffers(&self.device, &self.queue, &mut enc, &tris, &sd);
    let frame = match self.surface.get_current_texture() {
      wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
      other => {
        eprintln!("no surface texture: {other:?}");
        return;
      }
    };
    let view = frame.texture.create_view(&Default::default());
    let layer_view = self.composite.as_ref().map(|c| c.layer.create_view(&Default::default()));
    {
      let target = layer_view.as_ref().unwrap_or(&view);
      let mut pass = enc
        .begin_render_pass(&wgpu::RenderPassDescriptor {
          label: Some("egui"),
          color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
          ..Default::default()
        })
        .forget_lifetime();
      self.renderer.render(&mut pass, &tris, &sd);
    }
    if let Some(c) = &self.composite {
      let s = ppp;
      let quads = [
        Quad { rect: [0.0, 0.0, size.width as f32, size.height as f32], uv: [0.0, 0.0, 1.0, 1.0], gain: self.paper },
        Quad { rect: [spark.left() * s, spark.top() * s, spark.width() * s, spark.height() * s], uv: [0.0, 0.0, 1.0, 1.0], gain: self.peak },
      ];
      let bytes: Vec<u8> = quads.iter().flat_map(|q| q.rect.iter().chain(q.uv.iter()).chain(std::iter::once(&q.gain)).flat_map(|f| f.to_ne_bytes())).collect();
      self.queue.write_buffer(&c.quads, 0, &bytes);
      let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("composite"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
        ..Default::default()
      });
      pass.set_pipeline(&c.pipeline);
      pass.set_bind_group(0, &c.screen, &[]);
      pass.set_vertex_buffer(0, c.quads.slice(..));
      pass.set_bind_group(1, &c.layer_group, &[]);
      pass.draw(0..6, 0..1);
      if spark.is_positive() {
        pass.set_bind_group(1, &c.white, &[]);
        pass.draw(0..6, 1..2);
      }
    }
    cmds.push(enc.finish());
    self.queue.submit(cmds);
    self.window.pre_present_notify();
    self.queue.present(frame);
    for id in &out.textures_delta.free {
      self.renderer.free_texture(id);
    }
  }
}

impl ApplicationHandler for App {
  fn resumed(&mut self, el: &ActiveEventLoop) {
    if self.gpu.is_some() {
      return;
    }
    let window = Arc::new(el.create_window(Window::default_attributes().with_title("GHL spike: egui").with_inner_size(PhysicalSize::new(WIN.0, WIN.1)).with_resizable(false)).expect("a window"));
    if let Ok(h) = window.window_handle() {
      if let RawWindowHandle::Win32(w) = h.as_raw() {
        self.spike.set_hwnd(w.hwnd.get());
      }
    }
    self.gpu = Some(Gpu::new(window.clone(), &mut self.spike));
    window.request_redraw();
  }

  fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
    let Some(gpu) = self.gpu.as_mut() else { return };
    let _ = gpu.state.on_window_event(&gpu.window, &event);
    match event {
      WindowEvent::CloseRequested => el.exit(),
      WindowEvent::RedrawRequested => {
        gpu.render(&mut self.spike);
        if !self.spike.presented() {
          el.exit();
          return;
        }
        gpu.window.request_redraw();
      }
      _ => {}
    }
  }
}

fn main() {
  let el = EventLoop::new().expect("an event loop");
  el.set_control_flow(ControlFlow::Wait);   // a frame comes from request_redraw; Poll would spin between frames
  let mut app = App { spike: Spike::new("egui"), gpu: None };
  el.run_app(&mut app).expect("the event loop");
}
