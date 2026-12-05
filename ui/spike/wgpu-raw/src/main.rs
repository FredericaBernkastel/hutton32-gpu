//! The spike window on winit and wgpu 30 alone (ui/spec.html, work `spike`): the counter's frame
//! of 512 × 512 cells at one pixel a cell, a readout and a live chart of the frame times, drawn as
//! three textured quads; the newest bar of the chart is lit at the display's peak.
//!
//!     cargo run --release -p spike-wgpu -- [--seconds S] [--keys N] [--present fifo|mailbox|immediate] [--sdr]
//!
//! The surface is DX12's, as Rgba16Float in extended linear sRGB (scRGB) where the display takes
//! it, else Bgra8UnormSrgb. Text is an 8 × 8 bitmap font drawn on the CPU: what the window is made
//! of here is what the toolkit is, nothing borrowed.

use std::sync::Arc;

use spike_common::{Spike, CHART, SIDE};
use winit::{
  application::ApplicationHandler,
  dpi::PhysicalSize,
  event::{ElementState, WindowEvent},
  event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
  keyboard::{KeyCode, PhysicalKey},
  raw_window_handle::{HasWindowHandle, RawWindowHandle},
  window::{Window, WindowId},
};

const PANEL: (u32, u32) = (440, SIDE);
const WIN: (u32, u32) = (16 + SIDE + 16 + PANEL.0 + 16, 16 + SIDE + 16);
const CHART_TOP: u32 = 140;
const CHART_H: u32 = 160;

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
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Quad {
  rect: [f32; 4],
  uv: [f32; 4],
  gain: f32,
}

struct Gpu {
  window: Arc<Window>,
  surface: wgpu::Surface<'static>,
  device: wgpu::Device,
  queue: wgpu::Queue,
  pipeline: wgpu::RenderPipeline,
  screen: wgpu::BindGroup,
  cells: (wgpu::Texture, wgpu::BindGroup),
  panel: (wgpu::Texture, wgpu::BindGroup),
  white: wgpu::BindGroup,
  quads: wgpu::Buffer,
  /// paper white and the peak, as multiples of scRGB's 1.0 (80 nits); 1 and 1 on an SDR surface
  paper: f32,
  peak: f32,
  pixels: Vec<u8>,
}

struct App {
  spike: Spike,
  gpu: Option<Gpu>,
}

fn texture(device: &wgpu::Device, w: u32, h: u32, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler) -> (wgpu::Texture, wgpu::BindGroup) {
  let t = device.create_texture(&wgpu::TextureDescriptor {
    label: None,
    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    mip_level_count: 1,
    sample_count: 1,
    dimension: wgpu::TextureDimension::D2,
    format: wgpu::TextureFormat::Rgba8UnormSrgb,
    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    view_formats: &[],
  });
  let v = t.create_view(&Default::default());
  let g = device.create_bind_group(&wgpu::BindGroupDescriptor {
    label: None,
    layout,
    entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&v) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) }],
  });
  (t, g)
}

fn write(queue: &wgpu::Queue, t: &wgpu::Texture, w: u32, h: u32, data: &[u8]) {
  queue.write_texture(
    wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
    data,
    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
  );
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
    let hdr_ok = caps.color_spaces(wgpu::TextureFormat::Rgba16Float).contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR);
    let hdr = spike.args.hdr && hdr_ok;
    let (format, color_space) = if hdr { (wgpu::TextureFormat::Rgba16Float, wgpu::SurfaceColorSpace::ExtendedSrgbLinear) } else { (wgpu::TextureFormat::Bgra8UnormSrgb, wgpu::SurfaceColorSpace::Srgb) };
    let present_mode = match spike.args.present.as_str() {
      "mailbox" => wgpu::PresentMode::Mailbox,
      "immediate" => wgpu::PresentMode::Immediate,
      _ => wgpu::PresentMode::Fifo,
    };
    assert!(caps.present_modes.contains(&present_mode), "{present_mode:?} not among {:?}", caps.present_modes);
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
    spike.surface.color_space = format!("{color_space:?}");
    spike.surface.present_mode = format!("{present_mode:?} {:?}{}", adapter.get_info().backend, if spike.args.fullscreen { " fullscreen" } else { "" });
    spike.surface.hdr = hdr;
    spike.surface.display = format!("refresh {:?} mHz, max {:?} nits, full frame {:?}, SDR white {:?}, {:?} bits; scRGB formats: {}", window.current_monitor().and_then(|m| m.refresh_rate_millihertz()), lum.max_nits, lum.max_full_frame_nits, lum.sdr_white_nits, hdr_info.bits_per_color,
      caps.format_capabilities.iter().map(|f| format!("{:?} {:?}", f.format, f.color_spaces)).collect::<Vec<_>>().join(", "));
    println!("surface: {} / {} ({}), {}", spike.surface.format, spike.surface.color_space, spike.surface.present_mode, spike.surface.display);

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
    // the surface's own size: the window's, or the display's when fullscreen
    queue.write_buffer(&ubuf, 0, bytemuck::cast_slice(&[size.width as f32, size.height as f32, 0.0, 0.0]));
    let screen = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &screen_layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }] });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Nearest, min_filter: wgpu::FilterMode::Nearest, ..Default::default() });
    let cells = texture(&device, SIDE, SIDE, &tex_layout, &sampler);
    let panel = texture(&device, PANEL.0, PANEL.1, &tex_layout, &sampler);
    let (wt, white) = texture(&device, 1, 1, &tex_layout, &sampler);
    write(&queue, &wt, 1, 1, &[255, 255, 255, 255]);
    let quads = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4 * std::mem::size_of::<Quad>() as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    Gpu { window, surface, device, queue, pipeline, screen, cells, panel, white, quads, paper, peak, pixels: vec![0; (PANEL.0 * PANEL.1 * 4) as usize] }
  }

  /// the readout and the chart, drawn on the CPU into the panel's texture
  fn draw_panel(&mut self, spike: &Spike) {
    let (w, h) = PANEL;
    let px = &mut self.pixels;
    for p in px.chunks_exact_mut(4) {
      p.copy_from_slice(&[10, 14, 20, 255]);
    }
    let mut put = |x: u32, y: u32, c: [u8; 4]| {
      if x < w && y < h {
        let i = ((y * w + x) * 4) as usize;
        px[i..i + 4].copy_from_slice(&c);
      }
    };
    for (row, line) in spike.readout().iter().enumerate() {
      let (big, y0) = if row == 0 { (2, 0) } else { (1, 6 + 12 * row as u32) };
      for (k, ch) in line.chars().enumerate() {
        let g = font8x8::legacy::BASIC_LEGACY.get(ch as usize).copied().unwrap_or([0; 8]);
        for (gy, bits) in g.iter().enumerate() {
          for gx in 0..8 {
            if bits >> gx & 1 == 1 {
              for dy in 0..big {
                for dx in 0..big {
                  put(k as u32 * 8 * big + gx * big + dx, y0 + gy as u32 * big + dy, if row == 0 { [235, 242, 245, 255] } else { [170, 190, 200, 255] });
                }
              }
            }
          }
        }
      }
    }
    // the chart: a bar a frame, 2 pixels wide, 0 to 8 ms; the newest is drawn again at the peak
    let base = CHART_TOP + CHART_H;
    for x in 0..2 * CHART as u32 {
      put(x, base, [60, 80, 100, 255]);
    }
    for ms in [2.0f32, 4.0, 6.0] {
      let y = base - (ms / 8.0 * CHART_H as f32) as u32;
      for x in (0..2 * CHART as u32).step_by(4) {
        put(x, y, [40, 55, 70, 255]);
      }
    }
    let n = spike.chart.len();
    for (i, &ms) in spike.chart.iter().enumerate() {
      let bh = ((ms / 8.0).min(1.0) * CHART_H as f32).max(1.0) as u32;
      let x = (2 * (CHART - n + i)) as u32;
      for y in base - bh..base {
        put(x, y, if ms > 3.0 { [218, 139, 100, 255] } else { [108, 141, 224, 255] });
      }
    }
  }

  fn render(&mut self, spike: &mut Spike) {
    if spike.frame() {
      write(&self.queue, &self.cells.0, SIDE, SIDE, &spike.rgba);
    }
    self.draw_panel(spike);
    write(&self.queue, &self.panel.0, PANEL.0, PANEL.1, &self.pixels);
    let px = 16.0 + SIDE as f32 + 16.0;
    let last = spike.chart.back().copied().unwrap_or(0.0);
    let bh = ((last / 8.0).min(1.0) * CHART_H as f32).max(1.0);
    let quads = [
      Quad { rect: [16.0, 16.0, SIDE as f32, SIDE as f32], uv: [0.0, 0.0, 1.0, 1.0], gain: self.paper },
      Quad { rect: [px, 16.0, PANEL.0 as f32, PANEL.1 as f32], uv: [0.0, 0.0, 1.0, 1.0], gain: self.paper },
      Quad { rect: [px + 2.0 * (CHART - 1) as f32, 16.0 + (CHART_TOP + CHART_H) as f32 - bh, 1.0, bh], uv: [0.0, 0.0, 1.0, 1.0], gain: self.peak },
    ];
    self.queue.write_buffer(&self.quads, 0, bytemuck::cast_slice(&quads));
    let frame = match self.surface.get_current_texture() {
      wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
      other => {
        eprintln!("no surface texture: {other:?}");
        return;
      }
    };
    let view = frame.texture.create_view(&Default::default());
    let mut enc = self.device.create_command_encoder(&Default::default());
    {
      let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.004, g: 0.006, b: 0.01, a: 1.0 }), store: wgpu::StoreOp::Store } })],
        ..Default::default()
      });
      pass.set_pipeline(&self.pipeline);
      pass.set_bind_group(0, &self.screen, &[]);
      pass.set_vertex_buffer(0, self.quads.slice(..));
      pass.set_bind_group(1, &self.cells.1, &[]);
      pass.draw(0..6, 0..1);
      pass.set_bind_group(1, &self.panel.1, &[]);
      pass.draw(0..6, 1..2);
      pass.set_bind_group(1, &self.white, &[]);
      pass.draw(0..6, 2..3);
    }
    self.queue.submit([enc.finish()]);
    self.window.pre_present_notify();
    self.queue.present(frame);
  }
}

impl ApplicationHandler for App {
  fn resumed(&mut self, el: &ActiveEventLoop) {
    if self.gpu.is_some() {
      return;
    }
    let fullscreen = self.spike.args.fullscreen.then_some(winit::window::Fullscreen::Borderless(None));
    let window = Arc::new(el.create_window(Window::default_attributes().with_title("GHL spike: winit + wgpu").with_inner_size(PhysicalSize::new(WIN.0, WIN.1)).with_resizable(false).with_fullscreen(fullscreen)).expect("a window"));
    if let Ok(h) = window.window_handle() {
      if let RawWindowHandle::Win32(w) = h.as_raw() {
        self.spike.set_hwnd(w.hwnd.get());
      }
    }
    self.gpu = Some(Gpu::new(window.clone(), &mut self.spike));
    window.request_redraw();
  }

  fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
    match event {
      WindowEvent::CloseRequested => el.exit(),
      WindowEvent::Focused(f) => self.spike.note(if f { "focused" } else { "lost the focus" }),
      WindowEvent::Occluded(o) => self.spike.note(if o { "covered" } else { "uncovered" }),
      WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed && !event.repeat && event.physical_key == PhysicalKey::Code(KeyCode::Period) => self.spike.on_key(),
      WindowEvent::RedrawRequested => {
        let Some(gpu) = self.gpu.as_mut() else { return };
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
  let mut app = App { spike: Spike::new("winit-wgpu"), gpu: None };
  el.run_app(&mut app).expect("the event loop");
}
