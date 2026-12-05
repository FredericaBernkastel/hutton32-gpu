//! A board the size of the main window (ui/spec.html, The main window, drawn), in egui at 500 Hz,
//! built five ways, to answer two questions of ui/docs/egui-fork.md (making the layout cheaper):
//! does egui on a thread of its own keep its build out of the frame, and does drawing the numbers
//! that change every frame with our own renderer let egui build only when a person does something?
//!
//!     cargo run --release -p spike-egui-board -- --ui MODE [--seconds S] [--keys N] [--present fifo|mailbox]
//!
//! The board is egui-bench's `window` (12 panels of ten readings, a line of 512 points and 128 bars
//! each; a table of 40 rows; 60 tools; 49 lamps; a readout at 100 points) beside the counter's
//! 512 × 512 frame, on the HDR surface of option B (scRGB, egui at paper white, our egui fork).
//! Every frame changes 101 numbers (five readings a panel, a column of the table, the generation)
//! and the twelve charts. MODE:
//!
//! * `inline`: egui builds the whole board on the frame's thread at every frame (egui as it is);
//! * `inline-120`: option A on the frame's thread: egui builds when input comes, and otherwise at
//!   most 120 times a second; the frames between draw its last meshes again;
//! * `thread`: the same on a thread of egui's own: the frame's thread only uploads a finished build
//!   and draws the last meshes at every frame;
//! * `numbers`: egui on the frame's thread lays out the board and leaves a slot for every changing
//!   number and chart, which our renderer writes at every frame (egui's font atlas, our pipeline):
//!   egui builds only when input comes or it asks to;
//! * `thread-numbers`: both.
//!
//! Keys go where the specification sends them (event, action, command): `.` steps the universe
//! from the event loop, not from egui, and egui is given the event too. Beside the spike's own
//! log, each run writes how often egui built and how long it took, the frame thread's own work,
//! and the time from a key to the first frame with egui's answer to it.
//!
//! `--look glow,plates,dust,sparks` (or `all`) adds the hologram's passes (look.rs) and reads
//! each one's time on the GPU; `--size WxH` sets the window's size (1920x1080 for the smaller
//! display of the specification; `--fullscreen` gives the display's own).

mod look;

use std::{
  io::Write as _,
  sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex,
  },
  time::{Duration, Instant},
};

use egui::{pos2, vec2, Color32, FontId, Pos2, Rect, Stroke};
use spike_common::{date, group, root, Spike, SIDE};
use winit::{
  application::ApplicationHandler,
  dpi::PhysicalSize,
  event::{ElementState, WindowEvent},
  event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
  keyboard::{KeyCode, PhysicalKey},
  raw_window_handle::{HasWindowHandle, RawWindowHandle},
  window::{Window, WindowId},
};

/// option A: 120 builds a second at the most, unless input comes
const CAP: Duration = Duration::from_micros(8_333);
const PANELS: usize = 12;
const POINTS: usize = 512;
const BARS: usize = 128;
const ROWS: usize = 40;
/// the characters a changing number is written with
const CHARSET: &str = "0123456789,";
const INK: [u8; 3] = [220, 235, 242];
const LINE: [u8; 3] = [108, 141, 224];
const BAR: [u8; 3] = [198, 219, 224];
const MAX_QUADS: usize = 8192;
const MAX_LINE_VERTS: usize = 16384;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
  Inline,
  Inline120,
  Thread,
  Numbers,
  ThreadNumbers,
}

impl Mode {
  fn parse(s: &str) -> Mode {
    match s {
      "inline" | "" => Mode::Inline,
      "inline-120" => Mode::Inline120,
      "thread" => Mode::Thread,
      "numbers" => Mode::Numbers,
      "thread-numbers" => Mode::ThreadNumbers,
      x => panic!("--ui {x}: inline, inline-120, thread, numbers or thread-numbers"),
    }
  }
  fn name(self) -> &'static str {
    match self {
      Mode::Inline => "inline",
      Mode::Inline120 => "inline-120",
      Mode::Thread => "thread",
      Mode::Numbers => "numbers",
      Mode::ThreadNumbers => "thread-numbers",
    }
  }
  fn threaded(self) -> bool {
    matches!(self, Mode::Thread | Mode::ThreadNumbers)
  }
  /// the changing numbers and the charts are ours
  fn ours(self) -> bool {
    matches!(self, Mode::Numbers | Mode::ThreadNumbers)
  }
}

/// what every changing number and chart is computed from
#[derive(Clone, Copy, Default)]
struct Values {
  f: u64,
  generation: u64,
}

#[derive(Clone, Copy)]
enum Num {
  Big,
  Reading(usize, usize),
  Cell(usize),
}

fn value(n: Num, v: &Values) -> String {
  match n {
    Num::Big => group(v.generation),
    Num::Reading(k, i) => format!("{}", (v.f * 7 + i as u64 * 13 + k as u64 * 101) % 100_000),
    Num::Cell(row) => format!("{}", (v.f + row as u64) % 977),
  }
}

/// a chart's line at point i, from -1 to 1
fn line_y(k: usize, i: usize, v: &Values) -> f32 {
  ((i as f32 + v.f as f32) * 0.07 + k as f32).sin()
}

/// a chart's bar i, in points
fn bar_h(k: usize, i: usize, v: &Values) -> f32 {
  4.0 + ((i * 37 + v.f as usize + k) % 50) as f32
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Font {
  Num = 0,
  Big = 1,
}

impl Font {
  fn id(self) -> FontId {
    match self {
      Font::Num => FontId::monospace(13.0),
      Font::Big => FontId::monospace(100.0),
    }
  }
}

/// room egui left for a number our renderer writes: where, in points, and the clip it lies in
#[derive(Clone, Copy)]
struct Slot {
  rect: Rect,
  clip: Rect,
  num: Num,
  font: Font,
}

/// room egui left for a chart our renderer draws
#[derive(Clone, Copy)]
struct Chart {
  rect: Rect,
  clip: Rect,
  k: usize,
}

/// a character of egui's font atlas: where it is in the atlas (texels), where it goes from the
/// pen (points), how far the pen moves
#[derive(Clone, Copy)]
struct Glyph {
  chr: char,
  uv_min: [u16; 2],
  uv_max: [u16; 2],
  offset: egui::Vec2,
  advance: f32,
}

#[derive(Clone, Default)]
struct Face {
  /// from the top of a line to its baseline, in points
  baseline: f32,
  glyphs: Vec<Glyph>,
}

/// what a build of egui hands our renderer: the slots, the charts, and the glyphs to write with
#[derive(Clone, Default)]
struct Layout {
  /// where egui put the universe's frame (points)
  cells: Option<Rect>,
  slots: Vec<Slot>,
  charts: Vec<Chart>,
  faces: [Face; 2],
}

struct Job {
  raw: egui::RawInput,
  values: Values,
  /// keys that came since the last build, and when: their answer is in this build
  keys: Vec<Instant>,
}

struct Built {
  prims: Vec<egui::ClippedPrimitive>,
  textures: egui::TexturesDelta,
  platform: egui::PlatformOutput,
  ppp: f32,
  layout: Layout,
  repaint: Duration,
  keys: Vec<Instant>,
  /// the time each build took, build and tessellation; more than one where the frame's thread
  /// had not taken the one before
  ms: Vec<f64>,
  shapes: usize,
  vertices: usize,
}

fn face(ui: &egui::Ui, font: Font) -> Face {
  let g = ui.painter().layout_no_wrap(CHARSET.into(), font.id(), Color32::WHITE);
  let mut f = Face::default();
  if let Some(row) = g.rows.first() {
    for gl in &row.row.glyphs {
      f.baseline = row.pos.y + gl.pos.y;
      f.glyphs.push(Glyph { chr: gl.chr, uv_min: gl.uv_rect.min, uv_max: gl.uv_rect.max, offset: gl.uv_rect.offset, advance: gl.advance_width });
    }
  }
  f
}

fn number(ui: &mut egui::Ui, v: &Values, ours: bool, lay: &mut Layout, num: Num, font: Font, chars: usize) {
  let ink = Color32::from_rgb(INK[0], INK[1], INK[2]);
  if ours {
    let size = ui.painter().layout_no_wrap("0".repeat(chars), font.id(), ink).size();
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    lay.slots.push(Slot { rect, clip: ui.clip_rect(), num, font });
  } else {
    ui.label(egui::RichText::new(value(num, v)).font(font.id()).color(ink));
  }
}

fn panel(ui: &mut egui::Ui, k: usize, v: &Values, ours: bool, lay: &mut Layout) {
  ui.label(egui::RichText::new(format!("Panel {k}")).size(15.0).color(Color32::from_rgb(INK[0], INK[1], INK[2])));
  egui::Grid::new(("kv", k)).num_columns(2).show(ui, |ui| {
    for i in 0..10 {
      ui.label(format!("reading {i}"));
      // half the readings change at every frame
      if i % 2 == 0 {
        number(ui, v, ours, lay, Num::Reading(k, i), Font::Num, 5);
      } else {
        ui.label(format!("{}", i * 1000));
      }
      ui.end_row();
    }
  });
  let (resp, p) = ui.allocate_painter(vec2(420.0, 120.0), egui::Sense::hover());
  let r = resp.rect;
  p.rect_filled(r, 0.0, Color32::from_rgb(10, 14, 20));
  if ours {
    lay.charts.push(Chart { rect: r, clip: ui.clip_rect(), k });
  } else {
    let pts: Vec<Pos2> = (0..POINTS).map(|i| pos2(r.left() + i as f32 * r.width() / (POINTS - 1) as f32, r.center().y + line_y(k, i, v) * 40.0)).collect();
    p.add(egui::Shape::line(pts, Stroke::new(1.5, Color32::from_rgb(LINE[0], LINE[1], LINE[2]))));
    for i in 0..BARS {
      let h = bar_h(k, i, v);
      p.rect_filled(Rect::from_min_size(pos2(r.left() + i as f32 * 3.0, r.bottom() - h), vec2(2.0, h)), 0.0, Color32::from_rgb(BAR[0], BAR[1], BAR[2]));
    }
  }
}

fn board(ui: &mut egui::Ui, v: &Values, ours: bool, cells: egui::TextureId, lay: &mut Layout) {
  let ppp = ui.ctx().pixels_per_point();
  egui::Frame::NONE.fill(Color32::from_rgb(3, 8, 13)).inner_margin(12.0).show(ui, |ui| {
    ui.set_min_size(ui.available_size());
    ui.horizontal_top(|ui| {
      lay.cells = Some(ui.add(egui::Image::from_texture(egui::load::SizedTexture::new(cells, vec2(SIDE as f32 / ppp, SIDE as f32 / ppp)))).rect);
      // vertical, so that the panels wrap at the window's width (egui-bench's `both` let them run
      // off to the right in one row); laid out top to bottom whatever the row outside does
      egui::ScrollArea::vertical().show(ui, |ui| ui.vertical(|ui| {
        number(ui, v, ours, lay, Num::Big, Font::Big, 18);
        ui.horizontal_wrapped(|ui| {
          for i in 0..60 {
            let _ = ui.button(format!("tool {i}"));
          }
        });
        // rows of as many panels as fit: horizontal_wrapped cannot wrap a frame, whose size it
        // learns only after placing it
        let per_row = ((ui.available_width() + 8.0) / (440.0 + 14.0 + 8.0)).floor().max(1.0) as usize;
        for row in (0..PANELS).collect::<Vec<_>>().chunks(per_row) {
          ui.horizontal_top(|ui| {
            for &k in row {
              egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.set_width(440.0);
                ui.vertical(|ui| panel(ui, k, v, ours, lay));
              });
            }
          });
        }
        egui::Grid::new("table").striped(true).num_columns(5).show(ui, |ui| {
          for row in 0..ROWS {
            for col in 0..4 {
              ui.label(format!("cell {row}.{col}"));
            }
            number(ui, v, ours, lay, Num::Cell(row), Font::Num, 3);
            ui.end_row();
          }
        });
        let (r, p) = ui.allocate_painter(vec2(300.0, 300.0), egui::Sense::hover());
        for i in 0..49 {
          let c = pos2(r.rect.left() + 20.0 + (i % 7) as f32 * 40.0, r.rect.top() + 20.0 + (i / 7) as f32 * 40.0);
          p.circle(c, 16.0, Color32::from_rgb(30, 40, 60), Stroke::new(1.0, Color32::from_rgb(BAR[0], BAR[1], BAR[2])));
        }
      }));
    });
  });
}

/// one build of egui: the board laid out and tessellated
fn build(ctx: &egui::Context, job: Job, ours: bool, cells: egui::TextureId) -> Built {
  let t0 = Instant::now();
  let mut lay = Layout::default();
  let v = job.values;
  let out = ctx.run_ui(job.raw, |ui| {
    if ours {
      lay.faces = [face(ui, Font::Num), face(ui, Font::Big)];
    }
    board(ui, &v, ours, cells, &mut lay);
  });
  let shapes = out.shapes.len();
  let prims = ctx.tessellate(out.shapes, out.pixels_per_point);
  let vertices = prims.iter().map(|p| if let egui::epaint::Primitive::Mesh(m) = &p.primitive { m.vertices.len() } else { 0 }).sum();
  let repaint = out.viewport_output.get(&egui::ViewportId::ROOT).map_or(Duration::MAX, |o| o.repaint_delay);
  Built { prims, textures: out.textures_delta, platform: out.platform_output, ppp: out.pixels_per_point, layout: lay, repaint, keys: job.keys, ms: vec![t0.elapsed().as_secs_f64() * 1e3], shapes, vertices }
}

/// egui on a thread of its own: a job in, the newest build out
struct Worker {
  tx: mpsc::Sender<Job>,
  done: Arc<Mutex<Option<Built>>>,
  busy: Arc<AtomicBool>,
}

fn spawn(ctx: egui::Context, ours: bool, cells: egui::TextureId) -> Worker {
  let (tx, rx) = mpsc::channel::<Job>();
  let done = Arc::new(Mutex::new(None::<Built>));
  let busy = Arc::new(AtomicBool::new(false));
  let (d, b) = (done.clone(), busy.clone());
  std::thread::Builder::new()
    .name("egui".into())
    .spawn(move || {
      for job in rx {
        let mut built = build(&ctx, job, ours, cells);
        let mut slot = d.lock().unwrap();
        // a build the frame's thread has not taken yet: its textures and keys go on with this one
        if let Some(old) = slot.take() {
          let mut t = old.textures;
          t.append(built.textures);
          built.textures = t;
          let (mut k, mut ms) = (old.keys, old.ms);
          k.extend(built.keys);
          ms.extend(built.ms);
          built.keys = k;
          built.ms = ms;
        }
        *slot = Some(built);
        b.store(false, Ordering::Release);
      }
    })
    .expect("the egui thread");
  Worker { tx, done, busy }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QuadI {
  rect: [f32; 4],
  uv: [f32; 4],
  color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LineV {
  pos: [f32; 2],
  color: [f32; 4],
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
  // SAFETY: plain #[repr(C)] structs of f32
  unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn lin(c: [u8; 3], gain: f32) -> [f32; 4] {
  let f = |u: u8| {
    let u = u as f32 / 255.0;
    if u <= 0.04045 { u / 12.92 } else { ((u + 0.055) / 1.055).powf(2.4) }
  };
  [f(c[0]) * gain, f(c[1]) * gain, f(c[2]) * gain, 1.0]
}

const MARKS: &str = r#"
struct Screen { size: vec2f, paper: f32, pad: f32 };
@group(0) @binding(0) var<uniform> screen: Screen;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
struct O { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) color: vec4f };
fn ndc(p: vec2f) -> vec4f { return vec4f(p.x / screen.size.x * 2. - 1., 1. - p.y / screen.size.y * 2., 0., 1.); }
@vertex fn vs_quad(@builtin(vertex_index) i: u32, @location(0) rect: vec4f, @location(1) uvr: vec4f, @location(2) color: vec4f) -> O {
  let c = array<vec2f, 6>(vec2f(0., 0.), vec2f(1., 0.), vec2f(0., 1.), vec2f(1., 0.), vec2f(1., 1.), vec2f(0., 1.))[i];
  var o: O;
  o.pos = ndc(rect.xy + c * rect.zw);
  o.uv = mix(uvr.xy, uvr.zw, c);
  o.color = color;
  return o;
}
fn lin1(c: f32) -> f32 { return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045); }
// as egui's own shader does it (fs_main_linear_framebuffer): the sRGB colour times the coverage,
// then to linear light, at paper white; premultiplied, the coverage is the alpha
@fragment fn fs_quad(i: O) -> @location(0) vec4f {
  let a = textureSample(atlas, samp, i.uv).a;
  let g = i.color.rgb * a;
  return vec4f(vec3f(lin1(g.r), lin1(g.g), lin1(g.b)) * screen.paper, a);
}
@vertex fn vs_line(@location(0) p: vec2f, @location(1) color: vec4f) -> O {
  var o: O;
  o.pos = ndc(p);
  o.uv = vec2f(0.);
  o.color = color;
  return o;
}
@fragment fn fs_line(i: O) -> @location(0) vec4f { return i.color; }
"#;

/// our renderer: the changing numbers in egui's own font atlas, the charts' bars and lines
struct Marks {
  quad_pipe: wgpu::RenderPipeline,
  line_pipe: wgpu::RenderPipeline,
  layout: wgpu::BindGroupLayout,
  uniform: wgpu::Buffer,
  sampler: wgpu::Sampler,
  group: Option<wgpu::BindGroup>,
  atlas: [f32; 2],
  quads: wgpu::Buffer,
  lines: wgpu::Buffer,
  q: Vec<QuadI>,
  l: Vec<LineV>,
  /// numbers written in the last frame
  numbers: usize,
}

impl Marks {
  fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Marks {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("marks"), source: wgpu::ShaderSource::Wgsl(MARKS.into()) });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("marks"),
      entries: &[
        wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
        wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
        wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
      ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("marks"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
    let target = [Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })];
    let pipe = |vs: &str, fs: &str, buffers: &[Option<wgpu::VertexBufferLayout>], topology: wgpu::PrimitiveTopology| {
      device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("marks"),
        layout: Some(&pl),
        vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers },
        primitive: wgpu::PrimitiveState { topology, ..Default::default() },
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(fs), compilation_options: Default::default(), targets: &target }),
        multiview_mask: None,
        cache: None,
      })
    };
    let quad_pipe = pipe(
      "vs_quad",
      "fs_quad",
      &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<QuadI>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4] })],
      wgpu::PrimitiveTopology::TriangleList,
    );
    let line_pipe = pipe(
      "vs_line",
      "fs_line",
      &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<LineV>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4] })],
      wgpu::PrimitiveTopology::LineList,
    );
    let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("marks"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
    let quads = device.create_buffer(&wgpu::BufferDescriptor { label: Some("marks quads"), size: (MAX_QUADS * std::mem::size_of::<QuadI>()) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let lines = device.create_buffer(&wgpu::BufferDescriptor { label: Some("marks lines"), size: (MAX_LINE_VERTS * std::mem::size_of::<LineV>()) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    Marks { quad_pipe, line_pipe, layout, uniform, sampler, group: None, atlas: [1.0, 1.0], quads, lines, q: Vec::with_capacity(MAX_QUADS), l: Vec::with_capacity(MAX_LINE_VERTS), numbers: 0 }
  }

  /// egui's font atlas, as it is now: bound again whenever egui makes the atlas anew
  fn bind(&mut self, device: &wgpu::Device, renderer: &egui_wgpu::Renderer) {
    let Some(t) = renderer.texture(&egui::TextureId::default()).and_then(|t| t.texture.as_ref()) else { return };
    let view = t.create_view(&Default::default());
    self.atlas = [t.width() as f32, t.height() as f32];
    self.group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("marks"),
      layout: &self.layout,
      entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
      ],
    }));
  }

  /// this frame's numbers and charts, into the buffers
  fn fill(&mut self, queue: &wgpu::Queue, lay: &Layout, v: &Values, ppp: f32, paper: f32, size: [f32; 2]) {
    self.q.clear();
    self.l.clear();
    self.numbers = 0;
    let (aw, ah) = (self.atlas[0], self.atlas[1]);
    // quads take sRGB colours (the shader blends as egui does), lines linear light at paper white
    let srgb = |c: [u8; 3]| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0];
    let (ink, line, bar) = (srgb(INK), lin(LINE, paper), srgb(BAR));
    // egui keeps the atlas's top left texel white, for solid fills
    let white = [0.5 / aw, 0.5 / ah, 0.5 / aw, 0.5 / ah];
    for s in &lay.slots {
      if !s.clip.contains_rect(s.rect) {
        continue;
      }
      self.numbers += 1;
      let f = &lay.faces[s.font as usize];
      let mut x = s.rect.left();
      let top = s.rect.top() + f.baseline;
      for c in value(s.num, v).chars() {
        let Some(g) = f.glyphs.iter().find(|g| g.chr == c) else { continue };
        if g.uv_max[0] > g.uv_min[0] && self.q.len() < MAX_QUADS {
          let (px, py) = (((x + g.offset.x) * ppp).round(), ((top + g.offset.y) * ppp).round());
          let (w, h) = ((g.uv_max[0] - g.uv_min[0]) as f32, (g.uv_max[1] - g.uv_min[1]) as f32);
          self.q.push(QuadI { rect: [px, py, w, h], uv: [g.uv_min[0] as f32 / aw, g.uv_min[1] as f32 / ah, g.uv_max[0] as f32 / aw, g.uv_max[1] as f32 / ah], color: ink });
        }
        x += g.advance;
      }
    }
    for c in &lay.charts {
      if !c.clip.contains_rect(c.rect) {
        continue;
      }
      let r = c.rect;
      for i in 0..BARS {
        let h = bar_h(c.k, i, v);
        if self.q.len() < MAX_QUADS {
          self.q.push(QuadI { rect: [((r.left() + i as f32 * 3.0) * ppp).round(), ((r.bottom() - h) * ppp).round(), (2.0 * ppp).round(), (h * ppp).round()], uv: white, color: bar });
        }
      }
      let at = |i: usize| [(r.left() + i as f32 * r.width() / (POINTS - 1) as f32) * ppp, (r.center().y + line_y(c.k, i, v) * 40.0) * ppp];
      for i in 0..POINTS - 1 {
        if self.l.len() + 2 <= MAX_LINE_VERTS {
          self.l.push(LineV { pos: at(i), color: line });
          self.l.push(LineV { pos: at(i + 1), color: line });
        }
      }
    }
    queue.write_buffer(&self.uniform, 0, bytes(&[size[0], size[1], paper, 0.0]));
    if !self.q.is_empty() {
      queue.write_buffer(&self.quads, 0, bytes(&self.q));
    }
    if !self.l.is_empty() {
      queue.write_buffer(&self.lines, 0, bytes(&self.l));
    }
  }

  fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
    let Some(group) = &self.group else { return };
    pass.set_bind_group(0, group, &[]);
    if !self.q.is_empty() {
      pass.set_pipeline(&self.quad_pipe);
      pass.set_vertex_buffer(0, self.quads.slice(..));
      pass.draw(0..6, 0..self.q.len() as u32);
    }
    if !self.l.is_empty() {
      pass.set_pipeline(&self.line_pipe);
      pass.set_vertex_buffer(0, self.lines.slice(..));
      pass.draw(0..self.l.len() as u32, 0..1);
    }
  }
}

#[derive(Default)]
struct Stats {
  build_ms: Vec<f64>,
  work_ms: Vec<f64>,
  applied: u32,
  chrome_ms: Vec<f64>,
  shapes: usize,
  vertices: usize,
  play: Option<(Instant, Instant)>,
}

struct Gpu {
  window: Arc<Window>,
  surface: wgpu::Surface<'static>,
  device: wgpu::Device,
  queue: wgpu::Queue,
  size: PhysicalSize<u32>,
  cells: wgpu::Texture,
  cells_id: egui::TextureId,
  ctx: egui::Context,
  state: egui_winit::State,
  renderer: egui_wgpu::Renderer,
  paper: f32,
  mode: Mode,
  /// egui's last build, drawn at every frame until the next
  prims: Vec<egui::ClippedPrimitive>,
  ppp: f32,
  layout: Layout,
  have: bool,
  marks: Option<Marks>,
  worker: Option<Worker>,
  /// input egui has not seen yet
  dirty: bool,
  started_any: bool,
  last_job: Option<Instant>,
  next_repaint: Option<Instant>,
  /// keys that came and egui has not been given; keys whose answer is in the build taken this frame
  keys_waiting: Vec<Instant>,
  keys_shown: Vec<Instant>,
  to_free: Vec<egui::TextureId>,
  look: look::Look,
  f: u64,
  stats: Stats,
}

struct App {
  spike: Spike,
  mode: Mode,
  gpu: Option<Gpu>,
}

impl Gpu {
  fn new(window: Arc<Window>, spike: &mut Spike, mode: Mode) -> Gpu {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12); // WGPU_BACKEND=vulkan to compare
    let instance = wgpu::Instance::new(desc);
    let surface = instance.create_surface(window.clone()).expect("a surface");
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), ..Default::default() })).expect("an adapter");
    let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("board"), required_features: features, ..Default::default() })).expect("a device");
    let caps = surface.get_capabilities(&adapter);
    let lum = surface.display_hdr_info(&adapter).luminance.unwrap_or_default();
    let hdr_format = if spike.args.hdr { egui_wgpu::preferred_hdr_framebuffer_format(&caps) } else { None };
    let hdr = hdr_format.is_some();
    let (format, color_space) = match hdr_format {
      Some(f) => (f, wgpu::SurfaceColorSpace::ExtendedSrgbLinear),
      None => (wgpu::TextureFormat::Bgra8UnormSrgb, wgpu::SurfaceColorSpace::Srgb),
    };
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
    let sdr_white = lum.sdr_white_nits.filter(|&n| n > 0.0).unwrap_or(80.0);
    let paper = if hdr { sdr_white / 80.0 } else { 1.0 };
    spike.surface.format = format!("{format:?}");
    spike.surface.color_space = format!("{color_space:?}") + if hdr { " (egui straight in, paper white, the fork)" } else { "" };
    spike.surface.present_mode = format!("{present_mode:?} {:?}{}", adapter.get_info().backend, if spike.args.fullscreen { " fullscreen" } else { "" });
    spike.surface.hdr = hdr;
    spike.surface.display = format!("refresh {:?} mHz, max {:?} nits, full frame {:?}, SDR white {:?}", window.current_monitor().and_then(|m| m.refresh_rate_millihertz()), lum.max_nits, lum.max_full_frame_nits, lum.sdr_white_nits);
    println!("board {}: {} / {} ({}); window {}x{}, scale factor {}", mode.name(), spike.surface.format, spike.surface.color_space, spike.surface.present_mode, size.width, size.height, window.scale_factor());

    let cells = device.create_texture(&wgpu::TextureDescriptor {
      label: Some("cells"),
      size: wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 },
      mip_level_count: 1,
      sample_count: 1,
      dimension: wgpu::TextureDimension::D2,
      // egui samples a texture as sRGB-encoded and decodes it itself: an `*Srgb` texture would be
      // decoded twice, its colours darker and more saturated (egui-wgpu: Rgba8Unorm, not sRGB-aware)
      format: wgpu::TextureFormat::Rgba8Unorm,
      usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
      view_formats: &[],
    });
    let look = look::Look::new(&device, &queue, format, [size.width, size.height], look::Flags::parse(&spike.args.look), &cells);
    let mut renderer = egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions { dithering: !hdr, ..Default::default() });
    renderer.set_paper_white(paper);
    let cells_id = renderer.register_native_texture(&device, &cells.create_view(&Default::default()), wgpu::FilterMode::Nearest);
    let ctx = egui::Context::default();
    ctx.set_visuals(egui::Visuals::dark());
    let state = egui_winit::State::new(ctx.clone(), egui::ViewportId::ROOT, &window, Some(window.scale_factor() as f32), None, Some(device.limits().max_texture_dimension_2d as usize));
    let marks = mode.ours().then(|| Marks::new(&device, format));
    let worker = mode.threaded().then(|| spawn(ctx.clone(), mode.ours(), cells_id));
    Gpu {
      window, surface, device, queue, size, cells, cells_id, ctx, state, renderer, paper, mode,
      prims: Vec::new(), ppp: 1.0, layout: Layout::default(), have: false, marks, worker,
      dirty: true, started_any: false, last_job: None, next_repaint: None,
      keys_waiting: Vec::new(), keys_shown: Vec::new(), to_free: Vec::new(), look, f: 0, stats: Stats::default(),
    }
  }

  /// whether egui builds now
  fn wants_build(&self, now: Instant) -> bool {
    if self.worker.as_ref().is_some_and(|w| w.busy.load(Ordering::Acquire)) {
      return false;
    }
    if !self.started_any {
      return true;
    }
    match self.mode {
      Mode::Inline => true,
      // everything egui shows changes at every frame: stale always, so as often as the cap lets it
      Mode::Inline120 | Mode::Thread => self.dirty || self.last_job.is_none_or(|t| now - t >= CAP),
      // nothing egui shows changes by itself: only input, or egui asking
      Mode::Numbers | Mode::ThreadNumbers => self.dirty || self.next_repaint.is_some_and(|t| now >= t),
    }
  }

  /// a finished build: its textures, its meshes uploaded once, what it says to the window
  fn apply(&mut self, mut b: Built, enc: &mut wgpu::CommandEncoder, spike: &Spike) -> Vec<wgpu::CommandBuffer> {
    for (id, deltas) in &b.textures.set {
      for d in deltas {
        self.renderer.update_texture(&self.device, &self.queue, *id, d);
      }
    }
    let atlas_new = b.textures.set.get(&egui::TextureId::default()).is_some_and(|ds| ds.iter().any(|d| d.pos.is_none()));
    self.state.handle_platform_output(&self.window, b.platform);
    let sd = egui_wgpu::ScreenDescriptor { size_in_pixels: [self.size.width, self.size.height], pixels_per_point: b.ppp };
    let cmds = self.renderer.update_buffers(&self.device, &self.queue, enc, &b.prims, &sd);
    self.prims = b.prims;
    self.ppp = b.ppp;
    self.layout = b.layout;
    self.have = true;
    self.next_repaint = (b.repaint < Duration::from_secs(3600)).then(|| Instant::now() + b.repaint);
    if let Some(m) = &mut self.marks {
      if atlas_new || m.group.is_none() {
        m.bind(&self.device, &self.renderer);
      }
    }
    self.to_free.extend(std::mem::take(&mut b.textures.free));
    self.keys_shown.extend(b.keys);
    if spike.playing() {
      self.stats.build_ms.extend(&b.ms);
      self.stats.applied += 1;
    }
    self.stats.shapes = b.shapes;
    self.stats.vertices = b.vertices;
    cmds
  }

  fn render(&mut self, spike: &mut Spike) {
    let t0 = Instant::now();
    if spike.frame() {
      self.queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &self.cells, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &spike.rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * SIDE), rows_per_image: Some(SIDE) },
        wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 },
      );
    }
    self.f += 1;
    let v = Values { f: self.f, generation: spike.frame.generation };
    let mut enc = self.device.create_command_encoder(&Default::default());
    let mut cmds = Vec::new();
    let now = Instant::now();
    if self.wants_build(now) {
      let raw = self.state.take_egui_input(&self.window);
      let job = Job { raw, values: v, keys: std::mem::take(&mut self.keys_waiting) };
      self.dirty = false;
      self.started_any = true;
      self.last_job = Some(now);
      match &self.worker {
        Some(w) => {
          w.busy.store(true, Ordering::Release);
          w.tx.send(job).expect("the egui thread");
        }
        None => {
          let b = build(&self.ctx, job, self.mode.ours(), self.cells_id);
          cmds.extend(self.apply(b, &mut enc, spike));
        }
      }
    }
    let done = self.worker.as_ref().and_then(|w| w.done.lock().unwrap().take());
    if let Some(b) = done {
      cmds.extend(self.apply(b, &mut enc, spike));
    }
    let size = [self.size.width as f32, self.size.height as f32];
    if self.have {
      if let Some(m) = &mut self.marks {
        m.fill(&self.queue, &self.layout, &v, self.ppp, self.paper, size);
      }
    }
    let t1 = Instant::now();
    let frame = match self.surface.get_current_texture() {
      wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
      other => {
        eprintln!("no surface texture: {other:?}");
        return;
      }
    };
    let t2 = Instant::now();
    let view = frame.texture.create_view(&Default::default());
    let on = self.look.flags.any();
    {
      // with the hologram's passes on, the board goes into their scene first
      let target = if on { &self.look.scene_view } else { &view };
      let mut pass = enc
        .begin_render_pass(&wgpu::RenderPassDescriptor {
          label: Some("board"),
          color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
          timestamp_writes: self.look.board_timestamps(),
          ..Default::default()
        })
        .forget_lifetime();
      if self.have {
        let sd = egui_wgpu::ScreenDescriptor { size_in_pixels: [self.size.width, self.size.height], pixels_per_point: self.ppp };
        self.renderer.render(&mut pass, &self.prims, &sd);
        if let Some(m) = &self.marks {
          m.draw(&mut pass);
        }
      }
    }
    if on {
      let c = self.layout.cells.map_or([0.0; 4], |r| [r.min.x * self.ppp, r.min.y * self.ppp, r.max.x * self.ppp, r.max.y * self.ppp]);
      self.look.run(&mut enc, &self.queue, &view, c, &self.cells, self.paper);
    }
    if spike.playing() {
      self.look.collect(&mut enc);
    }
    cmds.push(enc.finish());
    self.queue.submit(cmds);
    self.look.after_submit();
    let t3 = Instant::now();
    self.window.pre_present_notify();
    self.queue.present(frame);
    for id in self.to_free.drain(..) {
      self.renderer.free_texture(&id);
    }
    let after = Instant::now();
    if spike.in_keys() {
      for k in self.keys_shown.drain(..) {
        self.stats.chrome_ms.push((after - k).as_secs_f64() * 1e3);
      }
    } else {
      self.keys_shown.clear();
    }
    if spike.playing() {
      self.stats.work_ms.push(((t1 - t0) + (t3 - t2)).as_secs_f64() * 1e3);
      self.stats.play = Some((self.stats.play.map_or(after, |p| p.0), after));
    }
  }

  /// what this window adds to the spike's log
  fn report(&self, spike: &Spike) {
    let s = &self.stats;
    let secs = s.play.map_or(0.0, |(a, b)| (b - a).as_secs_f64()).max(1e-9);
    let where_ = if self.mode.threaded() { "on egui's own thread" } else { "on the frame's thread" };
    let ours = match &self.marks {
      Some(m) => format!("; ours a frame: {} numbers, {} glyph and bar quads, {} line vertices", m.numbers, m.q.len(), m.l.len()),
      None => String::new(),
    };
    let mut t = String::new();
    t += &format!("board: --ui {}; window {}x{} px, {} px a point; egui's last build {} shapes, {} vertices{ours}\n", self.mode.name(), self.size.width, self.size.height, self.ppp, s.shapes, s.vertices);
    t += &format!("egui builds while playing: {} ({:.1} a second), each (build and tessellate) ms median {:.3}, p99 {:.3}, worst {:.3}, {where_}: {:.3} of a core\n",
      s.build_ms.len(), s.build_ms.len() as f64 / secs, pct(&s.build_ms, 0.5), pct(&s.build_ms, 0.99), max(&s.build_ms), s.build_ms.iter().sum::<f64>() / 1e3 / secs);
    t += &format!("the frame thread's own work (not its waits for the display) ms: median {:.3}, p99 {:.3}, worst {:.3}; frames that took a new build: {} of {}\n",
      pct(&s.work_ms, 0.5), pct(&s.work_ms, 0.99), max(&s.work_ms), s.applied, s.work_ms.len());
    t += &format!("keys: key to the first frame presented with egui's answer to it ms: median {:.2}, p99 {:.2}, worst {:.2} ({} keys)\n",
      pct(&s.chrome_ms, 0.5), pct(&s.chrome_ms, 0.99), max(&s.chrome_ms), s.chrome_ms.len());
    let lt = &self.look.times;
    let col = |i: usize| lt.iter().map(|t| t[i]).collect::<Vec<f64>>();
    let gpu: Vec<String> = ["board", "sparks", "dust", "glow", "plates", "composite", "all"].iter().enumerate().map(|(i, n)| format!("{n} {:.3} / {:.3}", pct(&col(i), 0.5), pct(&col(i), 0.99))).collect();
    t += &format!("look: {} at {}x{}; GPU ms a frame, median / p99, from {} frames: {}\n", self.look.flags.name(), self.size.width, self.size.height, lt.len(), gpu.join(", "));
    let lookf = dir_look();
    let new = !lookf.exists();
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&lookf) {
      if new {
        let _ = writeln!(f, "look\tpresent\twidth\theight\tframes\tfps\tover_3ms_pct\tframe_p99_ms\tboard_ms\tsparks_ms\tdust_ms\tglow_ms\tplates_ms\tcomposite_ms\tgpu_all_ms\tgpu_all_p99_ms");
      }
      let (fps, over, p99) = spike.frame_summary();
      let _ = writeln!(f, "{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}",
        self.look.flags.name(), spike.surface.present_mode, self.size.width, self.size.height, lt.len(), fps, over, p99,
        pct(&col(0), 0.5), pct(&col(1), 0.5), pct(&col(2), 0.5), pct(&col(3), 0.5), pct(&col(4), 0.5), pct(&col(5), 0.5), pct(&col(6), 0.5), pct(&col(6), 0.99));
    }
    print!("{t}");
    let dir = root().join("research/logs").join(date());
    if let Some(Ok(mut f)) = spike.summary.as_ref().map(|p| std::fs::OpenOptions::new().append(true).open(p)) {
      let _ = f.write_all(t.as_bytes());
    }
    let tsv = dir.join("spike-board.tsv");
    let new = !tsv.exists();
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&tsv) {
      if new {
        let _ = writeln!(f, "ui\tpresent\twidth\theight\tshapes\tvertices\tbuilds\tbuilds_per_s\tbuild_median_ms\tbuild_p99_ms\tbuild_max_ms\tbuild_cores\twork_median_ms\twork_p99_ms\twork_max_ms\tframes_with_build\tframes\tchrome_median_ms\tchrome_p99_ms\tchrome_max_ms\tchrome_keys");
      }
      let _ = writeln!(f, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{}",
        self.mode.name(), spike.surface.present_mode, self.size.width, self.size.height, s.shapes, s.vertices, s.build_ms.len(), s.build_ms.len() as f64 / secs,
        pct(&s.build_ms, 0.5), pct(&s.build_ms, 0.99), max(&s.build_ms), s.build_ms.iter().sum::<f64>() / 1e3 / secs,
        pct(&s.work_ms, 0.5), pct(&s.work_ms, 0.99), max(&s.work_ms), s.applied, s.work_ms.len(),
        pct(&s.chrome_ms, 0.5), pct(&s.chrome_ms, 0.99), max(&s.chrome_ms), s.chrome_ms.len());
    }
  }
}

fn dir_look() -> std::path::PathBuf {
  root().join("research/logs").join(date()).join("look.tsv")
}

fn pct(v: &[f64], q: f64) -> f64 {
  if v.is_empty() {
    return 0.0;
  }
  let mut s = v.to_vec();
  s.sort_by(|a, b| a.partial_cmp(b).unwrap());
  s[((s.len() - 1) as f64 * q).round() as usize]
}

fn max(v: &[f64]) -> f64 {
  v.iter().copied().fold(0.0, f64::max)
}

impl ApplicationHandler for App {
  fn resumed(&mut self, el: &ActiveEventLoop) {
    if self.gpu.is_some() {
      return;
    }
    // the size of the main window's drawing, as far as the display allows
    let (w, h) = self.spike.args.size.unwrap_or_else(|| el.primary_monitor().map_or((2400, 1300), |m| (m.size().width.saturating_sub(160).min(2400), m.size().height.saturating_sub(140).min(1300))));
    let title = format!("GHL spike: egui board ({})", self.mode.name());
    let fullscreen = self.spike.args.fullscreen.then_some(winit::window::Fullscreen::Borderless(None));
    let window = Arc::new(el.create_window(Window::default_attributes().with_title(title).with_inner_size(PhysicalSize::new(w, h)).with_resizable(false).with_fullscreen(fullscreen)).expect("a window"));
    if let Ok(hd) = window.window_handle() {
      if let RawWindowHandle::Win32(wh) = hd.as_raw() {
        self.spike.set_hwnd(wh.hwnd.get());
      }
    }
    self.gpu = Some(Gpu::new(window.clone(), &mut self.spike, self.mode));
    window.request_redraw();
  }

  fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
    let Some(gpu) = self.gpu.as_mut() else { return };
    // egui-winit asks a repaint for every RedrawRequested too: that is our own frame, not input
    if gpu.state.on_window_event(&gpu.window, &event).repaint && !matches!(event, WindowEvent::RedrawRequested) {
      gpu.dirty = true;
    }
    match event {
      WindowEvent::CloseRequested => el.exit(),
      WindowEvent::Focused(f) => self.spike.note(if f { "focused" } else { "lost the focus" }),
      WindowEvent::Occluded(o) => self.spike.note(if o { "covered" } else { "uncovered" }),
      // the key goes to its command here, in the event loop; egui was given it above
      WindowEvent::KeyboardInput { event: k, .. } if k.state == ElementState::Pressed && !k.repeat && k.physical_key == PhysicalKey::Code(KeyCode::Period) => {
        self.spike.on_key();
        gpu.keys_waiting.push(Instant::now());
      }
      WindowEvent::RedrawRequested => {
        gpu.render(&mut self.spike);
        if !self.spike.presented() {
          gpu.report(&self.spike);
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
  let mode = Mode::parse(&spike_common::args().ui);
  let el = EventLoop::new().expect("an event loop");
  el.set_control_flow(ControlFlow::Wait); // a frame comes from request_redraw
  let mut app = App { spike: Spike::new(&format!("egui-board-{}", mode.name())), mode, gpu: None };
  el.run_app(&mut app).expect("the event loop");
}
