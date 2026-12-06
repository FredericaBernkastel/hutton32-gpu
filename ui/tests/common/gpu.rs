//! The universe drawn off screen and read back: the program's own cells' pipeline, into a target
//! of a format the test chooses (scRGB half floats, as an HDR swapchain has them, or 8-bit
//! sRGB), at times the test chooses.
#![allow(dead_code, reason = "each test file uses a part of these helpers")]

use std::sync::Arc;

use egui::vec2;
use ghl_ui::{
  app::{self, App},
  compose::gpu::{Live, Resources},
};

/// A device, the program's drawing on it, and a target to read back.
pub struct Offscreen {
  pub device: wgpu::Device,
  pub queue: wgpu::Queue,
  pub res: Resources,
  pub format: wgpu::TextureFormat,
  target: wgpu::Texture,
  pub size: [u32; 2],
}

/// A frame read back: linear values for a float target, 0 to 255 for an 8-bit one.
pub struct Picture {
  pub w: u32,
  pub h: u32,
  pub px: Vec<[f32; 4]>,
}

impl Picture {
  pub fn at(&self, x: u32, y: u32) -> [f32; 4] {
    self.px[(y * self.w + x) as usize]
  }
  /// The value at a pixel in nits, for a scRGB target (1.0 = 80 nits): the strongest primary.
  pub fn nits(&self, x: u32, y: u32) -> f32 {
    let c = self.at(x, y);
    c[0].max(c[1]).max(c[2]) * 80.0
  }
}

fn f16(b: u16) -> f32 {
  let (s, e, m) = (b >> 15, ((b >> 10) & 31) as i32, (b & 1023) as f32);
  let v = if e == 0 {
    m * 2f32.powi(-24)
  } else if e == 31 {
    f32::INFINITY
  } else {
    (1.0 + m / 1024.0) * 2f32.powi(e - 15)
  };
  if s == 1 {
    -v
  } else {
    v
  }
}

impl Offscreen {
  /// A target of the app's viewport size, in `format`.
  pub fn new(app: &App, format: wgpu::TextureFormat) -> Offscreen {
    let rs = egui_kittest::wgpu::create_render_state(egui_kittest::wgpu::default_wgpu_setup(), egui_wgpu::RendererOptions::PREDICTABLE);
    rs.device.set_device_lost_callback(|r, m| eprintln!("the test's device was lost: {r:?}: {m}"));
    let (w, h) = app.viewport_px();
    let size = [w as u32, h as u32];
    let target = rs.device.create_texture(&wgpu::TextureDescriptor {
      label: Some("off screen"),
      size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
      mip_level_count: 1,
      sample_count: 1,
      dimension: wgpu::TextureDimension::D2,
      format,
      usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
      view_formats: &[],
    });
    let res = Resources::new(&rs.device, format, 1.0);
    Offscreen { device: rs.device.clone(), queue: rs.queue.clone(), res, format, target, size }
  }

  /// The app's newest frame drawn at the app's time, read back.
  pub fn render(&mut self, app: &mut App) -> Picture {
    let frame = app.session.frame();
    self.render_frame(app, frame)
  }

  /// A frame of the app's session drawn at the app's time, read back.
  pub fn render_frame(&mut self, app: &mut App, frame: Arc<ghl::live::Frame>) -> Picture {
    let st = app.session.status();
    let (pw, ph) = app.viewport_px();
    let gain = app.update_gain(&frame);
    let light = app.lighting(gain);
    let placed = app.view.placed(pw, ph);
    let icons = app.icons_for(placed.cell_px).map(Arc::new);
    let live = Live { frame: frame.clone(), placed, palette: Arc::new(app::palette_of(&app.doc.rule)), light, icons, dynamic: app.dynamic(&frame, &st) };
    self.res.upload(&self.device, &self.queue, &live, self.size, 1.0);
    let mut enc = self.device.create_command_encoder(&Default::default());
    self.res.encode(&mut enc);
    let view = self.target.create_view(&Default::default());
    {
      let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("off screen"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
          view: &view,
          depth_slice: None,
          resolve_target: None,
          ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
      });
      self.res.draw(&mut pass, self.size);
    }
    let px = self.format.block_copy_size(None).expect("a plain format");
    let row = (self.size[0] * px).div_ceil(256) * 256;
    let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("read back"),
      size: (row * self.size[1]) as u64,
      usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
      mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
      wgpu::TexelCopyTextureInfo { texture: &self.target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
      wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(self.size[1]) } },
      wgpu::Extent3d { width: self.size[0], height: self.size[1], depth_or_array_layers: 1 },
    );
    self.queue.submit([enc.finish()]);
    self.res.after_submit();
    buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    let data = buf.slice(..).get_mapped_range().expect("the read back maps");
    let float = self.format == wgpu::TextureFormat::Rgba16Float;
    let mut out = Vec::with_capacity((self.size[0] * self.size[1]) as usize);
    for y in 0..self.size[1] {
      for x in 0..self.size[0] {
        let o = (y * row + x * px) as usize;
        if float {
          let c = |k: usize| f16(u16::from_le_bytes([data[o + 2 * k], data[o + 2 * k + 1]]));
          out.push([c(0), c(1), c(2), c(3)]);
        } else {
          out.push([data[o] as f32, data[o + 1] as f32, data[o + 2] as f32, data[o + 3] as f32]);
        }
      }
    }
    drop(data);
    buf.unmap();
    Picture { w: self.size[0], h: self.size[1], px: out }
  }
}

/// An app of `w × h` points on the host's engines, with a pattern of its own, and the display in
/// HDR at a peak of 1000 nits with an SDR white of 200 (the levels of The look).
pub fn hdr_app(pattern: &std::path::Path, w: f32, h: f32) -> App {
  let mut a = App::new(app::AppConfig { open: Some(pattern.to_path_buf()), size: vec2(w, h), engines: ghl::Config::cpu(), settings: super::settings(), ..Default::default() });
  a.apply(app::Command::Display(app::light::Display::hdr(1000.0, 200.0)));
  a
}
