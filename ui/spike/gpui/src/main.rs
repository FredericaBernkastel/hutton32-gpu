//! The spike window in GPUI 0.2.2 (crates.io), as it is on Windows: GPUI's own Direct3D 11
//! renderer, a swapchain of B8G8R8A8_UNORM, flip-sequential, frames paced by a thread that waits
//! on DwmFlush. The wgpu renderer of Zed's tree (`gpui_wgpu`) serves Linux and the web, not
//! Windows, and is not published: on Windows GPUI does not run on wgpu.
//!
//!     cargo run --release -p spike-gpui -- [--seconds S] [--keys N]
//!
//! The counter's cells are an image made anew for every new frame (a `RenderImage`, BGRA, which
//! GPUI puts in its atlas; the one before is dropped); the readout is text; the chart a canvas
//! painted bar by bar. GPUI says nothing when a frame is presented: the time stamp is taken when
//! the view renders, and the frame is laid out, painted and presented after it in the same tick.
//! There is no present mode to choose and no HDR: `--present` and `--sdr` are ignored.

use std::sync::Arc;

use gpui::{
  canvas, div, fill, img, point, prelude::*, px, rgb, size, App, Application, Bounds, Context, FocusHandle, KeyDownEvent, Pixels, RenderImage, Window, WindowBounds, WindowOptions,
};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use spike_common::{Spike, CHART, SIDE};

struct Spiked {
  spike: Spike,
  focus: FocusHandle,
  image: Option<Arc<RenderImage>>,
  bgra: Vec<u8>,
}

impl Spiked {
  /// the newest frame's cells as an image GPUI can draw (BGRA); the image before goes out of the atlas
  fn image(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Arc<RenderImage> {
    if self.spike.frame() || self.image.is_none() {
      for (o, i) in self.bgra.chunks_exact_mut(4).zip(self.spike.rgba.chunks_exact(4)) {
        o.copy_from_slice(&[i[2], i[1], i[0], i[3]]);
      }
      let buf = image::RgbaImage::from_raw(SIDE, SIDE, self.bgra.clone()).expect("an image");
      let new = Arc::new(RenderImage::new(smallvec::smallvec![image::Frame::new(buf)]));
      if let Some(old) = self.image.replace(new) {
        cx.drop_image(old, Some(window));
      }
    }
    self.image.clone().unwrap()
  }
}

impl Render for Spiked {
  fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
    let s = window.scale_factor();
    let image = self.image(window, cx);
    let lines = self.spike.readout();
    let chart: Vec<f32> = self.spike.chart.iter().copied().collect();
    // GPUI says nothing when the frame goes out: it is laid out, painted and presented after this
    if !self.spike.presented() {
      cx.quit();
    }
    window.request_animation_frame();
    let d = |p: f32| px(p / s);
    div()
      .track_focus(&self.focus)
      .on_key_down(cx.listener(|this, e: &KeyDownEvent, _, _| {
        if e.keystroke.key == "." && !e.is_held {
          this.spike.on_key();
        }
      }))
      .size_full()
      .bg(rgb(0x010203))
      .p(d(16.0))
      .flex()
      .flex_row()
      .gap(d(16.0))
      .child(img(image).w(d(SIDE as f32)).h(d(SIDE as f32)))
      .child(
        div()
          .flex()
          .flex_col()
          .gap(d(6.0))
          .children(lines.into_iter().enumerate().map(move |(i, l)| div().text_size(d(if i == 0 { 26.0 } else { 13.0 })).text_color(rgb(if i == 0 { 0xEBF2F5 } else { 0xAABEC8 })).child(l)))
          .child(
            canvas(
              |_, _, _| {},
              move |b: Bounds<Pixels>, _, window, _| {
                window.paint_quad(fill(b, rgb(0x0A0E14)));
                let (w, h) = (b.size.width, b.size.height);
                for ms in [2.0f32, 4.0, 6.0] {
                  let y = b.origin.y + h - h * (ms / 8.0);
                  window.paint_quad(fill(Bounds::new(point(b.origin.x, y), size(w, px(1.0 / s))), rgb(0x28374A)));
                }
                let n = chart.len();
                let bw = w / (CHART as f32);
                for (i, &ms) in chart.iter().enumerate() {
                  let bh = (h * (ms / 8.0).min(1.0)).max(px(1.0 / s));
                  let x = b.origin.x + bw * ((CHART - n + i) as f32);
                  window.paint_quad(fill(Bounds::new(point(x, b.origin.y + h - bh), size(bw * 0.5, bh)), rgb(if ms > 3.0 { 0xDA8B64 } else { 0x6C8DE0 })));
                }
              },
            )
            .w(d(2.0 * CHART as f32))
            .h(d(160.0)),
          ),
      )
  }
}

fn main() {
  let mut spike = Spike::new("gpui");
  spike.surface.format = "B8G8R8A8_UNORM (GPUI's Direct3D 11 renderer)".into();
  spike.surface.color_space = "sRGB, fixed".into();
  spike.surface.present_mode = "FlipSequential, DwmFlush-paced".into();
  spike.surface.display = "not asked: GPUI has no HDR path".into();
  Application::new().run(move |cx: &mut App| {
    let mut spike = Some(spike);
    cx.open_window(
      WindowOptions { window_bounds: Some(WindowBounds::centered(size(px(1000.0), px(560.0)), cx)), ..Default::default() },
      |window, cx| {
        let s = window.scale_factor();
        window.resize(size(px((16 + SIDE + 16 + 440 + 16) as f32 / s), px((16 + SIDE + 16) as f32 / s)));
        let mut spike = spike.take().unwrap();
        if let Ok(h) = HasWindowHandle::window_handle(window) {
          if let RawWindowHandle::Win32(w) = h.as_raw() {
            spike.set_hwnd(w.hwnd.get());
          }
        }
        println!("surface: {} / {} ({}); scale factor {s}", spike.surface.format, spike.surface.color_space, spike.surface.present_mode);
        cx.new(|cx| {
          let focus = cx.focus_handle();
          window.focus(&focus);
          Spiked { spike, focus, image: None, bgra: vec![0; (SIDE * SIDE * 4) as usize] }
        })
      },
    )
    .expect("a window");
    cx.activate(true);
  });
}
