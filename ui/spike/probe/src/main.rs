//! What phase 0's research asks of the platform (ui/spec.html, `hdr-surface` and `present-500`),
//! answered from one window: on DX12 and on Vulkan, every format the surface offers with the colour
//! spaces it can present in (scRGB is Rgba16Float in extended linear sRGB, HDR10 is Rgb10a2Unorm in
//! BT.2100 PQ), the present modes, and the display's HDR range as wgpu reads it; and every display
//! with its mode and refresh rate as winit reads them, and the one the window is on.
//!
//!     cargo run --release -p spike-probe
//!
//! It prints and writes `research/logs/<date>/spike/probe.txt`.

use std::{fmt::Write as _, sync::Arc};

use spike_common::{date, root};

use winit::{
  application::ApplicationHandler,
  dpi::PhysicalSize,
  event::WindowEvent,
  event_loop::{ActiveEventLoop, EventLoop},
  window::{Window, WindowId},
};

#[derive(Default)]
struct App {
  done: bool,
}

fn probe(window: &Arc<Window>, el: &ActiveEventLoop) -> String {
  let mut s = String::new();
  let _ = writeln!(s, "displays (winit):");
  for m in el.available_monitors() {
    let _ = writeln!(s, "  {:?}: {}x{} at {:?}, scale {}, refresh {:?} mHz; video modes up to {:?} mHz",
      m.name(), m.size().width, m.size().height, m.position(), m.scale_factor(), m.refresh_rate_millihertz(),
      m.video_modes().map(|v| v.refresh_rate_millihertz()).max());
  }
  let _ = writeln!(s, "  the window's: {:?}, refresh {:?} mHz", window.current_monitor().and_then(|m| m.name()), window.current_monitor().and_then(|m| m.refresh_rate_millihertz()));
  for (name, backends) in [("DX12", wgpu::Backends::DX12), ("Vulkan", wgpu::Backends::VULKAN)] {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);
    let surface = match instance.create_surface(window.clone()) {
      Ok(x) => x,
      Err(e) => {
        let _ = writeln!(s, "{name}: no surface: {e}");
        continue;
      }
    };
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), ..Default::default() })) else {
      let _ = writeln!(s, "{name}: no adapter");
      continue;
    };
    let info = adapter.get_info();
    let caps = surface.get_capabilities(&adapter);
    let hdr = surface.display_hdr_info(&adapter);
    let _ = writeln!(s, "{name}: {} (driver {} {})", info.name, info.driver, info.driver_info);
    let _ = writeln!(s, "  present modes {:?}; alpha {:?}", caps.present_modes, caps.alpha_modes);
    let _ = writeln!(s, "  display HDR info: {hdr:?}");
    for f in &caps.formats {
      let _ = writeln!(s, "  {f:?}: colour spaces {:?}", caps.color_spaces(*f));
    }
    let scrgb = caps.color_spaces(wgpu::TextureFormat::Rgba16Float).contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR);
    let hdr10 = caps.color_spaces(wgpu::TextureFormat::Rgb10a2Unorm).contains(wgpu::SurfaceColorSpaces::BT2100_PQ);
    let _ = writeln!(s, "  scRGB (Rgba16Float, extended linear sRGB): {}; HDR10 (Rgb10a2Unorm, BT.2100 PQ): {}", if scrgb { "yes" } else { "no" }, if hdr10 { "yes" } else { "no" });
  }
  s
}

impl ApplicationHandler for App {
  fn resumed(&mut self, el: &ActiveEventLoop) {
    if self.done {
      return;
    }
    self.done = true;
    let window = Arc::new(el.create_window(Window::default_attributes().with_title("GHL spike: probe").with_inner_size(PhysicalSize::new(320, 200))).expect("a window"));
    let s = probe(&window, el);
    print!("{s}");
    let dir = root().join("research/logs").join(date()).join("spike");
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("probe.txt"), &s);
    el.exit();
  }

  fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
    if let WindowEvent::CloseRequested = event {
      el.exit();
    }
  }
}

fn main() {
  let el = EventLoop::new().expect("an event loop");
  let mut app = App::default();
  el.run_app(&mut app).expect("the event loop");
}
