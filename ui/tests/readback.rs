//! A frame rendered off screen and read back (ui/spec.html, How it is built and held: the
//! instruments): every pixel of the viewport against the universe's own cells.

mod common;

use std::time::Duration;

use common::{e2e::*, *};
use ghl::Rect;
use ghl_ui::app::{palette_of, Command};

/// The pixels where no chrome lies over the universe, every seventh.
fn sample(app: &ghl_ui::app::App) -> Vec<(u32, u32)> {
  let s = app.scale;
  let f = app.layout.free.shrink(4.0);
  let mut v = Vec::new();
  let (x0, y0, x1, y1) = ((f.min.x * s) as u32, (f.min.y * s) as u32, (f.max.x * s) as u32, (f.max.y * s) as u32);
  for y in (y0..y1).step_by(7) {
    for x in (x0..x1).step_by(7) {
      v.push((x, y));
    }
  }
  v
}

fn check(device_frames: bool) {
  let (mut h, rs) = harness(app());
  if device_frames {
    let ctx = ghl::GpuContext::from_device(rs.device.clone(), rs.queue.clone(), rs.adapter.get_info());
    h.state().app.session.set_frame_device(Some(ctx));
  }
  // a hundred generations on, paused
  h.state_mut().app.apply(Command::value("run.step-n", "100"));
  {
    let w = h.state_mut();
    let (pw, ph) = w.app.viewport_px();
    let want = w.app.view.placed(pw, ph).view;
    wait(&mut w.app, Duration::from_secs(10), |a, f| a.long.is_none() && f.generation == 100 && f.view == want && f.gpu.is_some() == device_frames)
      .expect("the frame of generation 100");
  }
  h.run_steps(3);
  prepare(&mut h, &rs);
  let img = h.render().expect("a render");
  let a = &h.state().app;
  let f = a.session.frame();
  assert_eq!(f.gpu.is_some(), device_frames, "the frame was made where it was asked");
  let (pw, ph) = a.viewport_px();
  let p = a.view.placed(pw, ph);
  let v = f.view;
  let rect = Rect::new(v.x, v.y, v.w as u64, v.h as u64);
  let states = a.session.with(move |u| {
    let mut out = vec![0u8; (rect.w * rect.h) as usize];
    u.read_region(rect, &mut out);
    out
  });
  let palette = palette_of(&a.doc.rule);
  let mut checked = 0;
  for (x, y) in sample(a) {
    let i = ((x as f64 + 0.5 - p.px0) / p.cell_px).floor();
    let j = ((y as f64 + 0.5 - p.py0) / p.cell_px).floor();
    if i < 0.0 || j < 0.0 || i >= v.w as f64 || j >= v.h as f64 {
      continue;
    }
    let s = states[j as usize * v.w as usize + i as usize];
    let want = palette[s as usize];
    let got = img.get_pixel(x, y).0;
    for c in 0..3 {
      assert!(
        (got[c] as i32 - want[c] as i32).abs() <= 2,
        "pixel {x},{y}: cell {i},{j} of state {s} is {want:?}, drawn {got:?} ({})",
        if device_frames { "frames on the device" } else { "frames cut on the host" }
      );
    }
    checked += 1;
  }
  assert!(checked > 10_000, "enough of the viewport was read: {checked} pixels");
}

/// spec: view.cells
#[test]
fn every_pixel_has_its_cells_colour_from_frames_cut_on_the_host() {
  check(false);
}

/// spec: view.cells
#[test]
fn every_pixel_has_its_cells_colour_from_frames_made_on_the_device() {
  check(true);
}
