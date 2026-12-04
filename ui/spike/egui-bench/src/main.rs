//! egui's own cost per frame, with no window and no GPU: the UI built (`run_ui`) and tessellated,
//! on one thread, as a frame of a 500 Hz display would ask for it (a budget of 2 ms for everything).
//! Three sizes:
//!
//! * `spike`: what the spike window holds (six lines of readout, a chart of 200 bars, an image);
//! * `window`: about what the main window's drawing holds (ui/spec.html, The main window, drawn):
//!   12 panels, each a head, ten named numbers, a line of 512 points and 128 bars; a table of 40
//!   rows; 60 tool buttons; a console of 49 lamps; a large readout. About 70 numbers change every
//!   frame, as a running universe makes them;
//! * `heavy`: the window three times over, for a board full of visuals.
//!
//!     cargo run --release -p spike-egui-bench
use std::time::Instant;

use egui::{pos2, vec2, Color32, Pos2, Rect, Stroke};

fn panel(ui: &mut egui::Ui, k: usize, f: u64) {
  ui.label(egui::RichText::new(format!("Panel {k}")).size(15.0).color(Color32::from_rgb(220, 235, 242)));
  egui::Grid::new(("kv", k)).num_columns(2).show(ui, |ui| {
    for i in 0..10 {
      ui.label(format!("reading {i}"));
      // half the numbers change every frame
      ui.label(if i % 2 == 0 { format!("{}", (f * 7 + i as u64 * 13) % 100_000) } else { format!("{}", i * 1000) });
      ui.end_row();
    }
  });
  let (r, p) = ui.allocate_painter(vec2(420.0, 120.0), egui::Sense::hover());
  let r = r.rect;
  let pts: Vec<Pos2> = (0..512).map(|i| pos2(r.left() + i as f32 * r.width() / 511.0, r.center().y + ((i as f32 + f as f32) * 0.07).sin() * 40.0)).collect();
  p.add(egui::Shape::line(pts, Stroke::new(1.5, Color32::from_rgb(108, 141, 224))));
  for i in 0..128 {
    let h = 4.0 + ((i * 37 + f as usize) % 50) as f32;
    p.rect_filled(Rect::from_min_size(pos2(r.left() + i as f32 * 3.0, r.bottom() - h), vec2(2.0, h)), 0.0, Color32::from_rgb(198, 219, 224));
  }
}

fn window(ui: &mut egui::Ui, f: u64, copies: usize) {
  ui.label(egui::RichText::new(format!("{}", 20_480 + f)).size(100.0));
  ui.horizontal_wrapped(|ui| {
    for i in 0..60 {
      let _ = ui.button(format!("tool {i}"));
    }
  });
  for c in 0..copies {
    ui.horizontal_wrapped(|ui| {
      for k in 0..12 {
        egui::Frame::group(ui.style()).show(ui, |ui| {
          ui.set_width(440.0);
          ui.vertical(|ui| panel(ui, c * 12 + k, f));
        });
      }
    });
    egui::Grid::new(("table", c)).striped(true).num_columns(5).show(ui, |ui| {
      for row in 0..40 {
        for col in 0..5 {
          ui.label(if col == 4 { format!("{}", (f + row) % 977) } else { format!("cell {row}.{col}") });
        }
        ui.end_row();
      }
    });
    let (r, p) = ui.allocate_painter(vec2(300.0, 300.0), egui::Sense::hover());
    for i in 0..49 {
      let c = pos2(r.rect.left() + 20.0 + (i % 7) as f32 * 40.0, r.rect.top() + 20.0 + (i / 7) as f32 * 40.0);
      p.circle(c, 16.0, Color32::from_rgb(30, 40, 60), Stroke::new(1.0, Color32::from_rgb(198, 219, 224)));
    }
  }
}

fn spike(ui: &mut egui::Ui, f: u64) {
  ui.horizontal_top(|ui| {
    let (r, p) = ui.allocate_painter(vec2(512.0, 512.0), egui::Sense::hover());
    p.rect_filled(r.rect, 0.0, Color32::BLACK);
    ui.vertical(|ui| {
      ui.label(egui::RichText::new(format!("generation {}", 20_480 + f)).size(26.0));
      for i in 0..5 {
        ui.label(format!("line {i}: {}", f * 31 % 9973));
      }
      let (r, p) = ui.allocate_painter(vec2(400.0, 160.0), egui::Sense::hover());
      for i in 0..200 {
        let h = 4.0 + ((i * 37 + f as usize) % 80) as f32;
        p.rect_filled(Rect::from_min_size(pos2(r.rect.left() + i as f32 * 2.0, r.rect.bottom() - h), vec2(1.0, h)), 0.0, Color32::LIGHT_BLUE);
      }
    });
  });
}

fn pct(v: &mut [f64], q: f64) -> f64 {
  v.sort_by(|a, b| a.partial_cmp(b).unwrap());
  v[((v.len() - 1) as f64 * q).round() as usize]
}

fn main() {
  for (name, n) in [("spike", 0usize), ("window", 1), ("heavy", 3)] {
    let ctx = egui::Context::default();
    let input = |_: u64| egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(2560.0, 1440.0))), ..Default::default() };
    let (mut ui_ms, mut tess_ms) = (Vec::new(), Vec::new());
    let (mut shapes, mut verts) = (0, 0);
    for f in 0..1100u64 {
      let t0 = Instant::now();
      let out = ctx.run_ui(input(f), |ui| {
        egui::ScrollArea::both().show(ui, |ui| if n == 0 { spike(ui, f) } else { window(ui, f, n) });
      });
      let t1 = Instant::now();
      shapes = out.shapes.len();
      let prims = ctx.tessellate(out.shapes, out.pixels_per_point);
      let t2 = Instant::now();
      verts = prims.iter().map(|p| if let egui::epaint::Primitive::Mesh(m) = &p.primitive { m.vertices.len() } else { 0 }).sum();
      if f >= 100 {
        ui_ms.push((t1 - t0).as_secs_f64() * 1e3);
        tess_ms.push((t2 - t1).as_secs_f64() * 1e3);
      }
    }
    let sum: Vec<f64> = ui_ms.iter().zip(&tess_ms).map(|(a, b)| a + b).collect();
    let (mut u, mut t, mut s) = (ui_ms, tess_ms, sum);
    println!("{name:7} shapes {shapes:6}, vertices {verts:7}: build median {:.3} ms, p99 {:.3}; tessellate median {:.3}, p99 {:.3}; both median {:.3}, p99 {:.3} ms",
      pct(&mut u, 0.5), pct(&mut u, 0.99), pct(&mut t, 0.5), pct(&mut t, 0.99), pct(&mut s, 0.5), pct(&mut s, 0.99));
  }
}
