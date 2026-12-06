//! Scale and antialiasing (ui/spec.html): what a pixel shows at every scale, read back from the
//! frame in linear light (8-bit sRGB would round the half-greys).

mod common;

use common::{gpu::*, *};
use egui::vec2;
use ghl_ui::app::{App, AppConfig, Command, PointerCmd, Scale, ViewState};

const F16: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// An app of `w × h` points with a pattern of its own, on the host's engines, without HDR: paper
/// white is 1.0 in the target.
fn sized(path: std::path::PathBuf, w: f32, h: f32) -> App {
  App::new(AppConfig { open: Some(path), size: vec2(w, h), engines: ghl::Config::cpu(), settings: settings(), ..Default::default() })
}

fn view(app: &mut App, scale: Scale, cx: i64, cy: i64) {
  app.view = ViewState::centred(cx, cy, scale);
  app.send_view();
  settle(app);
}

/// A checkerboard of 2^16 cells a side, as a macrocell: an 8 × 8 leaf, and a node of four of the
/// one below at every level up to 16.
fn checkerboard() -> std::path::PathBuf {
  let mut s = String::from("[M2] (ghl-ui tests)\n#R B3/S23\n");
  for r in 0..8 {
    s.push_str(if r % 2 == 0 { "*.*.*.*." } else { ".*.*.*.*" });
    s.push('$');
  }
  s.push('\n');
  for k in 4..=16 {
    let c = k - 3;
    s.push_str(&format!("{k} {c} {c} {c} {c}\n"));
  }
  scratch("checkerboard.mc", s.as_bytes())
}

/// spec: scale.density
#[test]
fn a_checkerboard_at_a_pixel_for_64_cells_a_side_is_an_even_half_grey_at_every_pan_offset() {
  let mut app = sized(checkerboard(), 640.0, 360.0);
  let b = app.session.with(|u| u.bounding_box()).expect("a checkerboard");
  assert_eq!((b.w, b.h), (65536, 65536));
  let (cx, cy) = (b.x + 32768, b.y + 32768);
  view(&mut app, Scale::Cells(6), cx, cy);
  let mut off = Offscreen::new(&app, F16);
  // a cell at a time across a block, and a few fractions of a pixel, both ways
  for k in 0..70 {
    if k > 0 {
      if k % 7 == 0 {
        app.view.pan_px(0.37, 0.21);
      } else {
        app.view.pan_cells(1, if k % 3 == 0 { 1 } else { 0 });
      }
      app.send_view();
      settle(&mut app);
    }
    let pic = off.render(&mut app);
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for y in 2..pic.h - 2 {
      for x in 2..pic.w - 2 {
        let c = pic.at(x, y);
        lo = lo.min(c[0].min(c[1]).min(c[2]));
        hi = hi.max(c[0].max(c[1]).max(c[2]));
      }
    }
    assert!((lo - 0.5).abs() < 0.001 && (hi - 0.5).abs() < 0.001, "at offset {k}: between {lo} and {hi}, not an even half of paper white");
  }
  assert_eq!(app.gain, 0, "half its cells live: no gain");
}

/// spec: scale.steady
#[test]
fn a_pan_by_one_pixel_of_a_zoomed_out_view_only_moves_the_picture() {
  let mut app = sized(research("hutton32b/hutton32b_8bit_counter.rle"), 640.0, 360.0);
  for k in [1u32, 3] {
    view(&mut app, Scale::Cells(k), 95, 98);
    let mut off = Offscreen::new(&app, F16);
    let a = off.render(&mut app);
    app.view.pan_px(1.0, 0.0);
    app.send_view();
    settle(&mut app);
    let b = off.render(&mut app);
    for y in 0..a.h {
      for x in 0..a.w - 1 {
        assert_eq!(b.at(x, y), a.at(x + 1, y), "at 2^{k} cells a pixel, pixel {x},{y} is its right neighbour's of before");
      }
    }
  }
}

/// spec: scale.any
#[test]
fn between_two_powers_of_two_a_pixel_is_the_mean_of_what_it_covers() {
  let mut app = sized(research("hutton32b/hutton32b_8bit_counter.rle"), 640.0, 360.0);
  app.apply(Command::value("file.soup", "256 B3/S23 7"));
  settle(&mut app);
  let live = app.session.with(|u| u.population()) as f64;
  // by name
  app.apply(Command::value("view.scale", "3 pixels a cell"));
  assert_eq!(app.view.scale, Scale::Px(3));
  app.apply(Command::value("view.scale", "2^10"));
  assert_eq!(app.view.scale, Scale::Cells(10));
  app.apply(Command::value("view.scale", "0.5 cells a pixel"));
  assert!(matches!(app.message, Some(ghl_ui::app::Message::Refusal(_))), "above one pixel a cell a scale is whole");
  app.apply(Command::value("view.scale", "1.5 cells a pixel"));
  let Scale::Fine(q) = app.view.scale else { panic!("a scale between two powers of two: {:?}", app.view.scale) };
  let cpp = app.view.scale.cells_per_px();
  assert!((cpp - 1.5).abs() < 0.01, "{cpp}");
  view(&mut app, Scale::Fine(q), 128, 128);
  let mut off = Offscreen::new(&app, F16);
  let pic = off.render(&mut app);
  // every live cell gives its light to the pixels it covers, by area: the sum is the cells over
  // the area of a pixel, and no pixel is brighter than white
  let sum: f64 = pic.px.iter().map(|c| c[1] as f64).sum();
  let want = live / (cpp * cpp);
  assert!((sum - want).abs() / want < 0.01, "the picture's light {sum:.1}, the cells' {want:.1}");
  assert!(pic.px.iter().all(|c| c[1] <= 1.0005));
  // the wheel with Ctrl: a quarter of a power of two a notch, a pixel a cell above one
  app.apply(Command::Pointer(PointerCmd::Nudge(1.0, egui::pos2(320.0, 180.0))));
  let z = app.view.scale.cells_per_px();
  assert!((z / cpp - 2f64.powf(-0.25)).abs() < 0.01, "{z}");
  app.view.scale = Scale::Px(3);
  app.apply(Command::Pointer(PointerCmd::Nudge(1.0, egui::pos2(320.0, 180.0))));
  assert_eq!(app.view.scale, Scale::Px(4));
}

/// spec: scale.gain
#[test]
fn a_sparse_universe_far_out_is_lifted_by_a_gain_the_readout_says() {
  let mut app = sized(scratch("gain-glider.rle", GLIDER.as_bytes()), 640.0, 360.0);
  view(&mut app, Scale::Cells(20), 1, 1);
  let mut off = Offscreen::new(&app, F16);
  let pic = off.render(&mut app);
  let top = pic.px.iter().map(|c| c[1]).fold(0.0, f32::max);
  assert!((0.5..=1.0).contains(&top), "five cells in a block of 2^40 are seen, between half of paper white and white: {top}");
  assert_eq!(app.gain, 37, "lifted by 2^37");
  let words = app.readout_words().pattern;
  assert!(words.contains("×137,438,953,472"), "the readout says by how much: {words}");
  // a dense view is not lifted
  view(&mut app, Scale::Px(4), 1, 1);
  off.render(&mut app);
  assert_eq!(app.gain, 0);
  assert!(!app.readout_words().pattern.contains("×137"), "and says none");
}

/// spec: scale.large
#[test]
fn past_a_pixel_a_cell_cells_are_sharp_squares_of_whole_pixels() {
  let mut app = sized(research("hutton32b/hutton32b_8bit_counter.rle"), 640.0, 360.0);
  app.settings.scale.grid = false;
  view(&mut app, Scale::Px(3), 95, 98);
  let mut off = Offscreen::new(&app, F16);
  let pic = off.render(&mut app);
  let (pw, ph) = app.viewport_px();
  let p = app.view.placed(pw, ph);
  assert_eq!(p.cell_px, 3.0);
  // every pixel of a cell's square is the same
  for j in 0..(ph as i64 / 3 - 1) {
    for i in 0..(pw as i64 / 3 - 1) {
      // the first pixel whose middle is in the cell
      let (x0, y0) = ((p.px0 + i as f64 * 3.0 - 0.5).ceil(), (p.py0 + j as f64 * 3.0 - 0.5).ceil());
      if x0 < 0.0 || y0 < 0.0 {
        continue;
      }
      let (x0, y0) = (x0 as u32, y0 as u32);
      if x0 + 3 > pic.w || y0 + 3 > pic.h {
        continue;
      }
      let c = pic.at(x0, y0);
      for (dx, dy) in [(1, 0), (2, 0), (0, 1), (1, 1), (2, 2), (0, 2)] {
        assert_eq!(pic.at(x0 + dx, y0 + dy), c, "cell {i},{j}");
      }
    }
  }
}

/// spec: scale.grid
#[test]
fn from_eight_pixels_a_cell_the_lattice_lies_between_cells_heavier_every_ten() {
  let rows: String = (0..30).map(|_| "30o$").collect();
  let mut app = sized(scratch("grid-block.rle", format!("x = 30, y = 30, rule = B3/S23\n{rows}!\n").as_bytes()), 320.0, 180.0);
  view(&mut app, Scale::Px(10), 15, 15);
  let mut off = Offscreen::new(&app, F16);
  let pic = off.render(&mut app);
  let (pw, ph) = app.viewport_px();
  let p = app.view.placed(pw, ph);
  let first = |cell: i64| (p.px0 + (cell - p.view.x) as f64 * 10.0) as u32;
  let firsty = |cell: i64| (p.py0 + (cell - p.view.y) as f64 * 10.0) as u32;
  // inside a live cell: white; its first column: the lattice mixed in, still nearer white
  let (x, y) = (first(13) + 5, firsty(13) + 5);
  assert_eq!(pic.at(x, y)[1], 1.0);
  let light = pic.at(first(13), y)[1];
  let heavy = pic.at(first(10), y)[1];
  assert!(light < 1.0 && light > 0.5, "a line, and no pixel of the cell lost to it: {light}");
  assert!(heavy < light && heavy > 0.5, "heavier every ten cells: {heavy}");
  // switched off, and under eight pixels a cell, there is none
  app.settings.scale.grid = false;
  let pic = off.render(&mut app);
  assert_eq!(pic.at(first(13), y)[1], 1.0);
  app.settings.scale.grid = true;
  view(&mut app, Scale::Px(7), 15, 15);
  let pic = off.render(&mut app);
  let p = app.view.placed(pw, ph);
  let x7 = (p.px0 + (13 - p.view.x) as f64 * 7.0) as u32;
  let y7 = (p.py0 + (13 - p.view.y) as f64 * 7.0) as u32 + 3;
  assert_eq!(pic.at(x7, y7)[1], 1.0, "no lattice at seven pixels a cell");
}

/// The rule's colours in linear light.
fn linear(app: &App) -> Vec<[f32; 3]> {
  app.linear_palette()
}

/// spec: scale.colour
#[test]
fn zoomed_out_a_block_of_a_rule_of_many_states_is_the_mean_of_its_cells_colours() {
  let mut app = sized(research("presets/hutton32b_8bit_counter.rle"), 640.0, 360.0);
  assert!(app.doc.rule.states() > 2);
  view(&mut app, Scale::Cells(2), 95, 98);
  let f = app.session.frame();
  assert!(matches!(f.pixels, ghl::live::Pixels::Colours { .. }), "the engine gives each block's colour");
  let mut off = Offscreen::new(&app, F16);
  let pic = off.render(&mut app);
  assert_eq!(app.gain, 0, "dense enough: no gain");
  let (pw, ph) = app.viewport_px();
  let p = app.view.placed(pw, ph);
  let pal = linear(&app);
  let v = p.view;
  // every cell of the view, once
  let all = ghl::Rect::new(v.x << 2, v.y << 2, (v.w as u64) << 2, (v.h as u64) << 2);
  let grid = app.session.with(move |u| {
    let mut out = vec![0u8; (all.w * all.h) as usize];
    u.read_region(all, &mut out);
    out
  });
  let mut seen = 0;
  for bj in 0..v.h as i64 {
    for bi in 0..v.w as i64 {
      let (x, y) = ((p.px0 + bi as f64 - 0.5).ceil(), (p.py0 + bj as f64 - 0.5).ceil());
      if x < 0.0 || y < 0.0 || x >= pw || y >= ph {
        continue;
      }
      let cells: Vec<u8> = (0..16).map(|c| grid[((bj * 4 + c / 4) as u64 * all.w + (bi * 4 + c % 4) as u64) as usize]).collect();
      if cells.iter().all(|&s| s == 0) {
        continue;
      }
      let mut want = [0f32; 3];
      for &s in &cells {
        for c in 0..3 {
          want[c] += pal[s as usize][c] / 16.0;
        }
      }
      let got = pic.at(x as u32, y as u32);
      for c in 0..3 {
        assert!((got[c] - want[c]).abs() <= want[c] * 0.02 + 0.004, "block {bi},{bj}: {got:?} is not the mean of its cells' colours {want:?}");
      }
      seen += 1;
    }
  }
  assert!(seen > 500, "blocks with live cells read: {seen}");
}

/// spec: scale.icons
#[test]
fn from_sixteen_pixels_a_cell_each_state_is_drawn_with_its_icon() {
  let mut app = sized(research("presets/hutton32b_8bit_counter.rle"), 640.0, 360.0);
  app.settings.scale.grid = false;
  view(&mut app, Scale::Px(31), 95, 98);
  let mut off = Offscreen::new(&app, F16);
  let pic = off.render(&mut app);
  let (pw, ph) = app.viewport_px();
  let p = app.view.placed(pw, ph);
  let set = app.doc.rule.icons().expect("Hutton32b has icons").fitting(31).expect("a set").size();
  assert_eq!(set, 31);
  let pal = linear(&app);
  let v = p.view;
  let cells = {
    let rect = ghl::Rect::new(v.x, v.y, v.w as u64, v.h as u64);
    app.session.with(move |u| {
      let mut out = vec![0u8; (rect.w * rect.h) as usize];
      u.read_region(rect, &mut out);
      out
    })
  };
  let icons = app.doc.rule.icons().unwrap().set(31).unwrap().clone();
  let mut seen = 0;
  for (k, &s) in cells.iter().enumerate() {
    let (i, j) = ((k % v.w as usize) as f64, (k / v.w as usize) as f64);
    let (x0, y0) = ((p.px0 + i * 31.0 - 0.5).ceil(), (p.py0 + j * 31.0 - 0.5).ceil());
    if s == 0 || x0 < 0.0 || y0 < 0.0 || x0 + 31.0 > pw || y0 + 31.0 > ph {
      continue;
    }
    let icon = icons.icon(s as u32).expect("an icon a live state");
    for (t, texel) in icon.iter().enumerate().step_by(37) {
      let (tx, ty) = ((t % 31) as u32, (t / 31) as u32);
      let a = texel[3] as f32 / 255.0;
      let want: Vec<f32> = (0..3).map(|c| pal[0][c] * (1.0 - a) + pal[s as usize][c] * a).collect();
      let got = pic.at(x0 as u32 + tx, y0 as u32 + ty);
      for c in 0..3 {
        assert!((got[c] - want[c]).abs() <= want[c] * 0.01 + 0.004, "state {s}, icon pixel {tx},{ty}: {got:?}, not {want:?}");
      }
    }
    seen += 1;
  }
  assert!(seen > 3, "cells read: {seen}");
  // under sixteen pixels a cell, or switched off: squares
  app.settings.scale.icons = false;
  assert!(app.icons_for(31.0).is_none());
  app.settings.scale.icons = true;
  assert!(app.icons_for(15.0).is_none());
}

/// spec: scale.time
#[test]
fn a_frame_of_several_generations_shows_each_cell_by_the_root_of_its_shares() {
  let cfg = ghl::Config { regime: Some(ghl::Regime::PlainCells), detect_cycles: false, ..ghl::Config::cpu() };
  let mut app = App::new(AppConfig {
    open: Some(scratch(
      "blend-blinker.rle",
      b"x = 3, y = 1, rule = B3/S23
3o!
",
    )),
    size: vec2(320.0, 180.0),
    engines: cfg,
    settings: settings(),
    ..Default::default()
  });
  app.settings.scale.grid = false;
  app.apply(Command::Setting(ghl_ui::app::SettingCmd::Set(ghl_ui::app::pages::Section::Scale, 2, ghl_ui::app::pages::Value::Bool(true))));
  assert!(app.settings.scale.blend);
  view(&mut app, Scale::Px(8), 1, 1);
  let mut off = Offscreen::new(&app, F16);
  off.render(&mut app);
  // a blinker at 1,024 generations a second, two a frame: each cell that changes is live one of two
  app.apply(Command::value("run.stride", "2"));
  app.apply(Command::act("run.play"));
  let f = wait(&mut app, std::time::Duration::from_secs(10), |_, f| matches!(&f.blend, Some(Ok(b)) if b.generations == 2)).expect("a frame of two generations, blended");
  app.apply(Command::act("run.play"));
  let Some(Ok(b)) = f.blend.clone() else { unreachable!() };
  let pic = off.render_frame(&mut app, f.clone());
  let ghl::blend::BlendCells::Live(live) = &b.counts else { panic!("two states") };
  let (pw, ph) = app.viewport_px();
  let p = app.view.placed(pw, ph);
  let w = f.view.w as u64;
  for (&k, &l) in b.changed.iter().zip(live) {
    let (i, j) = ((k as u64 % w) as f64, (k as u64 / w) as f64);
    let (x, y) = ((p.px0 + i * 8.0 + 3.5) as u32, (p.py0 + j * 8.0 + 3.5) as u32);
    let (lr, dr) = ((l as f32).sqrt(), ((b.generations - l as u32) as f32).sqrt());
    let want = lr / (lr + dr);
    let got = pic.at(x, y)[1];
    assert!((got - want).abs() <= 0.01, "a cell live {l} of {} generations is drawn at {got}, not {want}", b.generations);
    assert!((got - 0.5).abs() < 0.01, "a blinker's cell: half its light");
  }
  assert!(!b.changed.is_empty());
}

/// spec: view.rate
#[test]
fn a_zoomed_out_frame_too_large_for_one_draw_is_shown_once_all_of_it_is_sent_and_the_one_before_meanwhile() {
  let mut app = sized(checkerboard(), 1600.0, 900.0);
  let b = app.session.with(|u| u.bounding_box()).expect("a checkerboard");
  view(&mut app, Scale::Cells(1), b.x + 32768, b.y + 32768);
  let base = app.session.frame();
  assert!(matches!(base.pixels, ghl::live::Pixels::Counts(_)), "a frame of counts, a block a pixel");
  let blocks = base.view.pixels();
  let parts = (blocks as u64 * 4).div_ceil(ghl_ui::compose::gpu::PART);
  assert!(parts >= 2, "too large to send in one draw: {blocks} blocks");
  let of = |seq: u64, n: u32| {
    let mut f = (*base).clone();
    f.seq = seq;
    f.blend = None;
    f.pixels = ghl::live::Pixels::Counts(vec![n; blocks]);
    std::sync::Arc::new(f)
  };
  let mut off = Offscreen::new(&app, F16);
  let (cx, cy) = (off.size[0] / 2, off.size[1] / 2);
  let dark = of(base.seq + 1, 0);
  for _ in 0..parts {
    off.render_frame(&mut app, dark.clone());
  }
  assert!(off.render_frame(&mut app, dark.clone()).nits(cx, cy) < 1.0, "the empty frame, all sent");
  let lit = of(base.seq + 2, 4);
  for k in 1..parts {
    let n = off.render_frame(&mut app, lit.clone()).nits(cx, cy);
    assert!(n < 1.0, "draw {k} of {parts}: the frame before, while the new one is sent ({n} nits)");
  }
  let n = off.render_frame(&mut app, lit.clone()).nits(cx, cy);
  assert!(n > 40.0, "all of it sent: the new frame, every block full ({n} nits)");
  assert_eq!(off.res.densest, Some(1.0), "the densest block, found as the frame was sent");
}
