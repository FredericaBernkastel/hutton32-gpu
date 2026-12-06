//! Light (ui/spec.html, Light): every level a frame is drawn at, read back from the frame as the
//! swapchain would have it, in scRGB half floats (1.0 = 80 nits) or in 8-bit sRGB.

mod common;

use common::{gpu::*, *};
use ghl_ui::{
  app::{
    light::{Display, LightStats, LIT},
    pages::{Field, Section},
    App, Command, Message,
  },
  compose::post::{self, Post, PostParams},
  keys::Key,
};

const F16: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SRGB: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// A pattern of `w × h` live cells, every one.
fn filled(w: u32, h: u32) -> std::path::PathBuf {
  let rows: String = (0..h).map(|_| format!("{w}o$")).collect();
  scratch(&format!("filled-{w}x{h}.rle"), format!("x = {w}, y = {h}, rule = B3/S23\n{rows}!\n").as_bytes())
}

/// An app of 320 × 180 at `px` pixels a cell, centred on cell `(cx, cy)`.
fn at(app: &mut App, px: u32, cx: i64, cy: i64) {
  app.view = ghl_ui::app::ViewState::centred(cx, cy, ghl_ui::app::Scale::Px(px));
  app.send_view();
  settle(app);
}

/// The device pixel of the middle of cell `(x, y)`.
fn px_of(app: &App, x: i64, y: i64) -> (u32, u32) {
  let (w, h) = app.viewport_px();
  let (px, py) = app.view.pixel_of(w, h, x, y);
  (px as u32, py as u32)
}

/// A step of one generation, at `t` seconds: the frame that shows it, with the time it is drawn at.
fn step_at(app: &mut App, t: f64) {
  app.apply(Command::act("run.step"));
  settle(app);
  app.tick(t);
}

/// spec: light.card
#[test]
fn the_test_cards_steps_read_back_at_the_nits_they_name() {
  let mut app = hdr_app(&scratch("card-glider.rle", GLIDER.as_bytes()), 640.0, 360.0);
  app.apply(Command::act("light.card"));
  assert!(app.card);
  let mut off = Offscreen::new(&app, F16);
  let pic = off.render(&mut app);
  let card = app.lighting(1.0).card;
  assert_eq!(card.iter().filter(|p| p.label && p.rect[3] < 200.0).count(), 10 + 11, "ten steps and eleven patches");
  for p in &card {
    // a patch away from the square inside it; the square at its middle
    let (fx, fy) = if p.label && p.nits >= 500.0 && p.rect[1] > card[0].rect[1] + 1.0 { (0.1, 0.1) } else { (0.5, 0.5) };
    let (x, y) = ((p.rect[0] + p.rect[2] * fx) as u32, (p.rect[1] + p.rect[3] * fy) as u32);
    let got = pic.nits(x, y);
    assert!((got - p.nits).abs() <= p.nits * 0.002, "the patch of {} nits reads {got:.1}", p.nits);
  }
  // the steps from 100 to 1000 nits, each with its number in the chrome
  let steps: Vec<f32> = card.iter().take(10).map(|p| p.nits).collect();
  assert_eq!(steps, (1..=10).map(|k| k as f32 * 100.0).collect::<Vec<_>>());
  assert_eq!(app.scene().card.len(), 21, "a number on every step and patch");
}

/// spec: light.hdr
#[test]
fn hdr_output_needs_a_display_in_hdr_and_keeps_paper_white_as_it_was() {
  // a display without HDR: the control is dimmed and says why
  let mut sdr = app_sized(320.0, 180.0);
  assert!(sdr.can("light.hdr").is_err_and(|w| w.contains("not in HDR")));
  let page = sdr.page(Section::Light);
  assert!(page.iter().find(|s| s.name == "HDR output").is_some_and(|s| s.enabled.is_err()));
  sdr.apply(Command::act("light.hdr"));
  assert!(matches!(sdr.message, Some(Message::Refusal(_))), "refused in a sentence");
  // on one in HDR, a cell at paper white goes out at the display's SDR white
  let block = filled(4, 4);
  let mut hdr = hdr_app(&block, 320.0, 180.0);
  assert!(hdr.levels().hdr, "on where the display is in HDR");
  at(&mut hdr, 8, 2, 2);
  let mut off = Offscreen::new(&hdr, F16);
  let pic = off.render(&mut hdr);
  let (x, y) = px_of(&hdr, 1, 1);
  assert!((pic.nits(x, y) - 200.0).abs() < 0.5, "paper white at 200 nits: {}", pic.nits(x, y));
  // and the same cell without HDR is the target's white
  hdr.apply(Command::act("light.hdr"));
  assert!(!hdr.levels().hdr);
  let mut off = Offscreen::new(&hdr, SRGB);
  let pic = off.render(&mut hdr);
  assert_eq!(pic.at(x, y)[..3], [255.0, 255.0, 255.0]);
}

/// spec: light.paper
#[test]
fn paper_white_moves_everything_not_lit_between_80_and_400_nits() {
  let mut app = hdr_app(&filled(4, 4), 320.0, 180.0);
  assert_eq!(app.paper(), 200.0, "Windows' SDR white at first");
  press(&mut app, Key::Char('l'));
  press(&mut app, Key::Up);
  assert_eq!(app.paper(), 220.0);
  at(&mut app, 8, 2, 2);
  let mut off = Offscreen::new(&app, F16);
  let pic = off.render(&mut app);
  let (x, y) = px_of(&app, 1, 1);
  assert!((pic.nits(x, y) - 220.0).abs() < 0.5, "{}", pic.nits(x, y));
  for _ in 0..20 {
    press(&mut app, Key::Char('l'));
    press(&mut app, Key::Up);
  }
  assert_eq!(app.paper(), 400.0, "no more than 400");
  for _ in 0..40 {
    press(&mut app, Key::Char('l'));
    press(&mut app, Key::Down);
  }
  assert_eq!(app.paper(), 80.0, "no less than 80");
}

/// The glider at eight pixels a cell, HDR on, drawn once at the start.
fn glider_lit() -> (App, Offscreen) {
  let mut app = hdr_app(&scratch("lit-glider.rle", GLIDER.as_bytes()), 320.0, 180.0);
  // no lattice: every pixel of a dead cell that never changed is dark
  app.settings.scale.grid = false;
  at(&mut app, 8, 1, 1);
  app.tick(1.0);
  let mut off = Offscreen::new(&app, F16);
  off.render(&mut app);
  (app, off)
}

/// The cells of the view that changed between two moments, as the universe says, and those live
/// that did not.
/// Cells of the view, by their coordinates.
type Cells = Vec<(i64, i64)>;

fn changes(app: &App, before: &[u8]) -> (Cells, Cells) {
  let now = states(app);
  let mut changed = Vec::new();
  let mut kept = Vec::new();
  for y in -2..6 {
    for x in -2..6 {
      let i = ((y + 2) * 8 + x + 2) as usize;
      if before[i] != now[i] {
        changed.push((x, y));
      } else if now[i] != 0 {
        kept.push((x, y));
      }
    }
  }
  (changed, kept)
}

fn states(app: &App) -> Vec<u8> {
  app.session.with(|u| {
    let mut out = vec![0u8; 64];
    u.read_region(ghl::Rect::new(-2, -2, 8, 8), &mut out);
    out
  })
}

/// spec: light.activity
#[test]
fn a_cell_that_changed_glows_five_times_as_bright_and_falls_back_in_the_fall() {
  let (mut app, mut off) = glider_lit();
  let before = states(&app);
  step_at(&mut app, 2.0);
  let (changed, kept) = changes(&app, &before);
  assert!(!changed.is_empty() && !kept.is_empty());
  let pic = off.render(&mut app);
  for &(x, y) in &changed {
    // born or died, in a rule of two states: pure white, five times paper white
    let (px, py) = px_of(&app, x, y);
    let n = pic.nits(px, py);
    assert!((n - LIT * 200.0).abs() < 2.0, "the changed cell {x},{y} is at {n:.0} nits");
    let c = pic.at(px, py);
    assert!((c[0] - c[1]).abs() < 1e-3 && (c[1] - c[2]).abs() < 1e-3, "white");
  }
  for &(x, y) in &kept {
    let (px, py) = px_of(&app, x, y);
    assert!((pic.nits(px, py) - 200.0).abs() < 0.5, "a cell that kept its state is at paper white");
  }
  // it falls back over the fall, never brighter than in the frame before
  let (px, py) = px_of(&app, changed[0].0, changed[0].1);
  let mut last = f32::MAX;
  for k in 1..=12 {
    app.tick(2.0 + k as f64 * 0.01);
    let n = off.render(&mut app).nits(px, py);
    assert!(n <= last + 0.01, "never brighter: {n} after {last}");
    last = n;
  }
  let lit_now = states(&app)[((changed[0].1 + 2) * 8 + changed[0].0 + 2) as usize] != 0;
  assert!((last - if lit_now { 200.0 } else { 0.0 }).abs() < 0.5, "back at its light at paper white after a tenth of a second: {last}");
  // a still life shows no glow at all
  let mut block = hdr_app(&filled(2, 2), 320.0, 180.0);
  at(&mut block, 8, 1, 1);
  let mut off = Offscreen::new(&block, F16);
  off.render(&mut block);
  step_at(&mut block, 3.0);
  let pic = off.render(&mut block);
  assert!(pic.px.iter().all(|c| c[0].max(c[1]).max(c[2]) * 80.0 <= 200.5), "a block glows nowhere");
}

/// spec: light.activity
#[test]
fn in_a_rule_of_many_states_a_changed_cell_glows_in_its_own_colour() {
  let mut app = App::new(ghl_ui::app::AppConfig { size: egui::vec2(640.0, 360.0), engines: ghl::Config::cpu(), settings: settings(), ..Default::default() });
  app.apply(Command::Display(Display::hdr(1000.0, 200.0)));
  assert!(app.doc.rule.states() > 2, "the default preset's rule has many states");
  // the whole counter in view, a pixel a cell
  at(&mut app, 1, 95, 98);
  app.tick(1.0);
  let mut off = Offscreen::new(&app, F16);
  off.render(&mut app);
  let (pw, ph) = app.viewport_px();
  let v = app.view.placed(pw, ph).view;
  let rect = ghl::Rect::new(v.x, v.y, v.w as u64, v.h as u64);
  let read = |a: &App| {
    a.session.with(move |u| {
      let mut out = vec![0u8; (rect.w * rect.h) as usize];
      u.read_region(rect, &mut out);
      out
    })
  };
  let before = read(&app);
  // the counter's signals move a cell a few generations: sixteen of them between two frames
  app.apply(Command::value("run.step-n", "16"));
  settle(&mut app);
  wait(&mut app, std::time::Duration::from_secs(10), |a, f| a.long.is_none() && f.generation == 16).expect("generation 16");
  app.tick(2.0);
  let after = read(&app);
  let pic = off.render(&mut app);
  let pal = ghl_ui::app::palette_of(&app.doc.rule);
  let lin = |u: u8| {
    let c = u as f32 / 255.0;
    if c <= 0.04045 {
      c / 12.92
    } else {
      ((c + 0.055) / 1.055).powf(2.4)
    }
  };
  let p = app.view.placed(pw, ph);
  let mut seen = 0;
  for (k, (&b, &a)) in before.iter().zip(&after).enumerate() {
    if a == b || a == 0 {
      continue;
    }
    let (i, j) = ((k as u32 % v.w) as f64, (k as u32 / v.w) as f64);
    // the first pixel whose middle is in the cell
    let (x, y) = ((p.px0 + i * p.cell_px - 0.5).ceil() as u32, (p.py0 + j * p.cell_px - 0.5).ceil() as u32);
    if x >= off.size[0] || y >= off.size[1] {
      continue;
    }
    let c = pal[a as usize];
    let want = [lin(c[0]), lin(c[1]), lin(c[2])];
    let m = want[0].max(want[1]).max(want[2]);
    // five times its colour at paper white, or until its strongest primary is at the peak
    let factor = (1000.0 / 200.0 / m).min(LIT);
    let got = pic.at(x, y);
    for ch in 0..3 {
      let w = want[ch] * factor * 200.0 / 80.0;
      assert!((got[ch] - w).abs() <= w * 0.01 + 0.01, "state {a}: channel {ch} is {} not {w}: its hue and saturation kept", got[ch]);
    }
    seen += 1;
  }
  assert!(seen > 0, "some cell changed into a live state in view");
}

/// spec: light.peak
#[test]
fn nothing_is_brighter_than_the_peak() {
  let (mut app, mut off) = glider_lit();
  app.apply(Command::value("light.peak", "600 nits"));
  assert_eq!(app.peak(), 600.0);
  step_at(&mut app, 2.0);
  let pic = off.render(&mut app);
  let top = pic.px.iter().map(|c| c[0].max(c[1]).max(c[2]) * 80.0).fold(0.0, f32::max);
  assert!((top - 600.0).abs() < 1.0, "the changed cells reach the peak and stop there: {top}");
  // no more than the display's own, and 1000 at the most
  app.apply(Command::value("light.peak", "1200"));
  assert!(matches!(app.message, Some(Message::Refusal(_))), "1200 nits refused");
  assert_eq!(app.peak(), 600.0);
}

/// spec: light.states
#[test]
fn a_change_into_a_state_switched_off_keeps_its_light_at_paper_white() {
  let (mut app, mut off) = glider_lit();
  // only the dead state glows: a cell born is at paper white, one that died glows white
  app.apply(Command::value("light.states", "0"));
  assert!(!app.glows(1) && app.glows(0));
  let page = app.page(Section::Light);
  assert!(matches!(&page.iter().find(|s| s.name == "Which states glow").unwrap().field, Field::States(v) if v == &vec![true, false]));
  let before = states(&app);
  step_at(&mut app, 2.0);
  let now = states(&app);
  let pic = off.render(&mut app);
  let (changed, _) = changes(&app, &before);
  for (x, y) in changed {
    let born = now[((y + 2) * 8 + x + 2) as usize] != 0;
    let (px, py) = px_of(&app, x, y);
    let n = pic.nits(px, py);
    if born {
      assert!((n - 200.0).abs() < 0.5, "a cell born into a state switched off is at paper white: {n}");
    } else {
      assert!((n - 1000.0).abs() < 2.0, "a cell that died into a state switched on glows: {n}");
    }
  }
  app.apply(Command::value("light.states", "all"));
  assert!(app.glows(1), "every state again");
}

/// spec: light.limit
#[test]
fn a_frame_bright_all_over_is_dimmed_as_a_whole_under_the_mean_limit() {
  let mut app = hdr_app(&filled(400, 300), 320.0, 180.0);
  at(&mut app, 1, 200, 150);
  app.apply(Command::value("light.limit", "100"));
  assert_eq!(app.settings.light.mean, 100.0);
  let mut off = Offscreen::new(&app, F16);
  let pic = off.render(&mut app);
  // every pixel is a live cell at paper white, 200 nits: held to a mean of 100
  let (x, y) = (160, 90);
  assert!((pic.nits(x, y) - 100.0).abs() < 1.0, "{}", pic.nits(x, y));
  let mean: f32 = pic.px.iter().map(|c| c[1] * 80.0).sum::<f32>() / pic.px.len() as f32;
  assert!(mean <= 100.5, "the frame's mean is under the limit: {mean}");
  // a frame under the limit is left as it is
  app.apply(Command::value("light.limit", "250"));
  let pic = off.render(&mut app);
  assert!((pic.nits(x, y) - 200.0).abs() < 0.5);
  // the limit's range
  app.apply(Command::value("light.limit", "50"));
  assert!(matches!(app.message, Some(Message::Refusal(_))));
}

/// spec: light.flash
#[test]
fn a_large_area_lit_and_let_fall_more_than_three_times_a_second_is_held_down() {
  let (mut app, mut off) = glider_lit();
  assert!(app.levels().afterglow);
  // the renderer says a third of the viewport changed, five times a second
  let mut t = 10.0;
  for _ in 0..6 {
    app.tick(t);
    app.apply(Command::Stats(LightStats { changed: 0.33, mean: 50.0, scale: 1.0 }));
    app.tick(t + 0.1);
    app.apply(Command::Stats(LightStats { changed: 0.0, mean: 50.0, scale: 1.0 }));
    t += 0.2;
  }
  assert!(!app.levels().afterglow, "the light of what changed is held down");
  assert!(app.readout_words().extras.iter().any(|e| e.contains("would flash")), "and the state line says so");
  // the cells that change are drawn at their own light meanwhile
  app.tick(t);
  let before = states(&app);
  step_at(&mut app, t + 0.01);
  let pic = off.render(&mut app);
  let (changed, _) = changes(&app, &before);
  let (px, py) = px_of(&app, changed[0].0, changed[0].1);
  assert!(pic.nits(px, py) <= 200.5, "no glow: {}", pic.nits(px, py));
  // two quiet seconds, and it glows again
  app.tick(t + 3.0);
  assert!(app.levels().afterglow);
  // switched off, nothing is held down
  app.apply(Command::act("light.flash"));
  assert!(!app.settings.light.flash_guard);
}

/// spec: light.sparks
#[test]
fn a_changed_cell_gives_off_sparks_that_drift_off_and_fade_within_half_a_second() {
  let (mut app, mut off) = glider_lit();
  app.apply(Command::act("light.sparks"));
  assert!(app.levels().sparks);
  off.render(&mut app);
  let before = states(&app);
  step_at(&mut app, 2.0);
  off.render(&mut app);
  let now = states(&app);
  let (changed, _) = changes(&app, &before);
  assert!(!changed.is_empty());
  let p = app.view.placed(off.size[0] as f64, off.size[1] as f64);
  // pixels of cells that are dead and never changed: only a spark lights one
  let dark = |pic: &Picture| -> usize {
    let mut n = 0;
    for y in 0..pic.h {
      for x in 0..pic.w {
        let i = ((x as f64 + 0.5 - p.px0) / p.cell_px).floor() as i64 + p.view.x;
        let j = ((y as f64 + 0.5 - p.py0) / p.cell_px).floor() as i64 + p.view.y;
        let inside = (-2..6).contains(&i) && (-2..6).contains(&j);
        let k = ((j + 2) * 8 + i + 2) as usize;
        let quiet = !inside || (now[k] == 0 && before[k] == 0);
        if quiet && pic.at(x, y)[0] > 0.01 {
          n += 1;
        }
      }
    }
    n
  };
  app.tick(2.15);
  let pic = off.render(&mut app);
  assert!(dark(&pic) > 0, "sparks drift off the cells that changed, over the universe");
  app.tick(2.7);
  let pic = off.render(&mut app);
  assert_eq!(dark(&pic), 0, "and are gone within half a second");
  // a still life gives off none
  let mut block = hdr_app(&filled(2, 2), 320.0, 180.0);
  block.apply(Command::act("light.sparks"));
  block.settings.scale.grid = false;
  at(&mut block, 8, 1, 1);
  let mut off = Offscreen::new(&block, F16);
  block.tick(1.0);
  off.render(&mut block);
  step_at(&mut block, 2.0);
  block.tick(2.1);
  let pic = off.render(&mut block);
  let lit = pic.px.iter().filter(|c| c[0] > 0.01).count();
  assert_eq!(lit as u32, 4 * 8 * 8, "the block's four cells and nothing else");
}

/// spec: light.sdr
#[test]
fn without_hdr_a_lit_thing_is_white_or_its_own_colour_and_a_picture_is_in_standard_range() {
  let mut app = App::new(ghl_ui::app::AppConfig {
    open: Some(scratch("sdr-glider.rle", GLIDER.as_bytes())),
    size: egui::vec2(320.0, 180.0),
    engines: ghl::Config::cpu(),
    settings: settings(),
    ..Default::default()
  });
  assert!(!app.levels().hdr && !app.levels().afterglow, "a display without HDR: no light added");
  at(&mut app, 8, 1, 1);
  app.tick(1.0);
  let mut off = Offscreen::new(&app, SRGB);
  off.render(&mut app);
  let before = states(&app);
  step_at(&mut app, 2.0);
  let pic = off.render(&mut app);
  let now = states(&app);
  let (changed, _) = changes(&app, &before);
  for (x, y) in changed {
    let (px, py) = px_of(&app, x, y);
    let want = if now[((y + 2) * 8 + x + 2) as usize] != 0 { 255.0 } else { 0.0 };
    assert_eq!(pic.at(px, py)[..3], [want, want, want], "a changed cell is drawn at its own colour, no brighter");
  }
  // a picture of the screen: paper white is white, what is brighter clips, eight bits of sRGB
  let rgb = [[2.5f32, 2.5, 2.5], [12.5, 0.0, 0.0], [1.25, 1.25, 1.25], [0.0, 0.0, 0.0]];
  let px = post::standard_range(&rgb, 2.5);
  assert_eq!(&px[..4], &[255, 255, 255, 255]);
  assert_eq!(&px[4..8], &[255, 0, 0, 255], "brighter than white clips");
  assert_eq!(px[8], 188, "half of paper white is 188 in sRGB");
  assert_eq!(&px[12..16], &[0, 0, 0, 255]);
  let path = std::env::temp_dir().join(format!("ghl-ui-shot-{}.png", std::process::id()));
  ghl_ui::files::write_png(&path, 2, 2, &px).expect("the PNG is written");
  let d = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&path).expect("it is there")));
  let r = d.read_info().expect("a PNG");
  assert_eq!((r.info().bit_depth, r.info().color_type), (png::BitDepth::Eight, png::ColorType::Rgba), "standard range");
}

/// spec: own.shot
#[test]
fn f12_saves_a_png_named_by_pattern_and_generation_with_the_displays_range_beside_it() {
  let mut app = hdr_app(&scratch("shot-glider.rle", GLIDER.as_bytes()), 320.0, 180.0);
  app.apply(Command::value("run.step-n", "7"));
  settle(&mut app);
  wait(&mut app, std::time::Duration::from_secs(5), |a, f| a.long.is_none() && f.generation == 7).expect("generation 7");
  press(&mut app, Key::F(12));
  let shot = app.requests.iter().find_map(|r| if let ghl_ui::app::Request::Shot(p) = r { Some(p.clone()) } else { None }).expect("the picture is asked for");
  let name = shot.file_name().unwrap().to_string_lossy().to_string();
  assert!(name.starts_with("shot-glider") && name.contains(" 7") && name.ends_with(".png"), "{name}");
  // the file in the display's range: a Radiance HDR file, linear, read back as written
  let path = std::env::temp_dir().join(format!("ghl-ui-shot-{}.hdr", std::process::id()));
  ghl_ui::files::write_hdr(&path, 2, 1, &[[12.5, 2.5, 0.0], [0.0, 0.0, 0.0]]).expect("written");
  let b = std::fs::read(&path).unwrap();
  assert!(b.starts_with(b"#?RADIANCE"));
  let px = &b[b.len() - 8..b.len() - 4];
  let e = px[3] as i32 - 128;
  let r = (px[0] as f32 + 0.5) * 2f32.powi(e - 8);
  assert!((r - 12.5).abs() < 0.1, "1000 nits is kept: {r}");
}

/// Write an image of scRGB values into a texture of the post pass's scene, run the pass, and
/// read the result back.
fn post_run(scene: &[[f32; 4]], size: [u32; 2], p: &PostParams) -> Vec<[f32; 4]> {
  let rs = egui_kittest::wgpu::create_render_state(egui_kittest::wgpu::default_wgpu_setup(), egui_wgpu::RendererOptions::PREDICTABLE);
  let (device, queue) = (&rs.device, &rs.queue);
  let mut post = Post::new(device, size);
  let half = |v: f32| -> u16 {
    // to a half float, for values in range
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if v == 0.0 || e <= 0 {
      return s;
    }
    s | ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
  };
  let bytes: Vec<u8> = scene.iter().flat_map(|c| c.iter().flat_map(|v| half(*v).to_le_bytes())).collect();
  queue.write_texture(
    wgpu::TexelCopyTextureInfo { texture: post.scene(), mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
    &bytes,
    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size[0] * 8), rows_per_image: Some(size[1]) },
    wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
  );
  let target = device.create_texture(&wgpu::TextureDescriptor {
    label: None,
    size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
    mip_level_count: 1,
    sample_count: 1,
    dimension: wgpu::TextureDimension::D2,
    format: F16,
    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    view_formats: &[],
  });
  let view = target.create_view(&Default::default());
  let mut enc = device.create_command_encoder(&Default::default());
  post.run(device, queue, &mut enc, &view, F16, p);
  let row = (size[0] * 8).div_ceil(256) * 256;
  let buf = device.create_buffer(&wgpu::BufferDescriptor {
    label: None,
    size: (row * size[1]) as u64,
    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    mapped_at_creation: false,
  });
  enc.copy_texture_to_buffer(
    wgpu::TexelCopyTextureInfo { texture: &target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
    wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(size[1]) } },
    wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
  );
  queue.submit([enc.finish()]);
  buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
  let _ = device.poll(wgpu::PollType::wait_indefinitely());
  let data = buf.slice(..).get_mapped_range().unwrap();
  let f = |b: u16| {
    let (s, e, m) = (b >> 15, ((b >> 10) & 31) as i32, (b & 1023) as f32);
    let v = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if s == 1 {
      -v
    } else {
      v
    }
  };
  let mut out = Vec::new();
  for y in 0..size[1] {
    for x in 0..size[0] {
      let o = (y * row + x * 8) as usize;
      out.push(std::array::from_fn(|k| f(u16::from_le_bytes([data[o + 2 * k], data[o + 2 * k + 1]]))));
    }
  }
  out
}

/// spec: light.glow
#[test]
fn line_work_spreads_light_by_the_strength_set_and_the_cells_never_glow() {
  let size = [512u32, 256];
  // the chrome on the left: a plate with a bright line; the universe on the right: lit cells
  let mut scene = vec![[0.0f32, 0.0, 0.0, 1.0]; 512 * 256];
  for y in 120..124 {
    for x in 40..200 {
      scene[y * 512 + x] = [10.0, 10.0, 10.0, 1.0];
    }
  }
  for y in 100..140 {
    for x in 400..440 {
      scene[y * 512 + x] = [12.5, 12.5, 12.5, 1.0];
    }
  }
  let chrome = vec![[0.0, 0.0, 256.0, 256.0]];
  let p = |glow: f32, chrome: Vec<[f32; 4]>| PostParams { hdr: true, paper: 2.5, peak: 12.5, glow, chrome, refresh: true };
  let none = post_run(&scene, size, &p(0.0, chrome.clone()));
  assert_eq!(none.iter().map(|c| c[0]).collect::<Vec<_>>(), scene.iter().map(|c| c[0]).collect::<Vec<_>>(), "no glow: the scene as it is");
  let full = post_run(&scene, size, &p(3.4, chrome.clone()));
  let half = post_run(&scene, size, &p(1.7, chrome));
  // beside the line, light spreads, by the strength set
  let at = |v: &[[f32; 4]], x: usize, y: usize| v[y * 512 + x][0];
  let (g1, g2) = (at(&full, 120, 150) - at(&scene, 120, 150), at(&half, 120, 150) - at(&scene, 120, 150));
  assert!(g1 > 0.01, "the line spreads light about it: {g1}");
  assert!((g1 / g2 - 2.0).abs() < 0.05, "twice as strong, twice the light: {g1} {g2}");
  // the cells are a source of nothing: with no chrome over them, nothing is added anywhere
  let clean = post_run(&scene, size, &PostParams { hdr: true, paper: 2.5, peak: 12.5, glow: 3.4, chrome: Vec::new(), refresh: true });
  for (a, b) in clean.iter().zip(&scene) {
    assert!((a[0] - b[0]).abs() < 1e-3, "the cells drawn without glow");
  }
}

/// spec: light.paper
#[test]
fn the_settings_windows_light_page_has_every_level_and_switch() {
  let (mut h, rs) = common::e2e::harness(app());
  h.state_mut().app.apply(Command::Display(Display::hdr(1037.0, 280.0)));
  h.state_mut().app.settings_at(Section::Light);
  common::e2e::snapshot(&mut h, &rs, "settings_light");
  assert_eq!(h.state().app.settings.light, ghl_ui::settings::LightSettings::default(), "drawing the page changes no setting");
  for name in ["HDR output", "Paper white", "Peak", "Mean limit", "Light what changed", "Fall", "Glow", "Sparks", "Keep large areas from flashing", "Test card"] {
    assert!(common::e2e::has(&h, name), "{name} on the page");
  }
  // the keys walk it: down to paper white, a step right raises it
  press(&mut h.state_mut().app, Key::Down);
  press(&mut h.state_mut().app, Key::Right);
  assert_eq!(h.state().app.paper(), 300.0);
}

/// spec: light.card
#[test]
fn the_test_card_in_the_clean_view() {
  let (mut h, rs) = common::e2e::harness(app());
  h.state_mut().app.apply(Command::Display(Display::hdr(1037.0, 280.0)));
  h.state_mut().app.apply(Command::act("full.clean"));
  h.state_mut().app.apply(Command::act("light.card"));
  common::e2e::snapshot(&mut h, &rs, "card_clean");
  assert!(common::e2e::has(&h, "1,000 nits") || h.state().app.scene().card.iter().any(|c| c.1 == "1,000 nits"));
}
