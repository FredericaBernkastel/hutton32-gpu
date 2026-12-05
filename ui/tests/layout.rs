//! The window at every size and scale (ui/spec.html, What every surface shares): the layout
//! function swept over every width from 640 to 3840 points at scale factors 1, 1.5 and 2.

use egui::{vec2, Rect};
use ghl_ui::{
  keys::Keymap,
  layout::{layout, menus_width, Board, Shown, FIELD_W, FILE_W, MENU_BUTTON_W, MIN_H, NAME_W, STRIP, TOOL_GAP, TOOL_KINDS, TOOL_W, WINDOW_BUTTONS_W},
};

#[test]
fn no_two_regions_overlap_none_is_cut_and_the_viewport_is_centred() {
  let k = Keymap::default();
  let names: Vec<&str> = k.menus().iter().map(|m| m.0).collect();
  let board = Board::default();
  for scale in [1.0f32, 1.5, 2.0] {
    for w in (640..=3840).step_by(8) {
      for h in [MIN_H as u32, 540, 720, 1080, 1440, 2160] {
        let size = vec2(w as f32, h as f32);
        let l = layout(size, scale, &board, &names);
        let window = Rect::from_min_size(egui::Pos2::ZERO, size);
        let shown: Vec<(Rect, &str)> = l.panels.iter().filter(|b| matches!(b.shown, Shown::Open | Shown::Min | Shown::Max)).map(|b| (b.rect, b.id.name())).collect();
        for (r, n) in &shown {
          assert!(window.contains_rect(*r), "{n} is cut at {w}x{h}@{scale}: {r:?}");
          assert!(r.min.y >= STRIP - 0.01, "{n} lies under the strip at {w}x{h}@{scale}");
        }
        for (i, (a, an)) in shown.iter().enumerate() {
          for (b, bn) in &shown[i + 1..] {
            assert!(!a.intersects(*b) || a.intersect(*b).area() <= 0.5, "{an} and {bn} overlap at {w}x{h}@{scale}");
          }
        }
        assert_eq!(l.viewport().center(), window.center(), "the viewport's centre is the centre of its rectangle");
        // the strip holds what it shows
        let tools: f32 = TOOL_KINDS[..l.strip.tool_kinds].iter().map(|t| t.1.len() as f32 * TOOL_W + TOOL_GAP).sum();
        let menus = if l.strip.menu_button { MENU_BUTTON_W } else { menus_width(&names) };
        let need = NAME_W + menus + tools + FIELD_W + WINDOW_BUTTONS_W + if l.strip.file_name { FILE_W } else { 0.0 };
        assert!(need <= w as f32 + 0.5, "the strip's parts fit at {w}: {need}");
        assert!(l.free.width() > 0.0 && l.free.height() > 0.0);
      }
    }
  }
}

#[test]
fn under_1920_the_switches_leave_first_and_under_1280_one_menu_button() {
  let k = Keymap::default();
  let names: Vec<&str> = k.menus().iter().map(|m| m.0).collect();
  let b = Board::default();
  assert_eq!(layout(vec2(2560.0, 1440.0), 1.0, &b, &names).strip.tool_kinds, 4);
  assert!(layout(vec2(1700.0, 1000.0), 1.0, &b, &names).strip.tool_kinds < 4, "a kind has left");
  assert!(!layout(vec2(1300.0, 800.0), 1.0, &b, &names).strip.menu_button);
  assert!(layout(vec2(1200.0, 800.0), 1.0, &b, &names).strip.menu_button);
}
