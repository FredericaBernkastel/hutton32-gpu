//! The product's tokens (ui/spec.html, The kit), exported from the specification into
//! `data/tokens.json` and held equal to it by a test: colours, faces and sizes, as egui's style.

use std::{collections::BTreeMap, sync::OnceLock};

use egui::{Color32, FontFamily, FontId};

pub const TOKENS: &str = include_str!("../../data/tokens.json");

/// The token block, parsed once.
pub fn tokens() -> &'static BTreeMap<String, String> {
  static T: OnceLock<BTreeMap<String, String>> = OnceLock::new();
  T.get_or_init(|| {
    let v: BTreeMap<String, BTreeMap<String, String>> = serde_json::from_str(TOKENS).expect("data/tokens.json, exported from ui/spec.html");
    v.get(".app").cloned().unwrap_or_default()
  })
}

/// A colour token, `#RRGGBB`.
pub fn color(name: &str) -> Color32 {
  let hex = tokens().get(name).map(|s| s.trim().trim_start_matches('#').to_string()).unwrap_or_default();
  let v = u32::from_str_radix(&hex, 16).unwrap_or(0xFF00FF);
  Color32::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
}

/// A size token in pixels (`12px`), as points.
pub fn size(name: &str) -> f32 {
  tokens().get(name).and_then(|s| s.trim().trim_end_matches("px").parse().ok()).unwrap_or(12.0)
}

/// The kit's colours by role.
pub struct Ink;

impl Ink {
  pub fn bg() -> Color32 {
    color("--c-bg")
  }
  pub fn plate() -> Color32 {
    color("--c-bg2")
  }
  pub fn raised() -> Color32 {
    color("--c-bg3")
  }
  pub fn line() -> Color32 {
    color("--c-line")
  }
  pub fn ink() -> Color32 {
    color("--c-ink")
  }
  pub fn ink2() -> Color32 {
    color("--c-ink2")
  }
  pub fn ink3() -> Color32 {
    color("--c-ink3")
  }
  pub fn holo() -> Color32 {
    color("--c-holo")
  }
  pub fn accent() -> Color32 {
    color("--c-accent")
  }
  pub fn on_accent() -> Color32 {
    color("--c-on-accent")
  }
  pub fn warn() -> Color32 {
    color("--c-warn")
  }
  pub fn good() -> Color32 {
    color("--c-good")
  }
  pub fn hot() -> Color32 {
    color("--c-hot")
  }
}

/// The faces: Rajdhani for words, Cascadia Mono for file names and numbers that line up.
pub fn body() -> FontId {
  FontId::new(size("--k-t-body") + 2.0, FontFamily::Proportional)
}
pub fn label() -> FontId {
  FontId::new(size("--k-t-label"), FontFamily::Proportional)
}
pub fn cap() -> FontId {
  FontId::new(size("--k-t-cap") + 2.0, FontFamily::Proportional)
}
pub fn num() -> FontId {
  FontId::new(size("--k-t-num") - 4.0, FontFamily::Proportional)
}
pub fn head() -> FontId {
  FontId::new(size("--k-t-head") - 8.0, FontFamily::Proportional)
}
pub fn big() -> FontId {
  FontId::new(size("--k-t-big"), FontFamily::Proportional)
}
pub fn mono() -> FontId {
  FontId::new(size("--k-t-body") + 1.0, FontFamily::Monospace)
}

/// The family numbers are set in: Share Tech Mono (decided 2026-12-06), every digit as wide as the
/// others, so that a number that changes keeps the width and the place of each of its digits.
pub fn numbers() -> FontFamily {
  FontFamily::Name("numbers".into())
}

/// How large a number among words is set: Share Tech Mono's capitals stand at 0.70 of its size,
/// Rajdhani's at 0.64, so at 0.92 of the words' size its digits are as tall as their capitals.
pub const NUM_SCALE: f32 = 0.92;

/// The numbers' face at the size of `font`.
pub fn num_of(font: &FontId) -> FontId {
  FontId::new(font.size, numbers())
}

/// Whether the character at `i` belongs to a number: a digit, or a comma or a point between two.
fn numeric(chars: &[char], i: usize) -> bool {
  let c = chars[i];
  if c.is_ascii_digit() {
    return true;
  }
  matches!(c, ',' | '.') && i > 0 && i + 1 < chars.len() && chars[i - 1].is_ascii_digit() && chars[i + 1].is_ascii_digit()
}

/// Whether a character joins a run of digits to a name (`hutton32b`, `golly-5.1-win`): a run
/// that touches one is part of the name, set in the name's face.
fn joins(c: Option<&char>) -> bool {
  c.is_some_and(|c| c.is_alphabetic() || matches!(c, '_' | '-'))
}

/// `text` laid out with its words in `font` and its numbers in the numbers' face, as tall as the
/// words' capitals.
pub fn job(text: &str, font: FontId, color: Color32) -> egui::text::LayoutJob {
  let chars: Vec<char> = text.chars().collect();
  let mono = FontId::new(font.size * NUM_SCALE, numbers());
  let mut job = egui::text::LayoutJob::default();
  let mut i = 0;
  while i < chars.len() {
    let n = numeric(&chars, i);
    let start = i;
    while i < chars.len() && numeric(&chars, i) == n {
      i += 1;
    }
    let run: String = chars[start..i].iter().collect();
    let in_name = n && (joins(start.checked_sub(1).and_then(|k| chars.get(k))) || joins(chars.get(i)));
    let f = if n && !in_name { mono.clone() } else { font.clone() };
    job.append(&run, 0.0, egui::TextFormat { font_id: f, color, ..Default::default() });
  }
  job
}

/// Share Tech Mono (Carrois Type Design, SIL Open Font Licence 1.1), shipped with the program: the
/// numbers' face.
pub const SHARE_TECH_MONO: &[u8] = include_bytes!("../../fonts/share-tech-mono/ShareTechMono-Regular.ttf");

/// Rajdhani, shipped with the program.
pub const RAJDHANI_MEDIUM: &[u8] = include_bytes!("../../fonts/rajdhani/Rajdhani-Medium.ttf");
pub const RAJDHANI_SEMIBOLD: &[u8] = include_bytes!("../../fonts/rajdhani/Rajdhani-SemiBold.ttf");

/// The fonts and the style of the kit on an egui context. `mono`: Cascadia Mono's bytes, where
/// Windows has it.
pub fn install(ctx: &egui::Context, cascadia: Option<Vec<u8>>) {
  let mut fonts = egui::FontDefinitions::default();
  fonts.font_data.insert("rajdhani".into(), egui::FontData::from_static(RAJDHANI_MEDIUM).into());
  fonts.font_data.insert("rajdhani-semibold".into(), egui::FontData::from_static(RAJDHANI_SEMIBOLD).into());
  fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "rajdhani".into());
  fonts.font_data.insert("share-tech-mono".into(), egui::FontData::from_static(SHARE_TECH_MONO).into());
  // the numbers' family: Share Tech Mono, and Rajdhani for a sign it lacks
  fonts.families.insert(numbers(), vec!["share-tech-mono".into(), "rajdhani".into()]);
  if let Some(m) = cascadia {
    fonts.font_data.insert("cascadia".into(), egui::FontData::from_owned(m).into());
    fonts.families.entry(FontFamily::Monospace).or_default().insert(0, "cascadia".into());
    // the arrows of the keys and the signs the faces lack, last in the words' family
    fonts.families.entry(FontFamily::Proportional).or_default().push("cascadia".into());
  }
  ctx.set_fonts(fonts);
  let mut style = (*ctx.global_style()).clone();
  let v = &mut style.visuals;
  *v = egui::Visuals::dark();
  v.panel_fill = Ink::plate();
  v.window_fill = Ink::plate();
  v.extreme_bg_color = color("--c-sunk");
  v.faint_bg_color = Ink::raised();
  v.override_text_color = Some(Ink::ink());
  v.window_stroke = egui::Stroke::new(1.0, Ink::line());
  v.selection.bg_fill = Ink::accent().gamma_multiply(0.35);
  v.selection.stroke = egui::Stroke::new(1.0, Ink::accent());
  v.hyperlink_color = Ink::accent();
  v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, Ink::line());
  v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, Ink::ink2());
  v.widgets.inactive.bg_fill = Ink::raised();
  v.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
  v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, Ink::ink());
  v.widgets.hovered.bg_fill = Ink::holo().gamma_multiply(0.30);
  v.widgets.hovered.weak_bg_fill = Ink::holo().gamma_multiply(0.20);
  v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, Ink::holo());
  v.widgets.active.bg_fill = Ink::accent().gamma_multiply(0.4);
  v.widgets.active.weak_bg_fill = Ink::accent().gamma_multiply(0.3);
  for w in [&mut v.widgets.noninteractive, &mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
    w.corner_radius = egui::CornerRadius::ZERO;
  }
  v.window_corner_radius = egui::CornerRadius::ZERO;
  v.menu_corner_radius = egui::CornerRadius::ZERO;
  v.popup_shadow = egui::Shadow::NONE;
  v.window_shadow = egui::Shadow::NONE;
  style.text_styles.insert(egui::TextStyle::Body, body());
  style.text_styles.insert(egui::TextStyle::Button, body());
  style.text_styles.insert(egui::TextStyle::Small, cap());
  style.text_styles.insert(egui::TextStyle::Heading, head());
  style.text_styles.insert(egui::TextStyle::Monospace, mono());
  style.spacing.item_spacing = egui::vec2(6.0, 4.0);
  style.spacing.button_padding = egui::vec2(6.0, 3.0);
  // the tip: the pointer at rest for 0.4 s
  style.interaction.tooltip_delay = 0.4;
  style.interaction.show_tooltips_only_when_still = true;
  ctx.set_global_style(style);
}
