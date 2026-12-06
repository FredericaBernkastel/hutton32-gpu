//! The view: the cell at the viewport's centre (kept as a whole cell and a fraction, so that the
//! far edge of the universe is as exact as the origin), and the scale (ui/spec.html, Viewport,
//! Coordinates). Everything a pixel means is computed here, in device pixels.

use ghl::live::View;

use super::values::{self, HALF};

/// The scale: whole device pixels a cell, a power of two of cells a pixel, or a scale between two
/// powers of two (ui/spec.html, Scale and antialiasing: above one pixel a cell the scale is a
/// whole number; under it, any).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
  /// `n` pixels a cell, n ≥ 1
  Px(u32),
  /// `2^k` cells a pixel, k ≥ 1
  Cells(u32),
  /// `2^(q/256)` cells a pixel, `q` no multiple of 256: between two powers of two
  Fine(u32),
}

/// The largest scale: 64 pixels a cell; the smallest: the universe in a pixel.
pub const MAX_PX: u32 = 64;
pub const MAX_LEVEL: u32 = 62;
/// A power of two in the steps of [`Scale::Fine`].
pub const FINE: u32 = 256;

impl Scale {
  /// A scale of `2^(q/256)` cells a pixel: a power of two where `q` is a multiple of 256, one
  /// pixel a cell at or under none.
  pub fn of_fine(q: i64) -> Scale {
    if q <= 0 {
      Scale::Px(1)
    } else if q % FINE as i64 == 0 {
      Scale::Cells(((q / FINE as i64) as u32).min(MAX_LEVEL))
    } else {
      Scale::Fine((q as u32).min(MAX_LEVEL * FINE))
    }
  }
  /// The scale in steps of a 256th of a power of two of cells a pixel (under one cell a pixel: 0).
  pub fn fine(self) -> i64 {
    match self {
      Scale::Px(_) => 0,
      Scale::Cells(k) => (k * FINE) as i64,
      Scale::Fine(q) => q as i64,
    }
  }
  pub fn zoom_in(self) -> Scale {
    match self {
      Scale::Px(n) => Scale::Px((n * 2).min(MAX_PX)),
      Scale::Cells(1) => Scale::Px(1),
      Scale::Cells(k) => Scale::Cells(k - 1),
      Scale::Fine(q) => Scale::of_fine(q as i64 - FINE as i64),
    }
  }
  pub fn zoom_out(self) -> Scale {
    match self {
      Scale::Px(1) => Scale::Cells(1),
      Scale::Px(n) => Scale::Px(n / 2),
      Scale::Cells(k) => Scale::Cells((k + 1).min(MAX_LEVEL)),
      Scale::Fine(q) => Scale::of_fine(q as i64 + FINE as i64),
    }
  }
  /// A step of the wheel with Ctrl held: a pixel a cell more or less above one pixel a cell, a
  /// quarter of a power of two under it.
  pub fn nudge(self, inward: bool) -> Scale {
    match (self, inward) {
      (Scale::Px(n), true) => Scale::Px((n + 1).min(MAX_PX)),
      (Scale::Px(1), false) => Scale::Fine(FINE / 4),
      (Scale::Px(n), false) => Scale::Px(n - 1),
      (s, true) => Scale::of_fine(s.fine() - FINE as i64 / 4),
      (s, false) => Scale::of_fine(s.fine() + FINE as i64 / 4),
    }
  }
  /// As the settings keep it: positive pixels a cell, negative -k, under -1,000,000 a fine scale.
  pub fn code(self) -> i32 {
    match self {
      Scale::Px(n) => n as i32,
      Scale::Cells(k) => -(k as i32),
      Scale::Fine(q) => -1_000_000 - q as i32,
    }
  }
  pub fn from_code(c: i32) -> Scale {
    if c >= 1 {
      Scale::Px((c as u32).min(MAX_PX))
    } else if c <= -1_000_000 {
      Scale::of_fine((-(c as i64)) - 1_000_000)
    } else if c <= -1 {
      Scale::Cells(((-c) as u32).min(MAX_LEVEL))
    } else {
      Scale::Px(1)
    }
  }
  /// Cells a pixel, as a float (a pixel a cell is 1, 3 pixels a cell 1/3).
  pub fn cells_per_px(self) -> f64 {
    match self {
      Scale::Px(n) => 1.0 / n as f64,
      Scale::Cells(k) => (2f64).powi(k as i32),
      Scale::Fine(q) => (2f64).powf(q as f64 / FINE as f64),
    }
  }
  /// The level of the blocks a frame is asked for at this scale, and the device pixels a block
  /// is drawn with: a cell of whole pixels, a block a pixel, or between two powers of two the
  /// nearer level, its picture filtered to the scale.
  pub fn level(self) -> (u32, f64) {
    match self {
      Scale::Px(n) => (0, n as f64),
      Scale::Cells(k) => (k, 1.0),
      Scale::Fine(q) => {
        let z = q as f64 / FINE as f64;
        let k = z.round();
        (k as u32, (2f64).powf(k - z))
      }
    }
  }
  /// As the readout says it.
  pub fn describe(self) -> String {
    match self {
      Scale::Px(1) => "1 pixel a cell".into(),
      Scale::Px(n) => format!("{n} pixels a cell"),
      Scale::Cells(k) => format!("2^{k} cells a pixel"),
      Scale::Fine(q) if q < 10 * FINE => format!("{} cells a pixel", values::decimal(self.cells_per_px(), 3)),
      Scale::Fine(q) => format!("2^{} cells a pixel", values::decimal(q as f64 / FINE as f64, 2)),
    }
  }
}

/// A position in the universe: a whole cell and a fraction in [0, 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pos {
  pub c: i64,
  pub f: f64,
}

impl Pos {
  pub fn cell(c: i64) -> Pos {
    Pos { c, f: 0.0 }
  }
  /// The middle of cell `c`.
  pub fn mid(c: i64) -> Pos {
    Pos { c, f: 0.5 }
  }
  /// Moved by `whole` cells and `frac` more, kept inside the universe.
  pub fn add(self, whole: i128, frac: f64) -> Pos {
    let mut f = self.f + frac;
    let carry = f.floor();
    f -= carry;
    let c = (self.c as i128 + whole + carry as i128).clamp(-HALF, HALF - 1);
    Pos { c: c as i64, f: if f >= 1.0 { 0.0 } else { f } }
  }
  /// Moved by `d` cells, `d` a float that may be large.
  pub fn add_f(self, d: f64) -> Pos {
    let w = d.floor();
    self.add(w as i128, d - w)
  }
}

/// The view: the position at the viewport's centre and the scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewState {
  pub x: Pos,
  pub y: Pos,
  pub scale: Scale,
}

/// A view of the window's cells as the session takes it, and where its first pixel lands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
  pub view: View,
  /// the device pixel where the left (top) edge of the view's first cell or block lies
  pub px0: f64,
  pub py0: f64,
  /// device pixels a cell or block is drawn with
  pub cell_px: f64,
}

/// One axis of a view: the first block (a cell at level 0), how many, the device pixel its edge
/// lies at, and the pixels a block is drawn with.
fn axis(p: Pos, scale: Scale, size_px: f64) -> (i64, u32, f64, f64) {
  let (k, b) = scale.level();
  let s = 1i128 << k;
  let q = (p.c as i128).div_euclid(s);
  let r = (p.c as i128).rem_euclid(s);
  // where the centre is within its block, in blocks
  let inner = (r as f64 + p.f) / s as f64;
  let fl = (inner - size_px / (2.0 * b)).floor();
  let b0 = q + fl as i128;
  let px0 = (fl - inner) * b + size_px / 2.0;
  let count = (size_px / b).ceil() as u32 + 2;
  let lim = if k == 0 { (-HALF, HALF - 1) } else { (i64::MIN as i128, i64::MAX as i128) };
  (b0.clamp(lim.0, lim.1) as i64, count, px0, b)
}

/// A distance of `d` device pixels at `scale`, as whole cells and a fraction more.
fn cells_of(scale: Scale, d: f64) -> (i128, f64) {
  let (k, b) = scale.level();
  let blocks = d / b;
  let w = blocks.floor();
  // the whole blocks as whole cells, exactly; the fraction of a block as a float
  (w as i128 * (1i128 << k), (blocks - w) * (1i128 << k) as f64)
}

impl ViewState {
  pub fn centred(x: i64, y: i64, scale: Scale) -> ViewState {
    ViewState { x: Pos::mid(x), y: Pos::mid(y), scale }
  }

  /// The session's view for a viewport of `w × h` device pixels.
  pub fn placed(&self, w: f64, h: f64) -> Placed {
    let (x0, cw, px0, cell) = axis(self.x, self.scale, w);
    let (y0, ch, py0, _) = axis(self.y, self.scale, h);
    let level = self.scale.level().0;
    Placed { view: View { x: x0, y: y0, w: cw, h: ch, level }, px0, py0, cell_px: cell }
  }

  /// The universe's coordinate under device pixel `p` along one axis.
  fn at(p: Pos, scale: Scale, size_px: f64, px: f64) -> Pos {
    let (w, f) = cells_of(scale, px - size_px / 2.0);
    p.add(w, f)
  }

  /// The cell under device pixel `(px, py)` of a `w × h` viewport.
  pub fn cell_at(&self, w: f64, h: f64, px: f64, py: f64) -> (i64, i64) {
    (Self::at(self.x, self.scale, w, px).c, Self::at(self.y, self.scale, h, py).c)
  }

  /// The device pixel of the middle of cell `(x, y)` (it may be far outside the viewport).
  pub fn pixel_of(&self, w: f64, h: f64, x: i64, y: i64) -> (f64, f64) {
    let f = |p: Pos, c: i64, size: f64| -> f64 {
      let d = (c as i128 - p.c as i128) as f64 + 0.5 - p.f;
      size / 2.0 + d / self.scale.cells_per_px()
    };
    (f(self.x, x, w), f(self.y, y, h))
  }

  /// Change the scale, keeping the universe's point under device pixel `(px, py)` under it.
  pub fn zoom_to(&mut self, scale: Scale, w: f64, h: f64, px: f64, py: f64) {
    let ux = Self::at(self.x, self.scale, w, px);
    let uy = Self::at(self.y, self.scale, h, py);
    let old = self.scale;
    self.scale = scale;
    // the centre is the point, less the pixel's distance at the new scale
    let back = |u: Pos, d: f64| -> Pos {
      let (w, f) = cells_of(scale, d);
      u.add(-w, -f)
    };
    self.x = back(ux, px - w / 2.0);
    self.y = back(uy, py - h / 2.0);
    let _ = old;
  }

  /// Move by device pixels: the cells move with them.
  pub fn pan_px(&mut self, dx: f64, dy: f64) {
    let scale = self.scale;
    let by = |p: Pos, d: f64| -> Pos {
      let (w, f) = cells_of(scale, d);
      p.add(w, f)
    };
    self.x = by(self.x, dx);
    self.y = by(self.y, dy);
  }

  /// Move by whole cells.
  pub fn pan_cells(&mut self, dx: i128, dy: i128) {
    self.x = self.x.add(dx, 0.0);
    self.y = self.y.add(dy, 0.0);
  }

  /// Whole cells a viewport of `px` device pixels shows along one axis, at least one.
  pub fn cells_across(&self, px: f64) -> i128 {
    let (k, b) = self.scale.level();
    (((px / b).floor() as i128) << k).max(1)
  }

  /// The view that holds a box of cells whole in a region of device pixels: the largest whole
  /// number of pixels a cell, or under one, the fewest cells a pixel, a power of two; the box's
  /// middle at the region's middle.
  pub fn fitting(bx: i64, by: i64, bw: u64, bh: u64, w: f64, h: f64, region: (f64, f64, f64, f64)) -> ViewState {
    let (rx, ry, rw, rh) = region;
    let (bw, bh) = (bw.max(1) as f64, bh.max(1) as f64);
    let n = (rw / bw).min(rh / bh).floor();
    let scale = if n >= 1.0 {
      Scale::Px((n as u32).min(MAX_PX))
    } else {
      // two blocks of slack for where the box falls across the blocks
      let mut k = 1;
      while k < MAX_LEVEL && (bw / (2f64).powi(k as i32) + 2.0 > rw || bh / (2f64).powi(k as i32) + 2.0 > rh) {
        k += 1;
      }
      Scale::Cells(k)
    };
    // the box's middle: its corner plus half its size, exactly
    let mid = |c: i64, size: u64| Pos::cell(c).add((size / 2) as i128, if size % 2 == 1 { 0.5 } else { 0.0 });
    let mx = mid(bx, bw as u64);
    let my = mid(by, bh as u64);
    let mut v = ViewState { x: mx, y: my, scale };
    // the region's middle may not be the viewport's: the box goes to the region's
    let (cx, cy) = (rx + rw / 2.0, ry + rh / 2.0);
    v.pan_px(w / 2.0 - cx, h / 2.0 - cy);
    v
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_cell_is_where_its_pixel_says() {
    let v = ViewState::centred(100, -50, Scale::Px(4));
    let (w, h) = (800.0, 600.0);
    let (px, py) = v.pixel_of(w, h, 103, -50);
    assert_eq!(v.cell_at(w, h, px, py), (103, -50));
    let p = v.placed(w, h);
    // the view's first cell starts where `px0` says
    let x_first = v.cell_at(w, h, p.px0 + 0.5, p.py0 + 0.5);
    assert_eq!(x_first, (p.view.x, p.view.y));
  }

  #[test]
  fn zoom_keeps_the_cell_under_the_pointer() {
    let mut v = ViewState::centred(0, 0, Scale::Px(3));
    let (w, h) = (1000.0, 700.0);
    let c = v.cell_at(w, h, 123.0, 456.0);
    v.zoom_to(Scale::Px(6), w, h, 123.0, 456.0);
    assert_eq!(v.cell_at(w, h, 123.0, 456.0), c);
    v.zoom_to(Scale::Cells(3), w, h, 123.0, 456.0);
    let c3 = v.cell_at(w, h, 123.0, 456.0);
    assert!((c3.0 - c.0).abs() <= 8 && (c3.1 - c.1).abs() <= 8);
  }

  #[test]
  fn far_out_is_as_exact_as_the_origin() {
    let far = (1i64 << 61) - 1000;
    let mut v = ViewState::centred(far, -far, Scale::Px(1));
    v.pan_px(10.0, 0.0);
    assert_eq!(v.x.c, far + 10);
    let p = v.placed(640.0, 360.0);
    assert_eq!(p.view.x, far + 10 - 320);
  }
}
