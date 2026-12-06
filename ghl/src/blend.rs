//! The generations within a frame, counted where plain cells step them ([`crate::Universe::blend_begin`],
//! [`crate::Universe::blend_take`]): for each cell of a view that changed, how many of the frame's
//! generations it held each state.
//!
//! Plain cells hold every generation anyway. After each one they note the cells of the view that
//! changed (a tile's two states compared, the grid of bytes' list of changes); a cell that did not
//! change held one state throughout, the frame's own, and costs nothing. The counts come from the
//! changes and the view's cells at the start. The recursion and the GPU leap over generations: a
//! stride they ran has no counts ([`NoBlend::Leapt`]).

use crate::{
  blocks::{rgb9e5, Palette},
  Rect,
};

/// The most generations a blend counts: more in a frame and it has none ([`NoBlend::Long`]).
pub const MAX_BLEND: u32 = 64;

/// Changes noted at most (8 bytes each): a frame whose view changes more has no blend.
const MAX_CHANGES: usize = 1 << 24;

/// No change: the end of a cell's list.
const NONE: u32 = u32::MAX;

/// A frame's generations, counted for the cells of its view that changed.
#[derive(Clone, Debug, PartialEq)]
pub struct Blend {
  /// the generations counted: those since the frame before, 1 to [`MAX_BLEND`]
  pub generations: u32,
  /// the cells of the view that changed within them, by index (row by row), in the order of their
  /// first change; every other cell held one state throughout, the frame's own
  pub changed: Vec<u32>,
  /// the counts of the changed cells, one per cell of `changed`
  pub counts: BlendCells,
}

/// The counts of a [`Blend`]'s changed cells.
#[derive(Clone, Debug, PartialEq)]
pub enum BlendCells {
  /// a rule of two states: the generations each was live, 0 to `generations`
  Live(Vec<u8>),
  /// a rule of more states: each one's colour over the generations, RGB9E5 in linear light
  /// ([`crate::blocks`]): the mean of the colours of the states it held, each weighed by the square
  /// root of the generations it held it, state 0 included, so that a state held one generation in
  /// 64 weighs an eighth and what moved leaves a trail
  Lifted(Vec<u32>),
}

/// Why a frame has no blend: it shows its last generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoBlend {
  /// no generation since the frame before
  Still,
  /// the recursion or the GPU ran some of the frame's generations, leaping over the ones between
  Leapt,
  /// more than [`MAX_BLEND`] generations, or more changes than are noted
  Long,
  /// a view of blocks: a blend is of single cells
  Zoomed,
  /// the cells were edited, loaded or rewound since the frame before
  Edited,
}

/// The cells of a view being counted: the state at the start, the changes since, a list per cell.
pub(crate) struct Recording {
  rect: Rect,
  /// the generation the recording starts at
  pub(crate) start_generation: u64,
  start: Vec<u8>,
  /// generations noted
  pub(crate) gens: u32,
  /// per cell, its last change in `changes`
  last: Vec<u32>,
  /// the cells that changed, in the order of their first change
  touched: Vec<u32>,
  /// `previous << 32 | generation << 8 | state`: the cell is in `state` from `generation` on (1 to
  /// `gens`); `previous` is its change before
  changes: Vec<u64>,
  pub(crate) broken: Option<NoBlend>,
}

impl Recording {
  /// From `cells`, the view `rect`'s states at `generation`.
  pub(crate) fn new(rect: Rect, generation: u64, cells: Vec<u8>) -> Recording {
    debug_assert_eq!(cells.len() as u64, rect.area());
    let n = cells.len();
    Recording { rect, start_generation: generation, start: cells, gens: 0, last: vec![NONE; n], touched: Vec::new(), changes: Vec::new(), broken: None }
  }

  pub(crate) fn rect(&self) -> Rect {
    self.rect
  }

  /// Whether `n` more generations can be noted; if not the recording is broken.
  pub(crate) fn room(&mut self, n: u64) -> bool {
    if self.broken.is_none() && self.gens as u64 + n > MAX_BLEND as u64 {
      self.broken = Some(NoBlend::Long);
    }
    self.broken.is_none()
  }

  /// A generation noted: its changes follow ([`Recording::change`]).
  pub(crate) fn next(&mut self) {
    self.gens += 1;
  }

  /// Cell `(x, y)` (absolute) is in `state` from the generation last noted on.
  #[inline]
  pub(crate) fn change(&mut self, x: i64, y: i64, state: u8) {
    let (i, j) = (x - self.rect.x, y - self.rect.y);
    if i < 0 || j < 0 || i as u64 >= self.rect.w || j as u64 >= self.rect.h || self.broken.is_some() {
      return;
    }
    if self.changes.len() >= MAX_CHANGES {
      self.broken = Some(NoBlend::Long);
      return;
    }
    let cell = (j as u64 * self.rect.w + i as u64) as usize;
    let prev = self.last[cell];
    if prev == NONE {
      self.touched.push(cell as u32);
    }
    self.last[cell] = self.changes.len() as u32;
    self.changes.push((prev as u64) << 32 | (self.gens as u64) << 8 | state as u64);
  }

  /// The generations cell `cell` held each state, over generations 1 to `gens`, into `held`; the
  /// cell's start becomes its last state and its list is emptied.
  fn runs(&mut self, cell: usize, list: &mut Vec<(u32, u8)>, held: &mut Vec<(u8, u32)>) {
    list.clear();
    let mut c = self.last[cell];
    while c != NONE {
      let v = self.changes[c as usize];
      list.push(((v >> 8 & 0xff) as u32, v as u8));
      c = (v >> 32) as u32;
    }
    held.clear();
    let mut add = |s: u8, g: u32| match held.iter_mut().find(|e| e.0 == s) {
      Some(e) => e.1 += g,
      None => held.push((s, g)),
    };
    let (mut s, mut from) = (self.start[cell], 1u32);
    for &(g, to) in list.iter().rev() {
      add(s, g - from);
      (s, from) = (to, g);
    }
    add(s, self.gens + 1 - from);
    self.start[cell] = s;
    self.last[cell] = NONE;
  }

  /// The counts, for a rule of `states` states coloured by `palette` (linear light), and the
  /// recording of the next frame's generations from where this one ends.
  pub(crate) fn take(mut self, states: u32, palette: &Palette) -> (Result<Blend, NoBlend>, Option<Recording>) {
    if let Some(why) = self.broken {
      return (Err(why), None);
    }
    let k = self.gens;
    if k == 0 {
      return (Err(NoBlend::Still), Some(self));
    }
    let changed = std::mem::take(&mut self.touched);
    let (mut list, mut held) = (Vec::new(), Vec::new());
    let counts = if states <= 2 {
      let mut live = Vec::with_capacity(changed.len());
      for &c in &changed {
        self.runs(c as usize, &mut list, &mut held);
        live.push(held.iter().filter(|e| e.0 != 0).map(|e| e.1).sum::<u32>() as u8);
      }
      BlendCells::Live(live)
    } else {
      let roots: Vec<f32> = (0..=MAX_BLEND).map(|g| (g as f32).sqrt()).collect();
      let mut lifted = Vec::with_capacity(changed.len());
      for &c in &changed {
        self.runs(c as usize, &mut list, &mut held);
        let (mut rgb, mut w) = ([0f32; 3], 0f32);
        for &(s, g) in &held {
          let (r, p) = (roots[g as usize], palette.of(s));
          rgb = [rgb[0] + p[0] * r, rgb[1] + p[1] * r, rgb[2] + p[2] * r];
          w += r;
        }
        lifted.push(rgb9e5(rgb.map(|v| v / w)));
      }
      BlendCells::Lifted(lifted)
    };
    self.changes.clear();
    self.touched = Vec::with_capacity(changed.len());
    self.start_generation += k as u64;
    self.gens = 0;
    (Ok(Blend { generations: k, changed, counts }), Some(self))
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::blocks::rgb9e5_to_rgb;

  #[test]
  fn counts_from_changes() {
    // three cells; cell 1 goes live at generation 2 and dies at 5, of 6
    let rect = Rect::new(10, 20, 3, 1);
    let mut r = Recording::new(rect, 100, vec![1, 0, 0]);
    for g in 1..=6 {
      assert!(r.room(1));
      r.next();
      if g == 2 {
        r.change(11, 20, 1);
      }
      if g == 5 {
        r.change(11, 20, 0);
      }
      // outside the view: not noted
      r.change(13, 20, 1);
    }
    let pal = Palette::new(&[[0.0; 3], [1.0, 1.0, 1.0]]);
    let (b, next) = r.take(2, &pal);
    assert_eq!(b, Ok(Blend { generations: 6, changed: vec![1], counts: BlendCells::Live(vec![3]) }));
    // the next frame from where this one ends
    let mut next = next.unwrap();
    assert_eq!((next.start_generation, next.start.as_slice()), (106, &[1u8, 0, 0][..]));
    next.next();
    next.change(12, 20, 1);
    let (b, _) = next.take(2, &pal);
    assert_eq!(b, Ok(Blend { generations: 1, changed: vec![2], counts: BlendCells::Live(vec![1]) }));
    // many states: a state held 1 generation of 4 weighs 1 against sqrt(3)
    let mut r = Recording::new(rect, 0, vec![2, 0, 0]);
    for g in 1..=4 {
      r.next();
      if g == 4 {
        r.change(10, 20, 3);
      }
    }
    let pal = Palette::new(&[[0.0; 3], [0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let Ok(Blend { generations: 4, changed, counts: BlendCells::Lifted(c) }) = r.take(4, &pal).0 else { panic!() };
    assert_eq!(changed, [0]);
    let got = rgb9e5_to_rgb(c[0]);
    let w = 3f32.sqrt() + 1.0;
    assert!((got[0] - 3f32.sqrt() / w).abs() < 0.003 && (got[1] - 1.0 / w).abs() < 0.003, "{got:?}");
    // a state that comes back is weighed by the root of all its generations, not of each run
    let mut r = Recording::new(rect, 0, vec![2, 0, 0]);
    for g in 1..=4 {
      r.next();
      match g {
        2 => r.change(10, 20, 3),
        3 => r.change(10, 20, 2),
        _ => {}
      }
    }
    let Ok(Blend { counts: BlendCells::Lifted(c), .. }) = r.take(4, &pal).0 else { panic!() };
    assert!((rgb9e5_to_rgb(c[0])[0] - 3f32.sqrt() / w).abs() < 0.003);
    // too long
    let mut r = Recording::new(rect, 0, vec![0, 0, 0]);
    assert!(r.room(64) && !r.room(65));
    assert_eq!(r.take(2, &pal).0, Err(NoBlend::Long));
  }
}
