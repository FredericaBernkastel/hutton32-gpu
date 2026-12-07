//! Plain cells by events, for rules without a gate network: one state per cell in a rectangle that
//! grows, and each generation only the cells are evaluated whose neighbourhood changed in the one
//! before. A turmite, an ant or a worm changes a cell or two per generation; the recursion pays
//! some ten table probes per node on every level for it, this pays a few lookups in the rule.
//! Content that changes everywhere costs more here than anywhere else, which is why a bulk run
//! races this engine against the recursion instead of choosing it.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::{
  blend::Recording,
  blocks::{Palette, Sums},
  rule::Rule,
};

/// Cells kept free around the live rectangle: a change this close to the border grows the grid.
const MARGIN: usize = 4;

/// The event-driven plain-cell engine of one rule.
pub struct Sparse {
  rule: Rule,
  /// the neighbourhood's cells in the order of the table's index, as offsets
  offsets: Vec<(i32, i32)>,
  /// the same in the order of the rule's tree, where it has one
  tree_offsets: Vec<(i32, i32)>,
  w: usize,
  h: usize,
  /// the cell of the grid's corner
  x0: i64,
  y0: i64,
  cells: Vec<u8>,
  /// whether a cell is on the list for the next generation
  listed: Vec<u8>,
  active: Vec<u32>,
  next: Vec<u32>,
  changes: Vec<(u32, u8)>,
  /// live cells of each block of 64×64 cells the grid meets, by the cells' own coordinates (the
  /// block `(bx, by)` holds `[64 bx, 64 bx + 64) × [64 by, 64 by + 64)`), row by row from the
  /// block `(bx0, by0)`, `nbw` a row: a copy of the state takes the live blocks, not the grid,
  /// which a mover grows by half again at each border it nears (31 MB for Langton's ant)
  blocks: Vec<u32>,
  /// blocks with a live cell
  live: usize,
  bx0: i64,
  by0: i64,
  nbw: usize,
  /// generations run
  pub gens: u64,
  /// cells evaluated, summed over the generations run
  pub events: u64,
  /// per block, as `blocks`: the stamp of the last change of a cell in it; the stamp moves on with
  /// every generation, edit and layout, and never comes back ([`Sparse::block_version`])
  bver: Vec<u64>,
  stamp: u64,
  /// the cells of a view being counted generation by generation ([`crate::blend`])
  pub(crate) blend: Option<Box<Recording>>,
  /// the LUT is looked up where it has at most this many entries, the tree past that
  /// (`Tuning::lookups.events_lut`)
  lut_max: usize,
}

impl Sparse {
  /// Look the LUT up where it has at most `n` entries, the tree past that.
  pub fn set_lut_max(&mut self, n: usize) {
    self.lut_max = n;
  }

  /// The engine for `rule`; `None` for a rule whose odd generations follow another rule.
  pub fn new(rule: &Rule) -> Option<Sparse> {
    if rule.alternates() {
      return None;
    }
    let offsets: Vec<(i32, i32)> = rule.neighbourhood().fields().iter().map(|p| p.offset()).collect();
    let tree_offsets = match rule.tree() {
      Some(t) => crate::rule::RuleTree::order(t.neighbourhood().neighbours() as u32).iter().map(|p| p.offset()).collect(),
      None => Vec::new(),
    };
    Some(Sparse { rule: rule.clone(), offsets, tree_offsets, w: 0, h: 0, x0: 0, y0: 0, cells: Vec::new(), listed: Vec::new(), active: Vec::new(), next: Vec::new(), changes: Vec::new(), blocks: Vec::new(), live: 0, bx0: 0, by0: 0, nbw: 0, gens: 0, events: 0, bver: Vec::new(), stamp: 0, blend: None, lut_max: 1 << 22 })
  }

  /// Start from the live cells `(x, y, state)` whose bounding box is `[x0, x1) × [y0, y1)`: every
  /// cell that a live cell can influence is evaluated in the first generation.
  pub fn load(&mut self, bbox: (i64, i64, i64, i64), cells: &mut dyn FnMut(&mut dyn FnMut(i64, i64, u8))) {
    let (bx0, by0, bx1, by1) = bbox;
    let m = 2 * MARGIN as i64;
    self.x0 = bx0 - m;
    self.y0 = by0 - m;
    self.w = (bx1 - bx0 + 2 * m).max(1) as usize;
    self.h = (by1 - by0 + 2 * m).max(1) as usize;
    self.cells.clear();
    self.cells.resize(self.w * self.h, 0);
    self.listed.clear();
    self.listed.resize(self.w * self.h, 0);
    self.active.clear();
    self.next.clear();
    self.changes.clear();
    let (w, x0, y0) = (self.w, self.x0, self.y0);
    let grid = &mut self.cells;
    let mut live: Vec<u32> = Vec::new();
    cells(&mut |x, y, s| {
      let i = (y - y0) as usize * w + (x - x0) as usize;
      grid[i] = s;
      live.push(i as u32);
    });
    for i in live {
      self.wake(i);
    }
    std::mem::swap(&mut self.active, &mut self.next);
    self.recount();
  }

  /// The live cells of every block counted again, for a grid laid out anew.
  fn recount(&mut self) {
    self.bx0 = self.x0 >> 6;
    self.by0 = self.y0 >> 6;
    self.nbw = (((self.x0 + self.w as i64 - 1) >> 6) - self.bx0 + 1).max(0) as usize;
    let nbh = (((self.y0 + self.h as i64 - 1) >> 6) - self.by0 + 1).max(0) as usize;
    self.blocks.clear();
    self.blocks.resize(self.nbw * nbh, 0);
    self.stamp += 1;
    self.bver.clear();
    self.bver.resize(self.nbw * nbh, self.stamp);
    for y in 0..self.h {
      let row = &self.cells[y * self.w..(y + 1) * self.w];
      let by = ((self.y0 + y as i64) >> 6) - self.by0;
      for (x, &c) in row.iter().enumerate() {
        if c != 0 {
          let bx = ((self.x0 + x as i64) >> 6) - self.bx0;
          self.blocks[by as usize * self.nbw + bx as usize] += 1;
        }
      }
    }
    self.live = self.blocks.iter().filter(|&&n| n > 0).count();
  }

  /// Cell `i` of the grid goes from state `old` to `new`: its block's count follows.
  #[inline]
  fn count(&mut self, i: usize, old: u8, new: u8) {
    self.count_at(i % self.w, i / self.w, old, new);
  }

  /// [`Sparse::count`] for the cell at `(x, y)` of the grid.
  #[inline]
  fn count_at(&mut self, x: usize, y: usize, old: u8, new: u8) {
    let bx = ((self.x0 + x as i64) >> 6) - self.bx0;
    let by = ((self.y0 + y as i64) >> 6) - self.by0;
    let at = by as usize * self.nbw + bx as usize;
    self.bver[at] = self.stamp;
    if (old == 0) != (new == 0) {
      let b = &mut self.blocks[at];
      if new == 0 {
        *b -= 1;
        self.live -= (*b == 0) as usize;
      } else {
        *b += 1;
        self.live += (*b == 1) as usize;
      }
    }
  }

  /// How many blocks of 64×64 cells hold a live cell.
  pub fn live_block_count(&self) -> usize {
    self.live
  }

  /// The blocks of 64×64 cells that hold a live cell, `(bx, by)` for the cells from
  /// `(64 bx, 64 by)` ([`Sparse::read_rect`] reads one).
  pub fn live_blocks(&self) -> impl Iterator<Item = (i64, i64)> + '_ {
    let nbw = self.nbw.max(1);
    self.blocks.iter().enumerate().filter(|(_, &n)| n > 0).map(move |(b, _)| (self.bx0 + (b % nbw) as i64, self.by0 + (b / nbw) as i64))
  }

  /// List for the next generation every cell whose neighbourhood holds cell `i`.
  #[inline]
  fn wake(&mut self, i: u32) {
    let w = self.w as isize;
    for &(dx, dy) in &self.offsets {
      // the cell that sees `i` at `(dx, dy)` lies at `-(dx, dy)` from it
      let q = (i as isize - dy as isize * w - dx as isize) as usize;
      if self.listed[q] == 0 {
        self.listed[q] = 1;
        self.next.push(q as u32);
      }
    }
  }

  /// Give the grid's memory back: the engine holds no state until the next [`Sparse::load`].
  pub fn release(&mut self) {
    (self.w, self.h) = (0, 0);
    self.cells = Vec::new();
    self.blocks = Vec::new();
    self.bver = Vec::new();
    self.live = 0;
    self.nbw = 0;
    self.listed = Vec::new();
    self.active = Vec::new();
    self.next = Vec::new();
  }

  /// The cells of `[x0, x1) × [y0, y1)` that the next generation evaluates, for introspection.
  pub fn active_in(&self, x0: i64, y0: i64, x1: i64, y1: i64) -> Vec<(i64, i64)> {
    if self.w == 0 {
      return Vec::new();
    }
    self.active.iter().map(|&i| (self.x0 + (i as usize % self.w) as i64, self.y0 + (i as usize / self.w) as i64)).filter(|&(x, y)| x >= x0 && x < x1 && y >= y0 && y < y1).collect()
  }

  /// Cells in the grid.
  pub fn area(&self) -> usize {
    self.w * self.h
  }
  /// Cells the next generation evaluates.
  pub fn active(&self) -> usize {
    self.active.len()
  }
  pub fn memory_bytes(&self) -> u64 {
    (self.cells.capacity() * 2 + (self.active.capacity() + self.next.capacity()) * 4) as u64
  }
  /// Live cells.
  pub fn population(&self) -> u64 {
    self.blocks.iter().map(|&n| n as u64).sum()
  }
  /// The grid: its corner cell, width, height and states, row by row.
  pub fn grid(&self) -> (i64, i64, usize, usize, &[u8]) {
    (self.x0, self.y0, self.w, self.h, &self.cells)
  }

  /// The block of 64×64 cells `(bx, by)` (the cells from `(64 bx, 64 by)`): `None` where it holds
  /// no live cell, else a version that changes whenever a cell in it does and never comes back
  /// (what a frame on the device keeps a copy by).
  pub fn block_version(&self, bx: i64, by: i64) -> Option<u64> {
    let (ix, iy) = (bx - self.bx0, by - self.by0);
    if ix < 0 || iy < 0 || ix >= self.nbw as i64 {
      return None;
    }
    let at = iy as usize * self.nbw + ix as usize;
    (at < self.blocks.len() && self.blocks[at] > 0).then(|| self.bver[at])
  }

  /// The cells of block `(bx, by)` as rows: `planes` planes of 64 rows, bit `x` of a row the cell
  /// at `64 bx + x`.
  pub fn block_rows(&self, bx: i64, by: i64, planes: usize, out: &mut [u64]) {
    out[..planes * 64].fill(0);
    let (cx, cy) = (bx * 64, by * 64);
    let (xa, xb) = (cx.max(self.x0), (cx + 64).min(self.x0 + self.w as i64));
    if xa >= xb {
      return;
    }
    for y in cy.max(self.y0)..(cy + 64).min(self.y0 + self.h as i64) {
      let from = (y - self.y0) as usize * self.w + (xa - self.x0) as usize;
      let row = &self.cells[from..from + (xb - xa) as usize];
      let yy = (y - cy) as usize;
      for (j, &c) in row.iter().enumerate() {
        if c != 0 {
          let x = (xa - cx) as usize + j;
          for (k, r) in out.chunks_exact_mut(64).take(planes).enumerate() {
            r[yy] |= (((c >> k) & 1) as u64) << x;
          }
        }
      }
    }
  }

  // ---- what a front end reads and edits, without a detour through the quadtree ------------------

  /// One state per cell of `[x0, x0 + w) × [y0, y0 + h)`, row by row into `out`.
  pub fn read_rect(&self, x0: i64, y0: i64, w: usize, h: usize, out: &mut [u8]) {
    out[..w * h].fill(0);
    let (xa, xb) = (x0.max(self.x0), (x0 + w as i64).min(self.x0 + self.w as i64));
    if xa >= xb {
      return;
    }
    for y in y0.max(self.y0)..(y0 + h as i64).min(self.y0 + self.h as i64) {
      let from = (y - self.y0) as usize * self.w + (xa - self.x0) as usize;
      let to = (y - y0) as usize * w + (xa - x0) as usize;
      out[to..to + (xb - xa) as usize].copy_from_slice(&self.cells[from..from + (xb - xa) as usize]);
    }
  }

  /// The rectangle of the live cells: `(x0, y0, x1, y1)`, the last two exclusive.
  pub fn bbox(&self) -> Option<(i64, i64, i64, i64)> {
    let row_live = |y: usize| self.cells[y * self.w..(y + 1) * self.w].iter().any(|&c| c != 0);
    let top = (0..self.h).find(|&y| row_live(y))?;
    let bottom = (0..self.h).rev().find(|&y| row_live(y))?;
    let (mut left, mut right) = (self.w, 0usize);
    for y in top..=bottom {
      let row = &self.cells[y * self.w..(y + 1) * self.w];
      if let Some(i) = row[..left].iter().position(|&c| c != 0) {
        left = i;
      }
      if let Some(i) = row[right..].iter().rposition(|&c| c != 0) {
        right = right + i + 1;
      }
    }
    Some((self.x0 + left as i64, self.y0 + top as i64, self.x0 + right as i64, self.y0 + bottom as i64 + 1))
  }

  /// Live cells per block of `2^level` cells a side: block `(i, j)` of `nx × ny` starts at cell
  /// `((bx0 + i) << level, (by0 + j) << level)`.
  pub fn coverage(&self, bx0: i64, by0: i64, level: u32, nx: usize, ny: usize, out: &mut [u32]) {
    out[..nx * ny].fill(0);
    if level >= 40 {
      // one block holds the grid
      let (i, j) = ((self.x0 >> level.min(62)) - bx0, (self.y0 >> level.min(62)) - by0);
      if i >= 0 && j >= 0 && (i as usize) < nx && (j as usize) < ny {
        out[j as usize * nx + i as usize] = self.population().min(u32::MAX as u64) as u32;
      }
      return;
    }
    let (x0, y0) = (bx0 << level, by0 << level);
    let (xa, xb) = (x0.max(self.x0), (x0 + ((nx as i64) << level)).min(self.x0 + self.w as i64));
    if xa >= xb {
      return;
    }
    for y in y0.max(self.y0)..(y0 + ((ny as i64) << level)).min(self.y0 + self.h as i64) {
      let row = &self.cells[(y - self.y0) as usize * self.w..];
      let j = ((y - y0) >> level) as usize;
      let mut x = xa;
      while x < xb {
        // to the end of the block
        let end = ((((x - x0) >> level) + 1) << level).saturating_add(x0).min(xb);
        let n = row[(x - self.x0) as usize..(end - self.x0) as usize].iter().filter(|&&c| c != 0).count() as u32;
        out[j * nx + ((x - x0) >> level) as usize] += n;
        x = end;
      }
    }
  }

  /// [`Sparse::coverage`] with colours: per block, the live cells and the sum of their colours in
  /// `pal`, into `out` ([`crate::Universe::colours`]).
  pub(crate) fn colours(&self, bx0: i64, by0: i64, level: u32, ny: usize, pal: &Palette, out: &mut Sums) {
    let nx = out.nx();
    if level >= 40 {
      // one block holds the grid
      let (i, j) = ((self.x0 >> level.min(62)) - bx0, (self.y0 >> level.min(62)) - by0);
      if i >= 0 && j >= 0 && (i as usize) < nx && (j as usize) < ny {
        let (mut n, mut c) = (0u32, [0f32; 3]);
        for &s in self.cells.iter().filter(|&&s| s != 0) {
          let p = pal.of(s);
          (n, c) = (n.saturating_add(1), [c[0] + p[0], c[1] + p[1], c[2] + p[2]]);
        }
        out.add(j as usize * nx + i as usize, n, c);
      }
      return;
    }
    let (x0, y0) = (bx0 << level, by0 << level);
    let (xa, xb) = (x0.max(self.x0), (x0 + ((nx as i64) << level)).min(self.x0 + self.w as i64));
    if xa >= xb {
      return;
    }
    for y in y0.max(self.y0)..(y0 + ((ny as i64) << level)).min(self.y0 + self.h as i64) {
      let row = &self.cells[(y - self.y0) as usize * self.w..];
      let j = ((y - y0) >> level) as usize;
      let mut x = xa;
      while x < xb {
        // to the end of the block
        let end = ((((x - x0) >> level) + 1) << level).saturating_add(x0).min(xb);
        let (mut n, mut c) = (0u32, [0f32; 3]);
        for &s in row[(x - self.x0) as usize..(end - self.x0) as usize].iter().filter(|&&s| s != 0) {
          let p = pal.of(s);
          (n, c) = (n + 1, [c[0] + p[0], c[1] + p[1], c[2] + p[2]]);
        }
        out.add(j * nx + ((x - x0) >> level) as usize, n, c);
        x = end;
      }
    }
  }

  /// Whether cells in `[x0, x1) × [y0, y1)` can be set without the grid outgrowing `limit` cells.
  pub fn takes(&self, x0: i64, y0: i64, x1: i64, y1: i64, limit: usize) -> bool {
    let m = 2 * MARGIN as i64 + 64;
    let (gx0, gy0) = (self.x0.min(x0 - m), self.y0.min(y0 - m));
    let (gx1, gy1) = ((self.x0 + self.w as i64).max(x1 + m), (self.y0 + self.h as i64).max(y1 + m));
    self.w > 0 && ((gx1 - gx0) as u128 * (gy1 - gy0) as u128) <= limit as u128
  }

  /// Set cells: `((x, y), state)`; the grid grows to hold them. Every cell that sees a changed
  /// cell is evaluated in the next generation, and no other on its account.
  pub fn set_cells(&mut self, cells: &[((i64, i64), u8)]) {
    if cells.is_empty() || self.w == 0 {
      return;
    }
    self.stamp += 1;
    let m = 2 * MARGIN as i64;
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for &((x, y), _) in cells {
      x0 = x0.min(x);
      y0 = y0.min(y);
      x1 = x1.max(x + 1);
      y1 = y1.max(y + 1);
    }
    let (left, top) = ((self.x0 - (x0 - m)).max(0) as usize, (self.y0 - (y0 - m)).max(0) as usize);
    let (right, bottom) = (((x1 + m) - (self.x0 + self.w as i64)).max(0) as usize, ((y1 + m) - (self.y0 + self.h as i64)).max(0) as usize);
    if left + top + right + bottom > 0 {
      self.extend(left, top, right, bottom);
    }
    // the cells on the list wait in `active`: `wake` lists into `next`
    std::mem::swap(&mut self.active, &mut self.next);
    for &((x, y), s) in cells {
      let i = (y - self.y0) as usize * self.w + (x - self.x0) as usize;
      if self.cells[i] != s {
        self.count(i, self.cells[i], s);
        self.cells[i] = s;
        self.wake(i as u32);
      }
    }
    std::mem::swap(&mut self.active, &mut self.next);
  }

  /// Extend the grid by so many cells on each side.
  fn extend(&mut self, left: usize, top: usize, right: usize, bottom: usize) {
    let (w, h) = (self.w, self.h);
    let (nw, nh) = (w + left + right, h + top + bottom);
    let mut cells = vec![0u8; nw * nh];
    for y in 0..h {
      cells[(y + top) * nw + left..(y + top) * nw + left + w].copy_from_slice(&self.cells[y * w..(y + 1) * w]);
    }
    let mut listed = vec![0u8; nw * nh];
    for i in self.active.iter_mut() {
      *i = ((*i as usize / w + top) * nw + *i as usize % w + left) as u32;
      listed[*i as usize] = 1;
    }
    self.cells = cells;
    self.listed = listed;
    self.x0 -= left as i64;
    self.y0 -= top as i64;
    self.w = nw;
    self.h = nh;
    self.recount();
  }

  /// Extend the grid on the sides a change came close to (`[west, north, east, south]`), each by
  /// half the grid's extent there and at least 64 cells: a mover that travels grows the grid along
  /// its way, not around it.
  fn grow(&mut self, sides: [bool; 4]) {
    let (w, h) = (self.w, self.h);
    let (px, py) = ((w / 2).max(64), (h / 2).max(64));
    let (ox, oy) = (if sides[0] { px } else { 0 }, if sides[1] { py } else { 0 });
    let (nw, nh) = (w + ox + if sides[2] { px } else { 0 }, h + oy + if sides[3] { py } else { 0 });
    let mut cells = vec![0u8; nw * nh];
    for y in 0..h {
      cells[(y + oy) * nw + ox..(y + oy) * nw + ox + w].copy_from_slice(&self.cells[y * w..(y + 1) * w]);
    }
    let mut listed = vec![0u8; nw * nh];
    for i in self.active.iter_mut() {
      *i = ((*i as usize / w + oy) * nw + *i as usize % w + ox) as u32;
      listed[*i as usize] = 1;
    }
    self.cells = cells;
    self.listed = listed;
    self.x0 -= ox as i64;
    self.y0 -= oy as i64;
    self.w = nw;
    self.h = nh;
    self.recount();
  }

  /// Advance `gens` generations, until `cancel` is set. Returns the generations run (a run that
  /// was cancelled may have stopped inside one, and holds no state any more).
  pub fn run(&mut self, gens: u64, cancel: Option<&AtomicBool>) -> u64 {
    let bits = self.rule.planes() as usize;
    // a small table is one lookup in the cache; past that the rule's tree is
    let rule = self.rule.clone();
    let tree = rule.tree();
    let table = rule.cpu_table(self.lut_max);
    let (mut offs, mut tree_offs) = ([0isize; 9], [0isize; 9]);
    let (mut lin_w, mut n_offs, mut n_tree) = (0isize, 0usize, 0usize);
    let mut done = 0u64;
    while done < gens {
      if self.active.is_empty() {
        // nothing can change any more
        if let Some(b) = self.blend.as_mut() {
          if b.room(gens - done) {
            (0..gens - done).for_each(|_| b.next());
          }
        }
        self.gens += gens - done;
        return gens;
      }
      if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        break;
      }
      // the neighbours as index offsets, for the grid's width as it is now
      let w = self.w as isize;
      if lin_w != w {
        lin_w = w;
        n_offs = self.offsets.len();
        n_tree = self.tree_offsets.len();
        for (f, &(dx, dy)) in self.offsets.iter().enumerate() {
          offs[f] = dy as isize * w + dx as isize;
        }
        for (f, &(dx, dy)) in self.tree_offsets.iter().enumerate() {
          tree_offs[f] = dy as isize * w + dx as isize;
        }
      }
      let (offs, tree_offs) = (&offs[..n_offs], &tree_offs[..n_tree]);
      self.changes.clear();
      let cells = &self.cells;
      match (table, tree) {
        (Some(table), _) => {
          for &i in &self.active {
            self.listed[i as usize] = 0;
            let mut index = 0usize;
            for (f, &o) in offs.iter().enumerate() {
              index |= (cells[(i as isize + o) as usize] as usize) << (bits * f);
            }
            let v = table[index];
            if v != cells[i as usize] {
              self.changes.push((i, v));
            }
          }
        }
        (None, Some(tree)) => {
          let mut vars = [0u8; 9];
          let n = tree_offs.len();
          for &i in &self.active {
            self.listed[i as usize] = 0;
            for (f, &o) in tree_offs.iter().enumerate() {
              vars[f] = cells[(i as isize + o) as usize];
            }
            let v = tree.eval(&vars[..n]);
            if v != cells[i as usize] {
              self.changes.push((i, v));
            }
          }
        }
        (None, None) => unreachable!("a rule has a table or a tree"),
      }
      self.events += self.active.len() as u64;
      // apply, and list who sees a change
      self.next.clear();
      let mut near = [false; 4];
      let changes = std::mem::take(&mut self.changes);
      // (the blocks this generation changes take a stamp of their own)
      self.stamp += 1;
      if let Some(b) = self.blend.as_mut() {
        if b.room(1) {
          b.next();
          for &(i, v) in &changes {
            b.change(self.x0 + (i as usize % self.w) as i64, self.y0 + (i as usize / self.w) as i64, v);
          }
        }
      }
      for &(i, v) in &changes {
        let (x, y) = (i as usize % self.w, i as usize / self.w);
        self.count_at(x, y, self.cells[i as usize], v);
        self.cells[i as usize] = v;
        near[0] |= x < MARGIN;
        near[1] |= y < MARGIN;
        near[2] |= x >= self.w - MARGIN;
        near[3] |= y >= self.h - MARGIN;
        self.wake(i);
      }
      self.changes = changes;
      std::mem::swap(&mut self.active, &mut self.next);
      if near != [false; 4] {
        self.grow(near);
      }
      self.gens += 1;
      done += 1;
    }
    done
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::cpu::{Leaf, PlaneGrid};

  /// The events against the grid kernel on random patterns that grow, for rules with small tables
  /// and (the 32 states of Hutton32b, a megabyte of table) through the per-cell path of a table.
  #[test]
  fn events_equal_the_grid_kernel() {
    for name in ["B3/S23", "B2/S34H", "B13/S0V", "B36/S23", "Hutton32b"] {
      let rule = Rule::named(name).unwrap();
      let (w, h, gens) = (40usize, 30usize, 70usize);
      let m = gens + 4;
      let mut g = PlaneGrid::new(rule.planes() as usize, w + 2 * m, h + 2 * m);
      let mut live = Vec::new();
      let mut s = 0xDEAD_BEEF_0BAD_F00Du64 ^ name.len() as u64;
      for y in 0..h {
        for x in 0..w {
          s ^= s << 13;
          s ^= s >> 7;
          s ^= s << 17;
          if s % 3 == 0 {
            let v = (1 + (s >> 20) % (rule.states() as u64 - 1)) as u8;
            g.set(m + x, m + y, v);
            live.push((x as i64 - 7, y as i64 + 11, v));
          }
        }
      }
      let mut e = Sparse::new(&rule).unwrap();
      e.load((-7, 11, w as i64 - 7, h as i64 + 11), &mut |f| {
        for &(x, y, v) in &live {
          f(x, y, v);
        }
      });
      let leaf = Leaf::new(&rule).with_simd(false);
      let mut tmp = g.clone();
      for chunk in [1usize, 2, 7, 60] {
        assert_eq!(e.run(chunk as u64, None), chunk as u64);
        leaf.step(&mut g, &mut tmp, chunk, 0);
        let (x0, y0, ew, eh, cells) = e.grid();
        for y in 0..g.h {
          for x in 0..w + 2 * m {
            // the grid kernel's cell (x, y) is the universe's (x - m - 7, y - m + 11)
            let (ux, uy) = (x as i64 - m as i64 - 7, y as i64 - m as i64 + 11);
            let (ex, ey) = (ux - x0, uy - y0);
            let got = if ex < 0 || ey < 0 || ex >= ew as i64 || ey >= eh as i64 { 0 } else { cells[ey as usize * ew + ex as usize] };
            assert_eq!(got, g.get(x, y), "{name}: cell ({ux}, {uy})");
          }
        }
        // the live blocks' counts, which the grid's growth lays out anew, hold every live cell
        let blocks: std::collections::HashSet<(i64, i64)> = e.live_blocks().collect();
        let mut n = 0u64;
        for (i, &c) in cells.iter().enumerate() {
          if c != 0 {
            n += 1;
            let (x, y) = (x0 + (i % ew) as i64, y0 + (i / ew) as i64);
            assert!(blocks.contains(&(x >> 6, y >> 6)), "{name}: the block of ({x}, {y})");
          }
        }
        assert_eq!(e.population(), n, "{name}: population");
        assert_eq!(e.live_block_count(), blocks.len(), "{name}: live blocks");
        assert!(blocks.iter().all(|&(bx, by)| {
          let mut out = vec![0u8; 4096];
          e.read_rect(bx << 6, by << 6, 64, 64, &mut out);
          out.iter().any(|&c| c != 0)
        }), "{name}: a block counted live is empty");
      }
    }
  }
}
