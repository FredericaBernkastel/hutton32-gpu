//! Plain cells by events, for rules without a gate network: one state per cell in a rectangle that
//! grows, and each generation only the cells are evaluated whose neighbourhood changed in the one
//! before. A turmite, an ant or a worm changes a cell or two per generation; the recursion pays
//! some ten table probes per node on every level for it, this pays a few lookups in the rule.
//! Content that changes everywhere costs more here than anywhere else, which is why a bulk run
//! races this engine against the recursion instead of choosing it.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::rule::Rule;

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
  /// generations run
  pub gens: u64,
  /// cells evaluated, summed over the generations run
  pub events: u64,
}

impl Sparse {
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
    Some(Sparse { rule: rule.clone(), offsets, tree_offsets, w: 0, h: 0, x0: 0, y0: 0, cells: Vec::new(), listed: Vec::new(), active: Vec::new(), next: Vec::new(), changes: Vec::new(), gens: 0, events: 0 })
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
    self.cells.iter().filter(|&&c| c != 0).count() as u64
  }
  /// The grid: its corner cell, width, height and states, row by row.
  pub fn grid(&self) -> (i64, i64, usize, usize, &[u8]) {
    (self.x0, self.y0, self.w, self.h, &self.cells)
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
  }

  /// Advance `gens` generations, until `cancel` is set. Returns the generations run (a run that
  /// was cancelled may have stopped inside one, and holds no state any more).
  pub fn run(&mut self, gens: u64, cancel: Option<&AtomicBool>) -> u64 {
    let bits = self.rule.planes() as usize;
    // a small table is one lookup in the cache; past that the rule's tree is
    let rule = self.rule.clone();
    let tree = rule.tree();
    let table = rule.table().filter(|t| t.len() <= 1 << 22 || tree.is_none());
    let (mut offs, mut tree_offs) = ([0isize; 9], [0isize; 9]);
    let (mut lin_w, mut n_offs, mut n_tree) = (0isize, 0usize, 0usize);
    let mut done = 0u64;
    while done < gens {
      if self.active.is_empty() {
        // nothing can change any more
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
      for &(i, v) in &changes {
        self.cells[i as usize] = v;
        let (x, y) = (i as usize % self.w, i as usize / self.w);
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
      }
    }
  }
}
