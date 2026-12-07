//! A floor window stepped cell by cell, for rules without a gate network (a rule table or tree as
//! loaded): the four base tiles of a missed window are unpacked to one state per cell, stepped
//! through the rule's table or tree, and the centre tile is packed again.
//!
//! Such rules run on base tiles of 2×2 cells, as Golly's HashLife for rule tables does: a window
//! is 4×4 cells and costs four evaluations of the rule, and every larger square is memoized. On
//! content that repeats, which is what such rules are run on (loops, wires, constructors), that
//! asks the table far less often than stepping larger tiles through it would.

use crate::{rule::Rule, tile::TileGeom};

/// The cell-by-cell window kernel of a rule and a base tile size.
#[derive(Clone)]
pub struct CellWin {
  even: Rule,
  odd: Option<Rule>,
  /// the neighbourhood's cells in the order of the table's index, as offsets
  offsets: Vec<(i32, i32)>,
  cells: Vec<u8>,
  next: Vec<u8>,
  around: Vec<u8>,
  /// for 2×2 tiles: per centre cell of the 4×4 window, where its neighbourhood's cells lie in the
  /// window (table-index order)
  spots: [[u8; 9]; 4],
  /// the same in the order of the rule's tree, where it has one
  tree_spots: [[u8; 9]; 4],
  /// the LUT is looked up where it has at most this many entries, the tree past that
  /// (`Tuning::lookups.floor_lut`)
  lut_max: usize,
}

impl CellWin {
  /// The kernel for `rule` on base tiles of `geom` (up to 8×8 cells: larger windows belong to the
  /// atlas).
  pub fn new(rule: &Rule, geom: &TileGeom) -> Option<CellWin> {
    if geom.a > 3 || geom.planes != rule.planes() {
      return None;
    }
    let offsets: Vec<(i32, i32)> = rule.neighbourhood().fields().iter().map(|p| p.offset()).collect();
    let w = 2 * geom.side;
    let mut spots = [[0u8; 9]; 4];
    if geom.a == 1 {
      for (j, spot) in spots.iter_mut().enumerate() {
        let (x, y) = (1 + (j & 1) as i32, 1 + (j >> 1) as i32);
        for (f, &(dx, dy)) in offsets.iter().enumerate() {
          spot[f] = ((y + dy) * 4 + x + dx) as u8;
        }
      }
    }
    let mut tree_spots = [[0u8; 9]; 4];
    if let (1, Some(tree)) = (geom.a, rule.tree()) {
      let order = crate::rule::RuleTree::order(tree.neighbourhood().neighbours() as u32);
      for (j, spot) in tree_spots.iter_mut().enumerate() {
        let (x, y) = (1 + (j & 1) as i32, 1 + (j >> 1) as i32);
        for (f, p) in order.iter().enumerate() {
          let (dx, dy) = p.offset();
          spot[f] = ((y + dy) * 4 + x + dx) as u8;
        }
      }
    }
    Some(CellWin {
      spots,
      tree_spots,
      even: rule.for_generation(0).clone(),
      odd: if rule.alternates() { Some(rule.for_generation(1).clone()) } else { None },
      around: vec![0; offsets.len()],
      offsets,
      cells: vec![0; w * w],
      next: vec![0; w * w],
      lut_max: 1 << 16,
    })
  }

  /// Look the LUT up where it has at most `n` entries, the tree past that.
  pub fn set_lut_max(&mut self, n: usize) {
    self.lut_max = n;
  }

  /// The centre tile of the window `[nw, ne, sw, se]` after `gens` generations (at most a quarter
  /// of the window's side), the first one at generation `start`; written to `out`.
  pub fn run(&mut self, geom: &TileGeom, tiles: [&[u32]; 4], gens: usize, start: u64, out: &mut [u32]) {
    let s = geom.side;
    let w = 2 * s;
    debug_assert!(gens <= s / 2 && gens >= 1);
    if s == 2 {
      let rule = match (&self.odd, start & 1) {
        (Some(o), 1) => o,
        _ => &self.even,
      };
      // a small table is one lookup in the cache; past that the rule's tree is (a few steps in
      // a structure of some kilobytes against a line of a megabyte)
      match (rule.cpu_table(self.lut_max), rule.tree()) {
        (Some(table), _) => {
          self.two(Some(table), None, rule.planes(), geom.planes as usize, tiles, out);
          return;
        }
        (_, Some(tree)) => {
          self.two(None, Some(tree), rule.planes(), geom.planes as usize, tiles, out);
          return;
        }
        _ => {}
      }
    }
    for (q, t) in tiles.iter().enumerate() {
      let (qx, qy) = ((q & 1) * s, (q >> 1) * s);
      for y in 0..s {
        for x in 0..s {
          self.cells[(qy + y) * w + qx + x] = geom.cell(t, x, y);
        }
      }
    }
    for g in 0..gens {
      let rule = match (&self.odd, (start + g as u64) & 1) {
        (Some(o), 1) => o,
        _ => &self.even,
      };
      // the cells that are still exact: one ring fewer every generation
      for y in g + 1..w - g - 1 {
        for x in g + 1..w - g - 1 {
          for (i, &(dx, dy)) in self.offsets.iter().enumerate() {
            self.around[i] = self.cells[((y as i32 + dy) as usize) * w + (x as i32 + dx) as usize];
          }
          self.next[y * w + x] = rule.next(&self.around);
        }
      }
      std::mem::swap(&mut self.cells, &mut self.next);
    }
    out.fill(0);
    let h = s / 2;
    for y in 0..s {
      for x in 0..s {
        let c = self.cells[(h + y) * w + h + x] as u32;
        if c != 0 {
          let bit = y * s + x;
          for k in 0..geom.planes as usize {
            out[k * geom.wpp + bit / 32] |= ((c >> k) & 1) << (bit % 32);
          }
        }
      }
    }
  }
}

impl CellWin {
  /// One generation of the 4×4 window of four 2×2 tiles: sixteen states, four lookups in the
  /// rule's table or walks of its tree.
  #[inline]
  fn two(&self, table: Option<&[u8]>, tree: Option<&crate::rule::RuleTree>, bits: u32, planes: usize, tiles: [&[u32]; 4], out: &mut [u32]) {
    // a tile's plane is four bits, bit `2 y + x`
    let mut c = [0u8; 16];
    for (q, t) in tiles.iter().enumerate() {
      let o = (q >> 1) * 8 + (q & 1) * 2;
      for (k, &w) in t.iter().enumerate().take(planes) {
        c[o] |= ((w & 1) as u8) << k;
        c[o + 1] |= ((w >> 1 & 1) as u8) << k;
        c[o + 4] |= ((w >> 2 & 1) as u8) << k;
        c[o + 5] |= ((w >> 3 & 1) as u8) << k;
      }
    }
    let n = self.offsets.len();
    let mut v = [0u8; 4];
    match (table, tree) {
      (Some(table), _) => {
        for (j, spot) in self.spots.iter().enumerate() {
          let mut index = 0usize;
          for (f, &i) in spot.iter().enumerate().take(n) {
            index |= (c[i as usize] as usize) << (bits as usize * f);
          }
          v[j] = table[index];
        }
      }
      (None, Some(tree)) => {
        let mut vars = [0u8; 9];
        for (j, spot) in self.tree_spots.iter().enumerate() {
          for (f, &i) in spot.iter().enumerate().take(n) {
            vars[f] = c[i as usize];
          }
          v[j] = tree.eval(&vars[..n]);
        }
      }
      (None, None) => unreachable!("a rule has a table or a tree"),
    }
    for (k, o) in out.iter_mut().enumerate().take(planes) {
      *o = (v[0] as u32 >> k & 1) | (v[1] as u32 >> k & 1) << 1 | (v[2] as u32 >> k & 1) << 2 | (v[3] as u32 >> k & 1) << 3;
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::cpu::{Leaf, PlaneGrid};

  /// The cell window against the grid kernel, on random windows of rules with and without a
  /// network, for the three tile sizes.
  #[test]
  fn cell_windows_equal_the_grid_kernel() {
    for name in ["B3/S23", "B2/S34H", "B13/S0V", "B03/S23", "Hutton32b"] {
      let rule = Rule::named(name).unwrap();
      for a in 1..=3u32 {
        if rule.alternates() && a < 2 {
          continue;
        }
        let geom = TileGeom::new(a, rule.planes());
        let mut win = CellWin::new(&rule, &geom).unwrap();
        let leaf = Leaf::new(&rule).with_simd(false);
        let side = geom.side;
        let mut s = 0x0F1E_2D3C_4B5A_6978u64 ^ a as u64;
        for trial in 0..60 {
          let tiles: Vec<Vec<u32>> = (0..4)
            .map(|_| {
              let cells: Vec<u8> = (0..side * side)
                .map(|_| {
                  s ^= s << 13;
                  s ^= s >> 7;
                  s ^= s << 17;
                  if s % 3 == 0 {
                    ((s >> 20) % rule.states() as u64) as u8
                  } else {
                    0
                  }
                })
                .collect();
              geom.pack(&cells)
            })
            .collect();
          let gens = if rule.alternates() { (side / 2) & !1 } else { [side / 2, 1][trial % 2].min(side / 2) };
          if gens == 0 {
            continue;
          }
          let mut g = PlaneGrid::new(rule.planes() as usize, 2 * side, 2 * side);
          for (i, t) in tiles.iter().enumerate() {
            g.blit_tile(&geom, t, (i % 2) * side, (i / 2) * side);
          }
          let mut tmp = g.clone();
          leaf.step(&mut g, &mut tmp, gens, 0);
          let mut want = vec![0u32; geom.words()];
          g.extract_tile(&geom, side / 2, side / 2, &mut want);
          let mut got = vec![0u32; geom.words()];
          win.run(&geom, [&tiles[0], &tiles[1], &tiles[2], &tiles[3]], gens, 0, &mut got);
          assert_eq!(got, want, "rule {name}, tiles of {side}, {gens} generations, trial {trial}");
        }
      }
    }
  }
}
