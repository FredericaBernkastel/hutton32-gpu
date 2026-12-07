//! Plain cells on the host, sparsely: the universe as tiles of 64×64 cells on bit-planes, of which
//! only those that can change are stepped, one generation at a time, 256 cells per instruction
//! (AVX2). This is the engine for content the memo cannot carry: soups and other places where
//! nothing repeats in space, which the recursion would brute-force window by window and hash for
//! nothing.
//!
//! A tile keeps two states, the even and the odd generation (as Golly's QuickLife does). A
//! generation is written over the state of two generations before, and compared with it on the
//! way: a tile is stepped again only if it differs from itself two generations ago, or a
//! neighbour's edge that faces it does. Whatever is still or has period two therefore costs
//! nothing, without being looked for. (A tile whose state and inputs equal those of two
//! generations ago produces what it produced then, and that is what its other state already
//! holds. This holds for the two alternating rules of a B0 rule as well: the rule of generation
//! `t` is the rule of generation `t - 2`.)
//!
//! Within a stepped tile the same holds strip by strip: a tile is sixteen strips of four rows (one
//! register per plane each), and a strip is stepped only if it, a strip beside it or the edge of a
//! neighbouring tile's strip that faces it changed against two generations ago. A small object that
//! moves or turns costs its own strips, not its tile.
//!
//! Tiles are created where a live edge reaches empty space, so the universe is unbounded.

use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rustc_hash::FxHashMap;

use super::leaf::{c5_step, life_g, Kernel, IC, IE, IN, INE, INW, IS, ISE, ISW, IW};
use super::simd::{has_avx2, Lanes, Y};
use crate::{
  blend::Recording,
  blocks::{self, Palette, Sums},
  rule::{Neighbourhood, Pos, Rule},
  tile::NONE,
};

/// log2 of a tile's side.
pub const TILE_LOG2: usize = 6;
/// The most blocks below a tile's size that [`Tiles::colours`] keeps (16 bytes each).
const SUB_BLOCKS_KEPT: usize = 1 << 22;
const T: usize = 64;
/// Active tiles times bit-planes from which a generation is split among threads.
const PAR_MIN: usize = 128;

// neighbours: the four sides, then the four corners
const N: usize = 0;
const S: usize = 1;
const W: usize = 2;
const E: usize = 3;
const NW: usize = 4;
const NE: usize = 5;
const SW: usize = 6;
const SE: usize = 7;
const DX: [i32; 8] = [0, 0, -1, 1, -1, 1, -1, 1];
const DY: [i32; 8] = [-1, 1, 0, 0, -1, -1, 1, 1];
const OPP: [usize; 8] = [S, N, E, W, SE, SW, NE, NW];

// what a stepped tile reports: bit d (0..8) the edge or corner facing neighbour d changed, bit 8
// anything changed, bit 16 + d that edge or corner has live cells
const CH_ANY: u32 = 1 << 8;
const LIVE_SHIFT: u32 = 16;
/// A tile's population that has to be counted again.
const POP_STALE: u32 = u32::MAX;

use crate::tile::SPREAD;

/// Scratch of one thread: the slots of the network's interpreter.
struct Scratch {
  slots: Vec<Y>,
}

impl Scratch {
  fn new(slots: usize) -> Scratch {
    Scratch { slots: super::win::Prog::scratch(slots) }
  }
}

/// The sparse plain-cell engine of one rule.
pub struct Tiles {
  even: Kernel,
  odd: Option<Kernel>,
  planes: usize,
  /// the rule reads diagonal neighbours
  diag: bool,
  /// state `q` of tile `i`, plane `k`, row `y` at `((i * 2 + q) * planes + k) * 64 + y`
  rows: Vec<u64>,
  pos: Vec<(i32, i32)>,
  nbr: Vec<[u32; 8]>,
  /// the round a tile was last put on the list for
  stamp: Vec<u32>,
  /// the strips of a tile that changed when it was last stepped (bit `r`: rows `4r..4r+4`), and the
  /// round after that step: the mask says how the tile's current state differs from the state two
  /// generations before only while that round is the current one (a tile not stepped did not change)
  mask: Vec<u16>,
  mask_round: Vec<u32>,
  map: FxHashMap<(i32, i32), u32>,
  active: Vec<u32>,
  next: Vec<u32>,
  /// what the tiles stepped in this generation report: the flags, and the strips that changed in
  /// the upper half
  flags: Vec<u64>,
  /// which of a tile's two states is the current generation
  cur: usize,
  round: u32,
  /// generations left in which every stepped tile counts as changed (a state without history)
  forced: u32,
  zero: Vec<u64>,
  scratch: Scratch,
  /// active tiles times bit-planes from which a generation is split among threads
  par_min: usize,
  /// live cells of state `q` of tile `i` at `i * 2 + q`, counted when asked for; [`POP_STALE`]
  /// once the state was written
  pop: Vec<u32>,
  /// tiles stepped, summed over the generations run
  pub tile_gens: u64,
  /// strips stepped, summed over the generations run
  pub strip_gens: u64,
  /// generations run
  pub gens: u64,
  /// tiles there were after the last [`Tiles::compact_if_sparse`]
  compacted: usize,
  /// state `q` of tile `i` was last written as write number `wrote[i * 2 + q]`, numbers that never
  /// repeat (`writes` counts them): equal numbers, equal rows ([`Tiles::version`])
  wrote: Vec<u64>,
  writes: u64,
  /// the colour sum of tile `i` at `colour[i]` with the version it is of, for `colour_pal`
  /// ([`Tiles::colours`])
  colour: Vec<(u64, [f32; 3])>,
  colour_pal: Option<Palette>,
  /// tile `i`'s blocks of `2^sub_level` cells a side at `sub[i]`, with the version they are of
  sub: Vec<(u64, Box<[(u32, [f32; 3])]>)>,
  sub_level: u32,
  /// the cells of a view being counted generation by generation ([`crate::blend`])
  pub(crate) blend: Option<Box<Recording>>,
}

impl Tiles {
  /// The engine for `rule`, or `None` where it has none: a CPU without AVX2, a rule without a
  /// gate network, more than 256 states.
  pub fn new(rule: &Rule) -> Option<Tiles> {
    if !has_avx2() || rule.planes() > 8 {
      return None;
    }
    let ok = |k: &Kernel| matches!(k, Kernel::Life { .. } | Kernel::C5(_) | Kernel::Compiled(_) | Kernel::Network(_, Some(_)));
    let even = Kernel::of(rule);
    let odd = if rule.alternates() { Some(Kernel::of(rule.for_generation(1))) } else { None };
    if !ok(&even) || !odd.as_ref().is_none_or(ok) {
      return None;
    }
    let diag_of = |k: &Kernel| match k {
      Kernel::Life { nbhd, .. } => matches!(nbhd, Neighbourhood::Moore | Neighbourhood::Hexagonal),
      Kernel::C5(_) => false,
      Kernel::Compiled(c) => c.inputs.iter().any(|&(_, p)| matches!(p as usize, INE | INW | ISE | ISW)),
      Kernel::Network(n, _) => n.inputs().iter().any(|&(p, _)| matches!(p, Pos::NE | Pos::NW | Pos::SE | Pos::SW)),
      Kernel::Cells(_) => true,
    };
    let diag = diag_of(&even) || odd.as_ref().is_some_and(diag_of);
    let slots_of = |k: &Kernel| if let Kernel::Network(_, Some(p)) = k { p.slots() } else { 0 };
    let slots = slots_of(&even).max(odd.as_ref().map_or(0, slots_of));
    let planes = rule.planes() as usize;
    Some(Tiles {
      even,
      odd,
      planes,
      diag,
      rows: Vec::new(),
      pos: Vec::new(),
      nbr: Vec::new(),
      stamp: Vec::new(),
      mask: Vec::new(),
      mask_round: Vec::new(),
      map: FxHashMap::default(),
      active: Vec::new(),
      next: Vec::new(),
      flags: Vec::new(),
      cur: 0,
      round: 1,
      forced: 2,
      zero: vec![0; T],
      scratch: Scratch::new(slots),
      par_min: PAR_MIN,
      pop: Vec::new(),
      tile_gens: 0,
      strip_gens: 0,
      gens: 0,
      compacted: 0,
      wrote: Vec::new(),
      writes: 0,
      colour: Vec::new(),
      colour_pal: None,
      sub: Vec::new(),
      sub_level: 0,
      blend: None,
    })
  }

  /// Active tiles times bit-planes from which a generation is split among threads
  /// (`Tuning::plain.par_min`).
  pub(crate) fn set_par_min(&mut self, n: usize) {
    self.par_min = n;
  }

  /// A write number that was never given before.
  #[inline]
  fn fresh(&mut self) -> u64 {
    self.writes += 1;
    self.writes
  }

  /// The version of tile `t`'s rows in the current generation: it changes whenever they are
  /// written and never comes back, so a copy of the rows made at a version is a copy of them for
  /// as long as the version is the same (what a frame on the device keeps).
  pub fn version(&self, t: u32) -> u64 {
    self.wrote[t as usize * 2 + self.cur]
  }

  /// The rows of tile `t` in the current generation, plane after plane, 64 a plane, bit `x` of a
  /// row the cell at `x`.
  pub fn current_rows(&self, t: u32) -> &[u64] {
    let b = self.base(t, self.cur, 0);
    &self.rows[b..b + self.planes * T]
  }

  /// Forget every tile.
  pub fn clear(&mut self) {
    self.rows.clear();
    self.pos.clear();
    self.nbr.clear();
    self.stamp.clear();
    self.mask.clear();
    self.mask_round.clear();
    self.map.clear();
    self.active.clear();
    self.next.clear();
    self.pop.clear();
    self.wrote.clear();
    self.cur = 0;
    self.round = 1;
    self.forced = 2;
    self.compacted = 0;
  }

  /// Drop the tiles that hold no live cell, where they have come to outnumber the others: what
  /// content that travels leaves behind (the gliders of a soup, 65,000 empty tiles behind 140 live
  /// ones within seconds), which every pass over the tiles pays for. The live tiles are taken
  /// again as a load takes them ([`Tiles::prepare`]: the next two generations step every tile).
  /// Looked at once the tiles have doubled since the last time, so that it costs a share of
  /// what made them. `true` if tiles were dropped.
  pub fn compact_if_sparse(&mut self) -> bool {
    let n = self.len();
    if n < 4096 || n < 2 * self.compacted {
      return false;
    }
    let live: Vec<u32> = (0..n as u32).filter(|&t| self.tile_population(t) > 0).collect();
    if live.len() * 4 > n {
      // mostly live: nothing to gain until they double again
      self.compacted = n;
      return false;
    }
    let bw = self.planes * T;
    let mut rows = Vec::with_capacity(live.len() * bw);
    let pos: Vec<(i32, i32)> = live.iter().map(|&t| self.pos[t as usize]).collect();
    for &t in &live {
      let b = self.base(t, self.cur, 0);
      rows.extend_from_slice(&self.rows[b..b + bw]);
    }
    self.clear();
    for (s, &(tx, ty)) in pos.iter().enumerate() {
      let t = self.tile_at(tx, ty);
      let b = self.base(t, self.cur, 0);
      self.rows[b..b + bw].copy_from_slice(&rows[s * bw..(s + 1) * bw]);
    }
    self.prepare();
    self.compacted = self.len();
    true
  }

  /// Tiles that exist (some may have become empty).
  pub fn len(&self) -> usize {
    self.pos.len()
  }
  pub fn is_empty(&self) -> bool {
    self.pos.is_empty()
  }
  /// Tiles the next generation steps.
  pub fn active(&self) -> usize {
    self.active.len()
  }
  /// Bytes held.
  pub fn memory_bytes(&self) -> u64 {
    (self.rows.capacity() * 8 + self.pos.capacity() * 8 + self.nbr.capacity() * 32 + self.stamp.capacity() * 4 + self.map.capacity() * 16) as u64
  }

  /// The tile at tile coordinates `(tx, ty)`, created empty if there is none.
  pub fn tile_at(&mut self, tx: i32, ty: i32) -> u32 {
    if let Some(&t) = self.map.get(&(tx, ty)) {
      return t;
    }
    let t = self.pos.len() as u32;
    self.pos.push((tx, ty));
    self.rows.resize(self.rows.len() + 2 * self.planes * T, 0);
    self.stamp.push(0);
    self.mask.push(0);
    self.mask_round.push(0);
    self.pop.extend_from_slice(&[0, 0]);
    let (a, b) = (self.fresh(), self.fresh());
    self.wrote.extend_from_slice(&[a, b]);
    let mut nb = [NONE; 8];
    for d in 0..8 {
      if let Some(&o) = self.map.get(&(tx + DX[d], ty + DY[d])) {
        nb[d] = o;
        self.nbr[o as usize][OPP[d]] = t;
      }
    }
    self.nbr.push(nb);
    self.map.insert((tx, ty), t);
    t
  }

  #[inline]
  fn base(&self, t: u32, q: usize, k: usize) -> usize {
    ((t as usize * 2 + q) * self.planes + k) * T
  }

  /// The rows of plane `k` of tile `t` in the current generation, to fill while loading.
  pub fn plane_mut(&mut self, t: u32, k: usize) -> &mut [u64] {
    let v = self.fresh();
    self.wrote[t as usize * 2 + self.cur] = v;
    let b = self.base(t, self.cur, k);
    &mut self.rows[b..b + T]
  }
  /// The rows of plane `k` of tile `t` in the current generation.
  pub fn plane(&self, t: u32, k: usize) -> &[u64] {
    let b = self.base(t, self.cur, k);
    &self.rows[b..b + T]
  }
  /// The tiles stepped in the last generation, for introspection: each one's tile coordinates, the
  /// strips stepped (of sixteen) and the mask of the strips whose cells changed against two
  /// generations before.
  pub fn last_generation(&self) -> Vec<((i32, i32), u32, u16)> {
    self.next.iter().zip(&self.flags).map(|(&t, &f)| (self.pos[t as usize], (f >> 48) as u32, self.mask[t as usize])).collect()
  }
  /// The tiles whose coordinates lie in `[tx0, tx1) × [ty0, ty1)`, for introspection: each one's
  /// coordinates, what its last step did if it was stepped in the last generation (strips
  /// stepped, mask of the strips that changed), and whether the next generation steps it.
  #[allow(clippy::type_complexity)]
  pub fn tiles_in(&self, tx0: i64, ty0: i64, tx1: i64, ty1: i64) -> Vec<((i32, i32), Option<(u32, u16)>, bool)> {
    let inside = |p: (i32, i32)| (p.0 as i64) >= tx0 && (p.0 as i64) < tx1 && (p.1 as i64) >= ty0 && (p.1 as i64) < ty1;
    let mut stepped: FxHashMap<u32, (u32, u16)> = FxHashMap::default();
    if self.next.len() == self.flags.len() {
      for (&t, &f) in self.next.iter().zip(&self.flags) {
        if inside(self.pos[t as usize]) {
          stepped.insert(t, ((f >> 48) as u32, self.mask[t as usize]));
        }
      }
    }
    (0..self.len() as u32).filter(|&t| inside(self.pos[t as usize])).map(|t| (self.pos[t as usize], stepped.get(&t).copied(), self.stamp[t as usize] == self.round)).collect()
  }
  /// Tile coordinates of tile `t`.
  pub fn position(&self, t: u32) -> (i32, i32) {
    self.pos[t as usize]
  }
  /// The rows of every tile in both its states (state `q` of tile `t`, plane `k` at
  /// `((t * 2 + q) * planes + k) * 64`), which state is the current generation, and the tiles'
  /// coordinates: what a copy of the state made at memory speed reads.
  pub fn raw(&self) -> (&[u64], usize, &[(i32, i32)]) {
    (&self.rows, self.cur, &self.pos)
  }
  /// Whether tile `t` has a live cell in the current generation.
  pub fn is_live(&self, t: u32) -> bool {
    let b = self.base(t, self.cur, 0);
    self.rows[b..b + self.planes * T].iter().any(|&w| w != 0)
  }

  /// A hash of every non-empty block of 16×16 cells of the current generation (the size of the
  /// windows the recursion memoizes at its floor), appended to `out`: how much of a state was seen
  /// before tells whether the memo can carry it.
  pub fn block_hashes(&self, out: &mut Vec<u64>) {
    for t in 0..self.len() as u32 {
      let b = self.base(t, self.cur, 0);
      let rows = &self.rows[b..b + self.planes * T];
      for by in (0..T).step_by(16) {
        let mut h = [0x9E37_79B9_7F4A_7C15u64; 4];
        let mut any = 0u64;
        for k in 0..self.planes {
          for &r in &rows[k * T + by..k * T + by + 16] {
            any |= r;
            for (j, hj) in h.iter_mut().enumerate() {
              *hj = (*hj ^ ((r >> (16 * j)) & 0xFFFF)).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(23);
            }
          }
        }
        if any == 0 {
          continue;
        }
        for (j, &hj) in h.iter().enumerate() {
          if (any >> (16 * j)) & 0xFFFF != 0 {
            out.push(hj);
          }
        }
      }
    }
  }

  /// Live cells of the current generation.
  pub fn population(&self) -> u64 {
    let mut n = 0u64;
    for t in 0..self.len() as u32 {
      for y in 0..T {
        let mut any = 0u64;
        for k in 0..self.planes {
          any |= self.plane(t, k)[y];
        }
        n += any.count_ones() as u64;
      }
    }
    n
  }

  /// Which edges and corners of tile `t` have live cells now (bit `d`: the one facing neighbour `d`).
  fn live_edges(&self, t: u32) -> u32 {
    let (mut top, mut bottom, mut all) = (0u64, 0u64, 0u64);
    for k in 0..self.planes {
      let p = self.plane(t, k);
      top |= p[0];
      bottom |= p[T - 1];
      for &r in p {
        all |= r;
      }
    }
    edge_bits(top, bottom, all & 1 != 0, all >> 63 != 0)
  }

  /// After the tiles were filled: every tile is stepped in the next two generations, and tiles
  /// are made where a live edge faces empty space.
  pub fn prepare(&mut self) {
    self.forced = 2;
    let dirs = if self.diag { 8 } else { 4 };
    for t in 0..self.len() as u32 {
      let live = self.live_edges(t);
      let (tx, ty) = self.pos[t as usize];
      for d in 0..dirs {
        if live >> d & 1 == 1 && self.nbr[t as usize][d] == NONE {
          self.tile_at(tx + DX[d], ty + DY[d]);
        }
      }
    }
    self.active = (0..self.len() as u32).collect();
    self.round = self.round.wrapping_add(1).max(1);
    let r = self.round;
    self.stamp.fill(r);
    self.mask_round.fill(0);
    self.pop.fill(POP_STALE);
    for i in 0..self.wrote.len() {
      self.wrote[i] = self.fresh();
    }
  }

  // ---- what a front end reads and edits, without a detour through the quadtree ------------------

  /// The tile at tile coordinates `(tx, ty)`, if there is one.
  pub fn find(&self, tx: i32, ty: i32) -> Option<u32> {
    self.map.get(&(tx, ty)).copied()
  }

  /// The 64 cells of row `y` of tile `t` in the current generation, one state each.
  #[inline]
  fn decode_row(&self, t: u32, y: usize, out: &mut [u8; T]) -> bool {
    let mut p = [0u64; 8];
    let mut any = 0u64;
    for (k, pk) in p.iter_mut().enumerate().take(self.planes) {
      *pk = self.rows[self.base(t, self.cur, k) + y];
      any |= *pk;
    }
    if any == 0 {
      return false;
    }
    for j in 0..8 {
      let mut v = 0u64;
      for (k, pk) in p.iter().enumerate().take(self.planes) {
        v |= SPREAD[(pk >> (8 * j)) as usize & 0xFF] << k;
      }
      out[8 * j..8 * j + 8].copy_from_slice(&v.to_le_bytes());
    }
    true
  }

  /// One state per cell of `[x0, x0 + w) × [y0, y0 + h)` in the current generation, row by row
  /// into `out`: what a viewport shows, at the cost of the cells in view.
  pub fn read_rect(&self, x0: i64, y0: i64, w: usize, h: usize, out: &mut [u8]) {
    out[..w * h].fill(0);
    if w == 0 || h == 0 || self.is_empty() {
      return;
    }
    let (x1, y1) = (x0 + w as i64, y0 + h as i64);
    let fits = |v: i64| v >= i32::MIN as i64 && v <= i32::MAX as i64;
    let mut row = [0u8; T];
    for ty in y0.div_euclid(T as i64)..=(y1 - 1).div_euclid(T as i64) {
      for tx in x0.div_euclid(T as i64)..=(x1 - 1).div_euclid(T as i64) {
        if !fits(tx) || !fits(ty) {
          continue;
        }
        let Some(&t) = self.map.get(&(tx as i32, ty as i32)) else { continue };
        let (bx, by) = (tx * T as i64, ty * T as i64);
        let (xa, xb) = (x0.max(bx), x1.min(bx + T as i64));
        for y in y0.max(by)..y1.min(by + T as i64) {
          if self.decode_row(t, (y - by) as usize, &mut row) {
            let at = (y - y0) as usize * w + (xa - x0) as usize;
            out[at..at + (xb - xa) as usize].copy_from_slice(&row[(xa - bx) as usize..(xb - bx) as usize]);
          }
        }
      }
    }
  }

  /// The rectangle of the live cells of the current generation: `(x0, y0, x1, y1)`, the last two
  /// exclusive.
  pub fn bbox(&self) -> Option<(i64, i64, i64, i64)> {
    let mut b: Option<(i64, i64, i64, i64)> = None;
    for t in 0..self.len() as u32 {
      let (mut cols, mut first, mut last) = (0u64, T, 0usize);
      for y in 0..T {
        let mut any = 0u64;
        for k in 0..self.planes {
          any |= self.rows[self.base(t, self.cur, k) + y];
        }
        if any != 0 {
          cols |= any;
          first = first.min(y);
          last = y;
        }
      }
      if cols == 0 {
        continue;
      }
      let (tx, ty) = self.pos[t as usize];
      let (ox, oy) = (tx as i64 * T as i64, ty as i64 * T as i64);
      let r = (ox + cols.trailing_zeros() as i64, oy + first as i64, ox + 64 - cols.leading_zeros() as i64, oy + last as i64 + 1);
      b = Some(match b {
        None => r,
        Some(o) => (o.0.min(r.0), o.1.min(r.1), o.2.max(r.2), o.3.max(r.3)),
      });
    }
    b
  }

  /// Live cells of tile `t` in the current generation; counted when the tile changed since it was
  /// last asked for.
  /// [`Tiles::tile_population`] where it was counted since the tile last changed, without a
  /// count (which reads the tile's rows) where it was not.
  pub fn tile_population_counted(&self, t: u32) -> Option<u32> {
    let n = self.pop[t as usize * 2 + self.cur];
    (n != POP_STALE).then_some(n)
  }

  pub fn tile_population(&mut self, t: u32) -> u32 {
    let at = t as usize * 2 + self.cur;
    if self.pop[at] == POP_STALE {
      let mut n = 0u32;
      for y in 0..T {
        let mut any = 0u64;
        for k in 0..self.planes {
          any |= self.rows[self.base(t, self.cur, k) + y];
        }
        n += any.count_ones();
      }
      self.pop[at] = n;
    }
    self.pop[at]
  }

  /// Live cells of the current generation, from the tiles' counts: the tiles stepped since the
  /// last call are counted again, the others are not.
  pub fn population_cached(&mut self) -> u64 {
    (0..self.len() as u32).map(|t| self.tile_population(t) as u64).sum()
  }

  /// Live cells per block of `2^level` cells a side: block `(i, j)` of `nx × ny` starts at cell
  /// `((bx0 + i) << level, (by0 + j) << level)`. What a zoomed-out view shows. Blocks of a tile's
  /// size and more are sums of the tiles' counts; smaller ones are counted in the tiles in view.
  pub fn coverage(&mut self, bx0: i64, by0: i64, level: u32, nx: usize, ny: usize, out: &mut [u32]) {
    out[..nx * ny].fill(0);
    if self.is_empty() || nx == 0 || ny == 0 {
      return;
    }
    let fits = |v: i64| v >= i32::MIN as i64 && v <= i32::MAX as i64;
    if level as usize >= TILE_LOG2 {
      let sh = level as usize - TILE_LOG2;
      if sh >= 31 {
        // one block holds every tile there can be
        for t in 0..self.len() as u32 {
          let (tx, ty) = self.pos[t as usize];
          let (i, j) = ((tx as i64 >> sh.min(62)) - bx0, (ty as i64 >> sh.min(62)) - by0);
          if i >= 0 && j >= 0 && (i as usize) < nx && (j as usize) < ny {
            out[j as usize * nx + i as usize] = out[j as usize * nx + i as usize].saturating_add(self.tile_population(t));
          }
        }
        return;
      }
      let per = 1u64 << (2 * sh);
      if (nx * ny) as u64 * per <= 4 * self.len() as u64 {
        // few tiles in view: look each up
        for j in 0..ny {
          for i in 0..nx {
            let (tx0, ty0) = ((bx0 + i as i64) << sh, (by0 + j as i64) << sh);
            let mut n = 0u32;
            for ty in ty0..ty0 + (1 << sh) {
              for tx in tx0..tx0 + (1 << sh) {
                if fits(tx) && fits(ty) {
                  if let Some(&t) = self.map.get(&(tx as i32, ty as i32)) {
                    n = n.saturating_add(self.tile_population(t));
                  }
                }
              }
            }
            out[j * nx + i] = n;
          }
        }
      } else {
        for t in 0..self.len() as u32 {
          let (tx, ty) = self.pos[t as usize];
          let (i, j) = ((tx as i64 >> sh) - bx0, (ty as i64 >> sh) - by0);
          if i >= 0 && j >= 0 && (i as usize) < nx && (j as usize) < ny {
            out[j as usize * nx + i as usize] = out[j as usize * nx + i as usize].saturating_add(self.tile_population(t));
          }
        }
      }
      return;
    }
    // blocks within a tile: the rows of a block ORed over the planes, counted by columns
    let (side, per_tile) = (1usize << level, T >> level);
    let (x0, y0) = (bx0 << level, by0 << level);
    let (x1, y1) = (x0 + ((nx as i64) << level), y0 + ((ny as i64) << level));
    for ty in y0.div_euclid(T as i64)..=(y1 - 1).div_euclid(T as i64) {
      for tx in x0.div_euclid(T as i64)..=(x1 - 1).div_euclid(T as i64) {
        if !fits(tx) || !fits(ty) {
          continue;
        }
        let Some(&t) = self.map.get(&(tx as i32, ty as i32)) else { continue };
        if self.tile_population(t) == 0 {
          continue;
        }
        // the tile's first block, as a block of the view
        let (bi, bj) = ((tx * T as i64 >> level) - bx0, (ty * T as i64 >> level) - by0);
        for q in 0..per_tile {
          let j = bj + q as i64;
          if j < 0 || j as usize >= ny {
            continue;
          }
          for y in q * side..(q + 1) * side {
            let mut any = 0u64;
            for k in 0..self.planes {
              any |= self.rows[self.base(t, self.cur, k) + y];
            }
            if any == 0 {
              continue;
            }
            for p in 0..per_tile {
              let i = bi + p as i64;
              if i < 0 || i as usize >= nx {
                continue;
              }
              let bits = if side == T { any } else { (any >> (p * side)) & ((1u64 << side) - 1) };
              out[j as usize * nx + i as usize] += bits.count_ones();
            }
          }
        }
      }
    }
  }

  /// [`Tiles::coverage`] with colours: per block, the live cells and the sum of their colours in
  /// `pal`, into `out` ([`crate::Universe::colours`]). Blocks of a tile's size and more are sums of
  /// the tiles' own, which a tile keeps until it is written again; smaller ones are summed in the
  /// cells of the tiles in view.
  pub(crate) fn colours(&mut self, bx0: i64, by0: i64, level: u32, ny: usize, pal: &Palette, out: &mut Sums) {
    let nx = out.nx();
    if self.is_empty() || nx == 0 || ny == 0 {
      return;
    }
    if self.colour_pal.as_ref() != Some(pal) {
      self.colour_pal = Some(pal.clone());
      self.colour.clear();
      self.sub.clear();
    }
    let fits = |v: i64| v >= i32::MIN as i64 && v <= i32::MAX as i64;
    let mut add = |me: &mut Tiles, k: usize, t: u32| {
      let n = me.tile_population(t);
      if n > 0 {
        let c = me.tile_colour(t, pal);
        out.add(k, n, c);
      }
    };
    if level as usize >= TILE_LOG2 {
      let sh = level as usize - TILE_LOG2;
      let per = 1u64 << (2 * sh.min(31));
      if sh < 31 && (nx * ny) as u64 * per <= 4 * self.len() as u64 {
        // few tiles in view: look each up
        for j in 0..ny {
          for i in 0..nx {
            let (tx0, ty0) = ((bx0 + i as i64) << sh, (by0 + j as i64) << sh);
            for ty in ty0..ty0 + (1 << sh) {
              for tx in tx0..tx0 + (1 << sh) {
                if let Some(&t) = (fits(tx) && fits(ty)).then(|| self.map.get(&(tx as i32, ty as i32))).flatten() {
                  add(self, j * nx + i, t);
                }
              }
            }
          }
        }
      } else {
        for t in 0..self.len() as u32 {
          let (tx, ty) = self.pos[t as usize];
          let (i, j) = (((tx as i64) >> sh.min(62)) - bx0, ((ty as i64) >> sh.min(62)) - by0);
          if i >= 0 && j >= 0 && (i as usize) < nx && (j as usize) < ny {
            add(self, j as usize * nx + i as usize, t);
          }
        }
      }
      return;
    }
    // blocks within a tile: summed in the cells of the tiles in view
    let per_tile = T >> level;
    let (x0, y0) = (bx0 << level, by0 << level);
    let (x1, y1) = (x0 + ((nx as i64) << level), y0 + ((ny as i64) << level));
    let (tx0, tx1) = (x0.div_euclid(T as i64), (x1 - 1).div_euclid(T as i64));
    let (ty0, ty1) = (y0.div_euclid(T as i64), (y1 - 1).div_euclid(T as i64));
    // the tiles in view: looked up where the view has fewer places than there are tiles
    let in_view: Vec<(u32, i64, i64)> = if ((tx1 - tx0 + 1) as u128) * ((ty1 - ty0 + 1) as u128) <= self.len() as u128 {
      (ty0..=ty1)
        .flat_map(|ty| (tx0..=tx1).map(move |tx| (tx, ty)))
        .filter(|&(tx, ty)| fits(tx) && fits(ty))
        .filter_map(|(tx, ty)| self.map.get(&(tx as i32, ty as i32)).map(|&t| (t, tx, ty)))
        .collect()
    } else {
      (0..self.len() as u32)
        .map(|t| (t, self.pos[t as usize].0 as i64, self.pos[t as usize].1 as i64))
        .filter(|&(_, tx, ty)| (tx0..=tx1).contains(&tx) && (ty0..=ty1).contains(&ty))
        .collect()
    };
    // the tiles' blocks are kept for this level while the tiles do not change, where that fits
    let keep = self.len() * per_tile * per_tile <= SUB_BLOCKS_KEPT;
    if self.sub_level != level || !keep {
      self.sub_level = level;
      self.sub.clear();
    }
    if keep && self.sub.len() < self.len() {
      self.sub.resize(self.len(), (u64::MAX, Box::default()));
    }
    let mut fresh = vec![(0u32, [0f32; 3]); per_tile * per_tile];
    for (t, tx, ty) in in_view {
      if self.tile_population(t) == 0 {
        continue;
      }
      let v = self.version(t);
      let kept = keep && self.sub[t as usize].0 == v;
      if !kept {
        self.tile_blocks(t, level, pal, &mut fresh);
      }
      let tb: &[(u32, [f32; 3])] = if kept { &self.sub[t as usize].1 } else { &fresh };
      // the tile's first block, as a block of the view
      let (bi, bj) = (((tx * T as i64) >> level) - bx0, ((ty * T as i64) >> level) - by0);
      for q in 0..per_tile {
        let j = bj + q as i64;
        if j < 0 || j as usize >= ny {
          continue;
        }
        for p in 0..per_tile {
          let i = bi + p as i64;
          if i >= 0 && (i as usize) < nx {
            let (n, c) = tb[q * per_tile + p];
            out.add(j as usize * nx + i as usize, n, c);
          }
        }
      }
      if keep && !kept {
        self.sub[t as usize] = (v, fresh.as_slice().into());
      }
    }
  }

  /// The blocks of `2^level` cells a side (a tile's size at most) of tile `t`, row by row: their
  /// live cells and the sums of their colours in `pal`.
  fn tile_blocks(&self, t: u32, level: u32, pal: &Palette, out: &mut [(u32, [f32; 3])]) {
    let (side, per_tile) = (1usize << level, T >> level);
    let mut planes = [0u64; 8];
    for q in 0..per_tile {
      let (mut cnt, mut sum) = ([0u32; T], [[0f32; 3]; T]);
      for y in q * side..(q + 1) * side {
        for (k, p) in planes[..self.planes].iter_mut().enumerate() {
          *p = self.rows[self.base(t, self.cur, k) + y];
        }
        blocks::row_into(&planes[..self.planes], level, 0, pal, &mut cnt, &mut sum);
      }
      for p in 0..per_tile {
        out[q * per_tile + p] = (cnt[p], sum[p]);
      }
    }
  }

  /// The sum of the colours of tile `t`'s cells in `pal`, kept while the tile is not written.
  fn tile_colour(&mut self, t: u32, pal: &Palette) -> [f32; 3] {
    let v = self.version(t);
    if self.colour.len() < self.len() {
      self.colour.resize(self.len(), (u64::MAX, [0.0; 3]));
    }
    if self.colour[t as usize].0 == v {
      return self.colour[t as usize].1;
    }
    let mut one = [(0u32, [0f32; 3])];
    self.tile_blocks(t, TILE_LOG2 as u32, pal, &mut one);
    self.colour[t as usize] = (v, one[0].1);
    one[0].1
  }

  /// Set cells of the current generation: `((x, y), state)`. The tiles they lie in and those
  /// around them are stepped in full in the next two generations, as after a load, and counted as
  /// changed, since their other state is no longer what they were two generations ago; every other
  /// tile keeps its history, so an edit costs its surroundings, not the universe.
  pub fn set_cells(&mut self, cells: &[((i64, i64), u8)]) {
    if cells.is_empty() {
      return;
    }
    let mut touched: Vec<u32> = Vec::new();
    for &((x, y), s) in cells {
      let t = self.tile_at(x.div_euclid(T as i64) as i32, y.div_euclid(T as i64) as i32);
      let (cx, cy) = (x.rem_euclid(T as i64) as u32, y.rem_euclid(T as i64) as usize);
      for k in 0..self.planes {
        let at = self.base(t, self.cur, k) + cy;
        self.rows[at] = (self.rows[at] & !(1u64 << cx)) | (((s >> k) as u64 & 1) << cx);
      }
      self.pop[t as usize * 2 + self.cur] = POP_STALE;
      let v = self.fresh();
      self.wrote[t as usize * 2 + self.cur] = v;
      if touched.last() != Some(&t) && !touched.contains(&t) {
        touched.push(t);
      }
    }
    // a live edge that faces empty space needs a tile there before the next generation
    let dirs = if self.diag { 8 } else { 4 };
    for &t in &touched {
      let live = self.live_edges(t);
      let (tx, ty) = self.pos[t as usize];
      for d in 0..dirs {
        if live >> d & 1 == 1 && self.nbr[t as usize][d] == NONE {
          self.tile_at(tx + DX[d], ty + DY[d]);
        }
      }
    }
    let round = self.round;
    for &t in &touched {
      for n in std::iter::once(t).chain(self.nbr[t as usize]) {
        if n != NONE && self.stamp[n as usize] != round {
          self.stamp[n as usize] = round;
          self.active.push(n);
        }
      }
    }
    self.forced = 2;
  }

  /// Advance `gens` generations; `generation` is the current one (it picks the rule of an
  /// alternating B0 rule).
  pub fn step(&mut self, gens: u64, generation: u64) {
    self.run(gens, generation, 1, None);
  }

  /// [`Tiles::step`] on up to `threads` threads while many tiles are active, until `cancel` is set.
  /// Returns the generations run. A run that was cancelled may have stopped inside a generation:
  /// its tiles hold no state any more and are loaded again before their next use.
  pub fn run(&mut self, gens: u64, generation: u64, threads: usize, cancel: Option<&AtomicBool>) -> u64 {
    self.run_until(gens, generation, threads, cancel, None)
  }

  /// [`Tiles::run`] that also ends when `pause` is set, between two generations: the tiles then
  /// hold the state of the generation reached.
  pub fn run_until(&mut self, gens: u64, generation: u64, threads: usize, cancel: Option<&AtomicBool>, pause: Option<&AtomicBool>) -> u64 {
    let stop = |c: Option<&AtomicBool>| c.is_some_and(|c| c.load(Ordering::Relaxed));
    let mut done = 0u64;
    while done < gens {
      if stop(cancel) || stop(pause) {
        break;
      }
      if self.active.is_empty() {
        // nothing can change: the two states alternate from here on
        let left = gens - done;
        if let Some(mut b) = self.blend.take() {
          if b.room(left) {
            for _ in 0..left {
              self.cur ^= 1;
              self.gens += 1;
              b.next();
              self.note_changes(&mut b);
            }
            self.blend = Some(b);
            return gens;
          }
          self.blend = Some(b);
        }
        self.cur ^= (left & 1) as usize;
        self.gens += left;
        return gens;
      }
      if threads > 1 && self.active.len() * self.planes >= self.par_min {
        done += self.session(gens - done, generation + done, threads, cancel, pause);
        continue;
      }
      let kern = match (&self.odd, (generation + done) & 1) {
        (Some(o), 1) => o,
        _ => &self.even,
      };
      self.flags.clear();
      let rows = self.rows.as_mut_ptr();
      let strips = Strips { mask: self.mask.as_ptr(), round: self.mask_round.as_ptr(), now: self.round, all: self.forced > 0, diag: self.diag };
      for (i, &t) in self.active.iter().enumerate() {
        if i % 64 == 63 && stop(cancel) {
          return done;
        }
        // SAFETY: `new` returns an engine only with AVX2; `t` and its neighbours index `rows`,
        // which holds two states of `planes` planes of 64 rows per tile, and the strip masks
        let f = unsafe {
          let need = strips.need(t, &self.nbr[t as usize]);
          compute(kern, self.planes, self.diag, rows, t, self.cur, &self.nbr[t as usize], self.zero.as_ptr(), &mut self.scratch.slots, need)
        };
        self.flags.push(f);
      }
      self.after_generation();
      done += 1;
    }
    done
  }

  /// Generations on `threads` threads: the active tiles are handed out in batches (a tile reads
  /// its neighbours' current states and writes its own other state, so tiles are independent
  /// within a generation), and between generations this thread alone decides who is stepped
  /// next. The threads are kept for as long as many tiles stay active. Returns the generations run.
  ///
  /// A generation waits for the batches that were taken, not for the threads: a thread the
  /// system has not started yet, or has put aside for another program, takes no batch, and this
  /// thread and the others step the tiles without it. (A generation that waited for every thread
  /// to report stood still for as long as one of them was not running: 150 ms were seen in a
  /// run that woke its threads sixty times a second.)
  fn session(&mut self, gens: u64, generation: u64, threads: usize, cancel: Option<&AtomicBool>, pause: Option<&AtomicBool>) -> u64 {
    #[derive(Clone, Copy)]
    struct Job {
      kern: *const Kernel,
      planes: usize,
      diag: bool,
      rows: *mut u64,
      cur: usize,
      nbr: *const [u32; 8],
      zero: *const u64,
      active: *const u32,
      len: usize,
      flags: *mut u64,
      strips: Strips,
      cancel: *const AtomicBool,
    }
    // SAFETY: a job is copied under its lock, and what it points to is read, or written per
    // tile by the one thread that took the tile's batch, as `work` says
    unsafe impl Send for Job {}
    const BATCH: usize = 8;
    // `next` holds the round in its upper half and the first tile not yet taken in its lower
    const HALF: u32 = usize::BITS / 2;
    const INDEX: usize = (1 << HALF) - 1;
    /// Step batches of the active tiles of round `round` until none is left. A batch is taken by
    /// moving `next` on from the value read, round and all: a thread that comes late for its
    /// round takes nothing of the next one with the job of the last. `busy` counts the threads
    /// between looking for a batch and being done with it, so that whoever finds no batch left
    /// and nobody busy knows the generation is stepped.
    unsafe fn work(j: &Job, round: usize, next: &AtomicUsize, busy: &AtomicUsize, sc: &mut Scratch) {
      loop {
        busy.fetch_add(1, Ordering::SeqCst);
        let v = next.load(Ordering::SeqCst);
        let i = v & INDEX;
        let over = v >> HALF != round & INDEX || i >= j.len || (!j.cancel.is_null() && (*j.cancel).load(Ordering::Relaxed));
        if over || next.compare_exchange(v, v + BATCH, Ordering::SeqCst, Ordering::SeqCst).is_err() {
          busy.fetch_sub(1, Ordering::SeqCst);
          if over {
            break;
          }
          // (another thread took that batch)
          continue;
        }
        for q in i..(i + BATCH).min(j.len) {
          let t = *j.active.add(q);
          let nb = &*j.nbr.add(t as usize);
          *j.flags.add(q) = compute(&*j.kern, j.planes, j.diag, j.rows, t, j.cur, nb, j.zero, &mut sc.slots, j.strips.need(t, nb));
        }
        busy.fetch_sub(1, Ordering::SeqCst);
      }
    }
    let (planes, n_slots) = (self.planes, self.scratch.slots.len());
    let null = Job { kern: std::ptr::null(), planes, diag: self.diag, rows: std::ptr::null_mut(), cur: 0, nbr: std::ptr::null(), zero: std::ptr::null(), active: std::ptr::null(), len: 0, flags: std::ptr::null_mut(), strips: Strips { mask: std::ptr::null(), round: std::ptr::null(), now: 0, all: true, diag: self.diag }, cancel: std::ptr::null() };
    // the round's job, with its number
    let job = std::sync::Mutex::new((0usize, null));
    let (round, next, busy, quit) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicBool::new(false));
    let mut done = 0u64;
    std::thread::scope(|sc| {
      for _ in 1..threads {
        let (job, round, next, busy, quit) = (&job, &round, &next, &busy, &quit);
        sc.spawn(move || {
          let mut scratch = Scratch::new(n_slots);
          let mut seen = 0usize;
          loop {
            // the next generation (a generation takes well under a millisecond: spin, and give
            // the core away once that did not do)
            let mut wait = super::Backoff::new();
            loop {
              if quit.load(Ordering::Acquire) {
                return;
              }
              if round.load(Ordering::Acquire) != seen {
                break;
              }
              wait.snooze();
            }
            // the job as it stands, which may be a later round's than the one that was seen
            let (r, j) = *job.lock().unwrap();
            seen = r;
            // SAFETY: the job is this round's, and a batch is taken for this round only
            unsafe { work(&j, r, next, busy, &mut scratch) };
          }
        });
      }
      let mut scratch = std::mem::replace(&mut self.scratch, Scratch::new(0));
      let mut r = 0usize;
      while done < gens && self.active.len() * planes >= self.par_min / 2 && !cancel.is_some_and(|c| c.load(Ordering::Relaxed)) && !pause.is_some_and(|c| c.load(Ordering::Relaxed)) {
        let kern: *const Kernel = match (&self.odd, (generation + done) & 1) {
          (Some(o), 1) => o,
          _ => &self.even,
        };
        self.flags.clear();
        self.flags.resize(self.active.len(), 0);
        r += 1;
        let j = Job { kern, planes, diag: self.diag, rows: self.rows.as_mut_ptr(), cur: self.cur, nbr: self.nbr.as_ptr(), zero: self.zero.as_ptr(), active: self.active.as_ptr(), len: self.active.len(), flags: self.flags.as_mut_ptr(), strips: Strips { mask: self.mask.as_ptr(), round: self.mask_round.as_ptr(), now: self.round, all: self.forced > 0, diag: self.diag }, cancel: cancel.map_or(std::ptr::null(), |c| c as *const AtomicBool) };
        {
          // the job and its round's first batch together: whoever copies the job finds `next`
          // set for it. No thread is at work here: the generation before waited for them
          let mut slot = job.lock().unwrap();
          *slot = (r, j);
          next.store((r & INDEX) << HALF, Ordering::SeqCst);
        }
        round.store(r, Ordering::Release);
        // SAFETY: as for the single thread of `run`; a tile is stepped by the one thread that
        // took its batch
        unsafe { work(&j, r, &next, &busy, &mut scratch) };
        // every batch is taken: the generation is stepped when the threads that took them are done
        let mut wait = super::Backoff::new();
        while busy.load(Ordering::SeqCst) != 0 {
          wait.snooze();
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
          // the generation may be half done
          break;
        }
        self.after_generation();
        done += 1;
      }
      quit.store(true, Ordering::Release);
      self.scratch = scratch;
    });
    done
  }

  /// After the active tiles were stepped (their reports in `flags`): who is stepped next (the
  /// tiles that changed, and those an edge that changed faces), and the other state becomes the
  /// current one.
  fn after_generation(&mut self) {
    self.tile_gens += self.active.len() as u64;
    self.round = self.round.wrapping_add(1);
    if self.round == 0 {
      self.stamp.fill(0);
      self.mask_round.fill(0);
      self.round = 1;
    }
    let forced = self.forced > 0;
    self.forced = self.forced.saturating_sub(1);
    let dirs = if self.diag { 8 } else { 4 };
    let mut next = std::mem::take(&mut self.next);
    next.clear();
    let active = std::mem::take(&mut self.active);
    for (i, &t) in active.iter().enumerate() {
      let f = self.flags[i] as u32;
      self.mask[t as usize] = (self.flags[i] >> 32) as u16;
      self.strip_gens += self.flags[i] >> 48;
      self.mask_round[t as usize] = self.round;
      self.pop[t as usize * 2 + (self.cur ^ 1)] = POP_STALE;
      // (the flags compare the rows written with those they overwrote: rows that came out as they
      // were keep their version)
      if f & CH_ANY != 0 {
        let v = self.fresh();
        self.wrote[t as usize * 2 + (self.cur ^ 1)] = v;
      }
      let ch = if forced { 0x1FF } else { f & 0x1FF };
      if ch == 0 {
        continue;
      }
      if ch & CH_ANY != 0 && self.stamp[t as usize] != self.round {
        self.stamp[t as usize] = self.round;
        next.push(t);
      }
      for d in 0..dirs {
        if ch >> d & 1 == 0 {
          continue;
        }
        let mut n = self.nbr[t as usize][d];
        if n == NONE {
          if f >> (LIVE_SHIFT + d as u32) & 1 == 0 {
            continue;
          }
          let (tx, ty) = self.pos[t as usize];
          n = self.tile_at(tx + DX[d], ty + DY[d]);
        }
        if self.stamp[n as usize] != self.round {
          self.stamp[n as usize] = self.round;
          next.push(n);
        }
      }
    }
    self.next = active;
    self.active = next;
    self.cur ^= 1;
    self.gens += 1;
    if let Some(mut b) = self.blend.take() {
      if b.room(1) {
        b.next();
        self.note_changes(&mut b);
      }
      self.blend = Some(b);
    }
  }

  /// The cells of `b`'s view that the last generation changed: a tile's two states differ there.
  /// (A tile not stepped holds the state of two generations before, which may differ from the
  /// last.)
  fn note_changes(&self, b: &mut Recording) {
    let r = b.rect();
    if r.is_empty() || self.is_empty() {
      return;
    }
    let (tx0, tx1) = (r.x.div_euclid(T as i64), (r.x1() - 1).div_euclid(T as i64));
    let (ty0, ty1) = (r.y.div_euclid(T as i64), (r.y1() - 1).div_euclid(T as i64));
    let fits = |v: i64| v >= i32::MIN as i64 && v <= i32::MAX as i64;
    let mut visit = |t: u32, tx: i64, ty: i64| {
      let (x0, y0) = (tx * T as i64, ty * T as i64);
      // the tile's columns and rows in view
      let (c0, c1) = ((r.x - x0).clamp(0, T as i64), (r.x1() - x0).clamp(0, T as i64));
      let cols = if c1 - c0 == T as i64 { u64::MAX } else { ((1u64 << (c1 - c0)) - 1) << c0 };
      for y in (r.y - y0).clamp(0, T as i64) as usize..(r.y1() - y0).clamp(0, T as i64) as usize {
        let mut changed = 0u64;
        for k in 0..self.planes {
          changed |= self.rows[self.base(t, self.cur, k) + y] ^ self.rows[self.base(t, self.cur ^ 1, k) + y];
        }
        changed &= cols;
        while changed != 0 {
          let x = changed.trailing_zeros();
          changed &= changed - 1;
          let mut s = 0u8;
          for k in 0..self.planes {
            s |= ((self.rows[self.base(t, self.cur, k) + y] >> x & 1) as u8) << k;
          }
          b.change(x0 + x as i64, y0 + y as i64, s);
        }
      }
    };
    if ((tx1 - tx0 + 1) as u128) * ((ty1 - ty0 + 1) as u128) <= self.len() as u128 {
      for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
          if let Some(&t) = (fits(tx) && fits(ty)).then(|| self.map.get(&(tx as i32, ty as i32))).flatten() {
            visit(t, tx, ty);
          }
        }
      }
    } else {
      for t in 0..self.len() as u32 {
        let (tx, ty) = (self.pos[t as usize].0 as i64, self.pos[t as usize].1 as i64);
        if (tx0..=tx1).contains(&tx) && (ty0..=ty1).contains(&ty) {
          visit(t, tx, ty);
        }
      }
    }
  }
}

/// Bits 0..8 from the top row, the bottom row and whether the west and east columns are set.
#[inline(always)]
fn edge_bits(top: u64, bottom: u64, west: bool, east: bool) -> u32 {
  (top != 0) as u32
    | ((bottom != 0) as u32) << S
    | (west as u32) << W
    | (east as u32) << E
    | ((top & 1) as u32) << NW
    | ((top >> 63) as u32) << NE
    | ((bottom & 1) as u32) << SW
    | ((bottom >> 63) as u32) << SE
}


/// Which strips of a tile have to be stepped: the masks of the last generation's changes.
#[derive(Clone, Copy)]
struct Strips {
  mask: *const u16,
  round: *const u32,
  now: u32,
  /// a state without history: every strip
  all: bool,
  diag: bool,
}

impl Strips {
  /// The strips of tile `t` whose inputs differ from two generations ago: a strip that changed,
  /// the strips beside it, the strips beside a changed strip of the tiles east and west, and the
  /// first or last strip where the facing strip of a tile above or below changed.
  #[inline(always)]
  unsafe fn need(&self, t: u32, nbr: &[u32; 8]) -> u32 {
    if self.all {
      return 0xFFFF;
    }
    let m = |i: u32| -> u32 {
      if i != NONE && *self.round.add(i as usize) == self.now {
        *self.mask.add(i as usize) as u32
      } else {
        0
      }
    };
    let wide = |m: u32| (m | m << 1 | m >> 1) & 0xFFFF;
    let mut need = wide(m(t)) | wide(m(nbr[E])) | wide(m(nbr[W])) | m(nbr[N]) >> 15 | (m(nbr[S]) & 1) << 15;
    if self.diag {
      need |= m(nbr[NE]) >> 15 | m(nbr[NW]) >> 15 | (m(nbr[SE]) & 1) << 15 | (m(nbr[SW]) & 1) << 15;
    }
    need
  }
}

/// What a tile's new state changed and where it is live, gathered while its strips are written.
struct Acc {
  ch_all: __m256i,
  ch_top: __m256i,
  ch_bottom: __m256i,
  lv_all: __m256i,
  lv_top: __m256i,
  lv_bottom: __m256i,
  /// the strips that changed
  mask: u32,
}

impl Acc {
  #[inline(always)]
  fn new() -> Acc {
    let z = Y::ZERO.0;
    Acc { ch_all: z, ch_top: z, ch_bottom: z, lv_all: z, lv_top: z, lv_bottom: z, mask: 0 }
  }
  /// Write strip `r` (rows `4r..4r+4`) of a plane at `p`, over the state of two generations ago.
  #[inline(always)]
  unsafe fn put(&mut self, p: *mut u64, r: usize, o: __m256i) {
    let p = p.add(4 * r) as *mut __m256i;
    let d = _mm256_xor_si256(o, _mm256_loadu_si256(p));
    _mm256_storeu_si256(p, o);
    self.mask |= ((_mm256_testz_si256(d, d) == 0) as u32) << r;
    self.ch_all = _mm256_or_si256(self.ch_all, d);
    self.lv_all = _mm256_or_si256(self.lv_all, o);
    if r == 0 {
      self.ch_top = _mm256_or_si256(self.ch_top, d);
      self.lv_top = _mm256_or_si256(self.lv_top, o);
    }
    if r == T / 4 - 1 {
      self.ch_bottom = _mm256_or_si256(self.ch_bottom, d);
      self.lv_bottom = _mm256_or_si256(self.lv_bottom, o);
    }
  }
  /// The tile's report: the flags, in bits 32 to 47 the strips that changed, and above them the
  /// number of strips stepped (`need`).
  #[inline]
  #[target_feature(enable = "avx2")]
  fn report(&self, need: u32) -> u64 {
    let west_col = _mm256_set1_epi64x(1);
    let east_col = _mm256_set1_epi64x(i64::MIN);
    let bits = |all: __m256i, top: __m256i, bottom: __m256i| -> u32 {
      edge_bits(_mm256_extract_epi64(top, 0) as u64, _mm256_extract_epi64(bottom, 3) as u64, _mm256_testz_si256(all, west_col) == 0, _mm256_testz_si256(all, east_col) == 0)
    };
    let any = (self.mask != 0) as u32;
    let flags = bits(self.ch_all, self.ch_top, self.ch_bottom) | any << 8 | bits(self.lv_all, self.lv_top, self.lv_bottom) << LIVE_SHIFT;
    flags as u64 | (self.mask as u64) << 32 | (need.count_ones() as u64) << 48
  }
}

/// A plane of a tile with the row above it and the row below it: where the rows that a strip
/// reads come from. `mid` has 64 rows; `above` and `below` point to one row each.
#[derive(Clone, Copy)]
struct Src {
  mid: *const u64,
  above: *const u64,
  below: *const u64,
}

impl Src {
  /// The four rows of strip `r` moved by `O - 1` rows (0: one up, 1: the strip itself, 2: one
  /// down), read where they lie: only the first and the last strip reach into another tile.
  #[inline(always)]
  unsafe fn rows<const O: usize>(&self, r: usize) -> __m256i {
    let at = |i: usize| _mm256_loadu_si256(self.mid.add(i) as *const __m256i);
    match O {
      1 => at(4 * r),
      0 if r > 0 => at(4 * r - 1),
      0 => {
        // the row above, then rows 0, 1, 2
        let v = _mm256_permute4x64_epi64(at(0), 0b10_01_00_00);
        _mm256_blend_epi32(v, _mm256_castsi128_si256(_mm_cvtsi64_si128(*self.above as i64)), 0b0000_0011)
      }
      _ if r < T / 4 - 1 => at(4 * r + 1),
      _ => {
        // rows 61, 62, 63, then the row below
        let v = _mm256_permute4x64_epi64(at(T - 4), 0b11_11_10_01);
        _mm256_blend_epi32(v, _mm256_set1_epi64x(*self.below as i64), 0b1100_0000)
      }
    }
  }
}

/// The strips `need` of a tile of a Life-like rule on the Moore neighbourhood: per strip the rows
/// above, the rows themselves and the rows below are summed along the row (west and east as two
/// bits; with the centre for the rows above and below), and the count of eight neighbours is the
/// sum of the three two-bit numbers.
#[inline(always)]
unsafe fn moore(birth: u16, survive: u16, own: Src, east: Src, west: Src, dst: *mut u64, need: u32, acc: &mut Acc) {
  let both = birth & survive;
  let (born, kept) = (birth & !survive, survive & !birth);
  let z = _mm256_setzero_si256();
  // west + east of a row, two bits
  let sides = |c: __m256i, ce: __m256i, cw: __m256i| -> (__m256i, __m256i) {
    let e = _mm256_or_si256(_mm256_srli_epi64(c, 1), _mm256_slli_epi64(ce, 63));
    let w = _mm256_or_si256(_mm256_slli_epi64(c, 1), _mm256_srli_epi64(cw, 63));
    (_mm256_xor_si256(w, e), _mm256_and_si256(w, e))
  };
  let mut strips = need;
  while strips != 0 {
    let r = strips.trailing_zeros() as usize;
    strips &= strips - 1;
    let (c, n, s) = (own.rows::<1>(r), own.rows::<0>(r), own.rows::<2>(r));
    let (x0, x1) = sides(c, east.rows::<1>(r), west.rows::<1>(r));
    let (nx, ny) = sides(n, east.rows::<0>(r), west.rows::<0>(r));
    let (sx, sy) = sides(s, east.rows::<2>(r), west.rows::<2>(r));
    let (a0, a1) = (_mm256_xor_si256(nx, n), _mm256_or_si256(ny, _mm256_and_si256(n, nx)));
    let (b0, b1) = (_mm256_xor_si256(sx, s), _mm256_or_si256(sy, _mm256_and_si256(s, sx)));
    let any = _mm256_or_si256(_mm256_or_si256(_mm256_or_si256(a0, a1), _mm256_or_si256(b0, b1)), _mm256_or_si256(_mm256_or_si256(x0, x1), c));
    if _mm256_testz_si256(any, any) != 0 {
      acc.put(dst, r, z);
      continue;
    }
    // count = (a1 a0) + (b1 b0) + (x1 x0), bits n3 n2 n1 n0
    let ab = _mm256_xor_si256(a0, b0);
    let n0 = _mm256_xor_si256(ab, x0);
    let k0 = _mm256_or_si256(_mm256_and_si256(a0, b0), _mm256_and_si256(x0, ab));
    let u = _mm256_xor_si256(a1, b1);
    let v = _mm256_xor_si256(x1, k0);
    let n1 = _mm256_xor_si256(u, v);
    let (p, q, t) = (_mm256_and_si256(a1, b1), _mm256_and_si256(x1, k0), _mm256_and_si256(u, v));
    let n2 = _mm256_xor_si256(_mm256_xor_si256(p, q), t);
    let n3 = _mm256_and_si256(p, q);
    // the count's low two bits decoded, then joined with the high two per count of the rule
    let ones = _mm256_cmpeq_epi64(z, z);
    let (m0, m1) = (_mm256_xor_si256(n0, ones), _mm256_xor_si256(n1, ones));
    let low = [_mm256_and_si256(m0, m1), _mm256_and_si256(n0, m1), _mm256_and_si256(m0, n1), _mm256_and_si256(n0, n1)];
    let high = _mm256_or_si256(n2, n3);
    let is = |k: u32| -> __m256i {
      match k {
        0..=3 => _mm256_andnot_si256(high, low[k as usize]),
        4..=7 => _mm256_and_si256(n2, low[k as usize - 4]),
        _ => n3,
      }
    };
    let any_of = |mut set: u16| -> __m256i {
      let mut o = z;
      while set != 0 {
        o = _mm256_or_si256(o, is(set.trailing_zeros()));
        set &= set - 1;
      }
      o
    };
    let o = _mm256_or_si256(any_of(both), _mm256_or_si256(_mm256_and_si256(c, any_of(kept)), _mm256_andnot_si256(c, any_of(born))));
    acc.put(dst, r, o);
  }
}

/// One generation of the strips `need` of tile `t`: from its state `cur` and its neighbours' into
/// its other state (a strip that is not needed keeps what the other state holds, which is what it
/// would become). Nothing is copied: a strip's rows are read where they lie. Returns what changed
/// against the state overwritten (that of two generations before), which edges are live, the
/// strips that changed and how many were stepped ([`Acc::report`]).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn compute(kern: &Kernel, planes: usize, diag: bool, rows: *mut u64, t: u32, cur: usize, nbr: &[u32; 8], zero: *const u64, slots: &mut [Y], need: u32) -> u64 {
  if need == 0 {
    return 0;
  }
  let src = |tile: u32, k: usize| -> *const u64 { rows.add(((tile as usize * 2 + cur) * planes + k) * T) as *const u64 };
  let dst = |k: usize| -> *mut u64 { rows.add(((t as usize * 2 + (cur ^ 1)) * planes + k) * T) };
  // plane `k` of a tile with the last row of the tile above it and the first of the tile below
  let of = |above: u32, mid: u32, below: u32, k: usize| -> Src {
    Src {
      mid: if mid != NONE { src(mid, k) } else { zero },
      above: if above != NONE { src(above, k).add(T - 1) } else { zero },
      below: if below != NONE { src(below, k) } else { zero },
    }
  };
  let none = Src { mid: zero, above: zero, below: zero };
  let (mut own, mut east, mut west) = ([none; 8], [none; 8], [none; 8]);
  for k in 0..planes {
    own[k] = of(nbr[N], t, nbr[S], k);
    // the tiles east and west, whose facing columns carry into this tile's (their corners' rows
    // are read by rules with diagonals only)
    east[k] = of(nbr[NE], nbr[E], nbr[SE], k);
    west[k] = of(nbr[NW], nbr[W], nbr[SW], k);
  }
  let e_of = |c: __m256i, ce: __m256i| _mm256_or_si256(_mm256_srli_epi64(c, 1), _mm256_slli_epi64(ce, 63));
  let w_of = |c: __m256i, cw: __m256i| _mm256_or_si256(_mm256_slli_epi64(c, 1), _mm256_srli_epi64(cw, 63));
  let z = _mm256_setzero_si256();
  let mut acc = Acc::new();
  if let Kernel::Life { birth, survive, nbhd: Neighbourhood::Moore } = kern {
    moore(*birth, *survive, own[0], east[0], west[0], dst(0), need, &mut acc);
    return acc.report(need);
  }
  let mut strips = need;
  while strips != 0 {
    let r = strips.trailing_zeros() as usize;
    strips &= strips - 1;
    let mut out = [z; 8];
    match kern {
      Kernel::Life { birth, survive, nbhd } => {
        let (c, n, s) = (own[0].rows::<1>(r), own[0].rows::<0>(r), own[0].rows::<2>(r));
        let (ce, cw) = (east[0].rows::<1>(r), west[0].rows::<1>(r));
        let mut w = [Y::ZERO; 9];
        w[IC] = Y(c);
        w[IN] = Y(n);
        w[IS] = Y(s);
        w[IE] = Y(e_of(c, ce));
        w[IW] = Y(w_of(c, cw));
        let mut any = _mm256_or_si256(_mm256_or_si256(c, n), _mm256_or_si256(s, _mm256_or_si256(ce, cw)));
        if diag {
          let (ne, se, nw, sw) = (east[0].rows::<0>(r), east[0].rows::<2>(r), west[0].rows::<0>(r), west[0].rows::<2>(r));
          w[INE] = Y(e_of(n, ne));
          w[ISE] = Y(e_of(s, se));
          w[INW] = Y(w_of(n, nw));
          w[ISW] = Y(w_of(s, sw));
          any = _mm256_or_si256(any, _mm256_or_si256(_mm256_or_si256(ne, se), _mm256_or_si256(nw, sw)));
        }
        if _mm256_testz_si256(any, any) == 0 {
          out[0] = life_g(&w, *birth, *survive, *nbhd).0;
        }
      }
      Kernel::C5(c5) => {
        let (mut c, mut n, mut e, mut s, mut w) = ([Y::ZERO; 5], [Y::ZERO; 5], [Y::ZERO; 5], [Y::ZERO; 5], [Y::ZERO; 5]);
        let mut any = z;
        for k in 0..5 {
          let (cc, nn, ss) = (own[k].rows::<1>(r), own[k].rows::<0>(r), own[k].rows::<2>(r));
          let (ee, ww) = (e_of(cc, east[k].rows::<1>(r)), w_of(cc, west[k].rows::<1>(r)));
          c[k] = Y(cc);
          n[k] = Y(nn);
          s[k] = Y(ss);
          e[k] = Y(ee);
          w[k] = Y(ww);
          any = _mm256_or_si256(any, _mm256_or_si256(_mm256_or_si256(cc, nn), _mm256_or_si256(ss, _mm256_or_si256(ee, ww))));
        }
        if _mm256_testz_si256(any, any) == 0 {
          let o = c5_step(*c5, c, n, e, s, w);
          for k in 0..5 {
            out[k] = o[k].0;
          }
        }
      }
      Kernel::Network(_, Some(_)) | Kernel::Compiled(_) => {
        let mut nb = [[z; 9]; 8];
        let mut any = z;
        for k in 0..planes {
          let (c, n, s) = (own[k].rows::<1>(r), own[k].rows::<0>(r), own[k].rows::<2>(r));
          let a = &mut nb[k];
          a[IC] = c;
          a[IN] = n;
          a[IS] = s;
          a[IE] = e_of(c, east[k].rows::<1>(r));
          a[IW] = w_of(c, west[k].rows::<1>(r));
          if diag {
            a[INE] = e_of(n, east[k].rows::<0>(r));
            a[ISE] = e_of(s, east[k].rows::<2>(r));
            a[INW] = w_of(n, west[k].rows::<0>(r));
            a[ISW] = w_of(s, west[k].rows::<2>(r));
          }
          for v in a.iter() {
            any = _mm256_or_si256(any, *v);
          }
        }
        if _mm256_testz_si256(any, any) == 0 {
          match kern {
            // SAFETY: the tiles run only where AVX2 does
            Kernel::Compiled(c) => unsafe { c.eval_avx2(&nb, &mut out[..planes]) },
            Kernel::Network(_, Some(prog)) => {
              prog.eval(&nb, slots);
              for (k, o) in out.iter_mut().enumerate().take(planes) {
                *o = prog.output(slots, k).0;
              }
            }
            _ => unreachable!("matched above"),
          }
        }
      }
      _ => unreachable!("a kernel without registers"),
    }
    for (k, &o) in out.iter().enumerate().take(planes) {
      acc.put(dst(k), r, o);
    }
  }
  acc.report(need)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::cpu::{Leaf, PlaneGrid};

  /// A random pattern of `w × h` cells at `(x0, y0)`, one cell in `one_in` live, into the tiles and
  /// into a grid with a margin of `m` cells around it.
  #[allow(clippy::too_many_arguments)]
  fn fill(t: &mut Tiles, g: &mut PlaneGrid, m: usize, x0: i32, y0: i32, w: usize, h: usize, states: u32, seed: u64, one_in: u64) {
    let mut s = seed;
    for y in 0..h {
      for x in 0..w {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        if s % one_in != 0 {
          continue;
        }
        let v = (1 + (s >> 20) % (states as u64 - 1)) as u8;
        g.set(m + x, m + y, v);
        let (cx, cy) = (x0 + x as i32, y0 + y as i32);
        let tile = t.tile_at(cx >> 6, cy >> 6);
        for k in 0..t.planes {
          if v >> k & 1 == 1 {
            t.plane_mut(tile, k)[(cy & 63) as usize] |= 1u64 << (cx & 63);
          }
        }
      }
    }
  }

  fn cell(t: &Tiles, x: i32, y: i32) -> u8 {
    match t.map.get(&(x >> 6, y >> 6)) {
      None => 0,
      Some(&tile) => (0..t.planes).map(|k| ((t.plane(tile, k)[(y & 63) as usize] >> (x & 63) & 1) as u8) << k).sum(),
    }
  }

  /// The tiles against the grid kernel without SIMD, on a random pattern that grows into the
  /// margin, checked every few generations.
  #[test]
  fn tiles_equal_the_grid_kernel() {
    if !has_avx2() {
      return;
    }
    for (name, threads) in ["B3/S23", "B36/S23", "B2/S34H", "B13/S0V", "B03/S23", "B0123478/S01234678", "B1357/S1357", "Hutton32b", "Hutton32", "Nobili32"].into_iter().flat_map(|n| [(n, 1usize), (n, 4)]) {
      let rule = Rule::named(name).unwrap();
      let mut t = Tiles::new(&rule).expect("a tile engine");
      // the pattern is small: on four threads every generation is split, whatever its size
      t.par_min = if threads > 1 { 1 } else { PAR_MIN };
      let (m, w, h) = (70usize, 150usize, 100usize);
      let (x0, y0) = (-37i32, 21i32);
      let mut g = PlaneGrid::new(rule.planes() as usize, w + 2 * m, h + 2 * m);
      fill(&mut t, &mut g, m, x0, y0, w, h, rule.states(), 0x51ED_270B ^ name.len() as u64, 3);
      t.prepare();
      let leaf = Leaf::new(&rule).with_simd(false);
      let mut tmp = g.clone();
      let mut generation = 0u64;
      for chunk in [1u64, 1, 2, 3, 5, 8, 13, 31] {
        assert_eq!(t.run(chunk, generation, threads, None), chunk);
        leaf.step(&mut g, &mut tmp, chunk as usize, generation);
        generation += chunk;
        // inside what the margin still keeps exact
        let reach = generation as usize;
        assert!(reach <= m);
        for y in 0..g.h {
          for x in 0..g.width().min(w + 2 * m) {
            let (cx, cy) = (x0 + x as i32 - m as i32, y0 + y as i32 - m as i32);
            assert_eq!(cell(&t, cx, cy), g.get(x, y), "{name} on {threads} thread(s): cell ({cx}, {cy}) at generation {generation}");
          }
        }
      }
    }
  }

  /// Thin patterns, where most strips of a stepped tile are left alone: small things that move,
  /// turn and die far apart, for long enough to cross tiles and to settle.
  #[test]
  fn strips_equal_the_grid_kernel() {
    if !has_avx2() {
      return;
    }
    let samples = crate::rule::embedded_samples();
    let named = [("B3/S23", 9u64, 1usize), ("B3/S23", 23, 4), ("B36/S23", 11, 1), ("B2/S34H", 31, 1), ("B13/S0V", 97, 4), ("B03/S23", 13, 1), ("B3/S12345", 61, 1), ("Hutton32b", 7, 1), ("Nobili32", 5, 4)].map(|(n, o, t)| (Rule::named(n).unwrap(), o, t));
    // and the compiled networks of embedded rule tables
    let embedded: Vec<(Rule, u64, usize)> = samples.iter().enumerate().map(|(i, r)| (r.clone(), [3u64, 5, 2, 7, 11, 13][i % 6], 1 + (i % 2) * 3)).collect();
    for (rule, one_in, threads) in named.into_iter().chain(embedded) {
      let name = rule.name().to_string();
      let name = name.as_str();
      let mut t = Tiles::new(&rule).expect("a tile engine");
      t.par_min = if threads > 1 { 1 } else { PAR_MIN };
      let (m, w, h) = (260usize, 230usize, 170usize);
      let (x0, y0) = (-101i32, 53i32);
      let mut g = PlaneGrid::new(rule.planes() as usize, w + 2 * m, h + 2 * m);
      fill(&mut t, &mut g, m, x0, y0, w, h, rule.states(), 0x9E37_79B9 ^ (one_in << 8) ^ name.len() as u64, one_in);
      t.prepare();
      let leaf = Leaf::new(&rule).with_simd(false);
      let mut tmp = g.clone();
      let mut generation = 0u64;
      for chunk in [1u64, 1, 1, 2, 3, 4, 7, 16, 29, 64, 61, 70] {
        assert_eq!(t.run(chunk, generation, threads, None), chunk);
        leaf.step(&mut g, &mut tmp, chunk as usize, generation);
        generation += chunk;
        assert!(generation as usize <= m);
        for y in 0..g.h {
          for x in 0..g.width().min(w + 2 * m) {
            let (cx, cy) = (x0 + x as i32 - m as i32, y0 + y as i32 - m as i32);
            assert_eq!(cell(&t, cx, cy), g.get(x, y), "{name} (1 in {one_in}) on {threads} thread(s): cell ({cx}, {cy}) at generation {generation}");
          }
        }
      }
    }
  }

  /// A blinker and a block cost nothing once they are known to repeat.
  #[test]
  fn still_and_period_two_go_quiet() {
    if !has_avx2() {
      return;
    }
    let rule = Rule::named("B3/S23").unwrap();
    let mut t = Tiles::new(&rule).unwrap();
    let tile = t.tile_at(0, 0);
    for (x, y) in [(10, 10), (11, 10), (12, 10), (30, 30), (31, 30), (30, 31), (31, 31)] {
      t.plane_mut(tile, 0)[y] |= 1u64 << x;
    }
    t.prepare();
    t.step(8, 0);
    assert_eq!(t.active(), 0);
    let before = t.tile_gens;
    t.step(1001, 8);
    assert_eq!(t.tile_gens, before);
    // an odd number of generations later the blinker stands upright
    assert_eq!(t.plane(tile, 0)[9] >> 11 & 1, 1);
    assert_eq!(t.plane(tile, 0)[10] >> 10 & 1, 0);
  }
}
