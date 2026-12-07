//! Brute force on the CPU: cells as bit-planes in `u64` words, stepped by the rule's network 64 cells
//! at a time (the Life-like adder tree, the compiled Hutton32b circuit, any other gate network), or
//! cell by cell through the table or tree for rules without one.
//!
//! A [`PlaneGrid`] holds `planes` planes of `h` rows of `ww` words; bit i of word j of a row is the
//! cell at x = 64 j + i. Cells outside the grid are 0. Windows that the recursion brute-forces are
//! laid side by side in one grid, an atlas: garbage from a neighbouring window travels one cell per
//! generation and cannot reach a window's centre in a quarter of its side.

use std::sync::Arc;

use super::simd::{self, circuits, Compiled, Lanes};
use crate::{
  rule::{Network, NetworkKind, Neighbourhood, Pos, Rule},
  tile::TileGeom,
};

/// The netlist of a rule as a program on registers, where the CPU family has one.
#[cfg(target_arch = "x86_64")]
type ProgRef = Option<Arc<super::win::Prog>>;
#[cfg(not(target_arch = "x86_64"))]
type ProgRef = ();

/// The compiled circuits of the canonical rules of five bit-planes on the von Neumann neighbourhood.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum C5 {
  Hutton32b,
  Hutton32,
  Nobili32,
  JvN29,
}

impl C5 {
  pub(super) fn of(kind: NetworkKind) -> Option<C5> {
    match kind {
      NetworkKind::Hutton32b => Some(C5::Hutton32b),
      NetworkKind::Hutton32 => Some(C5::Hutton32),
      NetworkKind::Nobili32 => Some(C5::Nobili32),
      NetworkKind::JvN29 => Some(C5::JvN29),
      _ => None,
    }
  }
  pub(super) fn name(self) -> &'static str {
    match self {
      C5::Hutton32b => "Hutton32b circuit",
      C5::Hutton32 => "Hutton32 circuit",
      C5::Nobili32 => "Nobili32 circuit",
      C5::JvN29 => "JvN29 circuit",
    }
  }
}

/// One generation of a 32-state circuit on any word type.
#[inline(always)]
pub(super) fn c5_step<W: Lanes>(k: C5, c: [W; 5], n: [W; 5], e: [W; 5], s: [W; 5], w: [W; 5]) -> [W; 5] {
  match k {
    C5::Hutton32b => circuits::hutton32b_step(c, n, e, s, w),
    C5::Hutton32 => circuits::hutton32_step(c, n, e, s, w),
    C5::Nobili32 => circuits::nobili32_step(c, n, e, s, w),
    C5::JvN29 => circuits::jvn29_step(c, n, e, s, w),
  }
}

/// Cells as bit-planes, `u64` words.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct PlaneGrid {
  pub planes: usize,
  pub h: usize,
  /// words per row
  pub ww: usize,
  pub data: Vec<u64>,
}

impl PlaneGrid {
  pub fn new(planes: usize, w_cells: usize, h: usize) -> PlaneGrid {
    let ww = w_cells.div_ceil(64).max(1);
    PlaneGrid { planes, h, ww, data: vec![0; planes * h * ww] }
  }
  pub fn width(&self) -> usize {
    self.ww * 64
  }
  /// Re-shape to `planes` planes of `w_cells` by `h`, all zero, reusing the allocation.
  pub fn reset(&mut self, planes: usize, w_cells: usize, h: usize) {
    self.planes = planes;
    self.h = h;
    self.ww = w_cells.div_ceil(64).max(1);
    self.data.clear();
    self.data.resize(planes * h * self.ww, 0);
  }
  #[inline]
  fn idx(&self, k: usize, y: usize, j: usize) -> usize {
    (k * self.h + y) * self.ww + j
  }
  pub fn clear(&mut self) {
    self.data.fill(0);
  }
  #[inline]
  pub fn get(&self, x: usize, y: usize) -> u8 {
    let mut c = 0u8;
    for k in 0..self.planes {
      c |= (((self.data[self.idx(k, y, x / 64)] >> (x % 64)) & 1) as u8) << k;
    }
    c
  }
  #[inline]
  pub fn set(&mut self, x: usize, y: usize, v: u8) {
    for k in 0..self.planes {
      let i = self.idx(k, y, x / 64);
      let m = 1u64 << (x % 64);
      if (v >> k) & 1 == 1 {
        self.data[i] |= m;
      } else {
        self.data[i] &= !m;
      }
    }
  }
  /// `n <= 64` bits of plane `k`, row `y`, from cell `x0` (bit 0 = cell x0).
  #[inline]
  pub fn row_bits(&self, k: usize, y: usize, x0: usize, n: usize) -> u64 {
    let (j, o) = (x0 / 64, x0 % 64);
    let lo = self.data[self.idx(k, y, j)] >> o;
    let v = if o != 0 && o + n > 64 && j + 1 < self.ww { lo | self.data[self.idx(k, y, j + 1)] << (64 - o) } else { lo };
    if n == 64 {
      v
    } else {
      v & ((1u64 << n) - 1)
    }
  }
  /// Overwrite `n <= 64` bits of plane `k`, row `y`, from cell `x0`.
  #[inline]
  pub fn put_row_bits(&mut self, k: usize, y: usize, x0: usize, n: usize, v: u64) {
    let (j, o) = (x0 / 64, x0 % 64);
    let m = if n == 64 { !0u64 } else { (1u64 << n) - 1 };
    let v = v & m;
    let i = self.idx(k, y, j);
    self.data[i] = (self.data[i] & !(m << o)) | (v << o);
    if o != 0 && o + n > 64 {
      let i2 = self.idx(k, y, j + 1);
      let m2 = m >> (64 - o);
      self.data[i2] = (self.data[i2] & !m2) | (v >> (64 - o));
    }
  }
  /// Copy a base tile (bit-planes in `geom`'s layout) to `(x0, y0)`.
  pub fn blit_tile(&mut self, geom: &TileGeom, words: &[u32], x0: usize, y0: usize) {
    for k in 0..self.planes.min(geom.planes as usize) {
      for y in 0..geom.side {
        self.put_row_bits(k, y0 + y, x0, geom.side, geom.row(words, k, y));
      }
    }
  }
  /// Read the base tile at `(x0, y0)` into `out`.
  pub fn extract_tile(&self, geom: &TileGeom, x0: usize, y0: usize, out: &mut [u32]) {
    out.fill(0);
    for k in 0..geom.planes as usize {
      for y in 0..geom.side {
        geom.set_row(out, k, y, self.row_bits(k, y0 + y, x0, geom.side));
      }
    }
  }
  pub fn from_cells(planes: usize, w: usize, h: usize, cells: &[u8]) -> PlaneGrid {
    let mut g = PlaneGrid::new(planes, w, h);
    for y in 0..h {
      for x in 0..w {
        let c = cells[y * w + x];
        if c != 0 {
          g.set(x, y, c);
        }
      }
    }
    g
  }
  pub fn to_cells(&self, w: usize, h: usize) -> Vec<u8> {
    let mut v = vec![0u8; w * h];
    for y in 0..h {
      for x in 0..w {
        v[y * w + x] = self.get(x, y);
      }
    }
    v
  }
  pub fn is_zero(&self) -> bool {
    self.data.iter().all(|&w| w == 0)
  }
}

/// How one generation is computed.
#[derive(Clone)]
pub(super) enum Kernel {
  /// outer-totalistic, two states: count the neighbours with an adder tree, decode B and S
  Life { birth: u16, survive: u16, nbhd: Neighbourhood },
  /// a compiled circuit of a 32-state rule
  C5(C5),
  /// the compiled network of an embedded rule table or tree
  Compiled(&'static Compiled),
  /// any other gate network: interpreted, on registers where the CPU has AVX2
  Network(Arc<Network>, ProgRef),
  /// cell by cell through the rule's table or tree
  Cells(Rule),
}

impl Kernel {
  pub(super) fn of(rule: &Rule) -> Kernel {
    // a Life-like rule's embedded network where it outran the adder tree
    if let Some(c) = compiled_life(rule) {
      return Kernel::Compiled(c);
    }
    if let Some((b, s)) = rule.life_like_masks() {
      if rule.neighbourhood() != Neighbourhood::OneDimensional {
        return Kernel::Life { birth: b, survive: s, nbhd: rule.neighbourhood() };
      }
    }
    match rule.network() {
      Some(n) => match (C5::of(n.kind()), n.kind()) {
        (Some(c), _) => Kernel::C5(c),
        (None, NetworkKind::Embedded(i)) => {
          let c = &simd::tables::TABLES[i as usize];
          debug_assert_eq!((c.planes, c.gates <= n.gates().len()), (rule.planes() as usize, true), "{}", c.name);
          Kernel::Compiled(c)
        }
        _ => {
          #[cfg(target_arch = "x86_64")]
          let prog = if n.outputs().len() == rule.planes() as usize { super::win::Prog::new(n).map(Arc::new) } else { None };
          #[cfg(not(target_arch = "x86_64"))]
          let prog = ();
          Kernel::Network(Arc::new(n.clone()), prog)
        }
      },
      None => Kernel::Cells(rule.clone()),
    }
  }
}

/// The compiled network of a Life-like rule, where the CPU runs it rather than the adder tree.
pub(super) fn compiled_life(rule: &Rule) -> Option<&'static Compiled> {
  let n = rule.network()?;
  match (n.kind(), rule.cpu_use(), rule.life_like_masks()) {
    (NetworkKind::Embedded(i), crate::rule::Use::Network, Some(_)) => Some(&simd::tables::TABLES[i as usize]),
    _ => None,
  }
}

/// The brute-force engine of a rule on the CPU.
#[derive(Clone)]
pub struct Leaf {
  even: Kernel,
  odd: Option<Kernel>,
  planes: usize,
  nbhd: Neighbourhood,
  /// 256 cells at a time with AVX2 where the CPU has it
  simd: bool,
}

/// The neighbour counts of a Life-like rule on any word type.
#[inline(always)]
fn count_g<W: Lanes>(xs: &[W]) -> [W; 4] {
  let mut x = [W::ZERO; 8];
  x[..xs.len()].copy_from_slice(xs);
  let [a, b, c, d, e, f, g, h] = x;
  let t1 = a ^ b;
  let s1 = t1 ^ c;
  let c1 = (a & b) | (t1 & c);
  let t2 = d ^ e;
  let s2 = t2 ^ f;
  let c2 = (d & e) | (t2 & f);
  let s3 = g ^ h;
  let c3 = g & h;
  let t4 = s1 ^ s2;
  let b0 = t4 ^ s3;
  let c4 = (s1 & s2) | (t4 & s3);
  let t5 = c1 ^ c2;
  let s5 = t5 ^ c3;
  let c5 = (c1 & c2) | (t5 & c3);
  let b1 = s5 ^ c4;
  let c6 = s5 & c4;
  let b2 = c5 ^ c6;
  let b3 = c5 & c6;
  [b0, b1, b2, b3]
}

#[inline(always)]
fn in_set_g<W: Lanes>(cnt: &[W; 4], mask: u16) -> W {
  let mut acc = W::ZERO;
  let mut m = mask;
  while m != 0 {
    let k = m.trailing_zeros();
    m &= m - 1;
    let lit = |bit: u32, v: W| if k >> bit & 1 == 1 { v } else { !v };
    acc = acc | (lit(0, cnt[0]) & lit(1, cnt[1]) & lit(2, cnt[2]) & lit(3, cnt[3]));
  }
  acc
}

#[inline(always)]
pub(super) fn life_g<W: Lanes>(w: &[W; 9], birth: u16, survive: u16, nbhd: Neighbourhood) -> W {
  let cnt = match nbhd {
    Neighbourhood::Moore => count_g(&[w[IN], w[IS], w[IE], w[IW], w[INE], w[INW], w[ISE], w[ISW]]),
    Neighbourhood::Hexagonal => count_g(&[w[IN], w[IE], w[ISE], w[IS], w[IW], w[INW]]),
    _ => count_g(&[w[IN], w[IE], w[IS], w[IW]]),
  };
  let c = w[IC];
  (c & in_set_g(&cnt, survive)) | (!c & in_set_g(&cnt, birth))
}

// ---- 256 cells at a time (AVX2) ---------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod dense {
  use std::arch::x86_64::*;

  use super::super::simd::{Lanes, Y};
  use super::{c5_step, life_g, Kernel, IC, IE, IN, INE, INW, IS, ISE, ISW, IW};

  /// Four words of a row from word `j`, with the words before and after them (zero outside the
  /// row): `(west, here, east)`.
  #[inline(always)]
  unsafe fn load3(row: *const u64, j: usize, ww: usize) -> (__m256i, __m256i, __m256i) {
    let c = _mm256_loadu_si256(row.add(j) as *const __m256i);
    let z = _mm256_setzero_si256();
    let l = if j > 0 { _mm256_loadu_si256(row.add(j - 1) as *const __m256i) } else { _mm256_blend_epi32(_mm256_permute4x64_epi64(c, 0b10_01_00_00), z, 0x03) };
    let r = if j + 4 < ww { _mm256_loadu_si256(row.add(j + 1) as *const __m256i) } else { _mm256_blend_epi32(_mm256_permute4x64_epi64(c, 0b11_11_10_01), z, 0xC0) };
    (l, c, r)
  }
  /// East neighbours: cell `x` takes cell `x + 1`, the next word's first cell at the top.
  #[inline]
  #[target_feature(enable = "avx2")]
  fn east(c: __m256i, r: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_srli_epi64(c, 1), _mm256_slli_epi64(r, 63))
  }
  #[inline]
  #[target_feature(enable = "avx2")]
  fn west(c: __m256i, l: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_slli_epi64(c, 1), _mm256_srli_epi64(l, 63))
  }

  /// One generation of rows `y0..y1` of the grid at `base` (`shape`: rows, words per row, planes;
  /// at least four words wide) into `out` (same shape).
  /// `zero` is a row of zeros; `slots` is scratch for an interpreted netlist.
  #[target_feature(enable = "avx2")]
  #[allow(clippy::too_many_arguments)]
  pub(super) unsafe fn rows(kernel: &Kernel, base: *const u64, out: *mut u64, shape: (usize, usize, usize), y0: usize, y1: usize, zero: &[u64], slots: &mut [Y]) {
    let (h, ww, planes) = shape;
    debug_assert!(ww >= 4 && zero.len() >= ww && planes <= 8);
    let zp = zero.as_ptr();
    // the word groups of a row: steps of four, the last one flush with the end
    let last = ww - 4;
    for y in y0..y1 {
      let mut mid = [zp; 8];
      let mut up = [zp; 8];
      let mut down = [zp; 8];
      for k in 0..planes {
        mid[k] = base.add((k * h + y) * ww);
        if y > 0 {
          up[k] = base.add((k * h + y - 1) * ww);
        }
        if y + 1 < h {
          down[k] = base.add((k * h + y + 1) * ww);
        }
      }
      let mut j = 0;
      loop {
        match kernel {
          Kernel::Life { birth, survive, nbhd } => {
            let (ml, m, mr) = load3(mid[0], j, ww);
            let (ul, u, ur) = load3(up[0], j, ww);
            let (dl, d, dr) = load3(down[0], j, ww);
            let any = _mm256_or_si256(_mm256_or_si256(_mm256_or_si256(m, u), d), _mm256_or_si256(_mm256_or_si256(ml, mr), _mm256_or_si256(_mm256_or_si256(ul, ur), _mm256_or_si256(dl, dr))));
            let o = if _mm256_testz_si256(any, any) != 0 {
              any
            } else {
              let mut w = [Y::ZERO; 9];
              w[IC] = Y(m);
              w[IN] = Y(u);
              w[IS] = Y(d);
              w[IE] = Y(east(m, mr));
              w[IW] = Y(west(m, ml));
              w[INE] = Y(east(u, ur));
              w[INW] = Y(west(u, ul));
              w[ISE] = Y(east(d, dr));
              w[ISW] = Y(west(d, dl));
              life_g(&w, *birth, *survive, *nbhd).0
            };
            _mm256_storeu_si256(out.add(y * ww + j) as *mut __m256i, o);
          }
          Kernel::C5(c5) => {
            let (mut c, mut n, mut e, mut s, mut w) = ([Y::ZERO; 5], [Y::ZERO; 5], [Y::ZERO; 5], [Y::ZERO; 5], [Y::ZERO; 5]);
            let mut any = _mm256_setzero_si256();
            for k in 0..5 {
              let (ml, m, mr) = load3(mid[k], j, ww);
              let u = _mm256_loadu_si256(up[k].add(j) as *const __m256i);
              let d = _mm256_loadu_si256(down[k].add(j) as *const __m256i);
              let (ee, wv) = (east(m, mr), west(m, ml));
              c[k] = Y(m);
              n[k] = Y(u);
              s[k] = Y(d);
              e[k] = Y(ee);
              w[k] = Y(wv);
              any = _mm256_or_si256(any, _mm256_or_si256(_mm256_or_si256(m, u), _mm256_or_si256(d, _mm256_or_si256(ee, wv))));
            }
            // an empty neighbourhood stays empty (no B0): skip the circuit
            let o = if _mm256_testz_si256(any, any) != 0 { [Y::ZERO; 5] } else { c5_step(*c5, c, n, e, s, w) };
            for k in 0..5 {
              _mm256_storeu_si256(out.add((k * h + y) * ww + j) as *mut __m256i, o[k].0);
            }
          }
          Kernel::Network(_, Some(_)) | Kernel::Compiled(_) => {
            let mut nb = [[_mm256_setzero_si256(); 9]; 8];
            let mut any = _mm256_setzero_si256();
            for k in 0..planes {
              let (ml, m, mr) = load3(mid[k], j, ww);
              let (ul, u, ur) = load3(up[k], j, ww);
              let (dl, d, dr) = load3(down[k], j, ww);
              let a = &mut nb[k];
              a[IC] = m;
              a[IN] = u;
              a[IS] = d;
              a[IE] = east(m, mr);
              a[IW] = west(m, ml);
              a[INE] = east(u, ur);
              a[INW] = west(u, ul);
              a[ISE] = east(d, dr);
              a[ISW] = west(d, dl);
              for v in a.iter() {
                any = _mm256_or_si256(any, *v);
              }
            }
            if _mm256_testz_si256(any, any) != 0 {
              for k in 0..planes {
                _mm256_storeu_si256(out.add((k * h + y) * ww + j) as *mut __m256i, any);
              }
            } else if let Kernel::Compiled(c) = kernel {
              let mut o = [_mm256_setzero_si256(); 8];
              // SAFETY: the function runs where AVX2 does
              c.eval_avx2(&nb, &mut o[..planes]);
              for (k, ok) in o.iter().enumerate().take(planes) {
                _mm256_storeu_si256(out.add((k * h + y) * ww + j) as *mut __m256i, *ok);
              }
            } else if let Kernel::Network(_, Some(prog)) = kernel {
              prog.eval(&nb, slots);
              for k in 0..planes {
                _mm256_storeu_si256(out.add((k * h + y) * ww + j) as *mut __m256i, prog.output(slots, k).0);
              }
            }
          }
          _ => unreachable!("a kernel without registers"),
        }
        if j == last {
          break;
        }
        j = (j + 4).min(last);
      }
    }
  }
}

/// Words of plane `k` at the nine positions around word `j` of row `y` (order of [`Pos::ALL`]).
#[inline(always)]
fn around(g: &PlaneGrid, k: usize, y: usize, j: usize) -> [u64; 9] {
  let ww = g.ww;
  let row = |yy: isize| -> (u64, u64, u64) {
    if yy < 0 || yy as usize >= g.h {
      return (0, 0, 0);
    }
    let b = (k * g.h + yy as usize) * ww;
    let c = g.data[b + j];
    let l = if j > 0 { g.data[b + j - 1] } else { 0 };
    let r = if j + 1 < ww { g.data[b + j + 1] } else { 0 };
    (l, c, r)
  };
  let (ul, u, ur) = row(y as isize - 1);
  let (ml, m, mr) = row(y as isize);
  let (dl, d, dr) = row(y as isize + 1);
  // east neighbour of cell i is cell i + 1: shift towards bit 0, pull the next word's bit 0 in on top
  let east = |c: u64, r: u64| (c >> 1) | (r << 63);
  let west = |c: u64, l: u64| (c << 1) | (l >> 63);
  [m, u, east(u, ur), east(m, mr), east(d, dr), d, west(d, dl), west(m, ml), west(u, ul)]
}

pub(super) const IC: usize = 0;
pub(super) const IN: usize = 1;
pub(super) const INE: usize = 2;
pub(super) const IE: usize = 3;
pub(super) const ISE: usize = 4;
pub(super) const IS: usize = 5;
pub(super) const ISW: usize = 6;
pub(super) const IW: usize = 7;
pub(super) const INW: usize = 8;

pub(crate) fn pos_index(p: Pos) -> usize {
  match p {
    Pos::C => IC,
    Pos::N => IN,
    Pos::NE => INE,
    Pos::E => IE,
    Pos::SE => ISE,
    Pos::S => IS,
    Pos::SW => ISW,
    Pos::W => IW,
    Pos::NW => INW,
  }
}

/// Count `xs` one-bit inputs per lane into four bits (at most 8 inputs).
#[inline(always)]
fn count(xs: &[u64]) -> [u64; 4] {
  let mut x = [0u64; 8];
  x[..xs.len()].copy_from_slice(xs);
  let [a, b, c, d, e, f, g, h] = x;
  // carry-save adder tree, as gpu-life's
  let t1 = a ^ b;
  let s1 = t1 ^ c;
  let c1 = (a & b) | (t1 & c);
  let t2 = d ^ e;
  let s2 = t2 ^ f;
  let c2 = (d & e) | (t2 & f);
  let s3 = g ^ h;
  let c3 = g & h;
  let t4 = s1 ^ s2;
  let b0 = t4 ^ s3;
  let c4 = (s1 & s2) | (t4 & s3);
  let t5 = c1 ^ c2;
  let s5 = t5 ^ c3;
  let c5 = (c1 & c2) | (t5 & c3);
  let b1 = s5 ^ c4;
  let c6 = s5 & c4;
  let b2 = c5 ^ c6;
  let b3 = c5 & c6;
  [b0, b1, b2, b3]
}

#[inline(always)]
fn in_set(cnt: &[u64; 4], mask: u16) -> u64 {
  let mut acc = 0u64;
  let mut m = mask;
  while m != 0 {
    let k = m.trailing_zeros();
    m &= m - 1;
    let lit = |bit: u32, v: u64| if k >> bit & 1 == 1 { v } else { !v };
    acc |= lit(0, cnt[0]) & lit(1, cnt[1]) & lit(2, cnt[2]) & lit(3, cnt[3]);
  }
  acc
}

/// Threads a dense step may use: the machine's, or `GHL_THREADS`.
pub fn threads() -> usize {
  static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
  *N.get_or_init(|| {
    std::env::var("GHL_THREADS").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n >= 1).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
  })
}

/// Threads that meet between generations, spinning: a generation of a band takes well under a
/// millisecond.
#[cfg(target_arch = "x86_64")]
struct SpinBarrier {
  n: usize,
  arrived: std::sync::atomic::AtomicUsize,
  round: std::sync::atomic::AtomicUsize,
}
#[cfg(target_arch = "x86_64")]
impl SpinBarrier {
  fn new(n: usize) -> SpinBarrier {
    SpinBarrier { n, arrived: Default::default(), round: Default::default() }
  }
  fn wait(&self) {
    use std::sync::atomic::Ordering::SeqCst;
    let round = self.round.load(SeqCst);
    if self.arrived.fetch_add(1, SeqCst) + 1 == self.n {
      self.arrived.store(0, SeqCst);
      self.round.fetch_add(1, SeqCst);
    } else {
      let mut wait = super::Backoff::new();
      while self.round.load(SeqCst) == round {
        wait.snooze();
      }
    }
  }
}

/// A pointer the bands of a dense step share: each writes its own rows.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct SendPtr(*mut u64);
#[cfg(target_arch = "x86_64")]
unsafe impl Send for SendPtr {}
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for SendPtr {}
#[cfg(target_arch = "x86_64")]
impl SendPtr {
  fn get(self) -> *mut u64 {
    self.0
  }
}

impl Leaf {
  pub fn new(rule: &Rule) -> Leaf {
    Leaf {
      even: Kernel::of(rule),
      odd: if rule.alternates() { Some(Kernel::of(rule.for_generation(1))) } else { None },
      planes: rule.planes() as usize,
      nbhd: rule.neighbourhood(),
      simd: simd::has_avx2(),
    }
  }
  /// Use (or not) the AVX2 path where the CPU has it.
  pub fn with_simd(mut self, on: bool) -> Leaf {
    self.simd = on && simd::has_avx2();
    self
  }
  pub fn simd(&self) -> bool {
    self.simd
  }
  pub fn planes(&self) -> usize {
    self.planes
  }

  /// Step `g` by `gens` generations, the first one starting at generation `start` (which picks the
  /// rule of an alternating B0 rule). `tmp` is scratch of the same shape.
  pub fn step(&self, g: &mut PlaneGrid, tmp: &mut PlaneGrid, gens: usize, start: u64) {
    if tmp.data.len() != g.data.len() || tmp.ww != g.ww || tmp.h != g.h {
      *tmp = PlaneGrid::new(g.planes, g.width(), g.h);
    }
    #[cfg(target_arch = "x86_64")]
    if gens > 0 && self.on_registers(&self.even, g) && self.odd.as_ref().is_none_or(|o| self.on_registers(o, g)) {
      self.step_registers(g, tmp, gens, start);
      return;
    }
    for i in 0..gens {
      let kernel = match (&self.odd, (start + i as u64) % 2) {
        (Some(o), 1) => o,
        _ => &self.even,
      };
      self.step_once(kernel, g, tmp);
      std::mem::swap(g, tmp);
    }
  }

  /// Whether a generation of this kernel runs on registers.
  fn on_registers(&self, kernel: &Kernel, g: &PlaneGrid) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
      self.simd && g.ww >= 4 && g.planes <= 8 && matches!(kernel, Kernel::Life { .. } | Kernel::C5(_) | Kernel::Compiled(_) | Kernel::Network(_, Some(_)))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
      let _ = (kernel, g);
      false
    }
  }

  /// `gens` generations on registers, the rows split among threads on large grids: every thread
  /// steps its band of rows, and all wait for one another between generations.
  #[cfg(target_arch = "x86_64")]
  fn step_registers(&self, g: &mut PlaneGrid, tmp: &mut PlaneGrid, gens: usize, start: u64) {
    let shape = (g.h, g.ww, g.planes);
    let zero = vec![0u64; g.ww];
    let slots_of = |k: &Kernel| if let Kernel::Network(_, Some(p)) = k { p.slots() } else { 0 };
    let n_slots = slots_of(&self.even).max(self.odd.as_ref().map_or(0, slots_of));
    let threads = if g.h * g.ww >= 1 << 13 { threads().min(g.h / 8).max(1) } else { 1 };
    let band = g.h.div_ceil(threads);
    let bufs = [SendPtr(g.data.as_mut_ptr()), SendPtr(tmp.data.as_mut_ptr())];
    let barrier = SpinBarrier::new(threads);
    let work = |t: usize| {
      let mut slots = super::win::Prog::scratch(n_slots);
      let (y0, y1) = (t * band, ((t + 1) * band).min(shape.0));
      for i in 0..gens {
        let kernel = match (&self.odd, (start + i as u64) % 2) {
          (Some(o), 1) => o,
          _ => &self.even,
        };
        // SAFETY: `simd` is set only when the CPU reports AVX2. Both buffers have `shape`; within
        // a generation every thread reads the source and writes its own rows of the destination,
        // and the barrier separates the generations
        unsafe { dense::rows(kernel, bufs[i % 2].get(), bufs[(i + 1) % 2].get(), shape, y0, y1, &zero, &mut slots) };
        if threads > 1 {
          barrier.wait();
        }
      }
    };
    if threads == 1 {
      work(0);
    } else {
      std::thread::scope(|sc| {
        for t in 1..threads {
          let work = &work;
          sc.spawn(move || work(t));
        }
        work(0);
      });
    }
    if gens % 2 == 1 {
      std::mem::swap(g, tmp);
    }
  }

  fn step_once(&self, kernel: &Kernel, g: &PlaneGrid, out: &mut PlaneGrid) {
    let (h, ww, p) = (g.h, g.ww, g.planes);
    match kernel {
      Kernel::Life { birth, survive, nbhd } => {
        for y in 0..h {
          for j in 0..ww {
            let w = around(g, 0, y, j);
            let cnt = match nbhd {
              Neighbourhood::Moore => count(&[w[IN], w[IS], w[IE], w[IW], w[INE], w[INW], w[ISE], w[ISW]]),
              Neighbourhood::Hexagonal => count(&[w[IN], w[IE], w[ISE], w[IS], w[IW], w[INW]]),
              _ => count(&[w[IN], w[IE], w[IS], w[IW]]),
            };
            let c = w[IC];
            let o = (c & in_set(&cnt, *survive)) | (!c & in_set(&cnt, *birth));
            out.data[y * ww + j] = o;
          }
        }
      }
      Kernel::C5(c5) => {
        for y in 0..h {
          for j in 0..ww {
            let (mut c, mut n, mut e, mut s, mut w) = ([0u64; 5], [0u64; 5], [0u64; 5], [0u64; 5], [0u64; 5]);
            let mut any = 0u64;
            for k in 0..5 {
              let a = around(g, k, y, j);
              c[k] = a[IC];
              n[k] = a[IN];
              e[k] = a[IE];
              s[k] = a[IS];
              w[k] = a[IW];
              any |= a[IC] | a[IN] | a[IE] | a[IS] | a[IW];
            }
            // an empty neighbourhood stays empty (no B0): skip the circuit
            let o = if any == 0 { [0u64; 5] } else { c5_step(*c5, c, n, e, s, w) };
            for k in 0..5 {
              out.data[(k * h + y) * ww + j] = o[k];
            }
          }
        }
      }
      Kernel::Compiled(c) => {
        let mut nb = [[0u64; 9]; 8];
        let mut o = [0u64; 8];
        for y in 0..h {
          for j in 0..ww {
            let mut any = 0u64;
            for (k, wk) in nb.iter_mut().enumerate().take(p) {
              *wk = around(g, k, y, j);
              any |= wk.iter().fold(0, |a, &x| a | x);
            }
            // an empty neighbourhood stays empty (no rule of the engines has B0)
            if any == 0 {
              o = [0; 8];
            } else {
              (c.u64)(&nb, &mut o);
            }
            for (k, &ok) in o.iter().enumerate().take(p) {
              out.data[(k * h + y) * ww + j] = ok;
            }
          }
        }
      }
      Kernel::Network(net, _) => {
        let mut scratch = Vec::new();
        let mut o = vec![0u64; p];
        let mut words = vec![[0u64; 9]; p];
        for y in 0..h {
          for j in 0..ww {
            let mut any = 0u64;
            for (k, wk) in words.iter_mut().enumerate() {
              *wk = around(g, k, y, j);
              any |= wk.iter().fold(0, |a, &x| a | x);
            }
            if any == 0 {
              // an empty neighbourhood stays empty (no rule of the engines has B0)
              for k in 0..p {
                out.data[(k * h + y) * ww + j] = 0;
              }
              continue;
            }
            net.eval64(&|pos, bit| words[bit as usize][pos_index(pos)], &mut scratch, &mut o);
            for k in 0..p {
              out.data[(k * h + y) * ww + j] = o[k];
            }
          }
        }
      }
      Kernel::Cells(rule) => {
        let fields: Vec<usize> = self.nbhd.fields().iter().map(|&q| pos_index(q)).collect();
        let mut cells = vec![0u8; fields.len()];
        let mut words = vec![[0u64; 9]; p];
        for y in 0..h {
          for j in 0..ww {
            let mut any = 0u64;
            for (k, wk) in words.iter_mut().enumerate() {
              *wk = around(g, k, y, j);
              any |= wk.iter().fold(0, |a, &x| a | x);
            }
            let mut o = vec![0u64; p];
            for lane in 0..64 {
              if any == 0 {
                break;
              }
              for (fi, &pi) in fields.iter().enumerate() {
                let mut st = 0u8;
                for (k, wk) in words.iter().enumerate() {
                  st |= (((wk[pi] >> lane) & 1) as u8) << k;
                }
                cells[fi] = st;
              }
              let r = rule.next(&cells);
              for (k, ok) in o.iter_mut().enumerate() {
                *ok |= (((r >> k) & 1) as u64) << lane;
              }
            }
            for k in 0..p {
              out.data[(k * h + y) * ww + j] = o[k];
            }
          }
        }
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::io::Grid;

  /// Per-cell stepping through the table, zero boundary: the oracle of every engine.
  pub fn reference_step(rule: &Rule, g: &Grid, gen: u64) -> Grid {
    let r = rule.for_generation(gen);
    let nb = r.neighbourhood();
    let mut out = Grid::new(g.w, g.h);
    let mut cells = vec![0u8; nb.cells()];
    for y in 0..g.h {
      for x in 0..g.w {
        for (i, p) in nb.fields().iter().enumerate() {
          let (dx, dy) = p.offset();
          let (xx, yy) = (x as isize + dx as isize, y as isize + dy as isize);
          cells[i] = if xx < 0 || yy < 0 || xx >= g.w as isize || yy >= g.h as isize { 0 } else { g.get(xx as usize, yy as usize) };
        }
        out.set(x, y, r.next(&cells));
      }
    }
    out
  }

  fn random_grid(w: usize, h: usize, states: u32, seed: u64) -> Grid {
    let mut g = Grid::new(w, h);
    let mut s = seed;
    for c in g.cells.iter_mut() {
      s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      *c = ((s >> 33) % states as u64) as u8;
    }
    g
  }

  #[test]
  fn kernels_equal_the_tables() {
    let rules = [Rule::named("B3/S23").unwrap(), Rule::named("B2/S34H").unwrap(), Rule::named("B13/S0V").unwrap(), Rule::named("Hutton32b").unwrap(), Rule::named("Hutton32").unwrap()];
    for rule in rules {
      let g = random_grid(150, 37, rule.states(), 7);
      let leaf = Leaf::new(&rule);
      let mut pg = PlaneGrid::from_cells(rule.planes() as usize, g.w, g.h, &g.cells);
      let mut tmp = pg.clone();
      leaf.step(&mut pg, &mut tmp, 3, 0);
      // the plane grid is a whole number of words wide: compare on the grid padded to its width
      let mut padded = g.padded(0, 0, pg.width(), g.h);
      for gen in 0..3 {
        padded = reference_step(&rule, &padded, gen);
      }
      let got = Grid { w: pg.width(), h: pg.h, cells: pg.to_cells(pg.width(), pg.h) };
      assert_eq!(got, padded, "rule {}", rule.name());
    }
  }

  #[test]
  fn simd_equals_scalar() {
    for name in ["B3/S23", "B2/S34H", "B13/S0V", "B03/S23", "Hutton32b", "Hutton32"] {
      let rule = Rule::named(name).unwrap();
      let g = random_grid(600, 41, rule.states(), 11);
      let mut a = PlaneGrid::from_cells(rule.planes() as usize, g.w, g.h, &g.cells);
      let mut b = a.clone();
      let mut t = a.clone();
      Leaf::new(&rule).with_simd(true).step(&mut a, &mut t, 5, 1);
      Leaf::new(&rule).with_simd(false).step(&mut b, &mut t, 5, 1);
      assert_eq!(a, b, "{name}");
      let mut padded = g.padded(0, 0, a.width(), g.h);
      for gen in 1..6 {
        padded = reference_step(&rule, &padded, gen);
      }
      assert_eq!(a.to_cells(a.width(), a.h), padded.cells, "{name} against per-cell stepping");
    }
  }

  /// The compiled networks of embedded rule tables on registers and on `u64` words, against
  /// stepping cell by cell.
  #[test]
  fn compiled_networks_equal_per_cell_stepping() {
    for rule in crate::rule::embedded_samples() {
      let g = random_grid(600, 41, rule.states(), 13);
      let mut a = PlaneGrid::from_cells(rule.planes() as usize, g.w, g.h, &g.cells);
      let mut b = a.clone();
      let mut t = a.clone();
      Leaf::new(&rule).with_simd(true).step(&mut a, &mut t, 5, 0);
      Leaf::new(&rule).with_simd(false).step(&mut b, &mut t, 5, 0);
      assert_eq!(a, b, "{}", rule.name());
      let mut padded = g.padded(0, 0, a.width(), g.h);
      for gen in 0..5 {
        padded = reference_step(&rule, &padded, gen);
      }
      assert_eq!(a.to_cells(a.width(), a.h), padded.cells, "{} against per-cell stepping", rule.name());
    }
  }

  #[test]
  fn alternating_b0() {
    let rule = Rule::named("B03/S23").unwrap();
    let leaf = Leaf::new(&rule);
    let g = random_grid(64, 20, 2, 3);
    let mut pg = PlaneGrid::from_cells(1, g.w, g.h, &g.cells);
    let mut tmp = pg.clone();
    leaf.step(&mut pg, &mut tmp, 4, 0);
    let mut want = g;
    for gen in 0..4 {
      want = reference_step(&rule, &want, gen);
    }
    assert_eq!(pg.to_cells(64, 20), want.cells);
  }

  #[test]
  fn tiles_in_and_out() {
    let geom = TileGeom::new(3, 5);
    let cells: Vec<u8> = (0..64).map(|i| (i * 5 % 32) as u8).collect();
    let w = geom.pack(&cells);
    let mut g = PlaneGrid::new(5, 200, 30);
    g.blit_tile(&geom, &w, 60, 7);
    let mut back = vec![0u32; geom.words()];
    g.extract_tile(&geom, 60, 7, &mut back);
    assert_eq!(back, w);
    assert_eq!(g.get(60 + 3, 7 + 2), cells[2 * 8 + 3]);
  }
}
