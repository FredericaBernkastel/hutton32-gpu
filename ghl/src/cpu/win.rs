//! A floor window stepped in registers (AVX2): the four base tiles of a missed window of level
//! `a + 1` are laid out with one row per lane (16 rows of 16 cells in one register, 32 rows of 32 in
//! four, 64 rows of 64 in sixteen), stepped by the rule's circuit with shifts for the neighbours,
//! and the centre tile is read back. Cells outside the window are 0: what that changes travels one
//! cell per generation and cannot reach the centre in a quarter of the side.
//!
//! This replaces the atlas of [`super::hl::Engine::brute_windows`] for one window at a time: no
//! grid to clear, blit into and extract from, and the circuit runs on whole registers.

use std::arch::x86_64::*;

use super::leaf::{c5_step, life_g, pos_index, C5, IC, IE, IN, INE, INW, IS, ISE, ISW, IW};
use super::simd::{has_avx2, Compiled, Lanes, Y};
use crate::{
  rule::{GateOp, Neighbourhood, Network, Rule, Signal},
  tile::TileGeom,
};

#[derive(Clone, Copy, Debug)]
enum POp {
  And,
  Or,
  Xor,
  Not,
  /// `!a & b`
  AndNot,
}

/// A netlist as a straight-line program on slots: slot 0 is zero, slot 1 all ones, then the inputs,
/// then one slot per gate.
#[derive(Clone, Debug)]
pub struct Prog {
  /// `(plane, position)` of each input
  inputs: Vec<(u8, u8)>,
  ops: Vec<(POp, u16, u16, u16)>,
  outs: Vec<u16>,
  slots: usize,
}

impl Prog {
  /// The program of `net`, or `None` when it has too many gates for 16-bit slots.
  pub fn new(net: &Network) -> Option<Prog> {
    let n_in = net.inputs().len();
    let gates = net.gates();
    if 2 + n_in + gates.len() > u16::MAX as usize {
      return None;
    }
    let slot = |s: Signal| -> u16 {
      match s {
        Signal::Zero => 0,
        Signal::One => 1,
        Signal::Input(i) => 2 + i,
        Signal::Gate(g) => (2 + n_in + g as usize) as u16,
      }
    };
    // gates that feed something
    let mut used = vec![false; gates.len()];
    let mark = |s: Signal, used: &mut Vec<bool>| {
      if let Signal::Gate(g) = s {
        used[g as usize] = true;
      }
    };
    for &o in net.outputs() {
      mark(o, &mut used);
    }
    // `!a & b` becomes one instruction; the inverter stays only if something else reads it
    let fused = |g: &crate::rule::Gate| -> Option<(Signal, Signal)> {
      if g.op != GateOp::And {
        return None;
      }
      let inv = |s: Signal| match s {
        Signal::Gate(i) if gates[i as usize].op == GateOp::Not => Some(gates[i as usize].a),
        _ => None,
      };
      if let Some(x) = inv(g.a) {
        return Some((x, g.b));
      }
      inv(g.b).map(|x| (x, g.a))
    };
    for i in (0..gates.len()).rev() {
      if !used[i] {
        continue;
      }
      let g = &gates[i];
      match fused(g) {
        Some((x, y)) => {
          mark(x, &mut used);
          mark(y, &mut used);
        }
        None => {
          mark(g.a, &mut used);
          if g.op != GateOp::Not {
            mark(g.b, &mut used);
          }
        }
      }
    }
    let mut ops = Vec::new();
    for (i, g) in gates.iter().enumerate() {
      if !used[i] {
        continue;
      }
      let dst = (2 + n_in + i) as u16;
      match fused(g) {
        Some((x, y)) => ops.push((POp::AndNot, slot(x), slot(y), dst)),
        None => {
          let op = match g.op {
            GateOp::And => POp::And,
            GateOp::Or => POp::Or,
            GateOp::Xor => POp::Xor,
            GateOp::Not => POp::Not,
          };
          ops.push((op, slot(g.a), if g.op == GateOp::Not { 0 } else { slot(g.b) }, dst));
        }
      }
    }
    let slots = 2 + n_in + gates.len();
    // what `run` stands on to read and write the scratch without a check per instruction
    assert!(ops.iter().all(|&(_, a, b, d)| (a as usize) < slots && (b as usize) < slots && (d as usize) < slots));
    Some(Prog { inputs: net.inputs().iter().map(|&(p, b)| (b as u8, pos_index(p) as u8)).collect(), ops, outs: net.outputs().iter().map(|&s| slot(s)).collect(), slots })
  }

  /// Slots an evaluation needs.
  pub fn slots(&self) -> usize {
    self.slots
  }
  /// Scratch for evaluations of a program of `slots` slots.
  pub fn scratch(slots: usize) -> Vec<Y> {
    let mut v = vec![Y::ZERO; slots.max(2)];
    v[1] = Y::ONES;
    v
  }
  /// Evaluate on the neighbour words `nb[plane][position]`; read the result with [`Prog::output`].
  /// `slots` come from [`Prog::scratch`] with this program's size (a shorter scratch is a panic).
  #[inline]
  #[target_feature(enable = "avx2")]
  pub fn eval(&self, nb: &[[__m256i; 9]; 8], slots: &mut [Y]) {
    for (slot, &(k, pos)) in slots[2..].iter_mut().zip(&self.inputs) {
      *slot = Y(nb[k as usize][pos as usize]);
    }
    self.run(slots);
  }
  /// Bit-plane `k` of the last evaluation on `slots`.
  #[inline(always)]
  pub fn output(&self, slots: &[Y], k: usize) -> Y {
    slots[self.outs[k] as usize]
  }
  /// Instructions executed per evaluation.
  pub fn len(&self) -> usize {
    self.ops.len()
  }
  pub fn is_empty(&self) -> bool {
    self.ops.is_empty()
  }

  /// Run the instructions on `slots` (the inputs already in place).
  #[inline]
  #[target_feature(enable = "avx2")]
  fn run(&self, slots: &mut [Y]) {
    assert!(slots.len() >= self.slots);
    for &(op, a, b, d) in &self.ops {
      // SAFETY: every slot an instruction names is below `self.slots` (`Prog::new` checks it), and
      // the scratch is at least that long (the check above)
      unsafe {
        let (x, y) = (*slots.get_unchecked(a as usize), *slots.get_unchecked(b as usize));
        *slots.get_unchecked_mut(d as usize) = match op {
          POp::And => x & y,
          POp::Or => x | y,
          POp::Xor => x ^ y,
          POp::Not => !x,
          POp::AndNot => Y(_mm256_andnot_si256(x.0, y.0)),
        };
      }
    }
  }
}

#[derive(Clone, Debug)]
enum K {
  C5(C5),
  Life { birth: u16, survive: u16, nbhd: Neighbourhood },
  Compiled(&'static Compiled),
  Prog(Prog),
}

impl K {
  fn of(rule: &Rule) -> Option<K> {
    if let Some(c) = super::leaf::compiled_life(rule) {
      return Some(K::Compiled(c));
    }
    if let Some((b, s)) = rule.life_like_masks() {
      if rule.neighbourhood() != Neighbourhood::OneDimensional {
        return Some(K::Life { birth: b, survive: s, nbhd: rule.neighbourhood() });
      }
    }
    let net = rule.network()?;
    match (C5::of(net.kind()), net.kind()) {
      (Some(c), _) => Some(K::C5(c)),
      (None, crate::rule::NetworkKind::Embedded(i)) => Some(K::Compiled(&super::simd::tables::TABLES[i as usize])),
      (None, _) if net.outputs().len() == rule.planes() as usize => Prog::new(net).map(K::Prog),
      _ => None,
    }
  }
}

/// East neighbours: cell `x` takes cell `x + 1`.
#[inline]
#[target_feature(enable = "avx2")]
fn east<const LW: usize>(v: __m256i) -> __m256i {
  match LW {
    16 => _mm256_srli_epi16(v, 1),
    32 => _mm256_srli_epi32(v, 1),
    _ => _mm256_srli_epi64(v, 1),
  }
}
#[inline]
#[target_feature(enable = "avx2")]
fn west<const LW: usize>(v: __m256i) -> __m256i {
  match LW {
    16 => _mm256_slli_epi16(v, 1),
    32 => _mm256_slli_epi32(v, 1),
    _ => _mm256_slli_epi64(v, 1),
  }
}
/// North neighbours of register `r` of a plane: row `y` takes row `y - 1` (zero above the window).
#[inline]
#[target_feature(enable = "avx2")]
fn north<const LW: usize>(pl: &[__m256i], r: usize) -> __m256i {
  let a = pl[r];
  match LW {
    16 => _mm256_alignr_epi8(a, _mm256_permute2x128_si256(a, a, 0x08), 14),
    32 => {
      let idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
      let cur = _mm256_permutevar8x32_epi32(a, idx);
      let prev = if r > 0 { _mm256_permutevar8x32_epi32(pl[r - 1], idx) } else { _mm256_setzero_si256() };
      _mm256_blend_epi32(cur, prev, 0x01)
    }
    _ => {
      let cur = _mm256_permute4x64_epi64(a, 0b10_01_00_11);
      let prev = if r > 0 { _mm256_permute4x64_epi64(pl[r - 1], 0b10_01_00_11) } else { _mm256_setzero_si256() };
      _mm256_blend_epi32(cur, prev, 0x03)
    }
  }
}
/// South neighbours: row `y` takes row `y + 1` (zero below the window).
#[inline]
#[target_feature(enable = "avx2")]
fn south<const LW: usize>(pl: &[__m256i], r: usize) -> __m256i {
  let a = pl[r];
  match LW {
    16 => _mm256_alignr_epi8(_mm256_permute2x128_si256(a, a, 0x81), a, 2),
    32 => {
      let idx = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
      let cur = _mm256_permutevar8x32_epi32(a, idx);
      let next = if r + 1 < pl.len() { _mm256_permutevar8x32_epi32(pl[r + 1], idx) } else { _mm256_setzero_si256() };
      _mm256_blend_epi32(cur, next, 0x80)
    }
    _ => {
      let cur = _mm256_permute4x64_epi64(a, 0b00_11_10_01);
      let next = if r + 1 < pl.len() { _mm256_permute4x64_epi64(pl[r + 1], 0b00_11_10_01) } else { _mm256_setzero_si256() };
      _mm256_blend_epi32(cur, next, 0xC0)
    }
  }
}

/// The cells at position `pos` around every cell of register `r` of a plane.
#[inline]
#[target_feature(enable = "avx2")]
fn at<const LW: usize>(pl: &[__m256i], r: usize, pos: usize) -> __m256i {
  match pos {
    IC => pl[r],
    IN => north::<LW>(pl, r),
    IS => south::<LW>(pl, r),
    IE => east::<LW>(pl[r]),
    IW => west::<LW>(pl[r]),
    INE => east::<LW>(north::<LW>(pl, r)),
    INW => west::<LW>(north::<LW>(pl, r)),
    ISE => east::<LW>(south::<LW>(pl, r)),
    _ => {
      debug_assert_eq!(pos, ISW);
      west::<LW>(south::<LW>(pl, r))
    }
  }
}

#[inline]
#[target_feature(enable = "avx2")]
fn step_c5<const LW: usize>(c5: C5, st: &[__m256i], nx: &mut [__m256i], rn: usize) {
  // the five planes, taken apart once: the loop over the registers has no check left. (Written
  // out: a closure in a function compiled for AVX2 is compiled for AVX2 as well, and a generic
  // helper that takes one, `array::from_fn` say, is not, so the helper would stay a call.)
  let st: [&[__m256i]; 5] = [&st[..rn], &st[rn..2 * rn], &st[2 * rn..3 * rn], &st[3 * rn..4 * rn], &st[4 * rn..5 * rn]];
  let (n0, rest) = nx.split_at_mut(rn);
  let (n1, rest) = rest.split_at_mut(rn);
  let (n2, rest) = rest.split_at_mut(rn);
  let (n3, rest) = rest.split_at_mut(rn);
  let nx: [&mut [__m256i]; 5] = [n0, n1, n2, n3, &mut rest[..rn]];
  for r in 0..rn {
    let (mut c, mut n, mut e, mut s, mut w) = ([Y::ZERO; 5], [Y::ZERO; 5], [Y::ZERO; 5], [Y::ZERO; 5], [Y::ZERO; 5]);
    for k in 0..5 {
      let pl = st[k];
      let v = pl[r];
      c[k] = Y(v);
      n[k] = Y(north::<LW>(pl, r));
      s[k] = Y(south::<LW>(pl, r));
      e[k] = Y(east::<LW>(v));
      w[k] = Y(west::<LW>(v));
    }
    let o = c5_step(c5, c, n, e, s, w);
    for k in 0..5 {
      nx[k][r] = o[k].0;
    }
  }
}

#[inline]
#[target_feature(enable = "avx2")]
fn step_life<const LW: usize>(birth: u16, survive: u16, nbhd: Neighbourhood, st: &[__m256i], nx: &mut [__m256i], rn: usize) {
  // (one plane: the window's registers are all of it)
  let (st, nx) = (&st[..rn], &mut nx[..rn]);
  for r in 0..rn {
    let c = st[r];
    let (n, s) = (north::<LW>(st, r), south::<LW>(st, r));
    let mut w = [Y::ZERO; 9];
    w[IC] = Y(c);
    w[IN] = Y(n);
    w[IS] = Y(s);
    w[IE] = Y(east::<LW>(c));
    w[IW] = Y(west::<LW>(c));
    w[INE] = Y(east::<LW>(n));
    w[INW] = Y(west::<LW>(n));
    w[ISE] = Y(east::<LW>(s));
    w[ISW] = Y(west::<LW>(s));
    nx[r] = life_g(&w, birth, survive, nbhd).0;
  }
}

// (out of line: its neighbour words, 2.5 KB, would else join the frame of `run_avx2`, which every
// floor window of every rule calls, and push it past a page into a stack probe per call)
#[inline(never)]
#[target_feature(enable = "avx2")]
fn step_compiled<const LW: usize>(c: &Compiled, st: &[__m256i], nx: &mut [__m256i], rn: usize, planes: usize) {
  let mut nb = [[Y::ZERO; 9]; 8];
  let mut o = [Y::ZERO; 8];
  for r in 0..rn {
    for &(k, pos) in c.inputs {
      let pl = &st[k as usize * rn..(k as usize + 1) * rn];
      nb[k as usize][pos as usize] = Y(at::<LW>(pl, r, pos as usize));
    }
    // SAFETY: this function runs where AVX2 does, all the entry point asks for
    unsafe { (c.avx2)(&nb, &mut o) };
    for (k, ok) in o.iter().enumerate().take(planes) {
      nx[k * rn + r] = ok.0;
    }
  }
}

#[inline]
#[target_feature(enable = "avx2")]
fn step_prog<const LW: usize>(p: &Prog, st: &[__m256i], nx: &mut [__m256i], rn: usize, slots: &mut [Y]) {
  for r in 0..rn {
    for (slot, &(k, pos)) in slots[2..].iter_mut().zip(&p.inputs) {
      let pl = &st[k as usize * rn..(k as usize + 1) * rn];
      *slot = Y(at::<LW>(pl, r, pos as usize));
    }
    p.run(slots);
    for (k, &o) in p.outs.iter().enumerate() {
      nx[k * rn + r] = slots[o as usize].0;
    }
  }
}

/// The window kernel of a rule and a base tile size.
#[derive(Clone)]
pub struct Win {
  even: K,
  odd: Option<K>,
  planes: usize,
  /// the window's side in cells: 16, 32 or 64
  lw: usize,
  /// registers per plane
  rn: usize,
  st: Vec<__m256i>,
  nx: Vec<__m256i>,
  slots: Vec<Y>,
}

impl Win {
  /// The kernel for `rule` on base tiles of `geom`, or `None` where there is none: a CPU without
  /// AVX2, base tiles other than 8×8, 16×16 or 32×32 cells, a rule without a network.
  pub fn new(rule: &Rule, geom: &TileGeom) -> Option<Win> {
    if !has_avx2() || !(3..=5).contains(&geom.a) || geom.planes != rule.planes() {
      return None;
    }
    let even = K::of(rule)?;
    let odd = if rule.alternates() { Some(K::of(rule.for_generation(1))?) } else { None };
    Some(Win::with(even, odd, rule.planes() as usize, geom))
  }

  /// The same with the rule's netlist interpreted even where a compiled circuit exists (tests).
  pub fn interpreted(rule: &Rule, geom: &TileGeom) -> Option<Win> {
    if !has_avx2() || !(3..=5).contains(&geom.a) || rule.alternates() {
      return None;
    }
    let p = Prog::new(rule.network()?)?;
    Some(Win::with(K::Prog(p), None, rule.planes() as usize, geom))
  }

  fn with(even: K, odd: Option<K>, planes: usize, geom: &TileGeom) -> Win {
    let lw = 2 * geom.side;
    let rn = lw * lw / 256;
    let slots = [&Some(even.clone()), &odd].iter().filter_map(|k| if let Some(K::Prog(p)) = k { Some(p.slots) } else { None }).max().unwrap_or(0);
    let z = Y::ZERO.0;
    let sl = Prog::scratch(slots);
    Win { even, odd, planes, lw, rn, st: vec![z; planes * rn], nx: vec![z; planes * rn], slots: sl }
  }

  /// What computes a generation, for logs.
  pub fn name(&self) -> String {
    let k = match &self.even {
      K::C5(c) => c.name().to_string(),
      K::Life { .. } => "adder tree".to_string(),
      K::Compiled(c) => format!("{} network, compiled ({} gates)", c.name, c.gates),
      K::Prog(p) => format!("netlist of {} instructions", p.len()),
    };
    format!("{k}, {0}x{0} window in {1} AVX2 register(s) per plane", self.lw, self.rn)
  }

  /// The centre tile of the window `[nw, ne, sw, se]` after `gens` generations (at most a quarter
  /// of the window's side), the first one at generation `start`; written to `out` (`geom.words()`
  /// words).
  #[inline]
  pub fn run(&mut self, geom: &TileGeom, tiles: [&[u32]; 4], gens: usize, start: u64, out: &mut [u32]) {
    debug_assert!(gens <= self.lw / 4 && 2 * geom.side == self.lw);
    // SAFETY: `new` returns a kernel only when the CPU has AVX2, which is all the function asks for
    unsafe { self.run_avx2(geom, tiles, gens, start, out) }
  }

  #[target_feature(enable = "avx2")]
  fn run_avx2(&mut self, geom: &TileGeom, t: [&[u32]; 4], gens: usize, start: u64, out: &mut [u32]) {
    let (planes, rn, lw) = (self.planes, self.rn, self.lw);
    let side = geom.side;
    let wpp = geom.wpp;
    let mut a = std::mem::take(&mut self.st);
    let mut b = std::mem::take(&mut self.nx);
    // ---- the four tiles into registers ----
    if lw == 16 {
      for k in 0..planes {
        let q = |i: usize| -> __m128i {
          let w = &t[i][k * 2..k * 2 + 2];
          _mm_cvtsi64_si128((w[0] as u64 | (w[1] as u64) << 32) as i64)
        };
        // a tile's plane is eight bytes, one per row: interleave west and east
        let top = _mm_unpacklo_epi8(q(0), q(1));
        let bottom = _mm_unpacklo_epi8(q(2), q(3));
        a[k] = _mm256_set_m128i(bottom, top);
      }
    } else if lw == 32 {
      let mut rows = [0u32; 32];
      for k in 0..planes {
        // (a plane of each tile as an array: the loop below has no check left)
        let pl = |i: usize| -> &[u32; 8] { t[i][k * wpp..k * wpp + 8].try_into().expect("eight words") };
        let (nw, ne, sw, se) = (pl(0), pl(1), pl(2), pl(3));
        for y in 0..16 {
          let i = y / 2;
          let sh = (y % 2) * 16;
          rows[y] = ((nw[i] >> sh) & 0xFFFF) | ((ne[i] >> sh) & 0xFFFF) << 16;
          rows[16 + y] = ((sw[i] >> sh) & 0xFFFF) | ((se[i] >> sh) & 0xFFFF) << 16;
        }
        a[k * 4..k * 4 + 4].copy_from_slice(&bytemuck::cast::<[u32; 32], [__m256i; 4]>(rows));
      }
    } else {
      let mut rows = [0u64; 64];
      for k in 0..planes {
        let pl = |i: usize| -> &[u32; 32] { t[i][k * wpp..k * wpp + 32].try_into().expect("thirty-two words") };
        let (nw, ne, sw, se) = (pl(0), pl(1), pl(2), pl(3));
        for y in 0..32 {
          rows[y] = nw[y] as u64 | (ne[y] as u64) << 32;
          rows[32 + y] = sw[y] as u64 | (se[y] as u64) << 32;
        }
        a[k * 16..k * 16 + 16].copy_from_slice(&bytemuck::cast::<[u64; 64], [__m256i; 16]>(rows));
      }
    }
    // ---- the generations ----
    for g in 0..gens as u64 {
      let kern = match (&self.odd, (start + g) & 1) {
        (Some(o), 1) => o,
        _ => &self.even,
      };
      match (kern, lw) {
        (K::C5(c), 16) => step_c5::<16>(*c, &a, &mut b, rn),
        (K::C5(c), 32) => step_c5::<32>(*c, &a, &mut b, rn),
        (K::C5(c), _) => step_c5::<64>(*c, &a, &mut b, rn),
        (K::Life { birth, survive, nbhd }, 16) => step_life::<16>(*birth, *survive, *nbhd, &a, &mut b, rn),
        (K::Life { birth, survive, nbhd }, 32) => step_life::<32>(*birth, *survive, *nbhd, &a, &mut b, rn),
        (K::Life { birth, survive, nbhd }, _) => step_life::<64>(*birth, *survive, *nbhd, &a, &mut b, rn),
        (K::Compiled(c), 16) => step_compiled::<16>(c, &a, &mut b, rn, planes),
        (K::Compiled(c), 32) => step_compiled::<32>(c, &a, &mut b, rn, planes),
        (K::Compiled(c), _) => step_compiled::<64>(c, &a, &mut b, rn, planes),
        (K::Prog(p), 16) => step_prog::<16>(p, &a, &mut b, rn, &mut self.slots),
        (K::Prog(p), 32) => step_prog::<32>(p, &a, &mut b, rn, &mut self.slots),
        (K::Prog(p), _) => step_prog::<64>(p, &a, &mut b, rn, &mut self.slots),
      }
      std::mem::swap(&mut a, &mut b);
    }
    // ---- the centre tile out ----
    if lw == 16 {
      let mask = _mm256_set1_epi16(0x00FF);
      for k in 0..planes {
        let v = _mm256_and_si256(_mm256_srli_epi16(a[k], 4), mask);
        let bytes = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let rows = _mm_cvtsi128_si64(_mm_srli_si128(bytes, 4)) as u64;
        out[k * 2] = rows as u32;
        out[k * 2 + 1] = (rows >> 32) as u32;
      }
    } else if lw == 32 {
      for k in 0..planes {
        // the sixteen rows in the middle: registers 1 and 2
        let regs: [__m256i; 2] = a[k * 4 + 1..k * 4 + 3].try_into().expect("two registers");
        let rows = bytemuck::cast::<[__m256i; 2], [u32; 16]>(regs);
        let o: &mut [u32; 8] = (&mut out[k * wpp..k * wpp + 8]).try_into().expect("eight words");
        for i in 0..8 {
          let lo = (rows[2 * i] >> 8) & 0xFFFF;
          let hi = (rows[2 * i + 1] >> 8) & 0xFFFF;
          o[i] = lo | hi << 16;
        }
      }
    } else {
      for k in 0..planes {
        // the thirty-two rows in the middle: registers 4 to 11
        let regs: [__m256i; 8] = a[k * 16 + 4..k * 16 + 12].try_into().expect("eight registers");
        let rows = bytemuck::cast::<[__m256i; 8], [u64; 32]>(regs);
        let o: &mut [u32; 32] = (&mut out[k * wpp..k * wpp + 32]).try_into().expect("thirty-two words");
        for y in 0..32 {
          o[y] = (rows[y] >> 16) as u32;
        }
      }
    }
    let _ = side;
    self.st = a;
    self.nx = b;
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::cpu::{Leaf, PlaneGrid};

  fn random_tile(geom: &TileGeom, states: u32, s: &mut u64, density: u64) -> Vec<u32> {
    let cells: Vec<u8> = (0..geom.side * geom.side)
      .map(|_| {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        if *s % density == 0 {
          ((*s >> 20) % states as u64) as u8
        } else {
          0
        }
      })
      .collect();
    geom.pack(&cells)
  }

  /// The window kernel against the grid kernel without SIMD, on random windows.
  fn check(rule: &Rule, a: u32, win: &mut Win, label: &str) {
    let geom = TileGeom::new(a, rule.planes());
    let leaf = Leaf::new(rule).with_simd(false);
    let side = geom.side;
    let mut s = 0x1234_5678_9ABC_DEFu64 ^ a as u64;
    for trial in 0..40 {
      let density = [1, 2, 5][trial % 3];
      let tiles: Vec<Vec<u32>> = (0..4).map(|_| random_tile(&geom, rule.states(), &mut s, density)).collect();
      let gens = [side / 2, 1, 2, side / 2][trial % 4].min(side / 2);
      let gens = if rule.alternates() { gens & !1 } else { gens };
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
      assert_eq!(got, want, "{label}: rule {} tiles of {side}, {gens} generations, trial {trial}", rule.name());
    }
  }

  #[test]
  fn windows_equal_the_grid_kernel() {
    if !has_avx2() {
      return;
    }
    let named = ["Hutton32b", "Hutton32", "B3/S23", "B2/S34H", "B13/S0V", "B03/S23", "B36/S23"].map(|n| Rule::named(n).unwrap());
    // and the compiled networks of embedded rule tables
    for rule in named.into_iter().chain(crate::rule::embedded_samples()) {
      for a in 3..=5 {
        let geom = TileGeom::new(a, rule.planes());
        let mut win = Win::new(&rule, &geom).expect("a window kernel");
        check(&rule, a, &mut win, "compiled");
        if let Some(mut w) = Win::interpreted(&rule, &geom) {
          check(&rule, a, &mut w, "interpreted");
        }
      }
    }
  }
}
