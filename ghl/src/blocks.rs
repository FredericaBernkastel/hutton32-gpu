//! The colours of zoomed-out blocks: per block of `2^level` cells a side, the live cells and the
//! mean of their colours in linear light ([`crate::Universe::colours`]), packed as RGB9E5.
//!
//! RGB9E5 is the shared-exponent format of graphics APIs (wgpu's `Rgb9e5Ufloat`,
//! `GL_EXT_texture_shared_exponent`): nine bits of mantissa a channel and five of exponent shared,
//! red in bits 0 to 8, green 9 to 17, blue 18 to 26, the exponent in 27 to 31. A channel is
//! `mantissa · 2^(exponent − 24)`; in WGSL:
//!
//! ```text
//! fn rgb9e5(v: u32) -> vec3f {
//!   let m = vec3f(f32(v & 511u), f32((v >> 9u) & 511u), f32((v >> 18u) & 511u));
//!   return m * exp2(f32(v >> 27u) - 24.);
//! }
//! ```

/// `c` (linear light, each channel from 0) as RGB9E5, rounded to nearest.
pub fn rgb9e5(c: [f32; 3]) -> u32 {
  const MAX: f32 = 511.0 / 512.0 * 65536.0;
  // (NaN and below 0 as 0)
  let [r, g, b] = c.map(|v| if v > 0.0 { v.min(MAX) } else { 0.0 });
  let m = r.max(g).max(b);
  // the shared exponent from the largest channel's, at least that of the format's smallest step
  let mut e = (((m.to_bits() >> 23) as i32) - 127).max(-16) + 16;
  let mut d = pow2(e - 24);
  if m / d + 0.5 >= 512.0 {
    e += 1;
    d *= 2.0;
  }
  let inv = 1.0 / d;
  let q = |v: f32| ((v * inv + 0.5) as u32).min(511);
  q(r) | q(g) << 9 | q(b) << 18 | (e as u32) << 27
}

/// An RGB9E5 colour ([`rgb9e5`]) as linear light.
pub fn rgb9e5_to_rgb(v: u32) -> [f32; 3] {
  let d = pow2((v >> 27) as i32 - 24);
  [(v & 511) as f32 * d, (v >> 9 & 511) as f32 * d, (v >> 18 & 511) as f32 * d]
}

/// `2^e` for `e` from -126 to 127.
fn pow2(e: i32) -> f32 {
  f32::from_bits(((e + 127) as u32) << 23)
}

/// A palette for block colours: a colour per state, black for states it does not give.
#[derive(Clone, PartialEq)]
pub(crate) struct Palette {
  rgb: Box<[[f32; 3]; 256]>,
}

impl Palette {
  pub(crate) fn new(colours: &[[f32; 3]]) -> Palette {
    let mut rgb = Box::new([[0.0; 3]; 256]);
    for (d, s) in rgb.iter_mut().zip(colours) {
      *d = *s;
    }
    Palette { rgb }
  }

  #[inline]
  pub(crate) fn of(&self, state: u8) -> [f32; 3] {
    self.rgb[state as usize]
  }
}

/// Counts and colour sums per block while a holder visits its cells: the counts land in the
/// caller's buffer, the sums in a scratch of the universe's, only for the blocks with live cells.
pub(crate) struct Sums<'a> {
  nx: usize,
  live: &'a mut [u32],
  /// red, green, blue and the cells summed
  sums: &'a mut [[f32; 4]],
  touched: &'a mut Vec<u32>,
}

impl<'a> Sums<'a> {
  /// Zeroes the counts of `nx × ny` blocks.
  pub(crate) fn new(nx: usize, ny: usize, live: &'a mut [u32], scratch: &'a mut Scratch) -> Sums<'a> {
    let n = nx * ny;
    live[..n].fill(0);
    if scratch.sums.len() < n {
      scratch.sums.resize(n, [0.0; 4]);
    }
    scratch.touched.clear();
    Sums { nx, live, sums: &mut scratch.sums[..n], touched: &mut scratch.touched }
  }

  pub(crate) fn nx(&self) -> usize {
    self.nx
  }

  /// `n` live cells whose colours sum to `rgb` in block `k`.
  #[inline]
  pub(crate) fn add(&mut self, k: usize, n: u32, rgb: [f32; 3]) {
    if n == 0 {
      return;
    }
    let s = &mut self.sums[k];
    if self.live[k] == 0 {
      *s = [rgb[0], rgb[1], rgb[2], n as f32];
      self.touched.push(k as u32);
    } else {
      *s = [s[0] + rgb[0], s[1] + rgb[1], s[2] + rgb[2], s[3] + n as f32];
    }
    self.live[k] = self.live[k].saturating_add(n);
  }

  /// The mean colour of each block's live cells into `mean`, RGB9E5; a block without live cells is
  /// left as it was.
  pub(crate) fn finish(self, mean: &mut [u32]) {
    for &k in self.touched.iter() {
      let s = self.sums[k as usize];
      let inv = 1.0 / s[3];
      mean[k as usize] = rgb9e5([s[0] * inv, s[1] * inv, s[2] * inv]);
    }
  }
}

/// What [`Sums`] keeps between frames.
#[derive(Default)]
pub(crate) struct Scratch {
  sums: Vec<[f32; 4]>,
  touched: Vec<u32>,
}

/// Bit `j` of a byte at bit `8 j`: eight cells' bits of one plane spread to a byte each.
const SPREAD: [u64; 256] = {
  let mut t = [0u64; 256];
  let mut b = 0;
  while b < 256 {
    let mut j = 0;
    while j < 8 {
      if b >> j & 1 == 1 {
        t[b] |= 1 << (8 * j);
      }
      j += 1;
    }
    b += 1;
  }
  t
};

/// The colour sum and count of a row of up to 64 cells given as bit-planes (bit `x` of `planes[k]`
/// is bit `k` of cell `x`'s state), per block of `2^level` columns of which the first begins `off`
/// columns before the row: into `cnt[(x + off) >> level]` and `sum[(x + off) >> level]`. Eight
/// cells at a time: their states as the bytes of a word.
#[inline]
pub(crate) fn row_into(planes: &[u64], level: u32, off: u64, pal: &Palette, cnt: &mut [u32], sum: &mut [[f32; 3]]) {
  let mut any = 0u64;
  for &p in planes {
    any |= p;
  }
  while any != 0 {
    let at = any.trailing_zeros() & !7;
    let mut live = (any >> at) & 0xff;
    any &= !(0xff << at);
    let mut states = 0u64;
    for (k, &p) in planes.iter().enumerate() {
      states |= SPREAD[((p >> at) & 0xff) as usize] << k;
    }
    while live != 0 {
      let j = live.trailing_zeros();
      live &= live - 1;
      let c = pal.of((states >> (8 * j)) as u8);
      let b = ((at + j) as u64 + off).checked_shr(level).unwrap_or(0) as usize;
      cnt[b] += 1;
      sum[b] = [sum[b][0] + c[0], sum[b][1] + c[1], sum[b][2] + c[2]];
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn rgb9e5_round_trip() {
    for c in [[0.0, 0.0, 0.0], [1.0, 0.5, 0.25], [0.001, 0.002, 0.0], [1e-6, 0.0, 3e-7], [0.2, 0.9, 0.9999]] {
      let back = rgb9e5_to_rgb(rgb9e5(c));
      // half a mantissa step of the largest channel, the exponent at least -24
      let step = c[0].max(c[1]).max(c[2]).max(2f32.powi(-16)) / 512.0;
      for i in 0..3 {
        assert!((back[i] - c[i]).abs() <= step, "{c:?} came back as {back:?}");
      }
    }
    assert_eq!(rgb9e5_to_rgb(rgb9e5([1.0, 1.0, 1.0])), [1.0, 1.0, 1.0]);
    // wgpu's encoding of (1, 0.5, 0.25): mantissas 256, 128, 64 at exponent 16
    assert_eq!(rgb9e5([1.0, 0.5, 0.25]), 256 | 128 << 9 | 64 << 18 | 16 << 27);
  }

  #[test]
  fn rows_by_block() {
    let pal = Palette::new(&[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    // cells 0: state 1, 1: state 2, 2: state 3, 5: state 1
    let planes = [0b100101u64, 0b110];
    let (mut cnt, mut sum) = ([0u32; 32], [[0f32; 3]; 32]);
    row_into(&planes, 1, 0, &pal, &mut cnt, &mut sum);
    assert_eq!(&cnt[..3], &[2, 1, 1]);
    assert_eq!(&sum[..3], &[[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]);
    // blocks that begin a column before the row: cells 0 | 1, 2 | 3, 4 | 5
    let (mut cnt, mut sum) = ([0u32; 33], [[0f32; 3]; 33]);
    row_into(&planes, 1, 1, &pal, &mut cnt, &mut sum);
    assert_eq!(&cnt[..4], &[1, 2, 0, 1]);
    assert_eq!(sum[1], [0.0, 1.0, 1.0]);
  }
}
