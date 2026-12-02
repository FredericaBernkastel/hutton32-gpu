//! Word types of the host's brute force: the gate networks are generic in their word type, 64 cells
//! in a `u64` or 256 in an AVX2 register ([`Y`]).

use std::ops::{BitAnd, BitOr, BitXor, Not};

/// A word type the networks evaluate on: 64 cells (`u64`) or 256 ([`Y`]).
pub trait Lanes: Copy + BitAnd<Output = Self> + BitOr<Output = Self> + BitXor<Output = Self> + Not<Output = Self> {
  const ZERO: Self;
  const ONES: Self;
  fn is_zero(self) -> bool;
}

impl Lanes for u64 {
  const ZERO: u64 = 0;
  const ONES: u64 = !0;
  #[inline(always)]
  fn is_zero(self) -> bool {
    self == 0
  }
}

/// One 256-bit register as a word type. (Four `u64` lanes left to the compiler do not become
/// vector instructions for circuits of hundreds of gates, so the instructions are named.)
///
/// The operators call AVX2 intrinsics: use this type only inside functions compiled with
/// `#[target_feature(enable = "avx2")]` (which they are inlined into), on a CPU that has AVX2.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Y(pub std::arch::x86_64::__m256i);

#[cfg(target_arch = "x86_64")]
mod y_ops {
  use super::{Lanes, Y};
  use std::arch::x86_64::*;
  use std::ops::{BitAnd, BitOr, BitXor, Not};

  impl BitAnd for Y {
    type Output = Y;
    #[inline(always)]
    fn bitand(self, r: Y) -> Y {
      // SAFETY: see the type's contract
      unsafe { Y(_mm256_and_si256(self.0, r.0)) }
    }
  }
  impl BitOr for Y {
    type Output = Y;
    #[inline(always)]
    fn bitor(self, r: Y) -> Y {
      // SAFETY: see the type's contract
      unsafe { Y(_mm256_or_si256(self.0, r.0)) }
    }
  }
  impl BitXor for Y {
    type Output = Y;
    #[inline(always)]
    fn bitxor(self, r: Y) -> Y {
      // SAFETY: see the type's contract
      unsafe { Y(_mm256_xor_si256(self.0, r.0)) }
    }
  }
  impl Not for Y {
    type Output = Y;
    #[inline(always)]
    fn not(self) -> Y {
      // SAFETY: see the type's contract
      unsafe { Y(_mm256_xor_si256(self.0, _mm256_set1_epi64x(-1))) }
    }
  }
  impl Lanes for Y {
    const ZERO: Y = Y(bytemuck::must_cast::<[u64; 4], __m256i>([0; 4]));
    const ONES: Y = Y(bytemuck::must_cast::<[u64; 4], __m256i>([!0; 4]));
    #[inline(always)]
    fn is_zero(self) -> bool {
      // SAFETY: see the type's contract
      unsafe { _mm256_testz_si256(self.0, self.0) != 0 }
    }
  }
}

/// Whether this CPU runs the AVX2 path.
pub fn has_avx2() -> bool {
  #[cfg(target_arch = "x86_64")]
  {
    std::is_x86_feature_detected!("avx2")
  }
  #[cfg(not(target_arch = "x86_64"))]
  {
    false
  }
}

/// The circuits of the canonical rules, generic in the word type (emitted from the netlists).
#[allow(clippy::all, unused_parens)]
pub mod circuits {
  use super::Lanes;
  include!("../rule/generated/circuits_generic.rs");
}
