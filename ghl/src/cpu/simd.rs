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

/// An embedded network of a rule table or tree, compiled (`generated/tables_compiled.rs`): entry
/// points the engines call through a pointer on the neighbour words `nb[plane][position]`
/// (positions in the order of `leaf::IC`..`leaf::INW`), writing bit-plane `k` of the next states to
/// `o[k]` for `k < planes`.
pub struct Compiled {
  /// the rule's name
  pub name: &'static str,
  pub planes: usize,
  pub gates: usize,
  /// `(plane, position)` of the neighbour words the network reads
  pub inputs: &'static [(u8, u8)],
  /// 64 cells at a time
  pub u64: fn(&[[u64; 9]; 8], &mut [u64; 8]),
  /// 256 cells at a time; call only where the CPU has AVX2
  #[cfg(target_arch = "x86_64")]
  pub avx2: unsafe fn(&[[Y; 9]; 8], &mut [Y; 8]),
}

#[cfg(target_arch = "x86_64")]
impl Compiled {
  /// Bit-plane `k` of the next states of 256 cells into `out[k]`, for `k < planes` and the length
  /// of `out`, from their neighbour words. Out of line, so that the kernels it is called from,
  /// which serve every rule, keep the frames they had without it.
  ///
  /// # Safety
  /// The CPU has AVX2.
  #[inline(never)]
  #[target_feature(enable = "avx2")]
  pub unsafe fn eval_avx2(&self, nb: &[[std::arch::x86_64::__m256i; 9]; 8], out: &mut [std::arch::x86_64::__m256i]) {
    let mut o = [Y::ZERO; 8];
    // SAFETY: `Y` is a transparent `__m256i`, and the caller promises AVX2
    unsafe { (self.avx2)(&*(nb as *const [[std::arch::x86_64::__m256i; 9]; 8] as *const [[Y; 9]; 8]), &mut o) };
    for (v, ok) in out.iter_mut().zip(o).take(self.planes) {
      *v = ok.0;
    }
  }
}

impl std::fmt::Debug for Compiled {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "Compiled({}, {} gates)", self.name, self.gates)
  }
}

/// The embedded networks of rule tables and trees, compiled (emitted from their netlists).
#[allow(clippy::all, unused_parens)]
pub mod tables {
  #[cfg(target_arch = "x86_64")]
  use super::Y;
  use super::{Compiled, Lanes};
  include!("../rule/generated/tables_compiled.rs");
}
