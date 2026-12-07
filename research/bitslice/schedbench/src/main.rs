//! A copy of research/bitslice/depthbench for the gate-order study: the same generated code,
//! timed for throughput only, in rounds; built by default as GHL builds its circuits (no
//! crate-wide target feature, AVX2 entry points with `#[target_feature]`; see build.rs).
//!
//! Every netlist compiled in is timed on 64-bit words and on 256-bit AVX2 words (64 and 256 cells
//! an evaluation): independent evaluations over a buffer of inputs that stays in the L2 cache, the
//! way a kernel steps many cells.
//!
//! usage: cargo run --release -- [ROUNDS] [SECONDS] [FILTER]

// the generated functions are named after the word type (`thr_3_Avx`)
#![allow(non_snake_case)]

use std::arch::x86_64::*;
use std::time::Instant;

pub trait Word: Copy {
  fn zero() -> Self;
  fn ones() -> Self;
  fn and(self, o: Self) -> Self;
  fn or(self, o: Self) -> Self;
  fn xor(self, o: Self) -> Self;
  fn not(self) -> Self;
  /// The value through an empty asm statement that the compiler keeps in order with the others.
  fn pin(self) -> Self;
}

impl Word for u64 {
  #[inline(always)]
  fn zero() -> Self {
    0
  }
  #[inline(always)]
  fn ones() -> Self {
    !0
  }
  #[inline(always)]
  fn and(self, o: Self) -> Self {
    self & o
  }
  #[inline(always)]
  fn or(self, o: Self) -> Self {
    self | o
  }
  #[inline(always)]
  fn xor(self, o: Self) -> Self {
    self ^ o
  }
  #[inline(always)]
  fn not(self) -> Self {
    !self
  }
  #[inline(always)]
  fn pin(mut self) -> Self {
    unsafe { std::arch::asm!("/* {0} */", inout(reg) self, options(nomem, nostack, preserves_flags)) };
    self
  }
}

#[derive(Clone, Copy)]
pub struct Avx(__m256i);

impl Word for Avx {
  #[inline(always)]
  fn zero() -> Self {
    unsafe { Avx(_mm256_setzero_si256()) }
  }
  #[inline(always)]
  fn ones() -> Self {
    unsafe { Avx(_mm256_set1_epi32(-1)) }
  }
  #[inline(always)]
  fn and(self, o: Self) -> Self {
    unsafe { Avx(_mm256_and_si256(self.0, o.0)) }
  }
  #[inline(always)]
  fn or(self, o: Self) -> Self {
    unsafe { Avx(_mm256_or_si256(self.0, o.0)) }
  }
  #[inline(always)]
  fn xor(self, o: Self) -> Self {
    unsafe { Avx(_mm256_xor_si256(self.0, o.0)) }
  }
  #[inline(always)]
  fn not(self) -> Self {
    unsafe { Avx(_mm256_xor_si256(self.0, _mm256_set1_epi32(-1))) }
  }
  #[inline(always)]
  fn pin(self) -> Self {
    // SAFETY: Avx is used in AVX2 code only
    unsafe { Avx(pin_ymm(self.0)) }
  }
}

/// The value through an empty asm statement. A ymm register class needs AVX in the function that
/// holds the `asm!`, so it sits in a function of its own with that feature, which (like the
/// intrinsics) is inlined into the AVX2 entry points.
#[target_feature(enable = "avx")]
#[inline]
unsafe fn pin_ymm(mut v: __m256i) -> __m256i {
  std::arch::asm!("/* {0} */", inout(ymm_reg) v, options(nomem, nostack, preserves_flags));
  v
}

pub struct Net {
  name: &'static str,
  inputs: usize,
  outputs: usize,
  gates: usize,
  depth: usize,
  thr64: fn(&[u64], &mut [u64], usize),
  thr256: unsafe fn(&[Avx], &mut [Avx], usize),
}

/// Always false; read through a volatile load so that the compiler keeps the branches on it
/// (DEPTHBENCH_SPLIT only).
#[allow(dead_code)]
static SPLIT_FLAG: bool = false;
#[allow(dead_code)]
#[inline(always)]
fn split_flag() -> bool {
  unsafe { std::ptr::read_volatile(&SPLIT_FLAG) }
}
#[allow(dead_code)]
#[cold]
#[inline(never)]
fn split_stop() -> ! {
  std::process::abort()
}

include!(concat!(env!("OUT_DIR"), "/nets.rs"));

/// Evaluations per buffer: the inputs of 256 evaluations stay in the L2 cache even for 45 inputs
/// on 256-bit words.
const SETS: usize = 256;

struct Rng(u64);
impl Rng {
  fn next(&mut self) -> u64 {
    self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = self.0;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
  }
}

/// Seconds per call of `f(n)`, scaled to one unit of `n`: the best of `runs` runs of at least
/// `secs` seconds each.
fn time(secs: f64, runs: usize, mut f: impl FnMut(usize)) -> f64 {
  let mut n = 1usize;
  loop {
    let t = Instant::now();
    f(n);
    if t.elapsed().as_secs_f64() > 0.02 {
      break;
    }
    n *= 2;
  }
  let t = Instant::now();
  f(n);
  let per = t.elapsed().as_secs_f64() / n as f64;
  let n = ((secs / per) as usize).max(1);
  (0..runs)
    .map(|_| {
      let t = Instant::now();
      f(n);
      t.elapsed().as_secs_f64() / n as f64
    })
    .fold(f64::INFINITY, f64::min)
}

/// Throughput only, on u64 and AVX2 words, every network once per round, rounds one after
/// another so that a network's variants (`X.before`, `X.after`) are timed side by side in each.
///
/// usage: cargo run --release -- [ROUNDS] [SECONDS] [FILTER]
fn main() {
  assert!(std::is_x86_feature_detected!("avx2"), "this CPU has no AVX2");
  let args: Vec<String> = std::env::args().skip(1).collect();
  let rounds: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(6);
  let secs: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.05);
  let filter = args.get(2).cloned().unwrap_or_default();
  println!("round	network	inputs	outputs	gates	depth	thr64_ns	thr256_ns");
  for round in 0..rounds {
    let mut rng = Rng(1);
    for net in NETS.iter().filter(|n| n.name.contains(&filter)) {
      let inp64: Vec<u64> = (0..SETS * net.inputs).map(|_| rng.next()).collect();
      let mut out64 = vec![0u64; SETS * net.outputs];
      let inp256: Vec<Avx> = (0..SETS * net.inputs).map(|_| unsafe { Avx(_mm256_set_epi64x(rng.next() as i64, rng.next() as i64, rng.next() as i64, rng.next() as i64)) }).collect();
      let mut out256 = vec![Avx::zero(); SETS * net.outputs];
      let thr64 = time(secs, 3, |n| (net.thr64)(&inp64, &mut out64, n)) / SETS as f64;
      // SAFETY: the CPU has AVX2 (checked above)
      let thr256 = time(secs, 3, |n| unsafe { (net.thr256)(&inp256, &mut out256, n) }) / SETS as f64;
      std::hint::black_box((&out64, &out256));
      println!("{round}	{}	{}	{}	{}	{}	{:.2}	{:.2}", net.name, net.inputs, net.outputs, net.gates, net.depth, thr64 * 1e9, thr256 * 1e9);
    }
  }
}
