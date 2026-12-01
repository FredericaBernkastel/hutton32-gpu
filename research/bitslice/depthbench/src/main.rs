//! What a bit-sliced gate network's depth costs on one CPU core.
//!
//! Every netlist compiled in (`build.rs`) is timed two ways, on 64-bit words and on 256-bit AVX2
//! words (64 and 256 cells an evaluation):
//!   * throughput: independent evaluations over a buffer of inputs that stays in the L2 cache, the
//!     way a kernel steps many cells; the core overlaps evaluations as far as its window allows;
//!   * latency: each evaluation's inputs depend on the last one's outputs, so nothing overlaps and
//!     the time per evaluation is the network's critical path.
//! Times are the best of several runs of at least 0.2 s each.
//!
//! usage: RUSTFLAGS="-C target-cpu=native" cargo run --release [-- FILTER]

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
}

pub struct Net {
  name: &'static str,
  inputs: usize,
  outputs: usize,
  gates: usize,
  depth: usize,
  thr64: fn(&[u64], &mut [u64], usize),
  thr256: fn(&[Avx], &mut [Avx], usize),
  lat64: fn(&[u64], usize) -> u64,
  lat256: fn(&[Avx], usize) -> Avx,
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

/// Seconds per call of `f(n)`, scaled to one unit of `n`: the best of 7 runs of at least 0.2 s.
fn time(mut f: impl FnMut(usize)) -> f64 {
  let mut n = 1usize;
  loop {
    let t = Instant::now();
    f(n);
    if t.elapsed().as_secs_f64() > 0.05 {
      break;
    }
    n *= 2;
  }
  let t = Instant::now();
  f(n);
  let per = t.elapsed().as_secs_f64() / n as f64;
  let n = ((0.2 / per) as usize).max(1);
  (0..7)
    .map(|_| {
      let t = Instant::now();
      f(n);
      t.elapsed().as_secs_f64() / n as f64
    })
    .fold(f64::INFINITY, f64::min)
}

fn main() {
  assert!(cfg!(target_feature = "avx2"), "build with RUSTFLAGS=\"-C target-cpu=native\" on a machine with AVX2");
  let filter = std::env::args().nth(1).unwrap_or_default();
  let mut rng = Rng(1);
  println!("network\tinputs\toutputs\tgates\tdepth\tthr64_ns\tthr256_ns\tlat64_ns\tlat256_ns\tcells_per_s_64\tcells_per_s_256");
  for net in NETS.iter().filter(|n| n.name.contains(&filter)) {
    let inp64: Vec<u64> = (0..SETS * net.inputs).map(|_| rng.next()).collect();
    let mut out64 = vec![0u64; SETS * net.outputs];
    let inp256: Vec<Avx> = (0..SETS * net.inputs).map(|_| unsafe { Avx(_mm256_set_epi64x(rng.next() as i64, rng.next() as i64, rng.next() as i64, rng.next() as i64)) }).collect();
    let mut out256 = vec![Avx::zero(); SETS * net.outputs];
    let thr64 = time(|n| (net.thr64)(&inp64, &mut out64, n)) / SETS as f64;
    let thr256 = time(|n| (net.thr256)(&inp256, &mut out256, n)) / SETS as f64;
    let mut sink = 0u64;
    let lat64 = time(|n| sink ^= (net.lat64)(&inp64, n));
    let lat256 = time(|n| {
      let r = (net.lat256)(&inp256, n);
      sink ^= unsafe { _mm256_extract_epi64(r.0, 0) } as u64;
    });
    std::hint::black_box((&out64, &out256, sink));
    println!(
      "{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.3e}\t{:.3e}",
      net.name,
      net.inputs,
      net.outputs,
      net.gates,
      net.depth,
      thr64 * 1e9,
      thr256 * 1e9,
      lat64 * 1e9,
      lat256 * 1e9,
      64.0 / thr64,
      256.0 / thr256
    );
  }
}
