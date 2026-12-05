//! The engines of the host: the recursion of paper Algorithm 2 on base tiles stored as bit-planes
//! ([`hl`]), the brute force on `u64` words that it uses below its floor ([`leaf`]), the positional
//! sweep that is the GPU hit path's oracle ([`flat`]), and the reclaiming of unreachable nodes
//! ([`reclaim`]).

mod ahead;
pub mod cellwin;
pub mod flat;
pub mod hl;
pub mod leaf;
pub mod par;
pub mod reclaim;
pub mod simd;
pub mod sparse;
#[cfg(target_arch = "x86_64")]
pub mod tiles;
#[cfg(target_arch = "x86_64")]
pub mod win;

/// Waiting for what another thread is about to do: a few hundred spins, then the core is given
/// away at every turn. A thread that only spins keeps the one it waits for from running wherever
/// there are more threads than cores (the engines' beside a front end's own), and a generation
/// of a few microseconds then takes a scheduler's time slice.
pub(crate) struct Backoff(u32);

impl Backoff {
  #[inline(always)]
  pub(crate) fn new() -> Backoff {
    Backoff(0)
  }
  #[inline(always)]
  pub(crate) fn snooze(&mut self) {
    if self.0 < 256 {
      self.0 += 1;
      std::hint::spin_loop();
    } else {
      std::thread::yield_now();
    }
  }
}

pub use flat::{Flat, SweepStats};
pub use hl::{fingerprint, grid_fingerprint, Block, BruteWave, Engine, EngineStats, FloorPolicy, Fingerprint, Level, LevelStats, Outcome, UniformFloor};
pub use leaf::{Leaf, PlaneGrid};
pub use reclaim::{reclaim, ReclaimStats, Remap};
