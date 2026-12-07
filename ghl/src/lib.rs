//! GHL: GPU HashLife for every rule of Golly's HashLife family.
//!
//! A [`Universe`] holds a rule and its cells and advances them. On the host, which is the default,
//! a bulk run is a duel of two engines on threads of their own, of which the first to finish gives
//! the state: the recursion (HashLife on base tiles stored as bit-planes, a missed floor window
//! stepped in AVX2 registers by the rule's circuit) and plain cells (sparse tiles of which only
//! those that can change are stepped; by events for a rule without a gate network). With
//! [`Engines::Gpu`] the engines of the paper run as well: the GPU's plain and shared-tile kernels
//! and its memo engine (the positional sweep of the hit path and the level-synchronous miss path),
//! chosen per epoch (paper Algorithm 1) and per region (Algorithm 3). Every engine is
//! bit-identical to per-cell stepping.
//!
//! ```no_run
//! use ghl::{Config, Pattern, Rule, Universe};
//! let rule = Rule::named("B3/S23")?;
//! let mut u = Universe::new(rule, Config::default())?;
//! let loaded = Pattern::load("glider.rle")?;
//! u.load(&loaded.pattern, (0, 0))?;
//! let report = u.step(1 << 20);
//! println!("{} gens/s, population {}", report.gens_per_s(), u.population());
//! # Ok::<(), ghl::Error>(())
//! ```
//!
//! What the engine does is visible while it runs: [`Universe::observer`] hands a UI thread the
//! counters of every epoch, the maps of the engine's data structures and the trace of a step
//! ([`inspect`]).

pub mod blend;
pub mod blocks;
pub mod cpu;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod inspect;
pub mod io;
pub mod live;
pub mod query;
pub mod rule;
pub mod sched;
pub mod tile;

mod error;
pub mod tuning;
mod universe;

pub use error::{Error, Result};
pub use inspect::{Observer, Pending, Sample, StepTrace, Taps};
pub use io::{Format, Grid, Loaded, Macrocell, Pattern};
pub use query::{EngineKind, Fingerprint, Memory, Races, Rect, Stats, StepReport, TileSummary};
pub use rule::{Neighbourhood, Network, Pos, Rule};
pub use sched::{Controller, Regime};
pub use tile::{TileId, NONE};
pub use tuning::{PlainCells, Racers, Tuning};
pub use universe::{Config, Core, Engines, Interrupt, Root, Snapshot, Universe, CHASE_SLICE};

#[cfg(feature = "gpu")]
pub use gpu::{
  frames::{frame_wgsl, FrameLayout, FrameStore, GpuFrame},
  GpuContext, GpuCore, GpuView, KernelCache,
};
