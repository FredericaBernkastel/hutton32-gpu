//! The host recursion: HashLife with base tiles stored as bit-planes, evaluated level-synchronously
//! (paper Algorithm 2): one batch of distinct nodes per level and wave, so every counter below is
//! the size of a batch the GPU processes in one dispatch. A port of the harness engine
//! (`research/src/hl.rs`) that interns tiles and nodes in the same order, so its IDs equal the
//! harness's, with the brute force of a wave run on an atlas by the rule's network.
//!
//! Conventions:
//!
//! * a level-`l` node is a square of side `2^l` cells; a level-`a` node is a base tile stored as
//!   bit-planes ([`TileGeom`]), a level-`l > a` node is four level-`(l-1)` IDs `[nw, ne, sw, se]`;
//!   every level has its own ID space, and tile 0 is the empty tile;
//! * `RESULT(node at level l)` is the centred level-`(l-1)` node advanced `2^min(l-2, k)`
//!   generations, where `k` is the step's log2 ([`Engine::set_step`]);
//! * a missed window of a level up to the floor (`a + 1` by default) is brute-forced.

use std::sync::{
  atomic::{AtomicBool, AtomicU64, Ordering},
  Arc,
};

use rustc_hash::FxHashMap;

use super::leaf::{Leaf, PlaneGrid};
use crate::{
  blocks::{row_into, Palette, Sums},
  io::{Grid, Macrocell, McNode},
  rule::Rule,
  tile::{tile_hash, TileGeom, NONE},
};

/// What the host recursion is doing right now, for a sampling thread (feature `prof`): 0 the
/// recursion itself, 1 reading a node's result, 2 reading children, 3 a node probe, 4 the window
/// kernel, 5 a tile probe, 6 the atlas path.
#[cfg(feature = "prof")]
pub static PHASE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

macro_rules! phase {
  ($n:expr) => {
    #[cfg(feature = "prof")]
    PHASE.store($n, Ordering::Relaxed);
  };
}

/// Counters of one level of the recursion.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct LevelStats {
  /// RESULT requests before per-wave deduplication
  pub windows: u64,
  /// find-or-insert probes into this level's node table
  pub finds: u64,
  /// probes that created a new node
  pub inserts: u64,
  /// RESULT requests after per-wave deduplication (batch elements probed for a result)
  pub requests: u64,
  /// requests that were not memoized (batch elements that needed work)
  pub misses: u64,
  /// batches (waves) issued at this level
  pub waves: u64,
  /// waves with at least one miss
  pub waves_with_miss: u64,
  /// the largest miss batch
  pub max_miss_batch: u64,
}

impl LevelStats {
  /// `self - earlier`, with the maximum kept.
  pub fn since(&self, earlier: &LevelStats) -> LevelStats {
    LevelStats {
      windows: self.windows - earlier.windows,
      finds: self.finds - earlier.finds,
      inserts: self.inserts - earlier.inserts,
      requests: self.requests - earlier.requests,
      misses: self.misses - earlier.misses,
      waves: self.waves - earlier.waves,
      waves_with_miss: self.waves_with_miss - earlier.waves_with_miss,
      max_miss_batch: self.max_miss_batch,
    }
  }
}

/// A node: its four children, its memoized RESULT (`NONE` until computed) and its population,
/// counted on first use. Half a cache line, so that a node's children and its result come with one
/// miss.
///
/// A node has two results, of which the recursion uses one at a time: the full one (its centre
/// `2^(l-2)` generations on, the same under every step) and the slow one (its centre one step on,
/// where the step is shorter than that). `res` holds the full one and `slow` the slow one, with the
/// step it is for ([`slow_pack`]); a level up to `k + 2` asks for the first and a level above for
/// the second, so that a change of the step ([`Engine::set_step`]), a single generation between
/// two long runs for one, drops no full result and goes over no node.
#[repr(C)]
#[derive(Debug)]
pub struct Node {
  pub ch: [u32; 4],
  /// the full result (a level up to `k + 2`'s own natural step), whatever the engine's step is
  pub res: u32,
  /// the slow result, for the one step it carries in its top bits ([`slow_pack`]): a level above
  /// `k + 2` asks for results of the step `2^k` only
  pub slow: u32,
  pop: AtomicU64,
}

const POP_UNKNOWN: u64 = u64::MAX;

/// The colour sums of nodes for one palette, by `level << 32 | id`; the IDs are of the engine's
/// current reclaim epoch.
#[derive(Default)]
struct ColourMemo {
  pal: Option<Palette>,
  nodes: FxHashMap<u64, [f32; 3]>,
}

/// Nodes whose colour sums [`ColourMemo`] keeps before it starts again.
const COLOUR_MEMO_MAX: usize = 1 << 22;

/// The blocks of a zoomed-out view: `w × h` blocks of `2^lb` cells a side from block `(bx0, by0)`.
struct Blocks {
  bx0: i64,
  by0: i64,
  lb: usize,
  w: usize,
  h: usize,
}

/// Bits of a slow result's word that hold the result's ID; the six above hold the step's log2
/// plus one, so that a change of step invalidates every level's slow results without a look at
/// them. (A result node whose ID does not fit is not memoized as a slow result: it is made again.)
pub(super) const SLOW_ID_BITS: u32 = 26;
pub(super) const SLOW_ID_MASK: u32 = (1 << SLOW_ID_BITS) - 1;

/// The word that memoizes the slow result `id` of the step `2^k`: `NONE` when it does not fit.
#[inline(always)]
pub(super) fn slow_pack(k: usize, id: u32) -> u32 {
  // (the last two values of the ID's range are not used: with the largest step they would be
  // `NONE` and the parallel recursion's busy mark)
  if id < SLOW_ID_MASK - 1 {
    (k as u32 + 1) << SLOW_ID_BITS | id
  } else {
    NONE
  }
}

/// The slow result a word holds for the step `2^k`, `NONE` if it holds none or one of another step.
#[inline(always)]
pub(super) fn slow_unpack(w: u32, k: usize) -> u32 {
  // (`NONE` and the parallel recursion's busy mark have the largest step's tag and the two largest
  // IDs of the range, which no memoized result has)
  let d = w ^ ((k as u32 + 1) << SLOW_ID_BITS);
  if d < SLOW_ID_MASK - 1 {
    d
  } else {
    NONE
  }
}

impl Node {
  pub(super) fn new(ch: [u32; 4]) -> Node {
    Node { ch, res: NONE, slow: NONE, pop: AtomicU64::new(POP_UNKNOWN) }
  }
}

impl Clone for Node {
  fn clone(&self) -> Node {
    Node { ch: self.ch, res: self.res, slow: self.slow, pop: AtomicU64::new(self.pop.load(Ordering::Relaxed)) }
  }
}

#[inline(always)]
pub(super) fn node_hash(ch: [u32; 4]) -> u64 {
  let x = ch[0] as u64 | (ch[1] as u64) << 32;
  let y = ch[2] as u64 | (ch[3] as u64) << 32;
  (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ y).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
}

/// The nodes of one level and the table that finds a node by its children: open addressing with
/// linear probing, at most half full. A slot holds a node's ID and 32 bits of its hash, so that a
/// probe reads one line of the table, and the line of a node only where the hash agrees (the node
/// the caller reads next anyway).
pub struct Level {
  pub nodes: Vec<Node>,
  /// `tag << 32 | id`; the ID is `NONE` in an empty slot
  pub(super) slots: Vec<u64>,
  /// `64 - log2(slots.len())`
  pub(super) shift: u32,
  pub stats: LevelStats,
  /// bytes the level may still allocate to grow: the engine's memory limit less what it holds
  /// ([`Engine::set_memory_limit`])
  pub(super) allow: u64,
  /// a growth was refused, by the limit or by the allocator: the table runs fuller than half, and
  /// the engine gives up its step and reclaims
  pub(super) short: bool,
  /// the level grew since the engine last looked
  pub(super) grew: bool,
  /// the table and the node array at twice their size, made in parts between strides
  /// ([`super::ahead`])
  pub(super) table_ahead: Option<Box<super::ahead::TableAhead>>,
  pub(super) nodes_ahead: Option<Box<super::ahead::NodesAhead>>,
}

impl Default for Level {
  fn default() -> Level {
    Level { nodes: Vec::new(), slots: Vec::new(), shift: 0, stats: LevelStats::default(), allow: u64::MAX, short: false, grew: false, table_ahead: None, nodes_ahead: None }
  }
}

/// Bytes of one node in a level's node array.
pub(super) const NODE_BYTES: u64 = std::mem::size_of::<Node>() as u64;
/// Growth below this many bytes is never refused: a small table may always start.
const SMALL_GROWTH: u64 = 1 << 16;

pub(super) const EMPTY_SLOT: u64 = u64::MAX;

#[inline(always)]
pub(super) fn slot_tag(hash: u64) -> u64 {
  hash << 32
}

impl Level {
  /// Nodes of the level.
  #[inline]
  pub fn len(&self) -> usize {
    self.nodes.len()
  }
  pub fn is_empty(&self) -> bool {
    self.nodes.is_empty()
  }
  /// Nodes with a memoized full RESULT.
  pub fn results(&self) -> usize {
    self.nodes.iter().filter(|n| n.res != NONE).count()
  }
  /// Nodes with a memoized slow RESULT of the step `2^k`.
  pub fn slow_results(&self, k: usize) -> usize {
    self.nodes.iter().filter(|n| slow_unpack(n.slow, k) != NONE).count()
  }
  /// Drop the results of both kinds.
  pub fn clear_results(&mut self) {
    for n in self.nodes.iter_mut() {
      n.res = NONE;
      n.slow = NONE;
    }
  }
  /// Nodes with a slow result of any step.
  pub fn resting(&self) -> usize {
    self.nodes.iter().filter(|n| n.slow != NONE).count()
  }
  pub fn memory_bytes(&self) -> u64 {
    (self.nodes.capacity() * std::mem::size_of::<Node>() + self.slots.len() * 8) as u64 + self.ahead_bytes()
  }

  /// The table as it lies in memory, for figures and diagnostics: per slot `None` if it is empty,
  /// else how many slots past its home (the slot its hash points at) the node in it lies.
  pub fn slot_displacements(&self) -> Vec<Option<u32>> {
    let n = self.slots.len();
    let home = |id: u32| (node_hash(self.nodes[id as usize].ch) >> self.shift) as usize;
    self.slots.iter().enumerate().map(|(i, &s)| if s as u32 == NONE { None } else { Some(((i + n - home(s as u32)) & (n - 1)) as u32) }).collect()
  }

  /// The node an entry of the table names.
  #[inline(always)]
  fn named(&self, id: u32) -> &Node {
    debug_assert!((id as usize) < self.nodes.len());
    // SAFETY: the table holds no ID but those of this level's nodes: an entry is written when its
    // node is pushed, and the table is rebuilt whenever nodes are removed or renumbered
    unsafe { self.nodes.get_unchecked(id as usize) }
  }

  /// The node with these children, if it exists.
  #[inline]
  pub fn find(&self, ch: [u32; 4]) -> Option<u32> {
    if self.slots.is_empty() {
      return None;
    }
    let mask = self.slots.len() - 1;
    let hash = node_hash(ch);
    let tag = slot_tag(hash);
    let mut h = (hash >> self.shift) as usize;
    loop {
      // (`h & mask` lies in a table that is not empty, which the compiler sees: no check is left)
      let s = self.slots[h & mask];
      if s as u32 == NONE {
        return None;
      }
      if s & !0xFFFF_FFFF == tag && self.named(s as u32).ch == ch {
        return Some(s as u32);
      }
      h = (h + 1) & mask;
    }
  }

  /// Ask the cache for the table line a lookup of `ch` starts at.
  #[inline(always)]
  pub fn prefetch(&self, ch: [u32; 4]) {
    self.prefetch_hash(node_hash(ch));
  }

  /// [`Level::prefetch`] of a key whose hash is at hand; returns the hash for the lookup.
  #[inline(always)]
  fn prefetch_hash(&self, hash: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if let Some(slot) = self.slots.get((hash >> self.shift) as usize) {
      // SAFETY: every x86-64 CPU has SSE, which is all the instruction asks for; it reads nothing
      unsafe { std::arch::x86_64::_mm_prefetch(slot as *const u64 as *const i8, std::arch::x86_64::_MM_HINT_T0) };
    }
    hash
  }

  /// Find or insert; the flag tells a new node.
  #[inline]
  fn find_or_insert(&mut self, ch: [u32; 4]) -> (u32, bool) {
    self.find_or_insert_hashed(ch, node_hash(ch))
  }

  /// [`Level::find_or_insert`] with the key's hash at hand.
  #[inline(always)]
  fn find_or_insert_hashed(&mut self, ch: [u32; 4], hash: u64) -> (u32, bool) {
    if !self.slots.is_empty() {
      let mask = self.slots.len() - 1;
      let tag = slot_tag(hash);
      let mut h = (hash >> self.shift) as usize;
      loop {
        // (as in `find`)
        let s = self.slots[h & mask];
        if s as u32 == NONE {
          break;
        }
        if s & !0xFFFF_FFFF == tag && self.named(s as u32).ch == ch {
          return (s as u32, false);
        }
        h = (h + 1) & mask;
      }
      if (self.nodes.len() + 1) * 2 <= self.slots.len() && self.nodes.len() < self.nodes.capacity() {
        let id = self.nodes.len() as u32;
        self.nodes.push(Node::new(ch));
        self.slots[h & mask] = tag | id as u64;
        return (id, true);
      }
    }
    (self.push(ch), true)
  }

  /// Room for `extra` more nodes without anything moving: in the node array, and in a table that
  /// stays at most half full with them. `false` when the limit or the allocator refuses it (the
  /// level is then `short`).
  pub(super) fn reserve(&mut self, extra: usize) -> bool {
    let (len, cap) = (self.nodes.len(), self.nodes.capacity());
    let want = len + extra;
    if want > cap {
      let target = want.max(2 * cap);
      if !self.may((target - cap) as u64 * NODE_BYTES) || self.nodes.try_reserve_exact(target - len).is_err() {
        self.short = true;
        return false;
      }
      self.grew = true;
    }
    while self.slots.len() < 2 * want {
      if !self.try_grow() {
        self.short = true;
        return false;
      }
    }
    true
  }

  #[inline]
  fn may(&self, bytes: u64) -> bool {
    bytes <= self.allow || bytes <= SMALL_GROWTH
  }

  /// Append a node that is known to be new.
  pub(crate) fn push(&mut self, ch: [u32; 4]) -> u32 {
    if (self.nodes.len() + 1) * 2 > self.slots.len() && !self.try_grow() {
      // no room to grow: the table runs fuller than half (linear probing still finds every node)
      // for the few nodes the recursion makes before it sees `short`, gives up and reclaims
      self.short = true;
      assert!(!self.slots.is_empty() && (self.nodes.len() + 1) * 8 <= self.slots.len() * 7, "out of memory: a table of the memo engine cannot grow");
    }
    if self.nodes.len() == self.nodes.capacity() {
      self.more_nodes();
    }
    let id = self.nodes.len() as u32;
    assert!(id != NONE, "a level holds at most 2^32 - 1 nodes");
    self.nodes.push(Node::new(ch));
    self.place(id);
    id
  }

  #[inline]
  fn place(&mut self, id: u32) {
    let mask = self.slots.len() - 1;
    let hash = node_hash(self.nodes[id as usize].ch);
    let mut h = (hash >> self.shift) as usize;
    while self.slots[h] as u32 != NONE {
      h = (h + 1) & mask;
    }
    self.slots[h] = slot_tag(hash) | id as u64;
  }

  /// A larger table, unless the engine's limit or the allocator refuses it. A failed allocation
  /// used to abort the process; now the recursion gives up its step instead.
  fn try_grow(&mut self) -> bool {
    // four times while small: the first levels of a pattern fill fast
    let n = if self.slots.is_empty() { 64 } else if self.slots.len() < 1 << 16 { self.slots.len() * 4 } else { self.slots.len() * 2 };
    if !self.may(n as u64 * 8) {
      return false;
    }
    // (what was made ahead for this doubling, in parts, was not ready in time)
    self.drop_table_ahead();
    let mut slots = Vec::new();
    if slots.try_reserve_exact(n).is_err() {
      return false;
    }
    slots.resize(n, EMPTY_SLOT);
    self.slots = slots;
    self.shift = 64 - n.trailing_zeros();
    for id in 0..self.nodes.len() as u32 {
      self.place(id);
    }
    self.grew = true;
    true
  }

  /// A full node array: twice the room if the limit and the allocator allow it, else a sliver for
  /// the nodes made before the recursion stops (the level is then `short`).
  #[cold]
  fn more_nodes(&mut self) {
    let more = self.nodes.capacity().max(64);
    if self.may(more as u64 * NODE_BYTES) && self.nodes.try_reserve_exact(more).is_ok() {
      self.grew = true;
      return;
    }
    self.short = true;
    const SLIVER: usize = 1 << 12;
    if self.nodes.try_reserve_exact(SLIVER).is_err() {
      std::alloc::handle_alloc_error(std::alloc::Layout::array::<Node>(SLIVER).unwrap());
    }
    self.grew = true;
  }
}

/// Counters of the engine as a whole.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct EngineStats {
  /// floor windows (level `a + 1`) brute-forced
  pub brute_calls: u64,
  /// cell evaluations of those windows when each generation steps only the cells still exact (the
  /// harness's count)
  pub brute_cell_evals: u64,
  pub tile_finds: u64,
  pub tile_inserts: u64,
  /// base tiles gathered to expand windows into cells
  pub expand_tiles: u64,
  /// cell-updates of the atlases stepped, whole atlases every generation
  pub atlas_cell_updates: u64,
  pub atlases: u64,
  /// region-level windows whose result came from a block of plain cells
  pub block_windows: u64,
}

/// What happened to one RESULT request (reported to a [`FloorPolicy`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
  Hit,
  /// missed; resolved through thirteen requests one level down
  Descend,
  /// missed; the window was brute-forced
  Brute,
}

/// Decides, per place, how deep a missed window may be subdivided before it is brute-forced.
/// `floor(..) = f` means: a missed window of level `l <= f + 1` is brute-forced, a larger one is
/// subdivided. Coordinates are the window centre in cells.
pub trait FloorPolicy {
  fn floor(&mut self, cx: i64, cy: i64, l: usize) -> usize;
  fn record(&mut self, cx: i64, cy: i64, l: usize, o: Outcome);
  /// The same request with the window's node, for policies that track who computed what.
  fn record_node(&mut self, _l: usize, _id: u32, _cx: i64, _cy: i64, _o: Outcome) {}
  /// Regions stepped together as plain cells before the step: their cells after the step.
  fn block(&self) -> Option<&Block> {
    None
  }
}

/// Plain cells stepped as one block over a mask of regions: the cells of `grid` (corner at
/// `(x0, y0)`) after the step are exact inside the regions of `regions` (regions of side `2^rl`, the
/// ones in plain cells, which share their halos); the recursion takes the result of a window of
/// level `level` whose centre lies inside them from here instead of computing it.
#[derive(Clone, Debug)]
pub struct Block {
  pub grid: PlaneGrid,
  pub x0: i64,
  pub y0: i64,
  pub level: usize,
  pub rl: usize,
  pub regions: rustc_hash::FxHashSet<(i64, i64)>,
}

impl Block {
  /// Whether every cell of the square `[x, x + s)²` lies in a region of the block.
  pub fn covers(&self, x: i64, y: i64, s: i64) -> bool {
    let rl = self.rl;
    let (rx0, ry0, rx1, ry1) = (x >> rl, y >> rl, (x + s - 1) >> rl, (y + s - 1) >> rl);
    (ry0..=ry1).all(|ry| (rx0..=rx1).all(|rx| self.regions.contains(&(rx, ry))))
  }
}

/// A floor policy that brute-forces at level `f + 1` everywhere.
pub struct UniformFloor(pub usize);
impl FloorPolicy for UniformFloor {
  fn floor(&mut self, _: i64, _: i64, _: usize) -> usize {
    self.0
  }
  fn record(&mut self, _: i64, _: i64, _: usize, _: Outcome) {}
}

/// A side of a bounding box.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Side {
  Left,
  Right,
  Top,
  Bottom,
}

/// The brute-forced windows of one wave, kept when waves are logged.
#[derive(Clone, Debug)]
pub struct BruteWave {
  /// index of the wave in the wave log
  pub wave: u32,
  pub level: u32,
  /// node IDs of the missed windows, in the order their results were interned
  pub ids: Vec<u32>,
}

/// The host recursion.
pub struct Engine {
  pub a: usize,
  pub geom: TileGeom,
  step_log2: usize,
  /// misses of windows up to this level are brute-forced (`a + 1`: the rule's floor)
  floor: usize,
  rule: Rule,
  leaf: Leaf,
  /// the tile store: tile `t` is `tiles[t * W..(t + 1) * W]`
  pub(super) tiles: Vec<u32>,
  pub(super) tile_pop: Vec<u32>,
  pub(super) tile_slots: Vec<u32>,
  /// the tile store's table and arrays at twice their size, made in parts between strides
  /// ([`super::ahead`])
  pub(super) tile_table_ahead: Option<Box<super::ahead::TileTableAhead>>,
  pub(super) tile_arrays_ahead: Option<Box<super::ahead::TileArraysAhead>>,
  /// `levels[l]` for `l > a`; lower indices are unused
  pub levels: Vec<Level>,
  /// the nodes the last steps took the results of (the root with its padding, level and ID): a
  /// reclaim that keeps results keeps what those steps made as well ([`super::reclaim::Job`]),
  /// which the next steps mostly ask for again
  pub(crate) last_steps: Vec<(usize, u32)>,
  empty: Vec<u32>,
  pub stats: EngineStats,
  /// brute-forced windows per level, and their cell-updates (whole windows every generation)
  pub brute_win: Vec<u64>,
  pub brute_win_evals: Vec<u64>,
  /// When set, `solve` records every wave as `[level, distinct requests, misses, parent]`, where
  /// `parent` is the index of the wave whose misses asked for this one (`NONE` at the top), and
  /// the windows of every brute-force wave in `brute_waves`.
  pub wave_log: Option<Vec<[u32; 4]>>,
  pub brute_waves: Vec<BruteWave>,
  wave_parent: u32,
  atlas: PlaneGrid,
  atlas_tmp: PlaneGrid,
  pub prof_ns: [u64; 4],
  /// nodes created since the engine or its last reclaim
  node_count: u64,
  /// the reclaims the engine has had: what a reclaim in parts began with is stale after another
  reclaims: u64,
  /// the colour sums of nodes ([`Engine::colours`])
  colour_memo: ColourMemo,
  /// the depth-first recursion gives up a step once `node_count` passes this ([`Engine::set_node_budget`])
  node_budget: u64,
  /// bytes the engine may hold ([`Engine::set_memory_limit`])
  mem_limit: u64,
  /// a table could not grow since the last reclaim: the depth-first recursion gives up its step
  pub(super) short: bool,
  /// the least room a step on threads reserves per level (tests lower it to run out of room)
  pub(super) par_room: usize,
  /// the words of a tile a window kernel writes
  out_tile: Vec<u32>,
  /// the floor window cell by cell, for rules without a network on base tiles up to 8×8 cells
  pub(super) cell_win: Option<super::cellwin::CellWin>,
  /// set by another thread to make the depth-first recursion give up its step
  cancel: Option<Arc<AtomicBool>>,
  /// the floor window in registers, where the rule and the CPU have it
  #[cfg(target_arch = "x86_64")]
  pub(super) win: Option<super::win::Win>,
}

/// Cells in the largest atlas stepped at once.
const ATLAS_CELLS: usize = 1 << 22;
/// The widest atlas row, in cells.
const ATLAS_WIDTH: usize = 1024;

impl Engine {
  /// An engine for `rule` with base tiles of side `2^a` and steps of `2^k` generations.
  /// The recursion's floor windows look the LUT up where it has at most `n` entries, the tree past
  /// that (`Tuning::lookups.floor_lut`).
  pub fn set_floor_lut(&mut self, n: usize) {
    if let Some(w) = self.cell_win.as_mut() {
      w.set_lut_max(n);
    }
  }

  pub fn new(rule: &Rule, a: usize, k: usize) -> Engine {
    assert!((1..=6).contains(&a), "base tiles of 2x2 to 64x64 cells");
    assert!(!rule.alternates() || a >= 2, "an alternating B0 rule needs base tiles of at least 4x4 cells");
    let geom = TileGeom::new(a as u32, rule.planes());
    let mut e = Engine {
      a,
      geom,
      step_log2: k,
      floor: a + 1,
      rule: rule.clone(),
      leaf: Leaf::new(rule),
      tiles: Vec::new(),
      tile_pop: Vec::new(),
      tile_slots: vec![NONE; 1024],
      tile_table_ahead: None,
      tile_arrays_ahead: None,
      levels: Vec::new(),
      last_steps: Vec::new(),
      empty: Vec::new(),
      stats: EngineStats::default(),
      brute_win: Vec::new(),
      brute_win_evals: Vec::new(),
      wave_log: None,
      brute_waves: Vec::new(),
      wave_parent: NONE,
      atlas: PlaneGrid::new(rule.planes() as usize, 64, 1),
      atlas_tmp: PlaneGrid::new(rule.planes() as usize, 64, 1),
      prof_ns: [0; 4],
      node_count: 0,
      reclaims: 0,
      colour_memo: ColourMemo::default(),
      node_budget: u64::MAX,
      mem_limit: u64::MAX,
      short: false,
      cancel: None,
      out_tile: vec![0; geom.words()],
      par_room: 1 << 17,
      cell_win: if rule.network().is_none() || a < 3 { super::cellwin::CellWin::new(rule, &geom) } else { None },
      #[cfg(target_arch = "x86_64")]
      win: super::win::Win::new(rule, &geom),
    };
    for _ in 0..=a {
      e.levels.push(Level::default());
    }
    let z = e.tile(&vec![0u32; geom.words()]);
    debug_assert_eq!(z, 0);
    e.empty = vec![NONE; a];
    e.empty.push(z);
    e
  }

  pub fn rule(&self) -> &Rule {
    &self.rule
  }
  pub fn step_log2(&self) -> usize {
    self.step_log2
  }
  /// How many times the engine has reclaimed: the IDs of before are not those of after.
  pub fn reclaim_epoch(&self) -> u64 {
    self.reclaims
  }
  pub(crate) fn count_reclaim(&mut self) {
    self.reclaims += 1;
    self.colour_memo = ColourMemo::default();
    // (their IDs were of before the reclaim)
    self.last_steps.clear();
    // (the tiles were renumbered: what was made ahead for the old store is of no use)
    self.drop_tiles_ahead(true, true);
  }
  /// Change the step to `2^k` generations. A level up to `k + 2` asks for full results, a level
  /// above for slow ones, which are results of this step only: a slow result is memoized with the
  /// step it is for ([`slow_pack`]), so that the change of step is no more than this assignment,
  /// whatever the memo holds. Full results are never dropped, and a slow result comes back into
  /// use when its step is the step again: a universe run in long steps, stepped a generation at a
  /// time and run on finds what it learned, and so does one that alternates between two steps.
  pub fn set_step(&mut self, k: usize) {
    self.step_log2 = k;
  }
  pub fn floor(&self) -> usize {
    self.floor
  }
  /// Brute-force missed windows up to level `f` (at least `a + 1`). Memoized results stay valid:
  /// the floor changes how a result is computed, not what it is.
  pub fn set_floor(&mut self, f: usize) {
    self.floor = f.max(self.a + 1);
  }
  /// Drop every memoized result.
  pub fn clear_results(&mut self) {
    for lv in self.levels.iter_mut() {
      lv.clear_results();
    }
  }
  pub fn reset_stats(&mut self) {
    for lv in self.levels.iter_mut() {
      lv.stats = LevelStats::default();
    }
    self.stats = EngineStats::default();
    self.brute_win.clear();
    self.brute_win_evals.clear();
  }

  fn level(&mut self, l: usize) -> &mut Level {
    while self.levels.len() <= l {
      let allow = self.mem_limit.saturating_sub(self.memory_bytes());
      self.levels.push(Level { allow, ..Level::default() });
    }
    &mut self.levels[l]
  }

  // ---- tiles ----------------------------------------------------------------------------------

  pub fn num_tiles(&self) -> usize {
    self.tile_pop.len()
  }
  /// The bit-plane words of tile `id`.
  #[inline]
  pub fn tile_words(&self, id: u32) -> &[u32] {
    let w = self.geom.words();
    &self.tiles[id as usize * w..(id as usize + 1) * w]
  }
  /// The cells of tile `id`, row-major.
  pub fn tile_cells(&self, id: u32) -> Vec<u8> {
    self.geom.unpack(self.tile_words(id))
  }
  pub fn tile_population(&self, id: u32) -> u32 {
    self.tile_pop[id as usize]
  }
  /// The whole tile store, `geom.words()` words per tile.
  pub fn tile_store(&self) -> &[u32] {
    &self.tiles
  }

  /// Intern a base tile by content.
  pub fn tile(&mut self, words: &[u32]) -> u32 {
    let w = self.geom.words();
    debug_assert_eq!(words.len(), w);
    self.stats.tile_finds += 1;
    phase!(5);
    let mask = self.tile_slots.len() - 1;
    let mut h = tile_hash(words) as usize & mask;
    loop {
      let id = self.tile_slots[h];
      if id == NONE {
        break;
      }
      if &self.tiles[id as usize * w..(id as usize + 1) * w] == words {
        phase!(0);
        return id;
      }
      h = (h + 1) & mask;
    }
    phase!(0);
    let id = self.num_tiles() as u32;
    if self.tiles.len() + w > self.tiles.capacity() || self.tile_pop.len() == self.tile_pop.capacity() {
      self.more_tiles();
    }
    self.tiles.extend_from_slice(words);
    let wpp = self.geom.wpp;
    let mut pop = 0u32;
    for j in 0..wpp {
      let mut or = 0u32;
      for k in 0..self.geom.planes as usize {
        or |= words[k * wpp + j];
      }
      pop += or.count_ones();
    }
    self.tile_pop.push(pop);
    self.tile_slots[h] = id;
    self.stats.tile_inserts += 1;
    if self.num_tiles() * 2 > self.tile_slots.len() && !self.rehash_tiles(self.tile_slots.len() * 2) {
      // as a level's table: fuller than half until the recursion stops and reclaims
      self.short = true;
      assert!((self.num_tiles() + 1) * 8 <= self.tile_slots.len() * 7, "out of memory: the tile store of the memo engine cannot grow");
    }
    id
  }

  /// A full tile store: twice the room within the limit, else a sliver (and `short`).
  #[cold]
  fn more_tiles(&mut self) {
    let w = self.geom.words();
    let more = (self.tile_pop.capacity()).max(1024);
    let bytes = (more * (w + 1) * 4) as u64;
    if (bytes <= self.mem_limit.saturating_sub(self.memory_bytes()) || bytes <= SMALL_GROWTH)
      && self.tiles.try_reserve_exact(more * w).is_ok()
      && self.tile_pop.try_reserve_exact(more).is_ok()
    {
      return;
    }
    self.short = true;
    if self.tiles.try_reserve_exact(4096 * w).is_err() || self.tile_pop.try_reserve_exact(4096).is_err() {
      std::alloc::handle_alloc_error(std::alloc::Layout::array::<u32>(4096 * w).unwrap());
    }
  }

  /// The tile table at `slots` slots; `false`, and the table unchanged, when the limit or the
  /// allocator refuses it.
  pub(super) fn rehash_tiles(&mut self, slots: usize) -> bool {
    let w = self.geom.words();
    let bytes = (slots * 4) as u64;
    if bytes > self.mem_limit.saturating_sub(self.memory_bytes()) && bytes > SMALL_GROWTH {
      return false;
    }
    let mut table = Vec::new();
    if table.try_reserve_exact(slots).is_err() {
      return false;
    }
    self.drop_tiles_ahead(true, false);
    table.resize(slots, NONE);
    self.tile_slots = table;
    let mask = slots - 1;
    for id in 0..self.num_tiles() {
      let mut h = tile_hash(&self.tiles[id * w..(id + 1) * w]) as usize & mask;
      while self.tile_slots[h] != NONE {
        h = (h + 1) & mask;
      }
      self.tile_slots[h] = id as u32;
    }
    true
  }

  /// Intern a base tile given as `side * side` cells.
  pub fn tile_from_cells(&mut self, cells: &[u8]) -> u32 {
    let words = self.geom.pack(cells);
    self.tile(&words)
  }

  // ---- nodes ----------------------------------------------------------------------------------

  /// Find-or-insert a node at level `l > a`.
  #[inline]
  pub fn intern(&mut self, l: usize, ch: [u32; 4]) -> u32 {
    debug_assert!(l > self.a);
    if self.levels.len() <= l {
      self.level(l);
    }
    let lv = &mut self.levels[l];
    lv.stats.finds += 1;
    phase!(3);
    let (id, new) = lv.find_or_insert(ch);
    phase!(0);
    lv.stats.inserts += new as u64;
    let look = lv.grew || (lv.short && !self.short);
    self.node_count += new as u64;
    if look {
      self.after_growth(l);
    }
    id
  }

  /// The node `(l, ch)` if it exists; never creates one.
  pub fn find(&self, l: usize, ch: [u32; 4]) -> Option<u32> {
    self.levels.get(l)?.find(ch)
  }

  /// The empty node of level `l` (created on first use, as the harness does).
  pub fn empty(&mut self, l: usize) -> u32 {
    while self.empty.len() <= l {
      let below = *self.empty.last().unwrap();
      let lv = self.empty.len();
      let id = self.intern(lv, [below; 4]);
      self.empty.push(id);
    }
    self.empty[l]
  }
  /// The empty node of every level created so far (`NONE` below the base tile).
  pub fn empty_ids(&self) -> &[u32] {
    &self.empty
  }
  pub(crate) fn into_tile_parts(self) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    (self.tiles, self.tile_pop, self.tile_slots)
  }
  pub(crate) fn remap_empty(&mut self, map: &super::reclaim::Remap) {
    for l in self.a + 1..self.empty.len() {
      if self.empty[l] != NONE {
        self.empty[l] = map.get(l, self.empty[l]).unwrap_or(NONE);
      }
    }
  }
  /// Is `id` the empty node of level `l`? Never creates a node.
  #[inline]
  pub fn is_empty(&self, l: usize, id: u32) -> bool {
    if l == self.a {
      return id == 0;
    }
    match self.empty.get(l) {
      Some(&z) => z == id,
      None => self.population(l, id) == 0,
    }
  }
  #[inline]
  pub fn ch(&self, l: usize, id: u32) -> [u32; 4] {
    self.levels[l].nodes[id as usize].ch
  }
  /// The node `(l, id)` for the recursion's own IDs: the one place the recursion reads a node
  /// without a check.
  #[inline(always)]
  fn node_fast(&self, l: usize, id: u32) -> &Node {
    debug_assert!(l < self.levels.len() && (id as usize) < self.levels[l].nodes.len());
    // SAFETY: the recursion follows IDs it read from nodes of the level above or got from
    // interning at this level, and no node is removed while it runs; the IDs it is entered with
    // are checked where it is entered ([`Engine::result_fast`])
    unsafe { self.levels.get_unchecked(l).nodes.get_unchecked(id as usize) }
  }
  /// [`Engine::ch`] for the recursion's own IDs.
  #[inline(always)]
  fn ch_fast(&self, l: usize, id: u32) -> [u32; 4] {
    self.node_fast(l, id).ch
  }
  /// Level `l` for the recursion's own levels, to write to (a function of the levels alone, so
  /// that the engine's other fields stay free beside it).
  #[inline(always)]
  fn level_fast(levels: &mut [Level], l: usize) -> &mut Level {
    debug_assert!(l < levels.len());
    // SAFETY: the recursion interns and memoizes between the base level and the level of the
    // root it was entered with, which exists ([`Engine::result_fast`] checks it)
    unsafe { levels.get_unchecked_mut(l) }
  }
  #[inline]
  pub fn result(&self, l: usize, id: u32) -> u32 {
    self.node_result(l, &self.levels[l].nodes[id as usize])
  }
  /// The memoized RESULT of the level-`l` node `n` for the step: the full one where the level asks
  /// for full results, the slow one of this step above.
  #[inline(always)]
  pub fn node_result(&self, l: usize, n: &Node) -> u32 {
    if l - 2 <= self.step_log2 {
      n.res
    } else {
      slow_unpack(n.slow, self.step_log2)
    }
  }
  /// Memoize `r` as the RESULT of node `(l, id)` for the step.
  #[inline(always)]
  fn memoize(&mut self, l: usize, id: u32, r: u32) {
    let (full, k) = (l - 2 <= self.step_log2, self.step_log2);
    let n = &mut self.levels[l].nodes[id as usize];
    if full {
      n.res = r;
    } else {
      n.slow = slow_pack(k, r);
    }
  }
  /// Nodes of level `l` with a memoized RESULT for the step.
  pub fn results_at(&self, l: usize) -> usize {
    self.levels[l].nodes.iter().filter(|n| self.node_result(l, n) != NONE).count()
  }
  /// Live cells of node `id` at level `l` (a tile at `l == a`); counted on first use and kept.
  pub fn population(&self, l: usize, id: u32) -> u64 {
    if l == self.a {
      return self.tile_pop[id as usize] as u64;
    }
    let n = &self.levels[l].nodes[id as usize];
    let p = n.pop.load(Ordering::Relaxed);
    if p != POP_UNKNOWN {
      return p;
    }
    let ch = n.ch;
    let p = ch.iter().map(|&c| self.population(l - 1, c)).sum();
    n.pop.store(p, Ordering::Relaxed);
    p
  }
  pub fn total_nodes(&self) -> usize {
    self.levels.iter().map(|l| l.nodes.len()).sum::<usize>() + self.num_tiles()
  }
  /// Bytes held by tiles, nodes, results and node tables (an estimate for the tables).
  pub fn memory_bytes(&self) -> u64 {
    let tiles = (self.tiles.len() * 4 + self.tile_pop.len() * 4 + self.tile_slots.len() * 4) as u64 + self.tiles_ahead_bytes();
    let nodes: u64 = self.levels.iter().map(|l| l.memory_bytes()).sum();
    tiles + nodes
  }

  // ---- brute force on an atlas ------------------------------------------------------------------

  /// Copy the cells of node `(l, id)` into `g` with its top-left corner at `(x, y)`.
  fn blit_node(&self, g: &mut PlaneGrid, l: usize, id: u32, x: usize, y: usize) {
    if self.is_empty(l, id) {
      return;
    }
    if l == self.a {
      g.blit_tile(&self.geom, self.tile_words(id), x, y);
      return;
    }
    let h = 1usize << (l - 1);
    let c = self.ch(l, id);
    self.blit_node(g, l - 1, c[0], x, y);
    self.blit_node(g, l - 1, c[1], x + h, y);
    self.blit_node(g, l - 1, c[2], x, y + h);
    self.blit_node(g, l - 1, c[3], x + h, y + h);
  }

  /// Intern the level-`l` node whose cells lie in `g` at `(x, y)`, depth-first as the harness does.
  fn build_from_planes(&mut self, g: &PlaneGrid, x: usize, y: usize, l: usize, scratch: &mut Vec<u32>) -> u32 {
    if l == self.a {
      scratch.resize(self.geom.words(), 0);
      g.extract_tile(&self.geom, x, y, scratch);
      return self.tile(scratch);
    }
    let h = 1usize << (l - 1);
    let ch = [
      self.build_from_planes(g, x, y, l - 1, scratch),
      self.build_from_planes(g, x + h, y, l - 1, scratch),
      self.build_from_planes(g, x, y + h, l - 1, scratch),
      self.build_from_planes(g, x + h, y + h, l - 1, scratch),
    ];
    self.intern(l, ch)
  }

  /// Brute-force the RESULT of every window `(l, id)` of `ids`: expand them side by side into an
  /// atlas, step it `2^min(l-2, k)` generations with the rule's network, intern the centres in the
  /// order of `ids`. Windows share their borders: what leaks in from a neighbour cannot reach a
  /// centre in that many generations.
  pub fn brute_windows(&mut self, l: usize, ids: &[u32]) -> Vec<u32> {
    let a = self.a;
    let side = 1usize << l;
    let gens = 1usize << (l - 2).min(self.step_log2);
    let n = ids.len() as u64;
    if self.brute_win.len() <= l {
      self.brute_win.resize(l + 1, 0);
      self.brute_win_evals.resize(l + 1, 0);
    }
    self.brute_win[l] += n;
    self.brute_win_evals[l] += n * (side * side * gens) as u64;
    self.stats.expand_tiles += n << (2 * (l - a));
    if l == a + 1 {
      self.stats.brute_calls += n;
      let per: u64 = (0..gens).map(|g| ((side - 2 * (g + 1)) as u64).pow(2)).sum();
      self.stats.brute_cell_evals += n * per;
    }
    let per_atlas = (ATLAS_CELLS / (side * side)).max(1);
    let cols_max = (ATLAS_WIDTH / side).max(1);
    let mut out = Vec::with_capacity(ids.len());
    let mut atlas = std::mem::take(&mut self.atlas);
    let mut tmp = std::mem::take(&mut self.atlas_tmp);
    let mut scratch = Vec::new();
    for chunk in ids.chunks(per_atlas) {
      let cols = chunk.len().min(cols_max);
      let rows = chunk.len().div_ceil(cols);
      let t0 = std::time::Instant::now();
      atlas.reset(self.geom.planes as usize, cols * side, rows * side);
      for (i, &id) in chunk.iter().enumerate() {
        self.blit_node(&mut atlas, l, id, (i % cols) * side, (i / cols) * side);
      }
      let t1 = std::time::Instant::now();
      self.leaf.step(&mut atlas, &mut tmp, gens, 0);
      let t2 = std::time::Instant::now();
      self.prof_ns[0] += (t1 - t0).as_nanos() as u64;
      self.prof_ns[1] += (t2 - t1).as_nanos() as u64;
      self.stats.atlases += 1;
      self.stats.atlas_cell_updates += (atlas.width() * atlas.h * gens) as u64;
      let q = side / 4;
      for i in 0..chunk.len() {
        let (x, y) = ((i % cols) * side + q, (i / cols) * side + q);
        out.push(self.build_from_planes(&atlas, x, y, l - 1, &mut scratch));
      }
      self.prof_ns[2] += t2.elapsed().as_nanos() as u64;
    }
    self.atlas = atlas;
    self.atlas_tmp = tmp;
    out
  }

  // ---- the level-synchronous recursion ----------------------------------------------------------

  /// Ensure RESULT is memoized for every node ID in `q` (level `l`). `q` is deduplicated in place.
  /// This is one wave: everything in the miss list is independent and could run in one dispatch.
  pub fn solve(&mut self, l: usize, q: &mut Vec<u32>) {
    let asked = q.len() as u64;
    q.sort_unstable();
    q.dedup();
    if q.is_empty() {
      return;
    }
    self.levels[l].stats.windows += asked;
    let miss: Vec<u32> = q.iter().copied().filter(|&id| self.result(l, id) == NONE).collect();
    {
      let st = &mut self.levels[l].stats;
      st.waves += 1;
      st.requests += q.len() as u64;
      st.misses += miss.len() as u64;
      st.max_miss_batch = st.max_miss_batch.max(miss.len() as u64);
      if !miss.is_empty() {
        st.waves_with_miss += 1;
      }
    }
    let parent = self.wave_parent;
    let mut wave = NONE;
    if let Some(log) = self.wave_log.as_mut() {
      log.push([l as u32, q.len() as u32, miss.len() as u32, parent]);
      wave = log.len() as u32 - 1;
      self.wave_parent = wave;
    }
    if miss.is_empty() {
      self.wave_parent = parent;
      return;
    }
    let a = self.a;
    let full = l - 2 <= self.step_log2;
    if l <= self.floor || (!full && l < a + 3) {
      if self.wave_log.is_some() {
        self.brute_waves.push(BruteWave { wave, level: l as u32, ids: miss.clone() });
      }
      let r = self.brute_windows(l, &miss);
      for (&m, &r) in miss.iter().zip(&r) {
        self.memoize(l, m, r);
      }
      self.wave_parent = parent;
      return;
    }
    if full {
      // phase 1: nine overlapping level-(l-1) nodes per miss
      let mut nine: Vec<[u32; 9]> = Vec::with_capacity(miss.len());
      let mut s1: Vec<u32> = Vec::with_capacity(miss.len() * 9);
      for &m in &miss {
        let n = self.nine(l, m);
        s1.extend_from_slice(&n);
        nine.push(n);
      }
      self.solve(l - 1, &mut s1);
      // phase 2: four level-(l-1) nodes built from the nine results
      let mut four: Vec<[u32; 4]> = Vec::with_capacity(miss.len());
      let mut s2: Vec<u32> = Vec::with_capacity(miss.len() * 4);
      for n in &nine {
        let mut r = [0u32; 9];
        for i in 0..9 {
          r[i] = self.result(l - 1, n[i]);
        }
        let f = [
          self.intern(l - 1, [r[0], r[1], r[3], r[4]]),
          self.intern(l - 1, [r[1], r[2], r[4], r[5]]),
          self.intern(l - 1, [r[3], r[4], r[6], r[7]]),
          self.intern(l - 1, [r[4], r[5], r[7], r[8]]),
        ];
        s2.extend_from_slice(&f);
        four.push(f);
      }
      self.solve(l - 1, &mut s2);
      for (i, &m) in miss.iter().enumerate() {
        let f = four[i];
        let r = [self.result(l - 1, f[0]), self.result(l - 1, f[1]), self.result(l - 1, f[2]), self.result(l - 1, f[3])];
        let id = self.intern(l - 1, r);
        self.memoize(l, m, id);
      }
    } else {
      // the step is shorter than this level's natural step: nine centres (no time advance), then
      // four level-(l-1) results
      let mut four: Vec<[u32; 4]> = Vec::with_capacity(miss.len());
      let mut s: Vec<u32> = Vec::with_capacity(miss.len() * 4);
      for &m in &miss {
        let f = self.four_centres(l, m);
        s.extend_from_slice(&f);
        four.push(f);
      }
      self.solve(l - 1, &mut s);
      for (i, &m) in miss.iter().enumerate() {
        let f = four[i];
        let r = [self.result(l - 1, f[0]), self.result(l - 1, f[1]), self.result(l - 1, f[2]), self.result(l - 1, f[3])];
        let id = self.intern(l - 1, r);
        self.memoize(l, m, id);
      }
    }
    self.wave_parent = parent;
  }

  /// Find-or-insert for the recursion's own keys: the level exists, the hash is at hand. Probes
  /// are not counted here (`LevelStats::finds` counts those of the level-synchronous recursion).
  #[inline(always)]
  fn intern_hashed(&mut self, l: usize, ch: [u32; 4], hash: u64) -> u32 {
    debug_assert!(l > self.a && l < self.levels.len());
    phase!(3);
    let lv = Self::level_fast(&mut self.levels, l);
    let (id, new) = lv.find_or_insert_hashed(ch, hash);
    phase!(0);
    if new {
      lv.stats.inserts += 1;
      let look = lv.grew || (lv.short && !self.short);
      self.node_count += 1;
      if look {
        self.after_growth(l);
      }
    }
    id
  }

  /// The nine overlapping level-`(l-1)` nodes of a level-`l` node, row by row.
  #[inline]
  fn nine(&mut self, l: usize, m: u32) -> [u32; 9] {
    phase!(2);
    let [nw, ne, sw, se] = self.ch_fast(l, m);
    let (cnw, cne, csw, cse) = (self.ch_fast(l - 1, nw), self.ch_fast(l - 1, ne), self.ch_fast(l - 1, sw), self.ch_fast(l - 1, se));
    let k = [[cnw[1], cne[0], cnw[3], cne[2]], [cnw[2], cnw[3], csw[0], csw[1]], [cnw[3], cne[2], csw[1], cse[0]], [cne[2], cne[3], cse[0], cse[1]], [csw[1], cse[0], csw[3], cse[2]]];
    // the five lookups are independent: ask for their table lines together
    let lv = &self.levels[l - 1];
    let h = [lv.prefetch_hash(node_hash(k[0])), lv.prefetch_hash(node_hash(k[1])), lv.prefetch_hash(node_hash(k[2])), lv.prefetch_hash(node_hash(k[3])), lv.prefetch_hash(node_hash(k[4]))];
    phase!(0);
    let n01 = self.intern_hashed(l - 1, k[0], h[0]);
    let n10 = self.intern_hashed(l - 1, k[1], h[1]);
    let n11 = self.intern_hashed(l - 1, k[2], h[2]);
    let n12 = self.intern_hashed(l - 1, k[3], h[3]);
    let n21 = self.intern_hashed(l - 1, k[4], h[4]);
    [nw, n01, ne, n10, n11, n12, sw, n21, se]
  }

  /// The four level-`(l-1)` windows made of the nine centred level-`(l-2)` nodes of a level-`l`
  /// node, for steps shorter than the level's natural step.
  fn four_centres(&mut self, l: usize, m: u32) -> [u32; 4] {
    let c = self.ch(l, m);
    // 4x4 array of level-(l-2) nodes
    let mut g = [[0u32; 4]; 4];
    for q in 0..4 {
      let cc = self.ch(l - 1, c[q]);
      let (ox, oy) = ((q & 1) * 2, (q >> 1) * 2);
      g[oy][ox] = cc[0];
      g[oy][ox + 1] = cc[1];
      g[oy + 1][ox] = cc[2];
      g[oy + 1][ox + 1] = cc[3];
    }
    let mut centre = [[0u32; 3]; 3];
    for cy in 0..3 {
      for cx in 0..3 {
        let (p, q2, r, t) = (g[cy][cx], g[cy][cx + 1], g[cy + 1][cx], g[cy + 1][cx + 1]);
        let (pc, qc, rc, tc) = (self.ch(l - 2, p), self.ch(l - 2, q2), self.ch(l - 2, r), self.ch(l - 2, t));
        centre[cy][cx] = self.intern(l - 2, [pc[3], qc[2], rc[1], tc[0]]);
      }
    }
    [
      self.intern(l - 1, [centre[0][0], centre[0][1], centre[1][0], centre[1][1]]),
      self.intern(l - 1, [centre[0][1], centre[0][2], centre[1][1], centre[1][2]]),
      self.intern(l - 1, [centre[1][0], centre[1][1], centre[2][0], centre[2][1]]),
      self.intern(l - 1, [centre[1][1], centre[1][2], centre[2][1], centre[2][2]]),
    ]
  }

  // ---- construction -----------------------------------------------------------------------------

  /// Build a node covering `g` placed at the origin of a `2^level` square (zero padded).
  /// Returns `(id, level)` with `level >= a + 1`.
  pub fn from_grid(&mut self, g: &Grid) -> (u32, usize) {
    self.from_grid_until(g, None).expect("no time limit")
  }

  /// [`Engine::from_grid`] that gives up when `until` passes (`None`; the nodes made by then stay
  /// in the tables, of no harm, until the next reclaim).
  pub fn from_grid_until(&mut self, g: &Grid, until: Option<std::time::Instant>) -> Option<(u32, usize)> {
    let mut level = self.a + 1;
    while (1usize << level) < g.w.max(g.h) {
      level += 1;
    }
    let mut cells = Vec::new();
    // the rectangle of the live cells: a block outside it is the empty node, without a visit to
    // its cells (a small pattern padded to a lattice of 1,024 cells is mostly such blocks)
    let live = g.bbox().unwrap_or((0, 0, 0, 0));
    let mut stop = (until, false);
    let id = self.build_from_grid(g, 0, 0, level, live, &mut cells, &mut stop);
    (!stop.1).then_some((id, level))
  }

  #[allow(clippy::too_many_arguments)]
  fn build_from_grid(&mut self, g: &Grid, x0: usize, y0: usize, l: usize, live: (usize, usize, usize, usize), cells: &mut Vec<u8>, stop: &mut (Option<std::time::Instant>, bool)) -> u32 {
    let side = 1usize << l;
    if stop.1 {
      return 0;
    }
    if x0 >= live.2 || y0 >= live.3 || x0 + side <= live.0 || y0 + side <= live.1 {
      // the same node, made at the same moment, as the walk through an empty block would make
      return self.empty(l);
    }
    // a block of 64×64 cells without a live one is the empty node as well: the box of a trail or
    // of a thin gas is mostly such blocks, and a look at a block's rows costs a hundredth of the
    // walk through its cells
    if l == 6 && l > self.a {
      let (x1, y1) = ((x0 + side).min(g.w), (y0 + side).min(g.h));
      if (y0..y1).all(|y| g.cells[y * g.w + x0..y * g.w + x1].iter().all(|&c| c == 0)) {
        return self.empty(l);
      }
    }
    // (the clock is read once per block of 32×32 cells that holds live ones)
    if l == 5.max(self.a + 1) && stop.0.is_some_and(|t| std::time::Instant::now() >= t) {
      stop.1 = true;
      return 0;
    }
    if l == self.a {
      cells.clear();
      cells.resize(side * side, 0);
      let n = side.min(g.w - x0);
      for y in 0..side.min(g.h - y0) {
        cells[y * side..y * side + n].copy_from_slice(&g.cells[(y0 + y) * g.w + x0..(y0 + y) * g.w + x0 + n]);
      }
      return self.tile_from_cells(cells);
    }
    let h = side / 2;
    let ch = [
      self.build_from_grid(g, x0, y0, l - 1, live, cells, stop),
      self.build_from_grid(g, x0 + h, y0, l - 1, live, cells, stop),
      self.build_from_grid(g, x0, y0 + h, l - 1, live, cells, stop),
      self.build_from_grid(g, x0 + h, y0 + h, l - 1, live, cells, stop),
    ];
    if stop.1 {
      return 0;
    }
    self.intern(l, ch)
  }

  /// Convert a macrocell quadtree. Returns `(root id, level)` with `level >= a + 1`; the root's
  /// top-left cell is the macrocell's.
  pub fn from_mc(&mut self, mc: &Macrocell) -> (u32, usize) {
    enum Conv {
      Cells(Vec<u8>),
      Id(u32),
    }
    let a = self.a;
    fn raw(e: &mut Engine, cells: Vec<u8>, d: usize) -> Conv {
      use std::cmp::Ordering::*;
      match d.cmp(&e.a) {
        Less => Conv::Cells(cells),
        Equal => Conv::Id(e.tile_from_cells(&cells)),
        Greater => {
          let side = 1usize << d;
          let h = side / 2;
          let mut ids = [0u32; 4];
          for (q, id) in ids.iter_mut().enumerate() {
            let (ox, oy) = ((q & 1) * h, (q >> 1) * h);
            let mut sub = vec![0u8; h * h];
            for y in 0..h {
              sub[y * h..(y + 1) * h].copy_from_slice(&cells[(oy + y) * side + ox..(oy + y) * side + ox + h]);
            }
            let Conv::Id(i) = raw(e, sub, d - 1) else { unreachable!() };
            *id = i;
          }
          Conv::Id(e.intern(d, ids))
        }
      }
    }
    let mut conv: Vec<Conv> = Vec::with_capacity(mc.nodes.len());
    let mut last_level = 0usize;
    for node in &mc.nodes {
      let c = match *node {
        McNode::Leaf8(bits) => {
          last_level = 3;
          raw(self, (0..64).map(|i| (bits >> i & 1) as u8).collect(), 3)
        }
        McNode::Inner(d, ch) => {
          let d = d as usize;
          last_level = d;
          if d <= a {
            let side = 1usize << d;
            let h = side / 2;
            let mut cells = vec![0u8; side * side];
            if d == 1 {
              for q in 0..4 {
                cells[(q >> 1) * 2 + (q & 1)] = ch[q] as u8;
              }
            } else {
              for q in 0..4 {
                if ch[q] == 0 {
                  continue;
                }
                let Conv::Cells(sub) = &conv[ch[q] as usize - 1] else { panic!("level mismatch in macrocell") };
                let (ox, oy) = ((q & 1) * h, (q >> 1) * h);
                for y in 0..h {
                  cells[(oy + y) * side + ox..(oy + y) * side + ox + h].copy_from_slice(&sub[y * h..(y + 1) * h]);
                }
              }
            }
            raw(self, cells, d)
          } else {
            let z = self.empty(d - 1);
            let mut ids = [z; 4];
            for q in 0..4 {
              if ch[q] != 0 {
                match conv[ch[q] as usize - 1] {
                  Conv::Id(id) => ids[q] = id,
                  Conv::Cells(_) => panic!("level mismatch in macrocell"),
                }
              }
            }
            Conv::Id(self.intern(d, ids))
          }
        }
      };
      conv.push(c);
    }
    let mut level = last_level;
    let mut id = match conv.pop().expect("empty macrocell") {
      Conv::Id(id) => id,
      Conv::Cells(cells) => {
        let side = 1usize << level;
        let s = self.geom.side;
        let mut t = vec![0u8; s * s];
        for y in 0..side {
          t[y * s..y * s + side].copy_from_slice(&cells[y * side..(y + 1) * side]);
        }
        level = a;
        self.tile_from_cells(&t)
      }
    };
    while level < a + 1 {
      let z = self.empty(level);
      id = self.intern(level + 1, [id, z, z, z]);
      level += 1;
    }
    (id, level)
  }

  /// Positional grid of level-`lt` IDs covering the node `(id, l)`; side `2^(l-lt)`.
  pub fn ids_at_level(&self, id: u32, l: usize, lt: usize) -> Vec<u32> {
    let n = 1usize << (l - lt);
    let mut out = vec![0u32; n * n];
    self.fill_ids(id, l, lt, 0, 0, n, &mut out);
    out
  }
  fn fill_ids(&self, id: u32, l: usize, lt: usize, x: usize, y: usize, n: usize, out: &mut [u32]) {
    if l == lt {
      out[y * n + x] = id;
      return;
    }
    let h = 1usize << (l - 1 - lt);
    let c = self.ch(l, id);
    self.fill_ids(c[0], l - 1, lt, x, y, n, out);
    self.fill_ids(c[1], l - 1, lt, x + h, y, n, out);
    self.fill_ids(c[2], l - 1, lt, x, y + h, n, out);
    self.fill_ids(c[3], l - 1, lt, x + h, y + h, n, out);
  }

  /// Dense expansion (small nodes only).
  pub fn expand(&self, id: u32, l: usize) -> Grid {
    let side = 1usize << l;
    let mut g = Grid::new(side, side);
    self.expand_into(id, l, 0, 0, &mut g);
    g
  }
  fn expand_into(&self, id: u32, l: usize, x: usize, y: usize, g: &mut Grid) {
    if self.is_empty(l, id) {
      return;
    }
    if l == self.a {
      let s = self.geom.side;
      let cells = self.tile_cells(id);
      for yy in 0..s {
        g.cells[(y + yy) * g.w + x..(y + yy) * g.w + x + s].copy_from_slice(&cells[yy * s..(yy + 1) * s]);
      }
      return;
    }
    let h = 1usize << (l - 1);
    let c = self.ch(l, id);
    self.expand_into(c[0], l - 1, x, y, g);
    self.expand_into(c[1], l - 1, x + h, y, g);
    self.expand_into(c[2], l - 1, x, y + h, g);
    self.expand_into(c[3], l - 1, x + h, y + h, g);
  }

  /// Visit every non-zero cell of a tile: `f(x, y, state)`.
  pub fn for_each_tile_cell(&self, id: u32, x: i64, y: i64, f: &mut impl FnMut(i64, i64, u8)) {
    let s = self.geom.side;
    let words = self.tile_words(id);
    for yy in 0..s {
      let mut any = 0u64;
      for k in 0..self.geom.planes as usize {
        any |= self.geom.row(words, k, yy);
      }
      while any != 0 {
        let xx = any.trailing_zeros() as usize;
        any &= any - 1;
        f(x + xx as i64, y + yy as i64, self.geom.cell(words, xx, yy));
      }
    }
  }

  /// Visit every non-zero cell: `f(x, y, state)`. Skips empty subtrees.
  pub fn for_each_cell(&self, id: u32, l: usize, x: i64, y: i64, f: &mut impl FnMut(i64, i64, u8)) {
    if self.is_empty(l, id) {
      return;
    }
    if l == self.a {
      self.for_each_tile_cell(id, x, y, f);
      return;
    }
    let h = 1i64 << (l - 1);
    let c = self.ch(l, id);
    self.for_each_cell(c[0], l - 1, x, y, f);
    self.for_each_cell(c[1], l - 1, x + h, y, f);
    self.for_each_cell(c[2], l - 1, x, y + h, f);
    self.for_each_cell(c[3], l - 1, x + h, y + h, f);
  }

  // ---- to and from tiles of 64x64 cells ---------------------------------------------------------------

  /// `f(x, y, tile)` for every non-empty base tile under node `(l, id)`, whose top-left cell is at
  /// `(x, y)`.
  pub fn for_each_tile(&self, id: u32, l: usize, x: i64, y: i64, f: &mut impl FnMut(i64, i64, u32)) {
    if self.is_empty(l, id) {
      return;
    }
    if l == self.a {
      f(x, y, id);
      return;
    }
    let h = 1i64 << (l - 1);
    let c = self.ch(l, id);
    self.for_each_tile(c[0], l - 1, x, y, f);
    self.for_each_tile(c[1], l - 1, x + h, y, f);
    self.for_each_tile(c[2], l - 1, x, y + h, f);
    self.for_each_tile(c[3], l - 1, x + h, y + h, f);
  }

  /// `f(x, y, node)` for every non-empty node of level `lb` under node `(l, id)`, whose top-left
  /// cell is at `(x, y)` (`lb >= a`, `l >= lb`).
  pub fn for_each_node(&self, id: u32, l: usize, x: i64, y: i64, lb: usize, f: &mut impl FnMut(i64, i64, u32)) {
    if self.is_empty(l, id) {
      return;
    }
    if l == lb {
      f(x, y, id);
      return;
    }
    let h = 1i64 << (l - 1);
    let c = self.ch(l, id);
    self.for_each_node(c[0], l - 1, x, y, lb, f);
    self.for_each_node(c[1], l - 1, x + h, y, lb, f);
    self.for_each_node(c[2], l - 1, x, y + h, lb, f);
    self.for_each_node(c[3], l - 1, x + h, y + h, lb, f);
  }

  /// The non-empty base tiles under node `(l, id)`: how many places hold one, and how many
  /// distinct tiles those are. `None` when there are more than `limit` places (found without
  /// visiting them: a node of a large universe that is met again is counted, not walked).
  pub fn census(&self, id: u32, l: usize, limit: u64) -> Option<(u64, u64)> {
    struct Walk<'a> {
      e: &'a Engine,
      limit: u64,
      /// nodes above this level are remembered; the small ones are quicker walked again
      memo_from: usize,
      memo: FxHashMap<(u32, u32), u64>,
      seen: Vec<u64>,
      distinct: u64,
    }
    impl Walk<'_> {
      fn go(&mut self, id: u32, l: usize) -> Option<u64> {
        let e = self.e;
        if e.is_empty(l, id) {
          return Some(0);
        }
        if l == e.a {
          let (w, b) = (id as usize / 64, 1u64 << (id % 64));
          if self.seen[w] & b == 0 {
            self.seen[w] |= b;
            self.distinct += 1;
          }
          return Some(1);
        }
        let remember = l >= self.memo_from;
        if remember {
          if let Some(&n) = self.memo.get(&(l as u32, id)) {
            return Some(n);
          }
        }
        let mut n = 0u64;
        for c in e.ch(l, id) {
          n += self.go(c, l - 1)?;
          if n > self.limit {
            return None;
          }
        }
        if remember {
          self.memo.insert((l as u32, id), n);
        }
        Some(n)
      }
    }
    let mut w = Walk { e: self, limit, memo_from: self.a + 3, memo: FxHashMap::default(), seen: vec![0; self.num_tiles() / 64 + 1], distinct: 0 };
    let places = w.go(id, l)?;
    Some((places, w.distinct))
  }

  /// The node of 64×64 cells (level 6; a base tile when the base tiles are that large) whose cells
  /// are `rows`: 64 rows per bit-plane, plane after plane, bit `x` of a row the cell at `x`.
  pub fn node_from_rows(&mut self, rows: &[u64]) -> u32 {
    debug_assert!(self.a <= 6 && rows.len() == self.geom.planes as usize * 64);
    let mut words = vec![0u32; self.geom.words()];
    self.rows_node(rows, 0, 0, 6, &mut words)
  }

  /// The cells of node `id` of level 6 as rows ([`Engine::node_from_rows`] the other way):
  /// `planes` planes of 64 rows into `out`, bit `x` of a row the cell at `x`.
  pub fn node_rows(&self, id: u32, out: &mut [u64]) {
    debug_assert!(self.a <= 6);
    let planes = self.geom.planes as usize;
    out[..planes * 64].fill(0);
    self.rows_into(id, 6, 0, 0, out);
  }

  fn rows_into(&self, id: u32, l: usize, x: usize, y: usize, out: &mut [u64]) {
    if self.is_empty(l, id) {
      return;
    }
    if l == self.a {
      let words = self.tile_words(id);
      for (k, plane) in out.chunks_exact_mut(64).take(self.geom.planes as usize).enumerate() {
        for yy in 0..self.geom.side {
          plane[y + yy] |= self.geom.row(words, k, yy) << x;
        }
      }
      return;
    }
    let h = 1usize << (l - 1);
    let c = self.ch(l, id);
    self.rows_into(c[0], l - 1, x, y, out);
    self.rows_into(c[1], l - 1, x + h, y, out);
    self.rows_into(c[2], l - 1, x, y + h, out);
    self.rows_into(c[3], l - 1, x + h, y + h, out);
  }

  /// The node over nodes of 64×64 cells, each given with its place on the lattice of 64 cells:
  /// the smallest square that holds them all with its corner on the lattice of `2^align` cells
  /// (of 64 at the least). Returns the node, its level and the cell of its corner; without nodes,
  /// the empty base tile at the origin.
  pub fn root_from_blocks(&mut self, nodes: Vec<((i32, i32), u32)>, align: usize) -> (u32, usize, i64, i64) {
    if nodes.is_empty() {
      return (0, self.a, 0, 0);
    }
    let a = self.a;
    let al = align.max(6) - 6;
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for &((x, y), _) in &nodes {
      x0 = x0.min(x);
      y0 = y0.min(y);
      x1 = x1.max(x);
      y1 = y1.max(y);
    }
    let (ox, oy) = ((x0 >> al) << al, (y0 >> al) << al);
    let n = (x1 - ox + 1).max(y1 - oy + 1) as u32;
    let levels = n.next_power_of_two().trailing_zeros() as usize;
    let mut cur: FxHashMap<(i32, i32), u32> = nodes.into_iter().map(|((x, y), id)| ((x - ox, y - oy), id)).collect();
    let mut l = 6;
    for _ in 0..levels {
      let z = if l == a { 0 } else { self.empty(l) };
      let mut next: FxHashMap<(i32, i32), [u32; 4]> = Default::default();
      for (&(x, y), &id) in &cur {
        next.entry((x >> 1, y >> 1)).or_insert([z; 4])[((y & 1) * 2 + (x & 1)) as usize] = id;
      }
      l += 1;
      cur = next.into_iter().map(|(k, ch)| (k, self.intern(l, ch))).collect();
    }
    (cur[&(0, 0)], l, (ox as i64) << 6, (oy as i64) << 6)
  }

  fn rows_node(&mut self, rows: &[u64], x: usize, y: usize, l: usize, words: &mut [u32]) -> u32 {
    let side = 1usize << l;
    let low = if side == 64 { !0u64 } else { (1u64 << side) - 1 };
    let planes = self.geom.planes as usize;
    if (0..planes).all(|k| rows[k * 64 + y..k * 64 + y + side].iter().all(|&r| (r >> x) & low == 0)) {
      return if l == self.a { 0 } else { self.empty(l) };
    }
    if l == self.a {
      words.fill(0);
      for k in 0..planes {
        for yy in 0..side {
          self.geom.set_row(words, k, yy, (rows[k * 64 + y + yy] >> x) & low);
        }
      }
      return self.tile(words);
    }
    let h = side / 2;
    let ch = [self.rows_node(rows, x, y, l - 1, words), self.rows_node(rows, x + h, y, l - 1, words), self.rows_node(rows, x, y + h, l - 1, words), self.rows_node(rows, x + h, y + h, l - 1, words)];
    self.intern(l, ch)
  }

  // ---- whole-universe stepping (Golly-style root handling) ----------------------------------------

  /// Embed `n` (level `l`) in the centre of a level-`(l+1)` node.
  pub fn pushroot(&mut self, n: u32, l: usize) -> u32 {
    let z = self.empty(l - 1);
    let c = self.ch(l, n);
    let nw = self.intern(l, [z, z, z, c[0]]);
    let ne = self.intern(l, [z, z, c[1], z]);
    let sw = self.intern(l, [z, c[2], z, z]);
    let se = self.intern(l, [c[3], z, z, z]);
    self.intern(l + 1, [nw, ne, sw, se])
  }

  /// Advance the universe `(root, level)` by `2^k` generations. Returns the new `(root, level)` and
  /// the shift of the origin: the new node's top-left corner is at `old_origin - shift`.
  pub fn step_root(&mut self, mut root: u32, mut level: usize) -> (u32, usize, i64) {
    let mut shift = 0i64;
    let mut pads = 0;
    while pads < 2 || level < self.step_log2 + 3 || level < self.a + 3 {
      shift += 1i64 << (level - 1);
      root = self.pushroot(root, level);
      level += 1;
      pads += 1;
    }
    self.stepping(level, root);
    let mut q = vec![root];
    self.solve(level, &mut q);
    let res = self.result(level, root);
    shift -= 1i64 << (level - 2);
    let (r, l, s) = self.popzeros(res, level - 1);
    (r, l, shift - s)
  }

  /// Strip empty borders; returns the inward shift of the origin.
  pub fn popzeros(&mut self, mut n: u32, mut l: usize) -> (u32, usize, i64) {
    let mut shift = 0i64;
    while l > self.a + 2 {
      let z = self.empty(l - 2);
      let c = self.ch(l, n);
      let (a, b, cc, d) = (self.ch(l - 1, c[0]), self.ch(l - 1, c[1]), self.ch(l - 1, c[2]), self.ch(l - 1, c[3]));
      let ring_empty = a[0] == z && a[1] == z && a[2] == z && b[0] == z && b[1] == z && b[3] == z && cc[0] == z && cc[2] == z && cc[3] == z && d[1] == z && d[2] == z && d[3] == z;
      if !ring_empty {
        break;
      }
      n = self.intern(l - 1, [a[3], b[2], cc[1], d[0]]);
      shift += 1i64 << (l - 2);
      l -= 1;
    }
    (n, l, shift)
  }

  // ---- the depth-first recursion ---------------------------------------------------------------------

  /// What steps a floor window in registers, if the rule and the CPU have such a kernel.
  pub fn window_kernel(&self) -> Option<String> {
    #[cfg(target_arch = "x86_64")]
    if let Some(w) = self.win.as_ref() {
      return Some(w.name());
    }
    self.cell_win.as_ref().map(|_| format!("the rule's table or tree, cell by cell, {0}x{0} window", 2 << self.a))
  }

  /// RESULT of one window of level `a + 1`, stepped in registers or, for a rule without a network
  /// on small base tiles, cell by cell; `None` without such a kernel.
  #[inline]
  fn brute_direct(&mut self, id: u32) -> Option<u32> {
    let l = self.a + 1;
    let gens = 1usize << (l - 2).min(self.step_log2);
    let w = self.geom.words();
    let ch = self.ch_fast(l, id);
    let mut out = std::mem::take(&mut self.out_tile);
    let mut done = false;
    {
      let store = &self.tiles;
      let t = |i: usize| &store[ch[i] as usize * w..(ch[i] as usize + 1) * w];
      phase!(4);
      #[cfg(target_arch = "x86_64")]
      if let Some(win) = self.win.as_mut() {
        win.run(&self.geom, [t(0), t(1), t(2), t(3)], gens, 0, &mut out);
        done = true;
      }
      if !done {
        if let Some(cw) = self.cell_win.as_mut() {
          cw.run(&self.geom, [t(0), t(1), t(2), t(3)], gens, 0, &mut out);
          done = true;
        }
      }
      phase!(0);
    }
    let r = if done { Some(self.direct_result(l, &out)) } else { None };
    self.out_tile = out;
    r
  }

  /// Count a window stepped directly and intern its centre tile.
  #[inline]
  fn direct_result(&mut self, l: usize, words: &[u32]) -> u32 {
    if self.brute_win.len() <= l {
      self.brute_win.resize(l + 1, 0);
      self.brute_win_evals.resize(l + 1, 0);
    }
    self.brute_win[l] += 1;
    self.stats.brute_calls += 1;
    self.tile(words)
  }

  /// Let the depth-first recursion create at most `nodes` more nodes before it gives up a step
  /// ([`Engine::step_root_fast`] then returns `None`): the recursion cannot reclaim memory midway,
  /// so a step that would outgrow it is abandoned and taken in shorter ones.
  pub fn set_node_budget(&mut self, nodes: u64) {
    self.node_budget = self.node_count.saturating_add(nodes);
  }
  /// Let the engine hold at most `bytes` ([`Engine::memory_bytes`], which counts the capacity of
  /// its arrays): a table that would grow past the limit does not, and the depth-first recursion
  /// gives up its step as when its node budget runs out ([`Engine::memory_short`]). A failed
  /// allocation does the same instead of aborting the process.
  pub fn set_memory_limit(&mut self, bytes: u64) {
    self.mem_limit = bytes;
    self.refresh_allow();
  }
  /// A step of node `(level, id)` begins: kept in [`Engine::last_steps`], with the seven before.
  pub(crate) fn stepping(&mut self, level: usize, id: u32) {
    if self.last_steps.len() == 8 {
      self.last_steps.remove(0);
    }
    self.last_steps.push((level, id));
  }
  /// The bytes the engine may hold ([`Engine::set_memory_limit`]).
  pub fn memory_limit(&self) -> u64 {
    self.mem_limit
  }
  /// A table could not grow, by the limit or for want of memory, since the last reclaim: the step
  /// that was running gave up, and a reclaim and a shorter step are due.
  pub fn memory_short(&self) -> bool {
    self.short
  }
  /// Every level's allowance: the limit less what the engine holds now.
  pub(super) fn refresh_allow(&mut self) {
    let allow = self.mem_limit.saturating_sub(self.memory_bytes());
    for lv in self.levels.iter_mut() {
      lv.allow = allow;
      lv.grew = false;
    }
  }
  #[cold]
  fn after_growth(&mut self, l: usize) {
    if self.levels[l].short {
      self.short = true;
    }
    self.refresh_allow();
  }
  /// After a reclaim: room again.
  pub(crate) fn clear_short(&mut self) {
    self.short = false;
    for lv in self.levels.iter_mut() {
      lv.short = false;
    }
    self.refresh_allow();
  }
  /// Let another thread stop the depth-first recursion: once `flag` is set, a step gives up as
  /// one that ran out of its node budget does.
  pub fn set_cancel(&mut self, flag: Option<Arc<AtomicBool>>) {
    self.cancel = flag;
  }
  #[inline(always)]
  fn cancelled(&self) -> bool {
    match &self.cancel {
      Some(c) => c.load(Ordering::Relaxed),
      None => false,
    }
  }
  pub(super) fn add_node_count(&mut self, n: u64) {
    self.node_count += n;
  }
  pub(crate) fn set_node_count(&mut self, n: u64) {
    self.node_count = n;
    self.node_budget = u64::MAX;
  }
  /// Nodes that exist (created and not reclaimed).
  pub fn nodes_created(&self) -> u64 {
    self.node_count
  }

  /// The memoized RESULT of `(l, id)`, or [`Engine::result_fast`]: a hit costs no call.
  #[inline(always)]
  fn result_of(&mut self, l: usize, id: u32) -> u32 {
    let r = self.node_result(l, self.node_fast(l, id));
    if r != NONE {
      r
    } else {
      self.result_fast(l, id)
    }
  }

  /// RESULT of the level-`l` node `id`, depth-first: the classic recursion, one node at a time. The
  /// same results as [`Engine::solve`]; nodes are interned in another order, and only misses and
  /// probes are counted. `NONE` when the node budget ran out: nothing is memoized for the nodes on
  /// the way up, and what was computed below stays valid.
  pub fn result_fast(&mut self, l: usize, id: u32) -> u32 {
    phase!(1);
    // (checked: this is where callers enter with a root of theirs, and where a miss lands, which
    // costs far more than the check; an ID of before a reclaim is refused here, not read)
    let r = self.node_result(l, &self.levels[l].nodes[id as usize]);
    phase!(0);
    if r != NONE {
      return r;
    }
    let a = self.a;
    let full = l - 2 <= self.step_log2;
    let res = if l <= self.floor || (!full && l < a + 3) {
      let direct = if l == a + 1 { self.brute_direct(id) } else { None };
      match direct {
        Some(r) => r,
        None => {
          phase!(6);
          let r = self.brute_window(l, id);
          phase!(0);
          r
        }
      }
    } else if full {
      if self.node_count > self.node_budget || self.short || self.cancelled() {
        return NONE;
      }
      let nine = self.nine(l, id);
      let mut r = [0u32; 9];
      for i in 0..9 {
        r[i] = self.result_of(l - 1, nine[i]);
        if r[i] == NONE {
          return NONE;
        }
      }
      let keys = [[r[0], r[1], r[3], r[4]], [r[1], r[2], r[4], r[5]], [r[3], r[4], r[6], r[7]], [r[4], r[5], r[7], r[8]]];
      let lv = &self.levels[l - 1];
      let h = [lv.prefetch_hash(node_hash(keys[0])), lv.prefetch_hash(node_hash(keys[1])), lv.prefetch_hash(node_hash(keys[2])), lv.prefetch_hash(node_hash(keys[3]))];
      let mut s = [0u32; 4];
      for i in 0..4 {
        let node = self.intern_hashed(l - 1, keys[i], h[i]);
        s[i] = self.result_of(l - 1, node);
        if s[i] == NONE {
          return NONE;
        }
      }
      self.intern_hashed(l - 1, s, node_hash(s))
    } else {
      let f = self.four_centres(l, id);
      let mut s = [0u32; 4];
      for i in 0..4 {
        s[i] = self.result_of(l - 1, f[i]);
        if s[i] == NONE {
          return NONE;
        }
      }
      self.intern_hashed(l - 1, s, node_hash(s))
    };
    let (full, k) = (l - 2 <= self.step_log2, self.step_log2);
    let lv = Self::level_fast(&mut self.levels, l);
    lv.stats.misses += 1;
    let n = &mut lv.nodes[id as usize];
    if full {
      n.res = res;
    } else {
      n.slow = slow_pack(k, res);
    }
    res
  }

  /// Like [`Engine::step_root_abs`], through the depth-first recursion. `None` when the node
  /// budget ran out before the step was done.
  pub fn step_root_fast(&mut self, mut root: u32, mut level: usize, mut ox: i64, mut oy: i64, min_level: usize) -> Option<(u32, usize, i64, i64)> {
    let mut pads = 0;
    while pads < 2 || level < self.step_log2 + 3 || level < self.a + 3 || level < min_level + 1 {
      let sh = 1i64 << (level - 1);
      ox -= sh;
      oy -= sh;
      root = self.pushroot(root, level);
      level += 1;
      pads += 1;
    }
    self.stepping(level, root);
    let res = self.result_fast(level, root);
    if res == NONE {
      return None;
    }
    let c = 1i64 << (level - 2);
    Some(self.strip(res, level - 1, ox + c, oy + c, min_level))
  }

  // ---- adaptive subdivision: depth-first, position-aware, per-place floors --------------------------

  /// Brute-force the RESULT of one window of level `l >= a + 1`.
  pub fn brute_window(&mut self, l: usize, id: u32) -> u32 {
    self.brute_windows(l, &[id])[0]
  }

  /// RESULT of the level-`l` node `id` whose top-left cell is `(x0, y0)`, computed depth-first. On
  /// a miss the policy decides between subdividing and brute force. Same results as `solve`.
  pub fn result_at(&mut self, l: usize, id: u32, x0: i64, y0: i64, pol: &mut dyn FloorPolicy) -> u32 {
    if id == self.empty(l) {
      return self.empty(l - 1);
    }
    let half = 1i64 << (l - 1);
    let (cx, cy) = (x0 + half, y0 + half);
    self.levels[l].stats.requests += 1;
    let r = self.result(l, id);
    if r != NONE {
      pol.record(cx, cy, l, Outcome::Hit);
      pol.record_node(l, id, cx, cy, Outcome::Hit);
      return r;
    }
    self.levels[l].stats.misses += 1;
    let a = self.a;
    let full = l - 2 <= self.step_log2;
    // plain cells stepped as a block: the centre comes from there
    let from_block = match pol.block() {
      Some(b) => {
        let q = 1i64 << (l - 2);
        if l == b.level && b.covers(x0 + q, y0 + q, 2 * q) {
          let (bx, by) = ((x0 + q - b.x0) as usize, (y0 + q - b.y0) as usize);
          let mut scratch = Vec::new();
          Some(self.build_from_planes(&b.grid, bx, by, l - 1, &mut scratch))
        } else {
          None
        }
      }
      None => None,
    };
    if let Some(r) = from_block {
      self.stats.block_windows += 1;
      pol.record(cx, cy, l, Outcome::Brute);
      pol.record_node(l, id, cx, cy, Outcome::Brute);
      self.memoize(l, id, r);
      return r;
    }
    let f = pol.floor(cx, cy, l);
    let res = if l == a + 1 || l <= f + 1 || (!full && l < a + 3) {
      pol.record(cx, cy, l, Outcome::Brute);
      pol.record_node(l, id, cx, cy, Outcome::Brute);
      self.brute_window(l, id)
    } else if full {
      pol.record(cx, cy, l, Outcome::Descend);
      pol.record_node(l, id, cx, cy, Outcome::Descend);
      let u = 1i64 << (l - 2);
      let nine = self.nine(l, id);
      let mut r = [0u32; 9];
      for i in 0..3 {
        for j in 0..3 {
          r[i * 3 + j] = self.result_at(l - 1, nine[i * 3 + j], x0 + j as i64 * u, y0 + i as i64 * u, pol);
        }
      }
      let mut s = [0u32; 4];
      for i in 0..2 {
        for j in 0..2 {
          let k = i * 3 + j;
          let node = self.intern(l - 1, [r[k], r[k + 1], r[k + 3], r[k + 4]]);
          s[i * 2 + j] = self.result_at(l - 1, node, x0 + u / 2 + j as i64 * u, y0 + u / 2 + i as i64 * u, pol);
        }
      }
      self.intern(l - 1, s)
    } else {
      pol.record(cx, cy, l, Outcome::Descend);
      pol.record_node(l, id, cx, cy, Outcome::Descend);
      let u = 1i64 << (l - 2);
      let f4 = self.four_centres(l, id);
      let mut s = [0u32; 4];
      for i in 0..2 {
        for j in 0..2 {
          s[i * 2 + j] = self.result_at(l - 1, f4[i * 2 + j], x0 + u / 2 + j as i64 * u, y0 + u / 2 + i as i64 * u, pol);
        }
      }
      self.intern(l - 1, s)
    };
    self.memoize(l, id, res);
    res
  }

  /// Like `step_root`, but through `result_at`. `(ox, oy)` is the absolute position of the root's
  /// top-left cell; returns the new root, level and position. The root is never shrunk below
  /// `min_level`, so that nodes of level `min_level - 2` stay aligned to an absolute grid.
  #[allow(clippy::too_many_arguments)]
  pub fn step_root_at(&mut self, mut root: u32, mut level: usize, mut ox: i64, mut oy: i64, min_level: usize, pol: &mut dyn FloorPolicy) -> (u32, usize, i64, i64) {
    let mut pads = 0;
    while pads < 2 || level < self.step_log2 + 3 || level < self.a + 3 || level < min_level + 1 {
      let sh = 1i64 << (level - 1);
      ox -= sh;
      oy -= sh;
      root = self.pushroot(root, level);
      level += 1;
      pads += 1;
    }
    self.stepping(level, root);
    let res = self.result_at(level, root, ox, oy, pol);
    let c = 1i64 << (level - 2);
    let (n, l, x, y) = self.strip(res, level - 1, ox + c, oy + c, min_level);
    (n, l, x, y)
  }

  /// Advance `(root, level)` at `(ox, oy)` by `2^k` generations through the level-synchronous
  /// recursion; returns the new root, level and position.
  pub fn step_root_abs(&mut self, mut root: u32, mut level: usize, mut ox: i64, mut oy: i64, min_level: usize) -> (u32, usize, i64, i64) {
    let mut pads = 0;
    while pads < 2 || level < self.step_log2 + 3 || level < self.a + 3 || level < min_level + 1 {
      let sh = 1i64 << (level - 1);
      ox -= sh;
      oy -= sh;
      root = self.pushroot(root, level);
      level += 1;
      pads += 1;
    }
    self.stepping(level, root);
    let mut q = vec![root];
    self.solve(level, &mut q);
    let res = self.result(level, root);
    let c = 1i64 << (level - 2);
    self.strip(res, level - 1, ox + c, oy + c, min_level)
  }

  /// Strip empty borders down to `min_level` (and `a + 2`), keeping track of the position.
  pub fn strip(&mut self, mut n: u32, mut l: usize, mut x: i64, mut y: i64, min_level: usize) -> (u32, usize, i64, i64) {
    while l > min_level.max(self.a + 2) {
      let z = self.empty(l - 2);
      let ch = self.ch(l, n);
      let (p, q, r, t) = (self.ch(l - 1, ch[0]), self.ch(l - 1, ch[1]), self.ch(l - 1, ch[2]), self.ch(l - 1, ch[3]));
      let ring_empty = p[0] == z && p[1] == z && p[2] == z && q[0] == z && q[1] == z && q[3] == z && r[0] == z && r[2] == z && r[3] == z && t[1] == z && t[2] == z && t[3] == z;
      if !ring_empty {
        break;
      }
      n = self.intern(l - 1, [p[3], q[2], r[1], t[0]]);
      let s = 1i64 << (l - 2);
      x += s;
      y += s;
      l -= 1;
    }
    (n, l, x, y)
  }

  /// Absolute top-left corners of the non-empty level-`lt` nodes under `(id, l)` at `(x0, y0)`.
  pub fn nonempty_at(&mut self, id: u32, l: usize, x0: i64, y0: i64, lt: usize, out: &mut Vec<(i64, i64)>) {
    if self.is_empty(l, id) {
      return;
    }
    if l <= lt {
      out.push((x0, y0));
      return;
    }
    let h = 1i64 << (l - 1);
    let c = self.ch(l, id);
    self.nonempty_at(c[0], l - 1, x0, y0, lt, out);
    self.nonempty_at(c[1], l - 1, x0 + h, y0, lt, out);
    self.nonempty_at(c[2], l - 1, x0, y0 + h, lt, out);
    self.nonempty_at(c[3], l - 1, x0 + h, y0 + h, lt, out);
  }

  /// Number of non-empty nodes of level `lt` under `(id, l)`, counted by position.
  pub fn count_nonempty(&self, id: u32, l: usize, lt: usize) -> u64 {
    if self.is_empty(l, id) {
      return 0;
    }
    if l <= lt {
      return 1;
    }
    let c = self.ch(l, id);
    c.iter().map(|&x| self.count_nonempty(x, l - 1, lt)).sum()
  }

  /// The cell at `(x, y)` of node `(id, l)`.
  pub fn cell(&self, mut id: u32, mut l: usize, mut x: u64, mut y: u64) -> u8 {
    while l > self.a {
      if self.is_empty(l, id) {
        return 0;
      }
      let h = 1u64 << (l - 1);
      let q = (x >= h) as usize | ((y >= h) as usize) << 1;
      id = self.ch(l, id)[q];
      x &= h - 1;
      y &= h - 1;
      l -= 1;
    }
    self.geom.cell(self.tile_words(id), x as usize, y as usize)
  }

  /// Fill the rectangle `[x0, x0 + w) x [y0, y0 + h)` of node `(id, l)` (node coordinates, possibly
  /// outside it) into `out` (`w * h`, row-major; cells outside the node are 0).
  #[allow(clippy::too_many_arguments)]
  pub fn read_rect(&self, id: u32, l: usize, nx: i64, ny: i64, x0: i64, y0: i64, w: usize, h: usize, out: &mut [u8]) {
    let side = 1i64 << l;
    if nx >= x0 + w as i64 || ny >= y0 + h as i64 || nx + side <= x0 || ny + side <= y0 || self.is_empty(l, id) {
      return;
    }
    if l == self.a {
      // a row of the tile at a time: its planes' bits as bytes, eight cells per lookup
      let s = self.geom.side;
      let planes = self.geom.planes as usize;
      let words = self.tile_words(id);
      let (xa, xb) = (x0.max(nx), (x0 + w as i64).min(nx + s as i64));
      let mut row = [0u8; 64];
      for yy in 0..s {
        let ay = ny + yy as i64;
        if ay < y0 || ay >= y0 + h as i64 {
          continue;
        }
        let mut p = [0u64; 8];
        for (k, pk) in p.iter_mut().enumerate().take(planes) {
          *pk = self.geom.row(words, k, yy);
        }
        for j in 0..s.div_ceil(8) {
          let mut v = 0u64;
          for (k, pk) in p.iter().enumerate().take(planes) {
            v |= crate::tile::SPREAD[(pk >> (8 * j)) as usize & 0xFF] << k;
          }
          row[8 * j..8 * j + 8].copy_from_slice(&v.to_le_bytes());
        }
        let at = (ay - y0) as usize * w + (xa - x0) as usize;
        out[at..at + (xb - xa) as usize].copy_from_slice(&row[(xa - nx) as usize..(xb - nx) as usize]);
      }
      return;
    }
    let hs = side / 2;
    let c = self.ch(l, id);
    self.read_rect(c[0], l - 1, nx, ny, x0, y0, w, h, out);
    self.read_rect(c[1], l - 1, nx + hs, ny, x0, y0, w, h, out);
    self.read_rect(c[2], l - 1, nx, ny + hs, x0, y0, w, h, out);
    self.read_rect(c[3], l - 1, nx + hs, ny + hs, x0, y0, w, h, out);
  }

  /// Live cells per block of `2^lb` cells a side under the node `id` of level `l` at `(nx, ny)`:
  /// block `(i, j)` of `w × h`, row-major in `out`, starts at cell `((bx0 + i) << lb, (by0 + j) << lb)`.
  /// A block that a node covers is that node's population, which nodes keep once counted; blocks
  /// below the base tile are counted in its cells.
  #[allow(clippy::too_many_arguments)]
  pub fn coverage(&self, id: u32, l: usize, nx: i64, ny: i64, bx0: i64, by0: i64, lb: usize, w: usize, h: usize, out: &mut [u32]) {
    out[..w * h].fill(0);
    if w == 0 || h == 0 {
      return;
    }
    self.coverage_at(id, l, nx, ny, bx0, by0, lb, w, h, out);
  }

  #[allow(clippy::too_many_arguments)]
  fn coverage_at(&self, id: u32, l: usize, nx: i64, ny: i64, bx0: i64, by0: i64, lb: usize, w: usize, h: usize, out: &mut [u32]) {
    if self.is_empty(l, id) {
      return;
    }
    // the node against the blocks in view, in cells (128 bits: blocks may be 2^60 cells a side)
    let side = 1i128 << l;
    let (vx0, vy0) = ((bx0 as i128) << lb, (by0 as i128) << lb);
    let (vx1, vy1) = (vx0 + ((w as i128) << lb), vy0 + ((h as i128) << lb));
    if nx as i128 >= vx1 || ny as i128 >= vy1 || nx as i128 + side <= vx0 || ny as i128 + side <= vy0 {
      return;
    }
    let (ox, oy) = (nx as i128 - vx0, ny as i128 - vy0);
    if l <= lb && ox >> lb == (ox + side - 1) >> lb && oy >> lb == (oy + side - 1) >> lb {
      // the node lies within one block (a root off the blocks' lattice has nodes that do not)
      let (i, j) = ((ox >> lb) as usize, (oy >> lb) as usize);
      let p = self.population(l, id).min(u32::MAX as u64) as u32;
      out[j * w + i] = out[j * w + i].saturating_add(p);
      return;
    }
    if l == self.a {
      // blocks smaller than the base tile, or a tile across blocks: its cells
      self.for_each_tile_cell(id, nx, ny, &mut |x, y, _| {
        let (i, j) = ((x as i128 - vx0) >> lb, (y as i128 - vy0) >> lb);
        if i >= 0 && j >= 0 && (i as usize) < w && (j as usize) < h {
          out[j as usize * w + i as usize] += 1;
        }
      });
      return;
    }
    let ch = self.ch(l, id);
    let hs = 1i64 << (l - 1);
    self.coverage_at(ch[0], l - 1, nx, ny, bx0, by0, lb, w, h, out);
    self.coverage_at(ch[1], l - 1, nx + hs, ny, bx0, by0, lb, w, h, out);
    self.coverage_at(ch[2], l - 1, nx, ny + hs, bx0, by0, lb, w, h, out);
    self.coverage_at(ch[3], l - 1, nx + hs, ny + hs, bx0, by0, lb, w, h, out);
  }

  /// [`Engine::coverage`] with colours: per block, the live cells and the sum of their colours in
  /// `pal`, into `out` (`out.nx()` blocks wide, `h` high). A node that lies within a block brings
  /// its colour sum, which the engine keeps for the palette until it reclaims (when IDs change);
  /// blocks below the base tile are summed in its cells.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn colours(&mut self, id: u32, l: usize, nx: i64, ny: i64, bx0: i64, by0: i64, lb: usize, h: usize, pal: &Palette, out: &mut Sums) {
    if out.nx() == 0 || h == 0 {
      return;
    }
    let mut memo = std::mem::take(&mut self.colour_memo);
    if memo.pal.as_ref() != Some(pal) || memo.nodes.len() > COLOUR_MEMO_MAX {
      memo = ColourMemo { pal: Some(pal.clone()), nodes: FxHashMap::default() };
    }
    let view = Blocks { bx0, by0, lb, w: out.nx(), h };
    self.colours_at(id, l, nx, ny, &view, pal, &mut memo.nodes, out);
    self.colour_memo = memo;
  }

  #[allow(clippy::too_many_arguments)]
  fn colours_at(&self, id: u32, l: usize, nx: i64, ny: i64, v: &Blocks, pal: &Palette, memo: &mut FxHashMap<u64, [f32; 3]>, out: &mut Sums) {
    if self.is_empty(l, id) {
      return;
    }
    // the node against the blocks in view, in cells (128 bits: blocks may be 2^60 cells a side)
    let (lb, w, h) = (v.lb, v.w, v.h);
    let side = 1i128 << l;
    let (vx0, vy0) = ((v.bx0 as i128) << lb, (v.by0 as i128) << lb);
    let (vx1, vy1) = (vx0 + ((w as i128) << lb), vy0 + ((h as i128) << lb));
    if nx as i128 >= vx1 || ny as i128 >= vy1 || nx as i128 + side <= vx0 || ny as i128 + side <= vy0 {
      return;
    }
    let (ox, oy) = (nx as i128 - vx0, ny as i128 - vy0);
    if l <= lb && ox >> lb == (ox + side - 1) >> lb && oy >> lb == (oy + side - 1) >> lb {
      // the node lies within one block (a root off the blocks' lattice has nodes that do not)
      let (i, j) = ((ox >> lb) as usize, (oy >> lb) as usize);
      let p = self.population(l, id).min(u32::MAX as u64) as u32;
      let c = self.node_colour(l, id, pal, memo);
      out.add(j * w + i, p, c);
      return;
    }
    if l == self.a {
      // blocks smaller than the base tile, or a tile across blocks: its cells, a row of blocks at
      // a time, the first block `off` columns before the tile
      let words = self.tile_words(id);
      let s = self.geom.side as i128;
      let i0 = ox >> lb;
      let off = (ox - (i0 << lb)) as u64;
      let mut planes = [0u64; 8];
      let planes = &mut planes[..self.geom.planes as usize];
      let mut y = 0i128;
      while y < s {
        let j = (oy + y) >> lb;
        let end = (((j + 1) << lb) - oy).min(s);
        if j >= 0 && (j as usize) < h {
          let (mut cnt, mut sum) = ([0u32; 66], [[0f32; 3]; 66]);
          for yy in y..end {
            for (k, p) in planes.iter_mut().enumerate() {
              *p = self.geom.row(words, k, yy as usize);
            }
            row_into(planes, lb as u32, off, pal, &mut cnt, &mut sum);
          }
          for (p, (&n, &c)) in cnt.iter().zip(&sum).enumerate().filter(|e| *e.1 .0 > 0) {
            let i = i0 + p as i128;
            if i >= 0 && (i as usize) < w {
              out.add(j as usize * w + i as usize, n, c);
            }
          }
        }
        y = end;
      }
      return;
    }
    let ch = self.ch(l, id);
    let hs = 1i64 << (l - 1);
    self.colours_at(ch[0], l - 1, nx, ny, v, pal, memo, out);
    self.colours_at(ch[1], l - 1, nx + hs, ny, v, pal, memo, out);
    self.colours_at(ch[2], l - 1, nx, ny + hs, v, pal, memo, out);
    self.colours_at(ch[3], l - 1, nx + hs, ny + hs, v, pal, memo, out);
  }

  /// The sum of the colours of node `(l, id)`'s cells in `pal`, memoized by node.
  fn node_colour(&self, l: usize, id: u32, pal: &Palette, memo: &mut FxHashMap<u64, [f32; 3]>) -> [f32; 3] {
    if self.is_empty(l, id) {
      return [0.0; 3];
    }
    let key = (l as u64) << 32 | id as u64;
    if let Some(&c) = memo.get(&key) {
      return c;
    }
    let mut c = [0f32; 3];
    if l == self.a {
      let words = self.tile_words(id);
      let n = self.geom.planes as usize;
      let (mut cnt, mut sum, mut planes) = ([0u32; 1], [[0f32; 3]; 1], [0u64; 8]);
      for y in 0..self.geom.side {
        for (k, p) in planes[..n].iter_mut().enumerate() {
          *p = self.geom.row(words, k, y);
        }
        row_into(&planes[..n], 6, 0, pal, &mut cnt, &mut sum);
      }
      c = sum[0];
    } else {
      for k in self.ch(l, id) {
        let p = self.node_colour(l - 1, k, pal, memo);
        c = [c[0] + p[0], c[1] + p[1], c[2] + p[2]];
      }
    }
    memo.insert(key, c);
    c
  }

  /// Bounding box of the live cells of `(id, l)` with its corner at `(x, y)`: `(x0, y0, x1, y1)`,
  /// upper bounds exclusive.
  pub fn bbox(&self, id: u32, l: usize, x: i64, y: i64) -> Option<(i64, i64, i64, i64)> {
    if self.is_empty(l, id) {
      return None;
    }
    // each side on its own: descend into the children nearer to it, the farther ones only when the
    // nearer are empty, each distinct node once
    let mut memo = FxHashMap::default();
    let mut e = |s: Side| {
      memo.clear();
      self.edge(l, id, s, &mut memo).unwrap() as i64
    };
    let (x0, x1, y0, y1) = (e(Side::Left), e(Side::Right), e(Side::Top), e(Side::Bottom));
    Some((x + x0, y + y0, x + x1, y + y1))
  }

  /// The extreme live cell of node `(l, id)` towards `side`, relative to its corner: the least
  /// coordinate for left and top, one past the greatest for right and bottom.
  fn edge(&self, l: usize, id: u32, side: Side, memo: &mut FxHashMap<(usize, u32), Option<u64>>) -> Option<u64> {
    if self.is_empty(l, id) {
      return None;
    }
    if let Some(&v) = memo.get(&(l, id)) {
      return v;
    }
    let v = if l == self.a {
      self.tile_edge(id, side)
    } else {
      let h = 1u64 << (l - 1);
      let c = self.ch(l, id);
      // the nearer children, the farther ones, and the farther ones' offset along the axis
      let (near, far, min_side) = match side {
        Side::Left => ([c[0], c[2]], [c[1], c[3]], true),
        Side::Right => ([c[1], c[3]], [c[0], c[2]], false),
        Side::Top => ([c[0], c[1]], [c[2], c[3]], true),
        Side::Bottom => ([c[2], c[3]], [c[0], c[1]], false),
      };
      if min_side {
        let mut best: Option<u64> = None;
        for n in near {
          if let Some(e) = self.edge(l - 1, n, side, memo) {
            best = Some(best.map_or(e, |b| b.min(e)));
            if e == 0 {
              break;
            }
          }
        }
        best.or_else(|| far.iter().filter_map(|&n| self.edge(l - 1, n, side, memo)).min().map(|e| e + h))
      } else {
        let mut best: Option<u64> = None;
        for n in near {
          if let Some(e) = self.edge(l - 1, n, side, memo) {
            best = Some(best.map_or(e + h, |b| b.max(e + h)));
            if e == h {
              break;
            }
          }
        }
        best.or_else(|| far.iter().filter_map(|&n| self.edge(l - 1, n, side, memo)).max())
      }
    };
    memo.insert((l, id), v);
    v
  }

  fn tile_edge(&self, id: u32, side: Side) -> Option<u64> {
    let s = self.geom.side;
    let words = self.tile_words(id);
    let rows: Vec<u64> = (0..s).map(|y| (0..self.geom.planes as usize).fold(0u64, |a, k| a | self.geom.row(words, k, y))).collect();
    match side {
      Side::Top => rows.iter().position(|&r| r != 0).map(|y| y as u64),
      Side::Bottom => rows.iter().rposition(|&r| r != 0).map(|y| y as u64 + 1),
      Side::Left => rows.iter().filter(|&&r| r != 0).map(|r| r.trailing_zeros() as u64).min(),
      Side::Right => rows.iter().filter(|&&r| r != 0).map(|r| 64 - r.leading_zeros() as u64).max(),
    }
  }

  /// Replace cells of `(id, l)` at node coordinates: `cells` sorted by `(y, x)`, all inside the node.
  pub fn set_cells(&mut self, id: u32, l: usize, cells: &[((u64, u64), u8)]) -> u32 {
    if cells.is_empty() {
      return id;
    }
    if l == self.a {
      let mut words = self.tile_words(id).to_vec();
      let s = self.geom.side;
      let wpp = self.geom.wpp;
      for &((x, y), v) in cells {
        let bit = y as usize * s + x as usize;
        for k in 0..self.geom.planes as usize {
          let w = &mut words[k * wpp + bit / 32];
          if (v >> k) & 1 == 1 {
            *w |= 1 << (bit % 32);
          } else {
            *w &= !(1 << (bit % 32));
          }
        }
      }
      return self.tile(&words);
    }
    let h = 1u64 << (l - 1);
    let mut parts: [Vec<((u64, u64), u8)>; 4] = Default::default();
    for &((x, y), v) in cells {
      let q = (x >= h) as usize | ((y >= h) as usize) << 1;
      parts[q].push(((x & (h - 1), y & (h - 1)), v));
    }
    let c = self.ch(l, id);
    let mut out = c;
    for q in 0..4 {
      if !parts[q].is_empty() {
        out[q] = self.set_cells(c[q], l - 1, &parts[q]);
      }
    }
    self.intern(l, out)
  }

  /// Golly's macrocell (`[M2]`) of the node: the two-state flavour (8×8 leaves) for two-state rules,
  /// the multistate one otherwise.
  pub fn write_macrocell(&self, id: u32, l: usize, rule: &str, generation: Option<u64>) -> String {
    use std::fmt::Write as _;
    let two_state = self.rule.states() == 2;
    let mut out = String::from("[M2] (ghl)\n");
    if !rule.is_empty() {
      writeln!(out, "#R {rule}").unwrap();
    }
    if let Some(g) = generation {
      writeln!(out, "#G {g}").unwrap();
    }
    let mut w = McWriter { lines: Vec::new(), memo: FxHashMap::default(), two_state };
    let root = w.node(self, id, l);
    if root == 0 {
      // an empty universe: one empty node of the smallest level Golly accepts
      w.lines.push(if two_state { "$".into() } else { "1 0 0 0 0".into() });
    }
    for line in w.lines {
      out.push_str(&line);
      out.push('\n');
    }
    out
  }
}

/// Writes macrocell nodes depth-first, children before parents, 1-based indices.
struct McWriter {
  lines: Vec<String>,
  memo: FxHashMap<(u32, u32, u32), u64>,
  two_state: bool,
}

impl McWriter {
  /// Index of node `(id, l)`, 0 if it is empty.
  fn node(&mut self, e: &Engine, id: u32, l: usize) -> u64 {
    if e.is_empty(l, id) {
      return 0;
    }
    if l == e.a || (self.two_state && l <= 3) {
      return self.cells(e, &e.expand(id, l).cells, l);
    }
    if let Some(&i) = self.memo.get(&(l as u32, id, 0)) {
      return i;
    }
    let c = e.ch(l, id);
    let k: Vec<u64> = c.iter().map(|&x| self.node(e, x, l - 1)).collect();
    let i = self.push(format!("{} {} {} {} {}", l, k[0], k[1], k[2], k[3]));
    self.memo.insert((l as u32, id, 0), i);
    i
  }

  fn push(&mut self, s: String) -> u64 {
    self.lines.push(s);
    self.lines.len() as u64
  }

  /// A square of raw cells of side `2^d` (row-major), as nodes of the format.
  fn cells(&mut self, e: &Engine, cells: &[u8], d: usize) -> u64 {
    if cells.iter().all(|&c| c == 0) {
      return 0;
    }
    let side = 1usize << d;
    if self.two_state && d == 3 {
      let mut s = String::new();
      let mut rows: Vec<String> = Vec::new();
      for y in 0..8 {
        let row = &cells[y * 8..(y + 1) * 8];
        let end = row.iter().rposition(|&c| c != 0).map(|p| p + 1).unwrap_or(0);
        rows.push(row[..end].iter().map(|&c| if c != 0 { '*' } else { '.' }).collect());
      }
      while rows.last().is_some_and(|r| r.is_empty()) {
        rows.pop();
      }
      for r in rows {
        s.push_str(&r);
        s.push('$');
      }
      let key = (3u32, u32::MAX, hash_cells(cells));
      if let Some(&i) = self.memo.get(&key) {
        if self.lines[i as usize - 1] == s {
          return i;
        }
      }
      let i = self.push(s);
      self.memo.insert(key, i);
      return i;
    }
    if !self.two_state && d == 1 {
      let s = format!("1 {} {} {} {}", cells[0], cells[1], cells[2], cells[3]);
      let key = (1u32, u32::MAX, hash_cells(cells));
      if let Some(&i) = self.memo.get(&key) {
        if self.lines[i as usize - 1] == s {
          return i;
        }
      }
      let i = self.push(s);
      self.memo.insert(key, i);
      return i;
    }
    if d < 3 && self.two_state {
      // a two-state universe with base tiles below 8x8: pad up to one leaf
      let mut leaf = vec![0u8; 64];
      for y in 0..side {
        leaf[y * 8..y * 8 + side].copy_from_slice(&cells[y * side..(y + 1) * side]);
      }
      return self.cells(e, &leaf, 3);
    }
    let h = side / 2;
    let mut k = [0u64; 4];
    for (q, kq) in k.iter_mut().enumerate() {
      let (ox, oy) = ((q & 1) * h, (q >> 1) * h);
      let mut sub = vec![0u8; h * h];
      for y in 0..h {
        sub[y * h..(y + 1) * h].copy_from_slice(&cells[(oy + y) * side + ox..(oy + y) * side + ox + h]);
      }
      *kq = self.cells(e, &sub, d - 1);
    }
    let s = format!("{} {} {} {} {}", d, k[0], k[1], k[2], k[3]);
    let key = (d as u32, u32::MAX - 1, hash_cells(cells));
    if let Some(&i) = self.memo.get(&key) {
      if self.lines[i as usize - 1] == s {
        return i;
      }
    }
    let i = self.push(s);
    self.memo.insert(key, i);
    i
  }
}

fn hash_cells(cells: &[u8]) -> u32 {
  let mut h: u32 = 0x811C_9DC5;
  for &c in cells {
    h ^= c as u32;
    h = h.wrapping_mul(0x0100_0193);
  }
  h
}

/// Order-independent content hash, population and bounding box of a set of cells: the harness's
/// fingerprint, which the recorded Golly fixtures use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Fingerprint {
  pub population: u64,
  pub w: i64,
  pub h: i64,
  pub hash: u64,
}

#[inline]
fn mix(x: i64, y: i64, s: u8) -> u64 {
  let mut v = (x as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (y as u64).wrapping_mul(0xC2B2AE3D27D4EB4F) ^ (s as u64) << 56;
  v ^= v >> 29;
  v = v.wrapping_mul(0xBF58476D1CE4E5B9);
  v ^= v >> 32;
  v = v.wrapping_mul(0x94D049BB133111EB);
  v ^ v >> 29
}

/// Fingerprint relative to the bounding box's top-left corner (two passes over the cells).
pub fn fingerprint(mut visit: impl FnMut(&mut dyn FnMut(i64, i64, u8))) -> Fingerprint {
  let (mut x0, mut y0, mut x1, mut y1, mut pop) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN, 0u64);
  visit(&mut |x, y, _| {
    x0 = x0.min(x);
    y0 = y0.min(y);
    x1 = x1.max(x);
    y1 = y1.max(y);
    pop += 1;
  });
  if pop == 0 {
    return Fingerprint::default();
  }
  let mut hash = 0u64;
  visit(&mut |x, y, s| hash = hash.wrapping_add(mix(x - x0, y - y0, s)));
  Fingerprint { population: pop, w: x1 - x0 + 1, h: y1 - y0 + 1, hash }
}

/// Fingerprint of a dense grid.
pub fn grid_fingerprint(g: &Grid) -> Fingerprint {
  fingerprint(|f| {
    for y in 0..g.h {
      for x in 0..g.w {
        let c = g.get(x, y);
        if c != 0 {
          f(x as i64, y as i64, c);
        }
      }
    }
  })
}

impl Engine {
  /// Fingerprint of node `(id, l)`.
  pub fn fingerprint(&self, id: u32, l: usize) -> Fingerprint {
    fingerprint(|f| self.for_each_cell(id, l, 0, 0, &mut |x, y, s| f(x, y, s)))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A slow result is read back for its own step and for no other, whatever the step.
  #[test]
  fn a_slow_result_belongs_to_its_step() {
    for k in 0..=62usize {
      for id in [0u32, 1, 12345, SLOW_ID_MASK - 2] {
        let w = slow_pack(k, id);
        assert_eq!(slow_unpack(w, k), id, "step {k}, ID {id}");
        for other in [0usize, 1, 17, 61, 62] {
          if other != k {
            assert_eq!(slow_unpack(w, other), NONE, "a result of step {k} read for step {other}");
          }
        }
      }
      // no room for the ID, nothing memoized; and "none" is none for every step
      assert_eq!(slow_pack(k, SLOW_ID_MASK - 1), NONE);
      assert_eq!(slow_pack(k, NONE), NONE);
      assert_eq!(slow_unpack(NONE, k), NONE);
      assert_eq!(slow_unpack(NONE - 1, k), NONE, "the parallel recursion's busy mark");
    }
  }

  /// The step changes without a look at the memo, and the results of a step are there again when
  /// the step is.
  #[test]
  fn results_follow_the_step_without_a_pass() {
    let rule = Rule::named("B3/S23").unwrap();
    let mut g = Grid::new(64, 64);
    let mut s = 0x9E37_79B9u64;
    for c in g.cells.iter_mut() {
      s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      *c = ((s >> 33) % 3 == 0) as u8;
    }
    let mut e = Engine::new(&rule, 3, 3);
    let (id, level) = e.from_grid(&g);
    let at = |e: &mut Engine, k: usize| {
      e.set_step(k);
      let (r, l, x, y) = e.step_root_fast(id, level, 0, 0, 0).expect("no node budget");
      (e.expand(r, l).cells, x, y)
    };
    let misses = |e: &Engine| e.levels.iter().map(|l| l.stats.misses).sum::<u64>();
    let first = at(&mut e, 4);
    // a step for which every level up to the root asks for full results: it leaves the slow
    // results of step 4 where they are
    let long = at(&mut e, 10);
    let before = misses(&e);
    assert_eq!(at(&mut e, 4), first);
    assert_eq!(misses(&e), before, "the slow results of step 4 were kept");
    // steps that write slow results of their own, in any order, give the same cells
    let short = at(&mut e, 2);
    assert_eq!(at(&mut e, 5), at(&mut e, 5));
    assert_eq!(at(&mut e, 4), first);
    assert_eq!(at(&mut e, 10), long);
    assert_eq!(at(&mut e, 2), short);
    assert_ne!(first, long);
  }

  #[test]
  fn bbox_equals_the_cells() {
    let rule = Rule::named("Hutton32b").unwrap();
    let mut s = 0x1234_5678u64;
    for trial in 0..60 {
      let (w, h) = (1 + trial * 13 % 211, 1 + trial * 29 % 173);
      let mut g = Grid::new(w, h);
      for _ in 0..(trial % 7 + 1) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let (x, y) = ((s >> 20) as usize % w, (s >> 40) as usize % h);
        g.set(x, y, 1 + (s >> 59) as u8 % 31);
      }
      let mut e = Engine::new(&rule, 3, 3);
      let (id, l) = e.from_grid(&g);
      let want = g.bbox().map(|(a, b, c, d)| (a as i64 + 5, b as i64 - 7, c as i64 + 5, d as i64 - 7));
      assert_eq!(e.bbox(id, l, 5, -7), want, "trial {trial}");
    }
  }
}
