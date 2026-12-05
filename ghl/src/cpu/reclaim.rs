//! Reclaiming the host's memory: mark what is reachable from the nodes still in use, rebuild the
//! tile store and every level's table with only those, and hand back the renumbering. The
//! reference engine never reclaims and grew to 148 M nodes (about 7 GB) on the replicator.
//!
//! The memo is a cache: a result whose node is dropped is dropped with it, which costs a relearning
//! transient, never correctness. With `keep_results` the results of reachable nodes are marked as
//! well, as Golly's collector does, so that the work stays memoized.
//!
//! A reclaim is a [`Job`] that can be run in parts: a front end that shows a universe at 500
//! frames a second cannot wait for one pass over a memo of millions of nodes. The job reads the
//! engine and builds the new tables beside the old ones, which stay in use until the last part
//! swaps them in, so that the engine can be looked at between two parts (not changed: a job that
//! finds the engine changed gives itself up, [`Job::stale`]). Nothing steps the universe between
//! two parts, so the job's whole length is a wait for the next frame: its work is that of what it
//! keeps, which it marks from the roots down, and a bit per node it drops ([`Kept`]), not a pass
//! over every node (80 ms for a memo of ten million nodes of which seven thousand were kept).
//!
//! With `keep_results`, what the last steps made is kept as well: the windows through which a
//! slow result was made ([`four_windows`]), from the nodes those steps took the results of
//! ([`Engine::last_steps`]). The next step asks for most of them again, and made them anew
//! after every reclaim (40 to 50 ms on a soup of 2560×1440 cells).

use std::time::Instant;

use super::hl::{Engine, Level, SLOW_ID_MASK};
use crate::tile::NONE;

/// Old ID to new ID, per level ([`Kept`]). Tiles are level `a`.
pub struct Remap {
  pub a: usize,
  levels: Vec<Kept>,
}

impl Remap {
  /// The new ID of node `(l, id)`; panics if it was dropped.
  pub fn node(&self, l: usize, id: u32) -> u32 {
    self.get(l, id).unwrap_or_else(|| panic!("node ({l}, {id}) was reclaimed while in use"))
  }
  pub fn get(&self, l: usize, id: u32) -> Option<u32> {
    self.levels.get(l)?.get(id)
  }
  /// Bytes the renumbering holds.
  pub fn bytes(&self) -> u64 {
    self.levels.iter().map(|k| k.bytes()).sum()
  }
}

/// What a reclaim did.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReclaimStats {
  pub tiles_before: u64,
  pub tiles_after: u64,
  pub nodes_before: u64,
  pub nodes_after: u64,
}

/// Drop `garbage` of `bytes` bytes on a thread of its own when that is much: giving gigabytes back
/// takes the allocator milliseconds, and a front end waits for a frame.
pub(crate) fn drop_later<T: Send + 'static>(garbage: T, bytes: u64) {
  if bytes >= 1 << 20 {
    let _ = std::thread::Builder::new().name("ghl-free".into()).spawn(move || drop(garbage));
  } else {
    drop(garbage);
  }
}

/// Keep only the nodes reachable from `roots` (pairs of level and ID), and the empty nodes.
pub fn reclaim(e: &mut Engine, roots: &[(usize, u32)], keep_results: bool) -> (Remap, ReclaimStats) {
  let mut job = Job::new(e, roots, keep_results, true);
  loop {
    if let Some(done) = job.run(e, None) {
      return done;
    }
  }
}

/// The four level-`(l-1)` windows, made of nine centred level-`(l-2)` nodes, through which the
/// recursion takes the slow result of a level-`l` node with children `c` (`Engine::four_centres`),
/// where they exist: `NONE` for a window that does not. Found, never made.
fn four_windows(e: &Engine, l: usize, c: [u32; 4]) -> [u32; 4] {
  let (l1, l2) = (&e.levels[l - 1], &e.levels[l - 2]);
  let mut g = [[0u32; 4]; 4];
  for q in 0..4 {
    let cc = l1.nodes[c[q] as usize].ch;
    let (ox, oy) = ((q & 1) * 2, (q >> 1) * 2);
    g[oy][ox] = cc[0];
    g[oy][ox + 1] = cc[1];
    g[oy + 1][ox] = cc[2];
    g[oy + 1][ox + 1] = cc[3];
  }
  let mut centre = [[NONE; 3]; 3];
  for cy in 0..3 {
    for cx in 0..3 {
      let ch = |id: u32| l2.nodes[id as usize].ch;
      let (p, q, r, t) = (ch(g[cy][cx]), ch(g[cy][cx + 1]), ch(g[cy + 1][cx]), ch(g[cy + 1][cx + 1]));
      match l2.find([p[3], q[2], r[1], t[0]]) {
        Some(x) => centre[cy][cx] = x,
        None => return [NONE; 4],
      }
    }
  }
  let find = |k: [u32; 4]| l1.find(k).unwrap_or(NONE);
  [
    find([centre[0][0], centre[0][1], centre[1][0], centre[1][1]]),
    find([centre[0][1], centre[0][2], centre[1][1], centre[1][2]]),
    find([centre[1][0], centre[1][1], centre[2][0], centre[2][1]]),
    find([centre[1][1], centre[1][2], centre[2][1], centre[2][2]]),
  ]
}

/// How far the job is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
  /// marking what is reachable, from a stack of the nodes still to look at
  Mark,
  /// rebuilding the tile store
  Tiles,
  /// rebuilding the levels, from the lowest
  Levels,
}

/// Which of a level's old IDs are kept, a bit each, and the new ID of each: its rank among those
/// kept (the kept nodes keep their order). The work of a reclaim is that of what it keeps, and a
/// pass over these words: a memo of ten million nodes of which a few thousand are kept is
/// reclaimed in a millisecond, where a pass over its nodes took eighty.
pub struct Kept {
  /// the old IDs: `n` of them
  n: usize,
  bits: Vec<u64>,
  /// IDs kept before each word of `bits` (once the marking is done)
  before: Vec<u32>,
}

impl Kept {
  fn new(n: usize) -> Kept {
    // (zeroed pages from the system: no pass over them)
    Kept { n, bits: vec![0; n.div_ceil(64)], before: Vec::new() }
  }
  /// Keep `id`: `true` if it was not kept yet.
  #[inline]
  fn set(&mut self, id: u32) -> bool {
    let w = &mut self.bits[id as usize >> 6];
    let m = 1u64 << (id & 63);
    let new = *w & m == 0;
    *w |= m;
    new
  }
  /// Count what is kept before each word (the marking is done).
  fn rank(&mut self) {
    let mut n = 0u32;
    self.before = self
      .bits
      .iter()
      .map(|w| {
        let b = n;
        n += w.count_ones();
        b
      })
      .collect();
  }
  fn count(&self) -> usize {
    self.bits.iter().map(|w| w.count_ones() as usize).sum()
  }
  /// The new ID of old `id`, if it is kept.
  #[inline]
  pub fn get(&self, id: u32) -> Option<u32> {
    let i = id as usize >> 6;
    let w = *self.bits.get(i)?;
    let b = id & 63;
    (w >> b & 1 != 0).then(|| self.before[i] + (w & ((1u64 << b) - 1)).count_ones())
  }
  /// The first kept ID at or after `id`.
  #[inline]
  fn next_from(&self, id: usize) -> Option<usize> {
    if id >= self.n {
      return None;
    }
    let mut i = id >> 6;
    let mut w = self.bits[i] & (!0u64 << (id & 63));
    while w == 0 {
      i += 1;
      w = *self.bits.get(i)?;
    }
    Some(i * 64 + w.trailing_zeros() as usize)
  }
  fn bytes(&self) -> u64 {
    (self.bits.capacity() * 8 + self.before.capacity() * 4) as u64
  }
}

/// The level in the making.
struct Building {
  level: usize,
  /// the old level, where the job took it from the engine (a reclaim that nothing else looks at)
  old: Option<Level>,
  new: Level,
  /// the next old ID to carry over from, and to carry the results of over from; the new nodes
  /// whose results are carried over
  next: usize,
  next_result: usize,
  made: usize,
}

/// A reclaim in progress ([`Job::run`] does a part of it within a time).
pub struct Job {
  a: usize,
  keep_results: bool,
  /// the least level whose slow results the recursion makes through four windows
  /// ([`four_windows`]): with results kept, those that exist are kept with the node
  slow_from: usize,
  /// the old levels are taken from the engine as the new ones are built: peak memory is that of a
  /// single pass, but nothing can look at the engine between two parts
  free_old: bool,
  roots: Vec<(usize, u32)>,
  top: usize,
  /// the engine's reclaims and nodes when the job began: a job whose engine changed is stale
  epoch: u64,
  nodes: usize,
  phase: Phase,
  /// what is kept, per level (the tiles at level `a`)
  kept: Vec<Kept>,
  /// the nodes kept whose children and results are still to be looked at
  stack: Vec<(u32, u32)>,
  fresh: Option<Engine>,
  /// the next old tile to carry over from
  tile_next: usize,
  built: Vec<Level>,
  level_next: usize,
  building: Option<Building>,
  stats: ReclaimStats,
}

/// Look at the clock once in this many steps.
const CHUNK: usize = 512;

impl Job {
  /// A job that keeps what is reachable from `roots`. With `free_old`, the engine's old levels go
  /// as the new are built (and nothing else may look at the engine until the job is done).
  pub fn new(e: &Engine, roots: &[(usize, u32)], keep_results: bool, free_old: bool) -> Job {
    let a = e.a;
    let top = e.levels.len();
    let kept: Vec<Kept> = (0..top).map(|l| if l < a { Kept::new(0) } else if l == a { Kept::new(e.num_tiles()) } else { Kept::new(e.levels[l].nodes.len()) }).collect();
    let mut job = Job {
      a,
      keep_results,
      slow_from: (e.step_log2() + 3).max(a + 3),
      free_old,
      roots: roots.to_vec(),
      top,
      epoch: e.reclaim_epoch(),
      nodes: e.total_nodes(),
      phase: Phase::Mark,
      kept,
      stack: Vec::new(),
      fresh: None,
      tile_next: 0,
      built: (0..top).map(|_| Level::default()).collect(),
      level_next: a + 1,
      building: None,
      stats: ReclaimStats { tiles_before: e.num_tiles() as u64, nodes_before: e.total_nodes() as u64, ..Default::default() },
    };
    // the empty tile, and the empty nodes that exist
    job.mark(a, 0);
    for (l, &z) in e.empty_ids().iter().enumerate() {
      if z != NONE {
        job.mark(l, z);
      }
    }
    for &(l, id) in roots {
      job.mark(l, id);
    }
    // with results kept, what the last steps made is kept too: the next ask for most of it again
    // (the root moved on, the content around it did not), and would make it anew
    if keep_results {
      for &(l, id) in &e.last_steps {
        job.mark(l, id);
      }
    }
    job
  }

  /// Keep node `(l, id)`, and look at it later if it was not kept yet.
  #[inline]
  fn mark(&mut self, l: usize, id: u32) {
    if l >= self.a && l < self.top && (id as usize) < self.kept[l].n && self.kept[l].set(id) && l > self.a {
      self.stack.push((l as u32, id));
    }
  }

  /// Has the engine changed since the job began (nodes added, another reclaim, other roots)? A
  /// job that is stale is dropped: what it marked may not hold any more.
  pub fn stale(&self, e: &Engine, roots: &[(usize, u32)]) -> bool {
    e.reclaim_epoch() != self.epoch || e.total_nodes() != self.nodes || e.levels.len() != self.top || self.roots != roots
  }

  /// Bytes the job holds.
  pub fn memory_bytes(&self) -> u64 {
    let kept: u64 = self.kept.iter().map(|k| k.bytes()).sum();
    let built: u64 = self.built.iter().map(|l| l.memory_bytes()).sum();
    kept + self.stack.capacity() as u64 * 8 + built + self.building.as_ref().map_or(0, |b| b.new.memory_bytes())
  }

  /// Go on until `until` (never: to the end). `Some` with the renumbering when the job is done and
  /// the engine holds the new tables.
  pub fn run(&mut self, e: &mut Engine, until: Option<Instant>) -> Option<(Remap, ReclaimStats)> {
    let mut steps = 0usize;
    let mut out_of_time = || {
      steps += 1;
      steps % CHUNK == 0 && until.is_some_and(|t| Instant::now() >= t)
    };
    let a = self.a;
    if self.phase == Phase::Mark {
      while let Some(&(l, id)) = self.stack.last() {
        if out_of_time() {
          return None;
        }
        self.stack.pop();
        let l = l as usize;
        let n = &e.levels[l].nodes[id as usize];
        let (ch, res, slow) = (n.ch, n.res, n.slow);
        for c in ch {
          self.mark(l - 1, c);
        }
        if self.keep_results {
          // the full result and the slow one, of whatever step
          for r in [res, if slow != NONE { slow & SLOW_ID_MASK } else { NONE }] {
            if r != NONE {
              self.mark(l - 1, r);
            }
          }
          // and the windows its slow result was made of, with theirs (which a step asks for when
          // the node itself is new: the root's padding, a node next to one that changed; a
          // window's children are its centres, and are kept with it)
          if l >= self.slow_from {
            for x in four_windows(e, l, ch) {
              if x != NONE {
                self.mark(l - 1, x);
              }
            }
          }
        }
      }
      for k in self.kept.iter_mut() {
        k.rank();
      }
      self.stack = Vec::new();
      self.phase = Phase::Tiles;
      // the tile store, kept in order
      let mut fresh = Engine::new(e.rule(), a, e.step_log2());
      fresh.set_floor(e.floor());
      self.fresh = Some(fresh);
    }
    if self.phase == Phase::Tiles {
      let w = e.geom.words();
      let old_tiles = e.tile_store();
      let fresh = self.fresh.as_mut().unwrap();
      let kept = &self.kept[a];
      while let Some(t) = kept.next_from(self.tile_next) {
        if out_of_time() {
          return None;
        }
        let id = fresh.tile(&old_tiles[t * w..(t + 1) * w]);
        debug_assert_eq!(Some(id), kept.get(t as u32), "a kept tile's new ID is its rank");
        self.tile_next = t + 1;
      }
      self.tile_next = usize::MAX;
      self.phase = Phase::Levels;
    }
    // nodes, level by level, in the order of their old IDs
    while self.level_next < self.top {
      if self.building.is_none() {
        let l = self.level_next;
        let mut new = Level::default();
        new.stats = e.levels[l].stats;
        // (room for all of them at once: the table is not filled again at each doubling)
        new.reserve(self.kept[l].count());
        let old = if self.free_old { Some(std::mem::take(&mut e.levels[l])) } else { None };
        self.building = Some(Building { level: l, old, new, next: 0, next_result: 0, made: 0 });
      }
      let b = self.building.as_mut().unwrap();
      let l = b.level;
      let old: &Level = b.old.as_ref().unwrap_or(&e.levels[l]);
      let (kept, below) = (&self.kept[l], &self.kept[l - 1]);
      let child = |c: u32| below.get(c).expect("the children of a node kept are kept");
      while let Some(id) = kept.next_from(b.next) {
        if out_of_time() {
          return None;
        }
        b.next = id + 1;
        let c = old.nodes[id].ch;
        b.new.push([child(c[0]), child(c[1]), child(c[2]), child(c[3])]);
      }
      b.next = usize::MAX;
      // results: kept when the result node survived
      while let Some(id) = kept.next_from(b.next_result) {
        if out_of_time() {
          return None;
        }
        b.next_result = id + 1;
        let m = b.made;
        b.made += 1;
        let n = &old.nodes[id];
        if n.res != NONE {
          b.new.nodes[m].res = below.get(n.res).unwrap_or(NONE);
        }
        if n.slow != NONE {
          // (the step it is for stays with it)
          if let Some(r) = below.get(n.slow & SLOW_ID_MASK) {
            b.new.nodes[m].slow = n.slow & !SLOW_ID_MASK | r;
          }
        }
      }
      let b = self.building.take().unwrap();
      self.built[l] = b.new;
      if let Some(old) = b.old {
        let bytes = old.memory_bytes();
        drop_later(old, bytes);
      }
      self.level_next += 1;
    }
    // done: the new tables take the old ones' place, and the old go to a thread that frees them
    let fresh = self.fresh.take().unwrap();
    let old = std::mem::replace(&mut e.levels, std::mem::take(&mut self.built));
    let old_bytes = old.iter().map(|l| l.memory_bytes()).sum::<u64>();
    drop_later(old, old_bytes);
    let old_bytes = (e.tiles.capacity() + e.tile_pop.capacity() + e.tile_slots.capacity()) as u64 * 4;
    let (tiles, pop, slots) = fresh.into_tile_parts();
    let old = (std::mem::replace(&mut e.tiles, tiles), std::mem::replace(&mut e.tile_pop, pop), std::mem::replace(&mut e.tile_slots, slots));
    drop_later(old, old_bytes);
    let remap = Remap { a, levels: std::mem::take(&mut self.kept) };
    e.remap_empty(&remap);
    e.reset_node_count();
    e.count_reclaim();
    self.stats.tiles_after = e.num_tiles() as u64;
    self.stats.nodes_after = e.total_nodes() as u64;
    Some((remap, self.stats))
  }
}

impl Engine {
  /// After a reclaim: the nodes that are left count as created.
  pub(crate) fn reset_node_count(&mut self) {
    let n: usize = self.levels.iter().map(|l| l.len()).sum();
    self.set_node_count(n as u64);
    self.clear_short();
  }
}
