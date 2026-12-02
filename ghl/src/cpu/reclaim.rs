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
//! finds the engine changed gives itself up, [`Job::stale`]).

use std::time::Instant;

use super::hl::{Engine, Level, SLOW_ID_MASK};
use crate::tile::NONE;

/// Old ID to new ID, per level (`NONE` for a dropped node). Tiles are level `a`.
pub struct Remap {
  pub a: usize,
  pub levels: Vec<Vec<u32>>,
}

impl Remap {
  /// The new ID of node `(l, id)`; panics if it was dropped.
  pub fn node(&self, l: usize, id: u32) -> u32 {
    let n = self.levels[l][id as usize];
    assert!(n != NONE, "node ({l}, {id}) was reclaimed while in use");
    n
  }
  pub fn get(&self, l: usize, id: u32) -> Option<u32> {
    self.levels.get(l).and_then(|v| v.get(id as usize)).copied().filter(|&n| n != NONE)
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

/// How far the job is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
  /// marking what is reachable
  Mark,
  /// rebuilding the tile store
  Tiles,
  /// rebuilding the levels, from the lowest
  Levels,
}

/// The level in the making.
struct Building {
  level: usize,
  /// the old level, where the job took it from the engine (a reclaim that nothing else looks at)
  old: Option<Level>,
  new: Level,
  map: Vec<u32>,
  /// the next old node to carry over, and the next whose result to carry over
  next: usize,
  next_result: usize,
}

/// A reclaim in progress ([`Job::run`] does a part of it within a time).
pub struct Job {
  keep_results: bool,
  /// the old levels are taken from the engine as the new ones are built: peak memory is that of a
  /// single pass, but nothing can look at the engine between two parts
  free_old: bool,
  roots: Vec<(usize, u32)>,
  top: usize,
  /// the engine's reclaims and nodes when the job began: a job whose engine changed is stale
  epoch: u64,
  nodes: usize,
  phase: Phase,
  marked: Vec<Vec<bool>>,
  /// the next node to look at, in the level being marked (the levels are marked from the top)
  mark_level: usize,
  mark_next: usize,
  fresh: Option<Engine>,
  tile_map: Vec<u32>,
  tile_next: usize,
  /// the maps from old to new IDs of the levels done, and the levels themselves
  maps: Vec<Vec<u32>>,
  built: Vec<Level>,
  level_next: usize,
  building: Option<Building>,
  stats: ReclaimStats,
}

/// Nodes carried over between two looks at the clock.
const CHUNK: usize = 512;

impl Job {
  /// A job that keeps what is reachable from `roots`. With `free_old`, the engine's old levels go
  /// as the new are built (and nothing else may look at the engine until the job is done).
  pub fn new(e: &Engine, roots: &[(usize, u32)], keep_results: bool, free_old: bool) -> Job {
    let a = e.a;
    let top = e.levels.len();
    let mut marked: Vec<Vec<bool>> = (0..top).map(|l| if l < a { Vec::new() } else if l == a { vec![false; e.num_tiles()] } else { vec![false; e.levels[l].nodes.len()] }).collect();
    marked[a][0] = true;
    // the empty nodes that exist are kept
    for (l, &z) in e.empty_ids().iter().enumerate() {
      if l >= a && z != NONE {
        marked[l][z as usize] = true;
      }
    }
    for &(l, id) in roots {
      if l >= a && (id as usize) < marked[l].len() {
        marked[l][id as usize] = true;
      }
    }
    Job {
      keep_results,
      free_old,
      roots: roots.to_vec(),
      top,
      epoch: e.reclaim_epoch(),
      nodes: e.total_nodes(),
      phase: Phase::Mark,
      marked,
      mark_level: top.saturating_sub(1),
      mark_next: 0,
      fresh: None,
      tile_map: Vec::new(),
      tile_next: 0,
      maps: vec![Vec::new(); top],
      built: (0..top).map(|_| Level::default()).collect(),
      level_next: a + 1,
      building: None,
      stats: ReclaimStats { tiles_before: e.num_tiles() as u64, nodes_before: e.total_nodes() as u64, ..Default::default() },
    }
  }

  /// Has the engine changed since the job began (nodes added, another reclaim, other roots)? A
  /// job that is stale is dropped: what it marked may not hold any more.
  pub fn stale(&self, e: &Engine, roots: &[(usize, u32)]) -> bool {
    e.reclaim_epoch() != self.epoch || e.total_nodes() != self.nodes || e.levels.len() != self.top || self.roots != roots
  }

  /// Bytes the job holds.
  pub fn memory_bytes(&self) -> u64 {
    let marks: usize = self.marked.iter().map(|m| m.len()).sum();
    let maps: usize = self.maps.iter().map(|m| m.len() * 4).sum::<usize>() + self.tile_map.len() * 4;
    let built: u64 = self.built.iter().map(|l| l.memory_bytes()).sum();
    marks as u64 + maps as u64 + built + self.building.as_ref().map_or(0, |b| b.new.memory_bytes() + b.map.len() as u64 * 4)
  }

  /// Go on until `until` (never: to the end). `Some` with the renumbering when the job is done and
  /// the engine holds the new tables.
  pub fn run(&mut self, e: &mut Engine, until: Option<Instant>) -> Option<(Remap, ReclaimStats)> {
    let out_of_time = |n: usize| n % CHUNK == 0 && until.is_some_and(|t| Instant::now() >= t);
    let a = e.a;
    if self.phase == Phase::Mark {
      while self.mark_level > a {
        let l = self.mark_level;
        let len = e.levels[l].nodes.len();
        while self.mark_next < len {
          let id = self.mark_next;
          if out_of_time(id) {
            return None;
          }
          self.mark_next += 1;
          if !self.marked[l][id] {
            continue;
          }
          let n = &e.levels[l].nodes[id];
          for &c in &n.ch {
            self.marked[l - 1][c as usize] = true;
          }
          if self.keep_results {
            // the full result and the slow one, of whatever step
            for r in [n.res, if n.slow != NONE { n.slow & SLOW_ID_MASK } else { NONE }] {
              if r != NONE {
                self.marked[l - 1][r as usize] = true;
              }
            }
          }
        }
        self.mark_level -= 1;
        self.mark_next = 0;
      }
      self.phase = Phase::Tiles;
      // the tile store, kept in order
      let mut fresh = Engine::new(e.rule(), a, e.step_log2());
      fresh.set_floor(e.floor());
      self.fresh = Some(fresh);
      self.tile_map = vec![NONE; e.num_tiles()];
    }
    if self.phase == Phase::Tiles {
      let w = e.geom.words();
      let old_n = e.num_tiles();
      let old_tiles = e.tile_store();
      let fresh = self.fresh.as_mut().unwrap();
      while self.tile_next < old_n {
        let t = self.tile_next;
        if out_of_time(t) {
          return None;
        }
        if self.marked[a][t] {
          self.tile_map[t] = fresh.tile(&old_tiles[t * w..(t + 1) * w]);
        }
        self.tile_next += 1;
      }
      self.maps[a] = std::mem::take(&mut self.tile_map);
      self.phase = Phase::Levels;
    }
    // nodes, level by level, in the order of their old IDs
    while self.level_next < self.top {
      if self.building.is_none() {
        let l = self.level_next;
        let mut new = Level::default();
        new.stats = e.levels[l].stats;
        let old = if self.free_old { Some(std::mem::take(&mut e.levels[l])) } else { None };
        let count = old.as_ref().map_or(e.levels[l].nodes.len(), |o| o.nodes.len());
        self.building = Some(Building { level: l, old, new, map: vec![NONE; count], next: 0, next_result: 0 });
      }
      let b = self.building.as_mut().unwrap();
      let l = b.level;
      let old: &Level = b.old.as_ref().unwrap_or(&e.levels[l]);
      let count = b.map.len();
      let below = &self.maps[l - 1];
      while b.next < count {
        let id = b.next;
        if out_of_time(id) {
          return None;
        }
        b.next += 1;
        if !self.marked[l][id] {
          continue;
        }
        let c = old.nodes[id].ch;
        let nc = [below[c[0] as usize], below[c[1] as usize], below[c[2] as usize], below[c[3] as usize]];
        b.map[id] = b.new.push(nc);
      }
      // results: kept when the result node survived
      while b.next_result < count {
        let id = b.next_result;
        if out_of_time(id) {
          return None;
        }
        b.next_result += 1;
        let m = b.map[id];
        if m == NONE {
          continue;
        }
        let n = &old.nodes[id];
        if n.res != NONE {
          b.new.nodes[m as usize].res = below[n.res as usize];
        }
        if n.slow != NONE {
          // (the step it is for stays with it)
          let r = below[(n.slow & SLOW_ID_MASK) as usize];
          if r != NONE {
            b.new.nodes[m as usize].slow = n.slow & !SLOW_ID_MASK | r;
          }
        }
      }
      let b = self.building.take().unwrap();
      self.maps[l] = b.map;
      self.built[l] = b.new;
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
    let marked = std::mem::take(&mut self.marked);
    drop_later(marked, self.stats.nodes_before);
    let levels = std::mem::take(&mut self.maps);
    e.remap_empty(&levels);
    e.reset_node_count();
    e.count_reclaim();
    self.stats.tiles_after = e.num_tiles() as u64;
    self.stats.nodes_after = e.total_nodes() as u64;
    Some((Remap { a, levels }, self.stats))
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
