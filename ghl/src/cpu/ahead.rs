//! The memo's tables made larger ahead of need, in parts between strides.
//!
//! A level's node table doubles when it is half full, and its node array when it is full; so do
//! the tile store's table and arrays. Done at once inside a stride, a doubling holds the stride
//! for as long as the level is large, where no interrupt reaches it: a rehash of every node and a
//! copy of the array, 30 + 10 ms at a million nodes and 65 + 22 ms at two million on the
//! evaluation machine. Here the larger table is made while the strides go on with the old one:
//! once a large table is a third full ([`Engine::grow_turn`] in the time a run within a budget
//! leaves between strides) its slots are laid out, then the nodes placed in it a part at a time,
//! the nodes the strides added meanwhile with them, and the table takes the old one's place in
//! the turn that places the last. A larger node array has its pages touched in parts; the nodes
//! are copied into it at once, since a stride writes their results, but into memory that is ready
//! and on several threads. The tile store's tiles do not change once made, so its arrays are
//! copied in parts as well. A stride that reaches a doubling all the same does it at once as
//! before, and what was made ahead for it is let go. A reclaim lets go of all of it: it builds
//! tables of its own.

use std::time::Instant;

use super::{
  hl::{node_hash, slot_tag, Engine, Level, Node, EMPTY_SLOT, NODE_BYTES},
  reclaim::drop_later,
};
use crate::tile::{tile_hash, NONE};

/// Tables of fewer slots double at once: their rehash takes a millisecond or two at the most.
const MIN_SLOTS: usize = 1 << 17;
/// Node arrays and tile arrays of fewer entries double at once.
const MIN_ENTRIES: usize = 1 << 16;

/// Slots laid out, pages touched and entries placed or copied between two looks at the clock.
const SLOT_CHUNK: usize = 1 << 15;
const TOUCH_CHUNK: usize = 1 << 13;
const PLACE_CHUNK: usize = 1 << 12;

/// A level's table at twice its size, in the making.
pub(crate) struct TableAhead {
  /// `n` slots in the end: laid out (empty) up to their length, then the nodes placed up to `placed`
  slots: Vec<u64>,
  n: usize,
  placed: usize,
}

/// A level's node array at twice its capacity, its pages touched up to `touched` nodes.
pub(crate) struct NodesAhead {
  nodes: Vec<Node>,
  touched: usize,
}

/// The tile store's table at twice its size, in the making.
pub(crate) struct TileTableAhead {
  slots: Vec<u32>,
  n: usize,
  placed: usize,
}

/// The tile store's arrays at twice their capacity, the tiles copied up to `copied`.
pub(crate) struct TileArraysAhead {
  tiles: Vec<u32>,
  pop: Vec<u32>,
  copied: usize,
}

impl TableAhead {
  fn bytes(&self) -> u64 {
    self.slots.capacity() as u64 * 8
  }
}
impl NodesAhead {
  fn bytes(&self) -> u64 {
    self.nodes.capacity() as u64 * NODE_BYTES
  }
}
impl TileTableAhead {
  fn bytes(&self) -> u64 {
    self.slots.capacity() as u64 * 4
  }
}
impl TileArraysAhead {
  fn bytes(&self) -> u64 {
    (self.tiles.capacity() + self.pop.capacity()) as u64 * 4
  }
}

/// `src` into `dst` (empty, with room for it), on several threads when it is large.
fn copy_nodes(src: &[Node], dst: &mut Vec<Node>) {
  let n = src.len();
  assert!(dst.is_empty() && dst.capacity() >= n);
  let threads = if n as u64 * NODE_BYTES >= 8 << 20 { std::thread::available_parallelism().map_or(1, |p| p.get()).min(4) } else { 1 };
  let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
  // SAFETY: `dst` has room for `n` nodes and does not overlap `src`; each thread copies a range of
  // its own; a node is plain data (its population count is an atomic of no more than its bits)
  unsafe {
    if threads == 1 {
      std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), n);
    } else {
      let per = n.div_ceil(threads);
      std::thread::scope(|sc| {
        for t in 1..threads {
          let (a, b) = (t * per, ((t + 1) * per).min(n));
          if a < b {
            sc.spawn(move || std::ptr::copy_nonoverlapping((s as *const Node).add(a), (d as *mut Node).add(a), b - a));
          }
        }
        std::ptr::copy_nonoverlapping(s as *const Node, d as *mut Node, per.min(n));
      });
    }
    dst.set_len(n);
  }
}

impl Level {
  /// Bytes the level holds for its tables in the making.
  pub(super) fn ahead_bytes(&self) -> u64 {
    self.table_ahead.as_ref().map_or(0, |a| a.bytes()) + self.nodes_ahead.as_ref().map_or(0, |a| a.bytes())
  }

  /// Let go of the larger table in the making: the table is about to double at once.
  pub(super) fn drop_table_ahead(&mut self) {
    if let Some(a) = self.table_ahead.take() {
      let bytes = a.bytes();
      drop_later(a, bytes);
    }
  }

  /// Is a larger table or node array due and not begun?
  fn ahead_due(&self) -> bool {
    (self.table_ahead.is_none() && self.slots.len() >= MIN_SLOTS && self.nodes.len() * 3 > self.slots.len())
      || (self.nodes_ahead.is_none() && self.nodes.capacity() >= MIN_ENTRIES && self.nodes.len() * 3 > self.nodes.capacity() * 2)
  }

  fn ahead_pending(&self) -> bool {
    self.table_ahead.is_some() || self.nodes_ahead.is_some()
  }

  /// Begin what is due within `free` bytes, which it lessens: a table twice as large once the
  /// table is a third full, a node array twice as large once the array is two thirds full.
  fn begin_ahead(&mut self, free: &mut u64) {
    if self.table_ahead.is_none() && self.slots.len() >= MIN_SLOTS && self.nodes.len() * 3 > self.slots.len() {
      let n = self.slots.len() * 2;
      let bytes = n as u64 * 8;
      let mut slots = Vec::new();
      if bytes <= *free && slots.try_reserve_exact(n).is_ok() {
        *free -= bytes;
        self.table_ahead = Some(Box::new(TableAhead { slots, n, placed: 0 }));
      }
    }
    if self.nodes_ahead.is_none() && self.nodes.capacity() >= MIN_ENTRIES && self.nodes.len() * 3 > self.nodes.capacity() * 2 {
      let cap = self.nodes.capacity() * 2;
      let bytes = cap as u64 * NODE_BYTES;
      let mut nodes = Vec::new();
      if bytes <= *free && nodes.try_reserve_exact(cap).is_ok() {
        *free -= bytes;
        self.nodes_ahead = Some(Box::new(NodesAhead { nodes, touched: 0 }));
      }
    }
  }

  /// Work on what is in the making until `until`: `true` when nothing is left of it.
  fn ahead_turn(&mut self, until: Instant) -> bool {
    if let Some(a) = self.table_ahead.as_mut() {
      while a.slots.len() < a.n {
        let k = SLOT_CHUNK.min(a.n - a.slots.len());
        a.slots.extend(std::iter::repeat_n(EMPTY_SLOT, k));
        if Instant::now() >= until {
          return false;
        }
      }
      let (mask, shift) = (a.n - 1, 64 - a.n.trailing_zeros());
      loop {
        let end = (a.placed + PLACE_CHUNK).min(self.nodes.len());
        for id in a.placed..end {
          let hash = node_hash(self.nodes[id].ch);
          let mut h = (hash >> shift) as usize;
          while a.slots[h] as u32 != NONE {
            h = (h + 1) & mask;
          }
          a.slots[h] = slot_tag(hash) | id as u64;
        }
        a.placed = end;
        if end == self.nodes.len() {
          break;
        }
        if Instant::now() >= until {
          return false;
        }
      }
      // every node is in it: it takes the old table's place
      let a = self.table_ahead.take().unwrap();
      let old = std::mem::replace(&mut self.slots, a.slots);
      self.shift = shift;
      let bytes = old.capacity() as u64 * 8;
      drop_later(old, bytes);
    }
    if let Some(a) = self.nodes_ahead.as_mut() {
      let cap = a.nodes.capacity();
      while a.touched < cap {
        let k = TOUCH_CHUNK.min(cap - a.touched);
        // SAFETY: within the array's capacity, past its length (0): bytes nobody reads yet
        unsafe { std::ptr::write_bytes(a.nodes.as_mut_ptr().add(a.touched), 0, k) };
        a.touched += k;
        if Instant::now() >= until {
          return false;
        }
      }
      let mut a = self.nodes_ahead.take().unwrap();
      // (an array that doubled at once meanwhile may be as large already)
      if cap > self.nodes.capacity() {
        copy_nodes(&self.nodes, &mut a.nodes);
        let old = std::mem::replace(&mut self.nodes, a.nodes);
        let bytes = old.capacity() as u64 * NODE_BYTES;
        drop_later(old, bytes);
      } else {
        let bytes = a.bytes();
        drop_later(a, bytes);
      }
    }
    true
  }
}

impl Engine {
  /// Bytes the tile store holds for its tables in the making.
  pub(super) fn tiles_ahead_bytes(&self) -> u64 {
    self.tile_table_ahead.as_ref().map_or(0, |a| a.bytes()) + self.tile_arrays_ahead.as_ref().map_or(0, |a| a.bytes())
  }

  /// Let go of the tile store's tables in the making: its table doubles at once (`table`), or the
  /// tiles were renumbered (a reclaim: all of it).
  pub(super) fn drop_tiles_ahead(&mut self, table: bool, arrays: bool) {
    if let Some(a) = self.tile_table_ahead.take_if(|_| table) {
      let bytes = a.bytes();
      drop_later(a, bytes);
    }
    if let Some(a) = self.tile_arrays_ahead.take_if(|_| arrays) {
      let bytes = a.bytes();
      drop_later(a, bytes);
    }
  }

  fn tiles_ahead_due(&self) -> bool {
    let n = self.num_tiles();
    (self.tile_table_ahead.is_none() && self.tile_slots.len() >= MIN_SLOTS && n * 3 > self.tile_slots.len()) || (self.tile_arrays_ahead.is_none() && self.tile_pop.capacity() >= MIN_ENTRIES && n * 3 > self.tile_pop.capacity() * 2)
  }

  /// Is some table or array of the memo to be made larger ahead of need, or in the making?
  pub(crate) fn growth_due(&self) -> bool {
    self.tile_table_ahead.is_some() || self.tile_arrays_ahead.is_some() || self.tiles_ahead_due() || self.levels.iter().any(|lv| lv.ahead_pending() || lv.ahead_due())
  }

  /// Make the memo's tables larger ahead of need until `until` (see the module's notes): what is
  /// due is begun within the memory limit, and what is begun goes on. `true` when nothing is left
  /// to do. Between strides only: a stride holds pointers into the tables.
  pub(crate) fn grow_turn(&mut self, until: Instant) -> bool {
    let mut free = self.memory_limit().saturating_sub(self.memory_bytes());
    for lv in self.levels.iter_mut() {
      if lv.ahead_due() {
        lv.begin_ahead(&mut free);
      }
    }
    self.begin_tiles_ahead(&mut free);
    let mut done = true;
    for lv in self.levels.iter_mut() {
      if lv.ahead_pending() && !lv.ahead_turn(until) {
        done = false;
        break;
      }
    }
    if done {
      done = self.tiles_ahead_turn(until);
    }
    self.refresh_allow();
    done
  }

  fn begin_tiles_ahead(&mut self, free: &mut u64) {
    let n = self.num_tiles();
    if self.tile_table_ahead.is_none() && self.tile_slots.len() >= MIN_SLOTS && n * 3 > self.tile_slots.len() {
      let slots_n = self.tile_slots.len() * 2;
      let bytes = slots_n as u64 * 4;
      let mut slots = Vec::new();
      if bytes <= *free && slots.try_reserve_exact(slots_n).is_ok() {
        *free -= bytes;
        self.tile_table_ahead = Some(Box::new(TileTableAhead { slots, n: slots_n, placed: 0 }));
      }
    }
    if self.tile_arrays_ahead.is_none() && self.tile_pop.capacity() >= MIN_ENTRIES && n * 3 > self.tile_pop.capacity() * 2 {
      let cap = self.tile_pop.capacity() * 2;
      let w = self.geom.words();
      let bytes = (cap * (w + 1)) as u64 * 4;
      let (mut tiles, mut pop) = (Vec::new(), Vec::new());
      if bytes <= *free && tiles.try_reserve_exact(cap * w).is_ok() && pop.try_reserve_exact(cap).is_ok() {
        *free -= bytes;
        self.tile_arrays_ahead = Some(Box::new(TileArraysAhead { tiles, pop, copied: 0 }));
      }
    }
  }

  fn tiles_ahead_turn(&mut self, until: Instant) -> bool {
    let w = self.geom.words();
    if let Some(a) = self.tile_table_ahead.as_mut() {
      while a.slots.len() < a.n {
        let k = SLOT_CHUNK.min(a.n - a.slots.len());
        a.slots.extend(std::iter::repeat_n(NONE, k));
        if Instant::now() >= until {
          return false;
        }
      }
      let mask = a.n - 1;
      let n = self.tile_pop.len();
      loop {
        let end = (a.placed + PLACE_CHUNK).min(n);
        for id in a.placed..end {
          let mut h = tile_hash(&self.tiles[id * w..(id + 1) * w]) as usize & mask;
          while a.slots[h] != NONE {
            h = (h + 1) & mask;
          }
          a.slots[h] = id as u32;
        }
        a.placed = end;
        if end == n {
          break;
        }
        if Instant::now() >= until {
          return false;
        }
      }
      let a = self.tile_table_ahead.take().unwrap();
      let old = std::mem::replace(&mut self.tile_slots, a.slots);
      let bytes = old.capacity() as u64 * 4;
      drop_later(old, bytes);
    }
    if let Some(a) = self.tile_arrays_ahead.as_mut() {
      // (tiles do not change once made: what was copied stays right)
      let n = self.tile_pop.len();
      loop {
        let end = (a.copied + PLACE_CHUNK).min(n);
        a.tiles.extend_from_slice(&self.tiles[a.copied * w..end * w]);
        a.pop.extend_from_slice(&self.tile_pop[a.copied..end]);
        a.copied = end;
        if end == n {
          break;
        }
        if Instant::now() >= until {
          return false;
        }
      }
      let a = self.tile_arrays_ahead.take().unwrap();
      if a.pop.capacity() > self.tile_pop.capacity() {
        let old = (std::mem::replace(&mut self.tiles, a.tiles), std::mem::replace(&mut self.tile_pop, a.pop));
        let bytes = (old.0.capacity() + old.1.capacity()) as u64 * 4;
        drop_later(old, bytes);
      } else {
        let bytes = a.bytes();
        drop_later(a, bytes);
      }
    }
    true
  }
}

#[cfg(test)]
mod tests {
  use std::time::Instant;

  use crate::{cpu::Engine, rule::Rule};

  fn key(i: u32) -> [u32; 4] {
    [i, i.wrapping_mul(7) ^ 0x55, i >> 3, 1]
  }

  /// A level and the tile store doubled ahead of need, a sliver of work at a time, while nodes,
  /// results and tiles are added between the turns: every node and tile is found where it was,
  /// what was written meanwhile is kept, and nothing doubled at once.
  #[test]
  fn tables_grow_ahead_in_parts() {
    let rule = Rule::named("B3/S23").unwrap();
    let mut e = Engine::new(&rule, 4, 8);
    let l = e.a + 1;
    let w = e.geom.words();
    let tile = |i: u32| -> Vec<u32> { (0..w as u32).map(|j| i.wrapping_mul(2654435761) ^ j.wrapping_mul(40503) ^ (i << 1)).collect() };
    // a table past a third full (200,000 nodes in 2^19 slots) and an array past two thirds
    let (n0, n1) = (200_000u32, 250_000u32);
    let ids: Vec<u32> = (0..n0).map(|i| e.intern(l, key(i))).collect();
    let tiles: Vec<u32> = (0..100_000u32).map(|i| e.tile(&tile(i))).collect();
    let (slots0, cap0) = (e.levels[l].slots.len(), e.levels[l].nodes.capacity());
    let (tslots0, tcap0) = (e.tile_slots.len(), e.tile_pop.capacity());
    assert!(n0 as usize * 3 > slots0 && n0 as usize * 3 > cap0 * 2, "{slots0} slots, {cap0} nodes of room");
    assert!(e.growth_due());
    let mut ids = ids;
    let mut next = n0;
    let mut turns = 0;
    let mut written = std::collections::HashMap::new();
    loop {
      // (a turn that is out of time at once does a chunk of work)
      let done = e.grow_turn(Instant::now());
      turns += 1;
      if done {
        break;
      }
      // the strides go on meanwhile: nodes, results, tiles
      for _ in 0..200 {
        if next < n1 {
          ids.push(e.intern(l, key(next)));
          next += 1;
        }
      }
      let lv = &mut e.levels[l];
      let r = (turns as usize * 7919) % lv.nodes.len();
      lv.nodes[r].res = turns ^ 0xABC;
      written.insert(r, turns ^ 0xABC);
      assert!(turns < 100_000, "the growth did not end");
    }
    assert!(turns > 10, "{turns} turns: the work was not cut in parts");
    let lv = &e.levels[l];
    assert_eq!(lv.slots.len(), slots0 * 2, "the table doubled ahead");
    assert_eq!(lv.nodes.capacity(), cap0 * 2, "the node array doubled ahead");
    assert_eq!(e.tile_slots.len(), tslots0 * 2);
    assert_eq!(e.tile_pop.capacity(), tcap0 * 2);
    for (i, &id) in ids.iter().enumerate() {
      assert_eq!(e.levels[l].find(key(i as u32)), Some(id), "node {i}");
      assert_eq!(e.levels[l].nodes[id as usize].ch, key(i as u32));
    }
    for (&r, &v) in &written {
      assert_eq!(e.levels[l].nodes[r].res, v, "the result written to node {r} between two turns");
    }
    for (i, &id) in tiles.iter().enumerate() {
      assert_eq!(e.tile(&tile(i as u32)), id, "tile {i}");
      assert_eq!(e.tile_words(id), &tile(i as u32)[..]);
    }
    // nodes and tiles added after the swap land in the new tables
    let more = e.intern(l, key(n1 + 1));
    assert_eq!(e.levels[l].find(key(n1 + 1)), Some(more));
    assert!(!e.growth_due() || e.levels[l].nodes.len() * 3 > e.levels[l].slots.len());
  }
}
