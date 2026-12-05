//! The depth-first recursion on several threads.
//!
//! A step's work is a tree of RESULT requests of which most are independent: the nine windows of a
//! node's first half-step, then the four of its second. The threads share the engine's tables for
//! the length of a step:
//!
//! * **Inserts without locks.** Room is reserved before the step (every level's nodes and table,
//!   the tile store), so nothing moves while threads run. A thread that finds a key absent claims
//!   the empty slot with a compare-and-swap, takes the next free ID, writes the node and only then
//!   publishes the ID in the slot; a thread that meets a claimed slot with its key's hash waits for
//!   the ID. A step that runs out of the reserved room is abandoned by every thread (what it
//!   memoized stays) and tried again with more.
//! * **A result is computed once.** A node's result slot is claimed the same way: the thread that
//!   takes it from "none" to "busy" computes it, the others wait for the value. A thread waits only
//!   for nodes below the one it is computing, so no two wait for each other.
//! * **Large requests are offered to idle threads.** From the fork level up, the requests of a
//!   half-step are put on a queue as one group, from which the thread that made it and any idle
//!   thread take one request at a time; idle threads take from the oldest group, the largest work.
//!
//! The results are the serial recursion's: the same nodes by content, numbered in another order.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::cellwin::CellWin;
use super::hl::{node_hash, slow_pack, slot_tag, slow_unpack, Engine, Node, EMPTY_SLOT};
use crate::tile::{tile_hash, TileGeom, NONE};

/// A result or a slot that a thread is writing.
const BUSY: u32 = NONE - 1;

/// One level as the threads of a step see it.
struct PLevel {
  nodes: *mut Node,
  cap: usize,
  len: AtomicUsize,
  slots: *const AtomicU64,
  mask: usize,
  shift: u32,
}

/// The tile store as the threads of a step see it.
struct PTiles {
  words: *mut u32,
  pop: *mut u32,
  cap: usize,
  len: AtomicUsize,
  slots: *const AtomicU32,
  mask: usize,
  /// words per tile, words per plane, planes
  w: usize,
  wpp: usize,
  planes: usize,
}

/// The requests of a half-step, offered to every thread.
struct Group {
  level: usize,
  ids: [u32; 9],
  n: usize,
  next: AtomicUsize,
}

struct Shared<'a> {
  levels: Vec<PLevel>,
  tiles: PTiles,
  a: usize,
  step_log2: usize,
  geom: TileGeom,
  /// requests of this level and above are offered to idle threads
  fork: usize,
  /// a level or the tile store ran out of the room reserved for the step
  full: AtomicBool,
  /// the time allowed is over: the step is stopped as if full
  paused: AtomicBool,
  started: std::time::Instant,
  /// seconds after which the thread that started the step stops it (0: never)
  slice: f64,
  cancel: Option<&'a AtomicBool>,
  queue: Mutex<VecDeque<Arc<Group>>>,
  queued: AtomicUsize,
  /// threads parked for want of work, and their handles to wake them
  parked: AtomicUsize,
  threads: Mutex<Vec<std::thread::Thread>>,
  /// the step is over: idle threads leave
  done: AtomicBool,
}

// SAFETY: the pointers are to the engine's tables, which no one else touches during a step; what
// the threads read and write through them follows the protocol of the module's comment
unsafe impl Sync for Shared<'_> {}

impl Shared<'_> {
  #[inline(always)]
  fn stopped(&self) -> bool {
    self.full.load(Ordering::Relaxed) || self.cancel.is_some_and(|c| c.load(Ordering::Relaxed))
  }
}

/// A thread of a step: the shared tables and its own kernels and counters.
struct Worker<'s, 'a> {
  sh: &'s Shared<'a>,
  /// the thread that started the step: it watches the time
  lead: bool,
  checked: u32,
  #[cfg(target_arch = "x86_64")]
  win: Option<super::win::Win>,
  cell_win: Option<CellWin>,
  out: Vec<u32>,
  misses: Vec<u64>,
  brute: u64,
}

// SAFETY: a worker is used by one thread; it holds a reference to the shared state and its own data
unsafe impl Send for Worker<'_, '_> {}

impl Worker<'_, '_> {
  #[inline(always)]
  unsafe fn ch(&self, l: usize, id: u32) -> [u32; 4] {
    (*self.sh.levels.get_unchecked(l).nodes.add(id as usize)).ch
  }

  /// The word that holds the result of `(l, id)` for the step: the full result's, or the slow
  /// result's, which carries its step ([`slow_unpack`]).
  #[inline(always)]
  unsafe fn res_slot(&self, l: usize, id: u32) -> &AtomicU32 {
    let node = self.sh.levels.get_unchecked(l).nodes.add(id as usize);
    if l - 2 <= self.sh.step_log2 {
      &*(std::ptr::addr_of_mut!((*node).res) as *const AtomicU32)
    } else {
      &*(std::ptr::addr_of_mut!((*node).slow) as *const AtomicU32)
    }
  }

  /// What a word of [`Worker::res_slot`] holds as a result of the step: `NONE` if none (a busy
  /// mark is not one either: it is told apart before).
  #[inline(always)]
  fn value(&self, l: usize, w: u32) -> u32 {
    if l - 2 <= self.sh.step_log2 {
      w
    } else {
      slow_unpack(w, self.sh.step_log2)
    }
  }

  /// Find-or-insert a node (see the module's comment). `NONE` when the level is full.
  unsafe fn intern(&mut self, l: usize, ch: [u32; 4], hash: u64) -> u32 {
    let lv = self.sh.levels.get_unchecked(l);
    let tag = slot_tag(hash);
    let mut h = (hash >> lv.shift) as usize;
    loop {
      let slot = &*lv.slots.add(h);
      let s = slot.load(Ordering::Acquire);
      let id = s as u32;
      if id == NONE {
        if slot.compare_exchange(EMPTY_SLOT, tag | BUSY as u64, Ordering::AcqRel, Ordering::Acquire).is_err() {
          continue;
        }
        let n = lv.len.fetch_add(1, Ordering::Relaxed);
        if n >= lv.cap {
          lv.len.fetch_sub(1, Ordering::Relaxed);
          slot.store(EMPTY_SLOT, Ordering::Release);
          self.sh.full.store(true, Ordering::Relaxed);
          return NONE;
        }
        std::ptr::write(lv.nodes.add(n), Node::new(ch));
        slot.store(tag | n as u64, Ordering::Release);
        return n as u32;
      }
      if s & !0xFFFF_FFFF == tag {
        if id == BUSY {
          // a node with this hash is being written: it may be this one
          std::hint::spin_loop();
          continue;
        }
        if (*lv.nodes.add(id as usize)).ch == ch {
          return id;
        }
      }
      h = (h + 1) & lv.mask;
    }
  }

  /// Intern a base tile by content. `NONE` when the store is full.
  unsafe fn tile(&mut self, words: &[u32]) -> u32 {
    let t = &self.sh.tiles;
    let w = t.w;
    let mut h = tile_hash(words) as usize & t.mask;
    loop {
      let slot = &*t.slots.add(h);
      let s = slot.load(Ordering::Acquire);
      if s == NONE {
        if slot.compare_exchange(NONE, BUSY, Ordering::AcqRel, Ordering::Acquire).is_err() {
          continue;
        }
        let n = t.len.fetch_add(1, Ordering::Relaxed);
        if n >= t.cap {
          t.len.fetch_sub(1, Ordering::Relaxed);
          slot.store(NONE, Ordering::Release);
          self.sh.full.store(true, Ordering::Relaxed);
          return NONE;
        }
        std::ptr::copy_nonoverlapping(words.as_ptr(), t.words.add(n * w), w);
        let mut pop = 0u32;
        for j in 0..t.wpp {
          let mut or = 0u32;
          for k in 0..t.planes {
            or |= words[k * t.wpp + j];
          }
          pop += or.count_ones();
        }
        *t.pop.add(n) = pop;
        slot.store(n as u32, Ordering::Release);
        return n as u32;
      }
      if s == BUSY {
        // a tile is being written here: it may be this one
        std::hint::spin_loop();
        continue;
      }
      if std::slice::from_raw_parts(t.words.add(s as usize * w), w) == words {
        return s;
      }
      h = (h + 1) & t.mask;
    }
  }

  /// RESULT of `(l, id)`: the memoized value, or computed here, or waited for while another thread
  /// computes it. `NONE` when the step was stopped.
  unsafe fn result(&mut self, l: usize, id: u32) -> u32 {
    let res: *const AtomicU32 = self.res_slot(l, id);
    let mut spins = 0u32;
    loop {
      let r = (*res).load(Ordering::Acquire);
      if r == BUSY {
        if self.sh.stopped() {
          return NONE;
        }
        // another thread computes it: meanwhile take a queued request from below this level.
        // (Below only: what this thread then holds is nothing the other needs to wait for at
        // or above the node it computes, so no two threads come to wait for each other.)
        if let Some((gl, gid)) = self.take(l) {
          self.result(gl, gid);
          spins = 0;
          continue;
        }
        spins += 1;
        if spins % 64 == 0 {
          if self.lead {
            self.watch();
          }
          std::thread::yield_now();
        } else {
          std::hint::spin_loop();
        }
        continue;
      }
      let v = self.value(l, r);
      if v != NONE {
        return v;
      }
      // (a slow result of another step is as good as none: the slot is claimed over it)
      if (*res).compare_exchange(r, BUSY, Ordering::AcqRel, Ordering::Acquire).is_ok() {
        break;
      }
    }
    let out = self.compute(l, id);
    // the value, or "none" again when the step was stopped
    let word = if l - 2 <= self.sh.step_log2 { out } else { slow_pack(self.sh.step_log2, out) };
    self.res_slot(l, id).store(word, Ordering::Release);
    if out != NONE {
      self.misses[l] += 1;
    }
    out
  }

  /// The results of `ids` (level `l`) into `out`; `false` when the step was stopped. Large
  /// requests go on the queue as a group, of which this thread takes its share.
  unsafe fn many(&mut self, l: usize, ids: &[u32], out: &mut [u32]) -> bool {
    let sh = self.sh;
    let n = ids.len();
    let open = if l >= sh.fork { ids.iter().filter(|&&id| self.value(l, self.res_slot(l, id).load(Ordering::Relaxed)) == NONE).count() } else { 0 };
    if open >= 2 {
      let mut list = [0u32; 9];
      list[..n].copy_from_slice(ids);
      let g = Arc::new(Group { level: l, ids: list, n, next: AtomicUsize::new(0) });
      sh.queue.lock().unwrap().push_back(g.clone());
      sh.queued.fetch_add(1, Ordering::Relaxed);
      if sh.parked.load(Ordering::Relaxed) > 0 {
        for t in sh.threads.lock().unwrap().iter() {
          t.unpark();
        }
      }
      loop {
        let i = g.next.fetch_add(1, Ordering::Relaxed);
        if i >= n || sh.stopped() {
          break;
        }
        self.result(l, ids[i]);
      }
      // taken or done, all of them: off the queue
      {
        let mut q = sh.queue.lock().unwrap();
        if let Some(p) = q.iter().position(|x| Arc::ptr_eq(x, &g)) {
          q.remove(p);
          sh.queued.fetch_sub(1, Ordering::Relaxed);
        }
      }
    }
    for i in 0..n {
      out[i] = self.result(l, ids[i]);
      if out[i] == NONE {
        return false;
      }
    }
    true
  }

  /// One request from the oldest group whose requests are of a level below `below`, if any.
  fn take(&self, below: usize) -> Option<(usize, u32)> {
    let sh = self.sh;
    if sh.queued.load(Ordering::Relaxed) == 0 {
      return None;
    }
    let mut q = sh.queue.lock().unwrap();
    let mut i = 0;
    while i < q.len() {
      let g = &q[i];
      if g.level >= below {
        i += 1;
        continue;
      }
      let k = g.next.fetch_add(1, Ordering::Relaxed);
      if k < g.n {
        return Some((g.level, g.ids[k]));
      }
      // all taken: off the queue
      q.remove(i);
      sh.queued.fetch_sub(1, Ordering::Relaxed);
    }
    None
  }

  /// An idle thread: requests from the queue until the step is over.
  fn serve(&mut self) {
    self.sh.threads.lock().unwrap().push(std::thread::current());
    let mut idle = 0u32;
    while !self.sh.done.load(Ordering::Acquire) {
      match self.take(usize::MAX) {
        Some((l, id)) => {
          idle = 0;
          // SAFETY: the ID was queued by a thread that holds its node
          unsafe { self.result(l, id) };
        }
        None => {
          idle += 1;
          if idle > 4000 {
            // nothing for a while: until a group is queued (or a millisecond passes)
            self.sh.parked.fetch_add(1, Ordering::Relaxed);
            if self.sh.queued.load(Ordering::Relaxed) == 0 && !self.sh.done.load(Ordering::Acquire) {
              std::thread::park_timeout(std::time::Duration::from_millis(1));
            }
            self.sh.parked.fetch_sub(1, Ordering::Relaxed);
            idle = 3000;
          } else if idle > 400 {
            std::thread::yield_now();
          } else {
            std::hint::spin_loop();
          }
        }
      }
    }
  }

  /// A missed request: the floor's window in this thread's kernel, or the two half-steps.
  unsafe fn compute(&mut self, l: usize, id: u32) -> u32 {
    let sh = self.sh;
    let a = sh.a;
    if l == a + 1 {
      return self.brute(id);
    }
    if sh.stopped() {
      return NONE;
    }
    if self.lead {
      self.checked = self.checked.wrapping_add(1);
      if self.checked % 256 == 0 {
        self.watch();
      }
    }
    let below = sh.levels.get_unchecked(l - 1);
    let prefetch = |hash: u64| -> u64 {
      #[cfg(target_arch = "x86_64")]
      std::arch::x86_64::_mm_prefetch(below.slots.add((hash >> below.shift) as usize) as *const i8, std::arch::x86_64::_MM_HINT_T0);
      hash
    };
    if l - 2 <= sh.step_log2 {
      let [nw, ne, sw, se] = self.ch(l, id);
      let (cnw, cne, csw, cse) = (self.ch(l - 1, nw), self.ch(l - 1, ne), self.ch(l - 1, sw), self.ch(l - 1, se));
      let k = [[cnw[1], cne[0], cnw[3], cne[2]], [cnw[2], cnw[3], csw[0], csw[1]], [cnw[3], cne[2], csw[1], cse[0]], [cne[2], cne[3], cse[0], cse[1]], [csw[1], cse[0], csw[3], cse[2]]];
      let h = [prefetch(node_hash(k[0])), prefetch(node_hash(k[1])), prefetch(node_hash(k[2])), prefetch(node_hash(k[3])), prefetch(node_hash(k[4]))];
      let mut m = [0u32; 5];
      for i in 0..5 {
        m[i] = self.intern(l - 1, k[i], h[i]);
        if m[i] == NONE {
          return NONE;
        }
      }
      let nine = [nw, m[0], ne, m[1], m[2], m[3], sw, m[4], se];
      let mut r = [0u32; 9];
      if !self.many(l - 1, &nine, &mut r) {
        return NONE;
      }
      let keys = [[r[0], r[1], r[3], r[4]], [r[1], r[2], r[4], r[5]], [r[3], r[4], r[6], r[7]], [r[4], r[5], r[7], r[8]]];
      let h = [prefetch(node_hash(keys[0])), prefetch(node_hash(keys[1])), prefetch(node_hash(keys[2])), prefetch(node_hash(keys[3]))];
      let mut four = [0u32; 4];
      for i in 0..4 {
        four[i] = self.intern(l - 1, keys[i], h[i]);
        if four[i] == NONE {
          return NONE;
        }
      }
      let mut s = [0u32; 4];
      if !self.many(l - 1, &four, &mut s) {
        return NONE;
      }
      self.intern(l - 1, s, node_hash(s))
    } else {
      // the step is shorter than this level's natural one: the nine centred squares two levels
      // down (no time passes), then four results
      let c = self.ch(l, id);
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
          let (pc, qc, rc, tc) = (self.ch(l - 2, g[cy][cx]), self.ch(l - 2, g[cy][cx + 1]), self.ch(l - 2, g[cy + 1][cx]), self.ch(l - 2, g[cy + 1][cx + 1]));
          let key = [pc[3], qc[2], rc[1], tc[0]];
          centre[cy][cx] = self.intern(l - 2, key, node_hash(key));
          if centre[cy][cx] == NONE {
            return NONE;
          }
        }
      }
      let keys = [[centre[0][0], centre[0][1], centre[1][0], centre[1][1]], [centre[0][1], centre[0][2], centre[1][1], centre[1][2]], [centre[1][0], centre[1][1], centre[2][0], centre[2][1]], [centre[1][1], centre[1][2], centre[2][1], centre[2][2]]];
      let mut four = [0u32; 4];
      for i in 0..4 {
        four[i] = self.intern(l - 1, keys[i], node_hash(keys[i]));
        if four[i] == NONE {
          return NONE;
        }
      }
      let mut s = [0u32; 4];
      if !self.many(l - 1, &four, &mut s) {
        return NONE;
      }
      self.intern(l - 1, s, node_hash(s))
    }
  }

  /// Stop the step once its time is over.
  fn watch(&mut self) {
    let sh = self.sh;
    if sh.slice > 0.0 && sh.started.elapsed().as_secs_f64() >= sh.slice {
      sh.paused.store(true, Ordering::Relaxed);
      sh.full.store(true, Ordering::Relaxed);
    }
  }

  /// RESULT of a floor window in this thread's kernel.
  unsafe fn brute(&mut self, id: u32) -> u32 {
    let sh = self.sh;
    let l = sh.a + 1;
    let gens = 1usize << (l - 2).min(sh.step_log2);
    let w = sh.tiles.w;
    let ch = self.ch(l, id);
    let store = sh.tiles.words;
    let t = |i: usize| std::slice::from_raw_parts(store.add(ch[i] as usize * w) as *const u32, w);
    let mut out = std::mem::take(&mut self.out);
    let mut done = false;
    #[cfg(target_arch = "x86_64")]
    if let Some(win) = self.win.as_mut() {
      win.run(&sh.geom, [t(0), t(1), t(2), t(3)], gens, 0, &mut out);
      done = true;
    }
    if !done {
      if let Some(cw) = self.cell_win.as_mut() {
        cw.run(&sh.geom, [t(0), t(1), t(2), t(3)], gens, 0, &mut out);
        done = true;
      }
    }
    debug_assert!(done, "a step on threads needs a window kernel");
    self.brute += 1;
    let r = self.tile(&out);
    self.out = out;
    r
  }
}

/// How a step on threads ended.
pub enum ParStep {
  /// the new root, its level and position
  Done(u32, usize, i64, i64),
  /// the cancel flag was set
  Cancelled,
  /// the reserved room ran out: what was computed is memoized; try again (more is reserved)
  Full,
  /// the time allowed was over: what was computed is memoized
  Paused,
}

impl Engine {
  /// Whether [`Engine::step_root_par`] can run this engine's step: a window kernel for the floor,
  /// the rule's own floor, and a step of at least half a base tile's side (so that no level
  /// brute-forces through the atlas).
  pub fn can_step_on_threads(&self) -> bool {
    #[cfg(target_arch = "x86_64")]
    let kernel = self.win.is_some() || self.cell_win.is_some();
    #[cfg(not(target_arch = "x86_64"))]
    let kernel = self.cell_win.is_some();
    kernel && self.floor() == self.a + 1 && self.step_log2() >= self.a
  }

  /// The level from which the requests of a half-step are offered to idle threads: a request below
  /// is too small to hand over. Measured on this build: squares of sixteen base tiles' sides for
  /// the 32-state circuits, whose windows are heavy, and of 256 for a one-plane rule.
  pub fn fork_level(&self) -> usize {
    self.a + if self.geom.planes == 1 { 8 } else { 4 }
  }

  /// Non-empty squares of level `lt` under `(l, id)`, counted up to `limit`: how far a universe
  /// spreads, which is what threads can share.
  pub fn spread(&self, id: u32, l: usize, lt: usize, limit: u64) -> u64 {
    if l <= lt || l <= self.a {
      return !self.is_empty(l, id) as u64;
    }
    if self.is_empty(l, id) {
      return 0;
    }
    let mut n = 0;
    for c in self.ch(l, id) {
      n += self.spread(c, l - 1, lt, limit - n);
      if n >= limit {
        break;
      }
    }
    n
  }

  /// Room for a step on threads: every level up to `top` for seven times the nodes it holds (as
  /// many again once it holds 2^20; at least `par_room`, 2^17), its table sized for them, and the
  /// tile store likewise. A step that needs more starts again, so the room errs on the large side
  /// where that is cheap.
  /// `false` when the memory limit or the allocator refused the room (the engine is then short).
  fn par_reserve(&mut self, top: usize) -> bool {
    let least = self.par_room;
    let room = |n: usize| if n < 1 << 20 { (7 * n).max(least) } else { n };
    self.refresh_allow();
    for l in self.a + 1..=top {
      let lv = &mut self.levels[l];
      if !lv.reserve(room(lv.nodes.len())) {
        self.short = true;
        return false;
      }
      self.refresh_allow();
    }
    let extra = room(self.num_tiles());
    let w = self.geom.words();
    if self.tiles.try_reserve(extra * w).is_err() || self.tile_pop.try_reserve(extra).is_err() {
      self.short = true;
      return false;
    }
    while self.tile_slots.len() < 2 * (self.num_tiles() + extra) {
      if !self.rehash_tiles(self.tile_slots.len() * 2) {
        self.short = true;
        return false;
      }
    }
    true
  }

  /// RESULT of `(level, root)` on `threads` threads; `NONE` when the step was stopped (cancelled,
  /// or out of the room reserved).
  fn par_result(&mut self, level: usize, root: u32, threads: usize, cancel: Option<&AtomicBool>, slice: f64) -> (u32, bool, bool) {
    let started = std::time::Instant::now();
    if !self.par_reserve(level) {
      return (NONE, true, false);
    }
    let a = self.a;
    let levels: Vec<PLevel> = self
      .levels
      .iter_mut()
      .map(|lv| {
        let cap = lv.nodes.capacity().min(lv.slots.len() / 2);
        PLevel { nodes: lv.nodes.as_mut_ptr(), cap, len: AtomicUsize::new(lv.nodes.len()), slots: lv.slots.as_ptr() as *const AtomicU64, mask: lv.slots.len().wrapping_sub(1), shift: lv.shift }
      })
      .collect();
    let before: Vec<usize> = self.levels.iter().map(|lv| lv.nodes.len()).collect();
    let tiles_before = self.num_tiles();
    let w = self.geom.words();
    let tiles = PTiles {
      words: self.tiles.as_mut_ptr(),
      pop: self.tile_pop.as_mut_ptr(),
      cap: (self.tiles.capacity() / w).min(self.tile_pop.capacity()).min(self.tile_slots.len() / 2),
      len: AtomicUsize::new(tiles_before),
      slots: self.tile_slots.as_ptr() as *const AtomicU32,
      mask: self.tile_slots.len() - 1,
      w,
      wpp: self.geom.wpp,
      planes: self.geom.planes as usize,
    };
    let sh = Shared {
      levels,
      tiles,
      a,
      step_log2: self.step_log2(),
      geom: self.geom,
      // sixteen base tiles' sides and more: a request below is too small to hand over
      fork: self.fork_level(),
      full: AtomicBool::new(false),
      paused: AtomicBool::new(false),
      started,
      slice,
      cancel,
      queue: Mutex::new(VecDeque::new()),
      queued: AtomicUsize::new(0),
      parked: AtomicUsize::new(0),
      threads: Mutex::new(Vec::new()),
      done: AtomicBool::new(false),
    };
    let n_levels = self.levels.len();
    let mut workers: Vec<Worker> = (0..threads)
      .map(|i| Worker {
        sh: &sh,
        lead: i == 0,
        checked: 0,
        #[cfg(target_arch = "x86_64")]
        win: self.win.clone(),
        cell_win: self.cell_win.clone(),
        out: vec![0; w],
        misses: vec![0; n_levels],
        brute: 0,
      })
      .collect();
    let res = std::thread::scope(|sc| {
      let (first, rest) = workers.split_first_mut().expect("at least one thread");
      for wk in rest.iter_mut() {
        sc.spawn(move || wk.serve());
      }
      // SAFETY: the root is a node of `level`; the tables are reserved and shared as `Shared` says
      let r = unsafe { first.result(level, root) };
      sh.done.store(true, Ordering::Release);
      for t in sh.threads.lock().unwrap().iter() {
        t.unpark();
      }
      r
    });
    // the tables as the threads left them
    let full = sh.full.load(Ordering::Relaxed);
    let mut created = 0u64;
    for (l, lv) in self.levels.iter_mut().enumerate() {
      let n = sh.levels[l].len.load(Ordering::Relaxed);
      // SAFETY: every ID below `n` was handed out and its node written before the threads ended
      unsafe { lv.nodes.set_len(n) };
      lv.stats.inserts += (n - before[l]) as u64;
      created += (n - before[l]) as u64;
      lv.stats.misses += workers.iter().map(|wk| wk.misses[l]).sum::<u64>();
    }
    let n_tiles = sh.tiles.len.load(Ordering::Relaxed);
    // SAFETY: as for the nodes
    unsafe {
      self.tiles.set_len(n_tiles * w);
      self.tile_pop.set_len(n_tiles);
    }
    self.stats.tile_inserts += (n_tiles - tiles_before) as u64;
    self.stats.brute_calls += workers.iter().map(|wk| wk.brute).sum::<u64>();
    self.add_node_count(created);
    (res, full, sh.paused.load(Ordering::Relaxed))
  }

  /// Like [`Engine::step_root_fast`], on `threads` threads (at least two; see
  /// [`Engine::can_step_on_threads`]).
  ///
  /// With a `slice`, the step is stopped ([`ParStep::Paused`]) after that long.
  #[allow(clippy::too_many_arguments)]
  pub fn step_root_par(&mut self, mut root: u32, mut level: usize, mut ox: i64, mut oy: i64, min_level: usize, threads: usize, cancel: Option<&AtomicBool>, slice: Option<std::time::Duration>) -> ParStep {
    debug_assert!(threads >= 2 && self.can_step_on_threads());
    let mut pads = 0;
    while pads < 2 || level < self.step_log2() + 3 || level < self.a + 3 || level < min_level + 1 {
      let sh = 1i64 << (level - 1);
      ox -= sh;
      oy -= sh;
      root = self.pushroot(root, level);
      level += 1;
      pads += 1;
    }
    self.stepping(level, root);
    let (res, full, paused) = self.par_result(level, root, threads, cancel, slice.map_or(0.0, |d| d.as_secs_f64()));
    if res == NONE {
      return if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        ParStep::Cancelled
      } else if paused {
        ParStep::Paused
      } else if full {
        ParStep::Full
      } else {
        ParStep::Cancelled
      };
    }
    let c = 1i64 << (level - 2);
    let (id, l, x, y) = self.strip(res, level - 1, ox + c, oy + c, min_level);
    ParStep::Done(id, l, x, y)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::{io::Grid, rule::Rule};

  fn soup(w: usize, h: usize, states: u32, seed: u64) -> Grid {
    let mut g = Grid::new(w, h);
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for c in g.cells.iter_mut() {
      s ^= s << 13;
      s ^= s >> 7;
      s ^= s << 17;
      *c = if s % 3 == 0 { (1 + (s >> 20) % (states as u64 - 1)) as u8 } else { 0 };
    }
    g
  }

  /// Steps on four threads against the one-thread recursion: the same universe cell for cell,
  /// with room so small that steps run out of it and start again, and with requests handed over
  /// from the lowest level that allows it.
  #[test]
  fn threads_equal_one_thread() {
    for (name, a, w, h, k) in [("B3/S23", 4usize, 700usize, 500usize, 8usize), ("B36/S23", 4, 300, 300, 7), ("Hutton32b", 3, 260, 200, 6), ("B2/S34H", 3, 200, 300, 6)] {
      let rule = Rule::named(name).unwrap();
      let g = soup(w, h, rule.states(), 7 + k as u64);
      let mut one = Engine::new(&rule, a, k);
      let mut four = Engine::new(&rule, a, k);
      four.par_room = 256;
      let (mut r1, mut l1) = one.from_grid(&g);
      let (mut r4, mut l4) = four.from_grid(&g);
      let (mut x1, mut y1, mut x4, mut y4) = (0i64, 0i64, 0i64, 0i64);
      assert!(four.can_step_on_threads());
      for step in 0..6 {
        let (id, l, x, y) = one.step_root_fast(r1, l1, x1, y1, a + 2).expect("no budget is set");
        (r1, l1, x1, y1) = (id, l, x, y);
        let mut tries = 0;
        loop {
          match four.step_root_par(r4, l4, x4, y4, a + 2, 4, None, None) {
            ParStep::Done(id, l, x, y) => {
              (r4, l4, x4, y4) = (id, l, x, y);
              break;
            }
            ParStep::Full => tries += 1,
            ParStep::Cancelled | ParStep::Paused => panic!("no one cancelled, and no time was set"),
          }
          assert!(tries < 64, "{name}: the room never suffices");
        }
        assert_eq!((l4, x4, y4), (l1, x1, y1), "{name} step {step}");
        let (f1, f4) = (one.fingerprint(r1, l1), four.fingerprint(r4, l4));
        assert_eq!((f1.population, f1.hash), (f4.population, f4.hash), "{name} step {step}");
      }
    }
  }
}
