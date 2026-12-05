//! Frames on a device shared with a front end: the cells of a view, from whatever holds the
//! state, in buffers that one shader draws ([`frame_wgsl`]).
//!
//! A frame comes in one of two layouts. Where the GPU holds the state, the frame is a copy of
//! the engine's own buffer, made on the GPU: the rows of the dense grid that the view covers
//! ([`FrameLayout::Cells`]), or the rows of the memo's ID grid, walked down through the node
//! table to the base tiles in the tile store ([`FrameLayout::Ids`]). Where the host holds it
//! (the recursion's quadtree, the tiles of plain cells, the events' grid), its tiles of 64×64
//! cells go to a tile store of the [`FrameStore`]'s own, keyed by content, and the frame is a grid
//! of their slots over the view, the second layout with tiles of 64 cells: a tile already on the
//! device is not sent again, and what crosses to the device follows the tiles that changed, not
//! the view.
//!
//! **Ordering.** A frame's buffers are written on the device's one queue before the frame is
//! handed out: a copy of the engine's grid is submitted after every epoch that made the frame's
//! generation and before any that follows, the host's tiles and the grid of slots go by
//! `Queue::write_buffer`. Nothing a frame names is written again while the frame is held (a
//! clone of [`GpuFrame`]): the engine steps on in its own buffers, a slot of the tile store that a
//! held frame uses is not given to another tile, and a full store is replaced by a larger one,
//! the held frames keeping the old. A front end that submits its draw on the same queue before it
//! lets go of the frame draws the frame's generation, however far the universe has gone since.

use std::sync::Arc;

use rustc_hash::FxHashMap;

use super::{GpuContext, GpuView};
use crate::{EngineKind, Error, Rect, Result};

/// Cells a side of a tile of the host's in a frame.
pub const TILE: i64 = 64;
/// The grid entry of an empty tile or node.
const EMPTY: u32 = 0xFFFF_FFFF;

/// How a frame's grid is laid out ([`GpuFrame::params`] says the rest).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameLayout {
  /// bit-planes: plane `k` of the cell at frame coordinates `(x, y)` is bit `x % 32` of word
  /// `(y * ww + x / 32 + 1) * planes + k` of the grid (`ww` groups a row, the first and the last
  /// of them zero; `rows` rows)
  Cells,
  /// tiles: entry `(y >> lt) * nx + (x >> lt)` of the grid is a node of side `2^lt` (or a base
  /// tile, where `lt` is the base tile's level), walked down through the node table (eight words a
  /// node, its four children first, quadrant `((y >> h) & 1) * 2 + ((x >> h) & 1)` at half side
  /// `2^h`; the table in up to four shards of `2^shard_log2` nodes, a node's shard the top bits of
  /// its ID) to a base tile, whose plane `k` holds the cell at bit `b = (y % side) * side + x % side`
  /// in word `slot * tile_words + k * plane_words + b / 32`; `0xFFFFFFFF` is an empty node
  Ids,
}

/// The cells of a view at one generation, on the device ([`FrameStore`]).
///
/// The shader of [`frame_wgsl`] binds [`GpuFrame::buffers`] in order: binding 0 the parameters
/// (a uniform of sixteen words, [`GpuFrame::params`]), 1 the grid, 2 the tile store, 3 to 6 the
/// node table's shards (buffers of no use stand in where a layout has none), and gives the state
/// of the view's cell at pixel `(i, j)` (pixel `(0, 0)` the cell at the corner of [`GpuFrame::rect`]).
#[derive(Clone, Debug)]
pub struct GpuFrame {
  pub generation: u64,
  /// the cells of the view the frame was made for
  pub rect: Rect,
  pub layout: FrameLayout,
  /// what held the state the frame was made from
  pub holder: EngineKind,
  pub buffers: [wgpu::Buffer; 7],
  /// what `buffers[0]` holds: 0 the layout (0 cells, 1 tiles), 1 the bit-planes, 2 and 3 the
  /// frame coordinates of the view's corner (`i32`); for cells, 4 `ww`, 5 `rows`; for tiles, 4
  /// `nx`, 5 `ny`, 6 `lt`, 7 the base tile's level, 8 `tile_words`, 9 `plane_words`, 10
  /// `shard_log2`, 11 the shards
  pub params: [u32; 16],
  /// the cell at frame coordinates `(0, 0)`
  pub origin: (i64, i64),
  /// bytes written from the host for this frame: tiles new to the device, the grid, the
  /// parameters
  pub bytes_sent: u64,
  /// bytes the GPU copied for it from the engine's buffers
  pub bytes_copied: u64,
  /// tiles of the host's sent for this frame, and those already on the device
  pub tiles_sent: u32,
  pub tiles_kept: u32,
  /// (keeps the frame's buffers from being written again while anybody holds the frame: the store
  /// counts the holders)
  _lease: Arc<Lease>,
}

#[derive(Debug)]
struct Lease;

/// The shader of every frame, for bind group `group`: `fn ghl_state(i: i32, j: i32) -> u32`, the
/// state of the cell at pixel `(i, j)` of the frame's view, 0 outside what the frame holds. Its
/// bindings are those of [`GpuFrame::buffers`] (uniform, then six read-only storage buffers).
pub fn frame_wgsl(group: u32) -> String {
  FRAME_WGSL.replace("@group(0)", &format!("@group({group})"))
}

const FRAME_WGSL: &str = r#"
struct GhlFrame {
  kind: u32, planes: u32, ox: i32, oy: i32,
  p4: u32, p5: u32, p6: u32, p7: u32,
  p8: u32, p9: u32, p10: u32, p11: u32,
  p12: u32, p13: u32, p14: u32, p15: u32,
}
@group(0) @binding(0) var<uniform> ghl_frame: GhlFrame;
@group(0) @binding(1) var<storage, read> ghl_grid: array<u32>;
@group(0) @binding(2) var<storage, read> ghl_store: array<u32>;
@group(0) @binding(3) var<storage, read> ghl_nodes0: array<u32>;
@group(0) @binding(4) var<storage, read> ghl_nodes1: array<u32>;
@group(0) @binding(5) var<storage, read> ghl_nodes2: array<u32>;
@group(0) @binding(6) var<storage, read> ghl_nodes3: array<u32>;

// the dense grid's bit-planes: p4 groups a row (a zero group each side), p5 rows
fn ghl_cells(x: i32, y: i32) -> u32 {
  if (x < 0 || y < 0 || u32(y) >= ghl_frame.p5) { return 0u; }
  let grp = u32(x) / 32u + 1u;
  if (grp + 1u >= ghl_frame.p4) { return 0u; }
  let base = (u32(y) * ghl_frame.p4 + grp) * ghl_frame.planes;
  let bit = u32(x) % 32u;
  var s = 0u;
  for (var k = 0u; k < ghl_frame.planes; k++) { s |= ((ghl_grid[base + k] >> bit) & 1u) << k; }
  return s;
}

// a child of a node: the node table in up to four shards of 2^p10 nodes (p11 of them)
fn ghl_child(id: u32, quad: u32) -> u32 {
  if (ghl_frame.p11 <= 1u) { return ghl_nodes0[id * 8u + quad]; }
  let i = (id & ((1u << ghl_frame.p10) - 1u)) * 8u + quad;
  switch (id >> ghl_frame.p10) {
    case 0u: { return ghl_nodes0[i]; }
    case 1u: { return ghl_nodes1[i]; }
    case 2u: { return ghl_nodes2[i]; }
    default: { return ghl_nodes3[i]; }
  }
}

// a grid of tiles: p4 x p5 entries of side 2^p6, walked down to base tiles of side 2^p7 in the
// store, p8 words a tile, p9 words a plane
fn ghl_ids(x: i32, y: i32) -> u32 {
  if (x < 0 || y < 0) { return 0u; }
  let ux = u32(x);
  let uy = u32(y);
  let tx = ux >> ghl_frame.p6;
  let ty = uy >> ghl_frame.p6;
  if (tx >= ghl_frame.p4 || ty >= ghl_frame.p5) { return 0u; }
  var id = ghl_grid[ty * ghl_frame.p4 + tx];
  var level = ghl_frame.p6;
  loop {
    if (level <= ghl_frame.p7 || id == 0xFFFFFFFFu) { break; }
    let half = level - 1u;
    id = ghl_child(id, ((uy >> half) & 1u) * 2u + ((ux >> half) & 1u));
    level = half;
  }
  if (id == 0xFFFFFFFFu) { return 0u; }
  let side = 1u << ghl_frame.p7;
  let bit = (uy & (side - 1u)) * side + (ux & (side - 1u));
  var s = 0u;
  for (var k = 0u; k < ghl_frame.planes; k++) {
    s |= ((ghl_store[id * ghl_frame.p8 + k * ghl_frame.p9 + bit / 32u] >> (bit % 32u)) & 1u) << k;
  }
  return s;
}

// the state of the cell at pixel (i, j) of the frame's view
fn ghl_state(i: i32, j: i32) -> u32 {
  let x = i + ghl_frame.ox;
  let y = j + ghl_frame.oy;
  if (ghl_frame.kind == 0u) { return ghl_cells(x, y); }
  return ghl_ids(x, y);
}
"#;

/// New tiles to their slots in the store: the upload holds their slots (`q.z` words from 0) and
/// their words after them (from `q.w`), `q.y` words a tile.
const SCATTER_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> q: vec4<u32>;
@group(0) @binding(1) var<storage, read> upload: array<u32>;
@group(0) @binding(2) var<storage, read_write> store: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * FOLD_AT;
  if (i >= q.x * q.y) { return; }
  let t = i / q.y;
  store[upload[t] * q.y + i % q.y] = upload[q.w + i];
}
"#;

/// A frame's states read back through the frame shader (for tests and checks).
const DECODE_WGSL: &str = r#"
struct D { w: u32, h: u32, p2: u32, p3: u32 }
@group(1) @binding(0) var<uniform> d: D;
@group(1) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= d.w || gid.y >= d.h) { return; }
  out[gid.y * d.w + gid.x] = ghl_state(i32(gid.x), i32(gid.y));
}
"#;

/// What keys a tile of the host's in the store: a quadtree node of 64×64 cells (its ID, for the
/// engine's reclaim epoch), a tile of plain cells (the version of its rows), a block of the
/// events (its place and stamp).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TileKey {
  Empty,
  Node(u32),
  Tile(u64),
  Block(i64, i64, u64),
}

/// A frame's own buffers, served again once nobody holds the frame.
struct Slot {
  lease: Arc<Lease>,
  grid: wgpu::Buffer,
  uniform: wgpu::Buffer,
  /// the slots of the tile store the frame uses, and which store (they count while the frame is
  /// held, in that store only)
  uses: Vec<u32>,
  store: u64,
}

/// Frames of a universe on a device shared with a front end
/// ([`crate::Universe::device_frame`], or a [`crate::live::Session`] that is given the device).
/// It keeps the host's tiles on the device, keyed by content, and the buffers of the frames in
/// use.
pub struct FrameStore {
  ctx: GpuContext,
  dummy: wgpu::Buffer,
  scatter: wgpu::ComputePipeline,
  scatter_uniform: wgpu::Buffer,
  upload: wgpu::Buffer,
  /// the host's tiles: `planes` bit-planes of 64×64 cells a slot
  planes: u32,
  store: wgpu::Buffer,
  cap: u32,
  next: u32,
  map: FxHashMap<TileKey, u32>,
  keys: Vec<TileKey>,
  /// the frame that used a slot last
  used: Vec<u64>,
  free: Vec<u32>,
  /// the tile stores made so far (a slot of a frame counts in the store it was made with)
  stores: u64,
  /// the reclaim epoch of the quadtree whose node IDs key tiles
  node_epoch: u64,
  slots: Vec<Slot>,
  seq: u64,
  rows: Vec<u64>,
  decode: Option<wgpu::ComputePipeline>,
}

impl FrameStore {
  /// A store on `ctx`, the device the front end draws with. Frames of the GPU's state need the
  /// universe's GPU on the same context: one [`GpuContext::from_device`] with the front end's
  /// device and queue, cloned for the universe and for the store.
  pub fn new(ctx: GpuContext) -> Result<FrameStore> {
    let scatter = ctx.pipeline("frame tiles", SCATTER_WGSL, "main", false)?;
    let dummy = ctx.storage("frame: no buffer", 16);
    let scatter_uniform = ctx.uniform("frame tiles", &[0, 0, 0, 0]);
    let upload = ctx.storage("frame: tiles sent", 16);
    let store = ctx.storage("frame: tile store", 16);
    Ok(FrameStore { ctx, dummy, scatter, scatter_uniform, upload, planes: 0, store, cap: 0, next: 0, map: FxHashMap::default(), keys: Vec::new(), used: Vec::new(), free: Vec::new(), stores: 0, node_epoch: u64::MAX, slots: Vec::new(), seq: 0, rows: Vec::new(), decode: None })
  }

  pub fn ctx(&self) -> &GpuContext {
    &self.ctx
  }

  /// Tiles of the host's on the device, and the slots the store has.
  pub fn tiles(&self) -> (usize, u32) {
    (self.map.len(), self.cap)
  }

  /// A frame's own buffers: a slot nobody holds a frame of, or a new one.
  fn slot(&mut self, grid_bytes: u64) -> usize {
    self.seq += 1;
    let i = match self.slots.iter().position(|s| Arc::strong_count(&s.lease) == 1) {
      Some(i) => i,
      None => {
        self.slots.push(Slot { lease: Arc::new(Lease), grid: self.ctx.storage("frame: grid", 16), uniform: self.ctx.uniform("frame", &[0; 16]), uses: Vec::new(), store: 0 });
        self.slots.len() - 1
      }
    };
    let need = grid_bytes.max(16).next_multiple_of(16);
    if self.slots[i].grid.size() < need {
      self.slots[i].grid = self.ctx.storage("frame: grid", need.next_power_of_two().min(self.ctx.max_binding()));
    }
    self.slots[i].uses.clear();
    i
  }

  /// The frame made in slot `i` from its parameters.
  #[allow(clippy::too_many_arguments)]
  fn finish(&mut self, i: usize, generation: u64, rect: Rect, layout: FrameLayout, holder: EngineKind, params: [u32; 16], origin: (i64, i64), store: wgpu::Buffer, nodes: [wgpu::Buffer; 4], sent: u64, copied: u64, tiles: (u32, u32)) -> GpuFrame {
    let s = &self.slots[i];
    self.ctx.queue.write_buffer(&s.uniform, 0, bytemuck::cast_slice(&params));
    let [n0, n1, n2, n3] = nodes;
    GpuFrame { generation, rect, layout, holder, buffers: [s.uniform.clone(), s.grid.clone(), store, n0, n1, n2, n3], params, origin, bytes_sent: sent + 64, bytes_copied: copied, tiles_sent: tiles.0, tiles_kept: tiles.1, _lease: s.lease.clone() }
  }

  /// A frame of the GPU's state: a copy of the rows of the engine's grid that `rect` covers.
  pub(crate) fn engine_frame(&mut self, generation: u64, holder: EngineKind, rect: Rect, view: &GpuView) -> Result<GpuFrame> {
    self.ctx.check()?;
    let w = self.ctx.watch();
    let out = self.engine_frame_in(generation, holder, rect, view);
    w.end().and(out)
  }

  fn engine_frame_in(&mut self, generation: u64, holder: EngineKind, rect: Rect, view: &GpuView) -> Result<GpuFrame> {
    match view {
      GpuView::Cells { buffer, ww, h, planes, x0, y0 } => {
        // the interior rows the view covers
        let rows_in = (*h as i64 - 2).max(0);
        let r0 = (rect.y - y0).clamp(0, rows_in);
        let r1 = (rect.y1() - y0).clamp(0, rows_in);
        let row_words = *ww as u64 * *planes as u64;
        let bytes = (r1 - r0) as u64 * row_words * 4;
        let i = self.slot(bytes);
        if bytes > 0 {
          let mut enc = self.ctx.device.create_command_encoder(&Default::default());
          enc.copy_buffer_to_buffer(buffer, (r0 as u64 + 1) * row_words * 4, &self.slots[i].grid, 0, bytes);
          self.ctx.queue.submit(Some(enc.finish()));
        }
        let origin = (*x0, y0 + r0);
        let mut p = [0u32; 16];
        p[1] = *planes;
        p[2] = (rect.x - origin.0) as i32 as u32;
        p[3] = (rect.y - origin.1) as i32 as u32;
        p[4] = *ww;
        p[5] = (r1 - r0) as u32;
        let d = self.dummy.clone();
        Ok(self.finish(i, generation, rect, FrameLayout::Cells, holder, p, origin, d.clone(), [d.clone(), d.clone(), d.clone(), d], 0, bytes, (0, 0)))
      }
      GpuView::Ids { ids, nx, ny, lt, x0, y0, nodes, shard_log2, tile_store, base_tile, tile_words, .. } => {
        if nodes.is_empty() || nodes.len() > 4 {
          return Err(Error::Gpu(format!("a node table of {} shards: a frame binds four at most", nodes.len())));
        }
        // the rows of the ID grid the view covers
        let s = 1i64 << lt;
        let r0 = (rect.y - y0).div_euclid(s).clamp(0, *ny as i64);
        let r1 = (rect.y1() - y0 + s - 1).div_euclid(s).clamp(0, *ny as i64);
        let bytes = (r1 - r0) as u64 * *nx as u64 * 4;
        let i = self.slot(bytes);
        if bytes > 0 {
          let mut enc = self.ctx.device.create_command_encoder(&Default::default());
          enc.copy_buffer_to_buffer(ids, r0 as u64 * *nx as u64 * 4, &self.slots[i].grid, 0, bytes);
          self.ctx.queue.submit(Some(enc.finish()));
        }
        let origin = (*x0, y0 + r0 * s);
        let planes = {
          // the store's words a tile are the planes' (`max(1, side^2 / 32)` words each)
          let side = 1u64 << base_tile;
          let wpp = (side * side / 32).max(1) as u32;
          (*tile_words / wpp, wpp)
        };
        let mut p = [0u32; 16];
        p[0] = 1;
        p[1] = planes.0;
        p[2] = (rect.x - origin.0) as i32 as u32;
        p[3] = (rect.y - origin.1) as i32 as u32;
        p[4] = *nx;
        p[5] = (r1 - r0) as u32;
        p[6] = *lt;
        p[7] = *base_tile;
        p[8] = *tile_words;
        p[9] = planes.1;
        p[10] = *shard_log2;
        p[11] = nodes.len() as u32;
        let n = |k: usize| nodes.get(k).cloned().unwrap_or_else(|| self.dummy.clone());
        let shards = [n(0), n(1), n(2), n(3)];
        Ok(self.finish(i, generation, rect, FrameLayout::Ids, holder, p, origin, tile_store.clone(), shards, 0, bytes, (0, 0)))
      }
    }
  }

  /// The quadtree's node IDs key the store's tiles for reclaim epoch `epoch` only.
  pub(crate) fn node_epoch(&mut self, epoch: u64) {
    if self.node_epoch != epoch {
      self.node_epoch = epoch;
      let gone: Vec<TileKey> = self.map.keys().filter(|k| matches!(k, TileKey::Node(_))).copied().collect();
      for k in gone {
        if let Some(s) = self.map.remove(&k) {
          self.keys[s as usize] = TileKey::Empty;
        }
      }
    }
  }

  /// A slot of the tile store for a new tile: a free one, one no held frame uses, or one of a
  /// larger store.
  fn tile_slot(&mut self) -> Result<u32> {
    if let Some(s) = self.free.pop() {
      return Ok(s);
    }
    if self.next < self.cap {
      self.next += 1;
      return Ok(self.next - 1);
    }
    // every slot that no held frame uses, and the frame in the making does not, goes back (the
    // free list is empty here: none is in it twice)
    let mut held = vec![false; self.cap as usize];
    for f in self.slots.iter().filter(|f| Arc::strong_count(&f.lease) > 1 && f.store == self.stores) {
      for &s in &f.uses {
        held[s as usize] = true;
      }
    }
    for s in 0..self.cap {
      if !held[s as usize] && self.used[s as usize] != self.seq {
        let key = std::mem::replace(&mut self.keys[s as usize], TileKey::Empty);
        if key != TileKey::Empty {
          self.map.remove(&key);
        }
        self.free.push(s);
      }
    }
    if let Some(s) = self.free.pop() {
      return Ok(s);
    }
    // every slot is in a frame somebody holds: a store twice as large, the old one theirs
    self.grow((self.cap * 2).max(1024))?;
    self.next += 1;
    Ok(self.next - 1)
  }

  /// A tile store of `cap` slots, with the tiles of the old one.
  fn grow(&mut self, cap: u32) -> Result<()> {
    let words = 128 * self.planes as u64;
    if cap as u64 * words * 4 > self.ctx.max_binding() {
      return Err(Error::Gpu(format!("a tile store of {cap} tiles is more than one binding")));
    }
    let store = self.ctx.storage("frame: tile store", cap as u64 * words * 4);
    if self.cap > 0 {
      let mut enc = self.ctx.device.create_command_encoder(&Default::default());
      enc.copy_buffer_to_buffer(&self.store, 0, &store, 0, self.cap as u64 * words * 4);
      self.ctx.queue.submit(Some(enc.finish()));
    }
    self.store = store;
    self.stores += 1;
    self.keys.resize(cap as usize, TileKey::Empty);
    self.used.resize(cap as usize, 0);
    self.cap = cap;
    Ok(())
  }

  /// A frame of the host's state: `nx × ny` tiles of 64 cells from `origin`, tile `t` (row-major)
  /// keyed by `keys[t]`; `fill(t, rows)` writes the rows of a tile new to the device (`planes`
  /// planes of 64 rows, bit `x` the cell at `x`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn host_frame(&mut self, generation: u64, holder: EngineKind, rect: Rect, planes: u32, origin: (i64, i64), nx: usize, ny: usize, keys: &[TileKey], fill: &mut dyn FnMut(usize, &mut [u64])) -> Result<GpuFrame> {
    self.ctx.check()?;
    if planes != self.planes {
      // another rule: the store starts again
      self.planes = planes;
      self.map.clear();
      self.free.clear();
      (self.cap, self.next) = (0, 0);
      self.keys.clear();
      self.used.clear();
    }
    let tile_words = 128 * planes as usize;
    if self.cap == 0 {
      self.grow(((2 * nx * ny) as u32).next_power_of_two().max(1024))?;
    }
    let w = self.ctx.watch();
    let i = self.slot(nx as u64 * ny as u64 * 4);
    // the grid of slots, the tiles new to the device and their slots
    let mut grid = vec![EMPTY; nx * ny];
    let mut new_slots: Vec<u32> = Vec::new();
    let mut new_tiles: Vec<usize> = Vec::new();
    self.rows.resize(planes as usize * 64, 0);
    let mut kept = 0u32;
    for (t, key) in keys.iter().enumerate() {
      if *key == TileKey::Empty {
        continue;
      }
      let s = match self.map.get(key) {
        Some(&s) => {
          kept += 1;
          s
        }
        None => {
          let s = self.tile_slot()?;
          self.map.insert(*key, s);
          self.keys[s as usize] = *key;
          new_slots.push(s);
          new_tiles.push(t);
          s
        }
      };
      self.used[s as usize] = self.seq;
      grid[t] = s;
    }
    // the store may have grown meanwhile: the frame names the store its tiles are in
    let sent_tiles = new_slots.len() as u32;
    let mut sent = (grid.len() * 4) as u64;
    if sent_tiles > 0 {
      let head = (sent_tiles as usize).next_multiple_of(64);
      let tile_bytes = tile_words * 4;
      let total = (head * 4 + new_tiles.len() * tile_bytes) as u64;
      if self.upload.size() < total {
        self.upload = self.ctx.storage("frame: tiles sent", total.next_power_of_two());
      }
      new_slots.resize(head, 0);
      self.ctx.queue.write_buffer(&self.upload, 0, bytemuck::cast_slice(&new_slots));
      // the tiles' rows straight into the queue's staging memory, a tile at a time
      let size = wgpu::BufferSize::new(total - head as u64 * 4).expect("tiles");
      let mut view = self.ctx.queue.write_buffer_with(&self.upload, head as u64 * 4, size).ok_or_else(|| Error::Gpu("no staging memory for the frame's tiles".into()))?;
      for (j, &t) in new_tiles.iter().enumerate() {
        fill(t, &mut self.rows);
        view.slice(j * tile_bytes..(j + 1) * tile_bytes).copy_from_slice(bytemuck::cast_slice(&self.rows));
      }
      drop(view);
      self.ctx.queue.write_buffer(&self.scatter_uniform, 0, bytemuck::cast_slice(&[sent_tiles, tile_words as u32, head as u32, head as u32]));
      let bg = self.ctx.bind(&self.scatter, &[&self.scatter_uniform, &self.upload, &self.store]);
      let (gx, gy) = self.ctx.grid64(sent_tiles as u64 * tile_words as u64);
      let mut enc = self.ctx.device.create_command_encoder(&Default::default());
      {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.scatter);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
      }
      self.ctx.queue.submit(Some(enc.finish()));
      sent += total;
    }
    self.ctx.queue.write_buffer(&self.slots[i].grid, 0, bytemuck::cast_slice(&grid));
    // (the slots this frame keeps from other tiles while it is held)
    let uses: Vec<u32> = grid.iter().copied().filter(|&s| s != EMPTY).collect();
    self.slots[i].uses = uses;
    self.slots[i].store = self.stores;
    let mut p = [0u32; 16];
    p[0] = 1;
    p[1] = planes;
    p[2] = (rect.x - origin.0) as i32 as u32;
    p[3] = (rect.y - origin.1) as i32 as u32;
    p[4] = nx as u32;
    p[5] = ny as u32;
    p[6] = 6;
    p[7] = 6;
    p[8] = tile_words as u32;
    p[9] = 128;
    p[10] = 0;
    p[11] = 1;
    let d = self.dummy.clone();
    let frame = self.finish(i, generation, rect, FrameLayout::Ids, holder, p, origin, self.store.clone(), [d.clone(), d.clone(), d.clone(), d], sent, 0, (sent_tiles, kept));
    w.end()?;
    Ok(frame)
  }

  /// The states of `frame`'s view as its shader decodes them, a byte a cell, row by row: a
  /// dispatch of [`frame_wgsl`] on the device and a read-back (for tests and checks, not for
  /// frames).
  pub fn decode(&mut self, frame: &GpuFrame) -> Result<Vec<u8>> {
    let (w, h) = (frame.rect.w as u32, frame.rect.h as u32);
    if self.decode.is_none() {
      let src = format!("{}\n{DECODE_WGSL}", frame_wgsl(0));
      self.decode = Some(self.ctx.pipeline("frame decode", &src, "main", false)?);
    }
    let pipe = self.decode.as_ref().expect("the decoder");
    let out = self.ctx.storage("frame decoded", w as u64 * h as u64 * 4);
    let d = self.ctx.uniform("frame decode", &[w, h, 0, 0]);
    self.ctx.watched(|| {
      let g0 = frame.bind_group(&self.ctx.device, &pipe.get_bind_group_layout(0));
      let g1 = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(1), entries: &[wgpu::BindGroupEntry { binding: 0, resource: d.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() }] });
      let mut enc = self.ctx.device.create_command_encoder(&Default::default());
      {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &g0, &[]);
        pass.set_bind_group(1, &g1, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
      }
      self.ctx.queue.submit(Some(enc.finish()));
      Ok(self.ctx.read_u32(&out, 0, w as u64 * h as u64).into_iter().map(|s| s as u8).collect())
    })
  }
}

impl GpuFrame {
  /// The bind group layout's entries of the frame shader's group ([`frame_wgsl`]), visible to
  /// `stages`.
  pub fn layout_entries(stages: wgpu::ShaderStages) -> [wgpu::BindGroupLayoutEntry; 7] {
    let storage = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: stages, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None };
    [
      wgpu::BindGroupLayoutEntry { binding: 0, visibility: stages, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
      storage(1),
      storage(2),
      storage(3),
      storage(4),
      storage(5),
      storage(6),
    ]
  }

  /// The frame's bind group on `layout` (one made of [`GpuFrame::layout_entries`], or a
  /// pipeline's own for the frame shader's group).
  pub fn bind_group(&self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = self.buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ghl frame"), layout, entries: &entries })
  }
}
