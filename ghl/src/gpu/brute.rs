//! Plain cells on the GPU (Stage 1): a dense grid of bit-planes stepped without memoization, by
//! the plain kernel (one invocation per 32 cells, one generation per dispatch) or the active-tile
//! kernel (`k` generations per dispatch in workgroup memory, only on the tiles near something that
//! changed). All generations of an epoch go into one compute pass. The grid grows with a margin
//! when live cells come near its ring.

use std::sync::Mutex;

use super::{
  context::GpuContext,
  kernels::{self, RuleSource},
};
use crate::{io::Grid, query::Rect, rule::Rule, Result};

/// The compiled kernels of a rule.
pub struct DenseKernels {
  pub src: RuleSource,
  pub plain: wgpu::ComputePipeline,
  /// the active-tile kernel, for each of its generations per dispatch (`tile_ks`), and the plain
  /// kernel over a region: the variants a run chooses among ([`DenseGrid::set_variant`])
  pub tiles: Vec<wgpu::ComputePipeline>,
  pub tile_ks: Vec<u32>,
  plain_region: wgpu::ComputePipeline,
  plain_layout: wgpu::BindGroupLayout,
  /// the tile of the first variant: groups, rows, generations per dispatch (every variant has the
  /// same groups and rows)
  pub tile_shape: (u32, u32, u32),
  pub census: wgpu::ComputePipeline,
  /// the box of a grid's live cells, reduced on the GPU (`kernels::bound`)
  pub bound: wgpu::ComputePipeline,
  pub blit: wgpu::ComputePipeline,
  /// base tiles into an empty grid (`kernels::scatter_tiles`)
  pub scatter: wgpu::ComputePipeline,
  /// a grid's live blocks into a buffer as large as they are (`kernels::gather_blocks`)
  pub gather: wgpu::ComputePipeline,
  pub extra: Option<wgpu::Buffer>,
  /// the active-tile kernel's bindings: its uniform is one record of many, chosen per dispatch
  tile_layout: wgpu::BindGroupLayout,
  /// the scan that lists the active tiles before a dispatch over the list
  scan: wgpu::ComputePipeline,
  /// dispatches recorded in one pass at most (`Tuning::gpu.max_dispatches`)
  pub max_dispatches: u64,
  /// active tiles from which the scan lists them (`Tuning::gpu.list_from`)
  pub list_from: u32,
  scan_layout: wgpu::BindGroupLayout,
}

/// Bytes of one uniform record of the active-tile kernel.
const RECORD: u64 = 48;
/// Tiles in a dispatch's rectangle from which the active tiles are listed first and only they are
/// launched: a tile that is launched to find itself idle costs about 18 ns, the scan and its
/// dispatch about 5 µs (`GHL_LIST_FROM` tries another).
const LIST_FROM: u32 = 256;

/// The shared tile's shape for `b` bit-planes as the miss path's atlas uses it: `k = 16`
/// generations, within 256 invocations and 16 KiB of workgroup memory.
pub fn tile_shape(b: u32, limits: &wgpu::Limits) -> (u32, u32, u32) {
  let inv = limits.max_compute_invocations_per_workgroup.min(256);
  let mem = limits.max_compute_workgroup_storage_size.min(16384);
  let mut k = 16u32;
  loop {
    for th in [8u32, 6, 4, 2] {
      for tw in [4u32, 3, 2, 1] {
        let (ew, eh) = (tw + 2, th + 2 * k);
        if ew * eh <= inv && 2 * ew * eh * b * 4 <= mem && eh <= limits.max_compute_workgroup_size_y && ew <= limits.max_compute_workgroup_size_x {
          return (tw, th, k);
        }
      }
    }
    k /= 2;
    if k == 0 {
      return (1, 1, 1);
    }
  }
}

/// Whether the device can run an active tile of `tw` groups by `th` rows for `k` generations of
/// `b` bit-planes. A tile is at least as tall as its generations, so that what reaches a tile within
/// one dispatch comes from its eight neighbours: the kernel's test of activity rests on that.
fn shape_fits((tw, th, k): (u32, u32, u32), b: u32, limits: &wgpu::Limits) -> bool {
  let (ew, eh) = (tw + 2, th + 2 * k);
  tw >= 1 && k >= 1 && th >= k && k <= 32 && ew * eh <= limits.max_compute_invocations_per_workgroup && 2 * ew * eh * b * 4 + 4 <= limits.max_compute_workgroup_storage_size && eh <= limits.max_compute_workgroup_size_y && ew <= limits.max_compute_workgroup_size_x
}

/// The active tile's shape for `b` bit-planes: the first of a few shapes that the device's limits
/// allow. Two groups by 48 rows for 16 generations measured best or near it on every case of the
/// suite that the GPU runs (`examples/gpubench.rs` and `examples/run.rs` with
/// `GHL_TILE_SHAPE=tw,th,k`, which tries another): narrow tiles follow small activity closely and
/// spread it over more of the GPU's multiprocessors, where a wide tile puts it all on one.
pub fn active_shape(b: u32, limits: &wgpu::Limits) -> (u32, u32, u32) {
  active_shape_or(None, b, limits)
}

/// The active tile: `chosen` where it fits the device (`Tuning::gpu_tile_shape`), else as
/// [`active_shape`].
pub fn active_shape_or(chosen: Option<(u32, u32, u32)>, b: u32, limits: &wgpu::Limits) -> (u32, u32, u32) {
  if let Some(s) = chosen.filter(|&s| shape_fits(s, b, limits)) {
    return s;
  }
  if let Some(v) = std::env::var("GHL_TILE_SHAPE").ok().map(|v| v.split(',').filter_map(|x| x.parse::<u32>().ok()).collect::<Vec<_>>()).filter(|v| v.len() == 3) {
    if shape_fits((v[0], v[1], v[2]), b, limits) {
      return (v[0], v[1], v[2]);
    }
  }
  [(2u32, 48u32, 16u32), (2, 32, 16), (2, 16, 8), (2, 8, 4), (1, 4, 2)].into_iter().find(|&s| shape_fits(s, b, limits)).unwrap_or((1, 1, 1))
}

impl DenseKernels {
  pub fn new(ctx: &GpuContext, rule: &Rule) -> Result<DenseKernels> {
    DenseKernels::with_shape(ctx, rule, None)
  }

  /// The kernels with the active tile `shape` where the device fits it ([`active_shape_or`]).
  pub fn with_shape(ctx: &GpuContext, rule: &Rule, shape: Option<(u32, u32, u32)>) -> Result<DenseKernels> {
    DenseKernels::with_tuning(ctx, rule, &crate::tuning::Gpu { tile_shape: shape, ..Default::default() })
  }

  /// The kernels as `tuning` says: the active tile, the second variant of 12 generations, the
  /// dispatches of a pass, the scan's threshold.
  pub fn with_tuning(ctx: &GpuContext, rule: &Rule, tuning: &crate::tuning::Gpu) -> Result<DenseKernels> {
    let src = kernels::rule_source(rule);
    let b = src.planes;
    let plain = ctx.pipeline("plain", &kernels::plain(&src), "main", true)?;
    let tile_shape = active_shape_or(tuning.tile_shape, b, &ctx.limits);
    // an explicit layout: the uniform takes an offset per dispatch
    let buffer = |binding: u32, ty: wgpu::BufferBindingType, dynamic: bool| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None }, count: None };
    let (ro, rw) = (wgpu::BufferBindingType::Storage { read_only: true }, wgpu::BufferBindingType::Storage { read_only: false });
    let mut entries = vec![buffer(0, wgpu::BufferBindingType::Uniform, true), buffer(1, ro, false), buffer(2, rw, false), buffer(3, ro, false), buffer(4, rw, false), buffer(5, ro, false), buffer(6, ro, false), buffer(7, rw, false)];
    if src.extra.is_some() {
      entries.push(buffer(8, ro, false));
    }
    let tile_layout = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("active-tile"), entries: &entries });
    let layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("active-tile"), bind_group_layouts: &[Some(&tile_layout)], immediate_size: 0 });
    // whether an empty neighbourhood stays empty, at both parities (B0 rules are stored so that it
    // does; a rule table need not)
    let quiet = {
      let mut g = crate::cpu::PlaneGrid::new(rule.planes() as usize, 64, 8);
      let mut tmp = g.clone();
      let leaf = crate::cpu::Leaf::new(rule).with_simd(false);
      (0..2u64).all(|gen0| {
        leaf.step(&mut g, &mut tmp, 1, gen0);
        g.to_cells(64, 8).iter().all(|&c| c == 0)
      })
    };
    // the active tile for its generations, and for twelve where it runs sixteen: a tile is skipped
    // while its neighbourhood repeats with a period that divides them, and the signals of a
    // Hutton32 machine repeat every 6 or 12 generations as often as every 8 or 16
    let mut tile_ks = vec![tile_shape.2];
    if tuning.k12 && tile_shape.2 == 16 && shape_fits((tile_shape.0, tile_shape.1, 12), b, &ctx.limits) {
      tile_ks.push(12);
    }
    let tiles = tile_ks.iter().map(|&kk| ctx.pipeline_in(&format!("active-tile k{kk}"), &kernels::active_tile(&src, tile_shape.0, tile_shape.1, kk, quiet), "main", true, Some(&layout))).collect::<Result<Vec<_>>>()?;
    let mut entries = vec![buffer(0, wgpu::BufferBindingType::Uniform, true), buffer(1, ro, false), buffer(2, rw, false)];
    if src.extra.is_some() {
      entries.push(buffer(3, ro, false));
    }
    let plain_layout = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("plain region"), entries: &entries });
    let layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("plain region"), bind_group_layouts: &[Some(&plain_layout)], immediate_size: 0 });
    let plain_region = ctx.pipeline_in("plain region", &kernels::plain_region(&src), "main", true, Some(&layout))?;
    let scan_layout = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("scan"), entries: &[buffer(0, wgpu::BufferBindingType::Uniform, true), buffer(1, ro, false), buffer(2, rw, false), buffer(3, rw, false), buffer(4, rw, false), buffer(5, rw, false)] });
    let layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("scan"), bind_group_layouts: &[Some(&scan_layout)], immediate_size: 0 });
    let scan = ctx.pipeline_in("scan", &kernels::scan_tiles(), "main", true, Some(&layout))?;
    let census = ctx.pipeline("census", &kernels::census(b), "main", true)?;
    let bound = ctx.pipeline("bound", &kernels::bound(b), "main", true)?;
    let blit = ctx.pipeline("blit", &kernels::blit(b), "main", true)?;
    let scatter = ctx.pipeline("scatter", &kernels::scatter_tiles(), "main", true)?;
    let gather = ctx.pipeline("gather", &kernels::gather_blocks(), "main", true)?;
    let extra = src.extra.as_ref().map(|w| ctx.storage_init("rule", w));
    let list_from = tuning.list_from.or_else(|| std::env::var("GHL_LIST_FROM").ok().and_then(|v| v.parse().ok())).unwrap_or(LIST_FROM);
    Ok(DenseKernels { src, plain, tiles, tile_ks, plain_region, plain_layout, tile_shape, census, bound, blit, scatter, gather, extra, tile_layout, scan, scan_layout, max_dispatches: tuning.max_dispatches, list_from })
  }
  pub fn name(&self) -> String {
    self.src.name.clone()
  }
  /// The variants a run chooses among: the active tile for each of its generations per dispatch,
  /// then the plain kernel over a region.
  pub fn variants(&self) -> usize {
    self.tiles.len() + 1
  }
  /// Generations per dispatch of variant `v` (one for the plain kernel).
  pub fn k_of(&self, v: usize) -> u64 {
    self.tile_ks.get(v).map_or(1, |&kk| kk as u64)
  }
  /// What variant `v` is called in traces and samples.
  pub fn variant_name(&self, v: usize) -> String {
    match self.tile_ks.get(v) {
      Some(kk) => format!("active tile, k = {kk}"),
      None => "plain kernel over the light cone".into(),
    }
  }
}

/// What the census of a grid found: population and the bounding box of the live cells (absolute).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
  pub population: u64,
  pub bbox: Option<(i64, i64, i64, i64)>,
}

/// The smallest rectangle holding both (absolute, upper bounds exclusive).
fn union(a: Option<(i64, i64, i64, i64)>, b: Option<(i64, i64, i64, i64)>) -> Option<(i64, i64, i64, i64)> {
  match (a, b) {
    (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3))),
    (a, None) => a,
    (None, b) => b,
  }
}

/// What the tiles' flags last showed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Activity {
  /// the tiles with a flag in either buffer: the first, and one past the last, each way
  pub tiles: Option<(u32, u32, u32, u32)>,
  /// tiles that changed in the last dispatch
  pub changed: u32,
  /// tiles that hold a live cell
  pub live: u32,
}

/// A dense grid of bit-planes on the GPU.
/// The buffers of [`DenseGrid::gather_blocks`], kept from one gather to the next: room for `cap`
/// blocks of `planes` planes.
pub struct Gather {
  cap: u32,
  planes: u32,
  head: wgpu::Buffer,
  out: wgpu::Buffer,
}

/// A gather in flight ([`DenseGrid::gather_submit`]).
pub struct PendingGather {
  staging: wgpu::Buffer,
  /// 0 while the GPU works, 1 mapped, 2 failed
  done: std::sync::Arc<std::sync::atomic::AtomicU8>,
  cap: u64,
  block_words: u64,
  bx0: i64,
  by0: i64,
  nbx: u64,
}

impl PendingGather {
  /// Without waiting: `None` while the GPU is not done; then each live block's place on the
  /// lattice of 64 cells and its words, or `Err` with the number of live blocks where they were
  /// more than the copy held (0: the mapping failed).
  #[allow(clippy::type_complexity)]
  pub fn poll(&self, ctx: &GpuContext) -> Option<std::result::Result<(Vec<(i32, i32)>, Vec<u32>), u64>> {
    if ctx.is_lost() {
      return Some(Err(0));
    }
    let _ = ctx.device.poll(wgpu::PollType::Poll);
    match self.done.load(std::sync::atomic::Ordering::Acquire) {
      0 => return None,
      2 => {
        // the mapping fails on a lost device
        ctx.set_lost();
        return Some(Err(0));
      }
      _ => {}
    }
    let (count, ids, words) = {
      let Ok(data) = self.staging.slice(..).get_mapped_range() else {
        // the buffer went with its device (`wgpu::Device::destroy`)
        ctx.set_lost();
        return Some(Err(0));
      };
      let all: &[u32] = bytemuck::cast_slice(&data);
      let count = all[0] as u64;
      if count > self.cap {
        (count, Vec::new(), Vec::new())
      } else {
        let at = (1 + self.cap) as usize;
        (count, all[1..1 + count as usize].to_vec(), all[at..at + (count * self.block_words) as usize].to_vec())
      }
    };
    self.staging.unmap();
    if count > self.cap {
      return Some(Err(count));
    }
    let pos = ids.iter().map(|&i| ((self.bx0 + (i as u64 % self.nbx) as i64) as i32, (self.by0 + (i as u64 / self.nbx) as i64) as i32)).collect();
    Some(Ok((pos, words)))
  }
}

pub struct DenseGrid {
  /// groups per row and rows, the ring included
  pub ww: u32,
  pub h: u32,
  /// absolute coordinates of the first interior cell
  pub x0: i64,
  pub y0: i64,
  pub b: u32,
  pub bufs: [wgpu::Buffer; 2],
  pub cur: usize,
  uni: [wgpu::Buffer; 2],
  census_out: wgpu::Buffer,
  /// bind groups `[source buffer][parity]` of the plain kernel, and the census per buffer
  plain_bg: [[wgpu::BindGroup; 2]; 2],
  census_bg: [wgpu::BindGroup; 2],
  /// the active tile (groups, rows, generations) and the tiles across and down
  shape: (u32, u32, u32),
  pub ntx: u32,
  pub nty: u32,
  /// per tile, one word beside each buffer of cells: bit 0, the tile changed in the dispatch that
  /// wrote the buffer; bit 1, it holds a live cell; bits 2 to 5, it changed in the strip along its
  /// top, bottom, left or right edge. Outside the region all are zero. Read by the kernels only
  /// (the host reads the epoch's record).
  #[allow(dead_code)]
  flags: [wgpu::Buffer; 2],
  /// the active-tile kernel's uniform records, one per dispatch of a pass, the bytes between two
  /// records, and the bind groups per source buffer
  tile_uni: wgpu::Buffer,
  stride: u64,
  tile_bg: [wgpu::BindGroup; 2],
  /// the active tiles of a dispatch, listed by the scan, and per dispatch of a pass the counts of
  /// its indirect dispatch (four words: across, down, one, tiles listed)
  #[allow(dead_code)]
  list: wgpu::Buffer,
  args: wgpu::Buffer,
  scan_bg: [wgpu::BindGroup; 2],
  /// tiles in a dispatch's rectangle from which it goes over a list
  pub list_from: u32,
  /// the epoch's record of the flags (`kernels::NOTE_FN`: box of flagged tiles, changed and live
  /// tiles summed), the bound of a buffer's live cells (four words), the staging buffer both are
  /// read through, the bound's bind groups per buffer, and the dispatches of the active tile since
  /// the record was cleared
  acc: wgpu::Buffer,
  bound_out: wgpu::Buffer,
  small_staging: wgpu::Buffer,
  bound_bg: [wgpu::BindGroup; 2],
  epoch_dispatches: u32,
  /// dispatches recorded in one pass at most ([`DenseKernels::max_dispatches`])
  max_dispatches: u64,
  /// the tiles the last dispatch covered (first, and one past the last, each way): a flag may be
  /// set there and nowhere else
  flagged: Option<(u32, u32, u32, u32)>,
  /// the flags say nothing about the current cells (an upload, a step by the plain kernel): the
  /// next dispatch steps every tile of the region
  force: bool,
  /// the variant that steps the grid (`DenseKernels::variants`)
  variant: usize,
  /// the plain kernel over a region, per source buffer (its records are the tiles' uniform)
  plain_r_bg: [wgpu::BindGroup; 2],
  /// dispatches of the active-tile kernel since the last forced one: below two, the other buffer
  /// was not written by one, its flags say nothing, and the box of the last step's start holds its
  /// live cells
  fresh: u32,
  start_live: Option<(i64, i64, i64, i64)>,
  /// the census of the current cells, once taken
  census: Mutex<Option<Census>>,
  /// where cells may be live (absolute; exact after a census, to a tile's precision after the
  /// flags were read)
  live: Option<(i64, i64, i64, i64)>,
  pub activity: Activity,
}

impl DenseGrid {
  /// Interior cells: width and height.
  pub fn cells(&self) -> (u64, u64) {
    ((self.ww as u64 - 2) * 32, self.h as u64 - 2)
  }
  pub fn bytes(&self) -> u64 {
    2 * self.ww as u64 * self.h as u64 * self.b as u64 * 4
  }
  /// The tiles' flags beside the current cells, a word per tile, row by row (a read-back): bit 0,
  /// the tile changed in the dispatch that wrote the cells; bit 1, it holds a live cell; bits 2 to
  /// 5, it changed along its top, bottom, left or right edge.
  pub fn tile_flags(&self, ctx: &GpuContext) -> Vec<u32> {
    ctx.read_u32(&self.flags[self.cur], 0, self.ntx as u64 * self.nty as u64)
  }
  /// The active tile in cells: width and height.
  pub fn tile_cells(&self) -> (u64, u64) {
    (self.shape.0 as u64 * 32, self.shape.1 as u64)
  }

  fn bind(ctx: &GpuContext, k: &DenseKernels, p: &wgpu::ComputePipeline, bufs: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let mut all: Vec<&wgpu::Buffer> = bufs.to_vec();
    if let Some(x) = &k.extra {
      all.push(x);
    }
    ctx.bind(p, &all)
  }

  /// A grid of `w x h` interior cells at `(x0, y0)` with `cells` (row-major, `w * h`) in it.
  pub fn new(ctx: &GpuContext, k: &DenseKernels, w: u64, h: u64, x0: i64, y0: i64, cells: Option<&Grid>) -> Result<DenseGrid> {
    let b = k.src.planes;
    let ww = (w.div_ceil(32) + 2) as u32;
    let hh = (h + 2) as u32;
    let words = ww as u64 * hh as u64 * b as u64;
    if words * 4 > ctx.max_binding() {
      return Err(crate::Error::Gpu(format!("a grid of {w}x{h} cells needs {} MiB, above one binding", (words * 4) >> 20)));
    }
    // every kernel covers the grid in one dispatch, 8 groups by 8 rows a workgroup at the least
    if ww.div_ceil(8).max(hh.div_ceil(8)) > ctx.max_groups() {
      return Err(crate::Error::Gpu(format!("a grid of {w}x{h} cells is more than one dispatch of {} workgroups a dimension covers", ctx.max_groups())));
    }
    // a buffer starts as zeros: only cells are uploaded
    let a = match cells {
      None => ctx.storage("cells A", words * 4),
      Some(g) => {
        let mut data = vec![0u32; words as usize];
        for y in 0..g.h {
          for x in 0..g.w {
            let c = g.cells[y * g.w + x] as u32;
            if c != 0 {
              let base = ((y + 1) * ww as usize + 1 + x / 32) * b as usize;
              for kk in 0..b as usize {
                data[base + kk] |= ((c >> kk) & 1) << (x % 32);
              }
            }
          }
        }
        ctx.storage_init("cells A", &data)
      }
    };
    let bb = ctx.storage("cells B", words * 4);
    let uni = [ctx.uniform("grid even", &[ww, hh, 0, 0]), ctx.uniform("grid odd", &[ww, hh, 1, 0])];
    let census_out = ctx.storage("census", (hh as u64) * 12);
    let bufs = [a, bb];
    let plain = |s: usize, par: usize| Self::bind(ctx, k, &k.plain, &[&uni[par], &bufs[s], &bufs[s ^ 1]]);
    let plain_bg = [[plain(0, 0), plain(0, 1)], [plain(1, 0), plain(1, 1)]];
    let census_bg = [ctx.bind(&k.census, &[&uni[0], &bufs[0], &census_out]), ctx.bind(&k.census, &[&uni[0], &bufs[1], &census_out])];
    // the active tiles: tile `t` holds groups `t * tw + 1 ..= t * tw + tw`, and rows likewise
    let shape = k.tile_shape;
    let (ntx, nty) = (ww.div_ceil(shape.0), (hh - 2).div_ceil(shape.1));
    let tiles = ntx as u64 * nty as u64;
    let flags = [ctx.storage("flags A", tiles * 4), ctx.storage("flags B", tiles * 4)];
    let stride = (ctx.limits.min_uniform_buffer_offset_alignment as u64).max(RECORD);
    let tile_uni = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("tiles"), size: k.max_dispatches * stride, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let list = ctx.storage("active tiles", tiles * 4);
    let acc = ctx.storage("epoch record", 32);
    let bound_out = ctx.storage("bound", 16);
    let small_staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("small read"), size: 32, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let bound_bg = [ctx.bind(&k.bound, &[&uni[0], &bufs[0], &bound_out]), ctx.bind(&k.bound, &[&uni[0], &bufs[1], &bound_out])];
    let args = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("dispatch counts"), size: k.max_dispatches * 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let sb = |s: usize| {
      let entries = [
        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &tile_uni, offset: 0, size: std::num::NonZeroU64::new(RECORD) }) },
        wgpu::BindGroupEntry { binding: 1, resource: flags[s].as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: flags[s ^ 1].as_entire_binding() },
        wgpu::BindGroupEntry { binding: 3, resource: list.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 4, resource: args.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 5, resource: acc.as_entire_binding() },
      ];
      ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &k.scan_layout, entries: &entries })
    };
    let scan_bg = [sb(0), sb(1)];
    let tb = |s: usize| {
      let mut entries = vec![
        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &tile_uni, offset: 0, size: std::num::NonZeroU64::new(RECORD) }) },
        wgpu::BindGroupEntry { binding: 1, resource: bufs[s].as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: bufs[s ^ 1].as_entire_binding() },
        wgpu::BindGroupEntry { binding: 3, resource: flags[s].as_entire_binding() },
        wgpu::BindGroupEntry { binding: 4, resource: flags[s ^ 1].as_entire_binding() },
        wgpu::BindGroupEntry { binding: 5, resource: list.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 6, resource: args.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 7, resource: acc.as_entire_binding() },
      ];
      if let Some(x) = &k.extra {
        entries.push(wgpu::BindGroupEntry { binding: 8, resource: x.as_entire_binding() });
      }
      ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &k.tile_layout, entries: &entries })
    };
    let tile_bg = [tb(0), tb(1)];
    let pb = |s: usize| {
      let mut entries = vec![
        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &tile_uni, offset: 0, size: std::num::NonZeroU64::new(32) }) },
        wgpu::BindGroupEntry { binding: 1, resource: bufs[s].as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: bufs[s ^ 1].as_entire_binding() },
      ];
      if let Some(x) = &k.extra {
        entries.push(wgpu::BindGroupEntry { binding: 3, resource: x.as_entire_binding() });
      }
      ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &k.plain_layout, entries: &entries })
    };
    let plain_r_bg = [pb(0), pb(1)];
    let live = cells.and_then(|g| g.bbox()).map(|(a, b, c, d)| (x0 + a as i64, y0 + b as i64, x0 + c as i64, y0 + d as i64));
    let census = cells.map(|c| Census { population: c.population() as u64, bbox: live });
    Ok(DenseGrid { ww, h: hh, x0, y0, b, bufs, cur: 0, uni, census_out, plain_bg, census_bg, shape, ntx, nty, flags, tile_uni, stride, tile_bg, list, args, scan_bg, acc, bound_out, small_staging, bound_bg, epoch_dispatches: 0, list_from: k.list_from, max_dispatches: k.max_dispatches, flagged: None, force: true, variant: 0, plain_r_bg, fresh: 0, start_live: None, census: Mutex::new(census), live, activity: Activity::default() })
  }

  /// Base tiles into the grid made empty: `words`, their bit-planes one tile after another
  /// (`planes * wpp` words each, rows of `side` bits, `32 / side` rows a word), and `pos`, per tile
  /// its group, the shift of its first column within the group and its first row of the grid (the
  /// ring's included). `live` is where they are live.
  #[allow(clippy::too_many_arguments)]
  pub fn scatter_tiles(&mut self, ctx: &GpuContext, k: &DenseKernels, side: u32, wpp: u32, words: &[u32], pos: &[u32], live: Option<(i64, i64, i64, i64)>) {
    let n = (pos.len() / 3) as u32;
    if n > 0 {
      let total = n as u64 * self.b as u64 * side as u64;
      let groups = total.div_ceil(64);
      let across = groups.min(ctx.max_groups() as u64) as u32;
      let down = groups.div_ceil(across as u64) as u32;
      let rows_per_word = (32 / side).max(1);
      let mask = if side >= 32 { u32::MAX } else { (1u32 << side) - 1 };
      let q = ctx.uniform("scatter", &[n, side, wpp, self.b, self.ww, rows_per_word, mask, across]);
      let (wb, pb) = (ctx.storage_init("tile words", words), ctx.storage_init("tile places", pos));
      let bg = ctx.bind(&k.scatter, &[&q, &wb, &pb, &self.bufs[self.cur]]);
      let mut enc = ctx.device.create_command_encoder(&Default::default());
      {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&k.scatter);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(across, down, 1);
      }
      ctx.queue.submit(Some(enc.finish()));
    }
    self.live = live;
    *self.census.get_mut().unwrap() = None;
    self.force = true;
  }

  /// The cells of rows `row0..` (rows of the grid, the ring's included) as `words`, whole rows of
  /// `ww` groups: an upload into a grid made empty. `live` is where they are live.
  pub fn write_rows(&mut self, ctx: &GpuContext, row0: u32, words: &[u32], live: Option<(i64, i64, i64, i64)>) {
    ctx.write(&self.bufs[self.cur], row0 as u64 * self.ww as u64 * self.b as u64, words);
    self.live = live;
    *self.census.get_mut().unwrap() = None;
    self.force = true;
  }

  /// Step with variant `v` from now on (`DenseKernels::variants`). A new variant's test of activity
  /// says nothing about the flags of the one before: its first dispatch steps every tile.
  pub fn set_variant(&mut self, v: usize) {
    if v != self.variant {
      self.variant = v;
      self.force = true;
    }
  }
  pub fn variant(&self) -> usize {
    self.variant
  }

  /// The tiles that hold a cell within `reach` cells of where cells may be live: the first, and
  /// one past the last, each way.
  fn tiles_within(&self, reach: i64) -> Option<(u32, u32, u32, u32)> {
    let (tw, th) = (self.shape.0 as i64 * 32, self.shape.1 as i64);
    self.live.map(|(x0, y0, x1, y1)| {
      let lo = |v: i64, t: i64, n: u32| (v - reach).div_euclid(t).clamp(0, n as i64 - 1) as u32;
      let hi = |v: i64, t: i64, n: u32| ((v + reach - 1).div_euclid(t) + 1).clamp(1, n as i64) as u32;
      let (ax, ay) = (lo(x0 - self.x0, tw, self.ntx), lo(y0 - self.y0, th, self.nty));
      (ax, ay, hi(x1 - self.x0, tw, self.ntx).max(ax + 1), hi(y1 - self.y0, th, self.nty).max(ay + 1))
    })
  }

  /// Record `gens` generations from generation `gen0` and submit them: with `active`, whole
  /// dispatches of the active-tile kernel and the rest by the plain kernel, one compute pass per
  /// 1024 dispatches.
  ///
  /// A dispatch of the active-tile kernel covers the tiles that cells can have reached by its end:
  /// those within `k` cells more per dispatch of where cells may be live now (a cell moves a cell
  /// per generation at most). A tile outside is never written, so both its buffers stay empty and
  /// both its flags zero. While the flags say nothing (`force`), every dispatch also covers the
  /// tiles of the last one before, where flags may still be set.
  ///
  /// Over a rectangle of many tiles the dispatch goes in two: the scan lists the tiles to step,
  /// and the kernel is launched for those alone, by an indirect dispatch whose counts the scan
  /// wrote (`kernels::scan_tiles`).
  pub fn step(&mut self, ctx: &GpuContext, k: &DenseKernels, gens: u64, gen0: u64, active: bool) {
    if active && self.variant >= k.tiles.len() {
      self.step_plain_region(ctx, k, gens, gen0);
      return;
    }
    let v = if active { self.variant } else { 0 };
    let (tile, kk) = (&k.tiles[v], k.k_of(v));
    self.start_live = self.live;
    if active {
      ctx.queue.write_buffer(&self.acc, 0, bytemuck::cast_slice(&[u32::MAX, u32::MAX, 0, 0, 0, 0, 0, 0]));
      self.epoch_dispatches = 0;
    }
    let mut g = 0u64;
    let mut dispatches = if active { gens / kk } else { 0 };
    let keep = if self.force { self.flagged } else { None };
    let mut j = 0u64;
    loop {
      let n = dispatches.min(self.max_dispatches);
      // the whole grid's plain kernel only when the active tile was not asked for; after active
      // dispatches, the light cone's (below)
      let plain = !active && dispatches == n && g + n * kk < gens;
      if n == 0 && !plain {
        break;
      }
      // the regions and their uniform records
      let list_from = self.list_from;
      let mut any_list = false;
      let mut regions = Vec::with_capacity(n as usize);
      let mut records = vec![0u8; (n * self.stride) as usize];
      for i in 0..n {
        let mut r = self.tiles_within((kk * (j + i + 1)) as i64).unwrap_or((0, 0, 1, 1));
        if let Some(o) = keep {
          r = (r.0.min(o.0), r.1.min(o.1), r.2.max(o.2), r.3.max(o.3));
        }
        let parity = ((gen0 + g + i * kk) & 1) as u32;
        let force = (self.force && i == 0) as u32;
        let (nx, ny) = (r.2 - r.0, r.3 - r.1);
        let listed = nx * ny >= list_from;
        any_list |= listed;
        let rec = [self.ww, self.h, parity, force, r.0, r.1, self.ntx, self.nty, nx, ny, listed as u32, i as u32];
        let at = (i * self.stride) as usize;
        records[at..at + RECORD as usize].copy_from_slice(bytemuck::cast_slice(&rec));
        regions.push((r, listed));
      }
      if n > 0 {
        ctx.queue.write_buffer(&self.tile_uni, 0, &records);
      }
      if any_list {
        // no tile listed yet, and the third count of every dispatch
        let zero: Vec<u32> = (0..n).flat_map(|_| [0u32, 0, 1, 0]).collect();
        ctx.queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&zero));
      }
      let mut enc = ctx.device.create_command_encoder(&Default::default());
      {
        let mut pass = enc.begin_compute_pass(&Default::default());
        if n > 0 {
          let mut scanning = true;
          for (i, &(r, listed)) in regions.iter().enumerate() {
            let record = [(i as u64 * self.stride) as u32];
            if listed {
              pass.set_pipeline(&k.scan);
              pass.set_bind_group(0, &self.scan_bg[self.cur], &record);
              pass.dispatch_workgroups((r.2 - r.0).div_ceil(8), (r.3 - r.1).div_ceil(8), 1);
              scanning = true;
            }
            if scanning {
              pass.set_pipeline(tile);
              scanning = false;
            }
            pass.set_bind_group(0, &self.tile_bg[self.cur], &record);
            if listed {
              pass.dispatch_workgroups_indirect(&self.args, i as u64 * 16);
            } else {
              pass.dispatch_workgroups(r.2 - r.0, r.3 - r.1, 1);
            }
            self.fresh = if self.force && i == 0 { 1 } else { self.fresh.saturating_add(1) };
            self.epoch_dispatches += 1;
            self.cur ^= 1;
          }
          self.force = false;
          self.flagged = regions.last().map(|&(r, _)| r);
          g += n * kk;
          j += n;
          dispatches -= n;
        }
        if plain {
          pass.set_pipeline(&k.plain);
          while g < gens {
            pass.set_bind_group(0, &self.plain_bg[self.cur][((gen0 + g) & 1) as usize], &[]);
            pass.dispatch_workgroups((self.ww - 2).div_ceil(8), (self.h - 2).div_ceil(8), 1);
            self.cur ^= 1;
            g += 1;
          }
          self.force = true;
        }
      }
      ctx.queue.submit(Some(enc.finish()));
      if plain {
        break;
      }
    }
    if active && g < gens {
      // fewer generations than a dispatch: the plain kernel over the cone of the step's start
      self.plain_cone(ctx, k, gens - g, gen0 + g, g);
      return;
    }
    *self.census.get_mut().unwrap() = None;
  }

  /// `gens` generations by the plain kernel over the light cone: generation `i` of the run covers
  /// the cells within `i + 1` of where cells may be live at its start (`live`, which also holds
  /// every cell that may be live in the other buffer), rounded out to whole groups. A buffer's live
  /// cells then always lie in the rectangle last written into it, which every later rectangle
  /// holds, so nothing outside a rectangle needs writing. The next box of live cells counts both
  /// buffers ([`DenseGrid::refresh`]).
  fn step_plain_region(&mut self, ctx: &GpuContext, k: &DenseKernels, gens: u64, gen0: u64) {
    self.start_live = self.live;
    self.plain_cone(ctx, k, gens, gen0, 0);
  }

  /// [`DenseGrid::step_plain_region`] from a box of live cells that is `done` generations old
  /// (`start_live`): generation `i` covers the cells within `done + i + 1` of it.
  fn plain_cone(&mut self, ctx: &GpuContext, k: &DenseKernels, gens: u64, gen0: u64, done: u64) {
    let start = self.start_live;
    let (w, h) = self.cells();
    // generation `i`'s rectangle: first group, first row, groups, rows (of the interior)
    let rect = |reach: i64| -> (u32, u32, u32, u32) {
      match start {
        None => (0, 0, 1, 1),
        Some((x0, y0, x1, y1)) => {
          let gx0 = (x0 - reach - self.x0).clamp(0, w as i64 - 1) / 32;
          let gx1 = ((x1 + reach - self.x0).clamp(1, w as i64) + 31) / 32;
          let ry0 = (y0 - reach - self.y0).clamp(0, h as i64 - 1);
          let ry1 = (y1 + reach - self.y0).clamp(1, h as i64);
          (gx0 as u32, ry0 as u32, (gx1.max(gx0 + 1) - gx0) as u32, (ry1.max(ry0 + 1) - ry0) as u32)
        }
      }
    };
    let mut g = 0u64;
    while g < gens {
      let n = (gens - g).min(self.max_dispatches);
      let mut records = vec![0u8; (n * self.stride) as usize];
      let mut rects = Vec::with_capacity(n as usize);
      for i in 0..n {
        let r = rect((done + g + i + 1) as i64);
        let parity = ((gen0 + g + i) & 1) as u32;
        let rec = [self.ww, self.h, parity, 0, r.0, r.1, r.2, r.3];
        let at = (i * self.stride) as usize;
        records[at..at + 32].copy_from_slice(bytemuck::cast_slice(&rec));
        rects.push(r);
      }
      ctx.queue.write_buffer(&self.tile_uni, 0, &records);
      let mut enc = ctx.device.create_command_encoder(&Default::default());
      {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&k.plain_region);
        for (i, r) in rects.iter().enumerate() {
          pass.set_bind_group(0, &self.plain_r_bg[self.cur], &[(i as u64 * self.stride) as u32]);
          pass.dispatch_workgroups(r.2.div_ceil(8), r.3.div_ceil(8), 1);
          self.cur ^= 1;
        }
      }
      ctx.queue.submit(Some(enc.finish()));
      g += n;
    }
    self.force = true;
    *self.census.get_mut().unwrap() = None;
  }

  /// Where cells may be live after the last step: from the tiles' flags (one read-back of a word
  /// per tile and buffer) when the active-tile kernel stepped last, from a census otherwise.
  /// Blocks until the GPU has finished.
  pub fn refresh(&mut self, ctx: &GpuContext, k: &DenseKernels) {
    if self.force {
      // no flags to read: both buffers counted, the other's cells being the generation before
      // (or none), which the next steps must not leave outside their rectangles
      self.live = union(self.bound(ctx, k, self.cur), self.bound(ctx, k, self.cur ^ 1));
      self.activity = Activity::default();
      return;
    }
    // the epoch's record: the box of every tile flagged in any of its dispatches (which holds the
    // tiles flagged in either buffer now) and the changed and live tiles summed over them
    let r = self.read_small(ctx, &self.acc, 6);
    let (x0, y0, x1, y1) = (r[0], r[1], r[2], r[3]);
    let per = self.epoch_dispatches.max(1);
    let (changed, live) = (r[4] / per, r[5] / per);
    let tiles = (x1 > 0 && x0 < x1).then_some((x0, y0, x1, y1));
    self.activity = Activity { tiles, changed, live };
    let (tw, th) = (self.shape.0 as i64 * 32, self.shape.1 as i64);
    let (w, h) = self.cells();
    self.live = tiles.map(|(a, b, c, d)| (self.x0 + a as i64 * tw, self.y0 + b as i64 * th, self.x0 + (c as i64 * tw).min(w as i64), self.y0 + (d as i64 * th).min(h as i64)));
    if self.fresh < 2 {
      self.live = union(self.live, self.start_live);
    }
  }

  /// `words` words of `buf` (at most eight), read through the small staging buffer (blocks).
  fn read_small(&self, ctx: &GpuContext, buf: &wgpu::Buffer, words: u64) -> [u32; 8] {
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buf, 0, &self.small_staging, 0, words * 4);
    ctx.queue.submit(Some(enc.finish()));
    let slice = self.small_staging.slice(..words * 4);
    let mut out = [0u32; 8];
    // (zeros on a lost device: the context knows it is lost, and whoever stepped the grid sees it)
    if !ctx.map_read(&slice) {
      return out;
    }
    if let Some(w) = ctx.take_mapped(&self.small_staging, &slice) {
      out[..w.len()].copy_from_slice(&w);
    }
    out
  }

  /// The bounding box of buffer `which`'s live cells (absolute), reduced on the GPU.
  fn bound(&self, ctx: &GpuContext, k: &DenseKernels, which: usize) -> Option<(i64, i64, i64, i64)> {
    ctx.queue.write_buffer(&self.bound_out, 0, bytemuck::cast_slice(&[u32::MAX, u32::MAX, 0, 0]));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
      let mut pass = enc.begin_compute_pass(&Default::default());
      pass.set_pipeline(&k.bound);
      pass.set_bind_group(0, &self.bound_bg[which], &[]);
      pass.dispatch_workgroups((self.h - 2).div_ceil(64), 1, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let b = self.read_small(ctx, &self.bound_out, 4);
    (b[2] > 0).then(|| (self.x0 + b[0] as i64, self.y0 + b[1] as i64, self.x0 + b[2] as i64, self.y0 + b[3] as i64))
  }

  /// Population and bounding box of the current cells (one dispatch and a read-back of 12 bytes
  /// per row; kept until the next step).
  pub fn census(&self, ctx: &GpuContext, k: &DenseKernels) -> Census {
    if let Some(c) = *self.census.lock().unwrap() {
      return c;
    }
    let c = self.count(ctx, k, self.cur);
    *self.census.lock().unwrap() = Some(c);
    c
  }

  /// Population and bounding box of buffer `which`.
  fn count(&self, ctx: &GpuContext, k: &DenseKernels, which: usize) -> Census {
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
      let mut pass = enc.begin_compute_pass(&Default::default());
      pass.set_pipeline(&k.census);
      pass.set_bind_group(0, &self.census_bg[which], &[]);
      pass.dispatch_workgroups((self.h - 2).div_ceil(64), 1, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let rows = ctx.read_u32(&self.census_out, 0, (self.h as u64 - 2) * 3);
    let (mut pop, mut x0, mut x1, mut y0, mut y1) = (0u64, u32::MAX, 0u32, u64::MAX, 0u64);
    for (y, r) in rows.chunks(3).enumerate() {
      pop += r[0] as u64;
      if r[0] > 0 {
        x0 = x0.min(r[1]);
        x1 = x1.max(r[2]);
        y0 = y0.min(y as u64);
        y1 = y as u64 + 1;
      }
    }
    Census { population: pop, bbox: (pop > 0).then(|| (self.x0 + x0 as i64, self.y0 + y0 as i64, self.x0 + x1 as i64, self.y0 + y1 as i64)) }
  }

  /// The tiles the last dispatch of the active-tile kernel covered: the first, and one past the
  /// last, each way.
  pub fn region(&self) -> Option<(u32, u32, u32, u32)> {
    self.flagged
  }

  /// Where cells may be live (absolute): exact after a census, to a tile's precision after
  /// [`DenseGrid::refresh`] read the flags.
  pub fn live_box(&self) -> Option<(i64, i64, i64, i64)> {
    self.live
  }

  /// The free cells between where cells may be live and the ring, on the nearest side.
  pub fn margin(&self) -> i64 {
    let (w, h) = self.cells();
    match self.live {
      None => i64::MAX,
      Some((x0, y0, x1, y1)) => (x0 - self.x0).min(y0 - self.y0).min(self.x0 + w as i64 - x1).min(self.y0 + h as i64 - y1),
    }
  }

  /// A larger grid holding the same cells with `margin` free cells around where they may be live
  /// (a GPU copy, no read-back).
  pub fn grown(&self, ctx: &GpuContext, k: &DenseKernels, margin: i64) -> Result<DenseGrid> {
    let Some((bx0, by0, bx1, by1)) = self.live else {
      return DenseGrid::new(ctx, k, 64, 64, self.x0, self.y0, None);
    };
    // new interior: the box with the margin, its left edge on a group boundary of the old
    let left_groups = ((bx0 - margin - self.x0).div_euclid(32)).min(0);
    let nx0 = self.x0 + left_groups * 32;
    let ny0 = (by0 - margin).min(self.y0);
    let nx1 = (bx1 + margin).max(self.x0 + self.cells().0 as i64);
    let ny1 = (by1 + margin).max(self.y0 + self.cells().1 as i64);
    let mut g = DenseGrid::new(ctx, k, (nx1 - nx0) as u64, (ny1 - ny0) as u64, nx0, ny0, None)?;
    let (ox, oy) = ((-left_groups) as u32, (self.y0 - ny0) as u32);
    let q = ctx.uniform("blit", &[self.ww, self.h, g.ww, g.h, ox, oy, 0, 0]);
    let bg = ctx.bind(&k.blit, &[&q, &self.bufs[self.cur], &g.bufs[0]]);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
      let mut pass = enc.begin_compute_pass(&Default::default());
      pass.set_pipeline(&k.blit);
      pass.set_bind_group(0, &bg, &[]);
      pass.dispatch_workgroups(g.ww.div_ceil(8), g.h.div_ceil(8), 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    g.cur = 0;
    *g.census.get_mut().unwrap() = *self.census.lock().unwrap();
    // only the current buffer is copied: the other starts empty
    g.live = self.live;
    g.variant = self.variant;
    Ok(g)
  }

  /// The cells of `rect` (absolute), row-major, 0 outside the grid.
  pub fn read_rect(&self, ctx: &GpuContext, rect: Rect, out: &mut [u8]) {
    let (w, h) = self.cells();
    let inner = Rect::new(self.x0, self.y0, w, h).intersect(&rect);
    if inner.is_empty() {
      return;
    }
    let b = self.b as usize;
    let rows = inner.h as usize;
    let (words, stride, gx0, gw) = self.read_groups(ctx, &inner);
    // a group of 32 cells at a time: its planes' bits as bytes, eight cells per lookup
    let (x_in, x_end) = ((inner.x - self.x0) as usize, (inner.x1() - self.x0) as usize);
    let mut cells = vec![0u8; gw * 32];
    for r in 0..rows {
      let row = &words[r * stride..r * stride + gw * b];
      for (gi, planes) in row.chunks_exact(b).enumerate() {
        if planes.iter().all(|&p| p == 0) {
          cells[gi * 32..gi * 32 + 32].fill(0);
          continue;
        }
        for j in 0..4 {
          let mut v = 0u64;
          for (k, &pk) in planes.iter().enumerate() {
            v |= crate::tile::SPREAD[(pk >> (8 * j)) as usize & 0xFF] << k;
          }
          cells[gi * 32 + 8 * j..gi * 32 + 8 * j + 8].copy_from_slice(&v.to_le_bytes());
        }
      }
      let at = ((inner.y + r as i64 - rect.y) as u64 * rect.w + (inner.x - rect.x) as u64) as usize;
      let from = x_in - gx0 as usize * 32;
      out[at..at + (x_end - x_in)].copy_from_slice(&cells[from..from + (x_end - x_in)]);
    }
  }

  /// The live blocks of 64×64 cells on the lattice of 64 cells that meet `inner`, a rectangle
  /// within the grid (whose first cell lies on a multiple of 32): each block's place on the
  /// lattice, and its words, 64 rows of two groups of `b` planes. One dispatch finds the blocks
  /// and copies them ([`kernels::gather_blocks`]), and what is read back is as large as they are:
  /// a glider that left for the horizon makes the box around the content large, not the content.
  /// `Err` with the number of live blocks where they are more than `most` (nothing is read
  /// then), or more than one binding holds. `bufs` keeps the buffers from call to call.
  pub fn gather_blocks(&self, ctx: &GpuContext, k: &DenseKernels, bufs: &mut Option<Gather>, inner: &Rect, most: usize) -> std::result::Result<(Vec<(i32, i32)>, Vec<u32>), usize> {
    let b = self.b as u64;
    let (bx0, bx1) = (inner.x.div_euclid(64), (inner.x1() - 1).div_euclid(64) + 1);
    let (by0, by1) = (inner.y.div_euclid(64), (inner.y1() - 1).div_euclid(64) + 1);
    let (nbx, nby) = ((bx1 - bx0) as u64, (by1 - by0) as u64);
    let n = nbx * nby;
    let block_words = 128 * b;
    // blocks one binding holds
    let room = (ctx.max_binding() / 4 / block_words).min(u32::MAX as u64 - 1);
    if n > u32::MAX as u64 {
      return Err(n as usize);
    }
    let (cw, ch) = self.cells();
    let (g0, r0) = (((bx0 * 64 - self.x0).div_euclid(32)) as i32, (by0 * 64 - self.y0) as i32);
    let groups = n.div_ceil(64);
    let across = groups.min(ctx.max_groups() as u64) as u32;
    let down = groups.div_ceil(across as u64) as u32;
    // the first so many blocks come back with the count, in one round trip
    const FIRST: u64 = 256;
    let mut cap = bufs.as_ref().map_or(1024, |g| g.cap as u64).max(1024).min(n.max(1)).min(room);
    loop {
      if bufs.as_ref().is_none_or(|g| (g.cap as u64) < cap || g.planes != self.b) {
        *bufs = Some(Gather { cap: cap as u32, planes: self.b, head: ctx.storage("gathered blocks", (1 + cap) * 4), out: ctx.storage("gathered words", cap * block_words * 4) });
      }
      let g = bufs.as_ref().expect("the buffers");
      let cap_now = g.cap as u64;
      ctx.write(&g.head, 0, &[0]);
      let q = ctx.uniform("gather", &[self.ww, self.b, nbx as u32, nby as u32, g.cap, across, g0 as u32, r0 as u32, (cw / 32) as u32, ch as u32, 0, 0]);
      let bg = ctx.bind(&k.gather, &[&q, &self.bufs[self.cur], &g.head, &g.out]);
      let first = FIRST.min(cap_now);
      let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("gathered"), size: (1 + first + first * block_words) * 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
      let mut enc = ctx.device.create_command_encoder(&Default::default());
      {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&k.gather);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(across, down, 1);
      }
      enc.copy_buffer_to_buffer(&g.head, 0, &staging, 0, (1 + first) * 4);
      enc.copy_buffer_to_buffer(&g.out, 0, &staging, (1 + first) * 4, first * block_words * 4);
      ctx.queue.submit(Some(enc.finish()));
      let slice = staging.slice(..);
      if !ctx.map_read(&slice) {
        // a lost device: no blocks (the context knows it is lost, and the caller sees it)
        return Ok((Vec::new(), Vec::new()));
      }
      let Some(both) = ctx.take_mapped(&staging, &slice) else { return Ok((Vec::new(), Vec::new())) };
      let count = both[0] as u64;
      if count > most as u64 || count > room {
        return Err(count as usize);
      }
      if count > cap_now {
        // more live blocks than the buffers held: once more, with room for them
        cap = (count + count / 4).min(n).min(room);
        continue;
      }
      let mut ids = both[1..1 + count.min(first) as usize].to_vec();
      let mut words = both[1 + first as usize..1 + first as usize + (count.min(first) * block_words) as usize].to_vec();
      if count > first {
        ids.extend(ctx.read_u32(&g.head, 1 + first, count - first));
        words.extend(ctx.read_u32(&g.out, first * block_words, (count - first) * block_words));
      }
      let pos = ids.iter().map(|&i| ((bx0 + (i as u64 % nbx) as i64) as i32, (by0 + (i as u64 / nbx) as i64) as i32)).collect();
      return Ok((pos, words));
    }
  }

  /// [`DenseGrid::gather_blocks`] without the wait: the gather and the copy of its first `cap`
  /// blocks into a buffer the host can map are submitted, and the buffer is mapped when the GPU
  /// is done ([`PendingGather::poll`]). What it gathers is the grid as it is now: whatever is
  /// submitted after it (the next epochs) comes after it on the queue.
  pub fn gather_submit(&self, ctx: &GpuContext, k: &DenseKernels, bufs: &mut Option<Gather>, inner: &Rect, cap: u64) -> PendingGather {
    let b = self.b as u64;
    let (bx0, bx1) = (inner.x.div_euclid(64), (inner.x1() - 1).div_euclid(64) + 1);
    let (by0, by1) = (inner.y.div_euclid(64), (inner.y1() - 1).div_euclid(64) + 1);
    let (nbx, nby) = ((bx1 - bx0) as u64, (by1 - by0) as u64);
    let n = nbx * nby;
    let block_words = 128 * b;
    let room = (ctx.max_binding() / 4 / block_words).min(u32::MAX as u64 - 1);
    let cap = cap.max(1).min(n.max(1)).min(room);
    if bufs.as_ref().is_none_or(|g| (g.cap as u64) < cap || g.planes != self.b) {
      *bufs = Some(Gather { cap: cap as u32, planes: self.b, head: ctx.storage("gathered blocks", (1 + cap) * 4), out: ctx.storage("gathered words", cap * block_words * 4) });
    }
    let g = bufs.as_ref().expect("the buffers");
    let (cw, ch) = self.cells();
    let (g0, r0) = (((bx0 * 64 - self.x0).div_euclid(32)) as i32, (by0 * 64 - self.y0) as i32);
    let groups = n.div_ceil(64);
    let across = groups.min(ctx.max_groups() as u64) as u32;
    let down = groups.div_ceil(across as u64) as u32;
    ctx.write(&g.head, 0, &[0]);
    let q = ctx.uniform("gather", &[self.ww, self.b, nbx as u32, nby as u32, g.cap, across, g0 as u32, r0 as u32, (cw / 32) as u32, ch as u32, 0, 0]);
    let bg = ctx.bind(&k.gather, &[&q, &self.bufs[self.cur], &g.head, &g.out]);
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("gathered, mapped later"), size: (1 + cap + cap * block_words) * 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
      let mut pass = enc.begin_compute_pass(&Default::default());
      pass.set_pipeline(&k.gather);
      pass.set_bind_group(0, &bg, &[]);
      pass.dispatch_workgroups(across, down, 1);
    }
    enc.copy_buffer_to_buffer(&g.head, 0, &staging, 0, (1 + cap) * 4);
    enc.copy_buffer_to_buffer(&g.out, 0, &staging, (1 + cap) * 4, cap * block_words * 4);
    ctx.queue.submit(Some(enc.finish()));
    let done = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
    let flag = done.clone();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |r| flag.store(if r.is_ok() { 1 } else { 2 }, std::sync::atomic::Ordering::Release));
    PendingGather { staging, done, cap, block_words, bx0, by0, nbx }
  }

  /// The words of the groups that hold `inner`, a rectangle within the grid, row after row as the
  /// buffer has them (a group of 32 cells is a word per plane): the words, the words from one row
  /// to the next, the first group and the groups of a row.
  pub fn read_groups(&self, ctx: &GpuContext, inner: &Rect) -> (Vec<u32>, usize, u64, usize) {
    let b = self.b as usize;
    let gx0 = (inner.x - self.x0) as u64 / 32;
    let gx1 = ((inner.x1() - 1 - self.x0) as u64) / 32 + 1;
    let gw = (gx1 - gx0) as usize;
    let rows = inner.h as usize;
    let row_words = self.ww as usize * b;
    let first = ((inner.y - self.y0) as u64 + 1) * row_words as u64 + (1 + gx0) * b as u64;
    // the rows whole, in one copy, unless the grid is much wider than the rectangle (a copy per
    // row is a command each: five hundred of them cost more than the megabyte they spare)
    let whole = (rows - 1) * row_words + gw * b;
    let one_copy = whole <= 8 * rows * gw * b || whole <= 1 << 20;
    if one_copy {
      (ctx.read_u32(&self.bufs[self.cur], first, whole as u64), row_words, gx0, gw)
    } else {
      let mut enc = ctx.device.create_command_encoder(&Default::default());
      let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("read rect"), size: (rows * gw * b * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
      for r in 0..rows {
        enc.copy_buffer_to_buffer(&self.bufs[self.cur], (first + (r * row_words) as u64) * 4, &staging, (r * gw * b * 4) as u64, (gw * b * 4) as u64);
      }
      ctx.queue.submit(Some(enc.finish()));
      let slice = staging.slice(..);
      if !ctx.map_read(&slice) {
        // (zeros on a lost device, as `GpuContext::read_u32` reads)
        return (vec![0; rows * gw * b], gw * b, gx0, gw);
      }
      let words = ctx.take_mapped(&staging, &slice).unwrap_or_else(|| vec![0; rows * gw * b]);
      (words, gw * b, gx0, gw)
    }
  }

  /// The whole interior as cells.
  pub fn download(&self, ctx: &GpuContext) -> Grid {
    let (w, h) = self.cells();
    let mut g = Grid::new(w as usize, h as usize);
    self.read_rect(ctx, Rect::new(self.x0, self.y0, w, h), &mut g.cells);
    g
  }

  pub fn uniforms(&self) -> &[wgpu::Buffer; 2] {
    &self.uni
  }
}
