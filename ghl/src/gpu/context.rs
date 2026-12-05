//! The device, its queue and limits, and the helpers every engine uses: buffers, read-backs,
//! pipelines with or without naga's runtime checks, timing that keeps uploads out of the clock.
//! A UI can hand in its own `Device` and `Queue` ([`GpuContext::from_device`]) so that it draws from
//! the engine's buffers in place.

use std::{
  path::PathBuf,
  sync::{
    atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering},
    Arc,
  },
  time::Instant,
};

use crate::{Error, Result};

/// A device and its queue, cheap to clone.
#[derive(Clone)]
pub struct GpuContext {
  pub device: wgpu::Device,
  pub queue: wgpu::Queue,
  pub info: wgpu::AdapterInfo,
  pub limits: wgpu::Limits,
  /// compile kernels that passed their cell-exact tests without naga's index clamping and loop
  /// bounding (18 % on the Life shared-tile kernel)
  pub trusted: bool,
  scope: Arc<()>,
  /// the kernels compiled in earlier runs, where the backend keeps them
  kernels: Option<Arc<Kernels>>,
  /// the device is lost, as far as the library knows ([`GpuContext::is_lost`])
  lost: Arc<AtomicBool>,
}

/// The message of every error a lost device comes to.
pub(crate) const LOST: &str = "the GPU device was lost";

/// Whether the device is lost: a buffer of four words is mapped (a round trip), which fails on a
/// lost device whatever else wgpu says of it. Sets `lost` where it is.
fn probe(device: &wgpu::Device, lost: &AtomicBool) -> bool {
  if lost.load(Ordering::SeqCst) {
    return true;
  }
  let b = device.create_buffer(&wgpu::BufferDescriptor { label: Some("probe"), size: 16, usage: wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
  let done = Arc::new(AtomicU8::new(0));
  let flag = done.clone();
  b.slice(..).map_async(wgpu::MapMode::Read, move |r| flag.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release));
  if mapped(device, &done) {
    b.unmap();
    return false;
  }
  lost.store(true, Ordering::SeqCst);
  true
}

/// Wait for a mapping whose callback sets `done` (1 mapped, 2 failed): whether it was mapped.
/// The callback is not always run by the poll that saw the GPU finish: another thread polling the
/// same device may be running it, so the flag is waited for, not taken as it is when the poll
/// returns. A lost device fails its mappings; one that never answers (a minute) counts as lost.
fn mapped(device: &wgpu::Device, done: &AtomicU8) -> bool {
  let _ = device.poll(wgpu::PollType::wait_indefinitely());
  let t = Instant::now();
  loop {
    match done.load(Ordering::Acquire) {
      1 => return true,
      2 => return false,
      _ if t.elapsed().as_secs() >= 60 => return false,
      _ => {
        let _ = device.poll(wgpu::PollType::Poll);
        std::thread::yield_now();
      }
    }
  }
}

/// A stretch of GPU work whose wgpu errors are its own: they come back from
/// [`Watch::end`] instead of going to wgpu's handler of uncaptured errors, which panics unless a
/// front end set another. On a lost device wgpu keeps silent about the loss itself, but the
/// buffers made after it are invalid, and every use of one is a validation error: the stretch then
/// ends with the loss. wgpu's error scopes belong to the thread that opens them, so a stretch is
/// watched on the thread that does the work. Dropped without [`Watch::end`], its errors are let go.
pub(crate) struct Watch {
  device: wgpu::Device,
  lost: Arc<AtomicBool>,
  scopes: Vec<wgpu::ErrorScopeGuard>,
}

impl Drop for Watch {
  fn drop(&mut self) {
    // a stretch given up (an early return): its scopes are let go of, last pushed first
    while let Some(s) = self.scopes.pop() {
      drop(s);
    }
  }
}

impl Watch {
  /// The stretch's outcome: the loss of the device where it happened (the latch is set, or an
  /// error came and a probe finds the device lost), else wgpu's first error in it.
  pub(crate) fn end(mut self) -> Result<()> {
    // (wgpu pops scopes last pushed first)
    let mut errors = Vec::new();
    while let Some(s) = self.scopes.pop() {
      errors.extend(pollster::block_on(s.pop()));
    }
    // the first error of the stretch: the scopes' are of different kinds, so any one of them
    errors.reverse();
    if self.lost.load(Ordering::SeqCst) || (!errors.is_empty() && probe(&self.device, &self.lost)) {
      return Err(Error::Gpu(LOST.into()));
    }
    match errors.into_iter().next() {
      Some(e) => Err(Error::Gpu(format!("wgpu: {}", e.to_string().lines().filter(|l| !l.trim().is_empty()).collect::<Vec<_>>().join(" / ")))),
      None => Ok(()),
    }
  }
}

/// Compiled kernels kept from run to run: the driver's pipeline cache as wgpu hands it out
/// (Vulkan), in a file per adapter. A rule's kernels are compiled by the driver once (a network of
/// a few thousand gates has taken it over a minute) and loaded from here ever after, whatever the
/// driver's own cache keeps.
struct Kernels {
  cache: wgpu::PipelineCache,
  path: PathBuf,
  /// pipelines were made since the file was written
  dirty: AtomicBool,
  /// bytes read from the file when the context was made
  loaded: u64,
  /// nanoseconds spent making pipelines, and how many were made
  nanos: AtomicU64,
  made: AtomicU64,
}

/// What a context knows of its kernel cache ([`GpuContext::kernel_cache`]).
#[derive(Clone, Debug, PartialEq)]
pub struct KernelCache {
  pub path: PathBuf,
  /// bytes loaded from the file when the context was made (0: there was none, or it was another
  /// driver's)
  pub loaded: u64,
  /// pipelines made on this context and the time they took, shader translation included
  pub pipelines: u64,
  pub seconds: f64,
}

/// Where the kernels are kept: `GHL_KERNEL_CACHE` (a directory; `off` or empty: nowhere), else the
/// user's cache directory.
fn kernel_dir() -> Option<PathBuf> {
  if let Ok(v) = std::env::var("GHL_KERNEL_CACHE") {
    return (!v.is_empty() && v != "off").then(|| PathBuf::from(v));
  }
  let base = if cfg!(windows) {
    std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
  } else if cfg!(target_os = "macos") {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches"))
  } else {
    std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
  };
  base.map(|b| b.join("ghl").join("kernels"))
}

impl Kernels {
  /// The cache of this adapter, with what its file holds; `None` where the device has no pipeline
  /// caches or there is no place for the file.
  fn open(device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Option<Arc<Kernels>> {
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
      return None;
    }
    let path = kernel_dir()?.join(format!("{}.bin", wgpu::util::pipeline_cache_key(info)?));
    let data = std::fs::read(&path).ok();
    // SAFETY: the data, if any, was written by `save` from `PipelineCache::get_data` of this
    // adapter's key; wgpu checks its header against the adapter and driver and starts empty
    // (`fallback`) when it is another's or damaged
    let cache = unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("ghl kernels"), data: data.as_deref(), fallback: true }) };
    Some(Arc::new(Kernels { cache, path, dirty: AtomicBool::new(false), loaded: data.map_or(0, |d| d.len() as u64), nanos: AtomicU64::new(0), made: AtomicU64::new(0) }))
  }

  /// Write the cache to its file if pipelines were made since: to a file beside it first, then
  /// renamed, so that a run that ends here leaves the old file or the new one.
  fn save(&self) -> Result<u64> {
    if !self.dirty.swap(false, Ordering::SeqCst) {
      return Ok(0);
    }
    let Some(data) = self.cache.get_data() else { return Ok(0) };
    if let Some(dir) = self.path.parent() {
      std::fs::create_dir_all(dir)?;
    }
    let tmp = self.path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, &data)?;
    std::fs::rename(&tmp, &self.path).inspect_err(|_| {
      let _ = std::fs::remove_file(&tmp);
    })?;
    Ok(data.len() as u64)
  }
}

impl Drop for Kernels {
  fn drop(&mut self) {
    let _ = self.save();
  }
}

impl std::fmt::Debug for GpuContext {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "GpuContext({})", self.describe())
  }
}

impl GpuContext {
  /// The high-performance adapter of the primary backends, with all of its limits. wgpu's
  /// `WGPU_BACKEND` variable (`vulkan`, `dx12`, `metal`, comma-separated) restricts the backends
  /// tried: a backend whose driver or layers fail at instance creation takes the process with it, so
  /// this is how a user avoids it.
  pub fn new() -> Result<GpuContext> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
    // wgpu checks the counts of an indirect dispatch with a dispatch of its own before each; the
    // only indirect dispatches here take theirs from the scan kernel, which bounds them
    desc.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }))
      .map_err(|e| Error::Gpu(format!("no GPU adapter: {e}")))?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
      return Err(Error::Gpu(format!("only a software adapter: {}", info.name)));
    }
    let limits = adapter.limits();
    // the pipeline cache, where the backend has one: compiled kernels are kept from run to run
    let required_features = adapter.features() & wgpu::Features::PIPELINE_CACHE;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("ghl"), required_features, required_limits: limits.clone(), ..Default::default() }))
      .map_err(|e| Error::Gpu(format!("request_device failed: {e}")))?;
    // a lost device (a driver reset, or a submission past the operating system's timeout) is said
    // once, and the library's engines stop using it (the next read-back would fail anyway)
    let lost = Arc::new(AtomicBool::new(false));
    let latch = lost.clone();
    device.set_device_lost_callback(move |reason, msg| {
      latch.store(true, Ordering::SeqCst);
      eprintln!("ghl: the GPU device was lost ({reason:?}): {msg}");
    });
    let kernels = Kernels::open(&device, &info);
    Ok(GpuContext { device, queue, info, limits, trusted: true, scope: Arc::new(()), kernels, lost })
  }

  /// A context on a device the caller owns (shared with a UI). Kernels are kept from run to run
  /// if the device was made with `wgpu::Features::PIPELINE_CACHE` (where the adapter has it).
  ///
  /// The device's lost callback is the caller's: one that calls [`GpuContext::set_lost`] from it
  /// has the library stop using the device at once; else the library finds out at its next
  /// read-back.
  pub fn from_device(device: wgpu::Device, queue: wgpu::Queue, info: wgpu::AdapterInfo) -> GpuContext {
    let limits = device.limits();
    let kernels = Kernels::open(&device, &info);
    GpuContext { device, queue, info, limits, trusted: true, scope: Arc::new(()), kernels, lost: Arc::new(AtomicBool::new(false)) }
  }

  /// Whether the device is lost, as far as the library knows: a read-back failed, the device's
  /// lost callback came (the library's own devices), or [`GpuContext::set_lost`] was called. A
  /// universe whose GPU is lost goes on on the host ([`crate::Universe::gpu_error`] says how).
  pub fn is_lost(&self) -> bool {
    self.lost.load(Ordering::SeqCst)
  }

  /// Tell the library that the device is lost: for a front end that made the device and set its
  /// lost callback ([`GpuContext::from_device`]). Every context of the device sees it.
  pub fn set_lost(&self) {
    self.lost.store(true, Ordering::SeqCst);
  }

  /// Whether the device is lost, found out where the library does not know it yet: a buffer of
  /// four words is mapped, a round trip to the GPU.
  pub fn probe_lost(&self) -> bool {
    probe(&self.device, &self.lost)
  }

  /// `Err` once the device is lost.
  pub(crate) fn check(&self) -> Result<()> {
    if self.is_lost() {
      Err(Error::Gpu(LOST.into()))
    } else {
      Ok(())
    }
  }

  /// Watch the GPU work that follows on this thread ([`Watch`]).
  pub(crate) fn watch(&self) -> Watch {
    let scopes = [wgpu::ErrorFilter::Validation, wgpu::ErrorFilter::OutOfMemory, wgpu::ErrorFilter::Internal].into_iter().map(|f| self.device.push_error_scope(f)).collect();
    Watch { device: self.device.clone(), lost: self.lost.clone(), scopes }
  }

  /// `f`, watched: its result, or the loss of the device or wgpu's error that came meanwhile.
  /// Nothing is asked of a device known to be lost.
  pub(crate) fn watched<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
    self.check()?;
    let w = self.watch();
    let out = f();
    w.end().and(out)
  }

  /// A query's answer, watched: `default` where the device is lost or wgpu raised an error (a
  /// universe asks again once it went on on the host).
  pub(crate) fn quietly<T>(&self, default: T, f: impl FnOnce() -> T) -> T {
    if self.is_lost() {
      return default;
    }
    let w = self.watch();
    let out = f();
    match w.end() {
      Ok(()) => out,
      Err(_) => default,
    }
  }

  /// Map `slice` for reading and wait for it: `false` where the mapping failed, which it does
  /// on a lost device (the context then knows it is). Nothing is mapped on a device known to be
  /// lost.
  pub(crate) fn map_read(&self, slice: &wgpu::BufferSlice<'_>) -> bool {
    if self.is_lost() {
      return false;
    }
    let done = Arc::new(AtomicU8::new(0));
    let flag = done.clone();
    slice.map_async(wgpu::MapMode::Read, move |r| flag.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release));
    if mapped(&self.device, &done) {
      return true;
    }
    self.set_lost();
    false
  }

  /// The file of compiled kernels and what this context made of it; `None` where the backend
  /// keeps no pipeline cache (the driver's own cache is all there is then) or `GHL_KERNEL_CACHE`
  /// is `off`.
  pub fn kernel_cache(&self) -> Option<KernelCache> {
    self.kernels.as_ref().map(|k| KernelCache { path: k.path.clone(), loaded: k.loaded, pipelines: k.made.load(Ordering::Relaxed), seconds: k.nanos.load(Ordering::Relaxed) as f64 * 1e-9 })
  }

  /// Write the kernels compiled since the last call to their file; the bytes written (0: nothing
  /// was compiled since). Called when a rule's kernels are ready and when the last context of a
  /// device goes; a front end may call it at any other time.
  pub fn save_kernels(&self) -> Result<u64> {
    self.kernels.as_ref().map_or(Ok(0), |k| k.save())
  }

  pub fn describe(&self) -> String {
    format!("{} [{:?}] max_buffer={} MiB max_storage_binding={} MiB", self.info.name, self.info.backend, self.limits.max_buffer_size >> 20, self.limits.max_storage_buffer_binding_size >> 20)
  }

  /// The largest storage binding, in bytes (below 2 GiB on both backends).
  pub fn max_binding(&self) -> u64 {
    (self.limits.max_storage_buffer_binding_size as u64).min(self.limits.max_buffer_size).min((2u64 << 30) - 4)
  }

  /// The most workgroups one dispatch takes in a dimension: the device's limit, held to WebGPU's
  /// default of 65,535 (a row of that many 64-wide workgroups leaves a folded index within 32
  /// bits). Every dispatch of the library keeps to it; a device a front end hands in may take fewer.
  pub fn max_groups(&self) -> u32 {
    self.limits.max_compute_workgroups_per_dimension.clamp(1, 65_535)
  }

  /// The dispatch for `n` invocations of a kernel of 64-wide workgroups: up to
  /// [`GpuContext::max_groups`] across, then down. Such a kernel reads its index as
  /// `gid.x + gid.y * FOLD_AT`, which [`GpuContext::module`] writes for this device.
  pub fn grid64(&self, n: u64) -> (u32, u32) {
    let max = self.max_groups() as u64;
    let groups = n.div_ceil(64).max(1);
    if groups <= max {
      (groups as u32, 1)
    } else {
      let down = groups.div_ceil(max);
      assert!(down <= max, "{n} invocations are more than one dispatch of {max} x {max} workgroups holds");
      (max as u32, down as u32)
    }
  }

  /// Block until everything submitted so far has finished.
  pub fn wait(&self) {
    let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
  }

  pub fn storage(&self, label: &str, size: u64) -> wgpu::Buffer {
    self.device.create_buffer(&wgpu::BufferDescriptor {
      label: Some(label),
      size: size.max(16).next_multiple_of(4),
      usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    })
  }

  pub fn uniform(&self, label: &str, words: &[u32]) -> wgpu::Buffer {
    let b = self.device.create_buffer(&wgpu::BufferDescriptor {
      label: Some(label),
      size: (words.len() as u64 * 4).max(16).next_multiple_of(16),
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    self.queue.write_buffer(&b, 0, bytemuck::cast_slice(words));
    b
  }

  /// A storage buffer with `data`, uploaded in chunks.
  pub fn storage_init(&self, label: &str, data: &[u32]) -> wgpu::Buffer {
    let buf = self.storage(label, data.len() as u64 * 4);
    self.write(&buf, 0, data);
    buf
  }

  /// Write words at a word offset, in chunks of 64 MiB.
  pub fn write(&self, buf: &wgpu::Buffer, offset_words: u64, data: &[u32]) {
    const CHUNK: usize = 16 << 20;
    let mut off = 0usize;
    while off < data.len() {
      let end = (off + CHUNK).min(data.len());
      self.queue.write_buffer(buf, (offset_words + off as u64) * 4, bytemuck::cast_slice(&data[off..end]));
      off = end;
      if data.len() > CHUNK {
        self.queue.submit(None);
      }
    }
  }

  /// Read `words` words at a word offset (blocks). On a lost device the words are zeros and the
  /// context knows it is lost ([`GpuContext::is_lost`]): whoever reads checks that before the
  /// words count.
  pub fn read_u32(&self, buf: &wgpu::Buffer, offset_words: u64, words: u64) -> Vec<u32> {
    if words == 0 {
      return Vec::new();
    }
    // an ID past a table reaches here: say so, rather than as a validation error of the copy
    assert!((offset_words + words) * 4 <= buf.size(), "read of words {offset_words}..{} past a buffer of {} words", offset_words + words, buf.size() / 4);
    if self.is_lost() {
      return vec![0; words as usize];
    }
    let size = words * 4;
    let staging = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("staging"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = self.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buf, offset_words * 4, &staging, 0, size);
    self.queue.submit(Some(enc.finish()));
    let slice = staging.slice(..);
    if !self.map_read(&slice) {
      return vec![0; words as usize];
    }
    self.take_mapped(&staging, &slice).unwrap_or_else(|| vec![0; words as usize])
  }

  /// The words of `slice`, mapped by [`GpuContext::map_read`], and `buf` unmapped: `None` where
  /// the buffer went with its device meanwhile (`wgpu::Device::destroy` takes every buffer along;
  /// the context then knows the device is lost).
  pub(crate) fn take_mapped(&self, buf: &wgpu::Buffer, slice: &wgpu::BufferSlice<'_>) -> Option<Vec<u32>> {
    let words = match slice.get_mapped_range() {
      Ok(data) => bytemuck::pod_collect_to_vec(&data),
      Err(_) => {
        self.set_lost();
        return None;
      }
    };
    buf.unmap();
    Some(words)
  }

  /// A shader module. `trusted` drops naga's runtime checks, where this context allows it
  /// ([`GpuContext::trusted`]): only for the library's own kernels, whose every index is bounded
  /// by the capacities they are generated for and checked against the CPU by the cell-exact tests.
  /// The one place of the library that hands the driver a module without those checks.
  ///
  /// `FOLD_AT` in the source becomes the invocations of one row of a dispatch that
  /// [`GpuContext::grid64`] folds: the device's widest dispatch of 64-wide workgroups.
  pub(crate) fn module(&self, label: &str, wgsl: &str, trusted: bool) -> wgpu::ShaderModule {
    let wgsl = wgsl.replace("FOLD_AT", &format!("{}u * 64u", self.max_groups()));
    let desc = wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) };
    if trusted && self.trusted {
      // SAFETY: the callers' kernels keep every index in bounds, as this function's contract says
      unsafe { self.device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
    } else {
      self.device.create_shader_module(desc)
    }
  }

  /// A compute pipeline; `trusted` drops naga's runtime checks (only for kernels whose indices are
  /// checked against the CPU).
  pub fn pipeline(&self, label: &str, wgsl: &str, entry: &str, trusted: bool) -> Result<wgpu::ComputePipeline> {
    self.pipeline_in(label, wgsl, entry, trusted, None)
  }

  /// [`GpuContext::pipeline`] on a given layout (`None`: the layout the entry point implies).
  pub fn pipeline_in(&self, label: &str, wgsl: &str, entry: &str, trusted: bool, layout: Option<&wgpu::PipelineLayout>) -> Result<wgpu::ComputePipeline> {
    // a shader compiler's or driver's failure is an error of this call, not a panic of the process
    let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
    let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = self.module(label, wgsl, trusted);
    let t = Instant::now();
    let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout, module: &module, entry_point: Some(entry), compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: !(trusted && self.trusted) || std::env::var("GHL_ZERO_INIT").is_ok(), ..Default::default() }, cache: self.kernels.as_ref().map(|k| &k.cache) });
    let errors = [pollster::block_on(scope.pop()), pollster::block_on(internal.pop()), pollster::block_on(oom.pop())];
    if let Some(e) = errors.into_iter().flatten().next() {
      return Err(Error::Gpu(format!("kernel {label}: {e:?}")));
    }
    if let Some(k) = self.kernels.as_ref() {
      k.dirty.store(true, Ordering::SeqCst);
      k.nanos.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
      k.made.fetch_add(1, Ordering::Relaxed);
    }
    if std::env::var("GHL_GPU_TRACE").is_ok() {
      eprintln!("gpu: kernel {label}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(p)
  }

  pub fn bind(&self, pipeline: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
    self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &entries })
  }

  /// A bind group of the given bindings only (a pipeline's derived layout holds the bindings its
  /// entry point uses).
  pub fn bind_at(&self, pipeline: &wgpu::ComputePipeline, buffers: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers.iter().map(|(i, b)| wgpu::BindGroupEntry { binding: *i, resource: b.as_entire_binding() }).collect();
    self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &entries })
  }

  /// Run `f` (record and submit), wait, return seconds. Writes queued before are submitted before
  /// the clock starts: an upload is not GPU work.
  pub fn timed(&self, f: impl FnOnce()) -> f64 {
    self.queue.submit(None);
    self.wait();
    let t = Instant::now();
    f();
    self.wait();
    t.elapsed().as_secs_f64()
  }

  /// Whether two contexts are the same device.
  pub fn same(&self, o: &GpuContext) -> bool {
    Arc::ptr_eq(&self.scope, &o.scope)
  }
}
