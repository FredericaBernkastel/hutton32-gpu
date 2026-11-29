//! `gpu-mem`: the bandwidth of each level a GPU engine's cells pass through, measured with the same API
//! the engines use (wgpu): reads from workgroup memory (on chip, in the SM's L1), reads and copies in
//! global memory over a growing footprint (served by the L1, then the L2, then the memory bus to VRAM),
//! transfers between the host and the GPU, and the host's own memory.
//!
//! Global memory is read as a sweep: a dispatch's workgroups read consecutive blocks, 256 vec4 per
//! workgroup and iteration (coalesced: a warp's 32 lanes read 512 consecutive bytes), and the sweep wraps
//! at the footprint. A byte is therefore read again only after every other byte of the footprint was
//! read, so a footprint is served by the smallest cache that holds all of it. (A first version jumped
//! 16 MiB between a thread's reads and wrapped at the footprint: below 32 MiB every thread read one
//! address again and again. Its numbers for small footprints were an artifact.)
//!
//! Every rate is traffic per second (a copy: bytes read plus bytes written). A GPU run is a submit of
//! chained dispatches lasting 50 ms or more, timed from submit to completion: the median of five runs
//! after a warm-up.
//! The loops do a XOR and an add per 16 bytes read: where memory is fast the rate is a lower bound.

use crate::{gpu::Gpu, opt, opt_or};
use std::time::Instant;

const WGSL: &str = r#"
struct P { n: u32, reps: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

// workgroup w, lane l, iteration r reads vec4 number w * 256 * reps + r * 256 + l, modulo n (a power of two)
@compute @workgroup_size(256) fn global_read(@builtin(global_invocation_id) g: vec3<u32>) {
  var acc = vec4<u32>(0u);
  let m = p.n - 1u;
  var i = (g.x >> 8u) * (256u * p.reps) + (g.x & 255u);
  for (var r = 0u; r < p.reps; r = r + 1u) {
    acc = (acc ^ src[i & m]) + vec4<u32>(1u);
    i = i + 256u;
  }
  if (acc.x == 0x9e3779b9u && acc.y == 0x7f4a7c15u) { out[g.x & 1023u] = acc.z; }
}

var<workgroup> sh: array<vec4<u32>, 1024>;

// 16 KiB of workgroup memory, filled once, then `reps` vec4 reads per lane: lane l reads entry
// l + 257 r modulo 1024, every entry in turn (257 is odd), the lanes of a warp side by side
@compute @workgroup_size(256) fn shared_read(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  for (var k = 0u; k < 4u; k = k + 1u) { sh[l + 256u * k] = vec4<u32>(l, k, g.x, 7u); }
  workgroupBarrier();
  var acc = vec4<u32>(0u);
  var i = l;
  for (var r = 0u; r < p.reps; r = r + 1u) {
    acc = (acc ^ sh[i]) + vec4<u32>(1u);
    i = (i + 257u) & 1023u;
  }
  if (acc.x == 0x9e3779b9u && acc.y == 0x7f4a7c15u) { out[g.x & 1023u] = acc.z; }
}
"#;

/// A copy, as a kernel that reads one buffer and writes another moves cells: the same sweep.
const COPY_WGSL: &str = r#"
struct P { n: u32, reps: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<u32>>;
@compute @workgroup_size(256) fn global_copy(@builtin(global_invocation_id) g: vec3<u32>) {
  let m = p.n - 1u;
  var i = (g.x >> 8u) * (256u * p.reps) + (g.x & 255u);
  for (var r = 0u; r < p.reps; r = r + 1u) {
    dst[i & m] = src[i & m];
    i = i + 256u;
  }
}
"#;

fn uniform(gpu: &Gpu, words: &[u32]) -> wgpu::Buffer {
  let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("params"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
  gpu.queue.write_buffer(&buf, 0, bytemuck::cast_slice(words));
  buf
}

fn median(mut v: Vec<f64>) -> f64 {
  v.sort_by(|a, b| a.partial_cmp(b).unwrap());
  v[v.len() / 2]
}

fn mib(bytes: u64) -> String {
  if bytes >= 1 << 20 { format!("{} MiB", bytes >> 20) } else { format!("{} KiB", bytes >> 10) }
}

/// Seconds per dispatch of `groups` workgroups: dispatches chained in one submit, as many as make a run
/// last 50 ms or more (at least 4, at most 1024), the median of five runs after a warm-up.
fn run_gpu(gpu: &Gpu, pl: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, groups: u32) -> f64 {
  let once = |disp: u32| {
    gpu.timed(|| {
      let mut enc = gpu.device.create_command_encoder(&Default::default());
      {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pl);
        pass.set_bind_group(0, bg, &[]);
        for _ in 0..disp {
          pass.dispatch_workgroups(groups, 1, 1);
        }
      }
      gpu.queue.submit(Some(enc.finish()));
    })
  };
  once(4);
  let t = once(4) / 4.0;
  let disp = ((0.05 / t).ceil() as u32).clamp(4, 1024);
  median((0..5).map(|_| once(disp)).collect()) / disp as f64
}

pub fn run(args: &[String]) {
  let gpu = Gpu::new(opt(args, "--backend").as_deref());
  println!("GPU: {}", gpu.describe());
  let global = gpu.pipeline("global_read", WGSL, "global_read");
  let shared = gpu.pipeline("shared_read", WGSL, "shared_read");
  let copy = gpu.pipeline("global_copy", COPY_WGSL, "global_copy");
  let out = gpu.storage("out", 4096);
  let max_log2: u32 = opt_or(args, "--max-log2", 30); // the largest footprint, 2^30 bytes
  let big = gpu.storage("src", 1u64 << max_log2);
  let dst = gpu.storage("dst", 1u64 << (max_log2 - 1));
  // fill the source with something other than zeros (a cleared buffer may be served specially)
  {
    let chunk: Vec<u32> = (0..(1u32 << 22)).map(|i| i.wrapping_mul(2654435761)).collect();
    let bytes: &[u8] = bytemuck::cast_slice(&chunk);
    let mut at = 0u64;
    while at < (1u64 << max_log2) {
      let n = (bytes.len() as u64).min((1u64 << max_log2) - at);
      gpu.queue.write_buffer(&big, at, &bytes[..n as usize]);
      at += n;
    }
    gpu.queue.submit(None);
    gpu.wait();
  }
  let groups = 4096u32; // 2^20 lanes

  // workgroup memory: every lane reads all 1024 entries of its workgroup's 16 KiB, four times
  {
    let reps = 4096u32;
    let u = uniform(&gpu, &[1, reps, 0, 0]);
    // the kernel reads no source buffer: its layout holds the parameters (0) and the output (2) only
    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: None,
      layout: &shared.get_bind_group_layout(0),
      entries: &[wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: out.as_entire_binding() }],
    });
    let s = run_gpu(&gpu, &shared, &bg, groups);
    let bytes = groups as f64 * 256.0 * reps as f64 * 16.0;
    println!("workgroup memory read: {groups} workgroups of 256 lanes, 16 KiB each, every entry in turn: {:.1} GB/s", bytes / s / 1e9);
  }

  // global memory: 2^20 lanes, 64 reads of 16 B each (1 GiB a dispatch), a sweep that wraps at the footprint
  let reps = 64u32;
  let traffic = groups as f64 * 256.0 * reps as f64 * 16.0;
  println!("global memory read, a sweep of {} per dispatch that wraps at the footprint:", mib(groups as u64 * 256 * reps as u64 * 16));
  for log2 in 14..=max_log2 {
    let n = ((1u64 << log2) / 16) as u32;
    let u = uniform(&gpu, &[n, reps, 0, 0]);
    let bg = gpu.bind(&global, &[&u, &big, &out]);
    let s = run_gpu(&gpu, &global, &bg, groups);
    println!("  footprint {:>9}: {:>8.1} GB/s", mib(1u64 << log2), traffic / s / 1e9);
  }
  println!("global memory copy, the same sweep (bytes read + bytes written), by footprint of each buffer:");
  for log2 in 14..max_log2 {
    let n = ((1u64 << log2) / 16) as u32;
    let u = uniform(&gpu, &[n, reps, 0, 0]);
    let bg = gpu.bind(&copy, &[&u, &big, &dst]);
    let s = run_gpu(&gpu, &copy, &bg, groups);
    println!("  footprint {:>9} each: {:>8.1} GB/s", mib(1u64 << log2), 2.0 * traffic / s / 1e9);
  }

  // between the host and the GPU, as the engines upload cells and read flags back: by size
  let top = 256u64 << 20;
  let data: Vec<u8> = (0..top as usize).map(|i| (i as u32).wrapping_mul(2654435761) as u8).collect();
  for size in [64u64 << 10, 1 << 20, 16 << 20, 256 << 20] {
    let up = || gpu.timed(|| {
      gpu.queue.write_buffer(&big, 0, &data[..size as usize]);
      gpu.queue.submit(None);
    });
    up();
    let v: Vec<f64> = (0..9).map(|_| up()).collect();
    let (s, lo) = (median(v.clone()), v.iter().cloned().fold(f64::MAX, f64::min));
    println!("host to GPU (queue.write_buffer), {:>9}: {:>9.1} us, {:.2} GB/s (fastest of 9: {:.1} us)", mib(size), s * 1e6, size as f64 / s / 1e9, lo * 1e6);
  }
  for size in [64u64 << 10, 1 << 20, 16 << 20, 256 << 20] {
    let down = || {
      let t = Instant::now();
      let v = gpu.read(&big, 0, size);
      let s = t.elapsed().as_secs_f64();
      assert_eq!(&v[..4096.min(size as usize)], &data[..4096.min(size as usize)], "the bytes read back are the bytes written");
      s
    };
    down();
    let v: Vec<f64> = (0..9).map(|_| down()).collect();
    let (s, lo) = (median(v.clone()), v.iter().cloned().fold(f64::MAX, f64::min));
    println!("GPU to host (copy to a mappable buffer, map, read), {:>9}: {:>9.1} us, {:.2} GB/s (fastest of 9: {:.1} us)", mib(size), s * 1e6, size as f64 / s / 1e9, lo * 1e6);
  }

  // the host's memory: 1 GiB read by one thread and by every core, and copied by one thread
  let words = (1usize << 30) / 8;
  let a: Vec<u64> = (0..words as u64).map(|i| i.wrapping_mul(0x9E3779B97F4A7C15)).collect();
  let mut b = vec![0u64; words];
  let read1 = || {
    let t = Instant::now();
    let x = a.iter().fold(0u64, |s, &v| s ^ v);
    std::hint::black_box(x);
    t.elapsed().as_secs_f64()
  };
  read1();
  let s = median((0..3).map(|_| read1()).collect());
  println!("host memory read, 1 thread (1024 MiB): {:.1} GB/s", (words * 8) as f64 / s / 1e9);
  let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
  let readn = || {
    let t = Instant::now();
    std::thread::scope(|sc| {
      for part in a.chunks(words.div_ceil(threads)) {
        sc.spawn(move || std::hint::black_box(part.iter().fold(0u64, |s, &v| s ^ v)));
      }
    });
    t.elapsed().as_secs_f64()
  };
  readn();
  let s = median((0..3).map(|_| readn()).collect());
  println!("host memory read, {threads} threads (1024 MiB): {:.1} GB/s", (words * 8) as f64 / s / 1e9);
  let mut host_copy = || {
    let t = Instant::now();
    b.copy_from_slice(&a);
    std::hint::black_box(&b);
    t.elapsed().as_secs_f64()
  };
  host_copy();
  let s = median((0..3).map(|_| host_copy()).collect());
  println!("host memory copy, 1 thread (1024 MiB copied): {:.1} GB/s", (words * 8) as f64 / s / 1e9);
}
