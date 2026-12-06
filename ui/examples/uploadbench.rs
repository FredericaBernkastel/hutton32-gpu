//! What it costs the frame's thread to send a zoomed-out frame to the GPU: a frame of a block a
//! pixel at 2560×1440 is 15 MB of counts, 30 MB with colours. Each way is timed on the thread
//! that calls it, with a submit after each write as the frame's thread does.
//!
//!     cargo run --release --offline --example uploadbench

use std::time::Instant;

fn main() {
  let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
  desc.backends = wgpu::Backends::VULKAN;
  let instance = wgpu::Instance::new(desc);
  let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }))
    .expect("an adapter");
  let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("a device");
  println!("{}", adapter.get_info().name);
  let target =
    device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 64 << 20, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
  for mb in [2usize, 4, 8, 15, 30] {
    let n = mb << 20;
    let data: Vec<u8> = (0..n).map(|i| (i * 7) as u8).collect();
    // queue.write_buffer, as the program does now
    let mut t = Vec::new();
    for _ in 0..40 {
      let s = Instant::now();
      queue.write_buffer(&target, 0, &data);
      queue.submit([]);
      t.push(s.elapsed().as_secs_f64() * 1e3);
      let _ = device.poll(wgpu::PollType::Poll);
    }
    report("write_buffer", mb, &mut t);
    // a staging belt, its chunks used again once the GPU has copied from them
    let mut belt = wgpu::util::StagingBelt::new(device.clone(), 32 << 20);
    let mut t = Vec::new();
    for _ in 0..40 {
      let s = Instant::now();
      let mut enc = device.create_command_encoder(&Default::default());
      {
        let mut view = belt.write_buffer(&mut enc, &target, 0, wgpu::BufferSize::new(n as u64).unwrap());
        view.copy_from_slice(&data);
      }
      belt.finish();
      queue.submit([enc.finish()]);
      belt.recall();
      t.push(s.elapsed().as_secs_f64() * 1e3);
      let _ = device.poll(wgpu::PollType::Poll);
    }
    report("staging belt", mb, &mut t);
    // the same, waiting for the GPU between frames (the belt's chunks free again at once)
    let mut t = Vec::new();
    for _ in 0..40 {
      let s = Instant::now();
      let mut enc = device.create_command_encoder(&Default::default());
      {
        let mut view = belt.write_buffer(&mut enc, &target, 0, wgpu::BufferSize::new(n as u64).unwrap());
        view.copy_from_slice(&data);
      }
      belt.finish();
      queue.submit([enc.finish()]);
      belt.recall();
      t.push(s.elapsed().as_secs_f64() * 1e3);
      let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
    report("belt, GPU idle", mb, &mut t);
    // a plain copy in host memory, for scale
    let mut dst = vec![0u8; n];
    let mut t = Vec::new();
    for _ in 0..40 {
      let s = Instant::now();
      dst.copy_from_slice(&data);
      t.push(s.elapsed().as_secs_f64() * 1e3);
    }
    std::hint::black_box(&dst);
    report("memcpy", mb, &mut t);
  }
}

fn report(what: &str, mb: usize, t: &mut [f64]) {
  t.sort_by(f64::total_cmp);
  let med = t[t.len() / 2];
  println!("{what:>16} {mb:>3} MB  median {med:7.3} ms  p90 {:7.3} ms  {:6.2} GB/s", t[t.len() * 9 / 10], mb as f64 / 1024.0 / (med / 1e3));
}
