//! What a lost graphics device costs a run (ui/spec.html, work `eng-device-lost`): the device a
//! universe or a session runs on is lost while the GPU holds the state, and this says what the
//! library still has, whether it carries on by itself, and how long the way back takes.
//!
//!     cargo run --release -p spike-lost -- universe [--how destroy|remove] [--regime plain|memo] [--handler log|panic]
//!     cargo run --release -p spike-lost -- session [--how destroy|remove]
//!
//! `--how destroy`: wgpu's `Device::destroy`, on any backend. `--how remove`: Direct3D 12's
//! `ID3D12Device5::RemoveDevice`, which puts the device in the removed state a driver reset (a
//! TDR) leaves it in (`WGPU_BACKEND=dx12`). `--handler`: what the program does with wgpu's
//! uncaptured errors; wgpu's own handler panics, a program would rather log them.
//!
//! The universe is the counter (Hutton32b), on a device this program made and shares with it, the
//! GPU made to hold the state (its dense grid or its memo). Results are checked against the host
//! recursion at the same generation. The device's lost callback tells the library
//! (`GpuContext::set_lost`), as a program that owns its device does. Appends to
//! `research/logs/<date>/spike/lost.txt`.

use std::{
  fmt::Write as _,
  io::Write as _,
  panic::{catch_unwind, AssertUnwindSafe},
  sync::{mpsc, Arc},
  time::{Duration, Instant},
};

use ghl::{
  live::{Session, SessionConfig, Speed, View},
  Config, Engines, Fingerprint, GpuContext, GpuCore, Pattern, Regime, Rule, Universe,
};
use spike_common::{date, root};

static UNCAPTURED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

struct Shared {
  device: wgpu::Device,
  queue: wgpu::Queue,
  info: wgpu::AdapterInfo,
}

fn shared(log: bool) -> Shared {
  let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
  desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
  desc.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
  let instance = wgpu::Instance::new(desc);
  let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("an adapter");
  let info = adapter.get_info();
  let features = adapter.features() & wgpu::Features::PIPELINE_CACHE;
  let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("shared"), required_features: features, required_limits: adapter.limits(), ..Default::default() })).expect("a device");
  if log {
    // the first said, the rest counted
    device.on_uncaptured_error(Arc::new(|e| {
      if UNCAPTURED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        eprintln!("  wgpu, uncaptured (the first; the rest are counted): {}", e.to_string().lines().take(4).collect::<Vec<_>>().join(" / "));
      }
    }));
  }
  Shared { device, queue, info }
}

fn lose(s: &Shared, how: &str) -> String {
  match how {
    "destroy" => {
      s.device.destroy();
      "wgpu's Device::destroy".into()
    }
    "remove" => unsafe {
      use windows::core::Interface;
      let hal = s.device.as_hal::<wgpu::hal::api::Dx12>().expect("--how remove needs WGPU_BACKEND=dx12");
      let d5: windows::Win32::Graphics::Direct3D12::ID3D12Device5 = hal.raw_device().cast().expect("an ID3D12Device5");
      d5.RemoveDevice();
      let reason = hal.raw_device().GetDeviceRemovedReason();
      format!("ID3D12Device5::RemoveDevice (the device's removed reason now: {reason:?})")
    },
    other => panic!("--how {other}?"),
  }
}

fn counter() -> (Rule, Pattern) {
  let path = root().join("research/patterns/presets/hutton32b_8bit_counter.rle");
  let loaded = Pattern::load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
  (Rule::named(if loaded.rule.is_empty() { "Hutton32b" } else { &loaded.rule }).unwrap(), loaded.pattern)
}

fn reference(rule: &Rule, pattern: &Pattern, g: u64) -> Fingerprint {
  let mut h = Universe::new(rule.clone(), Config::cpu()).unwrap();
  h.load(pattern, (0, 0)).unwrap();
  h.step(g);
  h.fingerprint()
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
  p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "?".into()).lines().take(3).collect::<Vec<_>>().join(" / ")
}

fn ms(t: Instant) -> f64 {
  t.elapsed().as_secs_f64() * 1e3
}

fn log(text: &str) {
  let dir = root().join("research/logs").join(date()).join("spike");
  std::fs::create_dir_all(&dir).unwrap();
  let p = dir.join("lost.txt");
  std::fs::OpenOptions::new().create(true).append(true).open(&p).unwrap().write_all(text.as_bytes()).unwrap();
  println!("logs: {}", p.display());
}

fn say(out: &mut String, line: String) {
  println!("{line}");
  out.push_str(&line);
  out.push('\n');
}

fn universe_mode(how: &str, regime: Regime, handler_logs: bool) {
  let mut out = String::new();
  let (rule, pattern) = counter();
  let s = shared(handler_logs);
  say(&mut out, format!("{} spike-lost universe: the counter, {} forced, on {} ({:?}); the device lost by {how}; wgpu's uncaptured errors {}", date(), regime.name(), s.info.name, s.info.backend, if handler_logs { "logged" } else { "left to wgpu (it panics)" }));
  let config = Config { engines: Engines::Gpu, calibrate: false, regime: Some(regime), detect_cycles: false, ..Config::default() };
  let ctx = GpuContext::from_device(s.device.clone(), s.queue.clone(), s.info.clone());
  // the program's own device: its device-lost callback tells the library (GpuContext::set_lost)
  let latch = ctx.clone();
  s.device.set_device_lost_callback(move |r, m| {
    eprintln!("  device lost: {r:?}: {m}");
    latch.set_lost();
  });
  let mut u = Universe::with_gpu(rule.clone(), config.clone(), ctx).unwrap();
  u.load(&pattern, (0, 0)).unwrap();
  u.step(544);
  let snap = u.snapshot();
  u.step(272);
  say(&mut out, format!("  before: generation {}, held by {}; a snapshot kept at generation {} (in the host's quadtree)", u.generation(), u.holder().name(), snap.generation));
  let what = lose(&s, how);
  std::thread::sleep(Duration::from_millis(200));
  let _ = s.device.poll(wgpu::PollType::Poll);
  say(&mut out, format!("  lost: {what}"));
  let r = catch_unwind(AssertUnwindSafe(|| (u.generation(), u.holder().name(), u.has_gpu(), u.gpu_error())));
  match r {
    Ok((g, h, has, e)) => say(&mut out, format!("  right after, before any call that needs the GPU: generation {g}, held by {h}, GPU attached {has}, error {e:?}")),
    Err(p) => say(&mut out, format!("  right after: reading the universe panicked: {}", panic_text(&*p))),
  }
  // the next step
  let t = Instant::now();
  let r = catch_unwind(AssertUnwindSafe(|| u.step(272)));
  let step_ms = ms(t);
  let survived = match r {
    Ok(rep) => {
      say(&mut out, format!("  the next step (272 generations) returned after {step_ms:.1} ms: {} generations run", rep.generations));
      true
    }
    Err(p) => {
      say(&mut out, format!("  the next step panicked after {step_ms:.1} ms: {}", panic_text(&*p)));
      false
    }
  };
  let r = catch_unwind(AssertUnwindSafe(|| (u.generation(), u.holder().name(), u.has_gpu(), u.gpu_error(), u.fingerprint())));
  match r {
    Ok((g, h, has, e, fp)) => {
      let ok = fp == reference(&rule, &pattern, g);
      say(&mut out, format!("  then: generation {g}, held by {h}, GPU attached {has}, error {e:?}; the state {} the host recursion's at generation {g}", if ok { "equals" } else { "DIFFERS FROM" }));
    }
    Err(p) => say(&mut out, format!("  then: reading the universe panicked: {}", panic_text(&*p))),
  }
  let _ = survived;
  // the snapshot
  let r = catch_unwind(AssertUnwindSafe(|| {
    u.restore(&snap).map(|_| (u.generation(), u.fingerprint()))
  }));
  match r {
    Ok(Ok((g, fp))) => say(&mut out, format!("  restore the snapshot: generation {g}, {}", if fp == reference(&rule, &pattern, g) { "equal to the host recursion's" } else { "DIFFERENT from the host recursion's" })),
    Ok(Err(e)) => say(&mut out, format!("  restore the snapshot: refused: {e}")),
    Err(p) => say(&mut out, format!("  restore the snapshot: panicked: {}", panic_text(&*p))),
  }
  // the way back: a new device and the rule's kernels, from the kernel cache where the backend has one
  let t = Instant::now();
  match GpuContext::new() {
    Ok(ctx) => {
      let dev_ms = ms(t);
      let cache = ctx.kernel_cache().map(|k| format!("kernel cache {} ({})", k.path.display(), if k.loaded > 0 { format!("{} bytes loaded", k.loaded) } else { "empty".to_string() })).unwrap_or_else(|| "no kernel cache on this backend".into());
      let t = Instant::now();
      match GpuCore::new(ctx, &rule, &config) {
        Ok(core) => {
          let k_ms = ms(t);
          let r = catch_unwind(AssertUnwindSafe(|| {
            u.attach_gpu(core);
            u.step(272);
            (u.generation(), u.holder().name(), u.fingerprint())
          }));
          match r {
            Ok((g, h, fp)) => say(&mut out, format!("  the way back: a new device in {dev_ms:.0} ms, the kernels in {k_ms:.0} ms ({cache}); attached, 272 generations on: generation {g}, held by {h}, {}", if fp == reference(&rule, &pattern, g) { "equal to the host recursion's" } else { "DIFFERENT from the host recursion's" })),
            Err(p) => say(&mut out, format!("  the way back: a new device in {dev_ms:.0} ms, the kernels in {k_ms:.0} ms ({cache}); attaching or stepping panicked: {}", panic_text(&*p))),
          }
        }
        Err(e) => say(&mut out, format!("  the way back: a new device in {dev_ms:.0} ms; the kernels failed: {e}")),
      }
    }
    Err(e) => say(&mut out, format!("  the way back: no new device: {e}")),
  }
  say(&mut out, format!("  wgpu's uncaptured errors in all: {}", UNCAPTURED.load(std::sync::atomic::Ordering::Relaxed)));
  log(&out);
}

fn session_mode(how: &str) {
  let mut out = String::new();
  let (rule, pattern) = counter();
  let s = shared(true);
  say(&mut out, format!("{} spike-lost session: the counter in a session at full speed, the GPU's dense grid forced, on {} ({:?}); the device lost by {how}", date(), s.info.name, s.info.backend));
  let config = Config { engines: Engines::Gpu, calibrate: false, regime: Some(Regime::PlainCells), detect_cycles: false, ..Config::default() };
  let ctx = GpuContext::from_device(s.device.clone(), s.queue.clone(), s.info.clone());
  // the program's own device: its device-lost callback tells the library (GpuContext::set_lost)
  let latch = ctx.clone();
  s.device.set_device_lost_callback(move |r, m| {
    eprintln!("  device lost: {r:?}: {m}");
    latch.set_lost();
  });
  let mut u = Universe::with_gpu(rule.clone(), config, ctx).unwrap();
  u.load(&pattern, (0, 0)).unwrap();
  let b = u.bounding_box().unwrap();
  let view = View::cells(b.x + (b.w as i64 - 512) / 2, b.y + (b.h as i64 - 512) / 2, 512, 512);
  let session = Arc::new(Session::new(u, SessionConfig { view, speed: Speed::Max, frame_interval: Duration::from_millis(2), ..Default::default() }));
  session.play();
  let watch = |what: &str, secs: f64, out: &mut String| {
    let mut seq = session.frame().seq;
    let t = Instant::now();
    let (mut n, mut first, mut last, mut gap, mut prev) = (0u64, None, None, 0f64, Instant::now());
    let mut holders = std::collections::BTreeMap::new();
    while t.elapsed().as_secs_f64() < secs {
      if let Some(f) = session.frame_after(seq, Duration::from_millis(250)) {
        seq = f.seq;
        n += 1;
        first.get_or_insert(f.generation);
        last = Some(f.generation);
        *holders.entry(f.holder.name()).or_insert(0u32) += 1;
        gap = gap.max(prev.elapsed().as_secs_f64() * 1e3);
        prev = Instant::now();
      }
    }
    gap = gap.max(prev.elapsed().as_secs_f64() * 1e3);
    let status = catch_unwind(AssertUnwindSafe(|| session.status())).map(|st| format!("running {}, GPU {:?}, generation {}", st.running, st.gpu, st.generation)).unwrap_or_else(|p| format!("the status panicked: {}", panic_text(&*p)));
    say(out, format!("  {what}: {n} frames in {secs} s, generations {:?} to {:?}, held by {holders:?}, the longest wait for a frame {gap:.0} ms; status: {status}", first, last));
  };
  watch("playing", 1.0, &mut out);
  let what = lose(&s, how);
  say(&mut out, format!("  lost: {what}"));
  watch("after the loss", 3.0, &mut out);
  // the way back, as the program would take it: the library's own device, the kernels again
  let t = Instant::now();
  // attach_gpu asks the session's thread for the rule first: a session whose thread has stopped
  // never answers, so it is asked from a thread of its own
  let (tx, rx) = mpsc::channel();
  let s1 = session.clone();
  std::thread::spawn(move || {
    let _ = tx.send(catch_unwind(AssertUnwindSafe(|| s1.attach_gpu(None))).is_ok());
  });
  let attached = match rx.recv_timeout(Duration::from_secs(5)) {
    Ok(ok) => ok,
    Err(_) => {
      say(&mut out, "  attach_gpu again: the call did not return in 5 s (it waits for the session's thread)".into());
      false
    }
  };
  let mut ready = None;
  while attached && t.elapsed() < Duration::from_secs(30) {
    match catch_unwind(AssertUnwindSafe(|| session.status().gpu)) {
      Ok(ghl::live::GpuState::Ready { .. }) => {
        ready = Some(ms(t));
        break;
      }
      Ok(ghl::live::GpuState::Failed(e)) => {
        say(&mut out, format!("  attach_gpu again: failed: {e}"));
        break;
      }
      Ok(_) => std::thread::sleep(Duration::from_millis(5)),
      Err(_) => break,
    }
  }
  say(&mut out, format!("  attach_gpu again: {}", ready.map_or("not ready".to_string(), |m| format!("ready after {m:.0} ms"))));
  watch("after attaching again", 2.0, &mut out);
  // the state, checked against the host recursion; a session that no longer answers is said so
  let (tx, rx) = mpsc::channel();
  let s2 = session.clone();
  std::thread::spawn(move || {
    let r = catch_unwind(AssertUnwindSafe(|| s2.with(|u| (u.generation(), u.fingerprint()))));
    let _ = tx.send(r.map_err(|p| panic_text(&*p)));
  });
  match rx.recv_timeout(Duration::from_secs(10)) {
    Ok(Ok((g, fp))) => {
      let ok = fp == reference(&rule, &pattern, g);
      say(&mut out, format!("  the session's state: generation {g}, {} the host recursion's", if ok { "equal to" } else { "DIFFERENT from" }));
    }
    Ok(Err(p)) => say(&mut out, format!("  the session's state: asking panicked: {p}")),
    Err(_) => say(&mut out, "  the session's state: the session did not answer in 10 s".into()),
  }
  say(&mut out, format!("  wgpu's uncaptured errors in all: {}", UNCAPTURED.load(std::sync::atomic::Ordering::Relaxed)));
  log(&out);
  let _ = writeln!(out);
  std::process::exit(0);
}

fn main() {
  let args: Vec<String> = std::env::args().skip(1).collect();
  let opt = |name: &str, def: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or_else(|| def.into());
  let how = opt("--how", "destroy");
  match args.first().map(String::as_str) {
    Some("universe") => {
      let regime = match opt("--regime", "plain").as_str() {
        "memo" => Regime::Memo,
        _ => Regime::PlainCells,
      };
      universe_mode(&how, regime, opt("--handler", "log") == "log");
    }
    Some("session") => session_mode(&how),
    _ => eprintln!("spike-lost universe [--how destroy|remove] [--regime plain|memo] [--handler log|panic] | session [--how destroy|remove]"),
  }
}
