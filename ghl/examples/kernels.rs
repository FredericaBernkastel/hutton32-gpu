//! How long a rule's GPU kernels take to get ready, and what the kernel cache did for it: run it
//! twice and compare.
//!
//!     cargo run --release -p ghl --example kernels -- <rule NAME|FILE> [...]
//!
//! `GHL_KERNEL_CACHE=<dir>` puts the cache elsewhere (an empty directory: a first run),
//! `GHL_KERNEL_CACHE=off` runs without it (the driver's own cache is then all there is).

use std::{path::Path, time::Instant};

use ghl::{Config, GpuContext, GpuCore, Rule};

fn main() {
  for name in std::env::args().skip(1) {
    let rule = if Path::new(&name).is_file() { Rule::load(&name) } else { Rule::named(&name) }.unwrap_or_else(|e| panic!("rule {name}: {e}"));
    let t = Instant::now();
    let ctx = GpuContext::new().expect("a GPU");
    let opened = t.elapsed();
    let before = ctx.kernel_cache();
    let t = Instant::now();
    let core = GpuCore::new(ctx.clone(), &rule, &Config::default()).expect("the rule's kernels");
    let ready = t.elapsed();
    let after = ctx.kernel_cache();
    println!("{}: {} states, network of {} gates; {}", rule.name(), rule.states(), rule.network().map_or(0, |n| n.gates().len()), ctx.describe());
    match (before, after) {
      (Some(b), Some(a)) => {
        let size = std::fs::metadata(&a.path).map(|m| m.len()).unwrap_or(0);
        println!("  kernel cache {}: {} bytes loaded, {} bytes now", a.path.display(), b.loaded, size);
        println!("  device {:.1} ms; kernels ready in {:.1} ms, of which {} pipelines took {:.1} ms; kernel {}", opened.as_secs_f64() * 1e3, ready.as_secs_f64() * 1e3, a.pipelines - b.pipelines, (a.seconds - b.seconds) * 1e3, core.kernel_name());
      }
      _ => println!("  no kernel cache on this backend; device {:.1} ms; kernels ready in {:.1} ms; kernel {}", opened.as_secs_f64() * 1e3, ready.as_secs_f64() * 1e3, core.kernel_name()),
    }
  }
}
