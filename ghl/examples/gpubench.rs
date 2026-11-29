//! The GPU's plain cells by themselves: the latencies of a dispatch, a pass, a submit and a
//! read-back, and the time per generation of the dense kernels on soups of several sides.
//!
//!     cargo run --release -p ghl --example gpubench [-- RULE..]

use ghl::{
  gpu::{
    brute::{DenseGrid, DenseKernels},
    calibrate, GpuContext,
  },
  io::Grid,
  Rule,
};

fn soup(side: usize, states: u32, seed: u32) -> Grid {
  let mut g = Grid::new(side, side);
  let mut s = seed;
  for c in g.cells.iter_mut() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *c = if s % 3 == 0 { (1 + (s >> 8) % (states - 1)) as u8 } else { 0 };
  }
  g
}

fn main() {
  let ctx = GpuContext::new().expect("a GPU");
  println!("{}", ctx.describe());
  let l = &ctx.limits;
  println!(
    "limits: invocations/workgroup {} workgroup size {}x{}x{} workgroup storage {} B, storage buffers/stage {}, workgroups/dimension {}",
    l.max_compute_invocations_per_workgroup, l.max_compute_workgroup_size_x, l.max_compute_workgroup_size_y, l.max_compute_workgroup_size_z, l.max_compute_workgroup_storage_size, l.max_storage_buffers_per_shader_stage, l.max_compute_workgroups_per_dimension
  );
  let (dispatch, pass, submit, readback) = calibrate::latencies(&ctx).expect("latencies");
  println!("latency: chained dispatch {:.2} us, pass {:.2} us, submit {:.2} us, dispatch with read-back {:.1} us", dispatch * 1e6, pass * 1e6, submit * 1e6, readback * 1e6);
  let names: Vec<String> = std::env::args().skip(1).collect();
  let names = if names.is_empty() { vec!["B3/S23".to_string(), "Hutton32".to_string()] } else { names };
  for name in names {
    let rule = Rule::named(&name).expect("a rule GHL names");
    let k = DenseKernels::new(&ctx, &rule).expect("kernels");
    println!("{name}: shared tile {:?}", k.tile_shape);
    let sides: Vec<usize> = std::env::var("SIDES").map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![64, 256, 512, 1024, 2048, 4096, 8192]);
    for side in sides {
      let cells = soup(side, rule.states(), 0x9E37_79B9 ^ side as u32);
      for shared in if std::env::var("SHARED_ONLY").is_ok() { vec![true] } else { vec![false, true] } {
        let mut g = DenseGrid::new(&ctx, &k, side as u64, side as u64, 0, 0, Some(&cells)).expect("a grid");
        let gens = if shared { 16 * k.tile_shape.2 as u64 } else { 256 };
        g.step(&ctx, &k, gens, 0, shared);
        let t = (0..3).map(|_| ctx.timed(|| g.step(&ctx, &k, gens, 0, shared))).fold(f64::INFINITY, f64::min);
        println!("  {side:>5}^2 {:<6} {:>8.2} us/generation {:>9.3e} cell-updates/s", if shared { "shared" } else { "plain" }, t * 1e6 / gens as f64, (side * side) as f64 * gens as f64 / t);
      }
    }
  }
}
