#!/usr/bin/env bash
# What a gate network's depth costs: the CPU micro-benchmark (bitslice/depthbench) on every
# netlist in out/depth/nets, and the GPU's plain bit-plane kernel (gpu-bitslice) on those with the
# interface of a 32-state von Neumann rule (their WGSL in out/depth/wgsl/NAME/step_planes.wgsl).
# usage (from research/, on a quiet machine): bash tools/depth_series.sh ./target/release/ca-research [cpu|gpu|all]
# The netlists: tools/depth_synth.py (synthetic, fixed size and swept depth), tools/depth_variants.py
# (a circuit regrouped to another depth), and the circuits of the batch and of GHL.
R="$1"; WHAT="${2:-all}"
REPEATS=${REPEATS:-3}
if [ "$WHAT" = cpu ] || [ "$WHAT" = all ]; then
  echo "=== CPU, one core: ns per evaluation (64 or 256 cells), independent (thr) and dependent (lat) evaluations"
  RUSTFLAGS="-C target-cpu=native" cargo run --release --quiet --manifest-path bitslice/depthbench/Cargo.toml 2>/dev/null
fi
if [ "$WHAT" = gpu ] || [ "$WHAT" = all ]; then
  echo "=== GPU, plain bit-plane kernel, random states held constant (median of $REPEATS runs after a warm-up)"
  for d in out/depth/wgsl/*/; do
    n=$(basename "$d")
    for cfg in "16384 64" "1024 4096" "64 65536"; do
      set -- $cfg
      line=$("$R" gpu-bitslice --side $1 --gens $2 --same-src --wgsl "$d/step_planes.wgsl" --repeats $REPEATS 2>&1 | grep 'bit-plane kernel:')
      echo -e "$n\t$1\t$2\t$line"
    done
  done
fi
