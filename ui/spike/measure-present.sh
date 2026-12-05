#!/usr/bin/env bash
# Presenting at 500 Hz (ui/spec.html, work `present-500`): the plain winit + wgpu window and the
# egui board as the program will build it (thread-numbers), windowed and borderless fullscreen, on
# DX12 and on Vulkan, Fifo, one after another, nothing else built or run beside them.
#
#     cd ui/spike && cargo build --release -p spike-wgpu -p spike-egui-board
#     ./measure-present.sh                # about 10 minutes
set -euo pipefail
cd "$(dirname "$0")"
play=${SECONDS_PLAY:-60}
logs=../../research/logs/$(date +%F)/spike
mkdir -p "$logs"
for backend in dx12 vulkan; do
  for screen in "" --fullscreen; do
    for exe in "spike-wgpu.exe" "spike-egui-board.exe --ui thread-numbers"; do
      echo "$(date +%T) $exe $screen on $backend" | tee -a "$logs/present-batch.txt"
      # shellcheck disable=SC2086
      WGPU_BACKEND=$backend ./target/release/$exe $screen --seconds "$play" --keys 40 2>&1 \
        | grep -v '^\s*$' | grep -v 'scRGB formats' | tee -a "$logs/present-batch.txt" || true
    done
  done
done
