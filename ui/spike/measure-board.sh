#!/usr/bin/env bash
# The egui board's timed batch (ui/docs/egui-fork.md, making the layout cheaper): every way of
# building it, on DX12 and on Vulkan, one after another, nothing else built or run beside them.
# Each run logs the spike's summary and line (spike.tsv) and the board's own (spike-board.tsv).
#
#     cd ui/spike && cargo build --release -p spike-egui-board
#     ./measure-board.sh                  # about 12 minutes
#     SECONDS_PLAY=120 ./measure-board.sh
set -euo pipefail
cd "$(dirname "$0")"
play=${SECONDS_PLAY:-60}
logs=../../research/logs/$(date +%F)/spike
mkdir -p "$logs"
for backend in dx12 vulkan; do
  for ui in inline inline-120 thread numbers thread-numbers; do
    echo "$(date +%T) egui-board --ui $ui on $backend" | tee -a "$logs/board-batch.txt"
    WGPU_BACKEND=$backend ./target/release/spike-egui-board.exe --ui "$ui" --seconds "$play" --keys 40 2>&1 \
      | grep -v '^\s*$' | tee -a "$logs/board-batch.txt" || true
  done
done
