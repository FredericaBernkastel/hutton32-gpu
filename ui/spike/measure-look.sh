#!/usr/bin/env bash
# What the hologram costs a frame (ui/spec.html, work `look-cost`): the egui board as the program
# will build it (thread-numbers) with each of the look's passes by itself, none and all of them, at
# 1920x1080 (windowed) and at the display's 2560x1440 (borderless fullscreen: it covers the
# display), on Vulkan, Fifo, one after another, nothing else built or run beside them.
#
#     cd ui/spike && cargo build --release -p spike-egui-board
#     ./measure-look.sh                # about 6 minutes, 3 of them fullscreen
#
# Each run's GPU times per pass go to research/logs/<date>/look.tsv; its summary is renamed to say
# which passes and size it had.
set -euo pipefail
cd "$(dirname "$0")"
play=${SECONDS_PLAY:-20}
logs=../../research/logs/$(date +%F)/spike
mkdir -p "$logs"
for screen in "--size 1920x1080" "--fullscreen"; do
  for look in none glow plates dust sparks all; do
    size=$([ "$screen" = "--fullscreen" ] && echo 2560x1440 || echo 1920x1080)
    echo "$(date +%T) look $look at $size" | tee -a "$logs/look-batch.txt"
    # shellcheck disable=SC2086
    WGPU_BACKEND=vulkan ./target/release/spike-egui-board.exe --ui thread-numbers --look "$look" $screen --seconds "$play" --keys 10 2>&1 \
      | grep -v '^\s*$' | tee -a "$logs/look-batch.txt" || true
    # the summary this run wrote: the newest of the board's, renamed for its passes and size
    for ext in txt timeline.tsv; do
      f=$(ls -t "$logs"/egui-board-thread-numbers-fifo\ vulkan*."$ext" | head -1)
      fs=$([ "$screen" = "--fullscreen" ] && echo " fullscreen" || echo "")
      mv "$f" "$logs/egui-board-thread-numbers-fifo vulkan$fs, look $look.$ext"
    done
  done
done
