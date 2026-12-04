#!/usr/bin/env bash
# The spike's timed batch (ui/spec.html, work `spike`): the windows on the counter, one after
# another, nothing else built or run beside them. Each window logs its own CPU time and the
# machine's (spike.tsv); while it plays, Windows' process counters are read (sample.ps1), and what
# every other process took is written under it (batch.txt), the compositor (dwm) among them.
#
#     cd ui/spike && cargo build --release
#     ./measure.sh                         # every case, about 11 minutes
#     ./measure.sh wgpu egui               # the cases named
#
# Cases: wgpu, egui, gpui (vsync), wgpu-mailbox, egui-mailbox (60 s).
# SECONDS_PLAY=600 gives the phase's ten minutes a window to the vsync cases.
set -euo pipefail
cd "$(dirname "$0")"
play=${SECONDS_PLAY:-120}
logs=../../research/logs/$(date +%F)/spike
mkdir -p "$logs"
tmp=$(mktemp -d)

# the CPU of every process while the window plays: from 3 s in (after the window's warm-up)
sample() { sleep 3; powershell -NoProfile -ExecutionPolicy Bypass -File sample.ps1 -Seconds "$1" -Out "$2" > /dev/null 2>&1; }

run() {
  local exe=$1 secs=$3
  shift
  echo "$(date +%T) $exe $*" | tee -a "$logs/batch.txt"
  sample "$((secs - 2))" "$tmp/cpu.txt" &
  "$exe" "$@" 2>&1 | grep -v '^\s*$' | grep -v 'scRGB formats' | tee -a "$logs/batch.txt" || true
  wait
  python summary_cpu.py "$tmp/cpu.txt" | tee -a "$logs/batch.txt"
}

case_() {
  case $1 in
    wgpu)         run ./target/release/spike-wgpu.exe --seconds "$play" --keys 40 --present fifo ;;
    egui)         run ./target/release/spike-egui.exe --seconds "$play" --keys 40 --present fifo ;;
    gpui)         run ./target/release/spike-gpui.exe --seconds "$play" --keys 40 ;;
    wgpu-mailbox) run ./target/release/spike-wgpu.exe --seconds 60 --keys 40 --present mailbox ;;
    egui-mailbox) run ./target/release/spike-egui.exe --seconds 60 --keys 40 --present mailbox ;;
    *) echo "no case $1" >&2; exit 2 ;;
  esac
}

cases=("$@")
[ ${#cases[@]} -eq 0 ] && cases=(wgpu egui gpui wgpu-mailbox egui-mailbox)
for c in "${cases[@]}"; do case_ "$c"; done
rm -rf "$tmp"
