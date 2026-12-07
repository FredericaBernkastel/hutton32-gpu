#!/usr/bin/env bash
# Stack moves of ymm registers in the compiled AVX2 code of every network, without a clock: build
# the bench's assembly for each variant named, count with spills.py into OUT/spills_<variant>.tsv,
# and tabulate all variants found there with compare_asm.py into OUT/asm.tsv. The columns of
# research/logs/2026-12-07/gate-order/asm.tsv come from these variants.
#
# usage (from anywhere): bash research/bitslice/schedbench/asm.sh [-n NETS] [-o OUT] VARIANT...
#   NETS (default research/out/schedule/nets) holds <rule>.before.netlist and <rule>.after.netlist;
#   OUT defaults to research/out/schedule. A variant already counted in OUT is skipped.
# Variants: default, source, source_nomisched (AVX2 for the whole crate, -C target-cpu=native;
# LLVM's defaults, -pre-RA-sched=source, and that with -enable-misched=false), generic,
# generic_nomisched (AVX2 for the whole crate, -C target-feature=+avx2, generic tuning), pin,
# pin_generic (the same two with pins through Word::pin), split128 (a never-taken branch every 128
# gates), ghl_plain, ghl_trait, ghl_entry (as GHL builds: no crate-wide feature, AVX2 entry points;
# no pins, pins through Word::pin, pins written in the entry points).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
RESEARCH="$(cd "$HERE/../.." && pwd)"
NETS="$RESEARCH/out/schedule/nets"
OUT="$RESEARCH/out/schedule"
while getopts "n:o:" opt; do
  case $opt in
    n) NETS="$(cd "$OPTARG" && pwd)" ;;
    o) OUT="$OPTARG" ;;
    *) exit 2 ;;
  esac
done
shift $((OPTIND - 1))
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
win() { if command -v cygpath > /dev/null; then cygpath -w "$1"; else echo "$1"; fi; }
for v in "$@"; do
  [ -f "$OUT/spills_$v.tsv" ] && { echo "$v: counted already"; continue; }
  flags=""; mode=crate; pin=0; split=0
  case $v in
    default) flags="-C target-cpu=native" ;;
    source) flags="-C target-cpu=native -C llvm-args=-pre-RA-sched=source" ;;
    source_nomisched) flags="-C target-cpu=native -C llvm-args=-pre-RA-sched=source -C llvm-args=-enable-misched=false" ;;
    generic) flags="-C target-feature=+avx2" ;;
    generic_nomisched) flags="-C target-feature=+avx2 -C llvm-args=-enable-misched=false" ;;
    pin) flags="-C target-cpu=native"; pin=trait ;;
    pin_generic) flags="-C target-feature=+avx2"; pin=trait ;;
    split128) flags="-C target-cpu=native"; split=128 ;;
    ghl_plain) mode=ghl ;;
    ghl_trait) mode=ghl; pin=trait ;;
    ghl_entry) mode=ghl; pin=entry ;;
    *) echo "unknown variant $v"; exit 2 ;;
  esac
  target="$HERE/target_asm_$v"
  ( cd "$HERE" && RUSTFLAGS="$flags" DEPTHBENCH_MODE=$mode DEPTHBENCH_PIN=$pin DEPTHBENCH_SPLIT=$split DEPTHBENCH_NETS="$(win "$NETS")" CARGO_TARGET_DIR="$(win "$target")" cargo rustc --release -q -- --emit asm )
  python "$HERE/spills.py" "$target/release/deps/schedbench.s" "$(find "$target/release/build" -name nets.rs | head -1)" > "$OUT/spills_$v.tsv"
  echo "$v: counted"
done
python "$HERE/compare_asm.py" "$OUT"
