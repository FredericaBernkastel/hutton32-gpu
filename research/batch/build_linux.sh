#!/usr/bin/env bash
# The rule compiler as static Linux executables, built on this (Windows) machine without a Linux
# toolchain: the musl target carries its own C library and start files, and rust-lld links them.
#
#   rustup target add x86_64-unknown-linux-musl        (once)
#   bash research/batch/build_linux.sh                 (from the repository's root)
#
# Writes target/x86_64-unknown-linux-musl/release/ruletable2netlist (baseline x86-64, any 64-bit
# PC) and target/linux-v3/x86_64-unknown-linux-musl/release/ruletable2netlist (x86-64-v3: AVX2, BMI2,
# FMA; Haswell, Zen and later), which run_circuits.py prefers where the CPU has those.
# research/tools/make_circuit_bundle.py then packs them.
set -euo pipefail
cd "$(dirname "$0")/../.."
T=x86_64-unknown-linux-musl
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
RUSTFLAGS="-C target-feature=+crt-static" cargo build --release -p ruletable2netlist --target $T
RUSTFLAGS="-C target-feature=+crt-static -C target-cpu=x86-64-v3" CARGO_TARGET_DIR=target/linux-v3 \
  cargo build --release -p ruletable2netlist --target $T
for f in target/$T/release/ruletable2netlist target/linux-v3/$T/release/ruletable2netlist; do
  printf '%s: ' "$f"; head -c 4 "$f" | od -An -c | tr -d ' \n'; echo " $(wc -c < "$f") bytes"
done
