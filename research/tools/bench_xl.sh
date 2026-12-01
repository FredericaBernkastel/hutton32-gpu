#!/usr/bin/env bash
# bench-xl: GHL against Golly 5.1 on 512 cases from every pattern known here, CPU only and with the
# GPU in the race (research/tools/bench_xl_suite.py writes the suite).
#
#   bash research/tools/bench_xl.sh [LOGDIR]        from the repository's root, on an idle machine
#
# Golly's times go to research/out/vs_golly/bench-xl-golly.tsv, seeded with those of Golly's
# collection (collection-cache.tsv: the same patterns, runs and method); delete a row to time it
# again. Golly is cut off after 30 s per configuration, GHL after 30 s or a hundred times Golly's time.
# Writes LOGDIR/bench-xl.tsv (one row per case: Golly's time and configuration, GHL's time and ratio
# per mode, the final states compared, the engines that finished) and LOGDIR/bench-xl.txt.
set -u
cd "$(dirname "$0")/../.." || exit 1
LOG=${1:-research/logs/$(date +%Y-%m-%d)}
mkdir -p "$LOG" research/out/vs_golly
PY=${PYTHON:-python}
SUITE=ghl/tests/fixtures/bench_xl.tsv
CACHE=research/out/vs_golly/bench-xl-golly.tsv
[ -f "$SUITE" ] || $PY research/tools/bench_xl_suite.py || exit 1
[ -f "$CACHE" ] || cp research/out/vs_golly/collection-cache.tsv "$CACHE" 2>/dev/null || : > "$CACHE"
cargo build --release -p ghl --example run || exit 1
(cd research && cargo build --release) || exit 1
export PYTHONIOENCODING=utf-8
$PY ghl/tests/fixtures/vs_golly.py --suite "$SUITE" --golly-only --timeout 30 --golly-cache "$CACHE" --out research/out/vs_golly/bench-xl-golly-only.tsv > "$LOG/bench-xl-golly.txt" 2>&1
$PY ghl/tests/fixtures/vs_golly.py --suite "$SUITE" --ghl auto,gpu --timeout 30 --golly-cache "$CACHE" --out "$LOG/bench-xl.tsv" > "$LOG/bench-xl.txt" 2>&1
tail -40 "$LOG/bench-xl.txt"
