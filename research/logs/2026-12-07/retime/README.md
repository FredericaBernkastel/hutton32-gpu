# Re-timing against Golly, 2026-12-07

GHL against Golly 5.1 on the current build, after the default forms of Table I (E4, `research/logs/2026-12-06/`), the gate order and pins (`research/logs/2026-12-07/gate-order/`) and the per-universe tuning (`ghl/src/tuning.rs`). Run by the GHL session with `retime.ps1` (display held on, timer at 1 ms, the other sessions holding their builds and tests; the per-second CPU load is in `*-load.csv`).

Binary: `target/release/examples/run.exe` built at 04:46 from the working tree on HEAD 6dc4ca0 with 63 uncommitted files under `ghl/`; `research/target/release/ca-research.exe` rebuilt at 04:48. Golly's times come from the caches (`research/out/vs_golly/golly.tsv`, `bench-xl-golly.tsv`) and were not taken again.

| File | What | Run |
|---|---|---|
| `ghl-vs-golly-suite.tsv`, `.txt` | the suite, 56 cases, `vs_golly.py --ghl auto,gpu` (default cutoff) | 04:48–04:55, 379 s |
| `bench-xl-1.tsv`, `bench-xl-2.tsv` | bench-xl in two halves (alternate lines of `ghl/tests/fixtures/bench_xl.tsv`, in `bench-xl-*-cases.tsv`), `--timeout 30` as `research/tools/bench_xl.sh` | 05:52–06:25 and 06:25–06:52 |
| `bench-xl.tsv` | the two halves joined in the suite's order (`merge.py`) | |
| `compare.py`, `groups.py` | the new logs against those of 2026-12-01 and 2026-12-02 | |

`bench-xl-1.txt` holds only its header and first row: its other lines were lost to a write error (`Add-Content`, the file opened elsewhere while Python's buffered output arrived); `bench-xl-1.tsv`, written by `vs_golly.py` itself, is complete. A first attempt at bench-xl (04:55–05:49) ran without `--timeout 30` and was stopped; its partial logs were removed.

Findings against 2026-12-01 (`compare.py`, `groups.py`): every final state Golly's wherever compared (20 not compared: too large to fingerprint); with the CPU alone GHL faster on 441 of the 493 cases both programs finished (450 before), median 1.94× (2.06); with the GPU 426 (430), median 1.91× (2.03). The tables whose network became the CPU's default ran 0.41× their old time (HPP-demo, 4,096 generations, 3.3× to 273× faster than Golly); rules whose form did not change ran 7 to 13 % slower as a geometric mean (Golly ≥ 10 ms), the von Neumann family unchanged, `roth.mc` (B3/S23, 65,536 generations) 3.8× slower. The suite: 56 of 56 faster in both configurations, medians 2.34× and 3.01× (2.38× and 2.91× on 2026-12-01), 18 cases at 10× or more with the GPU.

## A/B of the slowed cases (`ab/`)

`ab/ab.py` (written by the engine session; run by the GHL session 09:01–09:09, 477 s, the other sessions holding) timed three builds of `examples/run` on the six cases the re-time found slowest against 2026-12-01 and two von Neumann controls, at 65,536 generations: `wt`, the 04:46 binary of the re-time, copied aside unchanged; `head`, HEAD 6dc4ca0 without the uncommitted changes; `1201`, 39c568a, the commit of 2026-12-01's bench-xl. Five rounds, the builds back to back on each case in rotating order, the minimum per build (`ab-summary.tsv`, every run in `ab.tsv`, the log in `ab.txt`). All final states agree. A first start failed before timing anything (a ctypes overflow on the process pseudo-handle in `hold_machine`); `SetProcessInformation` was given its argument types and the batch run again.

The re-time's outliers were mostly noise of a single measurement: the same 04:46 binary ran `roth.mc` with the CPU alone in 0.038 s, not the re-time's 0.143 s, and the other outliers 1.06 to 1.71× faster than the re-time recorded, while the controls matched it to 1 %. The `1201` build reproduced 2026-12-01's recorded times to within 0.85 to 1.02×, so the A/B and the old logs agree.

What remains is smaller and real. Against `1201`, the re-time's binary is 1.10× slower on the five Life-like cases and Langton's ant with the CPU alone (geometric mean), 1.08× with the GPU, and 1.03× on the controls in both. Of that, the commits since 2026-12-01 (`head`/`1201`) account for 1.07× and 1.09× (Langton's ant 1.23× and 1.16×, `Unit-Life-Cell-512x512` with the GPU 1.17×), the uncommitted changes (`wt`/`head`) for 1.03× with the CPU alone (1.02 to 1.06× on each Life-like case, consistently) and none with the GPU. The recursion alone on `roth.mc` (`--config host`): `wt`/`head` 1.02×, `head`/`1201` 1.03×. The 7 to 13 % by group in `groups.py` is therefore part noise, part these few per cent.

## The fix, and native code without pins (`ab/fix*`)

The engine session traced the uncommitted 3–5 % to code generation (the compiled-network arms inlined into the Life floor `Win::run_avx2`, whose frame grew past 4 KB and gained a `__chkstk` probe) and moved them out of line. `python ab.py fix` (run by the GHL session 09:55–10:03, 480 s, the other sessions holding; 7 rounds, the minimum per build; `GHL_GPU_TRACE=1`) timed six builds: `wt` (04:46), `head` (6dc4ca0), `fixed` (the working tree with the fix, 09:42), and three builds of the fixed tree from a snapshot worktree: `nopin` (no gate pins), `native` (`-C target-cpu=native`, an i5-6600K) and `native-nopin`. All final states agree (`fix-summary.tsv`, `fix.tsv`, the log `fix.txt`, the duel's trace per run in `fix-trace.tsv`).

Part A, five Life cases with the CPU alone (`auto`) and with the recursion alone (`host`), geometric means: `fixed`/`head` 1.008 and 1.004, `fixed`/`wt` 0.962 and 0.957. The fix restores HEAD's speed. The cost sat in the recursion itself, as `host` shows: the trace's minimum time to the recursion's result moved with the builds (`reflectors2.rle` 74.1 ms in `wt`, 70.0 in `fixed`, 70.0 in `head`), while stopping the other engines took about 0.1 ms in every build.

Part B, six cases of the 32-state circuits (Hutton32b, Hutton32, Nobili32) and `circle-generator.rle` (Circle's table network on CPU tiles), `auto`: `nopin`/`fixed` 0.973 on the circuits and 0.969 on Circle; `native`/`fixed` 0.966 and 0.969; `native-nopin`/`native` 1.001 and 0.966. In the shipped build the gate pins cost about 3 %, unlike the gate-order harness, where they gained (`research/logs/2026-12-07/gate-order/`); the engine's disassembly shows why: in the library binary the pins move the stack traffic of the 36 table networks only 1 % (6,049 to 5,975 ymm operations on the stack), against 16 % in the harness. Native code is about 3 % faster than the portable build, as fast as dropping the pins, and does not need them.

The A/B's builds and worktrees (`C:\git\rust\hutton32-gpu-ab`: `6dc4ca0`, `39c568a`, the snapshot `snap` and the copied binaries `wt-0446`, `fixed`, `nopin`, `native`, `native-nopin`) were removed after both batches, at the user's request; `python ab.py build` recreates `head` and `1201`, the other arms only from their trees.
