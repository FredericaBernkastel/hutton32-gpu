# schedbench

The gate-order study of 2026-12-07 (implementation.md, section 9, "Gate order and pins"): GHL's
embedded networks in the order they were embedded and in the order `netlist-schedule`
(`ruletable2netlist/src/schedule.rs`) gives them, the same gates proven equal, with and without
pins, compiled to straight-line code and counted or timed on one CPU core. The logs are in
`research/logs/2026-12-07/gate-order/`.

The crate is a copy of `../depthbench` that times throughput only. `build.rs` turns every
`<rule>.before.netlist` and `<rule>.after.netlist` in `$DEPTHBENCH_NETS` (default
`research/out/schedule/nets`) into a generic `eval_N<W: Word>` and an entry point per word type;
`DEPTHBENCH_MODE` says how the AVX2 code is built (`ghl`: as GHL builds it, an
`#[target_feature(enable = "avx2")]` entry point, no crate-wide feature; `crate`: AVX2 for the whole
crate), `DEPTHBENCH_PIN` whether the gates are pinned (`0`, `trait`, `entry`). See its header.

| File | What it does | Clock |
|---|---|---|
| `asm.sh` | builds the assembly of named variants and counts the ymm stack moves per network (`spills.py`, `compare_asm.py`) into `asm.tsv` | no |
| `timing.ps1` | first timing: both orders, LLVM's defaults and the machine scheduler off, AVX2 for the whole crate | yes |
| `timing2.ps1` | second timing: both orders, without and with pins, as GHL builds | yes |
| `summarize.py` | best of the rounds of a timing file, changes against the embedded order, the stack moves beside them | no |

The netlists: `before/` holds the networks as GHL embedded them before the study (copies of
`ghl/src/rule/generated/tables/*.netlist` and the four canonical ones), `after/` what
`netlist-schedule --effort 300 --out after before/*.netlist` made of them; `nets/` holds both under
the names `build.rs` expects (`<rule>.before.netlist`, `<rule>.after.netlist`). All three live in
`research/out/schedule/` (not in the repository); the scheduled ones are now in `ghl/src/rule/generated/`
where they measured faster (`decision.tsv` in the logs).

The timing scripts wake the display and hold it on for the run (`SetThreadExecutionState`, no power
setting changed); time them only on a quiet machine.
