The recursion's frames while its memo grows and is reclaimed (eng-memo-grow, eng-reclaim-keep; the UI
spec's run.max-memo: no frame more than 20 ms after the one before over a minute). Every file is
examples/reclaimbench.rs at Speed::Max, the recursion alone (Regime::HostRecursion), a display of
500 frames a second, a view of 512 x 512 cells cut on the session's thread, two rounds of 60 s runs
on the soups of Life of 512 x 512 and 2560 x 1440 cells, at the default memory limit (8 GB; a
reclaim begins at an eighth of it) and at 1 GB (--small-mb 1024). One block of the .txt and one row
of the .tsv per run.

  before.*          the library as committed (fbc9e5c)
  after-grow.*      + tables grown ahead of need in parts between strides (cpu/ahead.rs)
  after-keep.*      + a reclaim keeps the windows of the last eight steps, and its work is that of
                    what it keeps (cpu/reclaim.rs)
  after-step.*      + the recursion keeps its step after a stride that finished late, shortened
                    after four late in a row (let go: the shorter step is one the memo knows
                    nothing of)
  after-step2.*     + the recursion keeps its step after a stride that finished late
  before-held.*     as before.*, the display held on for the whole batch
  after-held.*      the final library, the display held on for the whole batch

The display of this machine turns off after five minutes without input, and runs while it was off
(the user away) came out worse than those beside them: the batches above that do not say "held"
may hold such runs. The two "held" batches are the ones to compare.

timelines.txt: what the frames waited for, from timing prints added for a few runs and removed
after (the old reclaim job's pass over every node; a step change after a late stride; strides that
ask for what a reclaim dropped).
