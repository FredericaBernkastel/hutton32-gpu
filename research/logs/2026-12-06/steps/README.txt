A session's steps in strides that fill a frame (the UI spec's run.step-n and run.goto: a long step
shows how far it is, a moved view is shown meanwhile, a pause stops it where it is), and a pause
that drops what is left of a step.

ab.txt: tests/latency.rs, interleaved, two rounds. "new" is the working tree; "old" is HEAD's
library (752edf5) with the same test files copied in, built in a worktree of its own. The tests the
old step path cannot pass (a_long_step_shows_how_far_it_is, a_pause_stops_a_long_step) ran on the
new binary alone. The system timer was held at 1 ms for the whole batch by a helper process (see
below), and before each run the script waited for no build and a machine under 20 % (a minute at
most; the Claude app alone keeps it at 10 to 20 %). Each block says the load it began at.

What it shows:
  - keys and strokes: the same (key step median 0.06 to 0.40 ms new, 0.06 to 0.51 old).
  - a step of 272 generations: the same on the soups and within 0.25 ms on the counter; squares.rle
    1.7 to 2.2 ms longer (7.8 to 7.9 against 5.8 to 6.2 ms), as that tick takes three frames' time
    and now shows its frames on the way.
  - full speed, paces, races, reclaims, a growing memo, pauses: alike. Failures came on either side
    and from a single late frame each (new: the long step's 212 ms once; old: a pace's 169 ms, a
    growing memo's 38 ms); rerun, each passed.
  - a long step (new; round 2 and two further runs after the batch, all passed): 471 to 512
    frames a second, gaps of 2.2 to 2.8 ms at the 99th percentile and 2.5 to 7.3 ms at the longest
    but once 45 ms, a moved view after 1.9 to 2.0 ms (median), paused in 0.05 to 0.29 ms; a step to
    generation 2^50 + 272 by the recursion alone in 0.02 to 0.37 s with 25 to 44 frames on the way.
    Round 1 failed on one gap of 212 ms (428 frames a second) while the Claude app's processes ran
    at 18 to 40 %.
  - a pause of a step of 2^40 generations: its last frame 0.48 to 0.55 ms after the pause.

The timer: Windows sleeps and condition-variable waits with a timeout wake on the system timer,
15.6 ms unless some process asks for less (and Windows 11 ignores the request of a process that is
hidden or minimized). Earlier batches the same day ran at 15.6 ms or with the Claude app's other
session building and running the UI, and their tails differed from run to run on old and new code
alike (a pace's 10/s with frames 115 ms apart: one tick late). The helper process opts out of that
throttling (SetProcessInformation, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION) and calls
timeBeginPeriod(1); it changes no setting and its request ends with it.
