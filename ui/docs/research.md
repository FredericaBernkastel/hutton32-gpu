# Four questions about the engine and the look, answered on the evaluation machine

The specification (ui/spec.html, Roadmap) left four research items open that this machine can
answer without an instrument: a frame of the display's own size (`eng-view-full`), a lost graphics
device (`eng-device-lost`), the generations within one frame averaged (`eng-time-blend`), and what
the hologram costs a frame (`look-cost`). Each section below says what was asked, what was done,
what was measured, and what follows for the specification.

Everything was measured on 2026-12-05 on the evaluation machine: an i5-6600K (4 cores), an RTX 5060
Ti, one display of 2560 × 1440 at 500 Hz in HDR, Windows 11, the machine in use (the Claude app and
a browser open). The programs are in `ui/spike` (`view`, `lost`, `blend`, and the board's
`look.rs`), the logs in `research/logs/2026-12-05/`.

## `eng-view-full`: a frame of the display's own size at the display's rate

**Asked.** The session's frames were measured with a view of 512 × 512 cells (0.01 to 1 ms to cut).
A view of the display's own size is 2560 × 1440 cells, 3.7 million pixels. What does a frame cost
from each holder of the state, and is the answer a texture the engine writes on a shared device
(`Universe::gpu_view`), with no bytes through the host?

**Done.** `spike-view session` plays six universes in sessions at full speed with views of
512 × 512, 1920 × 1080 and 2560 × 1440 cells, three seconds each, and reads every frame's cut on the
session's thread (`Frame::render`), its holder, the frames and generations a second, and what the
window then does with the frame: its states as a byte a cell into a texture, every tenth frame as
colours (four bytes a cell, as the spike's windows do), and how many blocks of 64 × 64 cells
differ from the frame before. `spike-view gpu` makes the GPU hold four universes on a device it
shares with them, reads a view of 2560 × 1440 back (`Universe::read_region`), and draws the same
view with a fragment shader straight from the buffers `gpu_view` names: the dense grid's bit-planes,
or the memo's ID grid walked down through the node table to the base tiles in the tile store. The
shader's states are read back once and compared with the read-back, cell by cell
(`spike/view.txt`, `spike/view.tsv`; the session runs twice).

**In sessions**, over both runs (at 2560 × 1440 the host held the state in every run: the
recursion's quadtree or the tiles of plain cells):

| | 512 × 512 | 1920 × 1080 | 2560 × 1440 |
|---|---|---|---|
| frames a second | 266 to 511 | 213 to 444 | 150 to 396 |
| cut on the session's thread, median | 0.01 to 1.2 ms | 0.17 to 1.7 ms | 0.26 to 2.4 ms |
| cut, p99 | 0.01 to 4.4 ms | 0.6 to 2.8 ms | 1.7 to 7.7 ms |
| the window's upload, a byte a cell, median | 0.10 to 0.28 ms | 0.48 to 1.6 ms | 0.79 to 2.8 ms |
| as colours on the host, median | 0.16 to 0.23 ms | 1.4 to 2.4 ms | 3.0 to 4.7 ms |

A frame of the display's size does not hold 500 Hz this way, and it costs the universe as well:
the cut runs on the session's thread between strides, so at full speed a soup of 2560 × 1440 cells
held by plain cells advanced one generation a frame (242 to 316 generations a second, where its
512 × 512 view let the recursion run at 1.4 to 2.4 × 10^13), and where the recursion held the
counter or the metapixel galaxy, its generations a second fell 3 to 18 times against the same
universe's 512 × 512 runs. The engine chosen also differed from run
to run (the races at the start), which is why the ranges are wide. Uploading only the blocks that
changed saves much where the recursion leaps over content that is still between frames (2 to 16 %
of the blocks changed) and nothing where plain cells step a soup or a ROM a generation a frame
(100 %).

**From the GPU's buffers**, a view of 2560 × 1440:

| Universe, holder | Read back, median (worst) | Drawn from `gpu_view`, GPU time median (p99) | Cells that differ |
|---|---|---|---|
| Life soup of 2560 × 1440, the dense grid | 1.67 ms (2.5) | 0.057 ms (0.057) | 0 |
| Hutton32b soup of 2560 × 1440, the dense grid (5 planes) | 4.29 ms (5.2) | 0.059 ms (0.062) | 0 |
| the counter, the memo's ID grid (86 × 87 tiles of 16 cells) | 32.5 ms (37.6) | 0.058 ms (0.058) | 0 |
| `lotr1.ANSI-1M.rle`, the memo's ID grid (268 × 266 tiles) | 15.4 s (21.9) | 0.216 ms (0.53) | 0 |
| `metapixel-galaxy.mc`, the memo's ID grid (1003 × 1002 tiles of 32 cells, misses learned by the host) | 182 ms (290) | 0.058 ms (0.18) | 0 |

(The galaxy's row is from a second run of all five, after the library's fix below; the other four
gave the same there within the noise, the ROM's worst read-back 57 s.)

Read back from the memo, a frame takes the whole state down into a host engine first
(`GpuCore::read_region` builds a quadtree from the GPU's tables), which is why it costs tens of
milliseconds to seconds; from the dense grid it costs 1.7 to 4.3 ms. Drawn by the window's own
shader from the engine's buffers it costs a twentieth to a fifth of a millisecond of GPU time, no
byte crosses to the host, and every cell is the read-back's.

**The answer.** Where the GPU holds the state, yes: the window draws the universe from
`gpu_view` on the shared device, as a texture the engine has already written, and nothing else
reaches the display's rate. Where the host holds it, the frame cannot be cut on the session's
thread and sent as colours: its bytes have to shrink (a byte a cell, the palette in the shader;
only the tiles that changed) and the cut has to leave the thread that steps. The way that ends
both is for the host's tiles to reach the shared device in the memo's own layout, a tile store
keyed by content with an ID grid over it, so that a tile already there is not sent again and one
shader draws every holder. That is engine work and is now `eng-frame-gpu`.

Two things found on the way. The engine's kernels do not compile on DX12 on this machine: wgpu's
DX12 backend compiles WGSL with FXC, which refuses the active-tile kernel (`X4026`: a barrier in
flow control that varies, and a variable it calls uninitialised), so a device shared with the
engine is a Vulkan device (or the program ships DXC, which wgpu can load). And
`metapixel-galaxy.mc` with the memo forced first stopped inside the library on a dispatch of 65,536
workgroups, one past wgpu's limit of 65,535 a dimension: the miss path's atlas was always 1,024
cells wide and grew downwards with its waves. The library now lays the atlas out wider once one
dispatch would no longer cover its rows, reads the device's own limit, and refuses a grid no
dispatch can cover so that another engine takes the universe (`ghl/src/gpu/miss.rs`,
`context.rs`; a test on a device limited to 256 workgroups a dimension), and the galaxy runs.

## `eng-device-lost`: what a lost graphics device costs a run

**Asked.** When the driver resets or the machine sleeps while the GPU holds the state, what does the
library still have (the last state lent to the host, the last snapshot), how long does it take to
build the device and the kernels again from the cache, and can the session carry on by itself?

**Done.** `spike-lost` puts the counter on a device it made and shares, with the GPU forced to hold
the state (its dense grid, or its memo), keeps a snapshot at generation 544 and steps on to 816,
then loses the device: by wgpu's `Device::destroy`, on any backend, which is what a driver reset
leaves wgpu with. Then it reads the universe, steps it, restores the snapshot, and builds a new
device with the rule's kernels and attaches them. The same is done to a session playing at full
speed. Results are checked against the host recursion at the same generation
(`spike/lost.txt`). Direct3D 12's own `ID3D12Device5::RemoveDevice`, the removed state a real
reset leaves, could not be tried: on DX12 the engine's kernels do not compile (above).

**Measured.**

| | The dense grid | The memo |
|---|---|---|
| right after the loss, before anything needs the GPU | generation 816, held by the plain kernel, no error | generation 816, held by the memo, no error |
| the next step | panics after 0.2 ms: `map failed: BufferAsyncError` (`gpu/brute.rs:721`) | panics after 1.3 ms, the same (`gpu/context.rs:243`), after 281 validation errors |
| then every call: the generation, restoring the snapshot, attaching a new GPU | panics: the universe's lock is poisoned | the same |
| a new device | 204 to 217 ms | |
| the rule's kernels on it, from the kernel cache (3.7 MB) | 83 to 86 ms | |

A session fares the same: its thread panics at the first failed read-back, no frame comes after it,
its status goes on saying that it plays with the GPU ready at the last generation, and every call
that waits for its thread (`attach_gpu`, `with`) never returns. wgpu's own handler of uncaptured
errors (which panics) and a handler that only logs make no difference: the panic is the library's
own, on a read-back that failed.

**The answer.** Today a lost device costs the run. The library has what it needs to carry on, the
snapshots and the state last brought to the host are in its quadtree, but the first failed
read-back panics and poisons the universe, so none of it can be reached; the session stops by
itself and says nothing. The way back would be fast: a new device and the counter's kernels from
the cache take 0.3 s, within the second `frame.lost` allows. What is missing is the library's part,
now `eng-lost`: a failed map or submit returns an error, the universe goes back to the last state
the host has and says which generation that is, the session plays on on the host and says the GPU
is gone, and a new device is taken. A machine that sleeps was not tried (it would have had to sleep
the machine), so whether sleep loses the device on this machine is still to see.

**After `eng-lost`.** The library now treats a lost device as an error (implementation.md, section
7, "A lost device"): a failed read-back comes back empty and marks the context lost, the GPU's work
is watched in wgpu's error scopes, and while a GPU is attached the universe keeps the host's last
state, to go back to. `spike-lost` was run again on the same three cases, its device's lost
callback telling the library (`GpuContext::set_lost`), as a program that owns its device does
(`spike/lost.txt`, after the line that says so):

| | The dense grid | The memo | A session, the dense grid, full speed |
|---|---|---|---|
| the loss | the universe goes back from 816 to 544, where the GPU took the state, and `gpu_error` says so | the same | back from 6,016 to 0: playing the dense grid, the session never brought the state to the host |
| the next step | 272 generations in 0.6 ms, on the host; equal to the host recursion's at 816 | in 1.3 ms; equal | 1,526 frames in 3 s from the host, none more than 4 ms apart; status `Failed` with the same words |
| the snapshot at 544 | restored, equal | restored, equal | |
| a new GPU | device 212 ms, kernels 89 ms from the cache; 272 generations on it, equal | 213 and 91 ms; equal | `attach_gpu(None)` ready in 320 ms, frames from the GPU again, the state equal |

wgpu's own handler of uncaptured errors, which panics, now sees none. So `frame.lost` holds as
written: the window can draw again within a second, and a universe the GPU held goes back to the
last generation the host had and says which. How far back that is depends on when the host last
held the state: a session that plays the dense grid at full speed cuts its frames from the GPU's
memory and never brings the state over, so a loss there goes back to where the GPU took it. Taking
the races' copy of the grid to the host every so often would bound that rewind; it is not built.
Whatever is read first after the loss finds the universe on the host: `generation`, `has_gpu` and
`gpu_error` give a lost GPU up as the other reads do (544, no GPU, the error set, before any step).

## `eng-time-blend`: the generations within one frame, averaged

**Asked.** At many generations a frame the picture is every k-th generation, and a signal seems to
jump. Would the mean of the states over the stride (a count per cell of how often it was each
state) read better, and what does it cost each engine? A prototype on plain cells at strides up to
64.

**Done.** `spike-blend pictures` steps the counter a generation at a time from generation 544,
counts per cell and state over strides of 1, 4, 16 and 64, and draws each frame three ways: its
last generation, as a frame shows now; the mean colour of the states each cell had, in linear
light; and the same mean with each state's share lifted by a square root, so that a state held one
generation in 64 weighs an eighth of the colour instead of a sixty-fourth (`blend/blend-strides.png`;
`blend/blend.html` plays them and is made again by the same command rather than kept). `spike-blend
cost` times, for each engine and stride, a frame as the session makes one (the stride in one step,
then the view read) against the same stride a generation at a time, read and added up after each;
on the GPU also added up on the device, a dispatch a generation reading the engine's own grid
(`blend/cost.txt`).

**Seen.** The plain mean reads worse, not better. The counter's signals pass a cell in one or two
generations of 64, so they are 2 to 3 % of its colour: the frame becomes the still parts of the
circuit with the signals taken out, where the last generation at least showed each signal sharp, if
in the wrong place. With the shares lifted, the paths the signals took in the frame show as faint
trails along the wires, which is what "a signal seems to jump" asks for, and the still parts keep
their colour (`blend/blend-strides-1-and-64, decoder, 2x.png`: stride 1 above, where the three
ways are one, and stride 64 below).

**Measured**, ms a frame:

| Stride | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| the counter, host engines, as now | 0.04 | 0.04 | 0.07 | 1.2 to 2.0 |
| the same, averaged on the host | 0.50 | 1.9 to 2.0 | 8.0 to 8.7 | 33 to 34 |
| the counter, the GPU's dense grid, as now | 0.76 | 0.67 | 0.85 | 1.10 |
| the same, averaged on the host | 1.9 | 5.2 | 21.9 | 87.1 |
| the same, averaged on the device | 1.2 | 2.7 | 9.3 | 36.5 |
| `lotr1`, 2560 × 1440 cells, plain cells, as now | 9.0 | 11.0 | 42.4 | 204 |
| the same, averaged on the host | 19.0 | 63.2 | 237 | 907 |

Built outside the engine, a blend costs about half a millisecond a generation at 512 × 512 (a step
of one generation, a read, an addition per cell) and some 14 ms at 2560 × 1440; on the device the
addition is cheap, but a step of one generation is one submission, about 0.57 ms. (At 2560 × 1440
the 14 ms are 11 of reading and adding and 3 of the generation itself.) A frame at 500 Hz
can afford four generations of it, one at 60 Hz about thirty. Inside the kernels of plain cells and
of the GPU, which hold every generation anyway, it would cost a write per cell per generation. The
recursion cannot give it at all without a new memo: it leaps 2^30 generations without the ones in
between.

**The answer.** Not the plain mean; the mean with the shares lifted, as trails, does read better
where things move. It is worth having only from inside the engines that step generation by
generation, so `scale.time` now asks for the lifted mean up to 64 generations a frame on plain
cells and the GPU, says so where the recursion leaps, and waits for `eng-blend`: the kernels count
the states while they step.

## `look-cost`: what the hologram costs a frame

**Asked.** Glow on the instruments, soft copies of far plates, dust and sparks are each a pass or more
on the GPU. What does each cost at 1920 × 1080 and at 2560 × 1440, alone and together, and at which
settings does a frame at 500 Hz still hold? With the spike's window, each pass switched on by itself
and the frame times read.

**Done.** The four passes were added to the egui board as the program will build it
(`spike-egui-board --ui thread-numbers`, `ui/spike/egui-board/src/look.rs`), each switched on with
`--look`, their GPU time read every frame with timestamps (read back without waiting). With any of
them on, the board is drawn into a scene of half floats and a last pass puts it on the surface; that
pass is the price of having any of them. The passes follow the reference's measures (ui/spec.html,
The look):

* glow: what is brighter than 83 % of paper white spreads about 200 pixels at 3.4 times, in #C6DBE0,
  through a bright pass at half size with the universe's rectangle left out (its cells do not
  bloom), five halvings to a sixty-fourth of 13 taps each, and back up with a 9-tap tent added at
  every level;
* plates: a 9-tap Gaussian blur across and down the whole scene at full size, mixed in at half
  outside the universe, the bound of every plate being behind another (a plate behind is 3 to 4
  pixels soft);
* dust: 1,500 faint motes of 4 to 16 pixels, drifting, added;
* sparks: the 512 × 512 frame compared with the one before on the GPU, one changed cell in eight
  and at most 256 a frame giving off a spark that drifts off and fades in half a second, from a
  ring of 262,144 drawn every frame (64,000 alive at 500 frames a second). The first try gave off
  1,024 a frame, larger and brighter, and covered the counter in white: the count a frame is a
  setting the picture needs as much as the cost.

`ui/spike/measure-look.sh` ran none, each pass, and all four, 20 s each, on Vulkan, at 1920 × 1080
in a window and at 2560 × 1440 in borderless fullscreen (`look.tsv`, `spike/look-batch.txt`,
`spike/*look *.txt`).

| Passes | 1920 × 1080: GPU ms a frame | fps, frames over 3 ms | 2560 × 1440: GPU ms a frame (p99) | fps, frames over 3 ms |
|---|---|---|---|---|
| none (the board alone) | 0.055 | 499.9, 0.04 % | 0.089 (0.110) | 500.0, 0.00 % |
| glow | 0.069 + 0.033 | 497.0, 1.1 % | 0.104 + 0.058 | 499.7, 0.24 % |
| plates | 0.099 + 0.033 | 499.8, 0.09 % | 0.172 + 0.059 | 499.5, 0.22 % |
| dust | 0.008 + 0.033 | 497.4, 0.35 % | 0.008 + 0.058 | 499.1, 0.20 % |
| sparks | 0.124 + 0.033 | 499.0, 0.28 % | 0.124 + 0.058 | 499.6, 0.19 % |
| all four | 0.409 in all (0.436) | 495.8, 1.1 % | 0.587 in all (0.847) | 498.3, 0.37 % |

(A pass's own time, then the last pass onto the surface; "in all", the frame's GPU time from the
board's first draw to the last pass.)

**The answer.** Every pass holds a frame at 500 Hz by itself and all four together, at both sizes:
the whole look is 0.4 ms of the GPU at 1920 × 1080 and 0.6 ms (0.85 at p99) at 2560 × 1440, against
a frame of 2 ms, and the frame's time on the GPU does not reach the frame's own pacing. What the
passes do cost shows in the tails: in fullscreen the frames over 3 ms rose from none to 0.2 % with a
pass on and 0.4 % with all four; windowed they stay where the compositor puts them (0.1 to 1.1 %).
The thread that draws records a few more passes (0.70 and 0.57 of a core without them, 0.85 and 0.81
with all four). The sparks' cost is the ring drawn every frame, whatever is alive in it; glow and
the plates grow with the window's pixels. So no setting has to be withheld on this machine;
`light.glow` and `light.sparks` wait for nothing. A slower GPU would meet the plates first (they read
nine pixels for every pixel twice) and then the glow; a setting that halves the plates' resolution
is the first saving to reach for.
