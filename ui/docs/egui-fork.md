# egui: HDR and the cost of a frame — what a fork would take

Phase 0 of the front end (ui/spec.html, Phases) builds one window with three toolkits and measures
it on the evaluation machine (`ui/spike`, logs in `research/logs/2026-12-05/`). winit with wgpu 30
and egui 0.38 both hold a 500 Hz display and put HDR out; GPUI does neither on Windows. egui is
the toolkit that would save the most work, and two things stand between it and the product: it
cannot draw anything brighter than SDR white, and its own work per frame grows past what a 500 Hz
frame allows. This note sets out the options for each, what they would cost, and which to take.

The estimates are calendar time for one engineer who knows Rust and wgpu and learns egui's inside
as they go. They are estimates, not measurements; the measurements they rest on are below.

## What was measured

**The spike** (`ui/spike`, `research/logs/2026-12-05/spike.tsv`): the counter's 512 × 512 frame
from a `ghl::live::Session`, a readout and a live chart, at 500 Hz, 60 to 120 s a run.

| Window | Frames a second | Median / p99 frame | Frames over 3 ms | Its CPU, in cores |
|---|---|---|---|---|
| winit + wgpu 30, Vulkan | 499.8 | 2.00 / 2.48 ms | 0.13 % | 1.97 |
| egui 0.38 on wgpu 30, Vulkan | 499.9 | 2.00 / 2.50 ms | 0.10 % | 1.94 |
| winit + wgpu 30, DX12 | 445–483 | 2.02–2.08 / 3.03–4.25 ms | 1.2–6.7 % | 1.6–1.8 |
| egui 0.38 on wgpu 30, DX12 | 460–486 | 2.02–2.04 / 3.02–3.82 ms | 1.1–4.4 % | 1.8 |

At the spike's size egui costs nothing that can be seen: its frame times are the raw window's.
In these runs egui had no font (egui 0.38 loads none unless its `default_fonts` feature is on, so
every glyph was drawn as a box); the bench below, run again with the fonts, puts their cost at
under 0.1 ms a frame at the spike's size.

**egui alone** (`ui/spike/egui-bench`, `research/logs/2026-12-05/spike/egui-bench.txt`): the
interface built (`run_ui`) and tessellated, on one thread, with no window, on the evaluation
machine's i5-6600K; 1000 frames after 100 of warm-up; three runs, the first two with no font
loaded and the third with egui's default fonts, the ranges of all three. The fonts changed
nothing beyond the runs' own spread.

| Interface | Shapes | Build, median | Tessellate, median | Both, median / p99 |
|---|---|---|---|---|
| the spike window | 208 | 0.06–0.10 ms | 0.04–0.06 ms | 0.10–0.18 / 0.26–0.44 ms |
| about the main window: 12 panels of ten numbers, a line of 512 points and 128 bars each; a table of 40 rows; 60 tools; 49 lamps; about 70 numbers changing every frame | 2,063–2,068 | 1.0–1.1 ms | 0.7–1.1 ms | 1.9–2.1 / 3.2–3.5 ms |
| three times that | 5,321–5,326 | 2.4–2.6 ms | 0.7–0.8 ms | 3.1–3.3 / 4.8–5.3 ms |

A frame at 500 Hz has 2 ms for everything: the session's frame, the drawing, the driver. An
interface the size of the main window takes all of it in egui alone. egui's `rayon` feature
(tessellation in parallel) did not help: 1.9 ms median and a worse p99, and on four cores the
threads would take time from the engines. The runs varied by about ±10 %.

**HDR in egui today.** egui's colours are `Color32`, eight bits of sRGB a channel, premultiplied,
in every shape and in every vertex (`epaint::Vertex { pos, uv, color: Color32 }`). egui-wgpu's
shader has two outputs: gamma-encoded for an 8-bit target and linear for an `*Srgb` one; for a
surface of half floats it picks the gamma one, which an scRGB display shows washed out. The spike
works around it: egui draws into an 8-bit layer the size of the window, and one pass of ours
places that layer on the scRGB surface at paper white and draws the lit marks over it.

Upstream has an open pull request for the first half of this,
[emilk/egui#8703](https://github.com/emilk/egui/pull/8703) (October 2026, about 200 lines, not
merged at the time of writing): an opt-in scRGB surface in egui-wgpu, the linear shader path for
`Rgba16Float`, and screen capture that reads it. Anything brighter than white still comes from a
paint callback. It was tested on Linux only. On Windows, scRGB's 1.0 is 80 nits while the
display's SDR white is what the person set (280 nits on the evaluation machine), so without a
paper-white factor the interface would look dim.

## HDR: four ways

### A. No fork: egui in a layer, the light drawn over it

What the spike does, made into a module of the program: egui draws into an 8-bit layer; a pass of
our own composites it onto the HDR surface at paper white, then draws every lit mark (a line, a
point, a bar, a frame) at its level, at the rectangles egui's layout gave it.

* Effort: 2 to 4 days.
* Upkeep: none.
* Limits: what is lit is always above everything egui drew, so a tooltip or a menu over a lit line
  is covered by the light; text cannot be lit; one more pass over the window (free on this GPU).

### B. Take PR #8703, add paper white, light with paint callbacks

egui draws straight into the scRGB surface. The patch is #8703 plus a paper-white factor in the
shader's uniforms, read from wgpu's `Surface::display_hdr_info` (SDR white in nits / 80), and
tested on Windows. Every lit thing is a paint callback (`egui_wgpu::Callback`) with a pipeline of
our own, drawn in egui's pass in egui's order, so it lies under a tooltip as it should.

* Effort: 2 to 4 days for the patch and its tests on Windows; 1 to 2 weeks for the lit shapes the
  kit uses (lines, points, bars, frames, masks), which are outside egui either way.
* Upkeep: low, and none once upstream has an equivalent; the paper-white factor is a change to
  offer upstream.
* Limits: text cannot be lit; a lit shape is drawn by our pipeline, not by egui's painter.

**The prototype** (`ui/spike/egui-hdr`, on the fork): #8703 applied to egui-wgpu 0.38.0 as it
stands, with no conflict, plus `Renderer::set_paper_white` (a factor in the uniform block, padded
to 32 bytes, and one multiplication in the linear fragment shader). The fork is
[FredericaBernkastel/egui](https://github.com/FredericaBernkastel/egui), branch `hdr-0.38`: the
release tag `0.38.0`, #8703 cherry-picked with its author, and the paper-white patch as a commit of
its own; the spike takes every egui crate from it (`ui/spike/Cargo.toml`, `[patch.crates-io]`). On the
evaluation machine it opens an `Rgba16Float` surface in `ExtendedSrgbLinear` on DX12, takes paper
white from `display_hdr_info` (280 nits) and draws a grid: the kit's sixteen colours by egui itself
and by paint callbacks at 0.6×, 1×, 3× and 5× paper white and at the display's peak, and white at
absolute levels from 80 to 1038 nits. Read back from the surface (`--check`,
`research/logs/2026-12-05/spike/egui-hdr-check.txt`), every pixel inside each of the 113 patches
is its meant scRGB value within 0.09 %, the precision of a half float, with no spread inside a
patch; egui's own colours are the callbacks' at paper white, pixel for pixel. A day's work so far,
the Windows half of the patch's tests not yet written.

By eye, on the evaluation machine's display: egui's text and a callback's patch at paper white are
the same white; the colours at the display's peak are vivid at 1038 nits. Two findings:

* **Past the peak, hold the colour as a whole.** At 280 nits of paper white, 5× is 1400 nits,
  past this display's 1038. Sent as asked, the display clips each primary on its own: the patch is
  as bright as at the peak, but paler. The prototype now holds a level past the peak at the peak,
  the primaries in the same ratios (`at_level`; H sends them as asked again, to compare), which is
  what the kit's lit pipeline should do too.
* **A patch beside a brighter one looks dimmer.** The column "egui itself" looked slightly
  brighter than "paper 1×", though the two are the same pixels. "paper 1×" stands between 0.6× and
  3× (840 nits); "egui itself" between the colour's name and 0.6×. With the two columns swapped
  (S), the brighter look stayed with the place: it is the neighbours' effect on the eye (or the
  display's local dimming), not the drawing. A panel that sets a lit mark beside text at paper
  white should expect the text to look a little dimmer than it is.

**A texture given to egui holds sRGB-encoded bytes, as `Rgba8Unorm`.** egui's shader takes what it
samples as encoded and decodes it itself (egui-wgpu 0.38: textures that are "NOT sRGB-aware";
`register_native_texture` asks for `Rgba8Unorm`). The spike's windows first gave egui the cells as
`Rgba8UnormSrgb`, which the GPU decodes on sampling, so every colour was decoded twice: mid-tones
fell (a channel at 160 of 255 showed as about 90), each colour leaned to its strongest primary, and
the universe looked darker and more saturated than in the plain wgpu window. Only the colours
were wrong: the bytes, the upload and the shader's work are the same in either format, so no
measurement here changes. With the cells as `Rgba8Unorm`, the board, the egui window and the plain
wgpu window show the same colours, read from screen captures of the three.

### C. Fork egui's drawing layer: a light level per shape

A light level on egui's painter (`painter.lit(level)`), carried by `ClippedShape` into
`ClippedPrimitive`; the tessellator does not merge meshes of different levels; egui-wgpu applies
the level per draw call (a dynamic uniform offset). Fills, strokes and text all take it.

* Touches: `epaint` (`ClippedShape`, `ClippedPrimitive`, the merging in `tessellator.rs`, about
  3,000 lines), `egui`'s `Painter` and the widgets that should be able to light, `egui-wgpu`'s
  renderer and shader, the snapshot tests.
* Effort: 3 to 4 weeks, tests included.
* Upkeep: 1 to 3 days at every egui release (a minor release every 2 to 3 months). `epaint`
  changes often: 0.38 replaced the text stack. Upstream is unlikely to take a light level as an
  API of its own before the HDR surface is settled.

### D. Like C, with an HDR colour in every vertex

`Vertex.color` in half floats, or a light value beside it: gradients and glows inside egui's own
shapes, not only one level a shape.

* Touches: everything C touches, plus the vertex layout of every backend (egui-wgpu, egui_glow) and
  every place the tessellator writes a vertex.
* Effort: C plus 2 to 3 weeks.
* Upkeep: high.

### Which

**B**, decided 2026-12-05 (ui/spec.html, How it is built and held; the work `toolkit`): the fork is
egui-wgpu, kept as #8703 with the paper-white patch applied on top. It lights everything the specification lights (lines, points, bars, frames) in the right
order with the rest of the interface, and owns no fork of `epaint`. C or D pay off only if lit text
or glows inside egui's own widgets turn out to be needed; nothing in the specification asks for
either.

## Making the layout cheaper: four ways

### A. Draw egui less often (no fork)

What must move at 500 Hz is drawn by our renderer at every frame: the universe, its overlays, the
sparks, the live visuals' charts. egui builds and tessellates again only when something it shows
has changed, when input arrives (so a key's latency is unchanged), and otherwise at most at 120 Hz;
between two builds its meshes are drawn again as they are.

* Effort: 1 to 2 weeks: the frame's scheduler, the rules that say when egui is stale, the meshes
  kept from one build to the next.
* Expected: egui's 1.9 to 2.1 ms becomes about a quarter of it averaged over frames, and none of it
  in the frames between two builds.
* Risk: low. The rules for what is stale must cover hover and animations.

### B. Fork: keep the meshes of what did not change

Hash each shape (or each layer), and reuse its mesh when the hash is the one of the frame before.
Removes most of the 0.7 to 1.1 ms of tessellation for the parts of the interface that hold still;
the hashing costs about 0.1 to 0.2 ms.

* Effort: 2 to 3 weeks.
* Upkeep: moderate (`epaint`'s tessellator).
* Risk: moderate.

### C. Fork: do not build again a panel whose inputs did not change

Record a panel's shapes and the space its widgets took, and replay them while its inputs hash the
same.

* Effort: 4 to 8 weeks.
* Risk: high. Hover, focus, animations, tooltips and the accessibility tree are all made while the
  interface is built: a panel replayed has none of them. It makes egui partly retained, against
  its design; upstream is unlikely to take it.

### D. Replace the layout

Months, and the result is another toolkit.

### Measured: a board the size of the main window

`ui/spike/egui-board` puts egui-bench's main-window board (12 panels of ten readings, a line of
512 points and 128 bars each, a table of 40 rows, 60 tools, 49 lamps, the generation at 100
points) beside the counter's frame, in a window of 2400 × 1300 pixels on the HDR surface of option
B. Every frame changes 101 numbers (61 of them on screen) and the twelve charts. It is built five
ways: egui as it is (`inline`); option A on the frame's thread (`inline-120`); option A with egui on
a thread of its own (`thread`), where the frame's thread only uploads a finished build and draws
the last meshes; the changing numbers and charts drawn by our renderer into slots egui leaves for
them, from egui's own font atlas with egui's blending, so that egui builds only when input comes
(`numbers`); and both (`thread-numbers`). Keys go to their command from the event loop, as the
specification has it, and egui is given them too. 60 s of play and 40 keys a run, 2026-12-05,
`research/logs/2026-12-05/spike-board.tsv` and `spike/egui-board-*.txt`; the machine was in use
(other programs 0.9 to 1.5 cores of 4).

| Way | Frames a second, DX12 / Vulkan | p99 frame, ms | Frames over 3 ms | egui builds a second while playing | Key to the universe's step, median ms | Key to egui's answer, median / p99 ms |
|---|---|---|---|---|---|---|
| `inline` | 202 / 250 | 7.1 / 5.9 | 100 % / 99.9 % | every frame, 2.3–2.6 ms each | 9.5 / 8.5 | 3.5 / 4.4; 3.1 / 7.0 |
| `inline-120` | 327 / 493 | 8.5 / 5.6 | 37 % / 21 % | 103, on the frame's thread | 7.3 / 5.7 | 3.5 / 6.7; 3.3 / 5.6 |
| `thread` | 482 / 491 | 3.4 / 3.5 | 2.5 % / 1.9 % | 104, on its own thread (0.3 of a core) | 5.0 / 5.0 | 4.3 / 7.2; 4.4 / 7.9 |
| `numbers` | 482 / 495 | 3.2 / 3.2 | 1.8 % / 1.3 % | none | 6.2 / 6.0 | 2.2 / 3.5; 2.1 / 3.7 |
| `thread-numbers` | 484 / 495 | 3.2 / 3.1 | 1.9 % / 1.1 % | none | 5.2 / 5.0 | 3.9 / 6.0; 3.9 / 6.1 |
| the spike's small egui window, Vulkan, the same hour | 500 | 2.6 | 0.19 % | (a small interface every frame) | 4.8 | |

What it shows:

* **Option A alone does not hold the frame.** Every frame that carries a build (2.3 to 3.0 ms
  median, p99 up to 6.5 ms for 2,020 shapes and 37,750 vertices) misses the display: a fifth of all
  frames on Vulkan, more than a third on DX12.
* **A thread of egui's own takes the build out of the frame** at no cost to the universe's keys,
  for 0.3 of a core. egui's answer to a key comes a frame later (4.3 ms median, p99 7 to 8 ms).
* **Our own numbers and charts leave egui nothing to do while the universe plays**: no build at
  all in 60 s, egui's board down to 411 shapes and 11,892 vertices, and egui's answer to a key the
  fastest of all (2.1 to 2.2 ms), because a build of what is left takes about a millisecond. That
  millisecond is paid in the frame the key arrives in: the universe's step shows 1 ms later than
  with egui on its own thread.
* **Both** keep keys as fast as the small window, egui's answer at 3.9 ms, and the best tail.
* **None reaches the small window's 500 frames a second with 0.2 % late**: the board's frames are
  1 to 2.5 % over 3 ms with p99 3.1 to 3.5 ms, against the specification's "every other frame
  within 3 ms" (view.rate). The frame's thread still spends 1.1 to 1.3 ms median of its own work
  (p99 2.0 to 2.2) with no egui build in it: drawing egui's last meshes again, our marks, the
  universe's frame. Which part costs what, and how much the window's size and its half-float
  surface add, is not measured yet.

### Which

**A with egui on a thread of its own and our own numbers and charts** (`thread-numbers`), decided
2026-12-05 (ui/spec.html, How it is built and held). A newer CPU would perhaps halve the times
measured here (an estimate, not measured); even so the main window would take half of a 500 Hz
frame, so drawing egui less often is needed whatever the machine.

The board's measurements say A needs one of two companions to hold a 500 Hz frame: egui on a
thread of its own, or the numbers and charts that change every frame drawn by our renderer.
Together they do best on every count but the latency of egui's own answer to a key. Neither is a
fork of egui: the thread uses egui as it is (`Context` is `Send + Sync`), and our numbers read
egui's font atlas through `egui_wgpu::Renderer::texture`. B stays in reserve, for a board whose
input-time builds turn out too slow.

## Reproducing

    cd ui/spike
    cargo build --release
    ./measure.sh                                        # the spike, every window (about 11 minutes)
    WGPU_BACKEND=vulkan ./target/release/spike-egui.exe --seconds 60
    ./target/release/spike-egui-bench.exe               # egui alone, the three sizes (about 10 seconds)
    ./target/release/spike-egui-hdr.exe [--check]       # HDR option B: the grid of light levels, or its read-back
    ./measure-board.sh                                  # the board, five ways, DX12 and Vulkan (about 12 minutes)

`ui/spike/README.md` says what each window is and what is logged.
