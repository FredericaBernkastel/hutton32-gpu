# Phase 0: spike and decisions — what was measured, and what is left

Phase 0 of the front end (ui/spec.html, Phases) asks for numbers to decide with: the same window
built more than one way (`spike`), 500 frames a second presented (`present-500`), an HDR swapchain
(`hdr-surface`), and then the decisions. The decisions are made (ui/spec.html, How it is built and
held: the toolkit, egui 0.38 with HDR option B; the layout made cheaper by option A with egui on a
thread of its own and our own numbers and charts; ui/docs/egui-fork.md). This note answers the
three questions as far as this machine can, and names what only an instrument or a person at the
display can answer.

Everything was measured on 2026-12-05 on the evaluation machine: an i5-6600K (4 cores), an RTX 5060
Ti, one display of 2560 × 1440 at 500 Hz in HDR (peak 1037.5 nits, SDR white 280), Windows 11, the
machine in use (the Claude app and a browser open). The windows and scripts are in `ui/spike`, the
logs in `research/logs/2026-12-05/`.

## `spike`: the same window both ways

The window of the question (the counter's 512 × 512 frame, a readout, a live chart, 500 frames a
second asked for) was built three times: winit with wgpu 30 and nothing else, egui 0.38 on wgpu 30,
and GPUI 0.2.2 (`ui/spike`; ui/docs/egui-fork.md, What was measured). winit + wgpu and egui hold
the display's rate on Vulkan (499.8 and 499.9 frames a second in windowed runs of 120 s); GPUI
draws with its own Direct3D 11 renderer through DirectComposition and gave 336, with 41 % of its
frames late and the compositor at 0.8 of a core (410 and 10 % without DirectComposition). egui is
chosen, and the window egui will be is the board as the program builds it (`ui/spike/egui-board`,
`thread-numbers`): that is the second of the two windows timed for ten minutes.

Ten minutes each, Vulkan, borderless fullscreen, the display kept on (`spike/ten-minutes.txt`, and
a line a second in `spike/*ten minutes.timeline.tsv`):

| Window | Frames a second | Over 3 ms | p99 | Worst | Seconds under 480 | Key to step, median / p99 | CPU: program / drawing thread |
|---|---|---|---|---|---|---|---|
| winit + wgpu, nothing else | 500.0 | 0.010 % (29 of 299,975) | 2.27 ms | 4.6 ms | 0 of 599 | 4.9 / 5.9 ms | 1.90 / 0.65 cores |
| the egui board, `thread-numbers`, 2560 × 1440 | 499.8 | 0.030 % (90 of 299,884) | 2.27 ms | 47.2 ms | 1 of 599 | 5.2 / 6.0 ms | 1.89 / 0.65 cores |

Both swapchains are `Rgba16Float` in extended linear sRGB (scRGB), with HDR on. The board's egui did
not build once in the ten minutes, every number and chart changing all the while, and egui's answer
to a key came 3.9 ms after it (p99 4.2). The board's one slow second held a single frame of 47 ms,
82 s in; its other late frames fell in the first 20 s.

## `hdr-surface`: an HDR swapchain through wgpu 30 on Windows

**Can the surface be scRGB or HDR10, on Vulkan and on DX12?** Both, on both
(`ui/spike/probe`, `spike/probe.txt`): `Rgba16Float` presents in extended linear sRGB (scRGB),
and `Rgb10a2Unorm` in BT.2100 PQ (HDR10) as well as sRGB; the 8-bit formats only in sRGB. The
program uses scRGB: egui draws into it straight with the fork's linear path and paper white
(option B), Windows composes in it, and nothing has to encode PQ. HDR10 would put PQ encoding in
every shader, egui's included, for no gain this display can show.

**How are the display's peak and Windows' SDR white read?** `wgpu::Surface::display_hdr_info`,
the same on both backends: peak 1037.5 nits, 329.2 at full frame, black 0.0006, SDR white 280 (the
SDR content brightness of Windows' HDR settings), Display P3 primaries, 10 bits a colour, and
whether the display is in HDR now. Paper white is SDR white / 80 in scRGB.

**Does a value of 1000 nits come out as 1000?** On the surface, exactly: the test card
(`ui/spike/egui-hdr`, the kit's colours at every level and white from 80 to 1038 nits) reads back
from the swapchain with 1000 nits as scRGB 12.500 and every pixel of all 113 patches within 0.09 %
of its value, on DX12 and on Vulkan (`spike/egui-hdr-check.txt`). Past the display's peak the
display clips each primary, so a level is held at the peak as a whole colour. By eye, egui's white
and paper white agree and the peak is vivid. **What leaves the display is not measured**: that needs
a photometer on the card's white patches (80 to 1038 nits), which this machine does not have.

## `present-500`: presenting 500 frames a second

**Which present mode and pacing.** Fifo, with `desired_maximum_frame_latency` 1 and the next frame
asked for as soon as one is presented. On DX12 that is already a waitable swapchain: wgpu-hal 30
creates the swapchain with `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`, sets
`SetMaximumFrameLatency` from the frame latency asked, and waits on that object when the next
texture is asked for. Every other mode breaks a rule of the specification: Mailbox draws frames
only to drop them, Immediate tears to show more of them, and FifoRelaxed (Vulkan only) tears when a
frame is late. Variable refresh changes nothing at the display's top rate, which is where the
program draws.

**Windowed and fullscreen, DX12 and Vulkan** (`ui/spike/measure-present.sh`, 60 s each, the counter
at full speed, 40 keys; `spike.tsv`):

| Window | Where | DX12: fps, frames over 3 ms, p99 | Vulkan: fps, frames over 3 ms, p99 |
|---|---|---|---|
| winit + wgpu, nothing else | windowed | 470.8, 2.8 %, 3.25 ms | 493.1, 1.7 %, 3.39 ms |
| winit + wgpu, nothing else | borderless fullscreen | 499.1, 0.04 %, 2.47 ms | 500.0, 0.01 %, 2.27 ms |
| the egui board, as the program builds it | windowed | 481.5, 2.0 %, 3.29 ms | 497.9, 0.9 %, 2.91 ms |
| the egui board, as the program builds it | borderless fullscreen | 498.8, 0.11 %, 2.40 ms | 499.9, 0.02 %, 2.26 ms |

Borderless fullscreen holds the display's rate with almost no late frame, on both backends, with
the board at the display's full size (2560 × 1440, egui's board and our numbers and charts on top).
Windowed, 1 to 3 % of frames are late. Two things change at once and these runs do not tell them
apart: a window that covers the display can be flipped to it without the compositor's copy, and the
programs it covers stop drawing (the other programs' CPU fell from 1.0 to 1.4 cores windowed to 0.45
to 0.55 fullscreen). Vulkan is ahead of DX12 in every pairing. The time from a key to the frame
that shows its step is 4.8 to 5.1 ms in every run, about two and a half frames, of which about one
millisecond is the key's way through Windows to the window.

**How is the time from a key to light measured?** Not yet: the logs hold the time from a key posted
to the window's queue to the frame presented that shows its step. From presented to lit needs a
photodiode on the display, or the display's own latency tool, with a person or a key press the tool
can see.

**The display turns off under a window nobody touches.** The first ten-minute runs, of both
windows, held 500 Hz for five minutes and then presented 64 or 65 frames a second, frames of about
16 ms, to the end (`spike/*ten minutes, display off at 300 s*`): Windows' power plan turns the
display off after 300 s without input, and then paces presents at about 64 a second. The window
kept its focus and was never covered. A program that plays for minutes with nobody at the keys has
to say that the display is in use, as a video player does: `SetThreadExecutionState(ES_CONTINUOUS |
ES_DISPLAY_REQUIRED)` from the window's thread while it plays, released when it stops. It changes no
setting. The spike's harness does so now, and the program will while a universe plays in front of
a person.

**At 60 Hz it draws 60.** With the display set to 60 Hz, both windows, windowed, 60 s each, the
counter at full speed and 40 keys (`spike/present-60hz-batch.txt`, `spike/*display at 60 Hz*`):

| Window | DX12: fps, median frame, p99 | Vulkan: fps, median frame, p99 | Key to step presented, median | Drawing thread | Generations a second |
|---|---|---|---|---|---|
| winit + wgpu, nothing else | 59.9, 16.67 ms, 17.1 ms | 59.8, 16.67 ms, 20.0 ms | 46.1 / 47.4 ms | 0.15 / 0.11 cores | 1.92e14 / 1.91e14 |
| the egui board, as the program builds it | 59.9, 16.68 ms, 18.0 ms | 59.9, 16.66 ms, 18.2 ms | 45.4 / 47.3 ms | 0.13 / 0.09 cores | 1.93e14 / 1.95e14 |

Each window drew a frame a refresh and no more, so frames drawn are frames shown; the drawing
thread fell from 0.65 of a core at 500 Hz to about a tenth, and the universe ran no slower (1.7 to
1.8e14 generations a second at 500 Hz in the ten-minute runs): the session publishes its 507 frames
a second whatever the display takes. The board's egui did not build once. The one slow frame,
117 ms, was in the plain window's third second.

**A key waits for the frame thread, and at 60 Hz that is most of a refresh.** From a key posted to
the frame that shows its step took 45 to 47 ms at 60 Hz, about 2.8 refreshes, against 4.9 ms, about
2.5 refreshes, at 500 Hz. Of the 60 Hz time, 12 to 14 ms passed before the key reached the window
at all (1 ms at 500 Hz): the spike's windows take keys on the thread that draws, and that thread
spends most of each refresh waiting for the swapchain to give it the next texture. A window that
takes input on a thread that never waits for the display (winit's event loop, with the drawing on a
thread of its own) would hand a key to the session as it comes, which matters little at 500 Hz and
a whole refresh at 60.

**How the rate is read.** winit's `MonitorHandle::refresh_rate_millihertz` gives the display's
current rate, and `Window::current_monitor` the display the window is on; the rate is read again
when the window moves (`WindowEvent::Moved`, `ScaleFactorChanged`) or the display changes its mode.
It is the rate in whole hertz, as Windows' display mode holds it: 500,000 at 500 Hz, and 59,000 for
the 60 Hz mode, whose refreshes came 16.67 ms apart (59.97 Hz). The program paces by the
presents, so the rounding changes nothing it draws; where it shows a rate, it shows the one it
measures. Only one display is attached here, so moving between displays of different rates is not
tested.

## Phase 0 is closed

Phase 0's end (ui/spec.html, Phases) is met: the counter has played ten minutes in each of the two
windows, their frame times and swapchain formats are in `research/logs`, and the toolkit is chosen.
`present-500` and `hdr-surface` are closed as answered on this machine (2026-12-05). The three
steps of their research that need an instrument or a second display are work of their own:

* `key-to-light`: the time from a key to light, with a photodiode or the display's own latency
  tool, at 500 and at 60 Hz;
* `rate-move`: a window moved to a display of another rate, once one is attached (`view.pace`
  waits for it, its outcome asking for the move);
* `hdr-photometer`: a photometer on the test card's white patches (`spike-egui-hdr`, 80 to 1038
  nits), to see that 1000 nits in the swapchain is 1000 nits of light.

Three things the measurements ask of the specification: the 3 ms rule of `view.rate` holds in
borderless fullscreen and not windowed (1 to 3 % of a windowed run's frames are late on this
machine while other programs draw on the same display); a universe that plays with nobody at the
keys has to keep the display on; and keys are best taken on a thread that does not wait for the
display, or at 60 Hz each one waits most of a refresh before the session hears of it.
