# The phase-0 spike: one window, three toolkits

The question of the specification's work `spike` (ui/spec.html, Phases): which toolkit holds a
500 Hz frame with the session's 512 × 512 frame, the readout and one live chart on screen, and puts
HDR out. The same window is built three times and measured the same way.

| Crate | Toolkit | Draws with |
|---|---|---|
| `wgpu-raw` (`spike-wgpu`) | winit 0.30 + wgpu 30, nothing else | DX12, three textured quads; text an 8 × 8 bitmap font |
| `egui` (`spike-egui`) | egui 0.38 on egui-winit + egui-wgpu (wgpu 30) | DX12; on HDR, egui in an sRGB layer composited onto scRGB |
| `gpui` (`spike-gpui`) | GPUI 0.2.2 from crates.io, without default features | GPUI's own Direct3D 11 renderer: on Windows GPUI does not run on wgpu |

`common` (`spike-common`) holds what is measured, the same for all three: the counter
(`research/patterns/presets/hutton32b_8bit_counter.rle`, Hutton32b) in a `ghl::live::Session` on
the host's engines at full speed, a 512 × 512 frame, 500 frames a second asked for; then the time
between frames presented, and the time from a `.` key posted to the window's message queue to the
first frame presented with the generation it stepped to.

    cd ui/spike
    cargo build --release
    ./measure.sh                     # about 10 minutes; SECONDS_PLAY=600 for the phase's ten minutes a window
    ./target/release/spike-egui.exe --seconds 30 --keys 10 --present mailbox
    WGPU_BACKEND=vulkan ./target/release/spike-wgpu.exe --seconds 60      # wgpu on Vulkan in place of DX12
    GPUI_DISABLE_DIRECT_COMPOSITION=1 ./target/release/spike-gpui.exe     # a window swapchain in place of DirectComposition
    WGPU_BACKEND=vulkan ./target/release/spike-wgpu.exe --fullscreen --seconds 600   # borderless fullscreen; phase 0's ten minutes
    ./measure-present.sh             # winit + wgpu and the egui board, windowed and fullscreen, DX12 and Vulkan (about 10 minutes)

While a window plays it keeps the display on (`SetThreadExecutionState`): Windows turns the display
off after its idle time with nobody at the keys (300 s here), and then presents at about 64 frames
a second. Beside the three windows, crates that take one question further:

| Crate | What it is |
|---|---|
| `egui-bench` (`spike-egui-bench`) | egui alone, no window: the interface built and tessellated at three sizes (ui/docs/egui-fork.md) |
| `egui-hdr` (`spike-egui-hdr`) | HDR option B of ui/docs/egui-fork.md: egui drawing straight into scRGB at paper white, with egui from our fork, [FredericaBernkastel/egui](https://github.com/FredericaBernkastel/egui) branch `hdr-0.38` (egui 0.38.0 + egui's pull request #8703 + `Renderer::set_paper_white`; `Cargo.toml`, `[patch.crates-io]`, for the whole workspace); a grid of the kit's colours at every light level, and white at absolute levels |
| `egui-board` (`spike-egui-board`) | the main window's board in egui at 500 Hz, five ways (`--ui inline`, `inline-120`, `thread`, `numbers`, `thread-numbers`): egui on the frame's thread or its own, the changing numbers and charts by egui or by our renderer; measured by `measure-board.sh`, logged beside the spike's own in `spike-board.tsv` |
| `probe` (`spike-probe`) | what the surface offers on DX12 and on Vulkan (formats and their colour spaces, present modes, the display's HDR range) and the displays' rates as winit reads them; writes `spike/probe.txt` |
| `view` (`spike-view`) | a view of the display's own size (work `eng-view-full`): sessions with views of 512², 1920 × 1080 and 2560 × 1440 cells (`session`), and GPU-held universes drawn by a shader straight from `Universe::gpu_view`, against the read-back (`gpu`); `spike/view.txt`, `view.tsv` |
| `lost` (`spike-lost`) | a lost graphics device under a universe and a session the GPU holds (work `eng-device-lost`); `spike/lost.txt` |
| `blend` (`spike-blend`) | the generations within one frame averaged (work `eng-time-blend`): the counter at strides of 1 to 64 drawn three ways (`pictures`), and what averaging costs each engine (`cost`); `blend/` |

The board also carries the hologram's passes (work `look-cost`, `egui-board/src/look.rs`): `--look
glow,plates,dust,sparks` or `all`, each pass's GPU time read with timestamps into `look.tsv`;
`--size WxH` sets its window. ui/docs/research.md has what these four found.

    ./target/release/spike-egui-hdr.exe              # the grid, for the eye: Up / Down move paper white, R resets it, S swaps two columns, H holds levels at the peak
    ./target/release/spike-egui-hdr.exe --check      # the grid read back from the surface, every patch beside its meant value
    ./target/release/spike-view.exe session          # about 4 minutes; then: spike-view.exe gpu (about 3)
    ./target/release/spike-lost.exe universe --regime memo   # also: session; --how remove (DX12, where the kernels compile)
    ./target/release/spike-blend.exe pictures        # then: spike-blend.exe cost
    ./measure-look.sh                                # the board with each look pass, 1920x1080 and fullscreen (about 6 minutes)

Logs: `research/logs/<date>/spike.tsv` (a line a run, with the window's own CPU, its drawing thread's
and the machine's), `research/logs/<date>/spike/` (a summary a run, and `batch.txt` with every
process's CPU while each window played, from Windows' process counters: `sample.ps1`, `summary_cpu.py`;
and a line a second of play in `<name>-<present>.timeline.tsv`, with what the window was told: focus,
occlusion). This folder is a workspace of its own:
the toolkits' dependencies stay out of the library's lock file.
