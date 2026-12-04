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

Beside the three windows, two crates that measure no frame rate:

| Crate | What it is |
|---|---|
| `egui-bench` (`spike-egui-bench`) | egui alone, no window: the interface built and tessellated at three sizes (ui/docs/egui-fork.md) |
| `egui-hdr` (`spike-egui-hdr`) | HDR option B of ui/docs/egui-fork.md: egui drawing straight into scRGB at paper white, with egui from our fork, [FredericaBernkastel/egui](https://github.com/FredericaBernkastel/egui) branch `hdr-0.38` (egui 0.38.0 + egui's pull request #8703 + `Renderer::set_paper_white`; `Cargo.toml`, `[patch.crates-io]`, for the whole workspace); a grid of the kit's colours at every light level, and white at absolute levels |

    ./target/release/spike-egui-hdr.exe              # the grid, for the eye: Up / Down move paper white, R resets it, S swaps two columns, H holds levels at the peak
    ./target/release/spike-egui-hdr.exe --check      # the grid read back from the surface, every patch beside its meant value

Logs: `research/logs/<date>/spike.tsv` (a line a run, with the window's own CPU, its drawing thread's
and the machine's), `research/logs/<date>/spike/` (a summary a run, and `batch.txt` with every
process's CPU while each window played, from Windows' process counters: `sample.ps1`, `summary_cpu.py`). This folder is a workspace of its own:
the toolkits' dependencies stay out of the library's lock file.
