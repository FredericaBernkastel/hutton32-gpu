The generations within a frame (the UI spec's eng-blend, scale.time), counted where plain cells
step them: after each generation the tiles compare their two states over the view and note the
cells that changed (the grid of bytes notes its list of changes); Universe::blend_take turns the
notes into counts for the changed cells: the generations each was live (two states) or the colours
of the states it held weighed by the square roots of their shares (RGB9E5). Up to 64 generations a
frame and 2^24 changes; the recursion and the GPU say they leapt.

blendbench.txt: examples/blendbench.rs, plain cells, a view of 512x512 and of 2560x1440 cells
centred on the pattern, strides of k generations stepped with and without the counting, and the
take after each, median of 7 rounds, ms; the last column the cells that changed a frame. The machine
was loaded by the Claude app's other session (see ../blocks/README.txt).

What it shows:
  - the counter (signals on still wires): a stride of 64 generations 0.06 ms, counted 0.53 to 0.57
    ms (some 8 microseconds a generation for a look at the view's tiles), the take 0.03 ms for the
    381 cells that changed.
  - a Hutton32b soup that has settled: 0.16 ms a generation at 2560x1440 for the look at 900 tiles.
  - busy patterns pay for each changed cell: a Life soup at 2560x1440, 570,000 cells changed in one
    generation, 8 to 11 ms more for the stride and 15 to 22 ms for the take; lotr1 at 2560x1440
    changes 1.4 million cells a generation and has no blend from 16 generations a frame on (more
    than 2^24 changes).
