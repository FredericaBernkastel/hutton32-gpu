Zoomed-out frames with colours (the UI spec's eng-colour, scale.colour): Universe::colours gives
per block of 2^level cells a side its live cells and the mean of their colours in linear light,
RGB9E5, from the quadtree (each node's colour sum kept for the palette until a reclaim), the tiles
of plain cells (each tile's sums, and below a tile's size its blocks' sums, kept while the tile is
not written again) and the GPU's grid (by way of the quadtree, as coverage).

blockbench.txt: examples/blockbench.rs, a view of 2560x1440 blocks centred on the pattern, levels 1
to 10, median of 7 rounds, ms. "kept": frames of a state already shown (a still pattern);
"nothing kept": a new palette every time, as when every tile and node changed. The machine was
loaded by the Claude app's other session building and running the UI (every number about 1.5 to 2
times that of a quiet run earlier the same day, the counts' floor of 0.9 ms at 1.7 to 2.1 ms):
read the columns against each other, not as absolutes.

What it shows:
  - from level 4 up, colours of a state already shown cost what the counts cost (the floor is the
    counts' buffer of 14.7 MB filled with zeros); below, 1.3 to 4 times the counts on dense views,
    which cost 10 to 110 ms there already (lotr1, the soups).
  - nothing kept: the whole universe's colour sums are made once, 16 to 40 ms on plain cells and 33
    to 95 ms in the quadtree for these patterns; a still pattern pays it after a change of palette,
    a running soup on every frame for the tiles that changed.
  - counting by sets of bit-planes (one AND and one population count per set of planes and row,
    then inclusion and exclusion) was tried for a tile's sums and was slower than decoding the live
    cells: the ROM's tiles are sparse. It is not in the code.

The run also found that a quadtree root off the blocks' lattice (a pattern loaded at (-40, 13))
put a node that straddles two blocks wholly into one, in coverage as well; fixed in both.
