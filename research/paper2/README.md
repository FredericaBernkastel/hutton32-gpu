# The source of `paper.md`

`paper.md` at the repository's root is generated. Its source is `paper_src.md` in this folder; edit that, never `paper.md`.

## Build

From the repository's root (set `PYTHONIOENCODING=utf-8` on Windows):

```
python research/paper2/build_paper.py research/paper2/paper_src.md paper.md
python research/paper2/reflink.py paper.md
```

`build_paper.py` numbers the tables (`**TABLE {T:key}.**`), resolves the citations (`[@key]`) in the order of their first use and writes the reference list from its `REFS` dictionary, which is the bibliography. `reflink.py` turns inline links into reference-style definitions at the end of the file.

## Checks

```
python research/paper2/check_links.py paper.md
python research/paper2/check_cites.py
python research/paper2/lint_paper.py paper.md research/paper2/old_paper.md
python research/paper2/check_math.py paper.md
```

`check_links.py` reports links whose target is missing, `check_cites.py` (which reads `paper.md` from the current directory) citations without an entry and entries never cited, `lint_paper.py` math that GitHub's Markdown would break and the numbers that the first paper (`old_paper.md`) did not have, and `check_math.py` the abstract's length and the numbering of the display equations. `wordcount.py paper.md [older.md]` counts the words of prose per section, beside those of an older build if one is given (a paragraph is one line, so the line counts of a diff say nothing about length). `tex_check.py paper.md out.tex` writes every math span into a TeX file for `pdflatex` to parse; `render_math.py` writes them as a page. What these two produce goes to `render/`, which is not kept in git.

## Editing

`apply_patch.py PATCH.txt` applies a patch of `@@@ REPLACE`, `@@@ BEFORE` and `@@@ RANGE` directives to `paper_src.md` (a paragraph is one line, so the start of a line names it). The patches applied so far are kept as `patch_v3_*.txt`. The round after them (compact prose, the overview merged into the section on the race, the case for circuits over branches and tables) replaced the body wholesale and left the Formalization's equations as they were; `git log -p paper_src.md` shows it.

## What else is here

The rest records how the source came to be and is not needed for a build: `outline.md`; the drafts before two rounds of edits (`paper_src_before_fill.md`, `paper_src_v2_before_polish.md`); `implementation_before.md`, the state of `implementation.md` before the first design's sections moved into it; and scripts that were run once (`edit_*.py`, `fill_placeholders.py`, `move_old_paper.py`, `refs_to_s10.py`, `check_suite.py`, `check_targets.py`, `list_unlinked.py`).

## Figures

The captions in the paper say what a figure shows. Which script draws it, and from which data and logs, is recorded here; Appendix A of the paper gives the commands. Nothing in any figure is drawn by hand. Paths are from the repository's root, logs are in `research/logs/2026-11-29/` unless a folder is given.

| Figure | File in `research/figures/` | Drawn by | From |
|---|---|---|---|
| Fig. 1, GHL at a glance | `ghl_overview.svg` | `research/tools/fig_overview.py`; panel 4 by `research/tools/fig_gpu_tiles.py`; panels 1, 2 and 5 and the cells of panel 3 by `research/tools/ghl_diagram.py` | see below |
| Fig. 2, what the GPU costs | `fig_gpu.svg` | `research/tools/fig_results.py` | `ghl-gpubench.txt`, written by `ghl/examples/gpubench.rs` |
| Fig. 3, the race on one pattern | `fig_race.svg` | `research/tools/fig_overview.py` | `ghl-squares-runlength.tsv`, `ghl-gpubench.txt` and the logs of Figs. 4 and 5 |
| Fig. 4, the suite against Golly | `fig_suite.svg` | `research/tools/fig_results.py` | `ghl-vs-golly-suite.tsv`, `ghl-gpu-vs-golly-suite.tsv`, `ghl-jvn29-vs-golly.tsv`, which also record every final-state comparison |
| Fig. 5, Golly's collection | `fig_collection.svg` | `research/tools/fig_results.py` | `ghl-vs-golly-collection.tsv` |

The data of Fig. 1, panel by panel:

* Panels 1, 2 and 5 and the cells of panel 3 come from the measurement harness's data and logs, with which the data written by GHL's library (`ghl/examples/overview.rs`) agree key by key.
* The quadtree, the memo's requests and tables, the floor windows, the light cone and panel 4's tiles come from `ghl/examples/figdata.rs`, which checks them against the engines' own counters and the GPU's final state against the host's.
* The bandwidths of panel 4's block diagram come from `research/src/cmd_mem.rs` (log `research/logs/2026-11-30/gpu-mem.txt`).
