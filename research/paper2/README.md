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

`check_links.py` reports links whose target is missing, `check_cites.py` (which reads `paper.md` from the current directory) citations without an entry and entries never cited, `lint_paper.py` math that GitHub's Markdown would break and the numbers that the first paper (`old_paper.md`) did not have, and `check_math.py` the abstract's length and the numbering of the display equations. `tex_check.py paper.md out.tex` writes every math span into a TeX file for `pdflatex` to parse; `render_math.py` writes them as a page. What these two produce goes to `render/`, which is not kept in git.

## Editing

`apply_patch.py PATCH.txt` applies a patch of `@@@ REPLACE`, `@@@ BEFORE` and `@@@ RANGE` directives to `paper_src.md` (a paragraph is one line, so the start of a line names it). The patches applied so far are kept as `patch_v3_*.txt`.

## What else is here

The rest records how the source came to be and is not needed for a build: `outline.md`; the drafts before two rounds of edits (`paper_src_before_fill.md`, `paper_src_v2_before_polish.md`); `implementation_before.md`, the state of `implementation.md` before the first design's sections moved into it; and scripts that were run once (`edit_*.py`, `fill_placeholders.py`, `move_old_paper.py`, `refs_to_s10.py`, `check_suite.py`, `check_targets.py`, `list_unlinked.py`).

The figures are drawn by `research/tools/fig_overview.py` and `research/tools/fig_results.py`; Appendix A of the paper gives the commands.
