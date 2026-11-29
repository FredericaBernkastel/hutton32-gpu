# Canonical rule tables

Byte-for-byte copies of the tables that define the rules (`paper.md`, Appendix B, for the first two):

| File | Rule | Upstream |
|---|---|---|
| `Hutton32.table` | Hutton32 (Tim Hutton) | http://gollygang.github.io/ruletablerepository/downloads/Hutton32.table |
| `Hutton32b.rule` | Hutton32b | https://raw.githubusercontent.com/FredericaBernkastel/Hutton32-Computer/master/doc/Hutton32b.rule |
| `Nobili32.table` | Nobili32 (Renato Nobili), generated from Golly's built-in Nobili32 | http://gollygang.github.io/ruletablerepository/downloads/Nobili32.table |

The harness reads them as `table:rules/Hutton32.table` and `table:rules/Hutton32b.rule`. This folder also serves as the rule folder for `bgolly` (`-s rules/`) in `tools/time_golly.py` and `tools/head2head.py`; Golly's built-in Hutton32 (`-a JvN`) needs no file.

`Nobili32.table` runs `patterns/Self-Rep/JvN/codon4-auto-retract.rle` (copied from Golly 5.1's `Patterns/Self-Rep/JvN`) in ghl's edge cases; Golly runs the pattern with its built-in Nobili32 (`-a JvN`).
