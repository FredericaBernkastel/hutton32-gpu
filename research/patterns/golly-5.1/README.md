# Patterns from Golly 5.1

Copies of the patterns of Golly 5.1's `Patterns` folder (Windows release, `golly-5.1-win-64bit`) that the paper names, or that the benchmark of rule forms measured ([`circuits-vs-lut-patterns.tsv`](../../logs/2026-12-06/circuits-vs-lut-patterns.tsv), which names them by their path in Golly's folder), at the same paths below `Patterns`. Three were gzipped there and are stored decompressed, as bench-xl reads them (`research/tools/bench_xl_suite.py`): `Self-Rep/Codd/golly-constructor.rle`, `Self-Rep/Banks/Banks-IV-constructor.rle` and `HashLife/Constructions/triple-Snark-wick-extruder.rle`. Every other file is byte for byte Golly's.

The rules they need are in Golly's `Rules` folder. bench-xl itself (`ghl/tests/fixtures/bench_xl.tsv`) reads these patterns from Golly's own folder; the copies here only let the paper link the exact files.
