"""List file names written as code spans in paper_src.md that are not link texts, with the files of
the repository they could link to."""
import glob
import io
import os
import re
from collections import Counter

ROOT = r"C:\git\rust\hutton32-gpu"
s = io.open(os.path.join(ROOT, "research", "paper2", "paper_src.md"), encoding="utf-8").read()
s = re.sub(r"```.*?```", "", s, flags=re.S)
spans = re.findall(r"(?<!\[)`([^`\n]+\.(?:rle|mc|table|rule|tree|tsv|txt|py|rs))`(?!\])", s)
idx = {}
for p in glob.glob(os.path.join(ROOT, "research", "patterns", "**", "*"), recursive=True):
    if os.path.isfile(p):
        idx.setdefault(os.path.basename(p), []).append(os.path.relpath(p, ROOT).replace(os.sep, "/"))
for k, v in Counter(spans).most_common():
    print(v, k, "->", idx.get(k))
