"""Check links of a markdown file: every reference used is defined, every relative target exists,
every #anchor names a heading, every image exists, and no inline link target is left in the prose.
Usage (from the repo root): python check_links.py paper.md"""
import io
import os
import re
import sys
from urllib.parse import unquote

LABEL = r"((?:\\[\[\]]|[^\[\]\n])+)"
text = io.open(sys.argv[1], encoding="utf-8").read()
body = re.sub(r"```.*?```", "", text, flags=re.S)
images = re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", body)
body = re.sub(r"!\[[^\]]*\]\([^)\s]+\)", "", body)
norm = lambda s: " ".join(s.casefold().split())
defs = {norm(l): u for l, u in re.findall(rf"(?m)^\[{LABEL}\]: (\S+)$", body)}
prose = re.sub(rf"(?m)^\[{LABEL}\]: \S+$", "", body)
inline = re.findall(r"\]\(([^)\s]+)\)", prose)
used = []
for m in re.finditer(rf"(?<!\\)\[{LABEL}\](?:\[{LABEL}\])?", prose):
    k = norm(m[2] or m[1])
    if k in defs:
        used.append(k)
undefined = [m for m in re.findall(rf"\]\[{LABEL}\]", prose) if norm(m) not in defs]
slugs = {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in re.findall(r"(?m)^#+ (.+)$", body)}
bad = [u for u in images if not os.path.exists(unquote(u))]
for u in defs.values():
    if u.startswith(("http://", "https://")):
        continue
    if u.startswith("#"):
        if u[1:] not in slugs:
            bad.append(u)
    elif not os.path.exists(unquote(u)):
        bad.append(u)
unused = sorted(set(defs) - set(used))
cites = sum(1 for k in used if defs[k] == "#references")
print(f"{len(defs)} definitions, {len(used)} uses ({cites} citations), {len(images)} images; "
      f"inline targets left: {len(inline)}; undefined labels: {undefined}; broken targets: {bad}; "
      f"unused definitions: {unused}")
