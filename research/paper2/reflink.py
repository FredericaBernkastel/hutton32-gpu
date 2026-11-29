"""Move link targets out of the prose: [text](url) -> [text] (shortcut reference) with a
definition "[text]: url" at the end of the file. A text that links to more than one target
gets explicit labels instead: [text][file name]. Usage: python reflink.py paper.md"""
import io
import re
import sys
from urllib.parse import unquote

LINK = re.compile(r"(?<![!\]\\])\[((?:\\[\[\]]|[^\[\]\n])+)\]\(([^()\s]+(?:\([^()\s]*\)[^()\s]*)*)\)")


def key(label):
    return " ".join(label.casefold().split())


def main(path):
    src = io.open(path, encoding="utf-8").read()
    parts = re.split(r"(```.*?```)", src, flags=re.S)
    # pass 1: which targets does each text point at?
    targets = {}
    for i, part in enumerate(parts):
        if i % 2:
            continue
        for text, url in LINK.findall(part):
            targets.setdefault(key(text), set()).add(url)
    ambiguous = {k for k, v in targets.items() if len(v) > 1}

    defs = {}  # normalised label -> (label as written, url)
    def label_for(text, url):
        if key(text) not in ambiguous:
            return text, True
        base = unquote(url.rstrip("/").split("/")[-1])
        lab, n = base, 2
        while key(lab) in defs and defs[key(lab)][1] != url:
            lab, n = f"{base} {n}", n + 1
        return lab, False

    def rep(m):
        text, url = m[1], m[2]
        lab, shortcut = label_for(text, url)
        prev = defs.get(key(lab))
        assert prev is None or prev[1] == url, (lab, url, prev)
        defs.setdefault(key(lab), (lab, url))
        return f"[{text}]" if shortcut else f"[{text}][{lab}]"

    out = [p if i % 2 else LINK.sub(rep, p) for i, p in enumerate(parts)]
    body = "".join(out).rstrip("\n")
    lines = [f"[{lab}]: {url}" for lab, url in defs.values()]
    io.open(path, "w", encoding="utf-8", newline="\n").write(body + "\n\n<!-- link targets -->\n" + "\n".join(lines) + "\n")
    print(f"{len(defs)} link definitions; ambiguous texts: {sorted(ambiguous)}")


main(sys.argv[1])
