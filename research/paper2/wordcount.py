"""Word counts of paper.md by section: prose, and everything else (tables, code blocks, display
equations, images). With two files, the second column is the first file's count, for comparison.
Usage (from the repository's root): python research/paper2/wordcount.py paper.md [older.md]

Prose is what a reader reads as sentences: paragraphs, captions and list items. Citation marks and
link syntax do not count; an inline formula counts as one word."""
import io
import re
import sys


def sections(path):
    text = io.open(path, encoding="utf-8").read()
    text = re.split(r"\n\[[^\]]+\]: ", text, maxsplit=1)[0]            # link definitions at the end
    out, name = {}, "Title, Fig. 1, abstract"
    code = False
    for line in text.split("\n"):
        if line.startswith("```"):
            code = not code
            out.setdefault(name, [0, 0])[1] += 0
            continue
        m = re.match(r"## (.*)", line)
        if m and not code:
            name = m.group(1)
            continue
        cell = out.setdefault(name, [0, 0])
        if code or line.startswith("|") or line.startswith("$$") or line.startswith("!["):
            cell[1] += len(line.split())
            continue
        if line.startswith("#"):
            continue
        s = re.sub(r"\[\\\[\d+\\\]\]", "", line)                        # citation marks
        s = re.sub(r"\$[^$]*\$", "X", s)                                # an inline formula is one word
        s = re.sub(r"\[([^\]]*)\](\[[^\]]*\]|\([^)]*\))?", r"\1", s)    # links keep their text
        cell[0] += len(re.findall(r"[^\s|]+", s))
    return out


new = sections(sys.argv[1])
old = sections(sys.argv[2]) if len(sys.argv) > 2 else None
print(f"{'section':44} {'prose':>7} {'other':>7}" + (f" {'prose before':>13}" if old else ""))
for name, (p, o) in new.items():
    print(f"{name[:44]:44} {p:7d} {o:7d}")
tp, to = sum(v[0] for v in new.values()), sum(v[1] for v in new.values())
body = sum(v[0] for k, v in new.items() if not k.startswith(("References", "Appendix", "Acknowledgment")))
print(f"{'total':44} {tp:7d} {to:7d}")
print(f"{'prose without references and appendix':44} {body:7d}")
if old:
    print("\nbefore:")
    for name, (p, o) in old.items():
        print(f"{name[:44]:44} {p:7d} {o:7d}")
    op = sum(v[0] for v in old.values())
    obody = sum(v[0] for k, v in old.items() if not k.startswith(("References", "Appendix", "Acknowledgment")))
    print(f"{'total':44} {op:7d} {sum(v[1] for v in old.values()):7d}")
    print(f"{'prose without references and appendix':44} {obody:7d}")
    print(f"\nprose: {op} -> {tp} ({100 * (tp - op) / op:+.1f} %); without references and appendix: "
          f"{obody} -> {body} ({100 * (body - obody) / obody:+.1f} %)")
