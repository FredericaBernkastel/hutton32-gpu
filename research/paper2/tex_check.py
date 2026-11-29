"""Put every math span of paper.md into a LaTeX document, to let TeX itself parse them (amsmath and
amssymb; \\lt and \\gt, which MathJax and KaTeX define, are added). Usage: python tex_check.py paper.md out.tex"""
import io
import re
import sys

s = io.open(sys.argv[1], encoding="utf-8").read()
body = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), s, flags=re.S)
body = re.sub(r"`[^`\n]*`", "``", body)
out = [r"\documentclass[10pt]{article}", r"\usepackage[a4paper,margin=18mm]{geometry}", r"\usepackage{amsmath,amssymb}",
       r"\newcommand{\lt}{<}", r"\newcommand{\gt}{>}", r"\setlength{\parindent}{0pt}", r"\begin{document}", r"\small"]
n = 0
for no, line in enumerate(body.splitlines(), 1):
    if line.startswith("$$"):
        out.append(r"\noindent\texttt{%d:}\[ %s \]" % (no, line.strip("$")))
        n += 1
    else:
        spans = re.findall(r"\$([^$]*)\$", line)
        if spans:
            out.append(r"\noindent\texttt{%d:} " % no + r" \quad ".join("$%s$" % sp for sp in spans) + r"\par\smallskip")
            n += len(spans)
out.append(r"\end{document}")
io.open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(out))
print(n, "math spans written to", sys.argv[2])
