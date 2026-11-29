"""Write an HTML page with every paragraph of paper.md that holds math, typeset by MathJax, to see
that each expression parses. A parse error shows as red text (MathJax's merror), and the page
lists the count. Usage: python render_math.py paper.md out.html"""
import html
import io
import re
import sys

s = io.open(sys.argv[1], encoding="utf-8").read()
s = re.sub(r"```.*?```", "", s, flags=re.S)
out = ["<!doctype html><meta charset='utf-8'><title>Math check</title>",
       "<style>body{font:15px/1.5 Georgia,serif;max-width:980px;margin:24px auto;padding:0 16px;background:#fff;color:#111}"
       "h2,h3{font-family:sans-serif}#status{position:sticky;top:0;background:#ffe;padding:6px;border:1px solid #cc9;font-family:sans-serif}</style>",
       "<div id='status'>typesetting…</div>"]
for line in s.splitlines():
    if line.startswith("#"):
        level = len(line) - len(line.lstrip("#"))
        out.append(f"<h{level}>{html.escape(line.lstrip('# '))}</h{level}>")
    elif "$" in line:
        out.append(f"<p>{html.escape(line)}</p>")
out.append("""<script>
window.MathJax = {tex: {inlineMath: [['$', '$']], displayMath: [['$$', '$$']]},
  startup: {pageReady: () => MathJax.startup.defaultPageReady().then(() => {
    const errs = document.querySelectorAll('mjx-merror, [data-mjx-error]');
    const n = document.querySelectorAll('mjx-container').length;
    document.getElementById('status').textContent = n + ' expressions typeset, ' + errs.length + ' errors' +
      (errs.length ? ': ' + Array.from(errs).slice(0, 5).map(e => e.getAttribute('data-mjx-error') || e.textContent).join(' | ') : '');
  })}};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>""")
io.open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(out))
print("written", sys.argv[2])
