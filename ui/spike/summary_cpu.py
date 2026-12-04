"""One line from sample.ps1's file: the spike window's own CPU and every other process's, in cores."""
import sys

rows = []
for line in open(sys.argv[1], encoding="utf-8-sig", errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) == 2:
        try:
            rows.append((f[0], float(f[1].replace(",", "."))))
        except ValueError:
            pass
own = sum(v for n, v in rows if n.startswith("spike-"))
rest = [(n, v) for n, v in rows if not n.startswith("spike-")]
print("process counters while playing, in cores: this program %.2f; all others %.2f: " % (own, sum(v for _, v in rest))
      + ", ".join("%s %.2f" % (n, v) for n, v in rest[:12]))
