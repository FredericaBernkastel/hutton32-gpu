"""Macros used by paper.md versus the old paper, and reproduce.sh targets versus Appendix A.
Usage (from the repo root): python check_targets.py old_paper.md"""
import io
import re
import subprocess
import sys

CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
p = io.open("paper.md", encoding="utf-8").read()
old = io.open(sys.argv[1], encoding="utf-8").read()
mac = set(re.findall(r"\\([A-Za-z]+)", CODE.sub("", p)))
oldm = set(re.findall(r"\\([A-Za-z]+)", CODE.sub("", old)))
print("macros:", " ".join(sorted(mac)))
print("macros not used by the old paper:", sorted(mac - oldm))
listed = subprocess.run(["bash", "research/reproduce.sh"], capture_output=True, text=True).stdout
targets = [l.split()[0] for l in listed.splitlines()[1:] if l.strip()]
used = set()
for cmd in re.findall(r"`bash reproduce\.sh ([^`]+)`", p):
    used.update(cmd.split())
print(f"{len(targets)} targets; not in the paper: {sorted(set(targets) - used)}; "
      f"in the paper but not targets: {sorted(used - set(targets))}")
