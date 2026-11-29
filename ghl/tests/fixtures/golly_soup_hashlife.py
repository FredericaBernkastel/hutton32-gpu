"""Golly's HashLife alone on the suite's random soup (soup:2048:1, 4096 generations), timed exactly as
vs_golly.py times a case (its own functions, with the algorithms limited to HashLife): the overview's
row "random soup, against HashLife". The suite's baseline for this case is Golly's fastest, QuickLife.

usage: python ghl/tests/fixtures/golly_soup_hashlife.py
Prints one row as Golly's cache file holds it: case, seconds, configuration, final state.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "vs_golly.py")
code = open(SRC, encoding="utf-8").read()
head, tail = code.rsplit("\nmain()", 1)
assert tail.strip() == "", "vs_golly.py ends with its call of main()"
ns = {"__file__": SRC, "__name__": "vs_golly"}
exec(compile(head, SRC, "exec"), ns)
ns["golly_algos"] = lambda rule: ["HashLife"]
pat = ns["soup"](2048, 1)
t, cfg, fp = ns["golly_case"](pat, "B3/S23", 4096, 600.0, False)
print(f"soup:2048:1\t4096\tB3/S23\t{t!r}\t{cfg}\t" + "\t".join(fp or ("", "", "")))
sys.stdout.flush()
