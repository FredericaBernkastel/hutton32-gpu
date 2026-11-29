"""Move the first paper's design and measurements into implementation.md, Section 10.

The old paper.md (as committed) keeps: the overview figure and its caption, Sections III-VII, the
references, Appendices A-C and the link definitions they use. They go, unchanged in content and
numbering, to the end of implementation.md, with headings one level down, so that every
'paper Table N' / 'paper Section N' / 'paper Algorithm N' / 'paper equation (N)' of Sections 1-9
can point at them. Usage: python move_old_paper.py OLD_PAPER IMPLEMENTATION
"""
import io
import re
import sys

old_path, impl_path = sys.argv[1], sys.argv[2]
old = io.open(old_path, encoding="utf-8").read()
impl = io.open(impl_path, encoding="utf-8").read()
assert "## 10. The first design" not in impl, "already moved"

body, defs = old.split("<!-- link targets -->", 1)
lines = body.split("\n")


def find(prefix, start=0):
    for i in range(start, len(lines)):
        if lines[i].startswith(prefix):
            return i
    raise SystemExit(f"not found: {prefix}")


fig = [l for l in lines[:20] if l.startswith("![")]
cap = [l for l in lines[:20] if l.startswith("*GHL at a glance.*")]
assert len(fig) == 1 and len(cap) == 1
s3, s8 = find("## III. "), find("## VIII. ")
refs, appa, end = find("## References"), find("## Appendix A. "), len(lines)
sections = lines[s3:s8]
references = lines[refs + 1:appa]
appendices = lines[appa:end]

out = []
current = None
for l in sections + ["<<REFS>>"] + appendices:
    if l == "<<REFS>>":
        out.append("### References of the first design")
        out.extend(references)
        continue
    m = re.match(r"^## ([IVX]+)\. (.*)$", l)
    if m:
        current = m.group(1)
        out.append(f"### {m.group(1)}. {m.group(2)}")
        continue
    m = re.match(r"^## (Appendix [A-C])\. (.*)$", l)
    if m:
        current = None
        out.append(f"### {m.group(1)}. {m.group(2)}")
        continue
    m = re.match(r"^### ([A-I])\. (.*)$", l)
    if m:
        assert current, l
        out.append(f"#### {current}-{m.group(1)}. {m.group(2)}")
        continue
    out.append(l)
moved = "\n".join(out).strip("\n")

# the link definitions the moved text uses; citations point at the moved reference list
used = set()
for m in re.finditer(r"\[((?:\\[\[\]]|[^\[\]\n])+)\](?:\[((?:[^\[\]\n])+)\])?(?![(:])", moved):
    used.add((m.group(2) or m.group(1)).casefold())
keep = []
for d in defs.strip().splitlines():
    m = re.match(r"^\[(.+?)\]: (\S+)$", d)
    assert m, d
    label, url = m.groups()
    if label.casefold() not in used:
        continue
    if re.fullmatch(r"\\\[\d+\\\]", label):
        url = "#references-of-the-first-design"
    keep.append(f"[{label}]: {url}")
existing = set(re.findall(r"(?m)^\[(.+?)\]: ", impl))
clash = [k for k in keep if re.match(r"^\[(.+?)\]: ", k).group(1) in existing]
assert not clash, clash

intro = """## 10. The first design: cost model, algorithm and measurements

Until 2026-11-29 `paper.md` described the first design of GHL: a cost model of memoized stepping in four measured rates, a memo floor set by it, a positional sweep over tile IDs and a level-synchronous miss path on the GPU, and an engine chosen per region and per universe. Sections 1 to 8 turned that design into the library, and Section 9 records what was built and measured. The paper now describes the algorithm as it stands (a race of the host's recursion, the CPU's tiles and events, and the GPU's active tiles). The first paper's overview figure, its Sections III to VII, its references and its Appendices A to C follow here, unchanged and with their numbering: Sections 1 to 9 cite them as Table N (§10), Section N (§10), Algorithm N (§10) and equation (N) (§10). Its own references to the paper's sections, tables and figures stay within this section.
"""
fig_md = fig[0].replace("](research/figures/ghl_overview.svg)", "](research/figures/ghl_overview.svg)")
block = intro + "\n" + fig_md + "\n\n" + cap[0] + "\n\n" + moved + "\n"

impl = impl.rstrip("\n") + "\n\n" + block + "\n<!-- link targets of Section 10 -->\n" + "\n".join(keep) + "\n"
io.open(impl_path, "w", encoding="utf-8", newline="\n").write(impl)
print(f"moved {len(moved.splitlines())} lines, {len(keep)} link definitions")
