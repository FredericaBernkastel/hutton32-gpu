"""Count linked citations [\\[N\\]] and report any bare [N] left in the prose of paper.md."""
import io
import re

s = io.open("paper.md", encoding="utf-8").read()
s = re.sub(r"```.*?```", "", s, flags=re.S)
prose, refs = s.split("## References", 1)
refs_list, rest = refs.split("## Appendix A", 1)
text = prose + "## Appendix A" + rest
linked = re.findall(r"\[\\\[(\d+)\\\]\]", text)
bare = [(m.group(0), text[max(0, m.start() - 40):m.start()]) for m in re.finditer(r"(?<![\\\[])\[(\d+)\](?![\]\[(])", text)
        if not re.match(r"\[\d+\]: ", text[m.start():m.start() + 10])]
defs = re.findall(r"(?m)^\[\\\[(\d+)\\\]\]: (\S+)$", s)
entries = re.findall(r"(?m)^\[(\d+)\] ", refs_list)
print(f"linked citations: {len(linked)} uses of {len(set(linked))} numbers; definitions: {len(defs)} -> {set(u for _, u in defs)}")
print(f"reference entries: {len(entries)}; numbers cited but missing from the list: {sorted(set(linked) - set(entries), key=int)}")
print(f"entries never cited: {sorted(set(entries) - set(linked), key=int)}")
print("bare [N] in prose:", bare[:10])
