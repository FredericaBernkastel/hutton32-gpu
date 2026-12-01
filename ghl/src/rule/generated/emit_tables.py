"""Emit `tables.rs` and copy `tables/*.netlist`: the gate networks of rule tables beyond the four
canonical rules, which a rule file whose `@TABLE` section is one of these receives.

    python ghl/src/rule/generated/emit_tables.py NETLIST_DIR [RULE_DIR ..]

NETLIST_DIR holds one `<rule>.netlist` per rule, as `ruletable2netlist` writes them (by default the
batch results in research/logs/2026-12-01/circuits/netlists). The rule files are looked up by name in
the RULE_DIRs (default: research/rules, research/rules/golly-3.2 and Golly 5.1's Rules folder). A
rule is taken when its file's first rule section is `@TABLE` (a file whose first section is a
`@TREE` runs on its tree, as in Golly), its network has gates, and it is none of the four canonical
rules, whose circuits are compiled (`emit.py`).

The key of a table is `table_key` of `rule::hutton`: FNV-1a (64 bits) over the section's lines with
comments cut off, surrounding white space trimmed, runs of white space made one space, and empty
lines dropped, joined by `\\n`. A copy of a rule file that differs in comments or spacing gets the
network; one that differs otherwise does not.
"""
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CANONICAL = {"Hutton32", "Hutton32b", "Nobili32", "JvN29"}
DEFAULT_NETLISTS = os.path.join(ROOT, "research", "logs", "2026-12-01", "circuits", "netlists")
DEFAULT_RULES = [os.path.join(ROOT, "research", "rules"), os.path.join(ROOT, "research", "rules", "golly-3.2"), r"C:\Program Files\golly-5.1-win-64bit\Rules"]


def sections(text):
    """(name, body) of every section, as Golly splits a .rule file: a line starting with '@' and an
    upper-case letter starts one."""
    out, name, body = [], None, []
    for line in text.splitlines():
        if re.match(r"@[A-Z]", line):
            if name is not None:
                out.append((name, "\n".join(body)))
            name, body = line.split()[0], []
        elif name is not None:
            body.append(line)
    if name is not None:
        out.append((name, "\n".join(body)))
    return out


def table_key(body):
    lines = []
    for line in body.splitlines():
        line = re.sub(r"\s+", " ", line.split("#")[0].strip())
        if line:
            lines.append(line)
    h = 0xCBF29CE484222325
    for b in "\n".join(lines).encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def gates(path):
    return sum(1 for l in open(path, encoding="utf-8") if "=" in l.split("#")[0])


def main():
    netdir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_NETLISTS
    ruledirs = sys.argv[2:] or DEFAULT_RULES
    outdir = os.path.join(HERE, "tables")
    if os.path.isdir(outdir):
        shutil.rmtree(outdir)
    os.makedirs(outdir)
    rows = []
    for name in sorted(os.listdir(netdir), key=str.lower):
        if not name.endswith(".netlist"):
            continue
        rule = name[: -len(".netlist")]
        if rule in CANONICAL:
            continue
        path = os.path.join(netdir, name)
        if gates(path) == 0:
            print(f"skip {rule}: no gates (the rule leaves every cell as it is)")
            continue
        src = next((os.path.join(d, rule + ".rule") for d in ruledirs if os.path.exists(os.path.join(d, rule + ".rule"))), None)
        if src is None:
            print(f"skip {rule}: no rule file")
            continue
        secs = [s for s in sections(open(src, encoding="utf-8", errors="replace").read()) if s[0] in ("@TABLE", "@TREE")]
        if not secs or secs[0][0] != "@TABLE":
            print(f"skip {rule}: its file runs on a @TREE")
            continue
        shutil.copyfile(path, os.path.join(outdir, name))
        rows.append((rule, table_key(secs[0][1]), name, gates(path), src))
    keys = [r[1] for r in rows]
    assert len(set(keys)) == len(keys), "two tables with one key"
    out = [
        "// The gate networks of rule tables other than the canonical four, keyed by `table_key` of their",
        "// `@TABLE` section; emitted by `emit_tables.py` from the netlists in `tables/`. Do not edit.",
        "",
        "/// `(rule, table_key of its @TABLE section, netlist)`",
        "pub(crate) const TABLE_CIRCUITS: &[(&str, u64, &str)] = &[",
    ]
    for rule, key, name, g, src in rows:
        out.append(f'  ("{rule}", 0x{key:016x}, include_str!("tables/{name}")), // {g} gates')
    out.append("];")
    with open(os.path.join(HERE, "tables.rs"), "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"{len(rows)} networks to tables.rs")
    for rule, key, name, g, src in rows:
        print(f"  {rule:28s} {g:5d} gates  {key:016x}  {src}")


if __name__ == "__main__":
    main()
