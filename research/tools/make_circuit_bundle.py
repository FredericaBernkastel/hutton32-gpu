"""Pack everything a batch run of the rule compiler needs on another (Linux) machine.

    python research/tools/make_circuit_bundle.py [--golly DIR]... [--seeds-from DIR]... [--out DIR] [--no-bin]

Writes to research/out/batch/ (default):

  rulecircuits/                        the bundle, unpacked
    bin/ruletable2netlist              the compiler, a static Linux executable (x86-64)
    bin/ruletable2netlist-v3           the same for CPUs with AVX2 (x86-64-v3); taken when the CPU has it
    rules/                             every rule table known here, one file per rule name
    seeds/                             per rule the smallest circuit known: GHL's own, or one found in a
                                       --seeds-from folder (an earlier batch's results, say); the
                                       starting points for further optimisation
    rules.tsv                          where each table comes from, its size and SHA-256
    run_circuits.py, README.md         the batch runner and how to use it (research/batch/)
  rulecircuits.tar.gz, .sha256         the same as one archive
  rulecircuits-tables.tar.gz           rules/, seeds/ and rules.tsv alone

The rule tables, in this order (the first file of a name is kept): the four of von Neumann's family
that GHL embeds (research/rules/), then every rule file with a table in each --golly folder (default:
Golly 5.1's and the user's Golly 3.2's Rules folders on this machine). A .rule file is kept only if it
has a @TABLE section; rule trees alone cannot be compiled.

The Linux executables are built beforehand by research/batch/build_linux.sh (static, musl).
"""
import argparse
import hashlib
import io
import os
import re
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GOLLY = [r"C:\Program Files\golly-5.1-win-64bit\Rules", r"D:\Program Files\golly-3.2-win\Rules"]
SEEDS = os.path.join(ROOT, "ghl", "src", "rule", "generated")
TARGET = os.path.join(ROOT, "target", "x86_64-unknown-linux-musl")
BINS = {"ruletable2netlist": os.path.join(TARGET, "release", "ruletable2netlist"),
        "ruletable2netlist-v3": os.path.join(ROOT, "target", "linux-v3", "x86_64-unknown-linux-musl", "release", "ruletable2netlist")}
CELLS = {"vonneumann": 5, "moore": 9, "hexagonal": 7, "onedimensional": 3}


def table_of(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    if path.lower().endswith(".rule"):
        if "@TABLE" not in text:
            return None
        text = text[text.index("@TABLE"):].split("\n@", 1)[0]
    return text


def describe(text):
    m = re.search(r"(?m)^\s*n_states\s*:\s*(\d+)", text)
    n = int(m.group(1)) if m else 0
    m = re.search(r"(?m)^\s*neighbo(?:u)?rhood\s*:\s*(\w+)", text)
    nbhd = m.group(1) if m else "?"
    return n, nbhd, n ** CELLS.get(nbhd.lower(), 9) if n else 0


def collect(golly_dirs):
    """[(stem, source path, source label)], one per rule name."""
    sources = [(os.path.join(ROOT, "research", "rules"), "research/rules (GHL's embedded tables)")]
    sources += [(d, d) for d in golly_dirs]
    seen, out = {}, []
    for d, label in sources:
        if not os.path.isdir(d):
            print(f"skipped, not a folder: {d}", file=sys.stderr)
            continue
        # .rule before .table, so that Foo.rule wins over Foo.table in the same folder
        files = sorted(os.listdir(d), key=lambda f: (os.path.splitext(f)[0].lower(), os.path.splitext(f)[1].lower() != ".rule"))
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() not in (".rule", ".table"):
                continue
            path = os.path.join(d, f)
            text = table_of(path)
            if text is None:
                continue
            if stem.lower() in seen:
                prev = seen[stem.lower()]
                if table_of(prev[1]) != text and os.path.splitext(prev[1])[1].lower() == ext.lower():
                    print(f"note: {path} differs from {prev[1]}, which is kept", file=sys.stderr)
                continue
            seen[stem.lower()] = (stem, path, label)
            out.append((stem, path, label))
    return out


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def add_tree(tar, src, arc):
    """The files under src as arc/..., sorted, without owners or times; executables 0755."""
    for base, dirs, files in os.walk(src):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(base, f)
            name = f"{arc}/{os.path.relpath(p, src).replace(os.sep, '/')}"
            info = tar.gettarinfo(p, arcname=name)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            info.mode = 0o755 if name.startswith("rulecircuits/bin/") or name.endswith((".py", ".sh")) else 0o644
            with open(p, "rb") as fh:
                tar.addfile(info, fh)


def gate_count(path):
    """The gates of a netlist: its lines `NAME = OP ...`."""
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if "=" in line.split("#")[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golly", action="append", help="a folder of Golly rule files (repeatable)")
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "out", "batch"))
    ap.add_argument("--no-bin", action="store_true", help="pack without the Linux executables")
    ap.add_argument("--seeds-from", action="append", default=[], help="a folder searched, with its subfolders, for NAME.netlist; each rule's seed is the smallest of those and GHL's own circuit (repeatable)")
    a = ap.parse_args()
    golly = a.golly or GOLLY
    dest = os.path.join(a.out, "rulecircuits")
    shutil.rmtree(dest, ignore_errors=True)
    for sub in ("bin", "rules", "seeds"):
        os.makedirs(os.path.join(dest, sub))

    rules = collect(golly)
    rows = ["rule\tfile\tsource\tstates\tneighbourhood\tneighbourhoods\tseed\tsha256"]
    # the candidates for each rule's seed: GHL's circuits, then every NAME.netlist under the folders given
    found: dict[str, list[str]] = {}
    for f in sorted(os.listdir(SEEDS)):
        if f.endswith(".netlist"):
            found.setdefault(os.path.splitext(f)[0].lower(), []).append(os.path.join(SEEDS, f))
    for d in a.seeds_from:
        if not os.path.isdir(d):
            sys.exit(f"--seeds-from {d}: no such folder")
        for here, _, files in sorted(os.walk(d)):
            for f in sorted(files):
                if f.endswith(".netlist"):
                    found.setdefault(os.path.splitext(f)[0].lower(), []).append(os.path.join(here, f))
    # the smallest (gate lines), the first of equals; a rule computed by no gate needs no seed
    seeds = {}
    for stem, paths in found.items():
        best = min(paths, key=gate_count)
        if gate_count(best) > 0:
            seeds[stem] = best
    n_seeds = 0
    for stem, path, label in rules:
        f = os.path.basename(path)
        shutil.copyfile(path, os.path.join(dest, "rules", f))
        n, nbhd, count = describe(table_of(path))
        seed = seeds.get(stem.lower())
        if seed:
            shutil.copyfile(seed, os.path.join(dest, "seeds", stem + ".netlist"))
            n_seeds += 1
            print(f"seed {stem}: {gate_count(seed)} gates from {os.path.relpath(seed, ROOT)}")
        rows.append(f"{stem}\t{f}\t{label}\t{n}\t{nbhd}\t{count}\t{stem + '.netlist' if seed else ''}\t{sha256(path)}")
    with open(os.path.join(dest, "rules.tsv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(rows) + "\n")

    for f in ("run_circuits.py", "README.md"):
        shutil.copyfile(os.path.join(ROOT, "research", "batch", f), os.path.join(dest, f))
    if not a.no_bin:
        for name, src in BINS.items():
            if not os.path.isfile(src):
                sys.exit(f"missing {src}: run research/batch/build_linux.sh first (or --no-bin)")
            shutil.copyfile(src, os.path.join(dest, "bin", name))
            data = open(src, "rb").read(20)
            assert data[:4] == b"\x7fELF", f"{src} is not a Linux executable"

    # the archives: deterministic (sorted, no owners, no times)
    full = os.path.join(a.out, "rulecircuits.tar.gz")
    with tarfile.open(full, "w:gz", format=tarfile.PAX_FORMAT) as tar:
        add_tree(tar, dest, "rulecircuits")
    with open(full + ".sha256", "w", newline="\n") as fh:
        fh.write(f"{sha256(full)}  rulecircuits.tar.gz\n")
    tables = os.path.join(a.out, "rulecircuits-tables.tar.gz")
    with tarfile.open(tables, "w:gz", format=tarfile.PAX_FORMAT) as tar:
        for sub in ("rules", "seeds"):
            add_tree(tar, os.path.join(dest, sub), f"rulecircuits/{sub}")
        info = tar.gettarinfo(os.path.join(dest, "rules.tsv"), arcname="rulecircuits/rules.tsv")
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = 0
        info.mode = 0o644
        with open(os.path.join(dest, "rules.tsv"), "rb") as fh:
            tar.addfile(info, fh)
    print(f"{len(rules)} rule tables ({n_seeds} with a seed circuit) from {len(golly) + 1} folders")
    print(f"wrote {full} ({os.path.getsize(full) / 1024:.0f} KiB), {tables} ({os.path.getsize(tables) / 1024:.0f} KiB) and {dest}/")


if __name__ == "__main__":
    main()
