"""GHL's rule-file parsers against Golly's RuleLoader, rule file by rule file.

Every rule file is run from random soups in Golly (`bgolly -a RuleLoader`) and in GHL
(`examples/run.rs --rule FILE --config cpu`), and the final states are compared by fingerprint. A
`@TABLE` rule is also compiled by `ruletable2netlist --raw`, whose own `--golly` check runs the
netlist (and so the parser of `ca-rule`) against Golly. The files are:

* one per point of the format's specification (Golly's Help > File Formats, and the Rule Table
  Repository's TheFormat and NewRuleFormat pages): compact transitions, bound variables, single-state
  outputs, variables inside variables, comments, every neighbourhood with every symmetry Golly
  supports, `@TREE` files and sections, the first of two sections, unknown sections;
* random tables over every pair of neighbourhood and symmetry, with variables, bound variables,
  copied outputs and the compact form;
* the rule files that come with Golly, and those in research/rules.

A rule both programs refuse counts as agreeing. usage:

    python ghl/tests/fixtures/rule_oracle.py [--random N] [--gens G] [--only SUBSTRING] [--no-golly-rules]
"""
import os
import random
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "research", "out", "rule_oracle")
RULES = os.path.join(OUT, "rules")
SOUPS = os.path.join(OUT, "soups")
_WIN = r"C:\Program Files\golly-5.1-win-64bit\bgolly.exe"
BGOLLY = os.environ.get("BGOLLY") or (_WIN if os.path.exists(_WIN) else shutil.which("bgolly") or "bgolly")
GOLLY_RULES = os.path.join(os.path.dirname(BGOLLY), "Rules")


def exe(path):
    return path + ".exe" if os.path.exists(path + ".exe") else path


HARNESS = exe(os.path.join(ROOT, "research", "target", "release", "ca-research"))
RUN = exe(os.path.join(ROOT, "target", "release", "examples", "run"))
COMPILER = exe(os.path.join(ROOT, "target", "release", "ruletable2netlist"))


def opt(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return v
    return default


# ---- rule files -----------------------------------------------------------------------------------

SYMMETRIES = {
    "vonNeumann": ["none", "rotate4", "rotate4reflect", "reflect_horizontal", "permute"],
    "Moore": ["none", "rotate4", "rotate8", "rotate4reflect", "rotate8reflect", "reflect_horizontal", "permute"],
    "hexagonal": ["none", "rotate2", "rotate3", "rotate6", "rotate6reflect", "permute"],
    "oneDimensional": ["none", "reflect", "permute"],
}
CELLS = {"vonNeumann": 5, "Moore": 9, "hexagonal": 7, "oneDimensional": 3}


def head(n, nbhd, sym):
    return f"n_states:{n}\nneighborhood:{nbhd}\nsymmetries:{sym}\n"


def crafted():
    """(name, extension, text): one rule per point of the specification."""
    c = []
    # the two examples of TheFormat
    c.append(("banks1", "table", "# Banks-I\n" + head(2, "vonNeumann", "rotate4reflect") + "111000\n011101\n011111\n"))
    c.append(("signals", "table", head(4, "vonNeumann", "rotate4") + "var a={2,3}\nvar b={2,3}\nvar c={2,3}\na,0,b,1,c,b\n0,1,1,0,0,1\n"))
    # WireWorld as in NewRuleFormat, with every section
    ww = "\n".join(["var " + v + "={0,1,2,3}" for v in "abcdefgh"] + ["var " + v + "={0,2,3}" for v in "ijklmn"])
    c.append(("wire", "rule", "@RULE wire\n\nA 4-state CA created by Brian Silverman.\n\n@TABLE\n" + head(4, "Moore", "rotate8") + ww + "\n1,a,b,c,d,e,f,g,h,2\n2,a,b,c,d,e,f,g,h,3\n3,i,j,k,l,m,n,a,1,1\n3,i,j,k,l,m,1,n,1,1\n3,i,j,k,l,1,m,n,1,1\n3,i,j,k,1,l,m,n,1,1\n\n@NAMES\n0 empty\n1 electron tail\n\n@COLORS\n0  48  48  48   dark gray\n1   0 128 255   light blue 2\n255 0 0  0 0 255   red to blue\n\n@ICONS\ncircles\n"))
    # bound variables: the same variable twice binds; two variables of the same set do not
    c.append(("bound", "table", head(3, "vonNeumann", "none") + "var a={1,2}\nvar b={1,2}\n0,a,a,0,0,1\n0,a,b,0,0,2\n1,a,0,a,0,a\n"))
    # an output variable that appears once among the inputs; a single-state output variable
    c.append(("outputs", "table", head(4, "Moore", "none") + "var a={1,2,3}\nvar one={3}\n0,a,0,0,0,0,0,0,0,a\n0,0,a,0,0,0,0,0,0,one\n"))
    # variables inside later variables, comments after variable declarations and transitions,
    # spaces and tabs around fields, a multi-letter variable name
    c.append(("vars", "table", "# comment line\n" + head(5, "Moore", "rotate4") + "var a={1,2} # two states\nvar bb={a, 3}\nvar c = { bb ,4 }\n\n0, bb ,0,0,0,0,0,0,c ,1  # a transition\n1,\tc,c,0,0,0,0,0,0,\t0\n2,a,0,a,0,0,0,0,0,3\n"))
    # first match wins: a general case after its exception
    c.append(("order", "table", head(3, "Moore", "permute") + "0,1,1,1,0,0,0,0,0,1\n0,1,1,2,0,0,0,0,0,2\n1,1,1,1,1,0,0,0,0,2\nvar x={0,1,2}\n1,x,x,x,x,x,x,x,x,0\n"))
    # every symmetry of every neighbourhood, on a rule that tells the images apart
    for nbhd, syms in SYMMETRIES.items():
        k = CELLS[nbhd]
        for sym in syms:
            fields = ["1", "2"] + ["0"] * (k - 3)
            body = head(3, nbhd, sym) + "0," + ",".join(fields) + ",1\n" + "1," + ",".join(["2"] + ["0"] * (k - 2)) + ",2\n2," + ",".join(["0"] * (k - 1)) + ",0\n"
            c.append((f"sym-{nbhd}-{sym}", "table", body))
    # the compact form with ten states
    c.append(("compact10", "table", head(10, "vonNeumann", "rotate4") + "012349\n100002\n200000\n987654\n"))
    # a tree file, and a tree section; the first of a @TREE and a @TABLE section is used, the first
    # of two sections with the same name, unknown sections are ignored
    tree4 = tree_text(3, 4, lambda v: (v[4] + v[0] + v[3]) % 3 if v[4] or v[0] or v[3] else 0)
    c.append(("tree4", "tree", "# a rule tree\n" + tree4))
    tree8 = tree_text(2, 8, lambda v: 1 if (sum(v[:8]) == 3 or (v[8] and sum(v[:8]) == 2)) else 0)
    c.append(("tree8", "rule", "@RULE tree8\n@TREE\n" + tree8))
    other = head(3, "vonNeumann", "none") + "0,1,0,0,0,2\n2,0,0,0,0,0\n"
    c.append(("treefirst", "rule", "@RULE treefirst\n@TREE\n" + tree4 + "\n@TABLE\n" + other))
    c.append(("tablefirst", "rule", "@RULE tablefirst\n@TABLE\n" + other + "\n@TREE\n" + tree4))
    c.append(("twotables", "rule", "@RULE twotables\n@FOO\nignored\n@TABLE\n" + other + "\n@TABLE\n" + head(3, "vonNeumann", "none") + "0,1,0,0,0,1\n"))
    # documentation that looks like a section, under @RULE
    c.append(("doc", "rule", "@RULE doc\nThe @TABLE below.\n  @TABLE in the text, indented\n@TABLE\n" + other))
    # many states: a Moore table that does not fit a byte table in GHL (a tree there)
    c.append(("many", "table", head(40, "Moore", "rotate8") + "var a={1,2,3,4,5,6,7,8,9,10}\n0,a,0,0,0,0,0,0,0,a\n" + "".join(f"{s},0,0,0,0,0,0,0,0,{(s * 7) % 40}\n" for s in range(1, 40))))
    return c


def tree_text(states, neighbors, f):
    """A rule tree in Golly's order (N, W, E, S, C or NW, NE, SW, SE, N, W, E, S, C)."""
    nodes, memo = [], {}

    def rec(depth, at):
        vars_ = neighbors + 1
        level = vars_ - depth
        row = []
        for s in range(states):
            at.append(s)
            row.append(f(at) if depth + 1 == vars_ else rec(depth + 1, at))
            at.pop()
        key = (level, tuple(row))
        if key not in memo:
            memo[key] = len(nodes)
            nodes.append(key)
        return memo[key]

    rec(0, [])
    lines = [f"num_states={states}", f"num_neighbors={neighbors}", f"num_nodes={len(nodes)}"]
    lines += [" ".join(str(x) for x in (lvl,) + row) for lvl, row in nodes]
    return "\n".join(lines) + "\n"


def random_table(seed):
    rnd = random.Random(seed)
    nbhd = rnd.choice(list(SYMMETRIES))
    sym = rnd.choice(SYMMETRIES[nbhd])
    n = rnd.randint(2, 7)
    k = CELLS[nbhd]
    lines = [f"# random table {seed}", head(n, nbhd, sym).strip()]
    names = []
    for i in range(rnd.randint(0, 5)):
        name = "v" + str(i)
        parts = set()
        while not parts:
            parts = {str(s) for s in range(n) if rnd.random() < 0.5}
        items = sorted(parts)
        if names and rnd.random() < 0.3:
            items.append(rnd.choice(names))
        lines.append(f"var {name}={{{','.join(items)}}}")
        names.append(name)
    # commas may be left out where the table has no variables and at most ten states
    compact = not names and n <= 10
    # the empty neighbourhood stays empty (a B0 rule runs in neither program's HashLife)
    lines.append("0" * (k + 1) if compact and rnd.random() < 0.5 else ",".join(["0"] * (k + 1)))
    for _ in range(rnd.randint(1, 14)):
        fields = []
        for _ in range(k):
            if names and rnd.random() < 0.35:
                fields.append(rnd.choice(names))
            else:
                fields.append(str(rnd.randrange(n)))
        used = [f for f in fields if not f.isdigit()]
        r = rnd.random()
        if used and r < 0.3:
            out = rnd.choice(used)
        else:
            out = str(rnd.randrange(n))
        if compact and rnd.random() < 0.5:
            lines.append("".join(fields) + out)
        else:
            sep = rnd.choice([",", ", ", " ,"])
            lines.append(sep.join(fields + [out]))
    return f"rand{seed:04d}", "table", "\n".join(lines) + "\n"


# ---- running ------------------------------------------------------------------------------------

def states_of(path):
    text = open(path, errors="replace").read()
    m = re.search(r"n_states\s*:\s*(\d+)", text) or re.search(r"num_states\s*=\s*(\d+)", text)
    return int(m.group(1)) if m else 2


def rle_state(v):
    if v == 0:
        return "."
    v -= 1
    return ("" if v < 24 else chr(ord("p") + v // 24 - 1)) + chr(ord("A") + v % 24)


def soup(states, seed, rule, side=40):
    """A random soup of the rule's states, its header naming the rule (Golly runs the rule that a
    pattern names, whatever `-r` says)."""
    os.makedirs(SOUPS, exist_ok=True)
    path = os.path.join(SOUPS, f"soup-{states}-{seed}-{rule}.rle")
    if not os.path.exists(path):
        rnd = random.Random(seed * 1000 + states)
        tokens = []
        for y in range(side):
            tokens += [rle_state(rnd.randrange(1, states)) if rnd.random() < 0.4 else "." for _ in range(side)]
            tokens.append("$" if y + 1 < side else "!")
        with open(path, "w", newline="\n") as f:
            f.write(f"x = {side}, y = {side}, rule = {rule}\n")
            # lines of at most 70 characters, broken between cells: Golly does not join a
            # two-letter state across a line break
            line = ""
            for t in tokens:
                if len(line) + len(t) > 70:
                    f.write(line + "\n")
                    line = ""
                line += t
            f.write(line + "\n")
    return path


def fingerprint(path):
    f = subprocess.run([HARNESS, "fingerprint", "--pattern", path], capture_output=True, text=True, timeout=600)
    m = re.search(r"population (\d+) bbox (\S+) hash (\S+)", f.stdout + f.stderr)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def golly(rule_path, pat, gens):
    name, folder = os.path.splitext(os.path.basename(rule_path))[0], os.path.dirname(rule_path)
    if not rule_path.endswith(".rule"):
        # bgolly reads .rule files only: a bare .table or .tree becomes the section of one
        folder = os.path.join(OUT, "golly-rules")
        os.makedirs(folder, exist_ok=True)
        section = "@TREE" if rule_path.endswith(".tree") else "@TABLE"
        with open(os.path.join(folder, name + ".rule"), "w", newline="\n") as f:
            f.write(f"@RULE {name}\n{section}\n" + open(rule_path, errors="replace").read())
    out = os.path.join(OUT, "golly-out.mc")
    if os.path.exists(out):
        os.remove(out)
    p = subprocess.run([BGOLLY, "-q", "-q", "-a", "RuleLoader", "-s", folder + os.sep, "-r", name, "-m", str(gens), "-o", out, pat], capture_output=True, text=True, timeout=600, errors="replace")
    msg = (p.stdout + p.stderr).strip()
    if p.returncode != 0 or not os.path.exists(out) or "rror" in msg:
        return None, msg[-200:] or f"exit {p.returncode}"
    f = fingerprint(out)
    if f is None:
        # an empty universe: a macrocell file without nodes, which the harness does not take
        body = [l for l in open(out, errors="replace") if l.strip() and not l.startswith(("[M2]", "#"))]
        if not body:
            return ("0", "0x0", "0000000000000000"), ""
    return f, ""


def ghl(rule_path, pat, gens):
    p = subprocess.run([RUN, pat, str(gens), "--rule", rule_path, "--config", "cpu", "--max-runs", "1"], capture_output=True, text=True, timeout=600, errors="replace")
    m = re.search(r"population (\d+) bbox (\S+) hash (\S+)", p.stdout)
    if p.returncode != 0 or not m:
        return None, (p.stdout + p.stderr).strip()[-200:]
    return (m.group(1), m.group(2), m.group(3)), ""


def compiled(rule_path):
    """(Golly's verdict on the compiled netlist, message); `limit` for a table beyond the compiler's
    capacity (its cases after expansion, or ten minutes)."""
    try:
        p = subprocess.run([COMPILER, rule_path, "--raw", "--quiet", "--golly", BGOLLY], capture_output=True, text=True, timeout=600, errors="replace")
    except subprocess.TimeoutExpired:
        return "limit (more than ten minutes)", ""
    out = (p.stdout + p.stderr).strip()
    if p.returncode != 0 and "transitions after expanding" in out:
        return "limit (" + out.split("error: ")[-1][-120:] + ")", ""
    m = re.search(r"golly: (.*)", out)
    if p.returncode != 0:
        return None, out[-200:]
    return (m.group(1) if m else "no golly line"), ""


def main():
    n_random = int(opt("--random", "60"))
    gens = int(opt("--gens", "40"))
    only = opt("--only", None)
    golly_rules = "--no-golly-rules" not in sys.argv
    os.makedirs(RULES, exist_ok=True)
    cases = []
    for name, ext, text in crafted() + [random_table(s) for s in range(n_random)]:
        path = os.path.join(RULES, f"{name}.{ext}")
        with open(path, "w", newline="\n") as f:
            f.write(text)
        cases.append(path)
    if golly_rules:
        for d in (GOLLY_RULES, os.path.join(ROOT, "research", "rules")):
            for f in sorted(os.listdir(d)):
                if f.endswith((".rule", ".table", ".tree")):
                    cases.append(os.path.join(d, f))
    if only:
        cases = [c for c in cases if only in c]
    bad = 0
    for path in cases:
        n = states_of(path)
        rows = []
        agree = True
        for seed in (1, 2):
            pat = soup(n, seed, os.path.splitext(os.path.basename(path))[0])
            g, gm = golly(path, pat, gens)
            h, hm = ghl(path, pat, gens)
            same = g == h
            agree &= same
            rows.append("same" if same else f"DIFFERS golly={g or gm!r} ghl={h or hm!r}")
            if g is None and h is None:
                break
        comp = ""
        text = open(path, errors="replace").read()
        tab, tree = text.find("\n@TABLE"), text.find("\n@TREE")
        # the compiler takes a table: a .table file, or a .rule whose first rule section is @TABLE
        if path.endswith(".table") or (path.endswith(".rule") and tab >= 0 and (tree < 0 or tab < tree)):
            r, msg = compiled(path)
            comp = f" | compiler: {r if r else 'ERROR ' + msg}"
            # a rule Golly runs has to compile, and the netlist has to agree with Golly
            if g is not None and r is None:
                agree = False
        bad += not agree
        print(f"{'ok ' if agree else 'BAD'} {os.path.relpath(path, ROOT)} ({n} states): {' / '.join(rows)}{comp}", flush=True)
    print(f"\n{len(cases) - bad} of {len(cases)} rule files agree with Golly")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
