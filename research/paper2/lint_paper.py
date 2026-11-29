"""Local checks for paper.md: GitHub math rules and numbers that do not occur in the old paper.
Usage: python lint_paper.py new.md old.md"""
import io
import re
import sys

ALLOWED = set("cdot text approx times frac qquad ldots rho gg mu kappa mathrm mapsto left right sim to in "
              "lbrace rbrace iota sum log geq leq "
              # standard Greek letters and operators of the region model (eqs. 7-9)
              "eta gamma varepsilon alpha lambda Omega partial ln le "
              # the Formalization section: sets, logic, brackets, accents
              "mathbb lVert rVert lvert rvert max min ge ne lt gt subseteq supseteq cap varnothing notin "
              "Rightarrow Leftrightarrow leftarrow lor land bigvee perp pm quad arg "
              "lceil rceil lfloor rfloor langle rangle bar overline hat tilde "
              "beta sigma chi tau pi delta nu vartheta".split())


def strip_code(text):
    text = re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"`[^`\n]*`", "``", text)


def main(new, old):
    src = io.open(new, encoding="utf-8").read()
    body = strip_code(src)
    problems = 0
    for no, line in enumerate(body.splitlines(), 1):
        if line.startswith("$$"):
            spans = [line.strip("$")]
        else:
            if line.count("$") % 2:
                print(f"{no}: odd number of $"); problems += 1; continue
            spans = re.findall(r"\$([^$]*)\$", line)
            for m in re.finditer(r"\$([^$]*)\$", line):
                if m.start() > 0 and line[m.start() - 1] in "–-":
                    print(f"{no}: math opened right after a dash"); problems += 1
                if m[1][:1] == " " or m[1][-1:] == " ":
                    print(f"{no}: space inside $ delimiters"); problems += 1
        for sp in spans:
            for mac in re.findall(r"\\([A-Za-z]+)", sp):
                if mac not in ALLOWED:
                    print(f"{no}: macro \\{mac} not in the checked set"); problems += 1
            if re.search(r"\\[^A-Za-z ]", sp):
                print(f"{no}: backslash + punctuation in math: {re.findall(r'\\[^A-Za-z ]', sp)}"); problems += 1
            if "%" in sp:
                print(f"{no}: % in math"); problems += 1
            # an underscore that follows a letter or digit cannot open Markdown emphasis
            if re.search(r"(?<![A-Za-z0-9])_", sp):
                print(f"{no}: underscore not after a letter or digit in math: {re.findall(r'.{0,12}(?<![A-Za-z0-9])_.{0,6}', sp)[:3]}"); problems += 1
            if "](" in sp or "][" in sp or "*" in sp or "|" in sp or "<" in sp or ">" in sp:
                print(f"{no}: Markdown or HTML syntax in math (one of ]( ][ * | < >)"); problems += 1
            if re.search(r"\[\d+\]", sp):
                print(f"{no}: [number] in math reads as a citation"); problems += 1
    print(f"math problems: {problems}")

    # numbers absent from the old paper (digit groups normalised)
    def norm(t):
        t = re.sub(r"(?<=\d)[,   ](?=\d{3}\b)", "", t)
        return t
    oldn = norm(strip_code(io.open(old, encoding="utf-8").read()))
    newn = norm(body)
    nums = set(re.findall(r"\d+(?:\.\d+)?", newn))
    absent = sorted((n for n in nums if not re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", oldn)), key=lambda x: float(x))
    print(f"numbers not in the old paper ({len(absent)}): {' '.join(absent)}")
    for n in absent:
        for no, line in enumerate(newn.splitlines(), 1):
            if re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", line):
                i = re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", line).start()
                print(f"  {n:>10} @{no}: …{line[max(0, i - 60):i + 40]}…")
                break


main(sys.argv[1], sys.argv[2])
