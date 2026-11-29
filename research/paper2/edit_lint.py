"""Extend lint_paper.py for the Formalization section: more macros of standard TeX (all in MathJax
and KaTeX), and three more rules for math that Markdown could take for its own syntax."""
import io

P = r"C:\git\rust\hutton32-gpu\research\paper2\lint_paper.py"
s = io.open(P, encoding="utf-8").read()


def sub(a, b):
    global s
    assert s.count(a) == 1, (a[:60], s.count(a))
    s = s.replace(a, b)


sub('''              "eta gamma varepsilon alpha lambda Omega partial ln le".split())''',
    '''              "eta gamma varepsilon alpha lambda Omega partial ln le "
              # the Formalization section: sets, logic, brackets, accents
              "mathbb lVert rVert lvert rvert max min ge ne lt gt subseteq supseteq cap varnothing notin "
              "Rightarrow Leftrightarrow leftarrow lor land bigvee perp pm quad arg "
              "lceil rceil lfloor rfloor langle rangle bar overline hat tilde "
              "beta sigma chi tau pi delta nu vartheta".split())''')
sub('''            if "%" in sp:
                print(f"{no}: % in math"); problems += 1''',
    '''            if "%" in sp:
                print(f"{no}: % in math"); problems += 1
            # an underscore that follows a letter or digit cannot open Markdown emphasis
            if re.search(r"(?<![A-Za-z0-9])_", sp):
                print(f"{no}: underscore not after a letter or digit in math: {re.findall(r'.{0,12}(?<![A-Za-z0-9])_.{0,6}', sp)[:3]}"); problems += 1
            if "](" in sp or "][" in sp or "*" in sp or "|" in sp or "<" in sp or ">" in sp:
                print(f"{no}: Markdown or HTML syntax in math (one of ]( ][ * | < >)"); problems += 1
            if re.search(r"\\[\\d+\\]", sp):
                print(f"{no}: [number] in math reads as a citation"); problems += 1''')
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("lint extended")
