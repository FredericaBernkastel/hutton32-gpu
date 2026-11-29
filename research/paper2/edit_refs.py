"""Add the references verified on 2026-11-29 (Crossref records and wiki pages saved in sources/) to
build_paper.py, drop the preamble's sentence about unrecorded titles (no entry has one), cite the
rule-table wiki where it applies, and refer to the appendix's table from its text."""
import io

D = r"C:\git\rust\hutton32-gpu\research\paper2"


def edit(path, pairs):
    s = io.open(path, encoding="utf-8").read()
    for a, b in pairs:
        assert s.count(a) == 1, (path, a[:70], s.count(a))
        s = s.replace(a, b)
    io.open(path, "w", encoding="utf-8", newline="\n").write(s)


NEW = '''    "gomes": 'C. P. Gomes and B. Selman, "Algorithm portfolios," *Artificial Intelligence*, vol. 126, no. 1–2, pp. 43–62, 2001, doi: 10.1016/S0004-3702(00)00081-3.',
    "huberman": 'B. A. Huberman, R. M. Lukose, and T. Hogg, "An economics approach to hard computational problems," *Science*, vol. 275, no. 5296, pp. 51–54, 1997, doi: 10.1126/science.275.5296.51.',
    "meng": 'J. Meng and K. Skadron, "Performance modeling and automatic ghost zone optimization for iterative stencil loops on GPUs," in *Proc. 23rd Int. Conf. Supercomputing (ICS ’09)*, 2009, pp. 256–265, doi: 10.1145/1542275.1542313.',
    "holewinski": 'J. Holewinski, L.-N. Pouchet, and P. Sadayappan, "High-performance code generation for stencil computations on GPU architectures," in *Proc. 26th ACM Int. Conf. Supercomputing (ICS ’12)*, 2012, pp. 311–320, doi: 10.1145/2304576.2304619.',
    "ulrich": 'E. G. Ulrich, "Exclusive simulation of activity in digital networks," *Commun. ACM*, vol. 12, no. 2, pp. 102–110, 1969, doi: 10.1145/362848.362870.',
    "ruleformat": r'"TheFormat," GollyGang/ruletablerepository wiki, GitHub. [Online]. Available: https://github.com/gollygang/ruletablerepository/wiki/TheFormat',
    "ruletables": r'"TheRules," GollyGang/ruletablerepository wiki, GitHub. [Online]. Available: https://github.com/gollygang/ruletablerepository/wiki/TheRules',
    "jvn29": r'T. Hutton, "JvN29.table," Golly rule table repository. [Online]. Available: http://gollygang.github.io/ruletablerepository/downloads/JvN29.table',
    "nobili32": r'T. Hutton, "Nobili32.table," Golly rule table repository. [Online]. Available: http://gollygang.github.io/ruletablerepository/downloads/Nobili32.table',
}
'''

edit(D + r"\build_paper.py", [
    ("""    "israeli": 'N. Israeli and N. Goldenfeld, "Coarse-graining of cellular automata, emergence, and the predictability of complex systems," *Phys. Rev. E*, vol. 73, no. 2, Art. no. 026203, 2006, doi: 10.1103/PhysRevE.73.026203.',
}
""", """    "israeli": 'N. Israeli and N. Goldenfeld, "Coarse-graining of cellular automata, emergence, and the predictability of complex systems," *Phys. Rev. E*, vol. 73, no. 2, Art. no. 026203, 2006, doi: 10.1103/PhysRevE.73.026203.',
""" + NEW),
    ("""PREAMBLE = ("Sources marked † were read as abstract or secondary summary only. Text in square brackets "
            "describes a source whose exact title was not recorded; those entries must be checked "
            "against the source before submission.")""",
     """PREAMBLE = "Sources marked † were read as abstract or secondary summary only."
"""),
])

edit(D + r"\paper_src.md", [
    ("von Neumann's 29-state automaton [@jvn29] was devised to reproduce itself, and its descendants Nobili32 [@nobili32], Hutton32 [@hutton32] and Hutton32b [@hutton32b] [@ruletables] are the media of",
     "von Neumann's 29-state automaton [@jvn29] was devised to reproduce itself, and its descendants Nobili32 [@nobili32] and Hutton32 [@hutton32], [@ruletables], and Hutton32b [@hutton32b] are the media of"),
    ("Every figure and table of results is rebuilt from the repository.",
     "Every figure and table of results is rebuilt from the repository, with the commands of Table {T:reproduce}."),
])
print("references and text edited")
