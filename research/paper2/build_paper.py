"""Build paper.md from paper_src.md: number tables (Roman), resolve [@key] citations in order of
first appearance (IEEE), emit the reference list. Usage: python build_paper.py src out"""
import io
import re
import sys

REFS = {
    "gosper": 'R. W. Gosper, "Exploiting regularities in large cellular spaces," *Physica D*, vol. 10, no. 1–2, pp. 75–80, 1984, doi: 10.1016/0167-2789(84)90251-3.',
    "golly": r'The Golly Gang, Golly 5.1, branch `master`, commit 53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e (2026-11-15); source files [`ghashbase.h`](https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/ghashbase.h), [`ghashbase.cpp`](https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/ghashbase.cpp), [`hlifealgo.cpp`](https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/hlifealgo.cpp), [`ruletable_algo.cpp`](https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/ruletable_algo.cpp), [`jvnalgo.cpp`](https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/gollybase/jvnalgo.cpp). [Online]. Available: https://sourceforge.net/p/golly/code/ci/53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e/tree/',
    "hutton32": r'T. Hutton, "Hutton32.table," Golly rule table repository. [Online]. Available: http://gollygang.github.io/ruletablerepository/downloads/Hutton32.table',
    "hutton32b": r'"Hutton32b.rule," Hutton32-Computer repository. [Online]. Available: https://github.com/FredericaBernkastel/Hutton32-Computer/blob/master/doc/Hutton32b.rule',
    "lifelib": r'A. P. Goucher, "lifelib." [Online]. Available: https://gitlab.com/apgoucher/lifelib',
    "rokicki14": r'T. Rokicki, "lockstep hashlife," golly-test mailing list, 2014. [Online]. Available: https://sourceforge.net/p/golly/mailman/message/32515364/',
    "rokicki18": r'T. Rokicki, "Life algorithms," G4G13, 2018. [Online]. Available: https://www.gathering4gardner.org/g4g13gift/math/RokickiTomas-GiftExchange-LifeAlgorithms-G4G13.pdf',
    "laforest": r'C. E. LaForest, "HashLife on GPU," 2010. [Online]. Available: https://fpgacpu.ca/writings/HashLife-GPU.pdf',
    "golengines": r'das67333, "gol_engines," 2026. [Online]. Available: https://github.com/das67333/gol_engines',
    "fujita": 'T. Fujita, K. Nakano, and Y. Ito, "Fast simulation of Conway\'s Game of Life using bitwise parallel bulk computation on a GPU," *Int. J. Found. Comput. Sci.*, vol. 27, no. 8, pp. 981–1003, 2016, doi: 10.1142/S0129054116500404.',
    "dijkstra": 'J. Dijkstra and J. Brouwer, "Game of Life: How a nerdsnipe led to a fast implementation of game of life," Binary Banter, Jun. 29, 2023. [Online]. Available: https://binary-banter.github.io/game-of-life',
    "frankling": 'ErikFrankling, "auto: How fast can cellular automata go on one gaming GPU?" 2026. [Online]. Available: https://erikfrankling.github.io/auto/',
    "signorini": 'J. Signorini, "How a SIMD machine can implement a complex cellular automata? A case study: von Neumann\'s 29-state cellular automaton," in *Proc. 1989 ACM/IEEE Conf. Supercomputing (Supercomputing ’89)*, 1989, pp. 175–186, doi: 10.1145/76263.76282. †',
    "awad": 'M. A. Awad, S. Ashkiani, S. D. Porumbescu, M. Farach-Colton, and J. D. Owens, "Better GPU hash tables," arXiv:2108.07232, 2021.',
    "junger": 'D. Jünger, R. Kobus, A. Müller, C. Hundt, K. Xu, W. Liu, and B. Schmidt, "WarpCore: A library for fast hash tables on GPUs," in *Proc. IEEE 27th Int. Conf. High Performance Computing, Data, and Analytics (HiPC)*, 2020, pp. 11–20, doi: 10.1109/HiPC50609.2020.00015.',
    "mccoy": 'H. McCoy and P. Pandey, "WarpSpeed: A high-performance library for concurrent GPU hash tables," arXiv:2509.16407, 2025.',
    "polak": 'M. S. H. Polak, D. Troendle, and B. Jang, "Hive hash table: A warp-cooperative, dynamically resizable hash table for GPUs," arXiv:2510.15095, 2025.',
    "jia": 'Z. Jia, M. Maggioni, J. Smith, and D. P. Scarpazza, "Dissecting the NVidia Turing T4 GPU via microbenchmarking," arXiv:1903.07486, 2019.',
    "maczan": 'J. Maczan, "Characterizing WebGPU dispatch overhead for LLM inference across four GPU vendors, three backends, and three browsers," arXiv:2604.02344, 2026.',
    "smoothlife": 'S. Rafler, "Generalization of Conway\'s \'Game of Life\' to a continuous domain – SmoothLife," arXiv:1111.1567, 2011.',
    "lenia": 'B. W.-C. Chan, "Lenia: Biology of artificial life," *Complex Systems*, vol. 28, no. 3, pp. 251–286, 2019, doi: 10.25088/ComplexSystems.28.3.251.',
    "fftjulia": 'rivesunder, "Faster convolutions and cellular automata in Julia with NNlib: 2.7X faster than PyTorch," SortaSota, Sep. 27, 2021. [Online]. Available: https://rivesunder.github.io/SortaSota/2021/09/27/faster_life_julia.html',
    "cudatorch": 'Boris, "Accelerated Game of Life with CUDA / Triton," BorisTheBrave.Com, Sep. 11, 2025. [Online]. Available: https://www.boristhebrave.com/2025/09/11/accelerated-game-of-life-with-cuda-triton/',
    "robison": r'A. D. Robison, "Fast computation of additive cellular automata," *Complex Systems*, vol. 1, 1987. [Online]. Available: https://content.wolfram.com/sites/13/2018/02/01-1-15.pdf',
    "moore": 'C. Moore, "Predicting nonlinear cellular automata quickly by decomposing them into linear ones," *Physica D*, vol. 111, no. 1–4, pp. 27–41, 1998, doi: 10.1016/S0167-2789(97)80003-6.',
    "griffeath": r'D. Griffeath and C. Moore, "Life without Death is P-complete," *Complex Systems*, vol. 10, 1996. [Online]. Available: https://content.wolfram.com/sites/13/2018/02/10-6-3.pdf',
    "rajski": 'J. Rajski and J. Vasudevamurthy, "The testability-preserving concurrent decomposition and factorization of Boolean expressions," *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 11, no. 6, pp. 778–793, Jun. 1992, doi: 10.1109/43.137523.',
    "biham": 'E. Biham, "A fast new DES implementation in software," in *Fast Software Encryption (FSE 1997)*, Lecture Notes in Computer Science. Springer, 1997, pp. 260–272, doi: 10.1007/BFb0052352.',
    "abc": 'R. Brayton and A. Mishchenko, "ABC: An academic industrial-strength verification tool," in *Computer Aided Verification (CAV 2010)*, Lecture Notes in Computer Science. Springer, 2010, pp. 24–40, doi: 10.1007/978-3-642-14295-6_5.',
    "rudell": 'R. L. Rudell and A. Sangiovanni-Vincentelli, "Multiple-valued minimization for PLA optimization," *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 6, no. 5, pp. 727–750, Sep. 1987, doi: 10.1109/TCAD.1987.1270318.',
    "mishchenko": 'A. Mishchenko, R. Brayton, J.-H. R. Jiang, and S. Jang, "Scalable don\'t-care-based logic optimization and resynthesis," *ACM Trans. Reconfigurable Technol. Syst.*, vol. 4, no. 4, pp. 1–23, Dec. 2011, doi: 10.1145/2068716.2068720.',
    "lee": 'S.-Y. Lee, H. Riener, A. Mishchenko, R. K. Brayton, and G. De Micheli, "A simulation-guided paradigm for logic synthesis and verification," *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 41, no. 8, pp. 2573–2586, Aug. 2022, doi: 10.1109/TCAD.2021.3108704.',
    "bryant": 'R. E. Bryant, "Graph-based algorithms for Boolean function manipulation," *IEEE Trans. Comput.*, vol. C-35, no. 8, pp. 677–691, Aug. 1986, doi: 10.1109/TC.1986.1676819.',
    "brace": 'K. S. Brace, R. L. Rudell, and R. E. Bryant, "Efficient implementation of a BDD package," in *Proc. 27th ACM/IEEE Design Automation Conf. (DAC ’90)*, 1990, pp. 40–45, doi: 10.1145/123186.123222.',
    "israeli":'N. Israeli and N. Goldenfeld, "Coarse-graining of cellular automata, emergence, and the predictability of complex systems," *Phys. Rev. E*, vol. 73, no. 2, Art. no. 026203, 2006, doi: 10.1103/PhysRevE.73.026203.',
    "jefferson": 'D. R. Jefferson, "Virtual time," *ACM Trans. Program. Lang. Syst.*, vol. 7, no. 3, pp. 404–425, Jul. 1985, doi: 10.1145/3916.3988.',
    "jones": 'N. D. Jones, "An introduction to partial evaluation," *ACM Comput. Surv.*, vol. 28, no. 3, pp. 480–503, Sep. 1996, doi: 10.1145/243439.243447.',
    "gomes": 'C. P. Gomes and B. Selman, "Algorithm portfolios," *Artificial Intelligence*, vol. 126, no. 1–2, pp. 43–62, 2001, doi: 10.1016/S0004-3702(00)00081-3.',
    "huberman": 'B. A. Huberman, R. M. Lukose, and T. Hogg, "An economics approach to hard computational problems," *Science*, vol. 275, no. 5296, pp. 51–54, 1997, doi: 10.1126/science.275.5296.51.',
    "meng": 'J. Meng and K. Skadron, "Performance modeling and automatic ghost zone optimization for iterative stencil loops on GPUs," in *Proc. 23rd Int. Conf. Supercomputing (ICS ’09)*, 2009, pp. 256–265, doi: 10.1145/1542275.1542313.',
    "holewinski": 'J. Holewinski, L.-N. Pouchet, and P. Sadayappan, "High-performance code generation for stencil computations on GPU architectures," in *Proc. 26th ACM Int. Conf. Supercomputing (ICS ’12)*, 2012, pp. 311–320, doi: 10.1145/2304576.2304619.',
    "ulrich": 'E. G. Ulrich, "Exclusive simulation of activity in digital networks," *Commun. ACM*, vol. 12, no. 2, pp. 102–110, 1969, doi: 10.1145/362848.362870.',
    "ruleformat": r'"TheFormat," GollyGang/ruletablerepository wiki, GitHub. [Online]. Available: https://github.com/gollygang/ruletablerepository/wiki/TheFormat',
    "ruletables": r'"TheRules," GollyGang/ruletablerepository wiki, GitHub. [Online]. Available: https://github.com/gollygang/ruletablerepository/wiki/TheRules',
    "jvn29": r'T. Hutton, "JvN29.table," Golly rule table repository. [Online]. Available: http://gollygang.github.io/ruletablerepository/downloads/JvN29.table',
    "nobili32": r'T. Hutton, "Nobili32.table," Golly rule table repository. [Online]. Available: http://gollygang.github.io/ruletablerepository/downloads/Nobili32.table',
    "yadav": r'R. Yadav, "Why branching is bad on GPUs," *Before GPU Engineering*, part "Inside the Silicon," ch. 8, Jun. 22, 2026. [Online]. Available: https://before-gpu-engineering.github.io/BEFORE-GPU-ENGINEERING/inside-the-silicon/chapter-8.html',
}

PREAMBLE = "Sources marked † were read as abstract or secondary summary only."



def roman(n):
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def cite(n):
    # "[n]" as a link to the reference list; brackets escaped so they stay part of the text
    return f"[\\[{n}\\]](#references)"


def cite_group(nums):
    nums = sorted(set(nums))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append(f"{cite(nums[i])}–{cite(nums[j])}")
        else:
            parts.extend(cite(n) for n in nums[i:j + 1])
        i = j + 1
    return ", ".join(parts)


def main(src, out):
    s = io.open(src, encoding="utf-8").read()
    # tables
    keys = re.findall(r"\*\*TABLE \{T:(\w+)\}\.\*\*", s)
    assert len(keys) == len(set(keys)), "duplicate table key"
    num = {k: roman(i + 1) for i, k in enumerate(keys)}
    used = set(re.findall(r"\{T:(\w+)\}", s))
    missing = used - set(num)
    assert not missing, f"undefined tables: {missing}"
    s = re.sub(r"\{T:(\w+)\}", lambda m: num[m[1]], s)
    # citations, in order of first appearance (the reference list itself comes later)
    order = []
    for grp in re.findall(r"\[(@[^\]]+)\]", s):
        for k in re.findall(r"@(\w+)", grp):
            if k not in order:
                order.append(k)
    unknown = [k for k in order if k not in REFS]
    assert not unknown, f"unknown refs: {unknown}"
    unused = [k for k in REFS if k not in order]
    idx = {k: i + 1 for i, k in enumerate(order)}
    s = re.sub(r"\[(@[^\]]+)\]", lambda m: cite_group([idx[k] for k in re.findall(r"@(\w+)", m[1])]), s)
    reflist = PREAMBLE + "\n\n" + "\n".join(f"[{idx[k]}] {REFS[k]}  " for k in order)
    s = s.replace("{REFERENCES}", reflist.rstrip())
    io.open(out, "w", encoding="utf-8", newline="\n").write(s)
    print(f"{len(keys)} tables: " + ", ".join(f"{k}={num[k]}" for k in keys))
    print(f"{len(order)} references; unused: {unused}")


main(sys.argv[1], sys.argv[2])
