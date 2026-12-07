"""A/B batches of examples/run, each build timed exactly as bench-xl times it (`run <pattern> <gens>
--rule R --config C`, the median of the runs that add up to a second, at most five).

Batch `retime` (ab.*, run 2026-12-07 09:01): the cases the 2026-12-07 re-time found slower than
2026-12-01's bench-xl, on three builds:

    wt    the working tree's release run.exe of 04:46 (the binary of the re-time), copied aside
          unchanged; never rebuilt here
    head  HEAD 6dc4ca0 (the committed code without the uncommitted ghl changes)
    1201  39c568a, the commit whose working tree ran 2026-12-01's bench-xl (the baseline the
          re-time was compared against): with `head`, it tells the committed changes since
          2026-12-01 from the uncommitted ones

Cases: the six outliers (roth.mc, Unit-Life-Cell-512x512, reflectors2, p138, mosquito5,
Langtons-Ant) and two von Neumann controls that were flat in the re-time, at 65,536 generations,
in configurations auto and gpu, and roth.mc also with the recursion alone (`--config host`).

Batch `fix` (fix.*): two questions, on the CPU alone (configurations auto and host; no GPU).

  A. Does moving the compiled networks' code out of the kernels it was inlined into give the
     Life-like rules back their time? The 04:46 binary put `step_compiled` into `Win::run_avx2`
     (the recursion's floor, once per base-tile window), whose frame grew past a page into a
     stack probe per call, and changed the single-thread tile kernel. Builds `wt`, `fixed` and
     `head` on five Life cases (roth.mc, Unit-Life-Cell, reflectors2, p138, mosquito5) in auto and
     host, with GHL_GPU_TRACE=1: the duel's "recursion done after X ms" and "joined the other sides
     Y ms" go to fix-trace.tsv.
  B. Does `-C target-cpu=native` make the gate-order pins (the empty `asm!` after each gate of a
     generated network, AVX2 only) unnecessary? Builds `fixed` (today's flags, pins), `nopin`
     (today's flags, no pins), `native` (native, pins) and `native-nopin`, on rules whose pinned
     networks run on the CPU: the 32-state circuits (Hutton32b, Hutton32, Nobili32) and the
     embedded table of Circle, in auto.

    fixed         the working tree with the fix, 2026-12-07 09:42, copied aside
    nopin         the same source with `Lanes::pin` for AVX2 the identity
    native        the same source built with RUSTFLAGS=-C target-cpu=native (Skylake here)
    native-nopin  both
The last three are built in the snapshot worktree C:\\git\\rust\\hutton32-gpu-ab\\snap (the fixed
working tree applied to HEAD) with their own target directories, and copied aside as well; the main
checkout's target is never built with native flags.

Each round visits the batch's (case, configuration) pairs in a shuffled order and runs the case's
builds back to back on each pair, their order rotating from pair to pair and round to round; a
case's time per build is the minimum over the rounds.

Around the timing, as retime.ps1 does: the display is woken and held on and the system kept awake
(SetThreadExecutionState; no power setting changed), the system timer is held at 1 ms
(timeBeginPeriod, after opting out of Windows 11's timer throttling; the request ends with this
process), and the total CPU load is logged once a second.

usage (from anywhere):
    python ab.py build          # retime: worktrees, builds, the copy of the 04:46 binary (no timing)
    python ab.py run            # retime: 5 rounds, about 6-8 minutes
    python ab.py run --rounds 7 --arms wt,head
    python ab.py fix            # fix: 7 rounds, about 12 minutes
    python ab.py fix --part A   # only part A (or B)

Writes, beside this file, per batch (ab.* for retime, fix.* for fix): .tsv (every run),
-summary.tsv (per case and configuration: the minimum of each build and the ratios), .txt (the
log), -load.csv, and for fix fix-trace.tsv (the duel's trace lines of every run).
"""

import ctypes
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from ctypes import wintypes

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
AB_ROOT = os.path.join(os.path.dirname(ROOT), "hutton32-gpu-ab")
PAT = os.path.join(ROOT, "research", "patterns")
RULES = os.path.join(ROOT, "research", "rules") + os.sep
GOLLY = r"C:\Program Files\golly-5.1-win-64bit"
GOLLY_RULES = os.path.join(GOLLY, "Rules") + os.sep
GP = os.path.join(GOLLY, "Patterns")

# the binary of the re-time: the working tree's release build of 2026-12-07 04:46 (local time)
WT_SOURCE = os.path.join(ROOT, "target", "release", "examples", "run.exe")
WT_STAMP = "2026-12-07 04:46"


def aside(name):
    return os.path.join(AB_ROOT, name, "run.exe")


ARMS = {
    "wt": {"commit": "working tree (04:46 build)", "exe": aside("wt-0446")},
    "head": {"commit": "6dc4ca0", "exe": os.path.join(AB_ROOT, "6dc4ca0", "target", "release", "examples", "run.exe")},
    "1201": {"commit": "39c568a", "exe": os.path.join(AB_ROOT, "39c568a", "target", "release", "examples", "run.exe")},
    "fixed": {"commit": "working tree with the fix (09:42)", "exe": aside("fixed")},
    "nopin": {"commit": "fixed, no pins", "exe": aside("nopin")},
    "native": {"commit": "fixed, target-cpu=native", "exe": aside("native")},
    "native-nopin": {"commit": "fixed, native, no pins", "exe": aside("native-nopin")},
}
# the snapshot builds of batch fix, part B, and where they are copied aside
SNAP = os.path.join(AB_ROOT, "snap")
SNAP_BUILDS = {"native": "target-native", "native-nopin": "target-native-nopin", "nopin": "target-nopin"}

GENS = 65536
LIFE = {
    "roth": os.path.join(GP, "HashLife", "Eventful", "roth.mc"),
    "ulc": os.path.join(GP, "Life", "Signal-Circuitry", "Unit-Life-Cell-512x512.rle"),
    "reflectors2": os.path.join(GP, "Life", "Signal-Circuitry", "reflectors2.rle"),
    "p138": os.path.join(GP, "Life", "Oscillators", "p138.rle"),
    "mosquito5": os.path.join(GP, "HashLife", "Eventful", "mosquito5.mc"),
}


def case(pattern, rule, kind, configs, arms=None, part=None):
    return {"pattern": pattern, "rule": rule, "kind": kind, "configs": configs, "arms": arms, "part": part}


BATCHES = {
    "retime": {
        "prefix": "ab",
        "arms": ["wt", "head", "1201"],
        "env": {},
        "rounds": 5,
        "max_seconds": 900.0,
        "cases": [
            case(LIFE["roth"], "B3/S23", "outlier", ["auto", "gpu", "host"]),
            case(LIFE["ulc"], "B3/S23", "outlier", ["auto", "gpu"]),
            case(LIFE["reflectors2"], "B3/S23", "outlier", ["auto", "gpu"]),
            case(LIFE["p138"], "B3/S23", "outlier", ["auto", "gpu"]),
            case(LIFE["mosquito5"], "B3/S23", "outlier", ["auto", "gpu"]),
            case(os.path.join(GP, "Other-Rules", "Langtons-Ant.rle"), "Langtons-Ant", "outlier", ["auto", "gpu"]),
            case(os.path.join(PAT, "presets", "hutton32b_8bit_counter.rle"), "Hutton32b", "control", ["auto", "gpu"]),
            case(os.path.join(GP, "Self-Rep", "JvN", "N-compressed-replicator.rle"), "Nobili32", "control", ["auto", "gpu"]),
        ],
        # the newer build over the older one
        "ratios": [("wt", "head"), ("wt", "1201"), ("head", "1201")],
    },
    "fix": {
        "prefix": "fix",
        "arms": None,
        "env": {"GHL_GPU_TRACE": "1"},
        "rounds": 7,
        "max_seconds": 1200.0,
        "cases": [
            # A: the fix, on the Life cases of the retime batch
            *(case(LIFE[n], "B3/S23", "life", ["auto", "host"], ["wt", "fixed", "head"], "A") for n in ("roth", "ulc", "reflectors2", "p138", "mosquito5")),
            # B: native and the pins, where pinned networks run on the CPU
            case(os.path.join(PAT, "presets", "hutton32b_8bit_counter.rle"), "Hutton32b", "circuit", ["auto"], ["fixed", "nopin", "native", "native-nopin"], "B"),
            case(os.path.join(PAT, "golly-3.2", "Hutton32", "advanced counter v2 (synchronous ver.).rle"), "Hutton32b", "circuit", ["auto"], ["fixed", "nopin", "native", "native-nopin"], "B"),
            case(os.path.join(PAT, "misc", "chaotic.rle"), "Hutton32b", "circuit", ["auto"], ["fixed", "nopin", "native", "native-nopin"], "B"),
            case(os.path.join(PAT, "misc", "squares.rle"), "Hutton32", "circuit", ["auto"], ["fixed", "nopin", "native", "native-nopin"], "B"),
            case(os.path.join(GP, "Self-Rep", "JvN", "Boustrophedon-replicator.rle"), "Hutton32", "circuit", ["auto"], ["fixed", "nopin", "native", "native-nopin"], "B"),
            case(os.path.join(GP, "Self-Rep", "JvN", "N-compressed-replicator.rle"), "Nobili32", "circuit", ["auto"], ["fixed", "nopin", "native", "native-nopin"], "B"),
            case(os.path.join(GP, "Other-Rules", "circle-generator.rle"), "Circle", "table", ["auto"], ["fixed", "nopin", "native", "native-nopin"], "B"),
        ],
        "ratios": [("fixed", "wt"), ("fixed", "head"), ("wt", "head"), ("nopin", "fixed"), ("native", "fixed"), ("native-nopin", "native"), ("native-nopin", "fixed")],
    },
}
TIMEOUT = 120.0


def rule_file(rule):
    """As tests/fixtures/vs_golly.py resolves a rule: its file in research/rules,
    research/rules/golly-3.2 or Golly's Rules folder, else None (B/S notation, built-in)."""
    for d in (RULES, os.path.join(RULES, "golly-3.2") + os.sep, GOLLY_RULES):
        for ext in (".rule", ".table", ".tree"):
            if os.path.exists(os.path.join(d, rule + ext)):
                return os.path.join(d, rule + ext)
    return None


def rule_arg(rule):
    # vs_golly.py passes the file of a rule that has one, except Hutton32 and Hutton32b by name
    f = rule_file(rule)
    return f if f and rule not in ("Hutton32", "Hutton32b") else rule


def stamp(path):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))


# ---------------------------------------------------------------------------------------------
# build


def sh(cmd, cwd=None):
    print("$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        sys.exit(f"failed ({r.returncode}): {' '.join(cmd)}")


def build():
    os.makedirs(AB_ROOT, exist_ok=True)
    # the re-time's binary, frozen aside before anything can rebuild it
    wt = ARMS["wt"]["exe"]
    if not os.path.exists(wt):
        if stamp(WT_SOURCE) != WT_STAMP:
            sys.exit(f"{WT_SOURCE} is of {stamp(WT_SOURCE)}, not {WT_STAMP}: it is no longer the re-time's binary")
        os.makedirs(os.path.dirname(wt), exist_ok=True)
        shutil.copy2(WT_SOURCE, wt)
    print(f"wt   {wt} ({stamp(wt)})", flush=True)
    for arm in ("head", "1201"):
        commit = ARMS[arm]["commit"]
        tree = os.path.join(AB_ROOT, commit)
        if not os.path.exists(os.path.join(tree, "Cargo.toml")):
            sh(["git", "-C", ROOT, "worktree", "add", "--detach", tree, commit])
        sh(["cargo", "build", "--release", "-p", "ghl", "--example", "run", "--target-dir", os.path.join(tree, "target")], cwd=tree)
        print(f"{arm:<4} {ARMS[arm]['exe']} ({stamp(ARMS[arm]['exe'])})", flush=True)


def copy_aside():
    """The snapshot's builds of batch fix copied aside (with their PDBs), so that a rebuild there
    cannot change what is timed."""
    for arm, target in SNAP_BUILDS.items():
        src = os.path.join(SNAP, target, "release", "examples")
        dst = os.path.dirname(ARMS[arm]["exe"])
        os.makedirs(dst, exist_ok=True)
        for f in ("run.exe", "run.pdb"):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        print(f"{arm:<12} {ARMS[arm]['exe']} ({stamp(ARMS[arm]['exe'])})", flush=True)


# ---------------------------------------------------------------------------------------------
# the machine around the timing


class Throttle(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


def timer_ms():
    lo, hi, cur = wintypes.ULONG(), wintypes.ULONG(), wintypes.ULONG()
    ctypes.WinDLL("ntdll").NtQueryTimerResolution(ctypes.byref(lo), ctypes.byref(hi), ctypes.byref(cur))
    return cur.value / 10000.0


def hold_machine():
    """Wake and hold the display, hold the timer at 1 ms; returns a note for the log."""
    k32, u32, winmm = ctypes.WinDLL("kernel32"), ctypes.WinDLL("user32"), ctypes.WinDLL("winmm")
    before = timer_ms()
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    # the pseudo-handle is -1, as an unsigned 64-bit value too big for ctypes' default int argument
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetProcessInformation.restype = wintypes.BOOL
    t = Throttle(1, 4, 0)  # ProcessPowerThrottling = 4; IGNORE_TIMER_RESOLUTION = 4
    opt = bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(t), ctypes.sizeof(t)))
    winmm.timeBeginPeriod(1)
    u32.mouse_event(1, 1, 0, 0, 0)
    u32.mouse_event(1, -1, 0, 0, 0)
    k32.SetThreadExecutionState(wintypes.DWORD(0x80000003))
    time.sleep(3)
    return f"timer {before:g} ms before, {timer_ms():g} ms held (throttling opt-out: {opt}); display held on"


def release_machine():
    ctypes.WinDLL("winmm").timeEndPeriod(1)
    ctypes.WinDLL("kernel32").SetThreadExecutionState(wintypes.DWORD(0x80000000))


class LoadLog(threading.Thread):
    """The total CPU load once a second (GetSystemTimes), to a CSV."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.stop, self.values = path, threading.Event(), []

    @staticmethod
    def times():
        idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        ctypes.WinDLL("kernel32").GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
        v = lambda f: (f.dwHighDateTime << 32) | f.dwLowDateTime  # noqa: E731
        return v(idle), v(kern), v(user)

    def run(self):
        with open(self.path, "w", newline="\n", encoding="utf-8") as f:
            f.write("time,cpu_percent\n")
            a = self.times()
            while not self.stop.wait(1.0):
                b = self.times()
                idle, total = b[0] - a[0], (b[1] - a[1]) + (b[2] - a[2])  # kernel time includes idle
                p = 100.0 * (1.0 - idle / total) if total else 0.0
                self.values.append(p)
                f.write(f"{time.strftime('%H:%M:%S')},{p:.1f}\n")
                f.flush()
                a = b


# ---------------------------------------------------------------------------------------------
# the timing

LINE = re.compile(r"seconds (\S+) runs (\d+) population (\d+) bbox (\S+) hash (\S+) engines (\S*)(.*)")
# the duel's trace (GHL_GPU_TRACE): when the recursion was done, and how long the others took to stop
DONE = re.compile(r"duel: recursion done \((\w+)\) after ([\d.]+) ms")
JOINED = re.compile(r"duel: joined the other sides ([\d.]+) ms")


def run_once(exe, pattern, rule, config, gens=GENS, extra=(), env=None):
    cmd = [exe, pattern, str(gens), "--rule", rule_arg(rule), "--config", config, *extra]
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, errors="replace", env={**os.environ, **(env or {})})
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "wall": TIMEOUT}
    wall = time.perf_counter() - t
    out = p.stdout + p.stderr
    m = LINE.search(p.stdout) or LINE.search(out)
    if p.returncode != 0 or not m or "panicked" in out:
        return {"error": out.strip()[-200:].replace("\t", " ").replace("\n", " | "), "wall": wall}
    r = {"seconds": float(m.group(1)), "runs": int(m.group(2)), "population": m.group(3), "bbox": m.group(4), "hash": m.group(5), "engines": m.group(6) + m.group(7).rstrip(), "wall": wall}
    r["done_ms"] = [float(x.group(2)) for x in DONE.finditer(p.stderr)]
    r["joined_ms"] = [float(x.group(1)) for x in JOINED.finditer(p.stderr)]
    return r


def geomean(xs):
    xs = [x for x in xs if x and x > 0 and math.isfinite(x)]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def arms_of(batch, c, override):
    arms = c["arms"] or batch["arms"]
    return [a for a in arms if a in override] if override else arms


def timing(name, rounds, override, max_seconds, part):
    batch = BATCHES[name]
    cases = [(i, c) for i, c in enumerate(batch["cases"]) if part is None or c["part"] == part]
    used = sorted({a for _, c in cases for a in arms_of(batch, c, override)})
    for a in used:
        if not os.path.exists(ARMS[a]["exe"]):
            sys.exit(f"no binary for {a}: {ARMS[a]['exe']}")
    for _, c in cases:
        if not os.path.exists(c["pattern"]):
            sys.exit(f"no pattern {c['pattern']}")
    pre = os.path.join(HERE, batch["prefix"])
    log = open(pre + ".txt", "w", newline="\n", encoding="utf-8")

    def say(s=""):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    note = hold_machine()
    load = LoadLog(pre + "-load.csv")
    load.start()
    t0 = time.perf_counter()
    rows = []
    pairs = [(i, cfg) for i, c in cases for cfg in c["configs"]]
    try:
        say(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} A/B batch {name} of examples/run; {note}")
        for a in used:
            say(f"  {a:<12} {ARMS[a]['commit']:<34} {ARMS[a]['exe']} ({stamp(ARMS[a]['exe'])})")
        if batch["env"]:
            say(f"  environment: {' '.join(f'{k}={v}' for k, v in batch['env'].items())}")
        say(f"  {rounds} rounds x {len(pairs)} (case, configuration) pairs, {sum(len(arms_of(batch, batch['cases'][i], override)) for i, _ in pairs)} runs a round, {GENS} generations")
        # the GPU's kernels of a rule with a rule file compile when first made: one untimed run of
        # each such rule per build, as vs_golly.py does (only where a configuration has the GPU)
        for i, c in cases:
            if "gpu" in c["configs"] and rule_file(c["rule"]) and c["rule"] not in ("Hutton32", "Hutton32b"):
                for a in arms_of(batch, c, override):
                    r = run_once(ARMS[a]["exe"], c["pattern"], c["rule"], "gpu", 256, ("--max-runs", "1"))
                    say(f"  warmed {a} {c['rule']} ({r['wall']:.1f} s{', ' + r['error'] if 'error' in r else ''})")
        for rnd in range(rounds):
            if time.perf_counter() - t0 > max_seconds:
                say(f"!!! stopped before round {rnd + 1}: {max_seconds:.0f} s passed")
                break
            order = pairs[:]
            random.Random(rnd).shuffle(order)
            for j, (i, cfg) in enumerate(order):
                c = batch["cases"][i]
                arms = arms_of(batch, c, override)
                k = (rnd + j) % len(arms)
                for a in arms[k:] + arms[:k]:
                    r = run_once(ARMS[a]["exe"], c["pattern"], c["rule"], cfg, env=batch["env"])
                    r.update(round=rnd + 1, case=i, config=cfg, arm=a)
                    rows.append(r)
                    s = f"{r['seconds']:10.6f} x{r['runs']}" if "seconds" in r else f"{'failed':>10}   "
                    tr = f"  duel {len(r.get('done_ms', []))}" if r.get("done_ms") else ""
                    say(f"r{rnd + 1} {os.path.basename(c['pattern'])[:34]:<34} {cfg:<4} {a:<12} {s}  wall {r['wall']:6.2f}{tr}  {r.get('engines', r.get('error', ''))}")
            say(f"--- round {rnd + 1} done at {time.perf_counter() - t0:.0f} s")
    finally:
        load.stop.set()
        load.join(timeout=3)
        release_machine()
        with open(pre + ".tsv", "w", newline="\n", encoding="utf-8") as f:
            f.write("round\tpattern\tgenerations\trule\tconfig\tarm\tcommit\tseconds\truns\twall_s\tpopulation\tbbox\thash\tengines\terror\n")
            for r in rows:
                c = batch["cases"][r["case"]]
                f.write("\t".join(str(x) for x in (r["round"], c["pattern"], GENS, c["rule"], r["config"], r["arm"], ARMS[r["arm"]]["commit"], r.get("seconds", ""), r.get("runs", ""), f"{r['wall']:.3f}", r.get("population", ""), r.get("bbox", ""), r.get("hash", ""), r.get("engines", ""), r.get("error", ""))) + "\n")
        if batch["env"].get("GHL_GPU_TRACE"):
            with open(pre + "-trace.tsv", "w", newline="\n", encoding="utf-8") as f:
                f.write("round\tpattern\tconfig\tarm\tseconds\trecursion_done_ms\tjoined_ms\n")
                for r in rows:
                    c = batch["cases"][r["case"]]
                    f.write("\t".join(str(x) for x in (r["round"], c["pattern"], r["config"], r["arm"], r.get("seconds", ""), ",".join(f"{v:.3f}" for v in r.get("done_ms", [])), ",".join(f"{v:.3f}" for v in r.get("joined_ms", [])))) + "\n")

    # per case and configuration: each build's minimum, and the ratios of the builds it ran
    say()
    ratios = {}
    with open(pre + "-summary.tsv", "w", newline="\n", encoding="utf-8") as f:
        f.write("pattern\tgenerations\trule\tkind\tconfig\tbuild\tmin_s\trounds\tjoined_ms_median\trecursion_done_ms_min\tratios\tstate\tengines\n")
        for i, c in cases:
            arms = arms_of(batch, c, override)
            xs = [(x, y) for x, y in batch["ratios"] if x in arms and y in arms]
            for cfg in c["configs"]:
                mins, hashes = {}, set()
                for a in arms:
                    ok = [r for r in rows if r["case"] == i and r["config"] == cfg and r["arm"] == a and "seconds" in r]
                    mins[a] = min((r["seconds"] for r in ok), default=float("nan"))
                    hashes |= {(r["population"], r["bbox"], r["hash"]) for r in ok}
                rs = {(x, y): mins[x] / mins[y] if mins[y] else float("nan") for x, y in xs}
                for xy, v in rs.items():
                    ratios.setdefault((c["kind"], cfg, xy), []).append(v)
                state = "same" if len(hashes) == 1 else ("none" if not hashes else "DIFFERS")
                rtext = " ".join(f"{x}/{y}={v:.3f}" for (x, y), v in rs.items())
                for a in arms:
                    ok = [r for r in rows if r["case"] == i and r["config"] == cfg and r["arm"] == a and "seconds" in r]
                    joined = [v for r in ok for v in r.get("joined_ms", [])]
                    done = [v for r in ok for v in r.get("done_ms", [])]
                    engines = "/".join(sorted({r["engines"] for r in ok}))
                    jm = f"{statistics.median(joined):.3f}" if joined else ""
                    dm = f"{min(done):.3f}" if done else ""
                    f.write(f"{c['pattern']}\t{GENS}\t{c['rule']}\t{c['kind']}\t{cfg}\t{a}\t{mins[a]:.6f}\t{len(ok)}\t{jm}\t{dm}\t{rtext}\t{state}\t{engines}\n")
                say(f"{os.path.basename(c['pattern'])[:34]:<34} {cfg:<4} " + " ".join(f"{a} {mins[a]:.6f}" for a in arms) + f"  {rtext}  {state}")
    say()
    for (kind, cfg, (x, y)), vs in sorted(ratios.items()):
        say(f"geomean {kind:<8} {cfg:<4} {x}/{y} {geomean(vs):.3f}  ({len(vs)} cases)")
    mean = sum(load.values) / len(load.values) if load.values else float("nan")
    say(f"=== done after {time.perf_counter() - t0:.0f} s; timer {timer_ms():g} ms at the end; mean CPU load {mean:.1f} % over {len(load.values)} s")
    log.close()


def main():
    args = sys.argv[1:]
    cmd = args.pop(0) if args else "run"

    def opt(name, default):
        if name in args:
            i = args.index(name)
            v = args[i + 1]
            del args[i : i + 2]
            return v
        return default

    if cmd == "build":
        build()
    elif cmd == "copy-aside":
        copy_aside()
    elif cmd in ("run", "fix"):
        name = "retime" if cmd == "run" else "fix"
        b = BATCHES[name]
        rounds = int(opt("--rounds", str(b["rounds"])))
        arms = opt("--arms", None)
        max_seconds = float(opt("--max-seconds", str(b["max_seconds"])))
        part = opt("--part", None)
        timing(name, rounds, arms.split(",") if arms else None, max_seconds, part)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
