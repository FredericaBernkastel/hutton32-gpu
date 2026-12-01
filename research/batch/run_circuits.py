#!/usr/bin/env python3
"""Build and optimise a gate network for every rule table in rules/, on all cores, with live stats.

    python3 run_circuits.py [options]            (see --help; the defaults suit the bundle's layout)

Every rule goes through steps, each one run of the compiler `ruletable2netlist`:

  built   the table compiled as built (`--raw`): the size before any optimisation
  seed    an existing circuit from seeds/, checked against the table and emitted (`--from SEED --raw`)
  slice   the optimiser for --slice seconds. The first slice starts from the table, later ones from
          the best network so far (`--from`), every --fresh-every'th from the table again with another
          random seed. A rule stops after --budget seconds of slices, or after --patience slices in a
          row that found no smaller network. Above 2^30 neighbourhoods the compiler proves its networks
          by decision diagrams instead of enumerating; a rule whose diagrams do not fit stays as built
          (the slices then find nothing smaller, and --patience ends them).
  final   the best network checked against the table once more (`--check`; `--golly` adds a soup run
          in Golly)

Scheduling: --cores jobs run at once, each counted as one core, since the optimiser itself runs on
one thread (only the checks and the simplification use more; a heavy rule's job may use
--heavy-threads for those). Every rule gets its next step first; cores still idle then run further
slices of rules that are in their optimisation, in parallel with the running ones, each with its own
random seed (at most --per-rule at once per rule). Their seconds count against the rule's --budget,
so the same work ends sooner.

The state is saved in OUT/state.json after every step, so an interrupted run continues where it left
off: steps that had finished are kept, steps that were running are run again. Results: the best network
of every rule in OUT/results/ (.netlist, .wgsl, .rs), one row per rule in OUT/summary.tsv and
OUT/summary.json, every step's output in OUT/logs/<rule>.log.

Needs Python 3.8 or later and nothing else. On a terminal it shows a live screen (keys: q stop after
the running steps, x stop now, p pause starting steps, up/down or j/k scroll); with --plain, or when
the output is not a terminal (nohup, a pipe), it prints one line per event instead.
"""
import argparse
import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS = os.name == "nt"
CELLS = {"vonneumann": 5, "moore": 9, "hexagonal": 7, "onedimensional": 3}
EXHAUSTIVE_LIMIT = 1 << 30            # the compiler's default --limit: up to this many, every neighbourhood
SAMPLED_WORK = 1 << 23                # what a sampled check costs, in neighbourhoods (about four million plus)
HEAVY_WORK = 1 << 27                  # rules whose check costs more get --heavy-threads threads


# ---- rules ------------------------------------------------------------------------------------------

def table_text(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    if path.lower().endswith(".rule"):
        if "@TABLE" not in text:
            return None
        text = text[text.index("@TABLE"):].split("\n@", 1)[0]
    return text


def discover(rules_dir, seeds_dir):
    """Every rule table in rules_dir: {stem: info}."""
    out = {}
    for f in sorted(os.listdir(rules_dir)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in (".rule", ".table"):
            continue
        path = os.path.join(rules_dir, f)
        text = table_text(path)
        if text is None:
            continue
        m = re.search(r"(?m)^\s*n_states\s*:\s*(\d+)", text)
        n = int(m.group(1)) if m else 0
        m = re.search(r"(?m)^\s*neighbo(?:u)?rhood\s*:\s*(\w+)", text)
        nbhd = m.group(1) if m else "?"
        k = CELLS.get(nbhd.lower(), 9)
        count = n ** k if n else 0
        work = count if count <= EXHAUSTIVE_LIMIT else SAMPLED_WORK
        seed = os.path.join(seeds_dir, stem + ".netlist")
        if stem in out:
            continue                    # Foo.rule and Foo.table: the first (.rule) is kept
        out[stem] = dict(stem=stem, file=f, path=path, states=n, nbhd=nbhd, cells=k, count=count, work=work,
                         heavy=work > HEAVY_WORK, seed=seed if os.path.exists(seed) else None)
    return out


# ---- output of the compiler ---------------------------------------------------------------------------

SUMMARY = re.compile(r"^rule (?P<name>\S+) \| (?P<states>\d+) states \((?P<bits>\d+) bits\), (?P<nbhd>\w+), symmetries (?P<sym>\S+) \| "
                     r"(?P<lines>\d+) transitions, (?P<cases>\d+) with symmetries, (?P<kept>\d+) after simplification \| built: (?P<built>.*?) nodes \| "
                     r"(?P<opt>optimised|not optimised): (?P<nodes>\d+) nodes \((?P<style>\w+)\) \| (?P<gates>\d+) gates \(AND (?P<and>\d+), OR (?P<or>\d+), "
                     r"XOR (?P<xor>\d+), NOT (?P<not>\d+)\), depth (?P<depth>\d+) \| checked on (?P<checked>\d+) neighbourhoods \((?P<ex>all|a sample)\)")
CHECK = re.compile(r"^netlist (?P<file>\S+) \| rule (?P<name>\S+), (?P<states>\d+) states .*?\| (?P<nodes>\d+) nodes \| (?P<gates>\d+) gates \(AND (?P<and>\d+), "
                   r"OR (?P<or>\d+), XOR (?P<xor>\d+), NOT (?P<not>\d+)\), depth (?P<depth>\d+) \| equal to the table on (?P<checked>\d+) neighbourhoods \((?P<ex>all|a sample)\)")
PROGRESS_NODES = re.compile(r"(\d+) -> (\d+) (nodes|gates)")


def parse(stdout):
    """The compiler's report: a dict of the summary or the check line, else None."""
    for line in stdout.splitlines():
        m = SUMMARY.match(line) or CHECK.match(line)
        if m:
            d = {k: (int(v) if v.isdigit() else v) for k, v in m.groupdict().items()}
            d["exhaustive"] = d.pop("ex") == "all"
            return d
    return None


def golly_line(stdout):
    m = re.search(r"(?m)^golly: (.*)$", stdout)
    return m.group(1) if m else ""


# ---- state ------------------------------------------------------------------------------------------

class State:
    def __init__(self, path):
        self.path = path
        self.d = {"rules": {}, "started": time.time(), "runtime": 0.0}
        if os.path.exists(path):
            self.d = json.load(open(path, encoding="utf-8"))

    def rule(self, stem):
        return self.d["rules"].setdefault(stem, {"steps": [], "status": "waiting"})

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.d, f, indent=1)
        os.replace(tmp, self.path)


def next_step(info, r, a, running=()):
    """The next step of a rule, or None when nothing is to start: (kind, slice number or 0).
    `running`: the budgets of the rule's slices that are running now."""
    if r["status"] in ("done", "failed"):
        return None
    kinds = [s["kind"] for s in r["steps"]]
    if "built" not in kinds:
        return ("built", 0)
    if info["seed"] and "seed" not in kinds:
        return ("seed", 0)
    slices = [s for s in r["steps"] if s["kind"] == "slice"]
    best = r.get("best")
    if best and best["gates"] == 0:
        stop = True                     # nothing to optimise: the rule is the identity or a constant
    else:
        spent = sum(s.get("budget", a.slice) for s in slices) + sum(running)
        stale = 0
        for s in reversed(slices):
            if s.get("improved"):
                break
            stale += 1
        stop = spent >= a.budget or (slices and stale >= a.patience)
    if not stop:
        return ("slice", len(slices) + len(running) + 1)
    if running:
        return None                     # the final check waits for the running slices
    if "final" not in kinds:
        return ("final", 0)
    return None


# ---- running the compiler ---------------------------------------------------------------------------

class Job:
    """One step of one rule, running."""

    def __init__(self, info, kind, k, threads, a, spent=0, total=0):
        self.info, self.kind, self.k, self.threads = info, kind, k, threads
        self.stem = info["stem"]
        self.start = time.time()
        self.lines = collections.deque(maxlen=200)
        self.stdout = []
        self.best_now = None
        rule_work = os.path.join(a.out, "work", info["stem"])
        self.dir = os.path.join(rule_work, f"{kind}{k}" if k else kind)
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir, exist_ok=True)
        best_file = os.path.join(a.out, "results", info["stem"] + ".netlist")
        cmd = [a.bin, info["path"], "--threads", str(threads)]
        self.fresh = False
        self.budget = a.slice
        if kind == "built":
            cmd += ["--raw", "--quiet", "--out", os.path.join(self.dir, "out")]
        elif kind == "seed":
            cmd += ["--from", info["seed"], "--raw", "--quiet", "--out", os.path.join(self.dir, "out")]
        elif kind == "final":
            cmd += ["--check", best_file, "--quiet"] + (["--golly", a.golly] if a.golly else [])
        else:
            self.budget = max(1, min(a.slice, a.budget - spent))
            self.total = total
            self.fresh = k == 1 or (a.fresh_every and k % a.fresh_every == 0) or not os.path.exists(best_file)
            cmd += ["--seconds", str(self.budget), "--seed", str(k), "--out", os.path.join(self.dir, "out")]
            if not self.fresh:
                # a copy taken now: the best network may change while this slice runs
                snap = os.path.join(self.dir, "from.netlist")
                shutil.copyfile(best_file, snap)
                cmd += ["--from", snap]
        self.cmd = cmd
        kw = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, bufsize=1, universal_newlines=True,
                  encoding="utf-8", errors="replace")
        if WINDOWS:
            kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            kw["start_new_session"] = True      # a Ctrl-C on the terminal reaches this script alone
        self.p = subprocess.Popen(cmd, **kw)
        self.t_err = threading.Thread(target=self._pump, args=(self.p.stderr, True), daemon=True)
        self.t_out = threading.Thread(target=self._pump, args=(self.p.stdout, False), daemon=True)
        self.t_err.start()
        self.t_out.start()
        self.cpu0 = None
        self.killed = False

    def _pump(self, stream, progress):
        for line in stream:
            line = line.rstrip("\n")
            if progress:
                self.lines.append(line)
                for m in PROGRESS_NODES.finditer(line):
                    v = int(m.group(2))
                    self.best_now = v if self.best_now is None else min(self.best_now, v)
            else:
                self.stdout.append(line)
                self.lines.append(line)

    def done(self):
        return self.p.poll() is not None

    def finish(self):
        self.t_err.join(5)
        self.t_out.join(5)
        return self.p.returncode, "\n".join(self.stdout)

    def kill(self):
        self.killed = True
        if self.p.poll() is None:
            try:
                self.p.terminate()
                self.p.wait(5)
            except Exception:
                self.p.kill()

    def label(self, a):
        if self.kind == "slice":
            return f"slice {self.k}/{self.total} {'fresh' if self.fresh else 'from best'}"
        return self.kind

    def proc_stats(self):
        """CPU (in cores, since the last call) and resident memory in bytes, from /proc; None elsewhere."""
        try:
            with open(f"/proc/{self.p.pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            ticks = int(fields[11]) + int(fields[12])
            with open(f"/proc/{self.p.pid}/status") as f:
                rss = next(int(l.split()[1]) * 1024 for l in f if l.startswith("VmRSS:"))
        except (OSError, StopIteration, IndexError, ValueError):
            return None, None
        now, hz = time.time(), os.sysconf("SC_CLK_TCK")
        cpu = None
        if self.cpu0:
            t0, k0 = self.cpu0
            cpu = (ticks - k0) / hz / max(now - t0, 1e-3)
        self.cpu0 = (now, ticks)
        return cpu, rss


# ---- processes left from an interrupted run -----------------------------------------------------------

def cmdline(pid):
    """The command line of a process (Linux), or None when it is gone or unknown."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return None


def kill_leftover(pid, marker):
    """Stop a compiler that a runner killed without warning (SIGKILL, a crash) left running."""
    if WINDOWS or not pid:
        return False
    cmd = cmdline(pid)
    if not cmd or marker not in cmd:
        return False
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(50):
            if cmdline(pid) is None:
                return True
            time.sleep(0.1)
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    return True


def take_lock(out):
    """One runner per output folder."""
    path = os.path.join(out, "runner.lock")
    if os.path.exists(path):
        try:
            pid = int(open(path).read().split()[0])
        except (OSError, ValueError, IndexError):
            pid = 0
        cmd = cmdline(pid) if pid else None
        if cmd and "run_circuits" in cmd and pid != os.getpid():
            sys.exit(f"another runner (pid {pid}) works in {out}")
    with open(path, "w") as f:
        f.write(f"{os.getpid()}\n")
    return path


# ---- the runner -------------------------------------------------------------------------------------

class Runner:
    def __init__(self, a, rules):
        self.a, self.rules = a, rules
        os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
        os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
        self.state = State(os.path.join(a.out, "state.json"))
        self.events = collections.deque(maxlen=400)
        for stem in a.reset:
            self.state.d["rules"].pop(stem, None)
        for stem in rules:
            r = self.state.rule(stem)
            pids = r.pop("pids", []) + ([r.pop("pid")] if r.get("pid") else [])
            for pid in pids:
                if kill_leftover(pid, os.path.basename(a.bin)):
                    self.event(f"{stem}: stopped the compiler (pid {pid}) left running by an interrupted run")
            if r["status"] == "running":
                r["status"] = "waiting"     # interrupted: its step runs again
            if a.retry_failed and r["status"] == "failed":
                r["status"] = "waiting"
                r["steps"] = [s for s in r["steps"] if s.get("ok", True)]
            if r["status"] == "done":
                # a larger --budget or --patience than last time: the rule gets more slices, then a new final check
                r["status"] = "waiting"
                kept = [s for s in r["steps"] if s["kind"] != "final"]
                if next_step(rules[stem], dict(r, steps=kept), a) == ("slice", sum(1 for s in kept if s["kind"] == "slice") + 1):
                    r["steps"] = kept
                    r.pop("final", None)
                else:
                    r["status"] = "done"
        self.state.save()
        self.jobs = {}                  # job number -> Job
        self.next_id = 0
        self.stopping = False           # no new steps; finish the running ones
        self.paused = False
        self.t0 = time.time()
        self.runtime0 = self.state.d.get("runtime", 0.0)
        self.summary()

    # -- scheduling --
    def threads_for(self, info):
        """Threads the compiler may use (for its checks): a job counts as one core all the same."""
        return max(1, min(self.a.cores, self.a.heavy_threads if info["heavy"] else 1))

    def running(self, stem):
        return [j for j in self.jobs.values() if j.stem == stem]

    def spent(self, r, run):
        return sum(s.get("budget", self.a.slice) for s in r["steps"] if s["kind"] == "slice") + sum(j.budget for j in run if j.kind == "slice")

    def start(self, info, r, step, run):
        spent = self.spent(r, run)
        done = sum(1 for s in r["steps"] if s["kind"] == "slice")
        total = done + len([j for j in run if j.kind == "slice"]) + max(1, -(-(self.a.budget - spent) // self.a.slice))
        need = self.threads_for(info)
        try:
            job = Job(info, step[0], step[1], need, self.a, spent, total)
        except OSError as e:
            self.fail(info["stem"], f"cannot start {self.a.bin}: {e}")
            return False
        self.next_id += 1
        self.jobs[self.next_id] = job
        r["status"] = "running"
        r.setdefault("pids", []).append(job.p.pid)
        extra = f", beside {len(run)} more" if run else ""
        self.event(f"{info['stem']}: {job.label(self.a)} started ({need} thread{'s' if need > 1 else ''}{extra})")
        self.state.save()
        return True

    def launch(self):
        if self.stopping or self.paused:
            return
        free = self.a.cores - len(self.jobs)
        order = sorted(self.rules.values(), key=lambda i: (not i["heavy"], -i["work"], i["stem"]))
        # every rule that runs nothing gets its next step
        for info in order:
            stem = info["stem"]
            if self.running(stem):
                continue
            r = self.state.rule(stem)
            step = next_step(info, r, self.a)
            if step is None:
                if r["status"] not in ("done", "failed"):
                    r["status"] = "done"
                    self.state.save()
                    self.summary()
                continue
            if free <= 0:
                continue
            if self.start(info, r, step, []):
                free -= 1
        # cores still idle: further slices of the rules in their optimisation, one more per rule a round
        per_rule = self.a.per_rule or self.a.cores
        while free > 0:
            started = False
            for info in order:
                if free <= 0:
                    break
                stem = info["stem"]
                run = self.running(stem)
                r = self.state.rule(stem)
                if not run or r["status"] != "running" or any(j.kind != "slice" for j in run) or len(run) >= per_rule:
                    continue
                if self.a.budget - self.spent(r, run) < max(1, self.a.slice // 2):
                    continue                # not worth a short slice
                step = next_step(info, r, self.a, [j.budget for j in run])
                if not step or step[0] != "slice":
                    continue
                if self.start(info, r, step, run):
                    free -= 1
                    started = True
            if not started:
                break

    def fail(self, stem, msg):
        r = self.state.rule(stem)
        for job in self.running(stem):
            job.kill()
        r["status"] = "failed"
        r["error"] = msg
        self.event(f"{stem}: FAILED: {msg}")
        self.state.save()
        self.summary()

    def reap(self):
        for jid, job in list(self.jobs.items()):
            if not job.done():
                continue
            del self.jobs[jid]
            stem = job.stem
            code, out = job.finish()
            seconds = time.time() - job.start
            info, r = self.rules[stem], self.state.rule(stem)
            if job.p.pid in r.get("pids", []):
                r["pids"].remove(job.p.pid)
            others = bool(self.running(stem))
            with open(os.path.join(self.a.out, "logs", stem + ".log"), "a", encoding="utf-8", newline="\n") as log:
                log.write(f"==== {time.strftime('%Y-%m-%d %H:%M:%S')} {job.label(self.a)}, {seconds:.0f} s, exit {code}\n$ {' '.join(job.cmd)}\n")
                log.write("\n".join(job.lines) + "\n")
            # stopped by this runner, or by a signal meant to stop the run (Ctrl-C, SIGTERM, a closed
            # terminal): it runs again next time
            if job.killed or self.stopping or code in (-2, -15, -1, 130, 143, 129):
                if r["status"] != "failed":
                    r["status"] = "running" if others else "waiting"
                self.event(f"{stem}: {job.label(self.a)} interrupted (exit {code}); it runs again next time")
                continue
            if code in (-9, 137):
                r["steps"].append({"kind": job.kind, "k": job.k, "seconds": round(seconds, 1), "ok": False})
                self.fail(stem, f"{job.kind} killed (signal 9): out of memory? --retry-failed runs it again")
                continue
            rep = parse(out)
            step = {"kind": job.kind, "k": job.k, "seconds": round(seconds, 1), "ok": code == 0 and rep is not None}
            if job.kind == "slice":
                step["budget"] = job.budget
                step["fresh"] = job.fresh
            if not step["ok"]:
                tail = " / ".join(l for l in list(job.lines)[-3:] if l.strip())
                if job.kind == "seed":
                    step["error"] = tail
                    r["steps"].append(step)     # a seed that fails its check is not used; the rule goes on
                    r["status"] = "running" if others else "waiting"
                    self.event(f"{stem}: seed not used: {tail}")
                    self.state.save()
                    continue
                r["steps"].append(step)
                self.fail(stem, f"{job.kind} exited {code}: {tail}")
                continue
            for key in ("gates", "depth", "nodes", "and", "or", "xor", "not", "checked", "exhaustive"):
                step[key] = rep.get(key)
            if job.kind == "built":
                for key in ("lines", "cases", "kept", "sym", "states", "nbhd"):
                    r[key] = rep.get(key)
                r["built"] = {k: step[k] for k in ("gates", "depth", "and", "or", "xor", "not")}
            if job.kind in ("built", "seed", "slice"):
                outdir = os.path.join(job.dir, "out")
                files = [f for f in os.listdir(outdir) if f.endswith(".netlist")] if os.path.isdir(outdir) else []
                if len(files) != 1:
                    r["steps"].append(dict(step, ok=False))
                    self.fail(stem, f"{job.kind}: {len(files)} netlists written")
                    continue
                self.offer(stem, r, step, os.path.join(outdir, files[0]), job.kind + (f" {job.k}" + (" fresh" if job.fresh else "") if job.k else ""))
            elif job.kind == "final":
                r["final"] = {"checked": step["checked"], "exhaustive": step["exhaustive"], "golly": golly_line(out)}
                ok = rep["gates"] == r["best"]["gates"]
                if not ok:
                    r["steps"].append(dict(step, ok=False))
                    self.fail(stem, "final: the network checked is not the best one")
                    continue
            r["steps"].append(step)
            r["status"] = "running" if others else "waiting"
            self.event(f"{stem}: {job.label(self.a)} done in {seconds:.0f} s, {step['gates']} gates" + (" (new best)" if step.get("improved") else ""))
            self.state.save()
            self.summary()

    def offer(self, stem, r, step, netlist, how):
        """Keep a network as the rule's best if it has fewer gates (at equal gates, less depth)."""
        best = r.get("best")
        better = best is None or (step["gates"], step["depth"]) < (best["gates"], best["depth"])
        step["improved"] = bool(better and best is not None and step["gates"] < best["gates"])
        if not better:
            return
        res = os.path.join(self.a.out, "results")
        for ext in (".wgsl", ".rs", ".netlist"):        # the netlist last: a slice starting now copies it
            dst = os.path.join(res, stem + ext)
            shutil.copyfile(netlist[:-len(".netlist")] + ext, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        r["best"] = {k: step[k] for k in ("gates", "depth", "and", "or", "xor", "not")}
        r["best"]["from"] = how

    # -- reporting --
    def event(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        self.events.append(line)
        if self.a.plain:
            print(line, flush=True)

    def summary(self):
        cols = ["rule", "file", "states", "neighbourhood", "neighbourhoods", "transitions", "after_simplification", "symmetries",
                "built_gates", "built_depth", "seed_gates", "best_gates", "best_and", "best_or", "best_xor", "best_not", "best_depth",
                "best_from", "slices", "optimiser_seconds", "checked", "exhaustive", "golly", "status", "error"]
        rows = []
        for stem, info in sorted(self.rules.items()):
            r = self.state.rule(stem)
            built, best = r.get("built") or {}, r.get("best") or {}
            seed = next((s for s in r["steps"] if s["kind"] == "seed" and s.get("ok")), {})
            slices = [s for s in r["steps"] if s["kind"] == "slice"]
            fin = r.get("final") or {}
            rows.append(dict(rule=stem, file=info["file"], states=info["states"], neighbourhood=info["nbhd"], neighbourhoods=info["count"],
                             transitions=r.get("lines", ""), after_simplification=r.get("kept", ""), symmetries=r.get("sym", ""),
                             built_gates=built.get("gates", ""), built_depth=built.get("depth", ""), seed_gates=seed.get("gates", ""),
                             best_gates=best.get("gates", ""), best_and=best.get("and", ""), best_or=best.get("or", ""), best_xor=best.get("xor", ""),
                             best_not=best.get("not", ""), best_depth=best.get("depth", ""), best_from=best.get("from", ""), slices=len(slices),
                             optimiser_seconds=round(sum(s["seconds"] for s in slices)), checked=fin.get("checked", ""),
                             exhaustive=fin.get("exhaustive", ""), golly=fin.get("golly", ""), status=r["status"], error=r.get("error", "")))
        tmp = os.path.join(self.a.out, "summary.tsv.tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write("\t".join(cols) + "\n")
            for row in rows:
                f.write("\t".join(str(row[c]).replace("\t", " ") for c in cols) + "\n")
        os.replace(tmp, os.path.join(self.a.out, "summary.tsv"))
        tmp = os.path.join(self.a.out, "summary.json.tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rows, f, indent=1)
        os.replace(tmp, os.path.join(self.a.out, "summary.json"))

    def counts(self):
        c = collections.Counter(self.state.rule(s)["status"] for s in self.rules)
        return c

    def remaining_upper(self):
        """An upper bound of the optimiser seconds still to come, spread over the cores."""
        total = 0.0
        for stem, info in self.rules.items():
            r = self.state.rule(stem)
            if r["status"] in ("done", "failed"):
                continue
            total += max(0, self.a.budget - self.spent(r, []))
        return total / max(1, self.a.cores)

    def loop(self, screen=None):
        last_draw = 0.0
        while True:
            self.reap()
            self.launch()
            if not self.jobs and (self.stopping or all(self.state.rule(s)["status"] in ("done", "failed") for s in self.rules)):
                break
            if screen:
                key = screen.key(0.2)
                if key:
                    self.on_key(key, screen)
                if time.time() - last_draw > 1.0:
                    screen.draw(self.frame(screen.size(), screen.scroll))
                    last_draw = time.time()
            else:
                time.sleep(0.5)
            self.state.d["runtime"] = self.runtime0 + time.time() - self.t0
        self.state.d["runtime"] = self.runtime0 + time.time() - self.t0
        self.state.save()
        self.summary()

    def on_key(self, key, screen):
        if key == "q":
            self.stopping = True
            self.event("stopping after the running steps (x: now)")
        elif key == "x":
            self.stop_now()
        elif key == "p":
            self.paused = not self.paused
            self.event("paused: no new steps" if self.paused else "resumed")
        elif key in ("down", "j"):
            screen.scroll = min(screen.scroll + 1, len(self.rules))
        elif key in ("up", "k"):
            screen.scroll = max(0, screen.scroll - 1)

    def stop_now(self):
        self.stopping = True
        for job in list(self.jobs.values()):
            job.kill()
            r = self.state.rule(job.stem)
            if r["status"] != "failed":
                r["status"] = "waiting"
        self.state.save()
        self.event("stopped: the running steps run again next time")

    # -- the live screen --
    def frame(self, dims, scroll=0):
        w, h = dims
        a = self.a
        c = self.counts()
        el = self.runtime0 + time.time() - self.t0
        lines = []
        load = ""
        if hasattr(os, "getloadavg"):
            load = f"   load {os.getloadavg()[0]:.1f} on {os.cpu_count()} CPUs"
        mem = meminfo()
        lines.append(f"\x1b[1mruletable2netlist batch\x1b[0m   {c['done']} of {len(self.rules)} rules done, {len(self.jobs)} running, "
                     f"{c['waiting']} waiting, {c['failed']} failed   {hms(el)} elapsed{load}{mem}")
        state = "STOPPING after the running steps" if self.stopping else "PAUSED" if self.paused else f"at most {hms(self.remaining_upper())} of optimiser time left"
        busy = len({j.stem for j in self.jobs.values()})
        lines.append(f"{state}   {a.budget} s a rule in {a.slice} s slices, stop after {a.patience} without progress   "
                     f"{len(self.jobs)} of {a.cores} jobs on {busy} rules; heavy rules check on {a.heavy_threads} threads")
        lines.append("")
        lines.append("\x1b[1mRUNNING\x1b[0m")
        lines.append(f" {'rule':<24} {'states':>6} {'nbhd':<8} {'step':<22} {'time':>8} {'thr':>3} {'cpu':>5} {'mem':>6} {'best':>6} {'now':>6}  last line")
        for job in sorted(self.jobs.values(), key=lambda j: (j.stem, j.start)):
            stem = job.stem
            info, r = self.rules[stem], self.state.rule(stem)
            cpu, rss = job.proc_stats()
            best = (r.get("best") or {}).get("gates", "")
            last = job.lines[-1] if job.lines else ""
            lines.append(f" {stem[:24]:<24} {info['states']:>6} {short_nbhd(info['nbhd']):<8} {job.label(a)[:22]:<22} {hms(time.time() - job.start):>8} {job.threads:>3} "
                         f"{(f'{cpu * 100:.0f}%' if cpu is not None else '-'):>5} {size(rss):>6} {str(best):>6} {str(job.best_now or ''):>6}  {last.strip()}")
        lines.append("")
        lines.append(f"\x1b[1mRULES\x1b[0m   built: as compiled; best: fewest gates so far (gates, depth, where from); saved against built")
        lines.append(f" {'rule':<24} {'states':>6} {'nbhd':<8} {'neighbourhoods':>14} {'built':>7} {'seed':>6} {'best':>7} {'depth':>5} {'saved':>6} {'slices':>6}  {'status':<8} from")
        rows = []
        for stem, info in self.rules.items():
            r = self.state.rule(stem)
            built, best = (r.get("built") or {}).get("gates"), r.get("best") or {}
            seed = next((s.get("gates") for s in r["steps"] if s["kind"] == "seed" and s.get("ok")), "")
            saved = f"{100 * (1 - best['gates'] / built):.0f}%" if built and best.get("gates") is not None else ""
            n_sl = sum(1 for s in r["steps"] if s["kind"] == "slice")
            rank = {"running": 0, "done": 1, "waiting": 2, "failed": 3}.get(r["status"], 4)
            txt = (f" {stem[:24]:<24} {info['states']:>6} {short_nbhd(info['nbhd']):<8} {sci(info['count']):>14} {str(built or ''):>7} {str(seed):>6} "
                   f"{str(best.get('gates', '')):>7} {str(best.get('depth', '')):>5} {saved:>6} {n_sl:>6}  {r['status']:<8} {best.get('from', '') or r.get('error', '')}")
            rows.append((rank, -info["work"], txt))
        rows.sort()
        room = max(3, h - len(lines) - 6)
        screen_rows = [t for _, _, t in rows]
        scroll = min(scroll, max(0, len(screen_rows) - room))
        lines += screen_rows[scroll:scroll + room]
        if len(screen_rows) > room:
            lines.append(f" ... {len(screen_rows) - room} more (up/down to scroll)")
        lines.append("")
        lines += [" " + e for e in list(self.events)[-3:]]
        lines.append(f"\x1b[2mq stop after the running steps   x stop now   p pause   up/down scroll   state: {os.path.join(a.out, 'state.json')}\x1b[0m")
        return [fit(l, w) for l in lines[:h]]


def short_nbhd(n):
    return {"vonneumann": "vN", "moore": "Moore", "hexagonal": "hex", "onedimensional": "1D"}.get(n.lower(), n[:8])


def meminfo():
    try:
        d = {}
        for l in open("/proc/meminfo"):
            k, v = l.split(":")
            d[k] = int(v.split()[0]) * 1024
        return f"   memory {size(d['MemTotal'] - d['MemAvailable'])} of {size(d['MemTotal'])}"
    except (OSError, KeyError, ValueError):
        return ""


def hms(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def size(b):
    if b is None:
        return "-"
    for unit in ("B", "K", "M", "G", "T"):
        if b < 1024 or unit == "T":
            return f"{b:.0f}{unit}" if unit in ("B", "K") else f"{b:.1f}{unit}"
        b /= 1024


def sci(n):
    return f"{n:,}" if n < 10 ** 7 else f"{n:.2e}"


def fit(line, w):
    """A line cut to the terminal's width, escape sequences not counted."""
    out, n, i = [], 0, 0
    while i < len(line):
        if line[i] == "\x1b":
            j = line.index("m", i) + 1
            out.append(line[i:j])
            i = j
            continue
        if n >= w - 1:
            break
        out.append(line[i])
        n += 1
        i += 1
    return "".join(out) + "\x1b[0m"


class Screen:
    """The live screen: the alternate buffer of an ANSI terminal, keys read without waiting for Enter."""

    def __init__(self):
        self.scroll = 0
        self.fd = sys.stdin.fileno()
        self.old = None
        if not WINDOWS:
            import termios
            import tty
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        else:
            os.system("")               # turns on ANSI escape sequences in the Windows console
        sys.stdout.write("\x1b[?1049h\x1b[?25l")
        sys.stdout.flush()

    def size(self):
        s = shutil.get_terminal_size((160, 48))
        return s.columns, s.lines

    def key(self, timeout):
        if WINDOWS:
            import msvcrt
            end = time.time() + timeout
            while time.time() < end:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):
                        return {"H": "up", "P": "down"}.get(msvcrt.getwch())
                    return ch
                time.sleep(0.02)
            return None
        import select
        r, _, _ = select.select([sys.stdin], [], [], timeout)
        if not r:
            return None
        ch = os.read(self.fd, 1).decode(errors="replace")
        if ch == "\x1b":
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r:
                seq = os.read(self.fd, 2).decode(errors="replace")
                return {"[A": "up", "[B": "down"}.get(seq)
        return ch

    def draw(self, lines):
        # no newline after the last line: on the bottom row it would scroll the screen
        sys.stdout.write("\x1b[H" + "\x1b[K\n".join(lines) + "\x1b[K\x1b[J")
        sys.stdout.flush()

    def close(self):
        sys.stdout.write("\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()
        if self.old is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


def default_bin():
    exe = ".exe" if WINDOWS else ""
    plain = os.path.join(HERE, "bin", "ruletable2netlist" + exe)
    fast = os.path.join(HERE, "bin", "ruletable2netlist-v3" + exe)
    try:
        flags = open("/proc/cpuinfo").read()
        if os.path.exists(fast) and all(f in flags for f in (" avx2", " bmi2", " fma")):
            return fast
    except OSError:
        pass
    return plain


def main():
    p = argparse.ArgumentParser(description="Build and optimise a gate network for every rule table, on all cores; resumable.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--bin", default=default_bin(), help="the compiler (the -v3 build is taken where the CPU has AVX2)")
    p.add_argument("--rules", default=os.path.join(HERE, "rules"), help="folder of .rule and .table files")
    p.add_argument("--seeds", default=os.path.join(HERE, "seeds"), help="existing circuits, NAME.netlist for rules/NAME.*")
    p.add_argument("--out", default=os.path.join(HERE, "out"), help="state, results, logs")
    p.add_argument("--cores", type=int, default=os.cpu_count() or 1, help="jobs at once; each keeps about one core busy")
    p.add_argument("--heavy-threads", type=int, default=None, help="threads a heavy rule's job may use for its checks (default: cores/4, at least 1)")
    p.add_argument("--per-rule", type=int, default=0, help="jobs of one rule at once, when cores are idle (0: no limit; 1: one at a time)")
    p.add_argument("--budget", type=int, default=3600, help="optimiser seconds per rule, at most")
    p.add_argument("--slice", type=int, default=600, help="seconds of one optimiser run; the work lost to an interruption")
    p.add_argument("--patience", type=int, default=3, help="stop a rule after this many slices in a row without fewer gates")
    p.add_argument("--fresh-every", type=int, default=3, help="every this many slices, start from the table again with another seed (0: never)")
    p.add_argument("--only", default="", help="comma-separated rule names (file names without extension)")
    p.add_argument("--reset", default="", help="comma-separated rule names whose progress is forgotten first")
    p.add_argument("--retry-failed", action="store_true", help="run failed rules again")
    p.add_argument("--golly", default="", help="bgolly executable: the final check also runs a soup in Golly")
    p.add_argument("--plain", action="store_true", help="one line per event instead of the live screen")
    p.add_argument("--list", action="store_true", help="list the rules found and exit")
    a = p.parse_args()
    a.heavy_threads = a.heavy_threads or max(1, a.cores // 4)
    a.reset = [s for s in a.reset.split(",") if s]
    a.out = os.path.abspath(a.out)
    a.bin = os.path.abspath(a.bin)
    rules = discover(a.rules, a.seeds)
    if a.only:
        want = set(a.only.split(","))
        missing = want - set(rules)
        if missing:
            sys.exit(f"no table for: {', '.join(sorted(missing))}")
        rules = {k: v for k, v in rules.items() if k in want}
    if a.list:
        for i in sorted(rules.values(), key=lambda i: -i["work"]):
            what = "heavy" if i["heavy"] else "diagrams" if i["count"] > EXHAUSTIVE_LIMIT else ""
            print(f"{i['stem']:<28} {i['states']:>4} states  {i['nbhd']:<15} {sci(i['count']):>14} neighbourhoods  {what:<13}  {'seed' if i['seed'] else ''}")
        print(f"{len(rules)} rules, {sum(1 for i in rules.values() if i['seed'])} with a seed circuit, "
              f"{sum(1 for i in rules.values() if i['count'] > EXHAUSTIVE_LIMIT)} with more than 2^30 neighbourhoods (proven by decision diagrams)")
        return
    if not os.path.isfile(a.bin):
        sys.exit(f"no compiler at {a.bin} (--bin)")
    if not rules:
        sys.exit(f"no rule tables in {a.rules}")
    if not WINDOWS and not os.access(a.bin, os.X_OK):
        os.chmod(a.bin, 0o755)
    a.plain = a.plain or not sys.stdout.isatty() or not sys.stdin.isatty()
    os.makedirs(a.out, exist_ok=True)
    lock = take_lock(a.out)
    run = Runner(a, rules)
    screen = None
    stop = {"n": 0}

    def on_signal(sig, frame):
        stop["n"] += 1
        if stop["n"] == 1 and sig == signal.SIGINT:
            run.stopping = True
            run.event("Ctrl-C: stopping after the running steps (Ctrl-C again: now)")
        else:
            run.stop_now()
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), on_signal)
            except ValueError:
                pass                    # not the main thread (a test drives main from a thread)
    try:
        if not a.plain:
            screen = Screen()
        run.event(f"{len(rules)} rules, {a.cores} jobs at once, compiler {a.bin}")
        run.loop(screen)
    finally:
        for job in run.jobs.values():
            job.kill()
            r = run.state.rule(job.stem)
            r.pop("pids", None)
            if r["status"] != "failed":
                r["status"] = "waiting"
        if run.jobs:
            run.state.save()
        if screen:
            screen.close()
        try:
            os.remove(lock)
        except OSError:
            pass
    c = run.counts()
    print(f"{c['done']} of {len(rules)} rules done, {c['failed']} failed, {c['waiting']} waiting; results in {os.path.join(a.out, 'results')}, "
          f"one row per rule in {os.path.join(a.out, 'summary.tsv')}")


if __name__ == "__main__":
    main()
