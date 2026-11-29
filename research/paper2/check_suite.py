"""Print the suite's and the collection's numbers that the paper's results text states."""
import os
import statistics
import sys

ROOT = r"C:\git\rust\hutton32-gpu"
sys.path.insert(0, os.path.join(ROOT, "research", "tools"))
import fig_results as fr  # noqa: E402

cases = fr.suite_cases()
print("keys:", sorted(cases[0].keys()))
n = len(cases)
print("cases", n, "cpu wins", sum(c["cpu"] > 1 for c in cases), "gpu wins", sum(c["gpu"] > 1 for c in cases))
print("median cpu %.3f gpu %.3f min cpu %.3f min gpu %.3f" % (statistics.median(c["cpu"] for c in cases), statistics.median(c["gpu"] for c in cases),
                                                            min(c["cpu"] for c in cases), min(c["gpu"] for c in cases)))
first = {}
for c in cases:
    first[c["gpu_engine"]] = first.get(c["gpu_engine"], 0) + 1
print("first finisher (GPU config):", first)
first_cpu = {}
for c in cases:
    e = c.get("cpu_engine")
    first_cpu[e] = first_cpu.get(e, 0) + 1
print("first finisher (CPU config):", first_cpu)
print("\n>=10x with the GPU:")
for c in sorted((c for c in cases if c["gpu"] >= 10), key=lambda c: c["gpu"]):
    print("  %-45s %-22s %12d gpu %8.1f cpu %7.2f first %-10s golly %s" % (c["pattern"][-45:], c["rule"], c["gens"], c["gpu"], c["cpu"], c["gpu_engine"], c.get("golly_algo", c.get("golly"))))
print("\n<10x with the GPU, >= 2^20 gens:")
for c in sorted((c for c in cases if c["gpu"] < 10 and c["gens"] >= 1 << 20), key=lambda c: c["gpu"]):
    print("  %-45s %-22s %12d gpu %6.2f cpu %6.2f first %-10s" % (c["pattern"][-45:], c["rule"], c["gens"], c["gpu"], c["cpu"], c["gpu_engine"]))
print("\nsoups:")
for c in cases:
    if c["pattern"].startswith("soup:"):
        print("  %-14s %-20s %8d gpu %7.1f cpu %6.2f first %-10s %s" % (c["pattern"], c["rule"], c["gens"], c["gpu"], c["cpu"], c["gpu_engine"], {k: c[k] for k in c if "golly" in k}))
print("\npatterns at several lengths:")
by = {}
for c in cases:
    by.setdefault((c["pattern"], c["rule"]), []).append(c)
for k, v in by.items():
    if len(v) > 1:
        v.sort(key=lambda c: c["gens"])
        print("  %-45s" % k[0][-45:], " ".join("%d:%s/%s" % (c["gens"], c["gpu_engine"], c.get("cpu_engine")) for c in v))
