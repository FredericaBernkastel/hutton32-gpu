"""The data caches of this machine's CPU, as the operating system reports them: one line per level.

    python research/tools/cpu_caches.py > research/logs/<date>/cpu-caches.txt

Windows: GetLogicalProcessorInformation; elsewhere: /sys/devices/system/cpu/cpu0/cache.
"""
import ctypes
import glob
import os
import platform
import sys


def windows():
    class Cache(ctypes.Structure):
        _fields_ = [("level", ctypes.c_ubyte), ("assoc", ctypes.c_ubyte), ("line", ctypes.c_ushort), ("size", ctypes.c_uint32), ("type", ctypes.c_int)]

    class Union(ctypes.Union):
        _fields_ = [("cache", Cache), ("pad", ctypes.c_ulonglong * 2)]

    class Info(ctypes.Structure):
        _fields_ = [("mask", ctypes.c_size_t), ("relationship", ctypes.c_int), ("u", Union)]

    k = ctypes.windll.kernel32
    need = ctypes.c_uint32(0)
    k.GetLogicalProcessorInformation(None, ctypes.byref(need))
    buf = (Info * (need.value // ctypes.sizeof(Info)))()
    if not k.GetLogicalProcessorInformation(buf, ctypes.byref(need)):
        raise OSError("GetLogicalProcessorInformation failed")
    out = {}
    for i in buf:
        if i.relationship == 2 and i.u.cache.type in (0, 2):      # a cache; unified or data
            c = i.u.cache
            key = (c.level, "data" if c.type == 2 else "unified", c.size, c.line)
            out[key] = out.get(key, 0) + 1
    return out


def linux():
    out = {}
    for d in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cache/index*")):
        read = lambda n: open(os.path.join(d, n)).read().strip()
        kind = read("type").lower()
        if kind not in ("data", "unified"):
            continue
        size = read("size")
        size = int(size[:-1]) * {"K": 1 << 10, "M": 1 << 20}[size[-1]]
        key = (int(read("level")), kind, size, int(read("coherency_line_size")), read("shared_cpu_list"))
        out[key] = 1
    merged = {}
    for (level, kind, size, line, _), n in out.items():
        merged[(level, kind, size, line)] = merged.get((level, kind, size, line), 0) + n
    return merged


def main():
    caches = windows() if sys.platform == "win32" else linux()
    print("=== cpu-caches       the CPU's data caches as the operating system reports them (tools/cpu_caches.py)")
    print(f"cpu: {platform.processor()}")
    for (level, kind, size, line), n in sorted(caches.items()):
        print(f"L{level} {kind}: {size} bytes, lines of {line} bytes, {n} of them")


if __name__ == "__main__":
    main()
