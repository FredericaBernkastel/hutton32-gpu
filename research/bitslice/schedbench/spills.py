"""Spill traffic in the AVX2 code of schedbench (research/bitslice/schedbench): for every network, the instructions of its
`thr_<i>_Avx` function that move a ymm register to or from the stack (stores = spills, loads =
reloads), and its instructions in all. Reads the assembly that
`cargo rustc --release -- --emit asm` writes (AT&T syntax) and the network order of `nets.rs`.

usage: python spills.py ASM_FILE NETS_RS > spills.tsv"""
import re
import sys

asm = open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines()
nets = re.findall(r'Net \{ name: "([^"]+)", inputs: (\d+), outputs: (\d+), gates: (\d+), depth: (\d+)', open(sys.argv[2], encoding="utf-8").read())

# function bodies: from a label that is a symbol containing thr_<i>_Avx to the next .cfi_endproc
funcs = {}
cur = None
for line in asm:
    m = re.match(r"^(\S+):\s*$", line)
    if m and cur is None:
        sym = m.group(1)
        f = re.search(r"thr_(\d+)_Avx", sym)
        if f and not sym.startswith(".L"):
            cur = int(f.group(1))
            funcs[cur] = []
            continue
    if cur is not None:
        if ".cfi_endproc" in line or ".seh_endproc" in line:
            cur = None
        else:
            funcs[cur].append(line.strip())

print("network\tgates\tdepth\tinstructions\tymm_ops\tstack_stores\tstack_loads\tstack_operands")
for i, (name, ni, no, gates, depth) in enumerate(nets):
    body = funcs.get(i)
    if body is None:
        print(f"{name}\t{gates}\t{depth}\tmissing")
        continue
    ins = [l for l in body if l and not l.startswith(".") and not l.endswith(":") and not l.startswith("#") and not l.startswith("/*")]
    ymm = [l for l in ins if "%ymm" in l]
    stack = [l for l in ymm if re.search(r"\(%r[sb]p\)", l)]
    # vmovdqa/vmovdqu/vmovaps/vmovups %ymmN, off(%rsp): a store; off(%rsp), %ymmN: a load
    stores = [l for l in stack if re.match(r"vmov\w*\s+%ymm\d+,\s*-?\w*\(%r[sb]p\)", l)]
    loads = [l for l in stack if re.match(r"vmov\w*\s+-?\w*\(%r[sb]p\),\s*%ymm\d+", l)]
    # other instructions that read a spilled value straight from the stack (vpand off(%rsp), ...)
    operands = len(stack) - len(stores) - len(loads)
    print(f"{name}\t{gates}\t{depth}\t{len(ins)}\t{len(ymm)}\t{len(stores)}\t{len(loads)}\t{operands}")
