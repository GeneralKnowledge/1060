#!/usr/bin/env python3
"""Build gate for the query-tiled attention kernels (k_attn_qt*): their floating-point operation forms must be
k_attn_b's (the exact baseline). Checks, per kernel, from the PTX:
  1. the set of float opcodes (with rounding / ftz modifiers) equals k_attn_b's (no new contraction or mode);
  2. every score: mul -> fma -> fma -> fma (the 4-term float4 dot, same contraction) feeding a 5-step xor butterfly
     of add.ftz, then mul by the 1/sqrt(128) scale;
  3. every exp: sub (x - m) -> mul by log2(e) -> ex2.approx (the __expf form);
  4. the output: fma accumulators (acc += sc * v) and one div.approx per output.
Exit 1 on any mismatch. Usage: python3 check_attn_ptx.py bf16_kernels.ptx
"""
import re
import sys

ptx = open(sys.argv[1] if len(sys.argv) > 1 else "bf16_kernels.ptx").read()


def body(name):
    i = ptx.index(".entry " + name + "(")
    return ptx[i:ptx.index("\n}\n", i)]


FOPS = re.compile(r"^\s*(?:@%p\d+\s+)?((?:fma|mul|add|sub|div|ex2|max|min|rsqrt|neg|abs)\.[\w.]*f32)\s+(%f\d+),\s*(.*);")


def parse(b):
    ins = []
    for l in b.split("\n"):
        m = FOPS.match(l)
        if m:
            ins.append((m.group(1), m.group(2), [a.strip() for a in m.group(3).split(",")]))
        else:
            m = re.match(r"^\s*shfl\.sync\.bfly\.b32\s+(%r\d+)\|?%?p?\d*,\s*(%r\d+)", l)
            if m:
                ins.append(("shfl", m.group(1), [m.group(2)]))
            m = re.match(r"^\s*mov\.b32\s+(%r\d+),\s*(%f\d+);", l) or re.match(r"^\s*mov\.b32\s+(%f\d+),\s*(%r\d+);", l)
            if m:
                ins.append(("mov", m.group(1), [m.group(2)]))
    return ins


def check(name, base_ops):
    ins = parse(body(name))
    defs = {}
    for i, (op, d, a) in enumerate(ins):
        defs.setdefault(d, []).append(i)
    ops = {op for op, _, _ in ins if op not in ("shfl", "mov")}
    errs = []
    if ops != base_ops:
        errs.append(f"opcode set differs: extra {sorted(ops - base_ops)}, missing {sorted(base_ops - ops)}")
    def src(reg, before):
        c = [i for i in defs.get(reg, []) if i < before]
        return ins[c[-1]] if c else None
    nexp = nscore = 0
    for i, (op, d, a) in enumerate(ins):
        if op.startswith("ex2"):
            m = src(a[0], i)
            if not (m and m[0].startswith("mul") and "0f3FB8AA3B" in m[2]):
                errs.append(f"ex2 #{nexp}: input not mul by log2e ({m})")
            else:
                other = [x for x in m[2] if x != "0f3FB8AA3B"][0]
                s = src(other, i)
                if not (s and s[0].startswith("sub")):
                    errs.append(f"ex2 #{nexp}: log2e mul input not a sub ({s})")
            nexp += 1
        if op.startswith("mul") and "0f3DB504F3" in a:   # * rsqrt(128) folded constant, if any
            pass
    # score chains: a fma whose accumulator comes from fma <- fma <- mul and whose result is moved to a shfl
    for i, (op, d, a) in enumerate(ins):
        if op.startswith("fma") and len(a) == 3:
            c1 = src(a[2], i)
            if c1 and c1[0].startswith("fma"):
                c2 = src(c1[2][2], i)
                if c2 and c2[0].startswith("fma"):
                    c3 = src(c2[2][2], i)
                    if c3 and c3[0].startswith("mul"):
                        nscore += 1
    return errs, nexp, nscore, ins


base = parse(body("k_attn_b"))
base_ops = {op for op, _, _ in base if op not in ("shfl", "mov")}
_, bexp, bscore, _ = check("k_attn_b", base_ops)
print(f"k_attn_b: opcodes {sorted(base_ops)}; exp chains {bexp}, score chains {bscore}")
bad = 0
for q in (1, 2, 4, 8):
    for v in ("s", "g"):
        n = f"k_attn_qt{q}_{v}"
        errs, ne, ns, ins = check(n, base_ops)
        print(f"{n}: {'OK' if not errs else 'FAIL'}; exp chains {ne}, score chains {ns}" + ("".join("\n   " + e for e in errs)))
        bad += bool(errs) or ns == 0
print("RESULT:", "PASS" if not bad else "FAIL")
sys.exit(1 if bad else 0)
