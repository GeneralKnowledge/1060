#!/usr/bin/env python3
"""List kernels in an sm_7x/sm_8x cubin that spill (LDL/STL instructions), the check nvt.h makes at load.
usage: spill_scan.py CUBIN   (exit 1 if any kernel spills)"""
import struct, sys
d = open(sys.argv[1], "rb").read()
shoff = struct.unpack_from("<Q", d, 0x28)[0]; shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3a)
secs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize) for i in range(shnum)]
strt = secs[shstrndx][4]
name = lambda o: d[strt + o:d.index(b"\0", strt + o)].decode()
n = 0; bad = {}
for s in secs:
    nm = name(s[0])
    if not nm.startswith(".text."): continue
    n += 1
    k = sum(1 for o in range(0, s[5], 16) if struct.unpack_from("<Q", d, s[4] + o)[0] & 0xfff in (0x983, 0x387))
    if k: bad[nm[6:]] = k
print(f"{n} kernels, {len(bad)} spill:", ", ".join(f"{k} ({v})" for k, v in sorted(bad.items())) or "none")
sys.exit(1 if bad else 0)
