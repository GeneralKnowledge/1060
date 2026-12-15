#!/usr/bin/env python3
"""S1 gate: decode every Q2_0 tensor of the original pack to (trits, fp16 scales), re-encode it, write a
complete new GGUF through the same writer the surgery variants use, and check it is byte-identical.

    python3 roundtrip_k0.py Ternary-Bonsai-2-9B-Q2_0.gguf OUT.gguf

Also reports facts later steps rely on: code-3 (+2) usage, whether the 64-groups come in equal pairs
(native group 128), and scale ranges.
"""
import hashlib
import shutil
import sys
import time

import numpy as np

from ternary import Q2_0, q2_decode, q2_encode, read_gguf, nbytes


def write_variant(src, dst, new_data):
    """copy src to dst, replacing the data of the tensors in new_data {name: bytes} (same type and size)"""
    buf, meta, t = read_gguf(src)
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as f:
        for name, raw in new_data.items():
            ne, typ, off = t[name]
            assert len(raw) == nbytes(ne, typ), name
            f.seek(off)
            f.write(raw)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    src, dst = sys.argv[1], sys.argv[2]
    t0 = time.time()
    buf, meta, t = read_gguf(src)
    new, n_q2, n_code3, paired, groups = {}, 0, 0, 0, 0
    smin, smax = np.inf, 0.0
    for name, (ne, typ, off) in t.items():
        if typ != Q2_0:
            continue
        n_q2 += 1
        K, rows = ne[0], int(np.prod(ne[1:]))
        raw = bytes(buf[off:off + nbytes(ne, typ)])
        tr, d = q2_decode(raw, rows, K)
        n_code3 += int((tr == 2).sum())
        enc = q2_encode(tr, d)
        if enc != raw:
            sys.exit(f"FAIL: {name} re-encodes differently")
        new[name] = enc
        dd = d.astype(np.float32)
        paired += int((dd[:, 0::2] == dd[:, 1::2]).sum())
        groups += dd.size // 2
        nz = np.abs(dd[dd != 0])
        if nz.size:
            smin, smax = min(smin, float(nz.min())), max(smax, float(nz.max()))
    write_variant(src, dst, new)
    a, b = sha(src), sha(dst)
    print(f"Q2_0 tensors: {n_q2}; +2 codes used: {n_code3}; 64-groups whose scale equals their neighbour's "
          f"(native group 128 if ~100%): {100 * paired / max(1, groups):.2f}%; |scale| range {smin:.3g}..{smax:.3g}")
    print(f"original {a}\nrewritten {b}")
    print("K0 ROUND TRIP:", "PASS (byte-identical)" if a == b else "FAIL", f"({time.time() - t0:.0f} s)")
    sys.exit(0 if a == b else 1)


if __name__ == "__main__":
    main()
