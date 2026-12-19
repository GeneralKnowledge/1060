#!/usr/bin/env python3
"""Compare Q2_0 tensors of two GGUFs of the same layout (e.g. K0 vs K3): which tensors differ, trit
distribution, scale range, non-finite/subnormal fp16 scales, and the share of flipped trits.

    python3 tensor_stats.py K0.gguf K3.gguf OUT.json
"""
import json
import sys

import numpy as np

from ternary import Q2_0, nbytes, q2_decode, read_gguf


def st(tr, d):
    dd = d.astype(np.float32)
    fin = np.isfinite(dd)
    nz = np.abs(dd[fin & (dd != 0)])
    return {"zero_trit": round(float((tr == 0).mean()), 4), "plus": round(float((tr == 1).mean()), 4),
            "code3": int((tr == 2).sum()), "nonfinite_scales": int((~fin).sum()),
            "subnormal_scales": int(((np.abs(dd) < 6.104e-5) & (dd != 0)).sum()), "zero_scales": int((dd == 0).sum()),
            "scale_min": float(nz.min()) if nz.size else 0.0, "scale_max": float(nz.max()) if nz.size else 0.0}


def main():
    a, b, out = sys.argv[1:4]
    ba, _, ta = read_gguf(a)
    bb, _, tb = read_gguf(b)
    assert ta.keys() == tb.keys()
    res = {"same_layout": all(ta[k] == tb[k] for k in ta), "differing": []}
    for name, (ne, typ, off) in ta.items():
        n = nbytes(ne, typ)
        if bytes(ba[off:off + n]) == bytes(bb[off:off + n]):
            continue
        r = {"name": name, "type": typ}
        if typ == Q2_0:
            K, rows = ne[0], int(np.prod(ne[1:]))
            t0, d0 = q2_decode(bytes(ba[off:off + n]), rows, K)
            t1, d1 = q2_decode(bytes(bb[off:off + n]), rows, K)
            r.update({"K0": st(t0, d0), "new": st(t1, d1), "flipped": round(float((t0 != t1).mean()), 5)})
        res["differing"].append(r)
        print(json.dumps(r), flush=True)
    open(out, "w").write(json.dumps(res, indent=1))
    print("same layout:", res["same_layout"], "differing tensors:", len(res["differing"]))


if __name__ == "__main__":
    main()
