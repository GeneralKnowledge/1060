"""Weight averaging along the original -> student direction: w = orig + t * (student - orig).
t in (0,1) interpolates, t > 1 extrapolates (task vector), and several students can be averaged
(soup). Exports in the original's own format (scheme none), like D1.

python3 e1b/soup.py --net ORIG.nnue --students a/student.pt [b/student.pt ...] --t 0.5 --out DIR
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e1b.train import Student  # noqa: E402
from nnuec import pack, sf18  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = sf18.load(a.net)
    m = Student(base.t, "none", 64)
    orig = {k: v.clone() for k, v in m.state_dict().items()}
    sds = [torch.load(p) for p in a.students]
    avg = {k: sum(sd[k].float() for sd in sds) / len(sds) for k in orig}
    m.load_state_dict({k: (orig[k].float() + a.t * (avg[k] - orig[k].float())).to(orig[k].dtype) for k in orig})
    os.makedirs(a.out, exist_ok=True)
    net, entries = m.export(base)
    open(os.path.join(a.out, "net.nqc"), "wb").write(pack.pack(entries))
    name = sf18.save(net, os.path.join(a.out, "net.nnue"))
    torch.save(m.state_dict(), os.path.join(a.out, "student.pt"))
    print(a.out, name, pack.size_report(entries))


if __name__ == "__main__":
    main()
