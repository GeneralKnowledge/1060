"""Per-feature sensitivity of the Stockfish 18 small net to weight quantisation.

For every position p and every active input feature f, the first-order change of the
eval if row f is replaced by its quantised version is  g_p . delta_f, where g_p is the
gradient of the eval with respect to that perspective's accumulator and delta_f the
row's quantisation error under a reference scheme. It is weighted by the slope of the
win-probability curve at the position's eval, so changes near balanced (decision-
relevant) evals count more than changes in already-won positions.

Per feature we keep: activity (count), mean impact x count ("sum": its expected
contribution to eval error) and the largest single impact ("peak": rare but decisive).

python3 e1b/sensitivity.py --data distill.npz --net small.nnue --out sens.npz [--n 150000]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnuec import quant, sf18  # noqa: E402
from e1b.smallnet import SmallNet  # noqa: E402


def head(m: SmallNet, acc_w, acc_b, pw, pb, stm, bucket):
    s = stm.bool().unsqueeze(1)
    us, them = torch.where(s, acc_w, acc_b), torch.where(s, acc_b, acc_w)
    pus, pthem = torch.where(s, pw, pb), torch.where(s, pb, pw)
    bsel = bucket.unsqueeze(1)
    psqt = (pus.gather(1, bsel) - pthem.gather(1, bsel)).squeeze(1) / 2

    def tf(a):
        a = a.clamp(0, 254)
        return a[:, :64] * a[:, 64:] / 512
    x = torch.cat([tf(us), tf(them)], 1)
    o = m.b0[bucket] + torch.einsum("noi,ni->no", m.w0[bucket], x)
    sq = torch.clamp(o[:, :15] ** 2 / (1 << 19), max=127)
    cr = torch.clamp(o[:, :15] / 64, 0, 127)
    h = torch.cat([sq, cr, torch.zeros_like(sq[:, :2])], 1)
    h1 = torch.clamp((m.b1[bucket] + torch.einsum("noi,ni->no", m.w1[bucket], h)) / 64, 0, 127)
    out = m.b2[bucket][:, 0] + torch.einsum("noi,ni->no", m.w2[bucket], h1)[:, 0]
    pos = out + o[:, 15] * (600 * 16) / (127 * 64)
    return (125 * psqt / 16 + 131 * pos / 16) / 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--ref-scheme", default="ternary")
    ap.add_argument("--n", type=int, default=150000)
    ap.add_argument("--scale", type=float, default=400.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.data)
    rng = np.random.default_rng(0)
    sel = rng.choice(len(d["stm"]), size=min(a.n, len(d["stm"])), replace=False)
    base = sf18.load(a.net)
    m = SmallNet(base.t)
    for p in m.parameters():
        p.requires_grad_(False)
    w = base.t["ft.psq"].astype(np.float32)
    qt = quant.quantize(w, a.ref_scheme, axis=1, group=64)
    delta = torch.from_numpy(2 * (qt.dequant() - w))          # accumulator units (x2 at load)
    F_ = sf18.PSQ_DIMS
    tot = torch.zeros(F_, dtype=torch.float64)
    peak = torch.zeros(F_, dtype=torch.float64)
    cnt = torch.zeros(F_, dtype=torch.float64)
    wt = m.ft_w
    for s0 in range(0, len(sel), 4096):
        ix = sel[s0:s0 + 4096]
        Wi = torch.from_numpy(d["W"][ix].astype(np.int64))
        Bi = torch.from_numpy(d["B"][ix].astype(np.int64))
        stm = torch.from_numpy(d["stm"][ix].astype(np.int64))
        bucket = torch.from_numpy(d["bucket"][ix].astype(np.int64))
        acc_w = m._acc(Wi, wt).requires_grad_(True)
        acc_b = m._acc(Bi, wt).requires_grad_(True)
        pw, pb = m._gather_sum(m.psqt, Wi), m._gather_sum(m.psqt, Bi)
        ev = head(m, acc_w, acc_b, pw, pb, stm, bucket)
        sig = torch.sigmoid(ev / a.scale)
        slope = (sig * (1 - sig) * 4).detach()                  # 1 at eval 0, -> 0 when decided
        gw, gb = torch.autograd.grad(ev.sum(), [acc_w, acc_b])
        for idx, g in ((Wi, gw), (Bi, gb)):
            mask = idx >= 0
            dl = delta[idx.clamp(min=0)]                          # (n, 32, 128)
            imp = ((dl * g.unsqueeze(1)).sum(-1).abs() * slope.unsqueeze(1)).double()
            imp = imp * mask
            flat_i = idx.clamp(min=0)[mask]
            flat_v = imp[mask]
            tot.index_add_(0, flat_i, flat_v)
            cnt.index_add_(0, flat_i, torch.ones_like(flat_v))
            peak.scatter_reduce_(0, flat_i, flat_v, reduce="amax")
    np.savez(a.out, count=cnt.numpy(), sum=tot.numpy(), peak=peak.numpy(), positions=len(sel))
    used = cnt > 0
    order_sum = torch.argsort(-tot)
    print(f"{len(sel)} positions, {int(used.sum())} active features; "
          f"top 10% of features by impact carry {float(tot[order_sum[:F_ // 10]].sum() / tot.sum()):.2%} of it")


if __name__ == "__main__":
    main()
