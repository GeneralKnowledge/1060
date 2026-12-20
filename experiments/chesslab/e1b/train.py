"""Quantisation-aware distillation of the Stockfish 18 small net.

Student = the original net with fake-quantised feature-transformer weights (STE),
initialised from the teacher (the original). The other integer parameters train in
float with round-to-integer STE, so the exported net is exactly what was trained
(up to Stockfish's integer arithmetic). Loss: squared difference of win-probability
style sigmoids of the blended eval (125*psqt + 131*positional)/128.

python3 e1b/train.py --data distill.npz --net nn-37f18f62d772.nnue --scheme ternary --group 64 --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnuec import pack, qat, sf18  # noqa: E402
from e1b.smallnet import SmallNet  # noqa: E402

PAD = sf18.PSQ_DIMS


def round_ste(w, lo=None, hi=None):
    r = torch.round(w)
    if lo is not None:
        r = r.clamp(lo, hi)
    return w + (r - w).detach()


def _rowq(sub: torch.Tensor, scheme: str, g: int = 64):
    """Fake-quantise rows of `sub` with one scale per row per g columns.
    Returns (dequantised, codes, scales (rows, cols/g))."""
    r, c = sub.shape
    x = sub.reshape(r, c // g, g)
    if scheme == "ternary":
        a = x.abs()
        mask = (a > 0.7 * a.mean(-1, keepdim=True)).to(x.dtype)
        sc = (a * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1)
        codes = torch.sign(x) * mask
    else:
        qmax = 2 ** (int(scheme[3:]) - 1) - 1
        sc = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
        codes = torch.clamp(torch.round(x / sc), -qmax, qmax)
    return (codes * sc).reshape(r, c), codes.reshape(r, c), sc[..., 0]


class Student(SmallNet):
    def __init__(self, t, scheme, group, train_dense=True, tiers=None, tier_of_row=None):
        super().__init__(t)
        self.scheme, self.group, self.train_dense = scheme, group, train_dense
        self.tiers, self.tier_of_row = tiers, tier_of_row

    def _ft_weights(self):
        if self.tiers is not None:
            out = torch.zeros_like(self.ft_w)
            for t, (_, sch) in enumerate(self.tiers):
                rows = torch.from_numpy(np.flatnonzero(self.tier_of_row == t))
                if len(rows) == 0 or sch == "zero":
                    continue
                sub = self.ft_w[rows]
                q = sub if sch == "keep" else _rowq(sub, sch)[0]
                out = out.index_copy(0, rows, sub + (q - sub).detach())
            return out
        if self.scheme != "none":
            return qat.fake_quant(self.ft_w, self.scheme, self.group)
        return self.ft_w

    def _bag(self, table, idx):
        tp = torch.cat([table, torch.zeros(1, table.shape[1])], 0)
        return F.embedding_bag(idx, tp, mode="sum", padding_idx=PAD)

    def forward(self, Wi, Bi, stm, bucket):
        wt = round_ste(self._ft_weights(), -32768, 32767)
        b = round_ste(self.ft_b)
        acc_w = 2 * b + 2 * self._bag(wt, Wi)
        acc_b = 2 * b + 2 * self._bag(wt, Bi)
        ps = round_ste(self._psqt())
        pw, pb = self._bag(ps, Wi), self._bag(ps, Bi)
        s = stm.bool().unsqueeze(1)
        us, them = torch.where(s, acc_w, acc_b), torch.where(s, acc_b, acc_w)
        pus, pthem = torch.where(s, pw, pb), torch.where(s, pb, pw)
        bsel = bucket.unsqueeze(1)
        psqt = (pus.gather(1, bsel) - pthem.gather(1, bsel)).squeeze(1) / 2

        def tf(a):
            a = a.clamp(0, 254)
            return a[:, :64] * a[:, 64:] / 512
        x = torch.cat([tf(us), tf(them)], 1)
        w0, b0 = round_ste(self.w0, -128, 127), round_ste(self.b0)
        w1, b1 = round_ste(self.w1, -128, 127), round_ste(self.b1)
        w2, b2 = round_ste(self.w2, -128, 127), round_ste(self.b2)
        o = b0[bucket] + torch.einsum("noi,ni->no", w0[bucket], x)
        sq = torch.clamp(o[:, :15] ** 2 / (1 << 19), max=127)
        cr = torch.clamp(o[:, :15] / 64, 0, 127)
        h = torch.cat([sq, cr, torch.zeros_like(sq[:, :2])], 1)
        h1 = torch.clamp((b1[bucket] + torch.einsum("noi,ni->no", w1[bucket], h)) / 64, 0, 127)
        out = b2[bucket][:, 0] + torch.einsum("noi,ni->no", w2[bucket], h1)[:, 0]
        pos = out + o[:, 15] * (600 * 16) / (127 * 64)
        return psqt / 16, pos / 16

    def _psqt(self):
        if getattr(self, "psqt8", False):
            return qat.fake_quant(self.psqt, "int8", 64)
        return self.psqt

    @torch.no_grad()
    def export(self, base: sf18.Net):
        """-> (sf18.Net, packed entries) with exactly the trained integer values."""
        net = base.copy()
        entries = {}
        if self.tiers is not None:
            from nnuec.quant import QTensor
            ft = np.clip(np.round(self._ft_weights().numpy()), -32768, 32767).astype(np.int16)
            entries["ft.psq.tier"] = self.tier_of_row.astype(np.uint8)
            for t, (_, sch) in enumerate(self.tiers):
                rows = np.flatnonzero(self.tier_of_row == t)
                if len(rows) == 0 or sch == "zero":
                    continue
                sub = self.ft_w[torch.from_numpy(rows)]
                if sch == "keep":
                    entries[f"ft.psq.t{t}"] = sub.round().numpy().astype(np.int16)
                    continue
                _, codes, sc = _rowq(sub, sch)
                bits = 8 / 5 if sch == "ternary" else int(sch[3:])
                levels = 3 if sch == "ternary" else 2 ** int(sch[3:]) - 1
                entries[f"ft.psq.t{t}"] = QTensor(codes.numpy().astype(np.int8), sc.numpy().astype(np.float32).ravel(),
                                                  bits=bits, levels=levels, axis=1, group=64)
        elif self.scheme != "none":
            qt = qat.to_qtensor(self.ft_w, self.scheme, self.group)
            ft = np.clip(np.round(qt.dequant()), -32768, 32767).astype(np.int16)
            entries["ft.psq"] = qt
        else:
            ft = self.ft_w.round().clamp(-32768, 32767).numpy().astype(np.int16)
            entries["ft.psq"] = ft
        net.t["ft.psq"] = ft
        net.t["ft.bias"] = self.ft_b.round().numpy().astype(np.int16)
        net.t["ft.psqt"] = self._psqt().round().numpy().astype(np.int32)
        if getattr(self, "psqt8", False):
            entries["ft.psqt"] = qat.to_qtensor(self.psqt, "int8", 64)
        for s in range(8):
            for n, (w, b) in {"fc0": (self.w0, self.b0), "fc1": (self.w1, self.b1),
                              "fc2": (self.w2, self.b2)}.items():
                net.t[f"s{s}.{n}.w"] = w[s].round().clamp(-128, 127).numpy().astype(np.int8)
                net.t[f"s{s}.{n}.bias"] = b[s].round().numpy().astype(np.int32)
        for k, v in net.t.items():
            if k == "ft.psq" and self.tiers is not None:
                continue                      # stored as tier map + per-tier codes above
            if k not in entries:
                entries[k] = v
        # The tested net is rebuilt from the container itself (fp16 scales), so the
        # file Stockfish plays and the packed file are the same weights.
        from e1.variants import from_container
        net = from_container(base, pack.pack(entries))
        return net, entries


def blend(p, q):
    return (125 * p + 131 * q) / 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--scheme", default="ternary")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr-ft", type=float, default=0.05)
    ap.add_argument("--lr-dense", type=float, default=0.02)
    ap.add_argument("--lr-psqt", type=float, default=1.0)
    ap.add_argument("--scale", type=float, default=400.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--val-games", type=float, default=0.05, help="share of games held out")
    ap.add_argument("--balance-phases", action="store_true", help="equal opening/middlegame/endgame share per batch")
    ap.add_argument("--tiers", help="e.g. 0.9:int8,0.1:ternary (share of activation mass:scheme)")
    ap.add_argument("--usage", help="npy of per-feature activation counts (for --tiers)")
    ap.add_argument("--psqt8", action="store_true", help="also fake-quantise PSQT to int8 (per bucket, 64 rows)")
    ap.add_argument("--pieces-max", type=int, default=99, help="train only on positions with at most this many pieces")
    ap.add_argument("--pieces-min", type=int, default=0, help="train only on positions with at least this many pieces")
    ap.add_argument("--init", help="student.pt to start from (staged training)")
    ap.add_argument("--split", type=int, default=12, help="report validation MAE for <= and > this many pieces")
    ap.add_argument("--order-seed", type=int, default=0, help="batch sampling seed (validation split stays fixed)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.order_seed)
    os.makedirs(a.out, exist_ok=True)
    d = np.load(a.data)
    W = torch.from_numpy(d["W"].astype(np.int64)); W[W < 0] = PAD
    B = torch.from_numpy(d["B"].astype(np.int64)); B[B < 0] = PAD
    stm = torch.from_numpy(d["stm"].astype(np.int64)); bucket = torch.from_numpy(d["bucket"].astype(np.int64))
    tgt = torch.from_numpy(blend(d["psqt"].astype(np.float32), d["pos"].astype(np.float32)))
    N = len(tgt)
    # Validation = whole held-out games (positions of one game are strongly correlated).
    game = d["game"] if "game" in d.files else np.arange(N)
    games = np.unique(game)
    rng = np.random.default_rng(0)
    held = set(rng.choice(games, size=max(1, int(len(games) * a.val_games)), replace=False).tolist())
    is_val = np.isin(game, list(held))
    pieces = d["pieces"] if "pieces" in d.files else np.full(N, 32, np.int8)
    keep = (pieces <= a.pieces_max) & (pieces >= a.pieces_min)
    # validation keeps every held-out position, so specialists are scored on both sides of the split
    val, tr = torch.from_numpy(np.flatnonzero(is_val)), torch.from_numpy(np.flatnonzero(~is_val & keep))
    phase = d["phase"] if "phase" in d.files else np.zeros(N, np.int8)
    # Sampling weights: optionally give each phase an equal share of every batch.
    if a.balance_phases:
        sel = ~is_val & keep
        counts = np.bincount(phase[sel], minlength=3).astype(np.float64)
        wts = torch.from_numpy(1.0 / counts[phase[sel]])
    else:
        wts = None
    print(json.dumps({"train": int(len(tr)), "val": int(len(val)), "val_games": len(held),
                      "phase_counts": np.bincount(phase, minlength=3).tolist()}), flush=True)
    base = sf18.load(a.net)
    tiers = tier_of_row = None
    if a.tiers:
        from nnuec import mixed
        tiers = [(float(x.split(":")[0]), x.split(":")[1]) for x in a.tiers.split(",")]
        tier_of_row = mixed.assign_tiers(np.load(a.usage).astype(np.float64), tiers)
    m = Student(base.t, a.scheme, a.group, tiers=tiers, tier_of_row=tier_of_row)
    m.psqt8 = a.psqt8
    if a.init:
        m.load_state_dict(torch.load(a.init))
    opt = torch.optim.Adam([
        {"params": [m.ft_w], "lr": a.lr_ft},
        {"params": [m.ft_b, m.b0, m.b1, m.b2], "lr": a.lr_dense * 10},
        {"params": [m.w0, m.w1, m.w2], "lr": a.lr_dense},
        {"params": [m.psqt], "lr": a.lr_psqt}])
    steps = int(a.epochs * len(tr) / a.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    sig = lambda x: torch.sigmoid(x / a.scale)

    vph = torch.from_numpy(phase[val.numpy()])
    vlow = torch.from_numpy(pieces[val.numpy()] <= a.split)

    def evaluate():
        with torch.no_grad():
            es, ws = [], []
            for s0 in range(0, len(val), 16384):
                v = val[s0:s0 + 16384]
                p, q = m(W[v], B[v], stm[v], bucket[v])
                es.append((blend(p, q) - tgt[v]).abs())
                ws.append((sig(blend(p, q)) - sig(tgt[v])).abs())
            e, w = torch.cat(es), torch.cat(ws)
            # wp_err = win-probability error (what the loss optimises; not dominated by huge evals)
            return {"val_mae": float(e.mean()), "val_mae_low": float(e[vlow].mean()), "val_mae_high": float(e[~vlow].mean()),
                    "wp_err": float(w.mean()), "wp_err_low": float(w[vlow].mean()), "wp_err_high": float(w[~vlow].mean()),
                    **{f"val_mae_{n}": float(e[vph == i].mean()) for i, n in enumerate(("open", "mid", "end"))
                       if (vph == i).any()}}
    log = [{"step": 0, **evaluate()}]
    print(json.dumps(log[-1]), flush=True)
    t0 = time.time()
    for step in range(1, steps + 1):
        pick = torch.multinomial(wts, a.batch, replacement=True) if wts is not None else torch.randint(len(tr), (a.batch,))
        idx = tr[pick]
        p, q = m(W[idx], B[idx], stm[idx], bucket[idx])
        loss = ((sig(blend(p, q)) - sig(tgt[idx])) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps:
            log.append({"step": step, "loss": float(loss.detach()), **evaluate(), "sec": round(time.time() - t0)})
            print(json.dumps(log[-1]), flush=True)
    torch.save(m.state_dict(), os.path.join(a.out, "student.pt"))
    net, entries = m.export(base)
    open(os.path.join(a.out, "net.nqc"), "wb").write(pack.pack(entries))
    name = sf18.save(net, os.path.join(a.out, "net.nnue"))
    size = pack.size_report(entries)
    json.dump({"args": vars(a), "log": log, "sf_name": name, **size}, open(os.path.join(a.out, "train.json"), "w"), indent=1)
    print(name, size)


if __name__ == "__main__":
    main()
