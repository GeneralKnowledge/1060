"""Stockfish 18 small net (HalfKAv2_hm x128 -> 8 layer stacks) in PyTorch.

`forward_int` reproduces Stockfish's integer arithmetic (to check the model against
the engine's own raw outputs); `forward` is the float relaxation used for training
(same ops, no rounding), with optional fake-quantised FT weights.
Read from Stockfish 18 sources: nnue_feature_transformer.h (transform), network.cpp
(bucket, OutputScale), nnue_architecture.h (propagate), layers/*.h.
"""

from __future__ import annotations

import numpy as np
import torch

L1, STACKS = 128, 8


def batch_features(boards, sf18):
    """-> (white idx list, black idx list, stm is white, bucket) as padded tensors."""
    W, B, stm, bucket = [], [], [], []
    for b in boards:
        w, bl = sf18.halfka_indices(b)
        W.append(w); B.append(bl)
        stm.append(1 if b.turn else 0)
        bucket.append((len(b.piece_map()) - 1) // 4)
    def pad(lst):
        m = max(len(x) for x in lst)
        idx = np.full((len(lst), m), -1, np.int64)
        for i, x in enumerate(lst):
            idx[i, :len(x)] = x
        return torch.from_numpy(idx)
    return pad(W), pad(B), torch.tensor(stm), torch.tensor(bucket)


class SmallNet(torch.nn.Module):
    def __init__(self, t: dict):
        super().__init__()
        f = lambda a: torch.nn.Parameter(torch.tensor(np.asarray(a), dtype=torch.float32))
        self.ft_w = f(t["ft.psq"])                    # (22528, 128), file units
        self.ft_b = f(t["ft.bias"])
        self.psqt = f(t["ft.psqt"])                   # (22528, 8)
        self.w0 = f(np.stack([t[f"s{s}.fc0.w"] for s in range(STACKS)]))
        self.b0 = f(np.stack([t[f"s{s}.fc0.bias"] for s in range(STACKS)]))
        self.w1 = f(np.stack([t[f"s{s}.fc1.w"] for s in range(STACKS)]))
        self.b1 = f(np.stack([t[f"s{s}.fc1.bias"] for s in range(STACKS)]))
        self.w2 = f(np.stack([t[f"s{s}.fc2.w"] for s in range(STACKS)]))
        self.b2 = f(np.stack([t[f"s{s}.fc2.bias"] for s in range(STACKS)]))
        self.ft_quant = None                           # callable: weight -> fake-quant weight

    @staticmethod
    def _gather_sum(table, idx):
        mask = (idx >= 0).unsqueeze(-1).to(table.dtype)
        return (table[idx.clamp(min=0)] * mask).sum(1)

    def _acc(self, idx, wt):
        return 2 * self.ft_b + 2 * self._gather_sum(wt, idx)

    # ---- exact integer path (int64 tensors, no grad) --------------------------------
    @torch.no_grad()
    def forward_int(self, Wi, Bi, stm, bucket):
        wt = self.ft_w.round().long()
        acc_w = 2 * self.ft_b.round().long() + 2 * self._gather_sum(wt, Wi)
        acc_b = 2 * self.ft_b.round().long() + 2 * self._gather_sum(wt, Bi)
        ps = self.psqt.round().long()
        pw, pb = self._gather_sum(ps, Wi), self._gather_sum(ps, Bi)
        s = stm.bool().unsqueeze(1)
        us, them = torch.where(s, acc_w, acc_b), torch.where(s, acc_b, acc_w)
        pus, pthem = torch.where(s, pw, pb), torch.where(s, pb, pw)
        bsel = bucket.unsqueeze(1)
        psqt = torch.div(pus.gather(1, bsel) - pthem.gather(1, bsel), 2, rounding_mode="trunc").squeeze(1)
        def tf(a):
            a = a.clamp(0, 254)
            return torch.div(a[:, :64] * a[:, 64:], 512, rounding_mode="floor")
        x = torch.cat([tf(us), tf(them)], 1)                       # (N,128) uint8 range
        w0, b0 = self.w0.round().long()[bucket], self.b0.round().long()[bucket]
        o = b0 + torch.einsum("noi,ni->no", w0, x)
        sq = torch.clamp(torch.div(o[:, :15] * o[:, :15], 1 << 19, rounding_mode="floor"), max=127)
        cr = torch.clamp(torch.div(o[:, :15], 64, rounding_mode="floor"), 0, 127)
        h = torch.cat([sq, cr, torch.zeros_like(sq[:, :2])], 1)    # 32 inputs, last two 0
        w1, b1 = self.w1.round().long()[bucket], self.b1.round().long()[bucket]
        h1 = torch.clamp(torch.div(b1 + torch.einsum("noi,ni->no", w1, h), 64, rounding_mode="floor"), 0, 127)
        w2, b2 = self.w2.round().long()[bucket], self.b2.round().long()[bucket]
        out = b2[:, 0] + torch.einsum("noi,ni->no", w2, h1)[:, 0]
        fwd = torch.div(o[:, 15] * (600 * 16), 127 * 64, rounding_mode="trunc")
        pos = out + fwd
        return (torch.div(psqt, 16, rounding_mode="trunc"),
                torch.div(pos, 16, rounding_mode="trunc"))

    # ---- float training path -----------------------------------------------------------
    def forward(self, Wi, Bi, stm, bucket):
        wt = self.ft_quant(self.ft_w) if self.ft_quant else self.ft_w
        acc_w, acc_b = self._acc(Wi, wt), self._acc(Bi, wt)
        pw, pb = self._gather_sum(self.psqt, Wi), self._gather_sum(self.psqt, Bi)
        s = stm.bool().unsqueeze(1)
        us, them = torch.where(s, acc_w, acc_b), torch.where(s, acc_b, acc_w)
        pus, pthem = torch.where(s, pw, pb), torch.where(s, pb, pw)
        bsel = bucket.unsqueeze(1)
        psqt = (pus.gather(1, bsel) - pthem.gather(1, bsel)).squeeze(1) / 2
        def tf(a):
            a = a.clamp(0, 254)
            return a[:, :64] * a[:, 64:] / 512
        x = torch.cat([tf(us), tf(them)], 1)
        o = self.b0[bucket] + torch.einsum("noi,ni->no", self.w0[bucket], x)
        sq = torch.clamp(o[:, :15] ** 2 / (1 << 19), max=127)
        cr = torch.clamp(o[:, :15] / 64, 0, 127)
        h = torch.cat([sq, cr, torch.zeros_like(sq[:, :2])], 1)
        h1 = torch.clamp((self.b1[bucket] + torch.einsum("noi,ni->no", self.w1[bucket], h)) / 64, 0, 127)
        out = self.b2[bucket][:, 0] + torch.einsum("noi,ni->no", self.w2[bucket], h1)[:, 0]
        pos = out + o[:, 15] * (600 * 16) / (127 * 64)
        return psqt / 16, pos / 16
