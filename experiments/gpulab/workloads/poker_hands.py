"""Poker workloads for the GPU benchmark: seven-card hand evaluation and Monte Carlo equity.

Batched tensor code (runs on CPU or GPU through the shared layer); the references are the
Poker Evolution Lab's own phevaluator path (poker/strategy/fasteval.py `ev`), so agreement is
measured against what the lab's simulator and agents use.

Cards are integers 0..51 with rank = c // 4 (0 = deuce .. 12 = ace) and suit = c % 4, which is
phevaluator's own card id (checked in tests).

hand_key(): a strength key per 7-card hand, larger = stronger. It is not phevaluator's number,
so agreement is checked as an order isomorphism: equal keys exactly where phevaluator ranks are
equal, and key order the reverse of rank order (phevaluator: lower = stronger). That is all a
showdown needs.

Equity uses pre-drawn samples so CPU and GPU see identical cards: draws are made once from a
seeded generator, and each result is an integer (pot share x 60, as ties split among at most 6
players), so CPU and GPU must agree exactly, not approximately.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

B13 = [13 ** i for i in range(5)][::-1]      # kicker weights, most significant first
CAT = 13 ** 5
SHARE = 60                                  # lcm(1..6): pot share numerator for up to 6 tied players


def _top_bits(mask: torch.Tensor, k: int) -> list[torch.Tensor]:
    """The k highest set bit positions (0..12) of a 13-bit mask, -1 where fewer exist."""
    out, m = [], mask.clone()
    for _ in range(k):
        has = m > 0
        hi = torch.where(has, torch.floor(torch.log2(m.clamp(min=1).double())).long(), torch.full_like(m, -1))
        out.append(hi)
        m = torch.where(has, m - (torch.ones_like(m) << hi.clamp(min=0)), m)
    return out


def _straight_top(mask: torch.Tensor) -> torch.Tensor:
    """Highest straight's top rank (0..12, wheel = 3), -1 if none."""
    m = (mask << 1) | ((mask >> 12) & 1)    # 14 bits, bit 0 = ace low
    s = m & (m >> 1) & (m >> 2) & (m >> 3) & (m >> 4)
    hi = torch.where(s > 0, torch.floor(torch.log2(s.clamp(min=1).double())).long(), torch.full_like(s, -1))
    return torch.where(hi >= 0, hi + 3, hi)   # bit i of s = straight on 14-bit ranks i..i+4 -> top rank (i+4)-1


def hand_key(cards: torch.Tensor) -> torch.Tensor:
    """cards (..., 7) int64 -> key (...) int64, larger = stronger."""
    shp = cards.shape[:-1]
    c = cards.reshape(-1, cards.shape[-1])
    n = c.shape[0]
    rank, suit = c // 4, c % 4
    ar13 = torch.arange(13, device=c.device)
    cnt = (rank.unsqueeze(-1) == ar13).sum(1)                             # (n,13)
    one = torch.ones(1, dtype=torch.long, device=c.device)
    bit = (one << rank)                                                   # (n,7)
    rmask = ((cnt > 0).long() * (one << ar13)).sum(1)                     # 13-bit rank mask (no int64 matmul on CUDA)
    smask = torch.zeros(n, 4, dtype=torch.long, device=c.device)
    for s in range(4):
        smask[:, s] = (bit * (suit == s)).sum(1)                          # distinct ranks, so sum = OR
    scount = (suit.unsqueeze(-1) == torch.arange(4, device=c.device)).sum(1)
    fl_suit = scount.argmax(1)
    has_fl = scount.max(1).values >= 5
    fmask = smask.gather(1, fl_suit.unsqueeze(1)).squeeze(1) * has_fl
    sf_top = _straight_top(fmask)
    st_top = _straight_top(rmask)

    # ranks sorted by (count, rank) descending
    pri = torch.where(cnt > 0, cnt * 16 + ar13, torch.full_like(cnt, -1))
    pv, order = pri.sort(1, descending=True)
    cs = torch.where(pv >= 0, pv // 16, torch.zeros_like(pv))
    rs = torch.where(pv >= 0, order, torch.full_like(order, -1))
    r = [rs[:, i] for i in range(5)]
    c1, c2 = cs[:, 0], cs[:, 1]

    def key(cat, ks):
        k = torch.full((n,), cat * CAT, dtype=torch.long, device=c.device)
        for w, v in zip(B13, ks):
            k = k + w * v.clamp(min=0)
        return k

    fl5 = _top_bits(fmask, 5)
    k_sf = key(8, [sf_top])
    k_quad = key(7, [r[0], torch.maximum(r[1], r[2])])
    k_fh = key(6, [r[0], r[1]])
    k_fl = key(5, fl5)
    k_st = key(4, [st_top])
    k_tr = key(3, [r[0], r[1], r[2]])
    k_2p = key(2, [r[0], r[1], torch.maximum(r[2], r[3])])
    k_p = key(1, [r[0], r[1], r[2], r[3]])
    k_hi = key(0, [r[0], r[1], r[2], r[3], r[4]])
    out = k_hi
    out = torch.where(c1 == 2, k_p, out)
    out = torch.where((c1 == 2) & (c2 == 2), k_2p, out)
    out = torch.where(c1 == 3, k_tr, out)
    out = torch.where(st_top >= 0, k_st, out)
    out = torch.where(has_fl, k_fl, out)
    out = torch.where((c1 == 3) & (c2 >= 2), k_fh, out)
    out = torch.where(c1 == 4, k_quad, out)
    out = torch.where(sf_top >= 0, k_sf, out)
    return out.reshape(shp)


def import_lab(pokerlab: str):
    if pokerlab not in sys.path:
        sys.path.insert(0, pokerlab)
    from poker.strategy.fasteval import ev  # noqa: E402
    return ev


def order_isomorphic(keys: np.ndarray, ranks: np.ndarray) -> dict:
    o = np.argsort(keys, kind="stable")
    k, r = keys[o], ranks[o]
    same_k, same_r = k[1:] == k[:-1], r[1:] == r[:-1]
    tie_mismatch = int((same_k != same_r).sum())
    order_viol = int((r[1:] > r[:-1]).sum())   # stronger key must never have a worse (larger) rank
    return {"tie_mismatches": tie_mismatch, "order_violations": order_viol,
            "distinct_keys": int(len(np.unique(k))), "distinct_ranks": int(len(np.unique(r)))}


def random_hands(n: int, seed: int) -> np.ndarray:
    """n random 7-card hands plus every 5-card category forced at least ~1% of the time."""
    r = np.random.default_rng(seed)
    h = np.argsort(r.random((n, 52)), 1)[:, :7].astype(np.int64)
    # enrich rare categories: straight flushes / quads / full houses built deliberately
    m = max(1, n // 100)
    for j in range(m):                      # straight flushes incl. wheel and royal
        top, s = r.integers(3, 13), r.integers(0, 4)
        ranks = [12 if (top == 3 and i == 4) else (top - i) for i in range(5)]
        cards = [rk * 4 + s for rk in ranks]
        rest = [c for c in r.permutation(52) if c not in cards][:2]
        h[j] = cards + rest
    for j in range(m, 2 * m):               # quads
        rk = r.integers(0, 13)
        cards = [rk * 4 + s for s in range(4)]
        rest = [c for c in r.permutation(52) if c not in cards][:3]
        h[j] = cards + rest
    for j in range(2 * m, 3 * m):           # full houses / double trips
        a, b = r.choice(13, 2, replace=False)
        cards = [a * 4 + s for s in r.choice(4, 3, replace=False)] + [b * 4 + s for s in r.choice(4, 3, replace=False)]
        rest = [c for c in r.permutation(52) if c not in cards][:1]
        h[j] = cards + rest
    return r.permutation(h)


class HandEval:
    """Workload: batched 7-card evaluation; reference = the lab's phevaluator `ev`."""
    variants = ("exact",)

    def __init__(self, pokerlab: str, hands: int = 1_000_000, seed: int = 21):
        self.ev = import_lab(pokerlab)
        self.seed = seed
        self.name = "poker_hand_eval_7card"
        self.hands = random_hands(hands, seed)

    def host_inputs(self):
        return [self.hands]

    def build(self, dev, variant):
        f = lambda c: hand_key(c)
        f.weight_bytes = 0
        return f

    def reference(self, inputs):
        ev = self.ev
        return [np.fromiter((ev(list(map(int, h))) for h in inputs[0]), np.int64, len(inputs[0]))]

    def compare(self, variant, out, ref):
        rec = order_isomorphic(out[0], ref[0])
        rec["pass"] = rec["tie_mismatches"] == 0 and rec["order_violations"] == 0
        rec["check"] = "order isomorphism with phevaluator ranks (equal keys <=> equal ranks; reversed order)"
        return rec

    def describe(self):
        return {"hands": len(self.hands), "seed": self.seed, "enriched_rare_categories": "3% (SF, quads, FH)"}


# ---------------------------------------------------------------------------------------------
# Monte Carlo equity on pre-drawn samples
# ---------------------------------------------------------------------------------------------

def make_spots(n: int, seed: int, samples: int, max_opp: int = 5):
    """n decision spots (hole, board, n_opp) with streets spread like a 6-max game, plus for each
    `samples` draws of the unseen cards: the board completion and the opponents' hole cards."""
    r = np.random.default_rng(seed)
    street = r.choice(4, n, p=[0.45, 0.25, 0.17, 0.13])
    n_board = np.array([0, 3, 4, 5])[street]
    n_opp = r.integers(1, max_opp + 1, n)
    perm = np.argsort(r.random((n, 52)), 1)
    hole = perm[:, :2]
    board = np.full((n, 5), -1, np.int64)
    for i in range(n):
        board[i, :n_board[i]] = perm[i, 2:2 + n_board[i]]
    dead = perm[:, :7]                          # hole + up to 5 board (unused board slots stay live)
    need = 5 - n_board
    k = need + 2 * n_opp
    # per sample: a uniform permutation of the live cards; keep the first k (max 5 + 10 = 15)
    keys = r.random((n, samples, 52))
    is_dead = np.zeros((n, 52), bool)
    for i in range(n):
        is_dead[i, hole[i]] = True
        is_dead[i, board[i, :n_board[i]]] = True
    keys[np.broadcast_to(is_dead[:, None, :], keys.shape)] = 2.0
    draws = np.argsort(keys, 2)[:, :, :15].astype(np.int64)
    del dead, k
    return [hole.astype(np.int64), board, n_opp.astype(np.int64), draws]


def equity60(hole, board, n_opp, draws) -> torch.Tensor:
    """Sum over samples of pot share x 60 (integer); equity = result / (60 * samples)."""
    n, S, _ = draws.shape
    nb = (board >= 0).sum(1)
    need = 5 - nb
    # full board: known board cards, then the first `need` drawn cards
    slot = torch.arange(5, device=board.device)
    take = (slot.unsqueeze(0) - nb.unsqueeze(1)).clamp(min=0)              # index into draws for missing slots
    drawn_board = draws.gather(2, take.unsqueeze(1).expand(n, S, 5))
    full = torch.where((slot < nb.unsqueeze(1)).unsqueeze(1), board.unsqueeze(1).expand(n, S, 5), drawn_board)
    mine = hand_key(torch.cat([full, hole.unsqueeze(1).expand(n, S, 2)], 2))   # (n,S)
    best_opp = torch.full_like(mine, -1)
    ties = torch.ones_like(mine)
    o_idx = torch.arange(5, device=board.device)
    keys = []
    for o in range(5):
        a = need + 2 * o
        oc = torch.stack([draws.gather(2, a.view(n, 1, 1).expand(n, S, 1)).squeeze(2),
                          draws.gather(2, (a + 1).view(n, 1, 1).expand(n, S, 1)).squeeze(2)], 2)
        k = hand_key(torch.cat([full, oc], 2))
        keys.append(torch.where((o_idx[o] < n_opp).unsqueeze(1), k, torch.full_like(k, -1)))
    K = torch.stack(keys, 2)                                               # (n,S,5)
    win = (K <= mine.unsqueeze(2)).all(2)
    ties = 1 + (K == mine.unsqueeze(2)).sum(2)
    return torch.where(win, SHARE // ties, torch.zeros_like(ties)).sum(1)


class Equity:
    """Workload: batched Monte Carlo equity for many decision spots at once. Reference = the lab's
    equity loop (poker/strategy/equity.py) run with `ev` on the same pre-drawn cards."""
    variants = ("exact",)

    def __init__(self, pokerlab: str, spots: int = 4096, samples: int = 48, seed: int = 31):
        self.ev = import_lab(pokerlab)
        self.samples, self.seed = samples, seed
        self.name = f"poker_equity_s{samples}"
        self.inputs = make_spots(spots, seed, samples)

    def host_inputs(self):
        return self.inputs

    def build(self, dev, variant):
        f = lambda h, b, o, d: equity60(h, b, o, d)
        f.weight_bytes = 0
        return f

    def reference(self, inputs):
        """Exactly the lab's loop (first better opponent ends the sample; ties split), integer shares."""
        ev = self.ev
        hole, board, n_opp, draws = inputs
        out = np.zeros(len(hole), np.int64)
        for i in range(len(hole)):
            b = [int(c) for c in board[i] if c >= 0]
            need = 5 - len(b)
            h = [int(c) for c in hole[i]]
            tot = 0
            for s in range(draws.shape[1]):
                d = [int(c) for c in draws[i, s]]
                full = b + d[:need]
                mine = ev(full + h)
                ties, win = 1, True
                for o in range(int(n_opp[i])):
                    opp = ev(full + d[need + 2 * o: need + 2 * o + 2])
                    if opp < mine:
                        win = False
                        break
                    if opp == mine:
                        ties += 1
                if win:
                    tot += SHARE // ties
            out[i] = tot
        return [out]

    def compare(self, variant, out, ref):
        d = out[0].astype(np.int64) - ref[0]
        return {"pass": bool((d == 0).all()), "mismatched_spots": int((d != 0).sum()),
                "check": "integer pot shares x 60 identical to the lab's equity loop on the same draws"}

    def describe(self):
        return {"spots": len(self.inputs[0]), "samples": self.samples, "seed": self.seed,
                "hand_evals_per_spot_max": self.samples * 6}
