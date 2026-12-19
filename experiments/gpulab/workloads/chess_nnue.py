# SPDX-License-Identifier: GPL-3.0-or-later (written from Stockfish 18; see LICENSING.md)
"""Chess workload: batched NNUE position evaluation (Stockfish 18 small-net layout).

Lives apart from the shared layer. It needs a Chess Evolution Lab checkout (for the
reference model e1b/smallnet.py and the net parser nnuec/sf18.py) and a net file that
the user supplies; neither is copied here (the nets are GPL and never committed).

Variants
  exact    integer-exact arithmetic. Every sum is formed in fp32 only where all partial
           sums are integers below 2**24 (checked from the weights at build time), so the
           result is bit-identical to Stockfish's integer path on any device and in any
           summation order. Non-linear steps run on integer tensors.
  float32  the float relaxation used for training (no rounding), as SmallNet.forward.

Layout follows the lab's SmallNet (itself read from Stockfish 18 sources): HalfKAv2_hm
feature transformer of width L1, pairwise-product activation, 8 layer stacks chosen by
piece count, fc0 L1->16 (15 + 1 skip), squared+clipped ReLU, fc1 32->32, fc2 32->1.
For speed all 8 stacks are computed as one dense matmul and the bucket's slice is
gathered, instead of gathering a weight matrix per position.
"""
from __future__ import annotations

import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

STACKS, PAD_WIDTH = 8, 32
EXACT_LIMIT = 2 ** 24


def import_lab(chesslab: str):
    """(sf18 module, SmallNet class) from a Chess Evolution Lab checkout."""
    if chesslab not in sys.path:
        sys.path.insert(0, chesslab)
    from nnuec import sf18  # noqa: E402
    from e1b.smallnet import SmallNet  # noqa: E402
    return sf18, SmallNet


def random_positions(n: int, seed: int, max_ply: int = 120):
    """Positions from seeded random play (reproducible, no downloads). In-check
    positions are skipped (Stockfish never statically evaluates them)."""
    import chess
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        b = chess.Board()
        stop = rng.randrange(4, max_ply)
        for _ in range(stop):
            moves = list(b.legal_moves)
            if not moves or b.is_game_over():
                break
            # mild preference for captures keeps material varied across buckets
            caps = [m for m in moves if b.is_capture(m)]
            b.push(rng.choice(caps if caps and rng.random() < 0.3 else moves))
            if b.is_check() or b.is_game_over():
                continue
            k = b.board_fen() + (" w" if b.turn else " b")
            if rng.random() < 0.15 and k not in seen:
                seen.add(k)
                out.append(b.copy(stack=False))
                if len(out) >= n:
                    break
    return out


def read_search_dump(path: str, limit: int | None = None):
    """Positions written by the patched Stockfish (patches/sf18-evalprobe.patch) during a real
    search, with the engine's own small-net outputs: (boards, psqt, positional)."""
    import chess
    boards, ps, pos = [], [], []
    import lzma
    fh = lzma.open(path, "rt") if path.endswith(".xz") else open(path)
    for line in fh:
        fen, a, b = line.rstrip("\n").split("\t")
        boards.append(chess.Board(fen)); ps.append(int(a)); pos.append(int(b))
        if limit and len(boards) >= limit:
            break
    return boards, np.array(ps, np.int64), np.array(pos, np.int64)


def featurise(boards, sf18):
    W, B, stm, bucket = [], [], [], []
    for b in boards:
        w, bl = sf18.halfka_indices(b)
        W.append(w); B.append(bl)
        stm.append(1 if b.turn else 0)
        bucket.append((len(b.piece_map()) - 1) // 4)
    from gpulab.batching import pad_rows
    return [pad_rows(W, PAD_WIDTH), pad_rows(B, PAD_WIDTH), np.array(stm, np.int64), np.array(bucket, np.int64)]


def synthetic_tensors(l1: int, seed: int, n_features: int = 22528) -> dict:
    """Random integer weights in Stockfish's ranges for a wider student (throughput only)."""
    r = np.random.default_rng(seed)
    t = {"ft.psq": r.integers(-96, 97, (n_features, l1), dtype=np.int16),
         "ft.bias": r.integers(-64, 65, l1, dtype=np.int16),
         "ft.psqt": r.integers(-20000, 20001, (n_features, STACKS), dtype=np.int32)}
    wmax = max(8, int(127 * min(1.0, 128 / l1)))  # keeps fc0 sums inside the exact fp32 range
    for s in range(STACKS):
        t[f"s{s}.fc0.w"] = r.integers(-wmax, wmax + 1, (16, l1), dtype=np.int8)
        t[f"s{s}.fc0.bias"] = r.integers(-6000, 6001, 16, dtype=np.int32)
        t[f"s{s}.fc1.w"] = r.integers(-100, 101, (32, 32), dtype=np.int8)
        t[f"s{s}.fc1.bias"] = r.integers(-6000, 6001, 32, dtype=np.int32)
        t[f"s{s}.fc2.w"] = r.integers(-127, 128, (1, 32), dtype=np.int8)
        t[f"s{s}.fc2.bias"] = r.integers(-3000, 3001, 1, dtype=np.int32)
    return t


def exact_bounds(t: dict) -> dict:
    """Largest absolute partial sum each fp32 reduction can reach (must stay < 2**24)."""
    ft = np.abs(t["ft.psq"].astype(np.int64))
    top = -np.sort(-ft, axis=0)[:PAD_WIDTH].sum(0)               # 32 strongest features per column
    acc = int((2 * np.abs(t["ft.bias"].astype(np.int64)) + 2 * top).max())
    ps = np.abs(t["ft.psqt"].astype(np.int64))
    psq = int((-np.sort(-ps, axis=0)[:PAD_WIDTH]).sum(0).max())
    fc0 = max(int((126 * np.abs(t[f"s{s}.fc0.w"].astype(np.int64))).sum(1).max()) for s in range(STACKS))
    fc1 = max(int((127 * np.abs(t[f"s{s}.fc1.w"].astype(np.int64))).sum(1).max()) for s in range(STACKS))
    fc2 = max(int((127 * np.abs(t[f"s{s}.fc2.w"].astype(np.int64))).sum(1).max()) for s in range(STACKS))
    return {"ft_acc": acc, "psqt": psq, "fc0": fc0, "fc1": fc1, "fc2": fc2}


class BatchedNNUE(torch.nn.Module):
    def __init__(self, t: dict, exact: bool = True):
        super().__init__()
        f32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        i64 = lambda a: torch.tensor(np.asarray(a), dtype=torch.int64)
        psq, psqt = t["ft.psq"], t["ft.psqt"]
        self.n_features, self.l1 = psq.shape
        self.exact = exact
        if exact:
            b = exact_bounds(t)
            bad = {k: v for k, v in b.items() if v >= EXACT_LIMIT}
            if bad:
                raise ValueError(f"fp32 sums would exceed 2**24, exact path refused: {bad}")
        table = np.zeros((self.n_features + 1, self.l1 + STACKS), np.float32)  # last row = padding
        table[:-1, :self.l1] = psq
        table[:-1, self.l1:] = psqt
        self.register_buffer("table", f32(table))
        self.register_buffer("ft_b", f32(t["ft.bias"]))
        st = lambda k: np.stack([t[f"s{s}.{k}"] for s in range(STACKS)])
        self.register_buffer("w0", f32(st("fc0.w").reshape(STACKS * 16, self.l1)))
        self.register_buffer("w1", f32(st("fc1.w").reshape(STACKS * 32, 32)))
        self.register_buffer("w2", f32(st("fc2.w").reshape(STACKS, 32)))
        self.register_buffer("b0", i64(st("fc0.bias")) if exact else f32(st("fc0.bias")))
        self.register_buffer("b1", i64(st("fc1.bias")) if exact else f32(st("fc1.bias")))
        self.register_buffer("b2", i64(st("fc2.bias")[:, 0]) if exact else f32(st("fc2.bias")[:, 0]))
        self.weight_bytes = sum(x.numel() * x.element_size() for x in self.buffers())

    def forward(self, Wi, Bi, stm, bucket):
        n, h = Wi.shape[0], self.l1 // 2
        idx = torch.cat([Wi, Bi])
        idx = torch.where(idx < 0, self.n_features, idx)
        emb = F.embedding_bag(idx, self.table, mode="sum")        # (2n, L1+8), exact ints in fp32
        acc = 2 * self.ft_b + 2 * emb[:, :self.l1]
        ps = emb[:, self.l1:]
        s = stm.bool().unsqueeze(1)
        acc_w, acc_b, pw, pb = acc[:n], acc[n:], ps[:n], ps[n:]
        us, them = torch.where(s, acc_w, acc_b), torch.where(s, acc_b, acc_w)
        pus, pthem = torch.where(s, pw, pb), torch.where(s, pb, pw)
        bsel = bucket.unsqueeze(1)
        rows = torch.arange(n, device=Wi.device)
        if self.exact:
            pdiff = (pus.gather(1, bsel) - pthem.gather(1, bsel)).squeeze(1).long()
            psqt = torch.div(pdiff, 2, rounding_mode="trunc")
            def tf(a):
                a = a.long().clamp(0, 254)
                return torch.div(a[:, :h] * a[:, h:], 512, rounding_mode="floor")
            x = torch.cat([tf(us), tf(them)], 1).float()
            o = (x @ self.w0.T).view(n, STACKS, 16)[rows, bucket].long() + self.b0[bucket]
            sq = torch.clamp(torch.div(o[:, :15] * o[:, :15], 1 << 19, rounding_mode="floor"), max=127)
            cr = torch.clamp(torch.div(o[:, :15], 64, rounding_mode="floor"), 0, 127)
            hh = torch.cat([sq, cr, torch.zeros_like(sq[:, :2])], 1).float()
            h1 = (hh @ self.w1.T).view(n, STACKS, 32)[rows, bucket].long() + self.b1[bucket]
            h1 = torch.clamp(torch.div(h1, 64, rounding_mode="floor"), 0, 127).float()
            out = (h1 @ self.w2.T)[rows, bucket].long() + self.b2[bucket]
            fwd = torch.div(o[:, 15] * (600 * 16), 127 * 64, rounding_mode="trunc")
            return (torch.div(psqt, 16, rounding_mode="trunc"),
                    torch.div(out + fwd, 16, rounding_mode="trunc"))
        psqt = (pus.gather(1, bsel) - pthem.gather(1, bsel)).squeeze(1) / 2
        def tf(a):
            a = a.clamp(0, 254)
            return a[:, :h] * a[:, h:] / 512
        x = torch.cat([tf(us), tf(them)], 1)
        o = (x @ self.w0.T).view(n, STACKS, 16)[rows, bucket] + self.b0[bucket]
        sq = torch.clamp(o[:, :15] ** 2 / (1 << 19), max=127)
        cr = torch.clamp(o[:, :15] / 64, 0, 127)
        hh = torch.cat([sq, cr, torch.zeros_like(sq[:, :2])], 1)
        h1 = torch.clamp(((hh @ self.w1.T).view(n, STACKS, 32)[rows, bucket] + self.b1[bucket]) / 64, 0, 127)
        out = (h1 @ self.w2.T)[rows, bucket] + self.b2[bucket]
        return psqt / 16, (out + o[:, 15] * (600 * 16) / (127 * 64)) / 16


class ChessNNUE:
    """Workload: the real small net (reference = the lab's SmallNet), or a synthetic wider
    student (reference = the same exact model on CPU; cross-device hashes must match)."""

    def __init__(self, chesslab: str, net: str | None = None, l1: int | None = None,
                 positions: int = 16384, seed: int = 7, variants=("exact", "float32"),
                 search_dump: str | None = None):
        self.sf18, self.SmallNet = import_lab(chesslab)
        self.variants = tuple(variants)
        self.seed = seed
        t0 = time.perf_counter()
        self.engine_ref = None
        self.source = "seeded random play"
        if search_dump:
            boards, eps, epos = read_search_dump(search_dump, positions)
            self.engine_ref = [eps, epos]
            self.source = f"Stockfish 18 search dump {os.path.basename(search_dump)}"
            positions = len(boards)
        else:
            boards = random_positions(positions, seed)
        t1 = time.perf_counter()
        self.inputs = featurise(boards, self.sf18)
        t2 = time.perf_counter()
        self.featurise_us = (t2 - t1) / positions * 1e6
        self.gen_s = t1 - t0
        if net:
            from gpulab.repro import file_hash
            self.t = self.sf18.load(net).t
            self.net_sha = file_hash(net)[:12]
            self.name = f"chess_nnue_{os.path.basename(net).split('.')[0]}"
            self.synthetic = False
        else:
            self.t = synthetic_tensors(l1, seed)
            self.net_sha = None
            self.name = f"chess_nnue_synthetic_L1_{l1}"
            self.synthetic = True
        self._ref_model = None

    def host_inputs(self):
        return self.inputs

    def build(self, dev, variant):
        return BatchedNNUE(self.t, exact=(variant == "exact")).to(dev).eval()

    def reference(self, inputs):
        """The lab's own SmallNet (int64 path for exact, float path for float32). Synthetic
        nets have no lab reference; their CPU exact output is the reference instead and the
        GPU run must reproduce its hash."""
        Wi, Bi, stm, bucket = (torch.from_numpy(a) for a in inputs)
        outs = {"exact": [], "float32": []}
        with torch.inference_mode():
            if self.synthetic:
                m = BatchedNNUE(self.t, exact=True)
                ref = m(Wi, Bi, stm, bucket)
                return [r.numpy() for r in ref] * 2
            if self._ref_model is None:
                self._ref_model = self.SmallNet(self.t)
            for s in range(0, len(Wi), 1024):
                sl = slice(s, s + 1024)
                a = self._ref_model.forward_int(Wi[sl], Bi[sl], stm[sl], bucket[sl])
                b = self._ref_model.forward(Wi[sl], Bi[sl], stm[sl], bucket[sl])
                outs["exact"].append([x.numpy() for x in a])
                outs["float32"].append([x.numpy() for x in b])
        cat = lambda L: [np.concatenate([o[i] for o in L]) for i in range(2)]
        return cat(outs["exact"]) + cat(outs["float32"])

    def compare(self, variant, out, ref):
        if variant == "exact":
            r = ref[:2]
            same = [bool(np.array_equal(o.astype(np.int64), x.astype(np.int64))) for o, x in zip(out, r)]
            mism = int(sum((o.astype(np.int64) != x.astype(np.int64)).sum() for o, x in zip(out, r)))
            rec = {"pass": all(same), "check": "bit-identical psqt and positional outputs vs "
                   + ("CPU exact model" if self.synthetic else "lab SmallNet.forward_int (Stockfish integer path)"),
                   "mismatches": mism}
            if self.engine_ref is not None and not self.synthetic:
                n = len(out[0])
                em = int(sum((o.astype(np.int64) != e[:n]).sum() for o, e in zip(out, self.engine_ref)))
                rec["engine_mismatches"] = em
                rec["check"] += " and vs Stockfish 18's own outputs logged during search"
                rec["pass"] = rec["pass"] and em == 0
            return rec
        if self.synthetic:
            # float relaxation vs exact: informative only
            d = max(float(np.abs(o - x).max()) for o, x in zip(out, ref[:2]))
            return {"pass": True, "check": "float relaxation; distance to exact path is informative",
                    "max_abs_vs_exact": round(d, 3)}
        r = ref[2:]
        d = max(float(np.abs(o - x).max()) for o, x in zip(out, r))
        scale = max(float(np.abs(x).max()) for x in r)
        return {"pass": d <= 1e-4 * max(1.0, scale), "check": "float path vs lab SmallNet.forward, rel tol 1e-4",
                "max_abs_diff": d, "output_scale": round(scale, 1)}

    def describe(self):
        b = exact_bounds(self.t)
        return {"net_sha256_12": self.net_sha, "synthetic": self.synthetic,
                "l1": int(self.t["ft.psq"].shape[1]), "positions": len(self.inputs[0]),
                "position_source": self.source,
                "position_seed": self.seed,
                "python_featurise_us_per_position": round(self.featurise_us, 1),
                "exact_bounds": b, "exact_limit": EXACT_LIMIT}
