"""Teacher-control labels: the same positions as a distillation dataset, but the target is the
ORIGINAL small net's own search score (fixed nodes) instead of another net's static eval.

Positions are decoded from the stored HalfKAv2_hm indices. Those indices cannot tell a position
from its left-right mirror and carry no castling or en-passant rights, so the decoded board is
the canonical mirror (white king on files e-h) with no castling rights; the decoding is checked
by re-encoding every position to the identical feature set. The UCI centipawn score is turned
back into Stockfish internal units with SF18's own win-rate model (uci.cpp: cp = 100 * v / a), then
evaluate()'s material scaling is undone so the target is on the raw net-output scale of the other teachers.

python3 e1b/search_labels.py --data distill-big.npz --sf SF --net ORIG.nnue --nodes 5000 \
    --workers 2 --out distill-ctrl.npz
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e1.decisions import Engine  # noqa: E402
from nnuec import sf18  # noqa: E402

PS_NB = 11 * 64
MATE_INTERNAL = 4000


def decode(w_idx, stm, b_idx=None) -> chess.Board:
    w = [int(i) for i in w_idx if i >= 0]
    kb = w[0] // PS_NB
    b = chess.Board(None)
    kings = []
    for i in w:
        rem = i % PS_NB
        base, sq = divmod(rem, 64)
        if base == 10:
            kings.append(sq)
        else:
            b.set_piece_at(sq, chess.Piece(base // 2 + 1, chess.WHITE if base % 2 == 0 else chess.BLACK))
    # the white king is the king whose bucket matches the white-perspective bucket
    # try both king assignments; keep the one that re-encodes to the stored features
    want_b = sorted(int(x) for x in b_idx if x >= 0) if b_idx is not None else None
    for wk, bk in ((kings[0], kings[1]), (kings[1], kings[0])):
        if sf18._KB[wk] != kb:
            continue
        c = b.copy()
        c.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        c.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        c.turn = bool(stm)
        c.castling_rights = 0
        w2, b2 = sf18.halfka_indices(c)
        if sorted(w2) == sorted(w) and (want_b is None or sorted(b2) == want_b):
            return c
    raise ValueError("no consistent decoding")


def to_internal(cp, board):
    mat = (len(board.pieces(chess.PAWN, 1)) + len(board.pieces(chess.PAWN, 0))
           + 3 * (len(board.pieces(chess.KNIGHT, 1)) + len(board.pieces(chess.KNIGHT, 0))
                  + len(board.pieces(chess.BISHOP, 1)) + len(board.pieces(chess.BISHOP, 0)))
           + 5 * (len(board.pieces(chess.ROOK, 1)) + len(board.pieces(chess.ROOK, 0)))
           + 9 * (len(board.pieces(chess.QUEEN, 1)) + len(board.pieces(chess.QUEEN, 0))))
    m = min(max(mat, 17), 78) / 58.0
    a = ((-72.32565836 * m + 185.93832038) * m - 144.58862193) * m + 416.44950446
    return cp * a / 100.0


def work(job):
    lo, hi, path, sf, net, nodes = job
    d = np.load(path)
    W, B, stm = d["W"][lo:hi], d["B"][lo:hi], d["stm"][lo:hi]
    e = Engine(sf, "small", net)
    out = np.zeros(hi - lo, np.int32)
    bad = 0
    for i in range(hi - lo):
        try:
            b = decode(W[i], stm[i], B[i])
        except ValueError:
            bad += 1
            out[i] = 0
            continue
        _, lines = e.go(b.fen(), nodes)
        v = lines.get(1, (0, None))[0]
        if abs(v) >= 90000:       # mate score from decisions.Engine
            iv = MATE_INTERNAL if v > 0 else -MATE_INTERNAL
        else:
            iv = max(-MATE_INTERNAL, min(MATE_INTERNAL, to_internal(v, b)))
        # undo SF18 evaluate()'s material scaling, v = nnue * (77871 + material) / 77871, so the target
        # is on the same raw-output scale as the static-eval teachers (optimism/complexity ignored)
        npm = sum(len(b.pieces(t, c)) * v for t, v in ((2, 781), (3, 825), (4, 1276), (5, 2538)) for c in (0, 1))
        mat = 534 * (len(b.pieces(1, 0)) + len(b.pieces(1, 1))) + npm
        raw = iv * 77871 / (77871 + mat)
        out[i] = int(round(raw * 128 / 131))   # stored as 'pos' with psqt = 0 so blend() gives raw
    e.close()
    return lo, out, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sf", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--nodes", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = dict(np.load(a.data))
    n = len(d["stm"]) if not a.limit else a.limit
    jobs = [(s, min(s + a.chunk, n), a.data, a.sf, a.net, a.nodes) for s in range(0, n, a.chunk)]
    pos = np.zeros(n, np.int32)
    bad = 0
    with Pool(a.workers) as p:
        for k, (lo, out, b) in enumerate(p.imap_unordered(work, jobs)):
            pos[lo:lo + len(out)] = out
            bad += b
            print(f"{k + 1}/{len(jobs)} chunks, decode mismatches {bad}", flush=True)
    if a.limit:
        d = {k: v[:n] if hasattr(v, "__len__") and len(getattr(v, "shape", ())) and v.shape[0] == len(d["stm"]) else v
             for k, v in d.items()}
    d["psqt"] = np.zeros(n, np.int32)
    d["pos"] = pos
    d["teacher"] = np.array(f"small-search-{a.nodes}")
    np.savez_compressed(a.out, **d)
    print(f"saved {a.out}: {n} positions, decode mismatches {bad}")


if __name__ == "__main__":
    main()
