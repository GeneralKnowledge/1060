"""Build a distillation set: positions -> HalfKAv2_hm feature indices + the original
net's exact outputs (teacher). Positions come from game PGNs and opening EPDs; any
FEN in --exclude (the evaluation set) is left out.

python3 e1b/data.py --out data.npz --pgn a.pgn b.pgn --epd book.epd --epd-n 400000 --exclude positions-v1.tsv
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import chess
import chess.pgn
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnuec import sf18  # noqa: E402
from e1b.smallnet import SmallNet  # noqa: E402


def key(fen: str) -> str:
    return " ".join(fen.split()[:4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--net", required=True, help="original small net (teacher)")
    ap.add_argument("--pgn", nargs="*", default=[])
    ap.add_argument("--epd")
    ap.add_argument("--epd-n", type=int, default=0)
    ap.add_argument("--exclude")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--include-check", action="store_true",
                    help="keep in-check positions (Stockfish never statically evaluates them)")
    ap.add_argument("--teacher", choices=["small", "big"], default="small",
                    help="small = exact torch model of --net; big = Stockfish's big net via the patched binary")
    ap.add_argument("--sf", help="patched Stockfish (needed for --teacher big)")
    ap.add_argument("--big-net", help="big net file (for --teacher big)")
    a = ap.parse_args()
    excl = set()
    if a.exclude:
        excl = {key(l.split("\t")[1]) for l in open(a.exclude)}
    seen, boards, game_of = set(), [], []

    def add(b, gid):
        k = key(b.fen())
        if k in excl or k in seen or (b.is_check() and not a.include_check):
            return
        seen.add(k)
        boards.append(b.copy(stack=False))
        game_of.append(gid)

    gid = 0
    for p in a.pgn:
        with open(p) as fh:
            while (g := chess.pgn.read_game(fh)) is not None:
                b = g.board()
                for mv in g.mainline_moves():
                    b.push(mv)
                    add(b, gid)
                gid += 1
    n_games = len(boards)
    if a.epd and a.epd_n:
        lines = open(a.epd).readlines()
        for line in random.Random(a.seed).sample(lines, a.epd_n):
            add(chess.Board(" ".join(line.split()[:4]) + " 0 1"), gid)   # each book line = own "game"
            gid += 1
    N = len(boards)
    W = np.full((N, 32), -1, np.int16 if sf18.PSQ_DIMS < 32768 else np.int32)
    B = np.full((N, 32), -1, W.dtype)
    stm = np.zeros(N, np.int8)
    bucket = np.zeros(N, np.int8)
    for i, b in enumerate(boards):
        w, bl = sf18.halfka_indices(b)
        W[i, :len(w)] = w
        B[i, :len(bl)] = bl
        stm[i] = 1 if b.turn else 0
        bucket[i] = (len(b.piece_map()) - 1) // 4
    ps, po = [], []
    if a.teacher == "big":
        from e1.evalerr import raw_evals
        for s in range(0, N, 50000):
            r = raw_evals(a.sf, [b.fen() for b in boards[s:s + 50000]], a.big_net, a.net)
            ps.append(r[:, 0]); po.append(r[:, 1])
    else:
        m = SmallNet(sf18.load(a.net).t)
        for s in range(0, N, 8192):
            sl = slice(s, s + 8192)
            p, q = m.forward_int(torch.from_numpy(W[sl].astype(np.int64)), torch.from_numpy(B[sl].astype(np.int64)),
                                 torch.from_numpy(stm[sl].astype(np.int64)), torch.from_numpy(bucket[sl].astype(np.int64)))
            ps.append(p.numpy()); po.append(q.numpy())
    pieces = np.array([len(b.piece_map()) - 2 for b in boards])
    phase = np.where(pieces >= 26, 0, np.where(pieces >= 12, 1, 2)).astype(np.int8)   # as e1/positions.py
    check = np.array([b.is_check() for b in boards], np.bool_)
    np.savez_compressed(a.out, W=W, B=B, stm=stm, bucket=bucket, game=np.array(game_of, np.int32),
                        phase=phase, check=check, pieces=np.array([len(b.piece_map()) for b in boards], np.int8),
                        teacher=np.array(a.teacher),
                        psqt=np.concatenate(ps).astype(np.int32), pos=np.concatenate(po).astype(np.int32))
    print(f"{N} positions ({n_games} from games), saved {a.out}")


if __name__ == "__main__":
    main()
