"""Build a fixed, reproducible evaluation position set from opening EPDs and game PGNs.

Positions are bucketed by phase (piece count without kings) so endgame and
middlegame regressions can be reported separately. In-check positions are skipped
(Stockfish never statically evaluates them).
"""

from __future__ import annotations

import argparse
import random

import chess
import chess.pgn


def phase(board: chess.Board) -> str:
    n = len(board.piece_map()) - 2
    return "opening" if n >= 26 else "middlegame" if n >= 12 else "endgame"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epd", required=True)
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--per-phase", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pools = {"opening": [], "middlegame": [], "endgame": []}
    with open(a.epd) as f:
        lines = f.readlines()
    for line in rng.sample(lines, 20000):
        b = chess.Board(" ".join(line.split()[:4]) + " 0 1")
        if not b.is_check():
            pools[phase(b)].append(b.fen())
    with open(a.pgn) as f:
        while (g := chess.pgn.read_game(f)) is not None:
            b = g.board()
            for mv in g.mainline_moves():
                b.push(mv)
                if not b.is_check() and not b.is_game_over():
                    pools[phase(b)].append(b.fen())
    with open(a.out, "w") as f:
        for ph, pool in pools.items():
            pool = sorted(set(pool))
            pick = rng.sample(pool, min(a.per_phase, len(pool)))
            print(ph, len(pool), "->", len(pick))
            for fen in pick:
                f.write(f"{ph}\t{fen}\n")


if __name__ == "__main__":
    main()
