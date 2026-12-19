"""Count how often each HalfKAv2_hm input feature is active in a set of games
(calibration data for tiered variants). python3 e1/usage.py OUT.npy GAMES.pgn..."""

import os
import sys

import chess.pgn
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnuec import sf18  # noqa: E402

cnt = np.zeros(sf18.PSQ_DIMS, np.int64)
n = 0
for path in sys.argv[2:]:
    with open(path) as fh:
        while (g := chess.pgn.read_game(fh)) is not None:
            b = g.board()
            for mv in g.mainline_moves():
                b.push(mv)
                n += 1
                for idx in sf18.halfka_indices(b):
                    np.add.at(cnt, idx, 1)
np.save(sys.argv[1], cnt)
print(f"{n} positions, {(cnt == 0).sum()} of {cnt.size} features never active")
