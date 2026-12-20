"""Static evaluation error of a compressed net against the original, per phase.

Uses the chesslab Stockfish patch's `rawevals` command: for each FEN it prints
(psqt, positional) of the big and the small net, side-to-move view, internal units.
The net output compared is Stockfish's own blend (125*psqt + 131*positional)/128.
"""

from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np

BIG, SMALL = "nn-c288c895ea92.nnue", "nn-37f18f62d772.nnue"


def raw_evals(sf: str, fens: list[str], big: str, small: str) -> np.ndarray:
    with tempfile.NamedTemporaryFile("w", suffix=".fen", delete=False) as f:
        f.write("\n".join(fens) + "\n")
        path = f.name
    cmds = (f"setoption name EvalFile value {big}\nsetoption name EvalFileSmall value {small}\n"
            f"isready\nrawevals {path}\nquit\n")
    out = subprocess.run([sf], input=cmds, capture_output=True, text=True).stdout
    os.unlink(path)
    rows = []
    for line in out.splitlines():
        p = line.split()
        if len(p) == 4 and all(x.lstrip("-").isdigit() for x in p):
            rows.append([int(x) for x in p])
    a = np.array(rows, dtype=np.int64)
    if len(a) != len(fens):
        raise RuntimeError(f"got {len(a)} evals for {len(fens)} positions:\n{out[-2000:]}")
    return a


def blend(a: np.ndarray, which: str) -> np.ndarray:
    psqt, pos = (a[:, 0], a[:, 1]) if which == "big" else (a[:, 2], a[:, 3])
    return (125 * psqt + 131 * pos) / 128


def compare(ref: np.ndarray, cand: np.ndarray) -> dict:
    d = cand - ref
    sig = np.abs(ref) > 50
    rr = np.argsort(np.argsort(ref)); rc = np.argsort(np.argsort(cand))
    return {
        "n": int(len(ref)),
        "mae": float(np.abs(d).mean()),
        "rmse": float(np.sqrt((d ** 2).mean())),
        "mae_rel": float(np.abs(d).mean() / max(np.abs(ref).mean(), 1e-9)),
        "pearson": float(np.corrcoef(ref, cand)[0, 1]),
        "spearman": float(np.corrcoef(rr, rc)[0, 1]),
        "sign_agree": float((np.sign(ref[sig]) == np.sign(cand[sig])).mean()) if sig.any() else 1.0,
    }


def load_positions(path: str) -> tuple[list[str], list[str]]:
    phases, fens = [], []
    for line in open(path):
        ph, fen = line.rstrip("\n").split("\t")
        phases.append(ph)
        fens.append(fen)
    return phases, fens


def report(ref_raw, cand_raw, phases, which) -> dict:
    ref, cand = blend(ref_raw, which), blend(cand_raw, which)
    ph = np.array(phases)
    out = {"all": compare(ref, cand)}
    for p in ("opening", "middlegame", "endgame"):
        m = ph == p
        if m.any():
            out[p] = compare(ref[m], cand[m])
    return out
