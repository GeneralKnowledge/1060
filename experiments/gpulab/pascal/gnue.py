# SPDX-License-Identifier: GPL-3.0-or-later (written from Stockfish 18; see LICENSING.md)
"""Torch-free writer for the no-CUDA kernel's files, and the Gate A edge net.

Needs only numpy and the chess lab's net parser (nnuec/sf18.py, numpy only), so the laptop can
build weights.gnue from the net it already has. The position sets (inputs + Stockfish's outputs)
are committed under results/sets/ (made in the cloud by make_sets.py); the nets and anything
derived from them stay out of git (GPL), only their sha256 is committed.

  python3 pascal/gnue.py --chesslab CL --net nn-37f18f62d772.nnue --out real.gnue
  python3 pascal/gnue.py --chesslab CL --net nn-37f18f62d772.nnue --edge --out edge.gnue [--save-nnue edge.nnue]

Edge net (Gate A, "awkward arithmetic values"): the real small net with a seeded, deterministic
transform that pushes every integer step towards its boundary while staying inside the domain
Stockfish itself computes in (int16 accumulators, int32 sums):
  feature transformer x6 plus 1% of weights at +-4000  -> accumulators far outside the 0..254 clamp,
                                                         both clamp edges hit on most lanes
  ft bias x6 plus odd shifts
  PSQT x8 plus odd offsets                             -> odd (pus - pthem): truncating /2 and /16
                                                         of negative values
  fc0/fc1/fc2: 4% of weights set to -128 or +127       -> int8 extremes (-128 never occurs in the real net)
  fc0/fc1 biases shifted by odd values down to -20001  -> negative sums: floor shifts (>>6) vs truncation,
                                                         negative skip term (truncating 9600/8128)
  fc2 bias odd and negative                            -> negative final sums, truncating /16
The reference for this net is Stockfish 18 itself (make_sets.py runs it with the edge net), not our model.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys

import numpy as np

STACKS = 8
EDGE_SEED = 20261219
ORDER = [("ft.psq", np.int16), ("ft.bias", np.int16), ("ft.psqt", np.int32), ("fc0.w", np.int8),
         ("fc0.bias", np.int32), ("fc1.w", np.int8), ("fc1.bias", np.int32), ("fc2.w", np.int8),
         ("fc2.bias", np.int32)]


def gnue_bytes(t: dict) -> bytes:
    l1 = t["ft.psq"].shape[1]
    parts = [(b"GNUE" + struct.pack("<IIII", 1, l1, t["ft.psq"].shape[0], STACKS)).ljust(256, b"\0")]
    for k, dt in ORDER:
        if k.startswith("ft."):
            a = np.asarray(t[k])
        else:
            a = np.stack([np.asarray(t[f"s{s}.{k}"]) for s in range(STACKS)])
        if k == "fc2.w":
            a = a.reshape(STACKS, 32)
        if k == "fc2.bias":
            a = a.reshape(STACKS)
        b = np.ascontiguousarray(a.astype(dt)).tobytes()
        parts.append(struct.pack("<Q", len(b)).ljust(256, b"\0"))
        parts.append(b + b"\0" * ((-len(b)) % 256))
    return b"".join(parts)


def write_gnue(t: dict, path: str) -> str:
    b = gnue_bytes(t)
    with open(path, "wb") as fh:
        fh.write(b)
    return hashlib.sha256(b).hexdigest()


def write_records(a: np.ndarray, path: str) -> None:
    a = np.ascontiguousarray(np.asarray(a).astype(np.int32))
    with open(path, "wb") as fh:
        fh.write(struct.pack("<II", a.shape[0], a.shape[1]))
        fh.write(a.tobytes())


def read_records(path: str) -> np.ndarray:
    import lzma
    op = lzma.open if path.endswith(".xz") else open
    with op(path, "rb") as fh:
        d = fh.read()
    n, per = struct.unpack("<II", d[:8])
    return np.frombuffer(d[8:], dtype=np.int32).reshape(n, per)


def _odd(rng, lo, hi, shape):
    return (rng.integers(lo // 2, hi // 2, size=shape) * 2 + 1).astype(np.int64)


def edge_tensors(t: dict, seed: int = EDGE_SEED) -> dict:
    """Deterministic edge transform of a small net's tensors (see module docstring)."""
    rng = np.random.default_rng(seed)
    e = {k: np.asarray(v).copy() for k, v in t.items()}
    ft = e["ft.psq"].astype(np.int64) * 6
    m = rng.random(ft.shape) < 0.01
    ft[m] = rng.choice([-4000, 4000], size=int(m.sum()))
    e["ft.psq"] = np.clip(ft, -16000, 16000).astype(np.int16)
    e["ft.bias"] = np.clip(e["ft.bias"].astype(np.int64) * 6 + _odd(rng, -301, 301, e["ft.bias"].shape),
                           -16000, 16000).astype(np.int16)
    e["ft.psqt"] = (e["ft.psqt"].astype(np.int64) * 8 + _odd(rng, -999, 999, e["ft.psqt"].shape)).astype(np.int32)
    for s in range(STACKS):
        for k, frac in (("fc0.w", 0.04), ("fc1.w", 0.04), ("fc2.w", 0.15)):
            w = e[f"s{s}.{k}"].astype(np.int64)
            r = rng.random(w.shape)
            w[r < frac / 2] = -128
            w[(r >= frac / 2) & (r < frac)] = 127
            e[f"s{s}.{k}"] = w.astype(np.int8)
        for k in ("fc0.bias", "fc1.bias"):
            b = e[f"s{s}.{k}"].astype(np.int64)
            e[f"s{s}.{k}"] = (b + _odd(rng, -20001, 4001, b.shape)).astype(np.int32)
        e[f"s{s}.fc2.bias"] = (-np.abs(e[f"s{s}.fc2.bias"].astype(np.int64)) * 3
                               - _odd(rng, 1001, 9001, (1,))).astype(np.int32).reshape(e[f"s{s}.fc2.bias"].shape)
    return e


def load_net(chesslab: str, net: str):
    if chesslab not in sys.path:
        sys.path.insert(0, chesslab)
    from nnuec import sf18  # noqa: E402
    return sf18, sf18.load(net)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chesslab", required=True, help="chess lab chesslab dir (for nnuec/sf18.py)")
    ap.add_argument("--net", required=True)
    ap.add_argument("--edge", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-nnue", help="also write the (edge) net as a Stockfish .nnue file")
    ap.add_argument("--expect-sha", help="refuse unless weights.gnue has this sha256")
    a = ap.parse_args()
    sf18, net = load_net(a.chesslab, a.net)
    if a.edge:
        net = net.copy()
        net.t = edge_tensors(net.t)
    sha = write_gnue(net.t, a.out)
    if a.save_nnue:
        sf18.save(net, a.save_nnue)
    print(f"{os.path.basename(a.out)} sha256 {sha}")
    if a.expect_sha and sha != a.expect_sha:
        raise SystemExit(f"sha256 {sha} != expected {a.expect_sha}")


if __name__ == "__main__":
    main()
