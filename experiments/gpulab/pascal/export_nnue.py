# SPDX-License-Identifier: GPL-3.0-or-later (written from Stockfish 18; see LICENSING.md)
"""Write the no-CUDA kernel's input files from a Stockfish 18 small net and a position set.

  weights.gnue   net arrays in the kernel's layout (derived from the GPL net: keep out of git)
  inputs.bin     66 int32 per position (features white/black, stm, bucket)
  expected.bin   2 int32 per position: Stockfish's own outputs when the positions come from a
                 search dump, else the chess lab's SmallNet.forward_int

python3 pascal/export_nnue.py --chesslab CL --net NET --search-dump results/search_evals_bench_d13.tsv.xz --out DIR
"""
from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from workloads.chess_nnue import ChessNNUE, STACKS  # noqa: E402

ORDER = [("ft.psq", np.int16), ("ft.bias", np.int16), ("ft.psqt", np.int32), ("fc0.w", np.int8),
         ("fc0.bias", np.int32), ("fc1.w", np.int8), ("fc1.bias", np.int32), ("fc2.w", np.int8),
         ("fc2.bias", np.int32)]


def write_gnue(t: dict, path: str) -> None:
    l1 = t["ft.psq"].shape[1]
    with open(path, "wb") as fh:
        fh.write((b"GNUE" + struct.pack("<IIII", 1, l1, t["ft.psq"].shape[0], STACKS)).ljust(256, b"\0"))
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
            fh.write(struct.pack("<Q", len(b)).ljust(256, b"\0"))
            fh.write(b + b"\0" * ((-len(b)) % 256))


def write_records(a: np.ndarray, path: str) -> None:
    a = np.ascontiguousarray(a.astype(np.int32))
    with open(path, "wb") as fh:
        fh.write(struct.pack("<II", a.shape[0], a.shape[1]))
        fh.write(a.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chesslab", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--search-dump")
    ap.add_argument("--positions", type=int, default=50000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    wl = ChessNNUE(a.chesslab, net=a.net, positions=a.positions, search_dump=a.search_dump, variants=("exact",))
    W, B, stm, bucket = wl.inputs
    rec = np.concatenate([W, B, stm[:, None], bucket[:, None]], 1)
    ref = wl.reference(wl.inputs)[:2]                    # lab SmallNet.forward_int
    exp = np.stack(ref, 1)
    if wl.engine_ref is not None:
        eng = np.stack(wl.engine_ref, 1)
        if not np.array_equal(eng, exp):
            raise SystemExit("lab SmallNet disagrees with the engine dump; refusing to export")
    write_gnue(wl.t, os.path.join(a.out, "weights.gnue"))
    write_records(rec, os.path.join(a.out, "inputs.bin"))
    write_records(exp, os.path.join(a.out, "expected.bin"))
    print(f"exported {len(rec)} positions ({wl.source}) to {a.out}")


if __name__ == "__main__":
    main()
