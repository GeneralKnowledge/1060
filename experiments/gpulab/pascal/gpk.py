# SPDX-License-Identifier: GPL-3.0-or-later (written from Stockfish 18; see LICENSING.md)
"""Packed feature-transformer rows for k_nnue_eval_pk (GPK1), from the chess E1 thread's NQD1 layout.

The row encoding, the segment/slot indirection and the decode rule are nnuec/deploy.py's (chess lab
00d26bf): rows are byte-identical to an NQD1 file's. GPK1 only replaces NQD1's JSON header with a
fixed binary one the C host can read (1024 B of u64 fields), every section 256-byte aligned:

  h[0] = "GPK1", h[1] = number of tables (1: ft.psq; 2: ft.psq then ft.psqt)
  table t at h[2 + 40 t]: rows, cols, nseg, row_seg_off, row_slot_off, then 4 x 8 fields per segment:
  fmt (0 i16, 1 i8, 2 i4, 3 t2), stride, rg, cg, scale_cols, rows_off, scales_off, 0

Test nets (deterministic, numpy only, from the Stockfish 18 small net; quality irrelevant, they exist to
exercise every decode path) - each also gets a plain weights.gnue of its dequantised values:
  pk-h15  3 segments: i16 for rows with max|w| >= 400, i8 for >= 64, i4 for the rest; scales (rg 1, cg 64)
  pk-h1   2 segments: i8 for rows with max|w| >= 64, t2 for the rest; (rg 1, cg 64)
  pk-c4   all rows i4 with column scales shared by 64 rows (rg 64, cg 1) and ft.psqt as an i8 table
          (rg 64, cg 1): the layout of the E1 whole-tensor students, incl. the packed-PSQT path

python3 pascal/gpk.py --chesslab CL --net NET --variant pk-h15 --out DIR [--expect-sha GPK_SHA]
python3 pascal/gpk.py --chesslab CL --nqd net.nqd --out DIR      (an E1 deployment file as is)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnue  # noqa: E402

FMT = {"i16": 0, "i8": 1, "i4": 2, "t2": 3}
VARIANTS = ("pk-h15", "pk-h1", "pk-c4")


def _lab(chesslab):
    if chesslab not in sys.path:
        sys.path.insert(0, chesslab)
    from nnuec import deploy, quant  # noqa: E402
    return deploy, quant


def write_gpk(tables: list, deploy) -> bytes:
    body = bytearray(b"\0" * 1024)
    h = [0] * 128
    h[0] = struct.unpack("<Q", b"GPK1\0\0\0\0")[0]
    h[1] = len(tables)

    def add(b: bytes) -> int:
        body.extend(b"\0" * ((-len(body)) % 256))
        off = len(body)
        body.extend(b)
        return off

    for t, tab in enumerate(tables):
        base = 2 + 40 * t
        cols = tab["parts"][0]["codes"].shape[1]
        h[base:base + 5] = [tab["seg"].size, cols, len(tab["parts"]),
                            add(np.ascontiguousarray(tab["seg"], np.uint8).tobytes()),
                            add(np.ascontiguousarray(tab["slot"], np.uint32).tobytes())]
        if len(tab["parts"]) > 4:
            raise ValueError("kernel supports at most 4 segments")
        for k, p in enumerate(tab["parts"]):
            rows = deploy.encode_rows(p["codes"], p["fmt"])
            so = 0
            if p["scales"] is not None:
                so = add(np.ascontiguousarray(p["scales"], np.float16).tobytes())
            f = base + 5 + 8 * k
            h[f:f + 8] = [FMT[p["fmt"]], rows.shape[1], p["rg"] or 1, p["cg"] or 1,
                          0 if p["scales"] is None else p["scales"].shape[1], add(rows.tobytes()), so, 0]
    body[:1024] = struct.pack("<128Q", *h)
    body.extend(b"\0" * ((-len(body)) % 256))
    return bytes(body)


def _q(quant, codes, scales, levels, axis, group):
    return quant.QTensor(codes=codes.astype(np.int8), scales=scales.astype(np.float32), bits=8, levels=levels,
                         axis=axis, group=group)


def _rowq(w, qmax, ternary=False):
    """Per-half-row (rg 1, cg 64) symmetric codes + fp16 scales."""
    n, c = w.shape
    g = w.reshape(n, c // 64, 64).astype(np.float32)
    if ternary:
        s = np.abs(g).mean(2) * 1.5 + 1e-3
    else:
        s = np.maximum(np.abs(g).max(2), 1.0) / qmax
    s = s.astype(np.float16).astype(np.float32)
    codes = np.clip(np.rint(g / s[..., None]), -qmax, qmax).reshape(n, c)
    return codes, s.reshape(-1)


def _colq(w, qmax, rg=64):
    """Per-column scales shared by rg consecutive rows (rg 64, cg 1)."""
    n, c = w.shape
    pad = (-n) % rg
    wp = np.concatenate([w, np.zeros((pad, c), w.dtype)]).astype(np.float32).reshape(-1, rg, c)
    s = (np.maximum(np.abs(wp).max(1), 1.0) / qmax).astype(np.float16).astype(np.float32)   # (groups, c)
    codes = np.clip(np.rint(wp / s[:, None, :]), -qmax, qmax).reshape(-1, c)[:n]
    return codes, np.ascontiguousarray(s.T).reshape(-1)                                       # QTensor axis-0 order


def make_variant(t: dict, variant: str, chesslab: str):
    deploy, quant = _lab(chesslab)
    ft = np.asarray(t["ft.psq"])
    n = ft.shape[0]
    mx = np.abs(ft.astype(np.int32)).max(1)
    tables = []
    if variant in ("pk-h15", "pk-h1"):
        segs = []
        if variant == "pk-h15":
            groups = [("i16", mx >= 400), ("i8", (mx >= 64) & (mx < 400)), ("i4", mx < 64)]
        else:
            groups = [("i8", mx >= 64), ("t2", mx < 64)]
        for fmt, m in groups:
            rows = np.flatnonzero(m)
            if not rows.size:
                continue
            if fmt == "i16":
                segs.append((rows, ft[rows].astype(np.int16)))
            else:
                qmax, lev = {"i8": (127, 255), "i4": (7, 15), "t2": (1, 3)}[fmt]
                c, s = _rowq(ft[rows], qmax, ternary=(fmt == "t2"))
                segs.append((rows, _q(quant, c, s, lev, 1, 64)))
        tables.append(deploy.build_table(segs, n))
    elif variant == "pk-c4":
        c, s = _colq(ft, 7)
        tables.append(deploy.build_table([(np.arange(n), _q(quant, c, s, 15, 0, 64))], n))
        ps = np.asarray(t["ft.psqt"])
        c2, s2 = _colq(ps, 127)
        tables.append(deploy.build_table([(np.arange(n), _q(quant, c2, s2, 255, 0, 64))], n))
    else:
        raise ValueError(variant)
    out = {k: np.asarray(v).copy() for k, v in t.items()}
    out["ft.psq"] = deploy.dequant_table(tables[0]).reshape(ft.shape)
    if len(tables) > 1:
        out["ft.psqt"] = deploy.dequant_table(tables[1], -2 ** 31, 2 ** 31 - 1, np.int32)
    return tables, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chesslab", required=True)
    ap.add_argument("--net")
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--nqd", help="an E1 NQD1 deployment file (its ft.psq / ft.psqt tables are used as is)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-nnue", action="store_true", help="also write the dequantised net as .nnue")
    ap.add_argument("--expect-sha", help="refuse unless the .gpk has this sha256")
    ap.add_argument("--expect-gnue-sha", help="refuse unless the variant's weights.gnue has this sha256")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    deploy, _ = _lab(a.chesslab)
    if a.nqd:
        _, tabs, _ = deploy.read(open(a.nqd, "rb").read())
        tables = [tabs["ft.psq"]] + ([tabs["ft.psqt"]] if "ft.psqt" in tabs else [])
        name = os.path.basename(os.path.dirname(os.path.abspath(a.nqd)))
    else:
        sf18, net = gnue.load_net(a.chesslab, a.net)
        tables, t2 = make_variant(net.t, a.variant, a.chesslab)
        name = a.variant
        gs = gnue.write_gnue(t2, os.path.join(a.out, f"{name}.gnue"))
        print(f"{name}.gnue sha256 {gs}")
        if a.expect_gnue_sha and gs != a.expect_gnue_sha:
            raise SystemExit(f"gnue sha256 {gs} != expected {a.expect_gnue_sha}")
        if a.save_nnue:
            n2 = net.copy(); n2.t = t2
            sf18.save(n2, os.path.join(a.out, f"{name}.nnue"))
    b = write_gpk(tables, deploy)
    open(os.path.join(a.out, f"{name}.gpk"), "wb").write(b)
    sha = hashlib.sha256(b).hexdigest()
    print(f"{name}.gpk sha256 {sha} ({len(b)} bytes; formats {[[p['fmt'] for p in tb['parts']] for tb in tables]})")
    if a.expect_sha and sha != a.expect_sha:
        raise SystemExit(f"sha256 {sha} != expected {a.expect_sha}")


if __name__ == "__main__":
    main()
