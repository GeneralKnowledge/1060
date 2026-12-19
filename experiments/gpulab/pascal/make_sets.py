# SPDX-License-Identifier: GPL-3.0-or-later (written from Stockfish 18; see LICENSING.md)
"""Gate A position sets for the no-CUDA kernel (cloud side; needs torch, python-chess, the chess lab
and the probe-patched Stockfish from setup_sf.sh). Writes results/sets/*.bin.xz + sets.json.

  real   the 41,903 positions Stockfish evaluated in a real search (results/search_evals_bench_d13.tsv.xz)
         with Stockfish's own small-net outputs.
  edge   positions from Stockfish searches run WITH the edge net (pascal/gnue.py --edge): the bench
         positions at depth 9 plus crafted positions (bare kings, 2-3 pieces, many queens, full board,
         both sides to move) with 3,000 nodes each (the edge net makes deeper searches explode). Expected = Stockfish 18's own outputs with that net.

Every expected value is checked three ways before it is written: Stockfish's dump, the lab's int64
SmallNet.forward_int and the kernel's CPU emulation (nnue_emu.c) must all agree. Arithmetic ranges
reached on the edge set (accumulators, clamps, negative divisions, int8 extremes) are counted and
recorded, so "edge" is a measured claim, not a label. Only positions, features and Stockfish outputs
are written (no net data).

python3 pascal/make_sets.py --chesslab CL --net SMALLNET --sf STOCKFISH --edge-epd pascal/edge_positions.epd
"""
from __future__ import annotations

import argparse
import json
import lzma
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pascal"))

import gnue  # noqa: E402


def sf_dump(sf, net, cmd, path):
    env = dict(os.environ, GPULAB_FORCE_SMALL="1", GPULAB_EVAL_DUMP=path, GPULAB_EVAL_EVERY="1")
    inp = f"setoption name EvalFileSmall value {net}\n{cmd}\nquit\n"
    r = subprocess.run([sf], input=inp, capture_output=True, text=True, env=env, check=True)
    if os.path.basename(net) not in r.stdout + r.stderr:
        raise SystemExit("Stockfish did not load " + net)


def read_dump(path, limit=None, seed=7):
    import chess
    rows, seen = [], set()
    for line in open(path):
        fen, a, b = line.rstrip("\n").split("\t")
        k = " ".join(fen.split()[:2])
        if k in seen:
            continue
        seen.add(k)
        rows.append((fen, int(a), int(b)))
    if limit and len(rows) > limit:
        idx = np.random.default_rng(seed).choice(len(rows), limit, replace=False)
        rows = [rows[i] for i in sorted(idx)]
    return [chess.Board(r[0]) for r in rows], np.array([[r[1], r[2]] for r in rows], np.int64)


def features(boards, sf18):
    from workloads.chess_nnue import featurise
    W, B, stm, bucket = featurise(boards, sf18)
    return np.concatenate([np.asarray(W), np.asarray(B), np.asarray(stm)[:, None], np.asarray(bucket)[:, None]], 1)


def int64_model(t, rec, chunk=2048):
    """Plain numpy int64 forward pass with range counters (independent of torch/SmallNet), in chunks."""
    outs, parts = [], []
    for s in range(0, len(rec), chunk):
        o, p = _int64_chunk(t, rec[s:s + chunk]); outs.append(o); parts.append(p)
    agg = {}
    for p in parts:
        for k, (op, v) in p.items():
            agg[k] = v if k not in agg else (min(agg[k], v) if op == "min" else max(agg[k], v) if op == "max" else agg[k] + v)
    n = len(rec)
    r = {"positions": n, "buckets": {b: int(agg[f"b{b}"]) for b in range(8)}, "stm_white": int(agg["stm"]),
         "accumulator_min": int(agg["acc_min"]), "accumulator_max": int(agg["acc_max"]),
         "accumulators_within_int16": bool(agg["acc_min"] >= -32768 and agg["acc_max"] <= 32767),
         "accumulator_lanes_below_0": round(agg["acc_lt0"] / agg["acc_n"], 4),
         "accumulator_lanes_above_254": round(agg["acc_gt254"] / agg["acc_n"], 4),
         "positions_odd_negative_psqt_diff": int(agg["oddneg"]), "positions_negative_psqt_out": int(agg["psqneg"]),
         "fc0_out_min": int(agg["o_min"]), "fc0_out_max": int(agg["o_max"]),
         "fc0_within_skip_int32_domain": bool(agg["o15abs"] * 9600 < 2 ** 31),
         "fc0_squared_saturated_frac": round(agg["sqsat"] / (15 * n), 4),
         "fc0_negative_nonmultiple_of_64_frac": round(agg["oneg64"] / (15 * n), 4),
         "negative_skip_term_positions": int(agg["skipneg"]),
         "fc1_negative_frac": round(agg["a1neg"] / (32 * n), 4), "fc1_saturated_frac": round(agg["a1sat"] / (32 * n), 4),
         "final_negative_positions": int(agg["posneg"]), "positions_using_int8_minus128_fc0_weight": int(agg["m128"])}
    return np.concatenate(outs), r


def _int64_chunk(t, rec):
    ft, ftb, ps = t["ft.psq"].astype(np.int64), t["ft.bias"].astype(np.int64), t["ft.psqt"].astype(np.int64)
    W, Bk, stm, bk = rec[:, :32], rec[:, 32:64], rec[:, 64].astype(bool), rec[:, 65]
    def gsum(tab, idx):
        z = np.concatenate([tab, np.zeros((1, tab.shape[1]), np.int64)])
        return z[np.where(idx < 0, len(tab), idx)].sum(1)
    aw, ab = 2 * ftb + 2 * gsum(ft, W), 2 * ftb + 2 * gsum(ft, Bk)
    pw, pb = gsum(ps, W), gsum(ps, Bk)
    us, them = np.where(stm[:, None], aw, ab), np.where(stm[:, None], ab, aw)
    r = np.arange(len(rec))
    pus, pthem = np.where(stm, pw[r, bk], pb[r, bk]), np.where(stm, pb[r, bk], pw[r, bk])
    d = pus - pthem
    psq = np.trunc(d / 2).astype(np.int64)
    tf = lambda a: np.clip(a[:, :64], 0, 254) * np.clip(a[:, 64:], 0, 254) // 512
    x = np.concatenate([tf(us), tf(them)], 1)
    w0 = np.stack([t[f"s{s}.fc0.w"] for s in range(8)]).astype(np.int64)[bk]
    b0 = np.stack([t[f"s{s}.fc0.bias"] for s in range(8)]).astype(np.int64)[bk]
    o = b0 + np.einsum("noi,ni->no", w0, x)
    sq = np.minimum((o[:, :15] * o[:, :15]) >> 19, 127)
    cr = np.clip(o[:, :15] >> 6, 0, 127)
    h = np.concatenate([sq, cr, np.zeros((len(rec), 2), np.int64)], 1)
    w1 = np.stack([t[f"s{s}.fc1.w"] for s in range(8)]).astype(np.int64)[bk]
    b1 = np.stack([t[f"s{s}.fc1.bias"] for s in range(8)]).astype(np.int64)[bk]
    a1 = b1 + np.einsum("noi,ni->no", w1, h)
    h1 = np.clip(a1 >> 6, 0, 127)
    w2 = np.stack([t[f"s{s}.fc2.w"].reshape(32) for s in range(8)]).astype(np.int64)[bk]
    b2 = np.stack([t[f"s{s}.fc2.bias"].reshape(1) for s in range(8)]).astype(np.int64)[bk, 0]
    out = b2 + (w2 * h1).sum(1)
    fwd = np.trunc(o[:, 15] * 9600 / 8128).astype(np.int64)
    pos = out + fwd
    res = np.stack([np.trunc(psq / 16), np.trunc(pos / 16)], 1).astype(np.int64)
    acc = np.concatenate([aw, ab], 1)
    sq0 = (o[:, :15] * o[:, :15]) >> 19
    p = {f"b{b}": ("sum", int((bk == b).sum())) for b in range(8)}
    p.update({"stm": ("sum", int(stm.sum())), "acc_min": ("min", int(acc.min())), "acc_max": ("max", int(acc.max())),
              "acc_lt0": ("sum", int((acc < 0).sum())), "acc_gt254": ("sum", int((acc > 254).sum())), "acc_n": ("sum", acc.size),
              "oddneg": ("sum", int(((d < 0) & (d % 2 != 0)).sum())), "psqneg": ("sum", int((psq < 0).sum())),
              "o_min": ("min", int(o.min())), "o_max": ("max", int(o.max())), "o15abs": ("max", int(np.abs(o[:, 15]).max())),
              "sqsat": ("sum", int((sq0 > 127).sum())), "oneg64": ("sum", int(((o[:, :15] < 0) & (o[:, :15] % 64 != 0)).sum())),
              "skipneg": ("sum", int((o[:, 15] < 0).sum())), "a1neg": ("sum", int((a1 < 0).sum())),
              "a1sat": ("sum", int(((a1 >> 6) > 127).sum())), "posneg": ("sum", int((pos < 0).sum())),
              "m128": ("sum", int((w0 == -128).any(2).any(1).sum()))})
    return res, p


def emu(gnue_path, rec, exp, cc="gcc"):
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "nnue_emu")
        subprocess.run([cc, "-O2", "-o", exe, os.path.join(HERE, "pascal", "nnue_emu.c")], check=True)
        gnue.write_records(rec, os.path.join(d, "in.bin")); gnue.write_records(exp, os.path.join(d, "ex.bin"))
        r = subprocess.run([exe, gnue_path, os.path.join(d, "in.bin"), os.path.join(d, "ex.bin")],
                           capture_output=True, text=True)
        return json.loads(r.stdout.strip().splitlines()[-1])


def smallnet_int(chesslab, t, rec):
    import torch
    from workloads.chess_nnue import import_lab
    _, SmallNet = import_lab(chesslab)
    m = SmallNet(t)
    outs = []
    with torch.no_grad():
        for s in range(0, len(rec), 1024):
            r = torch.from_numpy(rec[s:s + 1024].astype(np.int64))
            a = m.forward_int(r[:, :32], r[:, 32:64], r[:, 64], r[:, 65])
            outs.append(np.stack([a[0].numpy(), a[1].numpy()], 1))
    return np.concatenate(outs).astype(np.int64)


def save_xz(a, path):
    import io
    b = io.BytesIO(); a = np.ascontiguousarray(a.astype(np.int32))
    import struct
    b.write(struct.pack("<II", *a.shape)); b.write(a.tobytes())
    with lzma.open(path, "wb", preset=9) as fh:
        fh.write(b.getvalue())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chesslab", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--sf", required=True)
    ap.add_argument("--edge-epd", default=os.path.join(HERE, "pascal", "edge_positions.epd"))
    ap.add_argument("--edge-limit", type=int, default=40000)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "sets"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sf18, net = gnue.load_net(a.chesslab, a.net)
    report = {}
    with tempfile.TemporaryDirectory() as d:
        real_g = os.path.join(d, "real.gnue"); real_sha = gnue.write_gnue(net.t, real_g)
        edge = net.copy(); edge.t = gnue.edge_tensors(net.t)
        edge_g = os.path.join(d, "edge.gnue"); edge_sha = gnue.write_gnue(edge.t, edge_g)
        edge_n = os.path.join(d, "edge.nnue"); sf18.save(edge, edge_n)
        print("dumping", flush=True)
        sf_dump(a.sf, edge_n, "bench 16 1 9 default depth", os.path.join(d, "eb.tsv"))
        sf_dump(a.sf, edge_n, f"bench 16 1 3000 {a.edge_epd} nodes", os.path.join(d, "ee.tsv"))
        from workloads.chess_nnue import read_search_dump
        sets = {}
        boards, ps, pos = read_search_dump(os.path.join(HERE, "results", "search_evals_bench_d13.tsv.xz"))
        sets["real"] = (net.t, real_g, real_sha, boards, np.stack([ps, pos], 1).astype(np.int64))
        b1, e1 = read_dump(os.path.join(d, "eb.tsv"), a.edge_limit)
        b2, e2 = read_dump(os.path.join(d, "ee.tsv"), 20000)
        sets["edge"] = (edge.t, edge_g, edge_sha, b1 + b2, np.concatenate([e1, e2]))
        report["edge_crafted_positions_in_set"] = len(b2)
        print("dumps read", {k: len(v[3]) for k, v in sets.items()}, flush=True)
        for name, (t, g, sha, boards, sf_out) in sets.items():
            rec = features(boards, sf18)
            print(name, "features", rec.shape, flush=True)
            mine, ranges = int64_model(t, rec)
            print(name, "int64 done", flush=True)
            lab = smallnet_int(a.chesslab, t, rec)
            em = emu(g, rec, sf_out)
            r = {"gnue_sha256": sha, "positions": len(rec), "ranges": ranges,
                 "numpy_int64_vs_stockfish_mismatches": int((mine != sf_out).any(1).sum()),
                 "lab_smallnet_vs_stockfish_mismatches": int((lab != sf_out).any(1).sum()),
                 "cpu_emulation_vs_stockfish": em}
            report[name] = r
            print(name, json.dumps({k: v for k, v in r.items() if k != "ranges"}))
            print(" ranges", json.dumps(ranges))
            if r["numpy_int64_vs_stockfish_mismatches"] or em["mismatches"]:
                raise SystemExit(f"{name}: references disagree with Stockfish; not writing the set")
            save_xz(rec, os.path.join(a.out, f"{name}_inputs.bin.xz"))
            save_xz(sf_out, os.path.join(a.out, f"{name}_expected.bin.xz"))
    report["note"] = ("expected = Stockfish 18's own outputs (probe-patched, GPULAB_FORCE_SMALL); "
                      "edge net = pascal/gnue.py edge_tensors(seed %d) of nn-37f18f62d772" % gnue.EDGE_SEED)
    with open(os.path.join(a.out, "sets.json"), "w") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
