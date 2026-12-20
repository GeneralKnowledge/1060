# SPDX-License-Identifier: GPL-3.0-or-later (written from Stockfish 18; see LICENSING.md)
"""Gate A sets for the packed-row kernel (k_nnue_eval_pk), cloud side: for each pascal/gpk.py test
variant, run Stockfish 18 with the variant's dequantised net (bench positions, depth 9) and keep its
outputs as expected. Before writing, four references must agree on every position: Stockfish's dump,
the numpy int64 model on the dequantised tensors, the CPU emulation of k_nnue_eval on the variant's
weights.gnue, and the CPU emulation of k_nnue_eval_pk reading the packed rows (.gpk). Writes
results/sets/<variant>_{inputs,expected}.bin.xz and results/sets/packed_sets.json (gnue + gpk sha256).

python3 pascal/make_packed_sets.py --chesslab CL --net SMALLNET --sf STOCKFISH
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pascal"))
import gnue  # noqa: E402
import gpk  # noqa: E402
import make_sets as ms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chesslab", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--sf", required=True)
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "sets"))
    a = ap.parse_args()
    sf18, net = gnue.load_net(a.chesslab, a.net)
    deploy, _ = gpk._lab(a.chesslab)
    rep = {"note": "expected = Stockfish 18's own outputs with the dequantised variant net; packed rows follow "
                   "the chess lab's nnuec/deploy.py (NQD1) encoding and decode rule",
           "chesslab_deploy": "r7kwmj 00d26bf nnuec/deploy.py"}
    with tempfile.TemporaryDirectory() as d:
        emu = os.path.join(d, "emu")
        subprocess.run(["gcc", "-O2", "-o", emu, os.path.join(HERE, "pascal", "nnue_emu.c"), "-lm"], check=True)
        for v in gpk.VARIANTS:
            tables, t2 = gpk.make_variant(net.t, v, a.chesslab)
            g = os.path.join(d, v + ".gnue"); gsha = gnue.write_gnue(t2, g)
            pb = gpk.write_gpk(tables, deploy); p = os.path.join(d, v + ".gpk"); open(p, "wb").write(pb)
            n2 = net.copy(); n2.t = t2; nn = os.path.join(d, v + ".nnue"); sf18.save(n2, nn)
            dump = os.path.join(d, v + ".tsv")
            ms.sf_dump(a.sf, nn, "bench 16 1 9 default depth", dump)
            boards, sf_out = ms.read_dump(dump, a.limit)
            rec = ms.features(boards, sf18)
            mine, ranges = ms.int64_model(t2, rec)
            gnue.write_records(rec, os.path.join(d, "in.bin")); gnue.write_records(sf_out, os.path.join(d, "ex.bin"))
            run = lambda *x: json.loads(subprocess.run([emu, *x], capture_output=True, text=True).stdout.strip().splitlines()[-1])
            e_plain = run(g, os.path.join(d, "in.bin"), os.path.join(d, "ex.bin"))
            e_pk = run(g, os.path.join(d, "in.bin"), os.path.join(d, "ex.bin"), p)
            r = {"gnue_sha256": gsha, "gpk_sha256": hashlib.sha256(pb).hexdigest(), "gpk_bytes": len(pb),
                 "formats": [[q["fmt"] for q in tb["parts"]] for tb in tables],
                 "ft_row_bytes": deploy.row_bytes(tables[0]), "positions": len(rec),
                 "numpy_int64_vs_stockfish_mismatches": int((mine != sf_out).any(1).sum()),
                 "emulation_plain_vs_stockfish": e_plain, "emulation_packed_vs_stockfish": e_pk,
                 "buckets": ranges["buckets"]}
            rep[v] = r
            print(v, json.dumps({k: r[k] for k in r if k not in ("buckets", "ft_row_bytes")}), flush=True)
            if r["numpy_int64_vs_stockfish_mismatches"] or e_plain["mismatches"] or e_pk["mismatches"]:
                raise SystemExit(f"{v}: references disagree; not writing")
            ms.save_xz(rec, os.path.join(a.out, f"{v}_inputs.bin.xz"))
            ms.save_xz(sf_out, os.path.join(a.out, f"{v}_expected.bin.xz"))
    json.dump(rep, open(os.path.join(a.out, "packed_sets.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
