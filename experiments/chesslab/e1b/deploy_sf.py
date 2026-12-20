"""Build the deployment file (nnuec.deploy NQD1) of a trained Stockfish small-net student
and prove it reproduces the tested net exactly.

  python3 -m e1b.deploy_sf --dir /tmp/clw/st-S4 --base /tmp/nets/nn-37f18f62d772.nnue

Inputs in --dir: student.pt (canonical), net.nqc (optimised), net.nnue (what was played).
Writes net.nqd and deploy.json. PASS = the Stockfish file rebuilt from net.nqd alone is
byte-identical (sha256) to net.nnue, so every eval is identical too.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from nnuec import deploy, pack, sf18
from nnuec.quant import QTensor


def ft_table(entries: dict, name: str, n_rows: int) -> dict:
    if name + ".tier" in entries:
        tier = entries[name + ".tier"]
        segs = []
        for k in sorted(int(x.rsplit(".t", 1)[1]) for x in entries
                        if x.startswith(name + ".t") and x[len(name) + 2:].isdigit()):
            segs.append((np.flatnonzero(tier == k), entries[f"{name}.t{k}"]))
        return deploy.build_table(segs, n_rows)
    return deploy.build_table([(np.arange(n_rows), entries[name])], n_rows)


def build(d: str, base_path: str) -> dict:
    base = sf18.load(base_path)
    nqc = open(os.path.join(d, "net.nqc"), "rb").read()
    entries = pack.unpack(nqc)
    n_rows = base.t["ft.psq"].shape[0]
    tables = {"ft.psq": ft_table(entries, "ft.psq", n_rows)}
    psqt = entries["ft.psqt"]
    raw = {}
    if isinstance(psqt, QTensor):
        tables["ft.psqt"] = deploy.build_table([(np.arange(n_rows), psqt)], n_rows)
    else:
        raw["ft.psqt"] = np.asarray(psqt, np.int32)
    for k, v in entries.items():
        if k.startswith("ft.psq") or k.startswith("ft.psqt"):
            continue
        raw[k] = np.asarray(v)
    played = open(os.path.join(d, "net.nnue"), "rb").read()
    manifest = {
        "model": os.path.basename(d.rstrip("/")),
        "canonical_sha256": deploy.sha256(open(os.path.join(d, "student.pt"), "rb").read()),
        "optimised_sha256": deploy.sha256(nqc),
        "sf_net_sha256": deploy.sha256(played),
        "base_sha256": deploy.sha256(open(base_path, "rb").read()),
        "decode": "value = clamp(rint(float32(code) * float32(fp16 scale)), int grid); "
                  "ft.psq -> int16, ft.psqt -> int32",
    }
    tj = os.path.join(d, "train.json")
    if os.path.exists(tj):
        manifest["train_args"] = json.load(open(tj))["args"]
    blob = deploy.write(tables, raw, manifest)
    open(os.path.join(d, "net.nqd"), "wb").write(blob)
    rebuilt = rebuild(blob, base)
    ok = deploy.sha256(sf18.serialize(rebuilt)) == manifest["sf_net_sha256"]
    _, tabs, _ = deploy.read(blob)
    rep = {"model": manifest["model"], "pass": bool(ok), "nqd_bytes": len(blob),
           "nqc_bytes": len(nqc), "sf_bytes": len(played),
           "ft_row_bytes": deploy.row_bytes(tabs["ft.psq"]),
           "formats": [p["fmt"] for p in tabs["ft.psq"]["parts"]]}
    json.dump(rep, open(os.path.join(d, "deploy.json"), "w"), indent=1)
    return rep


def rebuild(blob: bytes, base: sf18.Net) -> sf18.Net:
    """Stockfish net from the deployment file alone (+ the base net's header/hashes)."""
    _, tabs, raw = deploy.read(blob)
    net = base.copy()
    net.t["ft.psq"] = deploy.dequant_table(tabs["ft.psq"]).reshape(net.t["ft.psq"].shape)
    if "ft.psqt" in tabs:
        net.t["ft.psqt"] = deploy.dequant_table(tabs["ft.psqt"], -2**31, 2**31 - 1, np.int32)
    for k in net.t:
        if k in raw:
            net.t[k] = raw[k].astype(net.t[k].dtype).reshape(net.t[k].shape)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", nargs="+", required=True)
    ap.add_argument("--base", default="/tmp/nets/nn-37f18f62d772.nnue")
    a = ap.parse_args()
    for d in a.dir:
        print(json.dumps(build(d, a.base)))


if __name__ == "__main__":
    main()
