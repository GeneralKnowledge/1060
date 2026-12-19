"""E1 evolutionary compression search over the Stockfish 18 small net.

Genome: up to 4 feature tiers (rows ranked by activity on calibration games, cut by
share of activations), a quantiser per tier, the scale group size, and the PSQT
precision. Objectives: packed+xz bytes and mean absolute eval error against the
original on a separate search position set (exact integer model, so no engine calls).
The engine-free search is then checked with real matches (e1/run_e1.py --prebuilt).

python3 e1/evo.py --net nn-37f18f62d772.nnue --usage usage.npy --positions search.tsv --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnuec import evolve, mixed, pack, quant, sf18  # noqa: E402
from e1b.smallnet import SmallNet, batch_features  # noqa: E402

SCHEMES = ["int8", "int6", "int5", "int4", "int3", "ternary", "binary", "zero"]
GROUPS = [16, 32, 64, 128]
PSQT = ["keep", "int8", "int6"]
IMPS = ["activity", "impact", "peak", "blend"]


def load_importances(usage: str, sens: str | None) -> dict[str, np.ndarray]:
    """activity = how often a feature is active; impact = its summed sensitivity-weighted
    eval change under quantisation (e1b/sensitivity.py); peak = its largest single
    change (protects rare but decisive features); blend = impact + peak, each normalised."""
    imps = {"activity": np.load(usage).astype(np.float64)}
    if sens:
        z = np.load(sens)
        imps["impact"] = z["sum"].astype(np.float64)
        imps["peak"] = z["peak"].astype(np.float64)
        imps["blend"] = imps["impact"] / imps["impact"].sum() + imps["peak"] / imps["peak"].sum()
    return imps


def cuts_to_tiers(g):
    mass = [1 - 10 ** (-4 * u) for u in sorted(g["cuts"])]
    shares, prev = [], 0.0
    for m in mass + [1.0]:
        shares.append(max(m - prev, 0.0))
        prev = m
    return list(zip(shares, g["schemes"]))


class Problem:
    def __init__(self, net_path, usage, positions, sens=None):
        self.base = sf18.load(net_path)
        self.imps = load_importances(usage, sens)
        fens = [l.rstrip("\n").split("\t")[1] for l in open(positions)]
        self.feats = batch_features([chess.Board(f) for f in fens], sf18)
        p, q = SmallNet(self.base.t).forward_int(*self.feats)
        self.ref = ((125 * p + 131 * q) / 128).double()

    def build(self, g):
        tiers = cuts_to_tiers(g)
        tier = mixed.assign_tiers(self.imps[g.get("imp", "activity")], tiers)
        if g.get("floor") and "peak" in self.imps:
            # hand rule: rows with the highest peak sensitivity (rare but decisive) never fall
            # below tier floor["tier"], whatever their activity or summed impact
            pk = self.imps["peak"]
            hot = pk >= np.quantile(pk, g["floor"]["peak_q"])
            tier = np.where(hot, np.minimum(tier, g["floor"]["tier"]), tier).astype(tier.dtype)
        deq, parts = mixed.quantize_rows(self.base.t["ft.psq"], tier, tiers, group=g["group"])
        net = self.base.copy()
        net.t["ft.psq"] = np.clip(np.round(deq), -32768, 32767).astype(np.int16)
        entries = {"ft.psq.tier": tier.astype(np.uint8)}
        for t, sch, q, rows in parts:
            if q is not None:
                entries[f"ft.psq.t{t}"] = q
        if g["psqt"] == "keep":
            entries["ft.psqt"] = self.base.t["ft.psqt"]
        else:
            qt = quant.quantize(self.base.t["ft.psqt"], g["psqt"], 0, 64)
            net.t["ft.psqt"] = np.round(qt.dequant()).astype(np.int32)
            entries["ft.psqt"] = qt
        for k, v in self.base.t.items():
            if k.startswith("s") or k == "ft.bias":
                entries[k] = v
        return net, entries, tier

    def evaluate(self, g):
        t = time.time()
        net, entries, tier = self.build(g)
        size = pack.size_report(entries)
        p, q = SmallNet(net.t).forward_int(*self.feats)
        err = (((125 * p + 131 * q) / 128).double() - self.ref).abs()
        return {"bytes": size["packed_xz_bytes"], "packed_bytes": size["packed_bytes"],
                "mae": float(err.mean()), "p90": float(err.quantile(0.9)),
                "rows": [int((tier == i).sum()) for i in range(len(g["schemes"]))],
                "sec": round(time.time() - t, 2)}


def random_genome(rng):
    k = rng.choice([1, 2, 3])
    return {"cuts": sorted(round(rng.random(), 3) for _ in range(k)),
            "schemes": [rng.choice(SCHEMES[:-1]) for _ in range(k)] + [rng.choice(SCHEMES)],
            "group": rng.choice(GROUPS), "psqt": rng.choice(PSQT), "imp": rng.choice(IMPS_ACTIVE)}


IMPS_ACTIVE = ["activity"]


def mutate(g, rng):
    g = json.loads(json.dumps(g))
    for _ in range(rng.choice([1, 1, 2])):
        op = rng.random()
        if op < 0.35:
            i = rng.randrange(len(g["schemes"]))
            g["schemes"][i] = rng.choice(SCHEMES if i == len(g["schemes"]) - 1 else SCHEMES[:-1])
        elif op < 0.65 and g["cuts"]:
            i = rng.randrange(len(g["cuts"]))
            g["cuts"][i] = round(min(max(g["cuts"][i] + rng.gauss(0, 0.08), 0.0), 1.0), 3)
            g["cuts"].sort()
        elif op < 0.75:
            g["group"] = rng.choice(GROUPS)
        elif op < 0.80:
            g["psqt"] = rng.choice(PSQT)
        elif op < 0.85:
            g["imp"] = rng.choice(IMPS_ACTIVE)
        elif op < 0.93 and len(g["cuts"]) < 3:            # split a tier
            g["cuts"] = sorted(g["cuts"] + [round(rng.random(), 3)])
            i = rng.randrange(len(g["schemes"]))
            g["schemes"].insert(i, g["schemes"][i])
        elif g["cuts"]:                                    # merge two tiers
            i = rng.randrange(len(g["cuts"]))
            del g["cuts"][i]
            del g["schemes"][i]
    return g


def crossover(a, b, rng):
    pick = lambda k: json.loads(json.dumps(a[k] if rng.random() < 0.5 else b[k]))
    base = a if rng.random() < 0.5 else b
    return {"cuts": list(base["cuts"]), "schemes": list(base["schemes"]),
            "group": pick("group"), "psqt": pick("psqt"), "imp": base.get("imp", "activity")}


SEEDS = [  # hand-made layouts from rounds 1-2, so the search starts from what we know
    {"cuts": [], "schemes": ["int8"], "group": 64, "psqt": "keep"},
    {"cuts": [], "schemes": ["int4"], "group": 16, "psqt": "keep"},
    {"cuts": [], "schemes": ["ternary"], "group": 64, "psqt": "int8"},
    {"cuts": [0.325, 0.75], "schemes": ["int8", "int4", "ternary"], "group": 64, "psqt": "int8"},   # ~U1
    {"cuts": [0.25, 0.75], "schemes": ["int8", "int4", "zero"], "group": 64, "psqt": "int8"},       # ~U2
    {"cuts": [0.25], "schemes": ["int8", "ternary"], "group": 64, "psqt": "int8"},                  # ~Q2 layout
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--usage", required=True)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--sens", help="npz from e1b/sensitivity.py (enables impact/peak/blend importance)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    prob = Problem(a.net, a.usage, a.positions, a.sens)
    global IMPS_ACTIVE
    IMPS_ACTIVE = list(prob.imps)

    def on_gen(gen, pop, allr):
        front = sorted(evolve.pareto(allr, ["bytes", "mae"]), key=lambda r: r["bytes"])
        json.dump(front, open(os.path.join(a.out, "front.json"), "w"), indent=0)
        best = {b: min((r for r in allr if r["bytes"] <= b * 1e6), key=lambda r: r["mae"], default=None)
                for b in (0.5, 0.75, 1.0, 1.25, 1.5)}
        print(f"gen {gen}: {len(allr)} evaluated, front {len(front)}; best MAE under "
              + ", ".join(f"{b} MB: {r['mae']:.1f}" for b, r in best.items() if r), flush=True)

    evolve.run(random_genome, mutate, crossover, prob.evaluate, ["bytes", "mae"], pop=a.pop,
               generations=a.generations, seed=a.seed, log_path=os.path.join(a.out, "evals.jsonl"),
               seeds=[{**g, "imp": i} for g in SEEDS for i in prob.imps], on_generation=on_gen)


if __name__ == "__main__":
    main()
