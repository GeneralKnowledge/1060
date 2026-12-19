"""C0 decision recorder: runs E1-A (frozen) at development tables and logs every decision.

For each E1-A decision it stores layer 1 (exact packed state), layer 2 (strategic features),
the action taken, stratum tags and the lineup name of the last aggressor (scoring metadata,
never a model input). Held-out opponents are never recorded.

    python -m tournaments.record --decks 1500 --out results/c0_decisions.npz
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random

import numpy as np

from poker.agents.base import Agent
from poker.environment.game import play_hand
from poker.representation import exact
from poker.representation.features import DEFAULT_SAMPLES, NAMES, FeatureBuilder, strata
from tournaments.opponents import make
from tournaments.runner import deck_for
from tournaments.seating import rotations

TABLES = {  # development data only (seeds >= 1000)
    "E1": (1100, ["random", "station", "tight", "aggressive", "balanced"]),
    "POP": (1101, ["style:tight", "style:aggressive", "style:bluffer", "style:positional", "style:adaptive"]),
}
POS = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]
STYLE_IDS: list[str] = []


class Recorder(Agent):
    def __init__(self, inner, seed, lineup_names, samples=DEFAULT_SAMPLES):
        super().__init__(seed)
        self.inner = inner
        self.fb = FeatureBuilder(seed + 17, samples=samples)
        self.names = lineup_names  # seat -> lineup name, set per hand by the runner
        self.rows = []

    def new_hand(self, seat, n):
        super().new_hand(seat, n)
        self.inner.new_hand(seat, n)

    def act(self, obs):
        feats = self.fb.compute(obs)
        act = self.inner.act(obs)
        if act.kind == "f":
            a = 0
        elif act.kind == "c":
            a = 1 if obs.to_call == 0 else 2
        else:
            a = 3 if obs.can_raise else (1 if obs.to_call == 0 else 2)
        frac = (act.amount - obs.my_bet - obs.to_call) / max(1, obs.pot + obs.to_call) if a == 3 else 0.0
        st = strata(obs)
        r = [e for e in obs.history if e.kind == "r" and e.seat != obs.seat]
        aggr = self.names[r[-1].seat] if r else "none"
        self.rows.append((exact.encode(obs), feats, a, frac, st, aggr))
        return act

    def end_hand(self, result):
        self.fb.end_hand(result)
        self.inner.end_hand(result)


def _work(args):
    table, seed, opps, start, stop, samples = args
    lineup = ["mathematical"] + opps
    agents = [make(n, seed * 7919 + i * 104729 + start) for i, n in enumerate(lineup)]
    rec = Recorder(agents[0], seed + start, [], samples)
    agents[0] = rec
    names = [f"P{i + 1}" for i in range(6)]
    for k in range(start, stop):
        deck = deck_for(seed, k)
        for i, ag in enumerate(agents):
            ag.rng.seed(seed * 1_000_003 + k * 31 + i)
        rec.inner.rng.seed(seed * 1_000_003 + k * 31)
        for rot in rotations(6):
            rec.names = [lineup[a] for a in rot]
            play_hand([agents[a] for a in rot], deck, players=[names[a] for a in rot])
    return [(table, start, buf, f, a, frac, st, aggr) for buf, f, a, frac, st, aggr in rec.rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", type=int, default=1500)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results/c0_decisions.npz")
    ap.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="equity samples for the features")
    a = ap.parse_args()
    jobs = [(t, seed, opps, s, min(a.decks, s + a.chunk), a.samples) for t, (seed, opps) in TABLES.items()
            for s in range(0, a.decks, a.chunk)]
    rows = []
    with mp.get_context("fork").Pool(a.workers) as pool:
        for part in pool.imap(_work, jobs):
            rows.extend(part)
    X = np.stack([r[3] for r in rows])
    bufs = [r[2] for r in rows]
    lens = np.array([len(b) for b in bufs], dtype=np.int32)
    np.savez_compressed(
        a.out, X=X, names=np.array(NAMES), feature_samples=np.int64(a.samples), action=np.array([r[4] for r in rows], dtype=np.int8),
        raise_frac=np.array([r[5] for r in rows], dtype=np.float32),
        table=np.array([r[0] for r in rows]), session=np.array([r[1] for r in rows], dtype=np.int32),
        street=np.array([r[6]["street"] for r in rows], dtype=np.int8),
        position=np.array([POS.index(r[6]["position"]) for r in rows], dtype=np.int8),
        spr_band=np.array([r[6]["spr_band"] for r in rows], dtype=np.int8),
        multiway=np.array([r[6]["multiway"] for r in rows]),
        allin_or_large=np.array([r[6]["allin_or_large"] for r in rows]),
        aggressor=np.array([r[7] for r in rows]),
        exact=np.frombuffer(b"".join(bufs), dtype=np.uint8), exact_len=lens)
    print(f"{len(rows)} decisions, exact layer {lens.mean():.1f} bytes/decision, "
          f"features {X.shape[1]} x float32 = {4 * X.shape[1]} bytes/decision -> {a.out}")


if __name__ == "__main__":
    main()
