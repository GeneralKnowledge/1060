"""Deterministic job executor: plays decks [start, stop) of a seed exactly like tournaments.runner._work
(same agent seeds, per-block reseeding, rotations), and also records every hand and, for chosen lineup
indices, every decision. Running a job twice gives the same result_hash; that is the exact replay."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field

import numpy as np

from experience import shards
from poker.agents.neural import legal_mask
from poker.agents.teacher import bucket, distribution
from poker.environment.game import play_hand
from poker.representation import exact
from poker.representation.features import DEFAULT_SAMPLES, FeatureBuilder, strata
from poker.strategy.equity import preflop_percentile_table
from tournaments.opponents import make
from tournaments.runner import TableConfig, deck_for
from tournaments.seating import rotations

POS = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]


@dataclass
class Job:
    lineup: list[str]
    seed: int
    start: int
    stop: int
    record: list[int] = field(default_factory=list)  # lineup indices whose decisions are recorded
    teacher_k: int = 0  # > 0: also record the agent's action distribution from k samples
    allow_heldout: bool = False
    cfg: TableConfig = field(default_factory=TableConfig)
    feature_samples: int = DEFAULT_SAMPLES  # equity samples of the recorded features (versioned per job)


class _Tap:
    """Wraps an agent to log its decisions; forwards everything else, including rng, to the agent."""

    def __init__(self, inner, fb, teacher_k):
        object.__setattr__(self, "inner", inner)
        object.__setattr__(self, "fb", fb)
        object.__setattr__(self, "teacher_k", teacher_k)
        object.__setattr__(self, "pending", [])
        object.__setattr__(self, "ctx", (0, 0, 0, 0))  # seed, deck, rotation, decision counter

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def __setattr__(self, k, v):
        setattr(self.inner, k, v)

    def new_hand(self, seat, n):
        self.inner.new_hand(seat, n)

    def act(self, obs):
        # Agents that compute the model features themselves (neural) expose them as last_x: record those
        # values, bit-identical, instead of computing them a second time.
        reuse = hasattr(self.inner, "last_x")
        x = None if reuse else self.fb.compute(obs)
        seed, deck, rot, n = self.ctx
        probs = None
        if self.teacher_k:
            probs = distribution(self.inner, obs, self.teacher_k, ((seed * 1_000_003 + deck) * 8 + rot) * 4096 + n)
        object.__setattr__(self, "ctx", (seed, deck, rot, n + 1))
        a = self.inner.act(obs)
        if reuse:
            x = self.inner.last_x.copy()
        b, frac = bucket(obs, a)
        st = strata(obs)
        self.pending.append({"exact": exact.encode(obs), "X": x, "mask": legal_mask(obs), "action": b,
                             "raise_frac": frac, "teacher_probs": probs, "street": st["street"],
                             "position": POS.index(st["position"]), "spr_band": st["spr_band"],
                             "multiway": st["multiway"], "allin_or_large": st["allin_or_large"],
                             "seed": seed, "deck": deck, "rotation": rot, "seat": obs.seat})
        return a

    def end_hand(self, result):
        if not hasattr(self.inner, "last_x"):
            self.fb.end_hand(result)
        self.inner.end_hand(result)


def _digest(rec) -> str:
    """Everything that defines the hand: hole cards, board, every action, payoffs and all-in equities."""
    h = [(e.street, e.seat, e.kind, e.amount) for e in rec.history]
    return hashlib.sha256(json.dumps([rec.hole, rec.board, h, rec.payoffs, rec.allin_equity, rec.allin_pot,
                                      rec.allin_invested]).encode()).hexdigest()[:20]


def run(job: Job) -> dict:
    """Returns {"hands": [...], "decisions": {lineup_index: columns}, "result_hash": str}."""
    preflop_percentile_table()
    cfg, n = job.cfg, len(job.lineup)
    agents = [make(name, job.seed * 7919 + i * 104729 + job.start, job.allow_heldout)
              for i, name in enumerate(job.lineup)]
    taps = {}
    for i in job.record:
        taps[i] = _Tap(agents[i], FeatureBuilder(job.seed * 7919 + i * 104729 + job.start + 17, job.feature_samples),
                        job.teacher_k)
    seated_agents = [taps.get(i, a) for i, a in enumerate(agents)]
    names = [f"P{i + 1}" for i in range(n)]
    rng = random.Random(job.seed ^ 0x5EED ^ job.start)
    rows = {i: [] for i in job.record}
    hands = []
    for k in range(job.start, job.stop):
        deck = deck_for(job.seed, k)
        for i, ag in enumerate(agents):
            ag.rng.seed(job.seed * 1_000_003 + k * 31 + i)
        for r, rot in enumerate(rotations(n)):
            for i, t in taps.items():
                object.__setattr__(t, "ctx", (job.seed, k, r, 0))
            rec = play_hand([seated_agents[a] for a in rot], deck, stack=cfg.stack_bb * cfg.bb, sb=cfg.sb,
                            bb=cfg.bb, allin_samples=cfg.allin_samples, rng=rng, players=[names[a] for a in rot])
            assert sum(rec.payoffs) == 0, "chips not conserved"
            adj = rec.allin_adjusted()
            by_idx = [0] * n
            by_idx_adj = [0.0] * n
            for seat, a in enumerate(rot):
                by_idx[a] = rec.payoffs[seat]
                by_idx_adj[a] = adj[seat]
            hands.append({"deck": k, "rotation": r, "payoffs": by_idx, "adjusted": by_idx_adj,
                          "digest": _digest(rec)})
            for i, t in taps.items():
                for row in t.pending:
                    row["outcome_bb"] = by_idx_adj[i] / cfg.bb
                rows[i].extend(t.pending)
                t.pending.clear()
    decisions = {i: shards.canonical(_columns(rs, job.teacher_k)) for i, rs in rows.items()}
    h = hashlib.sha256(json.dumps([(x["deck"], x["rotation"], x["digest"]) for x in hands]).encode())
    for i in sorted(decisions):
        for key in sorted(decisions[i]):
            h.update(key.encode())
            h.update(np.ascontiguousarray(decisions[i][key]).tobytes())
    return {"hands": hands, "decisions": decisions, "result_hash": h.hexdigest()[:24]}


def _columns(rs, teacher_k):
    if not rs:
        return {}
    bufs = [r["exact"] for r in rs]
    cols = {"exact": np.frombuffer(b"".join(bufs), dtype=np.uint8),
            "exact_len": np.array([len(b) for b in bufs], dtype=np.int32),
            "X": np.stack([r["X"] for r in rs]).astype(np.float32),
            "mask": np.stack([r["mask"] for r in rs])}
    for k in ("action", "raise_frac", "outcome_bb", "street", "position", "spr_band", "multiway",
              "allin_or_large", "seed", "deck", "rotation", "seat"):
        cols[k] = np.array([r[k] for r in rs])
    if teacher_k:
        cols["teacher_probs"] = np.stack([r["teacher_probs"] for r in rs]).astype(np.float32)
    return cols
