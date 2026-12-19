"""Six-max tournament runner: seeded duplicate decks, seat rotation, parallel workers.

A block = one deck played n times with the seats rotated. Blocks are independent,
so confidence intervals are computed over blocks. A session = `chunk` consecutive
blocks with the same agent instances (so opponent models learn within a session);
results depend on seed, lineup and session length, never on the number of workers. Deck k depends only on (seed, k),
so two lineups run with the same seed see exactly the same cards (paired comparison).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import random
import time
from dataclasses import dataclass

from poker.environment.game import play_hand
from poker.evaluation.metrics import AgentStats, mean_ci
from poker.strategy.cards import new_deck
from poker.strategy.equity import preflop_percentile_table

from .opponents import make
from .seating import rotations


@dataclass
class TableConfig:
    stack_bb: int = 100
    sb: int = 50  # blinds 1/2 expressed as 50/100 chips for finer bet sizes; bb/100 is unaffected
    bb: int = 100
    allin_samples: int = 300


def deck_for(seed: int, k: int) -> list[str]:
    assert 0 <= k < 1_000_003, "deck index would collide with the next seed"
    return new_deck(random.Random(seed * 1_000_003 + k))


def _work(args):
    lineup, seed, start, stop, cfg, allow_heldout = args
    preflop_percentile_table()
    n = len(lineup)
    agents = [make(name, seed * 7919 + i * 104729 + start, allow_heldout) for i, name in enumerate(lineup)]
    names = [f"P{i + 1}" for i in range(n)]  # anonymous screen names, stable for the whole chunk
    stats = [AgentStats() for _ in range(n)]
    blocks = [[0.0] * (stop - start) for _ in range(n)]
    blocks_adj = [[0.0] * (stop - start) for _ in range(n)]
    rng = random.Random(seed ^ 0x5EED ^ start)
    rots = rotations(n)
    for b, k in enumerate(range(start, stop)):
        deck = deck_for(seed, k)
        for i, ag in enumerate(agents):  # per-block reseed: results do not depend on worker count
            ag.rng.seed(seed * 1_000_003 + k * 31 + i)
        for rot in rots:
            seated = [agents[a] for a in rot]
            rec = play_hand(seated, deck, stack=cfg.stack_bb * cfg.bb, sb=cfg.sb, bb=cfg.bb,
                            allin_samples=cfg.allin_samples, rng=rng, players=[names[a] for a in rot])
            assert sum(rec.payoffs) == 0, "chips not conserved"
            adj = rec.allin_adjusted()
            for seat, a in enumerate(rot):
                stats[a].add(rec, seat)
                blocks[a][b] += rec.payoffs[seat]
                blocks_adj[a][b] += adj[seat]
    return start, stats, blocks, blocks_adj


def run_match(lineup: list[str], decks: int, seed: int, workers: int = 4, chunk: int = 250,
              cfg: TableConfig | None = None, progress: bool = False, allow_heldout: bool = False) -> dict:
    cfg = cfg or TableConfig()
    n = len(lineup)
    jobs = [(lineup, seed, s, min(decks, s + chunk), cfg, allow_heldout) for s in range(0, decks, chunk)]
    t0 = time.time()
    stats = [AgentStats() for _ in range(n)]
    blocks: list[list[float]] = [[0.0] * decks for _ in range(n)]
    blocks_adj: list[list[float]] = [[0.0] * decks for _ in range(n)]
    with mp.get_context("fork").Pool(workers) as pool:
        for done, (start, st, bl, bla) in enumerate(pool.imap_unordered(_work, jobs), 1):
            for i in range(n):
                stats[i].merge(st[i])
                blocks[i][start:start + len(bl[i])] = bl[i]
                blocks_adj[i][start:start + len(bla[i])] = bla[i]
            if progress:
                print(f"  chunk {done}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    secs = time.time() - t0
    hands = decks * n
    agents = []
    for i, name in enumerate(lineup):
        per_hand = [v / n / cfg.bb * 100 for v in blocks[i]]  # block -> bb/100
        per_hand_adj = [v / n / cfg.bb * 100 for v in blocks_adj[i]]
        m, lo, hi = mean_ci(per_hand)
        ma, loa, hia = mean_ci(per_hand_adj)
        agents.append({"slot": i, "name": name, "bb_per_100": m, "ci95": [lo, hi],
                       "allin_adj_bb_per_100": ma, "allin_adj_ci95": [loa, hia],
                       **{k: v for k, v in stats[i].summary(cfg.bb).items()
                          if k not in ("bb_per_100", "allin_adj_bb_per_100")}})
    decisions = sum(s.decisions for s in stats)
    return {"lineup": lineup, "seed": seed, "decks": decks, "hands": hands, "decisions": decisions,
            "seconds": secs, "hands_per_s": hands / secs, "table": cfg.__dict__, "agents": agents,
            "_blocks": blocks, "_blocks_adj": blocks_adj}


def paired_diff(a: dict, b: dict, slot: int = 0, adjusted: bool = True) -> dict:
    """Difference in bb/100 of `slot` between two matches run on the same seed (same decks)."""
    assert a["seed"] == b["seed"] and a["decks"] == b["decks"]
    key = "_blocks_adj" if adjusted else "_blocks"
    n = len(a["lineup"])
    bb = a["table"]["bb"]
    d = [(x - y) / n / bb * 100 for x, y in zip(a[key][slot], b[key][slot])]
    m, lo, hi = mean_ci(d)
    return {"diff_bb_per_100": m, "ci95": [lo, hi], "adjusted": adjusted}


def save(result: dict, path: str) -> None:
    out = {k: v for k, v in result.items() if not k.startswith("_")}
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
