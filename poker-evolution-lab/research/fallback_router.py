"""Selective fallback experiment: E1-A by default, SHARINGAN only where E1-A looks weak.

Oracle: at every decision where E1-A's and the blueprint's actions differ, replay the hand from its start
with each choice (same deck, same agent states, the subject's earlier choices forced) and read the
subject's chip result. The oracle knows the cards still to come and one continuation of everyone's play,
so it is an upper bound on what any router could gain, never a deployable agent.

Stages (all paired vs E1-A in the same slot on the same decks, adjusted bb/100):
  collect  train seeds (>= 10000), TRAIN opponents only: subject plays E1-A, every differing decision gets
           the oracle value difference d = v(blueprint) - v(E1-A) as a label (labels may use hidden
           information; features never do)
  fit      threshold t for 'thresh' (chosen on train labels only) and the logistic router
  eval     monitor seeds (unseen deals); tables with TRAIN opponent types and with UNSEEN opponent types;
           subjects E1-A-in-wrapper, old hybrids (controls), thresh, router, oracle

    python research/fallback_router.py collect --decks 300
    python research/fallback_router.py fit
    python research/fallback_router.py eval --decks 1000 --seeds 6000 6100
"""
import argparse
import copy
import json
import multiprocessing as mp
import random
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from poker.agents.fallback import FEATURES  # noqa: E402
from poker.agents.teacher import bucket  # noqa: E402
from poker.environment.game import play_hand  # noqa: E402
from poker.evaluation.metrics import AgentStats  # noqa: E402
from poker.strategy.equity import preflop_percentile_table  # noqa: E402
from tournaments.opponents import make  # noqa: E402
from tournaments.runner import TableConfig, deck_for, paired_diff, run_match  # noqa: E402
from tournaments.seating import rotations  # noqa: E402

P = 8090
TRAIN_TABLES = {
    "soft": ["random", "station", "tight", "aggressive", "balanced"],
    "styles": ["style:tight", "style:aggressive", "style:bluffer", "style:positional", "style:adaptive"],
}
UNSEEN_TABLES = {  # opponent types the router never trains against
    "adversarial": ["baitswitch", "baitswitch", "showbluffer", "showbluffer", "balanced"],
    "5xE1-A": ["mathematical"] * 5,
    "mixed": ["station", "aggressive", f"sharingan:{P}", "mathematical", "style:bluffer"],
}
ROUTER = "results/fallback_router.json"


def _work_oracle(args):
    """tournaments.runner._work with the subject in slot 0 in oracle mode (identical seeding, so the result
    pairs with run_match on the same seed). label_only: play E1-A, only record oracle labels."""
    lineup, seed, start, stop, cfg, label_only = args
    preflop_percentile_table()
    n = len(lineup)
    agents = [make(name, seed * 7919 + i * 104729 + start) for i, name in enumerate(lineup)]
    subj = agents[0]
    assert subj.name == "fallback"
    names = [f"P{i + 1}" for i in range(n)]
    stats = [AgentStats() for _ in range(n)]
    blocks = [[0.0] * (stop - start) for _ in range(n)]
    blocks_adj = [[0.0] * (stop - start) for _ in range(n)]
    rng = random.Random(seed ^ 0x5EED ^ start)
    ctx = {}
    rows = []
    checked = [0]

    def value(prefix):
        ag2 = copy.deepcopy(ctx["snap"])
        s2 = ag2[0]
        s2.forced, s2.oracle, s2.log = list(prefix), None, None
        rec = play_hand([ag2[a] for a in ctx["rot"]], ctx["deck"], stack=cfg.stack_bb * cfg.bb, sb=cfg.sb,
                        bb=cfg.bb, allin_samples=0, rng=random.Random(0), players=[names[a] for a in ctx["rot"]])
        return rec.payoffs[ctx["seat"]] / cfg.bb, rec

    def oracle(agent, obs, a_ex, a_bp):
        prefix = list(agent.hand_choices)
        v_ex, _ = value(prefix + ["ex"])
        v_bp, _ = value(prefix + ["bp"])
        d = v_bp - v_ex
        rows.append({"x": ctx["x"].tolist(), "d": d, "street": obs.street})
        return "ex" if label_only or d <= 0 else "bp"

    subj.oracle = oracle
    orig_features = subj.features

    def features_spy(obs, resp, a_ex):  # keep the decision-time features of the current decision
        x = orig_features(obs, resp, a_ex)
        ctx["x"] = x
        return x

    subj.features = features_spy
    rots = rotations(n)
    for b, k in enumerate(range(start, stop)):
        deck = deck_for(seed, k)
        for i, ag in enumerate(agents):
            ag.rng.seed(seed * 1_000_003 + k * 31 + i)
        for rot in rots:
            seated = [agents[a] for a in rot]
            del subj.features  # the snapshot must not carry the spy or the oracle
            subj.oracle = None
            ctx.update(snap=copy.deepcopy(agents), rot=rot, deck=deck, seat=rot.index(0))
            subj.features, subj.oracle = features_spy, oracle
            rec = play_hand(seated, deck, stack=cfg.stack_bb * cfg.bb, sb=cfg.sb, bb=cfg.bb,
                            allin_samples=cfg.allin_samples, rng=rng, players=[names[a] for a in rot])
            if checked[0] < 3:  # replaying the real choices must reproduce the real hand exactly
                v, rr = value(list(subj.hand_choices))
                assert v == rec.payoffs[ctx["seat"]] / cfg.bb, "replay diverged"
                checked[0] += 1
            adj = rec.allin_adjusted()
            for seat, a in enumerate(rot):
                stats[a].add(rec, seat)
                blocks[a][b] += rec.payoffs[seat]
                blocks_adj[a][b] += adj[seat]
    return start, stats, blocks, blocks_adj, rows


def run_oracle(lineup, decks, seed, label_only, workers=4, chunk=50, cfg=None):
    cfg = cfg or TableConfig()
    n = len(lineup)
    jobs = [(lineup, seed, s, min(decks, s + chunk), cfg, label_only) for s in range(0, decks, chunk)]
    blocks = [[0.0] * decks for _ in range(n)]
    blocks_adj = [[0.0] * decks for _ in range(n)]
    rows = []
    with mp.get_context("fork").Pool(workers) as pool:
        for start, st, bl, bla, r in pool.imap_unordered(_work_oracle, jobs):
            for i in range(n):
                blocks[i][start:start + len(bl[i])] = bl[i]
                blocks_adj[i][start:start + len(bla[i])] = bla[i]
            rows.extend(r)
    return {"lineup": lineup, "seed": seed, "decks": decks, "table": cfg.__dict__, "_blocks": blocks,
            "_blocks_adj": blocks_adj}, rows


def collect(a):
    out = []
    for ti, (t, opps) in enumerate(TRAIN_TABLES.items()):
        for seed in a.seeds:
            s = seed + ti
            assert s >= 10000
            t0 = time.time()
            _, rows = run_oracle([f"fallback:{P},oracle,0"] + opps, a.decks, s, label_only=True)
            for r in rows:
                r["table"], r["seed"] = t, s
            out.extend(rows)
            print(f"collect {t} seed {s}: {len(rows)} differing decisions ({time.time() - t0:.0f}s)", flush=True)
    json.dump(out, open("/tmp/fallback_labels.json", "w"))
    d = np.array([r["d"] for r in out])
    print(f"{len(out)} labels; blueprint better on {np.mean(d > 0):.3f}, worse {np.mean(d < 0):.3f}, "
          f"equal {np.mean(d == 0):.3f}; oracle gain {d[d > 0].sum():.0f} bb")


def fit(a):
    rows = json.load(open("/tmp/fallback_labels.json"))
    X = np.array([r["x"] for r in rows], dtype=np.float64)
    d = np.array([r["d"] for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    # threshold rule: pick t on train labels only
    am = X[:, FEATURES.index("abs_margin")]
    cand = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]
    gains = {t: float(d[am < t].sum()) for t in cand}
    t_best = max(gains, key=gains.get)
    # logistic router: y = blueprint better, weight |d|; validation split by seed (whole sessions)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    y = (d > 0).astype(float)
    w8 = np.abs(d)
    val = seeds == seeds.max()
    W, B = np.zeros(Z.shape[1]), 0.0
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(Z[~val] @ W + B)))
        g = (p - y[~val]) * w8[~val]
        W -= 0.05 * (Z[~val].T @ g / w8[~val].sum() + 1e-3 * W)
        B -= 0.05 * g.sum() / w8[~val].sum()
    fire = (Z @ W + B) > 0
    res = {"threshold": t_best, "threshold_gain_train_bb": gains,
           "router_val_gain_bb": float(d[val & fire].sum()), "router_val_fire_rate": float(fire[val].mean()),
           "oracle_val_gain_bb": float(d[val & (d > 0)].sum()), "val_seed": int(seeds.max()),
           "labels": len(rows),
           # router in raw-feature space: z = x @ w + b
           "w": (W / sd).tolist(), "b": float(B - (W * mu / sd).sum()), "features": FEATURES}
    json.dump(res, open(ROUTER, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("w", "features")}, indent=1))


def evaluate(a):
    r = json.load(open(ROUTER))
    subjects = {"E1-A-wrapper": f"fallback:{P},e1a,0", "H-fixed-0.25": f"hybrid:{P},fixed,0.25",
                "H-conf-0.5": f"hybrid:{P},conf,0.5", "FB-thresh": f"fallback:{P},thresh,{r['threshold']}",
                "FB-router": f"fallback:{P},router,{ROUTER}"}
    res = {}
    tables = {**{("seen", k): v for k, v in TRAIN_TABLES.items()}, **{("unseen", k): v for k, v in UNSEEN_TABLES.items()}}
    for ti, ((kind, t), opps) in enumerate(tables.items()):
        for seed in a.seeds:
            s = seed + ti
            assert (3000 <= s <= 9999) or (a.confirm and 450 <= s <= 499)
            t0 = time.time()
            ref = run_match(["mathematical"] + opps, a.decks, s, workers=4, chunk=50)
            for name, spec in subjects.items():
                d = paired_diff(run_match([spec] + opps, a.decks, s, workers=4, chunk=50), ref)
                res.setdefault(name, {}).setdefault(t, []).append({"seed": s, "opponents": kind, **d})
                print(f"{kind:6s} {t:12s} {s} {name:13s} {d['diff_bb_per_100']:+8.1f} "
                      f"[{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]", flush=True)
            m, _ = run_oracle([f"fallback:{P},oracle,0"] + opps, a.decks, s, label_only=False)
            d = paired_diff(m, ref)
            res.setdefault("ORACLE", {}).setdefault(t, []).append({"seed": s, "opponents": kind, **d})
            print(f"{kind:6s} {t:12s} {s} {'ORACLE':13s} {d['diff_bb_per_100']:+8.1f} "
                  f"[{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]  ({time.time() - t0:.0f}s)", flush=True)
    summary = {n: {t: round(sum(x["diff_bb_per_100"] for x in v) / len(v), 1) for t, v in tb.items()}
               for n, tb in res.items()}
    out = {"note": "paired vs E1-A (plain) in slot 0, adjusted bb/100, " + ("confirmation" if a.confirm else "monitor") + " seeds " + " ".join(map(str, a.seeds)) + " (+table index); ORACLE is an upper bound "
                   "(knows future cards), not an agent", "router": {k: r[k] for k in ("threshold", "val_seed")},
           "decks_per_lineup": a.decks, "summary": summary, "runs": res}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["collect", "fit", "eval"])
    ap.add_argument("--decks", type=int, default=300)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--confirm", action="store_true", help="allow confirmation seeds 450-499 (frozen router only)")
    ap.add_argument("--out", default="results/fallback_eval.json")
    a = ap.parse_args()
    if a.stage == "collect":
        a.seeds = a.seeds or [10400, 10500, 10600]
        collect(a)
    elif a.stage == "fit":
        fit(a)
    else:
        a.seeds = a.seeds or [6000, 6100]
        evaluate(a)
