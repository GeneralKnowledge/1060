"""Neural agents: equity feature at 48 vs 100 Monte Carlo samples, trained and played on the same value.

Each subject sits in slot 0 and is paired against E1-A in the same slot on the same deals. Seeds come from
the monitor range (3000-9999): unseen by training (train >= 10000) and by every earlier evaluation here, and
not the held-out benchmark (500-999), which stays reserved for final claims.

    python research/feature_samples_compare.py --decks 1500 --seeds 5000 5100
"""
import argparse
import json
import sys
import time

sys.path.insert(0, ".")
from tournaments.runner import paired_diff, run_match  # noqa: E402

C = "training/checkpoints"
SUBJECTS = {
    "bc_s48": f"neural:{C}/bc_s48.npz", "bc_s100": f"neural:{C}/bc_s100.npz",
    "ppo_s48": f"neural:{C}/ppo_s48.npz", "ppo_s100": f"neural:{C}/ppo_s100.npz",
    "legacy_bc_mismatch48": f"neural:{C}/bc.npz,samples=48",  # how bc.npz was played until now
    "legacy_bc_matched100": f"neural:{C}/bc.npz,samples=100",
}
TABLES = {
    "soft": ["random", "station", "tight", "aggressive", "balanced"],
    "styles": ["style:tight", "style:aggressive", "style:bluffer", "style:positional", "style:adaptive"],
    "5xE1-A": ["mathematical"] * 5,
    "adversarial": ["baitswitch", "baitswitch", "showbluffer", "showbluffer", "balanced"],
}


def cost(n=400):
    """Microseconds per decision (features + forward) for each sample count, on recorded game states."""
    import random as _r
    from poker.agents.neural import NeuralAgent, load
    from sim.play import Job, run
    from poker.representation import exact
    import numpy as np
    out = run(Job(["mathematical", "random", "station", "tight", "aggressive", "balanced"], 3999, 0, 40,
                  record=[0]))
    d = out["decisions"][0]
    buf, lens = np.asarray(d["exact"]).tobytes(), np.asarray(d["exact_len"])
    offs = np.concatenate([[0], np.cumsum(lens)])
    obs = [exact.decode(buf[offs[i]:offs[i + 1]]) for i in range(min(n, len(lens)))]
    res = {}
    for s in (48, 100):
        ag = NeuralAgent(0, load(f"{C}/bc_s{s}.npz"), greedy=True)
        ag.rng = _r.Random(1)
        t = time.perf_counter()
        for o in obs:
            ag.act(o)
        res[s] = round((time.perf_counter() - t) / len(obs) * 1e6, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", type=int, default=1500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[5000, 5100])
    ap.add_argument("--out", default="results/feature_samples_compare.json")
    a = ap.parse_args()
    us = cost()
    print("us per decision", us, flush=True)
    res = {}
    for ti, (tname, opps) in enumerate(TABLES.items()):
        for seed in a.seeds:
            s = seed + ti
            assert 3000 <= s <= 9999
            t = time.time()
            ref = run_match(["mathematical"] + opps, a.decks, s, workers=4, chunk=50)
            for name, spec in SUBJECTS.items():
                d = paired_diff(run_match([spec] + opps, a.decks, s, workers=4, chunk=50), ref)
                res.setdefault(name, {}).setdefault(tname, []).append({"seed": s, **d})
                print(f"{tname:12s} seed {s} {name:22s} {d['diff_bb_per_100']:+8.1f} "
                      f"[{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]", flush=True)
            print(f"  ({time.time() - t:.0f}s)", flush=True)
    summary = {n: {t: round(sum(x["diff_bb_per_100"] for x in v) / len(v), 1) for t, v in tb.items()}
               for n, tb in res.items()}
    for n in summary:
        summary[n]["mean"] = round(sum(summary[n].values()) / len(TABLES), 1)
    out = {"note": "paired vs E1-A, adjusted bb/100, monitor seeds; per-seed rows in runs",
           "us_per_decision": us, "decks_per_lineup": a.decks, "summary": summary, "runs": res}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
