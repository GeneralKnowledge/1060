"""Direct paired comparison of two candidates (e.g. PPO s48 vs the router fallback).

Both candidates sit in slot 0 of the same lineups on the same seeds and decks; the reported effect is
A minus B in adjusted bb/100 per table and seed, pooled over deck blocks of all seeds, with a
Holm-Bonferroni worst-table test (as for the fallback confirmation). E1-A is also run in slot 0 so each
candidate's own effect vs the incumbent is reported from the same deals.

Seeds: dev (1-449) for harness tests, monitor (3000-9999) for screens, confirmation (450-499) only with
--confirm and a pre-registered rule committed first. Held-out seeds are refused here.

    python research/compare_challengers.py --a neural:training/checkpoints/ppo_s48.npz \
        --b fallback:8090,router,results/fallback_router.json --seeds 100 --decks 200 --out /tmp/cmp.json
"""
import argparse
import json
import math
import sys
import time

sys.path.insert(0, ".")
from tournaments.runner import paired_diff, run_match  # noqa: E402

P = 8090
TABLES = {
    "soft": ["random", "station", "tight", "aggressive", "balanced"],
    "styles": ["style:tight", "style:aggressive", "style:bluffer", "style:positional", "style:adaptive"],
    "adversarial": ["baitswitch", "baitswitch", "showbluffer", "showbluffer", "balanced"],
    "5xE1-A": ["mathematical"] * 5,
    "mixed": ["station", "aggressive", f"sharingan:{P}", "mathematical", "style:bluffer"],
}


def pooled(rows):
    m = sum(r["diff_bb_per_100"] for r in rows) / len(rows)
    se = math.sqrt(sum(((r["ci95"][1] - r["ci95"][0]) / 3.92) ** 2 for r in rows)) / len(rows)
    return m, se


def holm_losses(per):
    ps = sorted(((math.erfc(abs(m / s) / math.sqrt(2)), t, m) for t, (m, s) in per.items()))
    out = []
    for i, (p, t, m) in enumerate(ps):
        if p > 0.05 / (len(ps) - i):
            break
        if m < 0:
            out.append(t)
    return out


def summarise(rows_by_table):
    per = {t: pooled(v) for t, v in rows_by_table.items()}
    m, se = pooled([r for v in rows_by_table.values() for r in v])
    return {"pooled": [round(m, 1), round(m - 1.96 * se, 1), round(m + 1.96 * se, 1)],
            "per_table": {t: [round(x, 1), round(x - 1.96 * s, 1), round(x + 1.96 * s, 1)] for t, (x, s) in per.items()},
            "holm_significant_losses": holm_losses(per)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True, help="base seeds; table i uses base + i")
    ap.add_argument("--decks", type=int, default=1000)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"A-B": {}, "A-E1A": {}, "B-E1A": {}}
    for ti, (t, opps) in enumerate(TABLES.items()):
        for base in a.seeds:
            s = base + ti
            ok = 1 <= s <= 449 or 3000 <= s <= 9999 or (a.confirm and 450 <= s <= 499)
            assert ok and not (500 <= s <= 999), f"seed {s} not allowed here"
            t0 = time.time()
            ma = run_match([a.a] + opps, a.decks, s, workers=4, chunk=50)
            mb = run_match([a.b] + opps, a.decks, s, workers=4, chunk=50)
            me = run_match(["mathematical"] + opps, a.decks, s, workers=4, chunk=50)
            for k, (x, y) in {"A-B": (ma, mb), "A-E1A": (ma, me), "B-E1A": (mb, me)}.items():
                res[k].setdefault(t, []).append({"seed": s, **paired_diff(x, y)})
            d = res["A-B"][t][-1]
            print(f"{t:12s} {s} A-B {d['diff_bb_per_100']:+8.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}] "
                  f"({time.time() - t0:.0f}s)", flush=True)
    out = {"a": a.a, "b": a.b, "decks_per_lineup": a.decks, "seeds": a.seeds,
           "summary": {k: summarise(v) for k, v in res.items()}, "runs": res}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
