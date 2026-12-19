"""Base model challenge: E1-A vs frozen SHARINGAN vs hybrids, paired on the same deals and seats.

Each subject sits in slot 0; the reference lineup puts E1-A in slot 0 on the same seed. Dev seeds only.
Exploratory by default (one seed per table); pass --seeds for confirmation-style repeats on fresh dev seeds.

    python research/sharingan_hybrid_screen.py --decks 2000 --seeds 40
"""
import argparse
import json
import sys
import time

sys.path.insert(0, ".")
from poker.evaluation.metrics import mean_ci  # noqa: E402
from tournaments.runner import paired_diff, run_match  # noqa: E402

P = 8090
SUBJECTS = {"SHARINGAN": f"sharingan:{P}", "H-fixed-0.25": f"hybrid:{P},fixed,0.25",
            "H-conf-0.5": f"hybrid:{P},conf,0.5", "H-conf-1.0": f"hybrid:{P},conf,1.0"}
TABLES = {
    "soft": ["random", "station", "tight", "aggressive", "balanced"],
    "styles": ["style:tight", "style:aggressive", "style:bluffer", "style:positional", "style:adaptive"],
    "5xE1-A": ["mathematical"] * 5,
    "5xSHARINGAN": [f"sharingan:{P}"] * 5,
    "adversarial": ["baitswitch", "baitswitch", "showbluffer", "showbluffer", "balanced"],
    "mixed": ["station", "aggressive", f"sharingan:{P}", "mathematical", "style:bluffer"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[40])
    ap.add_argument("--out", default="results/sharingan_hybrid_screen.json")
    a = ap.parse_args()
    res = {}
    for ti, (tname, opps) in enumerate(TABLES.items()):
        for seed in a.seeds:
            s = seed * 10 + ti  # distinct dev seed per table
            assert 1 <= s <= 449
            t = time.time()
            ref = run_match(["mathematical"] + opps, a.decks, s, workers=4, chunk=50)
            for name, spec in SUBJECTS.items():
                m = run_match([spec] + opps, a.decks, s, workers=4, chunk=50)
                d = paired_diff(m, ref)
                res.setdefault(name, {}).setdefault(tname, []).append({"seed": s, **d})
                print(f"{tname:12s} seed {s:3d} {name:14s} {d['diff_bb_per_100']:+8.1f} "
                      f"[{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]", flush=True)
            print(f"  ({time.time() - t:.0f}s)", flush=True)
    summary = {}
    for name, tables in res.items():
        per = {t: round(sum(x["diff_bb_per_100"] for x in v) / len(v), 1) for t, v in tables.items()}
        summary[name] = {"per_table": per, "mean_over_tables": round(sum(per.values()) / len(per), 1),
                         "worst_table": min(per, key=per.get), "worst": min(per.values())}
    out = {"note": "EXPLORATORY unless repeated on fresh dev seeds; paired vs E1-A in the same seat, adjusted bb/100",
           "decks_per_lineup": a.decks, "hands_per_lineup": a.decks * 6, "summary": summary, "runs": res}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
