"""SNG baselines for the frozen reference agents (E1-A, SHARINGAN B-local blueprint), dev seeds only.

Every lineup of a family uses the same seed and number of tournaments, so slot 0 can be compared between
lineups block by block (same cards, same seats). Writes results/sng/baselines.json and .md; full histories
go to --histories (large; not committed), with their digests in the JSON so a rerun can be checked.

    python research/sng_baselines.py --port 8090 --blocks 500 --workers 4
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, ".")
from sng.runner import paired, run_sng, save, team  # noqa: E402

E1 = ["random", "station", "tight", "aggressive", "balanced"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--blocks", type=int, default=500)
    ap.add_argument("--sym-blocks", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--histories", default="/tmp/sng_histories")
    ap.add_argument("--out", default="results/sng/baselines")
    ap.add_argument("--families", default="", help="comma-separated subset; others are kept from --out")
    a = ap.parse_args()
    S = f"sharingan:{a.port}"
    fam = {
        # family: (seed, blocks, config, {name: lineup})
        "e1_table": (31, a.blocks, "standard", {"E1-A": ["mathematical"] + E1, "Balanced (control)": ["balanced"] + E1,
                                                "SHARINGAN": [S] + E1}),
        "e1_table_noante": (32, a.blocks, "noante", {"E1-A": ["mathematical"] + E1, "SHARINGAN": [S] + E1}),
        "head_to_head": (33, a.sym_blocks, "standard", {"3 E1-A v 3 SHARINGAN": ["mathematical", S] * 3}),
        "symmetric": (34, a.sym_blocks, "standard", {"6 x E1-A": ["mathematical"] * 6, "6 x SHARINGAN": [S] * 6}),
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out = {"families": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    only = [f for f in a.families.split(",") if f]
    if only and os.path.exists(a.out + ".json"):
        out = json.load(open(a.out + ".json"))
    for fname, (seed, blocks, cfg, lineups) in fam.items():
        if only and fname not in only:
            continue
        runs = {}
        for lname, lineup in lineups.items():
            hp = os.path.join(a.histories, f"{fname}__{lname.replace(' ', '_').replace('(', '').replace(')', '')}.jsonl.gz")
            r = run_sng(lineup, seed, blocks, cfg, workers=a.workers, histories=hp, progress=True)
            runs[lname] = r
            print(fname, lname, f"{r['seconds']:.0f}s", r["digest"],
                  [(x["name"], round(x["payout_return"], 3)) for x in r["agents"]], flush=True)
        fam_out = {"seed": seed, "blocks": blocks, "config": cfg,
                   "runs": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in runs.items()}}
        names = list(runs)
        if fname.startswith("e1_table"):
            fam_out["paired_slot0"] = {f"{x} - {y}": paired(runs[x], runs[y], 0)
                                       for i, x in enumerate(names) for y in names[i + 1:]}
        if fname == "head_to_head":
            r = runs["3 E1-A v 3 SHARINGAN"]
            fam_out["team"] = {"E1-A (slots 0,2,4)": team(r["_blocks"], [0, 2, 4]),
                               "SHARINGAN (slots 1,3,5)": team(r["_blocks"], [1, 3, 5])}
        out["families"][fname] = fam_out
        json.dump(out, open(a.out + ".json", "w"), indent=1)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(out, open(a.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
