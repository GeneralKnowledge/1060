"""Pooled summary of results/fallback_eval.json: per table and overall, seeds pooled (inverse of equal
weights: mean of per-seed paired effects, se from per-seed intervals), Holm-Bonferroni on per-table effects."""
import json
import math

import sys
IN = sys.argv[1] if len(sys.argv) > 1 else "results/fallback_eval.json"
d = json.load(open(IN))
runs = d["runs"]


def pooled(rows):
    m = sum(r["diff_bb_per_100"] for r in rows) / len(rows)
    se = math.sqrt(sum(((r["ci95"][1] - r["ci95"][0]) / 3.92) ** 2 for r in rows)) / len(rows)
    return m, se


def p_two(z):
    return math.erfc(abs(z) / math.sqrt(2))


out = {}
for name, tables in runs.items():
    per = {t: pooled(v) for t, v in tables.items()}
    allrows = [r for v in tables.values() for r in v]
    m, se = pooled(allrows)
    ps = sorted(((p_two(mm / s), t, mm) for t, (mm, s) in per.items()), key=lambda x: x[0])
    k = len(ps)
    sig_neg = []
    for i, (p, t, mm) in enumerate(ps):
        if p > 0.05 / (k - i):
            break
        if mm < 0:
            sig_neg.append(t)
    out[name] = {"pooled": [round(m, 1), round(m - 1.96 * se, 1), round(m + 1.96 * se, 1)],
                 "per_table": {t: [round(mm, 1), round(mm - 1.96 * s, 1), round(mm + 1.96 * s, 1)]
                               for t, (mm, s) in per.items()},
                 "holm_significant_losses": sig_neg,
                 "per_seed": {t: [round(r["diff_bb_per_100"], 1) for r in v] for t, v in tables.items()}}
json.dump(out, open(IN.replace(".json", "_summary.json"), "w"), indent=1)
for n, v in out.items():
    print(f"{n:13s} pooled {v['pooled']}  losses {v['holm_significant_losses']}")
    print("   ", {t: x[0] for t, x in v["per_table"].items()})
