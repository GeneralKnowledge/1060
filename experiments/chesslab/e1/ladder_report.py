"""Ladder confirmation report (results/e1-ladder-plan.json rules).

  python3 -m e1.ladder_report --lab /tmp/clw/lab2 --out results/e1-ladder
"""
import argparse
import json
import math
import sqlite3

from e1.site import combine

MARGIN = -20.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default="/tmp/clw/lab2")
    ap.add_argument("--out", default="results/e1-ladder")
    a = ap.parse_args()
    db = sqlite3.connect(f"file:{a.lab}/lab.db?mode=ro", uri=True)
    cands = {r[0]: {"population": r[1], "budget": r[2], "bytes": r[3]} for r in
             db.execute("select id, population, budget, bytes from candidates")}
    runs = {}
    for cand, seed, status, m in db.execute(
            "select cand, seed, status, metrics from jobs where stage='confirm' order by cand, seed"):
        runs.setdefault(cand, {})[seed] = json.loads(m) if status == "done" and m else None
    rows = []
    for cand, by_seed in runs.items():
        c = dict(cands[cand], cand=cand)
        c["pop"] = c["population"].split("-", 1)[1]
        done = [v for v in by_seed.values() if v]
        c["seeds"] = {s: (round(v["elo"], 1), round(v["elo_err"], 1)) if v else None for s, v in by_seed.items()}
        if len(done) == len(by_seed) == 2:
            parts = [dict(v, elo_b_vs_a=v["elo"]) for v in done]
            p = combine(parts)
            c["pooled"] = (round(p["elo_b_vs_a"], 1), round(p["elo_err"], 1))
            lo = p["elo_b_vs_a"] - p["elo_err"]
            ok = lo > MARGIN and all(v["elo"] > MARGIN for v in done)
            c["lower"] = round(lo, 1)
            c["verdict"] = "not measurably weaker within -20 Elo" if ok else "not demonstrated"
            se = p["elo_err"] / 1.96
            c["p_noninf"] = 0.5 * math.erfc((p["elo_b_vs_a"] - MARGIN) / se / math.sqrt(2))
        else:
            c["verdict"] = "pending"
        rows.append(c)
    rows.sort(key=lambda r: (r["budget"], r["pop"]))
    prim = []
    for b in sorted({r["budget"] for r in rows}):
        pair = {r["pop"]: r for r in rows if r["budget"] == b}
        if len(pair) < 2 or "pooled" not in pair["sensitivity"] or "pooled" not in pair["activity"]:
            prim.append({"budget": b, "verdict": "pending"})
            continue
        s, ac = pair["sensitivity"], pair["activity"]
        d = s["pooled"][0] - ac["pooled"][0]
        thr = math.hypot(s["pooled"][1], ac["pooled"][1])
        same = all((s["seeds"][k][0] - ac["seeds"][k][0]) * d > 0 for k in s["seeds"])
        prim.append({"budget": b, "sens_minus_act": round(d, 1), "threshold": round(thr, 1),
                     "verdict": "confirmed" if abs(d) > thr and same else "not confirmed"})
    # Holm across the family of non-inferiority tests (one-sided, alpha 0.025 as the 95% CI)
    fam = sorted([r for r in rows if "p_noninf" in r], key=lambda r: r["p_noninf"])
    stop = False
    for i, r in enumerate(fam):
        thr = 0.025 / (len(fam) - i)
        r["holm_pass"] = (not stop) and r["p_noninf"] < thr and r["verdict"].startswith("not measurably")
        stop = stop or not r["holm_pass"]
    passing = [r for r in rows if r.get("verdict", "").startswith("not measurably")]
    ceiling = min((r["budget"] for r in passing), default=None)
    out = {"plan": "results/e1-ladder-plan.json", "rows": rows, "primary": prim,
           "ceiling_budget": ceiling}
    json.dump(out, open(a.out + ".json", "w"), indent=1, default=str)
    L = ["# E1 budget ladder: confirmation (vs original small net, 20k nodes, 500 pairs per seed)", "",
         "| Budget | Allocation | Bytes | Seed 300001 | Seed 300002 | Pooled | Lower 95% | Verdict (plan rule) | One-sided p vs -20 | Holm (family of all candidates) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sd = [f"{v[0]:+.0f} ± {v[1]:.0f}" if v else "pending" for v in r["seeds"].values()]
        po = f"{r['pooled'][0]:+.0f} ± {r['pooled'][1]:.0f}" if "pooled" in r else "-"
        tail = (f"{r.get('lower', '-')} | {r['verdict']} | {r['p_noninf']:.3f} | {'pass' if r.get('holm_pass') else 'fail'} |"
                if "p_noninf" in r else f"- | {r['verdict']} | - | - |")
        L.append(f"| {r['budget']/1e6:.2f} MB | {r['pop']} | {r['bytes']:,} | {sd[0]} | {sd[1]} | {po} | " + tail)
    L += ["", "Primary (sensitivity minus activity, per budget):", ""]
    for p in prim:
        L.append(f"- {p['budget']/1e6:.2f} MB: " + (f"{p['sens_minus_act']:+.1f} vs threshold {p['threshold']:.1f} -> {p['verdict']}"
                                                  if "threshold" in p else "pending"))
    L += ["", f"Ceiling (smallest budget passing non-inferiority): {ceiling/1e6:.2f} MB" if ceiling else
          "", "No candidate passes the -20 Elo non-inferiority rule." if not ceiling else ""]
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
