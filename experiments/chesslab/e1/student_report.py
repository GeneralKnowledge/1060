"""Student confirmation report (rules in results/e1-student-plan.json).

  python3 -m e1.student_report --out results/e1-students
"""
import argparse
import json
import math
import os

from e1.site import combine

NAMES = [("S8", "st-S8"), ("S4", "st-S4"), ("St", "st-St"), ("SH1", "st-SH1"), ("SH15", "st-SH15"),
         ("P8", "pt-P8"), ("P4", "pt-P4"), ("Pt", "pt-Pt"), ("PH1", "pt-PH1"), ("PH15", "pt-PH15")]
FMT = {"8": "int8", "4": "int4", "t": "ternary", "H1": "int8 + ternary (4% impact)", "H15": "int8 + int4 (2% impact)"}
SEEDS = (600001, 600002)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/clw")
    ap.add_argument("--out", default="results/e1-students")
    a = ap.parse_args()
    rows = {}
    for name, d in NAMES:
        r = {"name": name, "format": FMT[name[1:]], "qat": name[0] == "S"}
        tj = os.path.join(a.root, d, "train.json")
        r["bytes_xz"] = json.load(open(tj)).get("packed_xz_bytes") if os.path.exists(tj) else None
        dep = os.path.join(a.root, d, "deploy.json")
        if os.path.exists(dep):
            r["ft_bytes_per_row"] = round(json.load(open(dep))["ft_row_bytes"]["mean_bytes_per_row"], 1)
        res = [os.path.join(a.root, "students", f"{d}-{s}", "result.json") for s in SEEDS]
        if all(os.path.exists(p) for p in res):
            ps = [json.load(open(p)) for p in res]
            c = combine(ps)
            e, err = c["elo_b_vs_a"], c["elo_err"]
            r["seeds"] = [[round(p["elo_b_vs_a"], 1), round(p["elo_err"], 1)] for p in ps]
            r["pooled"] = [round(e, 1), round(err, 1)]
            se = err / 1.96
            r["p_stronger"] = 0.5 * math.erfc(e / se / math.sqrt(2))
            r["raw_stronger"] = e - err > 0 and all(p["elo_b_vs_a"] > 0 for p in ps)
            r["not_weaker_20"] = e - err > -20 and all(p["elo_b_vs_a"] > -20 for p in ps)
        rows[name] = r
    fam = sorted([r for r in rows.values() if "p_stronger" in r], key=lambda r: r["p_stronger"])
    stop = False
    for i, r in enumerate(fam):
        ok = (not stop) and r["raw_stronger"] and r["p_stronger"] < 0.025 / (len(fam) - i)
        r["holm_stronger"] = ok
        stop = stop or not ok
    qat = []
    for f in ("8", "4", "t", "H1", "H15"):
        s, p = rows["S" + f], rows["P" + f]
        if "pooled" in s and "pooled" in p:
            d = s["pooled"][0] - p["pooled"][0]
            thr = math.hypot(s["pooled"][1], p["pooled"][1])
            same = all((s["seeds"][k][0] - p["seeds"][k][0]) * d > 0 for k in range(2))
            qat.append({"format": FMT[f], "qat_minus_ptq": round(d, 1), "threshold": round(thr, 1),
                        "verdict": ("QAT better" if d > 0 else "QAT worse") if abs(d) > thr and same else "no confirmed difference"})
    json.dump({"plan": "results/e1-student-plan.json", "rows": list(rows.values()), "qat_effect": qat},
              open(a.out + ".json", "w"), indent=1)

    def verdict(r):
        if "pooled" not in r:
            return "pending"
        if r["holm_stronger"]:
            return "stronger (Holm)"
        if r["raw_stronger"]:
            return "stronger (raw rule only, fails Holm)"
        if r["not_weaker_20"]:
            return "not measurably weaker within -20 Elo"
        return "weaker / not demonstrated"
    L = ["# Low-bit students from D1 vs the original small net (20k nodes, 500 pairs per seed, seeds 600001/2)", "",
         "| Name | Format | QAT | Bytes (packed+xz) | FT bytes per row | Seed 600001 | Seed 600002 | Pooled | Verdict |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows.values():
        sd = [f"{x[0]:+.0f} ± {x[1]:.0f}" for x in r.get("seeds", [])] or ["pending", "pending"]
        po = f"{r['pooled'][0]:+.0f} ± {r['pooled'][1]:.0f}" if "pooled" in r else "-"
        L.append(f"| {r['name']} | {r['format']} | {'yes' if r['qat'] else 'no'} | {r['bytes_xz'] or '-':,} | "
                 f"{r.get('ft_bytes_per_row', '-')} | {sd[0]} | {sd[1]} | {po} | {verdict(r)} |")
    L += ["", "QAT effect (student minus its no-QAT twin, same seeds and openings):", ""]
    for q in qat:
        L.append(f"- {q['format']}: {q['qat_minus_ptq']:+.1f} (threshold {q['threshold']:.1f}) -> {q['verdict']}")
    L += ["", "References: D1 +54 ± 13 vs original (2.90 MB as packed+xz original); E1 post-training best "
          "confirmed: 0.75 MB -174, 1 MB -69, 1.25 MB -28, 1.5 MB -19; ladder 2.75 MB +1.",
          "Eval speed: fake quantisation runs on Stockfish's stock kernels, so nps is unchanged (no speed claim); "
          "FT bytes per row is from the packed deployment layout (results/e1-deploy-r1.json)."]
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
