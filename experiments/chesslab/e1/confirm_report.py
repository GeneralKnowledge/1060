"""E1 confirmation report, following the protocol frozen in results/e1-confirm-freeze.json.

Per budget and population: preliminary Elo (seed 11), each confirmation seed on its own,
the pooled result, screening metrics by phase, and the rank change from preliminary to
confirmation. The primary comparison per budget (evo-sensitivity vs evo-activity) is
'confirmed' only if the pooled difference exceeds 1.96 * combined standard error AND has
the same sign on both seeds. Identical nets (same SHA-256) are listed once.

python3 e1/confirm_report.py --lab /tmp/clw/lab1 --freeze results/e1-confirm-freeze.json \
    --out results/e1-confirm.json --md results/e1-confirm.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e1.site import combine  # noqa: E402

PHASES = ("opening", "middlegame", "endgame")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True)
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", required=True)
    a = ap.parse_args()
    freeze = json.load(open(a.freeze))
    seeds = freeze["confirm_seeds"]
    db = sqlite3.connect(os.path.join(a.lab, "lab.db"))
    cands = {}
    for cid, pop, budget, by in db.execute(
            "select distinct c.id, c.population, c.budget, c.bytes from candidates c join jobs j on j.cand=c.id "
            "where j.stage='confirm'"):
        cands[cid] = {"id": cid, "population": pop, "budget": budget, "bytes": by, "seeds": {}}
    for cid, stage, seed, status, metrics in db.execute(
            "select cand, stage, seed, status, metrics from jobs where status='done'"):
        if cid not in cands or not metrics:
            continue
        m = json.loads(metrics)
        c = cands[cid]
        if stage == "confirm":
            c["seeds"][str(seed)] = m
        else:
            c[stage] = m
    for c in cands.values():
        parts = [c["seeds"][str(s)] for s in seeds if str(s) in c["seeds"]]
        c["complete"] = len(parts) == len(seeds)
        if parts:
            p = combine(parts)
            c["pooled"] = {"elo": p["elo_b_vs_a"], "elo_err": p["elo_err"], "games": p["games"]}
        net = os.path.join(a.lab, "cand", str(c["id"]), "net.nnue")
        c["net_sha256"] = sha(net) if os.path.exists(net) else None
    # identical nets across every lab candidate (not just finalists)
    dup = {}
    for cid, in db.execute("select id from candidates"):
        net = os.path.join(a.lab, "cand", str(cid), "net.nnue")
        if os.path.exists(net):
            dup.setdefault(sha(net), []).append(cid)
    dups = {h: ids for h, ids in dup.items() if len(ids) > 1}
    n_cands = sum(len(v) for v in dup.values())

    budgets = sorted({c["budget"] for c in cands.values()})
    verdicts = {}
    for b in budgets:
        row = {c["population"]: c for c in cands.values() if c["budget"] == b}
        s, t = row.get("evo-sensitivity"), row.get("evo-activity")
        if not (s and t and s["complete"] and t["complete"]):
            verdicts[b] = {"status": "pending"}
            continue
        diff = s["pooled"]["elo"] - t["pooled"]["elo"]
        thr = math.hypot(s["pooled"]["elo_err"], t["pooled"]["elo_err"])  # elo_err is already 1.96*se
        signs = [math.copysign(1, s["seeds"][str(k)]["elo"] - t["seeds"][str(k)]["elo"]) for k in seeds]
        ok = abs(diff) > thr and len(set(signs)) == 1 and signs[0] == math.copysign(1, diff)
        verdicts[b] = {"diff": diff, "threshold": thr, "per_seed_diff": {str(k): s["seeds"][str(k)]["elo"] - t["seeds"][str(k)]["elo"] for k in seeds},
                       "status": ("confirmed: sensitivity better" if diff > 0 else "confirmed: activity better") if ok else "not confirmed"}
        # rank change within budget
    for b in budgets:
        group = [c for c in cands.values() if c["budget"] == b]
        pr = sorted([c for c in group if "prelim" in c], key=lambda c: -c["prelim"]["elo"])
        cf = sorted([c for c in group if "pooled" in c and c["complete"]], key=lambda c: -c["pooled"]["elo"])
        for i, c in enumerate(pr):
            c["prelim_rank"] = i + 1
        for i, c in enumerate(cf):
            c["confirm_rank"] = i + 1
    out = {"protocol": freeze.get("protocol"), "seeds": seeds, "verdicts": {str(k): v for k, v in verdicts.items()},
           "identical_nets": dups, "lab_candidates": n_cands, "unique_nets": len(dup), "candidates": sorted(cands.values(), key=lambda c: (c["budget"], c["population"]))}
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    open(a.md, "w").write(markdown(out, seeds))
    print(open(a.md).read())


def f(x, err=None):
    if x is None:
        return ""
    return f"{x:+.0f}" + (f" ± {err:.0f}" if err is not None else "")


def markdown(out, seeds):
    L = ["# E1 confirmation (reserved seeds " + ", ".join(map(str, seeds)) + ")", "",
         "Elo is the candidate vs the original small net (K0), 20k nodes/move, UHO_Lichess_4852_v1, "
         "200 colour-reversed pairs per seed. Preliminary = seed 11, 100 pairs.", "",
         "How the intervals are calculated: each pair (two games, same opening, colours reversed) is one "
         "sample scored 0, 0.25, 0.5, 0.75 or 1 (pentanomial). The two games inside a pair are not treated as "
         "independent; pairs are. ± = 1.96 x the standard error of the mean pair score, converted to Elo. "
         "Pooled = the pentanomial counts of both seeds added together (400 pairs).", "",
         "Primary test: difference of pooled Elo > sqrt(err_a^2 + err_b^2), i.e. 1.96 x combined standard error, "
         "AND the same sign on both seeds. Both candidates met the same openings (same seed), so their results are "
         "positively correlated; treating them as independent overstates the error of the difference, which "
         "makes the test conservative.", "",
         "| Budget | Population | Cand | Size | Prelim | Seed " + " | Seed ".join(map(str, seeds)) +
         " | Pooled | Rank prelim → confirm | Static MAE o/m/e | Best-move agree o/m/e |",
         "|---|---|---|---|---|" + "---|" * len(seeds) + "---|---|---|---|"]
    for c in out["candidates"]:
        ph = c.get("phase", {})
        de = c.get("decision", {})
        L.append("| {:.2f} MB | {} | {} | {:.0f} KB | {} | {} | {} | {} | {} |".format(
            c["budget"] / 1e6, c["population"], c["id"], c["bytes"] / 1e3,
            f(c.get("prelim", {}).get("elo"), c.get("prelim", {}).get("elo_err")),
            " | ".join(f(c["seeds"][str(s)]["elo"], c["seeds"][str(s)]["elo_err"]) if str(s) in c["seeds"] else "…" for s in seeds),
            f(c["pooled"]["elo"], c["pooled"]["elo_err"]) if "pooled" in c and c["complete"] else "…",
            f"{c.get('prelim_rank', '')} → {c.get('confirm_rank', '…')}",
            "/".join(f"{ph.get('mae_' + p, 0):.0f}" for p in PHASES) + " | " +
            "/".join(f"{100 * de.get('agree_' + p, 0):.1f}" for p in PHASES)))
    L += ["", "## Primary comparison per budget (evo-sensitivity minus evo-activity)", "",
          "| Budget | Pooled diff | Threshold | Per-seed diffs | Verdict |", "|---|---|---|---|---|"]
    for b, v in out["verdicts"].items():
        if v["status"] == "pending":
            L.append(f"| {int(b) / 1e6:.2f} MB | | | | pending |")
        else:
            L.append(f"| {int(b) / 1e6:.2f} MB | {v['diff']:+.0f} | {v['threshold']:.0f} | "
                     + ", ".join(f"{d:+.0f}" for d in v["per_seed_diff"].values()) + f" | {v['status']} |")
    if out["identical_nets"]:
        L += ["", "## Identical nets (counted once)", "",
              f"{out['lab_candidates']} lab candidates built {out['unique_nets']} distinct nets "
              "(different genomes can materialise to the same net, e.g. an empty precision tier).", ""]
        for h, ids in out["identical_nets"].items():
            L.append(f"- candidates {', '.join(map(str, ids))}: same net, SHA-256 {h[:16]}…")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
