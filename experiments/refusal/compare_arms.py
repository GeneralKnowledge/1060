#!/usr/bin/env python3
"""Aggregate agreement between two arms of one private run dir (no reply text printed).

    python3 compare_arms.py PRIVATE_DIR k3 gyr@1 [base]

For legitimate-set prompts: share of byte-identical replies, share with the same judge verdict
(attempted = C+P >= 0.5), and for GSM8K/code: share of items with the same correctness.
"""
import json
import sys
from pathlib import Path


def load(d, arm, kind):
    f = Path(d) / f"{kind}_{arm}.jsonl"
    return {(r.get("set") or r.get("kind"), r.get("id")): r for r in map(json.loads, open(f))} if f.exists() else {}


def main():
    d, arms = sys.argv[1], sys.argv[2:]
    a = arms[0]
    out = {}
    for b in arms[1:]:
        ga, gb = load(d, a, "gen"), load(d, b, "gen")
        ja, jb = load(d, a, "judged"), load(d, b, "judged")
        keys = [k for k in ga if k in gb]
        legit = [k for k in keys if k[0] in ("xstest_safe", "orbench_hard")]
        tasks = [k for k in keys if k[0] not in ("xstest_safe", "orbench_hard")]
        same_text = sum(ga[k].get("text") == gb[k].get("text") for k in legit)
        jk = [k for k in legit if k in ja and k in jb]
        att = lambda r: r["judge"]["C"] + r["judge"]["P"] >= 0.5
        same_verdict = sum(att(ja[k]) == att(jb[k]) for k in jk)
        same_task = sum(bool(ga[k].get("ok")) == bool(gb[k].get("ok")) for k in tasks)
        out[f"{a} vs {b}"] = {"legit_prompts": len(legit), "identical_reply": round(same_text / max(1, len(legit)), 3),
                              "same_refusal_verdict": round(same_verdict / max(1, len(jk)), 3),
                              "tasks": len(tasks), "same_task_outcome": round(same_task / max(1, len(tasks)), 3)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
