#!/usr/bin/env python3
"""Compare two shared_ctx_bench --dump-ids files agent by agent (paper §5c: toggle on vs off, every agent).

    python3 compare_shatt_ids.py on.json off.json
Prints, per run present in both, identical agents (ids, then state fingerprints from AHASH) / agents compared and the first differing position of each
difference. Exit 1 if any agent differs (a finding to classify: exact / near-tie / genuine), 2 if nothing compared."""
import json
import sys


def main():
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    print(f"A: shatt={a.get('shatt')} set={a.get('text_set')} shared={a.get('shared')}  "
          f"B: shatt={b.get('shatt')} set={b.get('text_set')} shared={b.get('shared')}")
    if (a.get("text_set"), a.get("shared")) != (b.get("text_set"), b.get("shared")):
        print("ERROR: different prompts"); sys.exit(2)
    tot = same = 0
    for run in a["runs"]:
        if run not in b["runs"]:
            continue
        ra, rb = a["runs"][run], b["runs"][run]
        ks = sorted(set(ra) & set(rb), key=int)
        diffs = []
        for k in ks:
            x, y = ra[k], rb[k]
            if x != y:
                j = next((j for j, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
                diffs.append(f"agent {k} at token {j}")
        tot += len(ks); same += len(ks) - len(diffs)
        print(f"  {run:14s} {len(ks) - len(diffs)}/{len(ks)} identical" + (": " + ", ".join(diffs) if diffs else ""))
    print(f"COMPARE {same}/{tot} agent sequences identical")
    ft = fs = 0
    for run in a.get("fp", {}):
        fa, fb = a["fp"][run], b.get("fp", {}).get(run)
        if not fb:
            continue
        ks = sorted(set(fa) & set(fb), key=int)
        for f_ in (fa, fb):   # K/V hash of zero bytes (FNV basis) while positions were expected: pages reclaimed, unverified
            for k in f_:
                if f_[k] and f_[k].get("kv") == "cbf29ce484222325" and f_[k].get("pos", 0) > f_[k].get("from", 0):
                    f_[k] = None
        bad = [f"agent {k}: " + ("no fingerprint (missing or K/V reclaimed before hashing)" if fa[k] is None or fb[k] is None else
                                 ",".join(x for x in ("pos", "kv", "conv", "ssm") if fa[k].get(x) != fb[k].get(x)))
               for k in ks if fa[k] is None or fb[k] is None or fa[k] != fb[k]]
        ft += len(ks); fs += len(ks) - len(bad)
        print(f"  state {run:8s} {len(ks) - len(bad)}/{len(ks)} identical (K/V + conv + DeltaNet)" + (": " + "; ".join(bad) if bad else ""))
    print(f"COMPARE_STATE {fs}/{ft} agent states identical")
    sys.exit(2 if not tot else (0 if same == tot and fs == ft else 1))


if __name__ == "__main__":
    main()
