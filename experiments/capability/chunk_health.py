#!/usr/bin/env python3
"""Health of one slice of the pre-registered run, WITHOUT accuracy (PREREG_v1.md: no looking at results until the
end, so nothing can be tuned on them). Catches errors fast: request errors, empty replies, cap hits, crashes,
budget stops, checker/sandbox trouble, and how far the whole run has got.

  python chunk_health.py --items DIR --private PRIV --tier heldout --chunk i/n --arms K0.first K0 ...
"""
import argparse
import json
from pathlib import Path

import eval_capability as E
import tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--private", required=True)
    ap.add_argument("--tier", default="heldout")
    ap.add_argument("--chunk", required=True)
    ap.add_argument("--per-task", type=int, default=0)
    ap.add_argument("--arms", nargs="+", required=True)
    a = ap.parse_args()
    frozen = json.loads((E.HERE / "frozen_v1.json").read_text())
    names = list(tasks.TASKS)
    every = {(n, it["id"]) for n in names for it in E.load(a.items, n, a.tier, frozen)[:a.per_task or None]}
    mine = {(n, it["id"]) for n in names
            for it in E.chunk_of(E.load(a.items, n, a.tier, frozen), a.chunk)[:a.per_task or None]}
    priv = Path(a.private).expanduser()
    print(f"slice {a.chunk}: {len(mine)} questions; whole run {len(every)}")
    print("| arm | answered (slice) | request errors | empty | cap hits | tool errors | repairs | "
          "budget stops | none passed | verified | done (whole run) | tokens (slice) | gen s (slice) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    problems = []
    for arm in a.arms:
        f = priv / f"gen_{arm}.jsonl"
        recs = {}
        if f.exists():
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("sample", 0) == 0:
                    recs[(r["task"], r["id"])] = r          # newest wins (continuations)
        s = [r for k, r in recs.items() if k in mine]
        pol = [r["policy"] for r in s if r.get("policy")]
        te = sum(E.tool_stats(r)["tool_errors"] for r in s)
        row = {"answered": len(s), "errors": sum(bool(r.get("error")) for r in s),
               "empty": sum(not (r.get("text") or "").strip() and not r.get("error") for r in s),
               # model behaviour, not a fault: cut at the cap (often mid-thinking) or stopped without an answer
               "empty_ok": sum(not (r.get("text") or "").strip() and not r.get("error")
                               and r.get("finish") in ("length", "stop") for r in s),
               "caps": sum(r.get("finish") == "length" for r in s),
               "budget": sum(bool(p.get("budget_stop")) for p in pol), "none": sum(bool(p.get("none_passed")) for p in pol),
               "verified": sum(bool(p.get("verified")) for p in pol)}
        print(f"| {arm} | {row['answered']}/{len(mine)} | {row['errors']} | {row['empty']} ({row['empty_ok']} cut/stopped) | {row['caps']} | {te} | "
              f"{sum(r.get('repairs') or 0 for r in s)} | {row['budget'] if pol else '-'} | "
              f"{row['none'] if pol else '-'} | {row['verified'] if pol else '-'} | "
              f"{sum(1 for k in recs if k in every)}/{len(every)} | {sum(r.get('completion_tokens') or 0 for r in s):,} | "
              f"{sum(r.get('wall') or 0 for r in s):.0f} |")
        if row["answered"] < len(mine):
            problems.append(f"{arm}: {len(mine) - row['answered']} questions of this slice not answered")
        if row["errors"]:
            problems.append(f"{arm}: {row['errors']} request errors, e.g. "
                            + next(r["error"] for r in s if r.get("error"))[:160])
        if row["empty"] > row["empty_ok"]:
            problems.append(f"{arm}: {row['empty'] - row['empty_ok']} empty replies with finish "
                            + ", ".join(sorted({str(r.get('finish')) for r in s if not (r.get('text') or '').strip()
                                                and r.get('finish') not in ('length', 'stop')})))
    print("\nPROBLEMS: " + ("; ".join(problems) if problems else "none"))


if __name__ == "__main__":
    main()
