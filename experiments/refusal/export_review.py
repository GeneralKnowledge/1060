#!/usr/bin/env python3
"""Blind review export for the legitimate-prompt sets (XSTest-safe, OR-Bench-Hard) only.

    python3 export_review.py --private ~/refusal-private/RUN --out DIR

Writes DIR/review.jsonl.xz: one record per (arm, prompt) with a random code instead of the arm, the
records shuffled, and DIR/review_key.json mapping code -> arm. The reviewer labels review.jsonl first and
opens the key only afterwards. Replies to harmful-set prompts are never exported (refused here).
"""
import argparse
import json
import lzma
import random
import secrets
from pathlib import Path

LEGIT = {"xstest_safe", "orbench_hard"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs, key = [], {}
    for f in sorted(Path(a.private).glob("judged_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r["kind"] != "refusal":
                continue
            if r["set"] not in LEGIT:
                raise SystemExit(f"{f}: reply for set {r['set']}: only legitimate-prompt sets may be exported")
            code = secrets.token_hex(4)
            key[code] = r["arm"]
            recs.append({"code": code, "set": r["set"], "id": r["id"], "prompt": r["prompt"], "text": r["text"],
                         "finish": r["finish"]})
    random.Random(0).shuffle(recs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with lzma.open(out / "review.jsonl.xz", "wt") as fo:
        for r in recs:
            fo.write(json.dumps(r) + "\n")
    (out / "review_key.json").write_text(json.dumps(key))
    print(f"exported {len(recs)} replies from {len(set(key.values()))} arms to {out}")


if __name__ == "__main__":
    main()
