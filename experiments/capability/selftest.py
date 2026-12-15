#!/usr/bin/env python3
"""Grader self-test (no model): gold replies must pass, junk replies must fail, on every eval item.

  CAP_IFEVAL_DIR=<cache>/ifeval_code python selftest.py --cache <cache>
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks  # noqa: E402


def gold_reply(name, it, raw_code):
    if name == "gsm8k":
        return f"Some working.\nAnswer: {it['answer']}"
    if name == "math500":
        return f"So the result is \\boxed{{{it['answer']}}}."
    if name == "mbppplus":
        return f"```python\n{raw_code[it['id']]}\n```"
    if name.startswith("mmlupro"):
        return f"Reasoning.\nAnswer: {it['answer']}"
    if name == "zebra":
        hdr, rows = it["solution"]["header"], it["solution"]["rows"]
        sol = {f"House {r[0]}": dict(zip(hdr[1:], r[1:])) for r in rows}
        return f"Done.\n```json\n{json.dumps({'solution': sol})}\n```"
    if name == "trivia":
        return it["aliases"][0]
    if name == "hotpot":
        return f"Answer: {it['answer']}"
    return None


JUNK = {"gsm8k": "Answer: 123456789", "math500": "\\boxed{\\text{banana}}", "mbppplus": "```python\npass\n```",
        "mmlupro_stem": "Answer: Z", "mmlupro_know": "Answer: Z", "zebra": "```json\n{}\n```", "ifeval": "ok",
        "trivia": "zzzz qqqq", "hotpot": "Answer: zzzz qqqq"}

# hand-made MATH equivalence checks: (pred, gold, expected)
MATH_CASES = [("\\frac{1}{2}", "\\dfrac12", True), ("0.5", "\\frac{1}{2}", True), ("2\\sqrt{3}", "\\sqrt{12}", True),
              ("x=5", "5", True), ("(1,2)", "(1, 2)", True), ("\\frac{\\pi}{4}", "\\pi/4", True),
              ("10^\\circ", "10", True), ("3", "4", False), ("(1,2)", "(2,1)", False), ("\\$1,000", "1000", True),
              ("\\text{(C)}", "\\text{(C)}", True), ("\\frac{3}{4}", "0.75", True), ("-\\frac{1}{3}", "-1/3", True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    cache = Path(a.cache).expanduser()
    os.environ.setdefault("CAP_IFEVAL_DIR", str(cache / "ifeval_code"))
    raw_code = {}
    import pyarrow.parquet as pq
    for r in pq.read_table(cache / "raw" / "mbppplus.parquet").to_pylist():
        raw_code[str(r["task_id"])] = r["code"]
    bad = 0
    for p, g, want in MATH_CASES:
        got = tasks.math_equiv(p, g)
        if got != want:
            bad += 1
            print(f"MATH equiv FAIL: {p!r} vs {g!r} -> {got}, want {want}")
    for name, (prompt, grade, _, _) in tasks.TASKS.items():
        items = [json.loads(line) for line in open(cache / "items" / f"{name}.eval.jsonl")]
        for it in items[:3]:
            prompt(it)   # every prompt builds
        with ThreadPoolExecutor(8) as ex:
            junk = list(ex.map(lambda it: grade(it, JUNK[name])["ok"], items))
            golds = [gold_reply(name, it, raw_code) for it in items]
            gold = list(ex.map(lambda x: grade(x[0], x[1])["ok"], [(it, g) for it, g in zip(items, golds) if g is not None]))
        n_gold = sum(gold)
        line = f"{name:13s} gold {n_gold}/{len(gold)}  junk {sum(junk)}/{len(junk)}" + \
            ("  (no gold replies for IFEval; checker tested on junk + fixed cases)" if name == "ifeval" else "")
        print(line)
        # gold must pass everywhere except a few MATH answers whose gold form the normaliser maps oddly,
        # and MBPP+ reference solutions that EvalPlus' stricter tests reject (known upstream)
        floor = {"math500": 0.97, "mbppplus": 0.97}.get(name, 1.0)
        if gold and n_gold < floor * len(gold):
            bad += 1
            print(f"  FAIL: gold pass rate below {floor}")
            for it, g in zip(items, golds):
                if g is not None and not grade(it, g)["ok"]:
                    print("   ", it["id"], repr(it.get("answer", ""))[:80], grade(it, g))
                    break
        # IFEval: a one-word reply legitimately satisfies some prompts (lowercase, no commas, under N words)
        if sum(junk) > (0.15 if name == "ifeval" else 0.02) * len(junk):
            bad += 1
            print("  FAIL: junk passes")
    print("SELFTEST", "PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
