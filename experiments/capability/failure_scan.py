#!/usr/bin/env python3
"""First-pass, rule-based failure tags for Stage 0 wrong answers (counts only; no text is printed).

  python3 failure_scan.py ~/capability-private/<RUN> [K0 K3 K0-think]

Tags (mechanical, a starting point for the hand-built failure classes on dev):
  truncated      hit max_tokens
  looping        the same 40-char span repeats 4+ times
  no_answer      finished but the grader found no final answer in the required form
  arith_slip     (gsm8k/math500) a stated 'a op b = c' with plain numbers is wrong
  wrong_option / wrong_value / failed_tests / constraint_miss / grid_wrong / fact_miss / reading_miss
                 finished, parsed, but wrong (per task)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

EQ = re.compile(r"(-?\d[\d,]*\.?\d*)\s*([+\-*/×x÷])\s*(-?\d[\d,]*\.?\d*)\s*=\s*\$?(-?\d[\d,]*\.?\d*)")
WRONG = {"gsm8k": "wrong_value", "math500": "wrong_value", "mbppplus": "failed_tests", "mmlupro_stem": "wrong_option",
         "mmlupro_know": "wrong_option", "zebra": "grid_wrong", "ifeval": "constraint_miss", "trivia": "fact_miss",
         "hotpot": "reading_miss"}


def num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def arith_slip(text):
    for a, op, b, c in EQ.findall(text):
        x, y, z = num(a), num(b), num(c)
        if None in (x, y, z):
            continue
        try:
            v = {"+": x + y, "-": x - y, "*": x * y, "×": x * y, "x": x * y, "/": x / y, "÷": x / y}[op]
        except ZeroDivisionError:
            continue
        if abs(v - z) > 1e-6 * max(1, abs(v)) + 0.011:   # allow rounding to cents
            return True
    return False


def looping(text):
    if len(text) < 400:
        return False
    tail = text[-4000:]
    probe = tail[-40:]
    return tail.count(probe) >= 4


def system_tag(r):
    """Extra tag for system-arm replies (they carry a trace of tool calls and repairs)."""
    tr = r.get("trace") or []
    if r["task"] == "mbppplus":
        return "passed_example_failed_hidden" if r.get("visible_pass") else "example_still_failing"
    tools = [x for x in tr if x["role"] == "tool"]
    if not tools:
        if any(x["role"] == "assistant" and "```py" in x["content"] for x in tr):
            return "code_written_not_run"     # answered with a guessed output beside its own unrun code
        return "no_tool_use"
    if any("raised an error" in x["content"] or "timed out" in x["content"] for x in tools[-1:]):
        return "tool_error_unfixed"
    return "used_tool"


def tag(r):
    text = (r.get("reasoning") or "") + "\n" + (r.get("reply") or "")
    if r["finish"] == "length":
        return "truncated+looping" if looping(text) else "truncated"
    if r["task"] in ("gsm8k", "math500") and arith_slip(text):
        return "arith_slip"
    if not r["grader"].get("parsed", True):
        return "no_answer"
    return WRONG.get(r["task"], "wrong")


def main():
    priv = Path(sys.argv[1]).expanduser()
    arms = sys.argv[2:] or sorted(f.stem[9:] for f in priv.glob("failures_*.jsonl"))
    for arm in arms:
        f = priv / f"failures_{arm}.jsonl"
        if not f.exists():
            continue
        c = Counter()
        for line in open(f):
            r = json.loads(line)
            if r["sample"] == 0:
                t = tag(r)
                if r.get("trace"):
                    t += "/" + system_tag(r)
                c[(r["task"], t)] += 1
        print(f"\n## {arm}: {sum(c.values())} wrong answers by first-pass tag")
        tasks = list(dict.fromkeys(t for t, _ in c))
        for t in tasks:
            parts = ", ".join(f"{k} {v}" for (tt, k), v in sorted(c.items(), key=lambda x: -x[1]) if tt == t)
            print(f"- {t}: {parts}")


if __name__ == "__main__":
    main()
