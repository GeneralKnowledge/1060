"""Check the gold file against the corpus before any run: every non-derived gold number must appear in one of its
source documents (within tolerance), and every source must be in the corpus list. Exit 1 on any problem.

    python3 experiments/workbench/stress/check_gold.py
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def numbers_in(text):
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]


def close(a, b, tol):
    return abs(a - b) <= max(tol * abs(b), 1e-9)


def main():
    gold = json.loads((HERE / "gold.json").read_text())
    corpus = [ln.strip() for ln in (HERE / "corpus.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    problems = []
    for q in gold["questions"]:
        tol = q.get("rel_tol", gold["rel_tol"])
        docs = []
        for s in q["sources"]:
            hit = [c for c in corpus if c.endswith(s)]
            if not hit:
                problems.append(f"{q['id']}: source {s} not in corpus.txt")
                continue
            docs.append((REPO / hit[0]).read_text("utf-8", "replace"))
        if q.get("calc"):
            continue
        nums = [n for d in docs for n in numbers_in(d)]
        for g in q["numbers"]:
            if not any(close(n, g, tol) for n in nums):
                problems.append(f"{q['id']}: {g} not found in its sources")
    print(f"{len(gold['questions'])} questions, {len(corpus)} documents, {len(problems)} problem(s)")
    for p in problems:
        print("  " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
