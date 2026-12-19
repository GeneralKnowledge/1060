"""Stage 2 check: a real model drives the Workbench on a few goals with a definition of done, one sample vs best-of-k.

  python3 run_bonsai.py --url http://127.0.0.1:8099 --root DIR [--samples 1 4] [--goals wordfreq inventory plan]
                        [--agents 4] [--no-meta] [--minutes 20]

Each goal starts from seed files a person would give (a spec, tests the result must pass), journaled as the
person's. The root's definition of done runs those tests in the sandbox. After the run, HIDDEN tests the model never
saw run in the sandbox too (score only; they never feed back). Writes DIR/summary.json and DIR/SUMMARY.md.

What this measures: whether the loop works with a real model (plans, splits, checks, recovers), how often best-of-k
selection finds a candidate that passes, and the cost (tokens, wall time). It is a smoke test of 3 goals, not a
benchmark: one run per goal and setting."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import checks  # noqa: E402
from brain import BonsaiBrain, Client  # noqa: E402
from journal import Workbench  # noqa: E402
from solver import Solver  # noqa: E402

WORDFREQ_TEST = '''import unittest
from wordfreq import top_words


class T(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(top_words("the cat and the hat", 2), [("the", 2), ("and", 1)])

    def test_case_and_punctuation(self):
        self.assertEqual(top_words("Hello, hello! HELLO? world.", 5), [("hello", 3), ("world", 1)])


if __name__ == "__main__":
    unittest.main()
'''
WORDFREQ_HIDDEN = '''import unittest
from wordfreq import top_words


class H(unittest.TestCase):
    def test_ties_alphabetical(self):
        self.assertEqual(top_words("b a c b a c d", 3), [("a", 2), ("b", 2), ("c", 2)])

    def test_apostrophes(self):
        self.assertEqual(top_words("don't stop, don't", 1), [("don't", 2)])

    def test_empty(self):
        self.assertEqual(top_words("", 3), [])

    def test_n_larger(self):
        self.assertEqual(len(top_words("x y", 10)), 2)


if __name__ == "__main__":
    unittest.main()
'''
INVENTORY_SPEC = """# inventory.py

1. `parse_orders(text)`: each non-empty line is `ITEM QTY` (QTY an integer, may be negative for returns).
   Returns a list of (item, qty). Blank lines and lines starting with '#' are ignored. A malformed line raises
   ValueError naming the line number (1-based).
2. `class Inventory`: `add(item, qty)`, `remove(item, qty)` (raises ValueError if it would go below zero),
   `count(item)` (0 if unknown), `apply(orders)` applies parsed orders (positive = remove, negative = add back).
3. `report(inv)`: one line per item with stock > 0, sorted by item name, formatted `item: qty`, joined by newlines.
"""
INVENTORY_TEST = '''import unittest
from inventory import Inventory, parse_orders, report


class T(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_orders("apple 2\\n\\n# note\\npear -1\\n"), [("apple", 2), ("pear", -1)])

    def test_flow(self):
        inv = Inventory()
        inv.add("apple", 5)
        inv.add("pear", 1)
        inv.apply(parse_orders("apple 2\\npear -1"))
        self.assertEqual(report(inv), "apple: 3\\npear: 2")


if __name__ == "__main__":
    unittest.main()
'''
INVENTORY_HIDDEN = '''import unittest
from inventory import Inventory, parse_orders, report


class H(unittest.TestCase):
    def test_bad_line(self):
        with self.assertRaises(ValueError) as e:
            parse_orders("apple 2\\napple two")
        self.assertIn("2", str(e.exception))

    def test_no_negative_stock(self):
        inv = Inventory()
        inv.add("a", 1)
        with self.assertRaises(ValueError):
            inv.remove("a", 2)
        self.assertEqual(inv.count("a"), 1)

    def test_report_skips_empty(self):
        inv = Inventory()
        inv.add("b", 1)
        inv.add("a", 1)
        inv.remove("b", 1)
        self.assertEqual(report(inv), "a: 1")

    def test_unknown_zero(self):
        self.assertEqual(Inventory().count("zzz"), 0)


if __name__ == "__main__":
    unittest.main()
'''
FACTS = """# Measured facts (laptop, GTX 1060 6 GB, Bonsai-9B on our engine)
- Decode: 61 tok/s one conversation; 170 tok/s total with 8 agents.
- Prompt processing (prefill): 256 tokens in 0.86 s; a 30K-token prompt takes about 150 s.
- Prefill attention re-reads the K/V cache for every pass; at 30K tokens attention is about half of prefill time.
- VRAM: weights 2.8 GB; K/V 32 KiB per token per agent (fp16).
- Shared-prefix agents can share one copy of a common prompt's K/V.
"""

GOALS = {
    "wordfreq": {
        "goal": "Write wordfreq.py: top_words(text, n) returns the n most frequent words as (word, count) pairs, "
                "lowercased, words are letters and apostrophes, sorted by count (high first) then alphabetically.",
        "acceptance": {"criteria": "tests/test_wordfreq.py passes",
                       "checks": [{"kind": "test", "spec": "-m unittest discover -s tests -q"}], "level": "verified"},
        "seed": {"tests/test_wordfreq.py": WORDFREQ_TEST}, "hidden": {"test_hidden_wordfreq.py": WORDFREQ_HIDDEN}},
    "inventory": {
        "goal": "Implement inventory.py exactly as described in SPEC.md (order parsing, an Inventory class, and a "
                "stock report).",
        "acceptance": {"criteria": "tests/test_inventory.py passes and SPEC.md is followed",
                       "checks": [{"kind": "test", "spec": "-m unittest discover -s tests -q"}], "level": "verified"},
        "seed": {"SPEC.md": INVENTORY_SPEC, "tests/test_inventory.py": INVENTORY_TEST},
        "hidden": {"test_hidden_inventory.py": INVENTORY_HIDDEN}},
    "plan": {
        "goal": "Using only the facts in notes/facts.md, write plan.md: the three most promising ways to cut the "
                "time to first token for 30K-token prompts on this laptop, ranked, each with the fact it rests on "
                "and how we would measure it.",
        "acceptance": {"criteria": "plan.md ranks three ideas, each tied to a fact from notes/facts.md and a "
                                   "measurement, and invents no numbers",
                       "checks": [{"kind": "assert", "spec": "artifact:plan.md exists"}], "level": "reviewed"},
        "seed": {"notes/facts.md": FACTS}, "hidden": {}},
}


def hidden_score(wb, run_id, files):
    """Run the hidden tests on a copy of the final workspace in the sandbox. Score only, never shown to the model."""
    if not files:
        return None
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        ws = Path(d) / "ws"
        shutil.copytree(wb.workspace(run_id), ws)
        for p, body in files.items():
            (ws / p).write_text(body)
        ok, why = checks.sandbox_ready()
        if not ok:
            return {"ran": False, "why": why}
        code, out = checks.sandbox.run(str(ws), ["-m", "unittest", *[Path(p).stem for p in files], "-q"], timeout=60)
    return {"ran": True, "passed": code == 0, "tail": out[-400:]}


def one(wb, client, name, samples, agents, minutes, max_tokens, log):
    g = GOALS[name]
    brain = BonsaiBrain(wb, client, samples=samples, log=log)
    s = Solver(wb, brain, agents=agents, log=log, stall_s=900)
    t0 = time.time()
    run = s.solve(g["goal"], acceptance=g["acceptance"], seed_files=g["seed"], timeout_s=minutes * 60,
                  limits={"max_tokens": max_tokens, "max_runtime_s": minutes * 60 + 60})
    r = wb.run(run)
    ts = wb.tasks(run)
    atts = [a for t in ts for a in wb.attempts(t["task_id"])]
    diags = {}
    for a in atts:
        if a["diagnosis"]:
            diags[a["diagnosis"]] = diags.get(a["diagnosis"], 0) + 1
    sel = brain.selection
    return {"goal": name, "samples": samples, "run_id": run, "state": r["state"], "outcome": r["outcome_summary"],
            "wall_s": round(time.time() - t0, 1), "tokens": r["tokens"],
            "model_calls": len(wb.events(run, types=("model_call",), limit=100000)),
            "tasks": len(ts), "max_depth": max(t["depth"] for t in ts), "attempts": len(atts),
            "aborted": sum(a["aborted"] for a in atts), "diagnoses": diags,
            "levels": {lv: sum(1 for t in ts if t["level"] == lv) for lv in ("verified", "reviewed")},
            "failed_tasks": sum(1 for t in ts if t["state"] == "failed"),
            "selection": {"attempts": len(sel), "with_full_pass": sum(1 for _, x in sel if x["full_pass"]),
                          "picked_not_first": sum(1 for _, x in sel if x["picked"] != 0),
                          "first_full_pass": sum(1 for _, x in sel if x["n_objective"] and
                                                 x["scores"][0] == x["n_objective"])},
            "hidden": hidden_score(wb, run, g["hidden"]), "chain_ok": wb.verify(run)[0],
            "replay_ok": wb.replay_matches(run), "crashes": [repr(e)[:200] for _, e in s.errors]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--root", required=True)
    ap.add_argument("--goals", nargs="+", default=list(GOALS))
    ap.add_argument("--samples", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--agents", type=int, default=3, help="tasks worked on at once")
    ap.add_argument("--minutes", type=float, default=20, help="per run")
    ap.add_argument("--max-tokens", type=int, default=200_000, help="per run")
    ap.add_argument("--no-meta", action="store_true", help="server is not serve.py (no activity fields)")
    ap.add_argument("--model", default="bonsai")
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    wb = Workbench(root)
    client = Client(a.url, meta=not a.no_meta, model=a.model)
    logf = open(root / "log.txt", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()
    print("sandbox:", checks.sandbox_ready(), flush=True)
    rows = []
    for name in a.goals:
        for k in a.samples:
            log(f"== {name} samples={k}")
            row = one(wb, client, name, k, a.agents, a.minutes, a.max_tokens, log)
            log(json.dumps(row))
            rows.append(row)
            (root / "summary.json").write_text(json.dumps(rows, indent=1))
    md = ["| goal | k | state | hidden tests | tasks | depth | attempts | verified/reviewed | diagnoses | "
          "best-of-k: full pass / first passed / picked other | tokens | wall s |", "|" + "---|" * 12]
    for r in rows:
        h = r["hidden"]
        hs = "-" if h is None else ("not run" if not h["ran"] else ("PASS" if h["passed"] else "fail"))
        s = r["selection"]
        md.append(f"| {r['goal']} | {r['samples']} | {r['state']} | {hs} | {r['tasks']} | {r['max_depth']} | "
                  f"{r['attempts']} ({r['aborted']} aborted) | {r['levels']['verified']}/{r['levels']['reviewed']} | "
                  f"{r['diagnoses'] or '-'} | {s['with_full_pass']}/{s['first_full_pass']}/{s['picked_not_first']} "
                  f"of {s['attempts']} | {r['tokens']} | {r['wall_s']} |")
    md.append("")
    md.append(f"chain+replay ok: {all(r['chain_ok'] and r['replay_ok'] for r in rows)}; worker crashes: "
              f"{sum(len(r['crashes']) for r in rows)}. One run per goal and setting: a smoke test, not a benchmark.")
    (root / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
