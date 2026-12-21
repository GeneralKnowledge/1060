"""question.py: one benchmark question through the Workbench (k answers, sandboxed checker, select or none passed).
Synthetic ZebraLogic/MBPP-shaped items, no model. Checker tests need the coding-agent sandbox (bubblewrap, not root);
they are skipped where it is unavailable, never run without it."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "capability"))

import checks  # noqa: E402
import question as Q  # noqa: E402
from journal import Workbench  # noqa: E402

PUZZLE = """There are 3 houses, numbered 1 to 3 from left to right, as seen from across the street. Each house is \
occupied by a different person. Each house has a unique attribute for each of the following characteristics:
 - Each person has a unique name: `Alice`, `Bob`, `Carol`
 - Each person has a favorite color: `red`, `green`, `blue`

## Clues:
1. Alice is in the first house.
2. The person who loves red is directly left of Bob.
3. Carol is the person who loves blue.
4. Bob is not in the third house.
"""
HEADER = ["House", "Name", "Color"]
GOLD = {"House 1": {"Name": "Alice", "Color": "red"}, "House 2": {"Name": "Bob", "Color": "green"},
        "House 3": {"Name": "Carol", "Color": "blue"}}
ZITEM = {"id": "z1", "puzzle": PUZZLE, "solution": {"header": HEADER, "rows": []}}
CITEM = {"id": "c1", "test_list": ["assert f([1, 2, 3]) == 3"], "test_imports": []}
GOOD = "```python\ndef f(xs):\n    return len(xs)\n```"
BAD = "```python\ndef f(xs):\n    return 0\n```"


def grid_text(g):
    return "```json\n" + json.dumps({"solution": g}) + "\n```"


def wrong_grid():
    g = json.loads(json.dumps(GOLD))
    g["House 1"]["Color"], g["House 2"]["Color"] = g["House 2"]["Color"], g["House 1"]["Color"]
    return g


SANDBOX_OK, SANDBOX_WHY = checks.sandbox_ready()


class TestQuestion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.wb = Workbench(Path(self.tmp.name) / "wb")

    def tearDown(self):
        self.tmp.cleanup()

    @unittest.skipUnless(SANDBOX_OK, f"sandbox unavailable: {SANDBOX_WHY}")
    def test_zebra_checker_picks_the_one_correct_candidate(self):
        texts = [grid_text(wrong_grid())] * 5 + [grid_text(GOLD)] + [grid_text(wrong_grid())] * 2
        r = Q.solve(self.wb, "t/zebra/z1", {"mode": "sample_check", "k": 8, "temperature": 0.7, "checker": "zebra"},
                    ZITEM, lambda i, s, t: {"text": texts[i], "finish": "stop", "completion_tokens": 10},
                    lambda t: t, 100000, 600)
        self.assertTrue(r["verified"])
        self.assertEqual(r["picked"], 5)          # majority (the wrong grid, 7 votes) does not override the checker
        self.assertEqual(r["candidates"][5]["check_runner"], "sandbox")
        self.assertEqual(self.wb.run(r["run_id"])["state"], "done")
        self.assertTrue(self.wb.verify(r["run_id"]))
        self.assertTrue(self.wb.replay_matches(r["run_id"]))
        self.assertEqual(len({(c["seed"], c["temperature"]) for c in r["candidates"]}), 8)

    @unittest.skipUnless(SANDBOX_OK, f"sandbox unavailable: {SANDBOX_WHY}")
    def test_code_until_pass_stops_early_and_none_passed_is_reported(self):
        outs = [BAD, GOOD]
        r = Q.solve(self.wb, "t/code/c1", {"mode": "until_pass", "k": 8, "checker": "code_visible"}, CITEM,
                    lambda i, s, t: {"text": outs[min(i, 1)], "finish": "stop"}, lambda t: t, 100000, 600)
        self.assertEqual((r["verified"], r["picked"], len(r["candidates"])), (True, 1, 2))
        self.assertEqual(r["candidates"][0]["temperature"], 0.0)   # first answer greedy, then sampled
        r = Q.solve(self.wb, "t/code/c2", {"mode": "until_pass", "k": 3, "checker": "code_visible"}, CITEM,
                    lambda i, s, t: {"text": BAD, "finish": "stop"}, lambda t: t, 100000, 600)
        self.assertEqual((r["verified"], r["none_passed"], len(r["candidates"])), (False, True, 3))
        self.assertEqual(r["text"], BAD)          # fallback answer kept for end-to-end scoring, marked unverified
        self.assertEqual(self.wb.run(r["run_id"])["state"], "failed")

    @unittest.skipUnless(SANDBOX_OK, f"sandbox unavailable: {SANDBOX_WHY}")
    def test_hard_token_budget_stops_sampling(self):
        r = Q.solve(self.wb, "t/code/budget", {"mode": "until_pass", "k": 8, "checker": "code_visible"}, CITEM,
                    lambda i, s, t: {"text": BAD, "finish": "stop", "completion_tokens": 400, "prompt_tokens": 100},
                    lambda t: t, 1200, 600)
        self.assertEqual(len(r["candidates"]), 3)
        self.assertIn("max_tokens", r["budget_stop"])

    def test_crash_recovery_reuses_finished_and_redoes_interrupted(self):
        calls = []

        def gen(i, s, t):
            calls.append(i)
            return {"text": "7", "finish": "stop"}
        r1 = Q.solve(self.wb, "t/maj", {"mode": "majority", "k": 3}, CITEM, gen, lambda t: t, 1000, 60)
        r2 = Q.solve(self.wb, "t/maj", {"mode": "majority", "k": 3}, CITEM, gen, lambda t: t, 1000, 60)
        self.assertTrue(r2["resumed"])
        self.assertEqual((len(calls), r2["run_id"]), (3, r1["run_id"]))
        # a run left open by a killed process: cancelled, then redone in a new run
        run, root = self.wb.create_run("t/open", acceptance=Q._acceptance({"mode": "single"}))
        r3 = Q.solve(self.wb, "t/open", {"mode": "single"}, CITEM, gen, lambda t: t, 1000, 60)
        self.assertEqual(self.wb.run(run)["state"], "cancelled")
        self.assertNotEqual(r3["run_id"], run)
        self.assertFalse(r3["verified"])          # no checker: never 'verified'

    def test_no_sandbox_means_no_pass(self):
        saved = dict(checks._sandbox_state)
        checks._sandbox_state.clear()
        checks._sandbox_state.update(ok=False, why="test: forced off")
        try:
            rec = Q.check_candidate("code_visible", CITEM, GOOD)
        finally:
            checks._sandbox_state.clear()
            checks._sandbox_state.update(saved)
        self.assertFalse(rec["passed"])
        self.assertIn("not run", rec["detail"])


if __name__ == "__main__":
    unittest.main()
