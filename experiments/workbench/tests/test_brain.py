"""Stage 2 brain tests with a fake model server (no model): requests, journaling, selection, diagnosis repair."""
import json
import sys
import tempfile
import threading
import unittest
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
warnings.simplefilter("ignore", ResourceWarning)

import brain as B  # noqa: E402
from journal import Workbench  # noqa: E402
from solver import Solver  # noqa: E402


class FakeClient:
    """Answers by role (read from the system prompt) with scripted JSON; records every request."""

    def __init__(self, replies):
        self.replies, self.calls, self.lock = replies, [], threading.Lock()

    def chat(self, messages, schema, max_tokens, temperature=0.0, seed=1, metadata=None):
        role = messages[0]["content"].split("Your role now: ")[1].rstrip(".")
        with self.lock:
            self.calls.append({"role": role, "max_tokens": max_tokens, "temperature": temperature, "seed": seed,
                               "meta": metadata, "user": messages[1]["content"]})
            r = self.replies[role]
            out = r(len([c for c in self.calls if c["role"] == role]) - 1, seed) if callable(r) else r
        return (out if isinstance(out, str) else json.dumps(out)), {"prompt_tokens": 100, "completion_tokens": 50,
                                                                    "finish_reason": "stop", "ms": 5}


A = {"criteria": "out.txt says yes", "checks": [{"kind": "assert", "spec": "artifact:out.txt contains yes"}],
     "level": "verified"}
REVIEW_OK = {"problems": [], "verdict": "fine", "passed": True}


def attempt_by_seed(i, seed):
    good = seed % 1000 == 1 and seed // 1000 == 3          # only candidate #2 (seed 3001) is right
    return {"summary": "wrote it", "claim": "solved", "answer": "",
            "files": [{"path": "out.txt", "content": "yes" if good else "no"}], "findings": []}


class TestBrain(unittest.TestCase):
    def setUp(self):
        self.wb = Workbench(tempfile.mkdtemp())

    def test_best_of_k_picks_the_candidate_the_runtime_check_passes(self):
        fc = FakeClient({"planner": {"decision": "attempt", "reason": "small", "approach": "write it",
                                     "subtasks": []},
                         "worker": attempt_by_seed, "independent reviewer": REVIEW_OK})
        br = B.BonsaiBrain(self.wb, fc, samples=4)
        run = Solver(self.wb, br, agents=1).solve("say yes", acceptance=A, timeout_s=30)
        r = self.wb.run(run)
        self.assertEqual(r["state"], "done")
        root = self.wb.task(r["root_task_id"])
        self.assertEqual(root["level"], "verified")
        self.assertEqual(self.wb.read_artifact(run, "out.txt"), b"yes")
        (_, sel), = br.selection
        self.assertEqual((sel["picked"], sel["full_pass"], sel["k"]), (2, 1, 4))
        workers = [c for c in fc.calls if c["role"] == "worker"]
        self.assertEqual(sorted(c["meta"]["conversation"][-2:] for c in workers), ["#0", "#1", "#2", "#3"])
        self.assertTrue(all(c["temperature"] == 0.7 for c in workers))
        self.assertTrue(all(c["meta"]["activity_id"] == root["task_id"] for c in fc.calls))
        self.assertEqual(len(self.wb.events(run, types=("model_call",))), len(fc.calls))
        self.assertEqual(r["tokens"], 150 * len(fc.calls))
        rev = [c for c in fc.calls if c["role"] == "independent reviewer"][0]
        self.assertTrue(rev["meta"]["conversation"].endswith("#review"))

    def test_split_and_checks_from_the_model(self):
        sub = lambda key, after=(): {"key": key, "title": f"make {key}", "brief": "", "done_when": f"{key}.txt exists",  # noqa: E731
                                      "size": "xs", "after": list(after), "check_file": f"{key}.txt",
                                      "check_contains": "ok", "test_command": ""}

        def planner(i, seed):
            if i == 0:
                return {"decision": "decompose", "reason": "two parts", "approach": "",
                        "subtasks": [sub("a"), sub("b", ["a"]), sub("c", ["zzz"])]}
            return {"decision": "attempt", "reason": "", "approach": "just do it", "subtasks": []}

        def worker(i, seed):
            return {"summary": "done", "claim": "solved", "answer": "",
                    "files": [{"path": f, "content": "ok yes"} for f in ("a.txt", "b.txt", "c.txt", "out.txt")],
                    "findings": ["it works"]}
        fc = FakeClient({"planner": planner, "worker": worker, "independent reviewer": REVIEW_OK})
        run = Solver(self.wb, B.BonsaiBrain(self.wb, fc), agents=2).solve("parts", acceptance=A, timeout_s=30)
        self.assertEqual(self.wb.run(run)["state"], "done")
        kids = {t["title"]: t for t in self.wb.tasks(run) if t["depth"] == 1}
        self.assertEqual(kids["make a"]["acceptance"]["level"], "verified")
        self.assertEqual(kids["make b"]["deps"], [kids["make a"]["task_id"]])
        self.assertEqual(kids["make c"]["deps"], [])                    # unknown key dropped, not invented
        self.assertEqual(self.wb.attempts(self.wb.run(run)["root_task_id"])[0]["kind"], "integrate")

    def test_diagnosis_is_repaired_into_something_honest(self):
        run, root = self.wb.create_run("g", acceptance=A)
        self.wb.start(run, root)
        self.wb.begin_attempt(run, root, "write it")
        ctx = self.wb.context_for(root)
        br = B.BonsaiBrain(self.wb, None)
        same = {"kind": "wrong_approach", "explanation": "x", "boundary": "none", "child_title": "", "question": "",
                "new_approach": "Write it!", "subtasks": []}
        self.assertEqual(br._valid_diagnosis(ctx, same)["kind"], "boundary")      # not new: a capability limit
        new = dict(same, new_approach="test first, then write")
        self.assertEqual(br._valid_diagnosis(ctx, new)["approach"], "test first, then write")
        split1 = dict(same, kind="too_large", subtasks=[{"key": "a", "title": "a", "brief": "", "done_when": "",
                                                          "size": "s", "after": [], "check_file": "",
                                                          "check_contains": "", "test_command": ""}])
        self.assertEqual(br._valid_diagnosis(ctx, split1)["kind"], "boundary")    # 1 subtask is no split, no approach
        fv = dict(same, kind="failed_verification", child_title="nope", new_approach="")
        self.assertEqual(br._valid_diagnosis(ctx, fv)["kind"], "boundary")
        q = dict(same, kind="missing_information", question="Which format?")
        self.assertEqual(br._valid_diagnosis(ctx, q)["question"], "Which format?")
        bd = dict(same, kind="boundary", boundary="weird")
        self.assertEqual(br._valid_diagnosis(ctx, bd)["boundary"], "capability")

    def test_budget_caps_requests(self):
        run, root = self.wb.create_run("g", acceptance=A, limits={"max_task_tokens": 1000})
        self.wb.start(run, root)
        fc = FakeClient({"planner": {"decision": "attempt", "reason": "", "approach": "x", "subtasks": []}})
        br = B.BonsaiBrain(self.wb, fc, max_out=4000)
        br.plan(self.wb.context_for(root))
        self.assertEqual(fc.calls[0]["max_tokens"], 1000)
        for _ in range(10):
            try:
                br.plan(self.wb.context_for(root))
            except B.LimitReached:
                break
        else:
            self.fail("budget never stopped the brain")
        self.assertLessEqual(self.wb.task(root)["tokens"], 1000 + 150)

    def test_garbage_reply_is_an_unsolved_attempt_not_a_crash(self):
        fc = FakeClient({"planner": "not json at all", "worker": '{"summary": "cut o',
                         "diagnoser": "nope", "independent reviewer": REVIEW_OK})
        s = Solver(self.wb, B.BonsaiBrain(self.wb, fc), agents=1)
        run = s.solve("g", acceptance=A, timeout_s=30)
        self.assertEqual(s.errors, [])
        r = self.wb.run(run)
        self.assertEqual(r["state"], "failed")
        root = self.wb.task(r["root_task_id"])
        self.assertEqual(root["last_diagnosis"], "boundary")
        self.assertTrue(self.wb.verify(run)[0])


if __name__ == "__main__":
    unittest.main()
