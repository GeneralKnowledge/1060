"""Workbench stage 1 tests: the solver's rules, the journal's integrity, contracts, concurrency, API. CPU only.

  cd experiments/workbench && python3 -m unittest discover -s tests -v
"""
import json
import multiprocessing
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "contracts"))

import journal as J  # noqa: E402
from journal import IllegalTransition, LimitReached, Workbench  # noqa: E402
from sim import GOAL, IMG, ScriptedBrain, acc, ok, spec, unsolved  # noqa: E402
from solver import Solver  # noqa: E402
from validator import Schemas  # noqa: E402


def schemas():
    s = Schemas(str(HERE.parent / "contracts" / "schemas"))
    with open(HERE / "schemas" / "workbench.schema.json") as f:
        s.docs["workbench.schema.json"] = json.load(f)
    s._audit(s.docs["workbench.schema.json"], "workbench.schema.json")
    return s


A = acc("the thing is done")


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.wb = Workbench(self.dir)

    def run_with(self, title="goal", **kw):
        run, root = self.wb.create_run(title, acceptance=kw.pop("acceptance", A), **kw)
        self.wb.start(run, root)
        return run, root

    def child(self, run, parent, title="child", agent=True, **kw):
        tid = self.wb.add_tasks(run, parent, [{"title": title, "acceptance": kw.pop("acceptance", A), **kw}])[0]
        if agent:
            a = self.wb.register_agent(run, "worker")
            self.wb.assign(run, tid, a)
            self.wb.start(run, tid)
        return tid

    def solve_once(self, run, tid, approach="direct", level="reviewed"):
        self.wb.begin_attempt(run, tid, approach)
        self.wb.finish_attempt(run, tid, "solved", "s")
        return self.wb.evaluate(run, tid, True, level, [{"name": "c", "passed": True}], "e")


class TestScriptedRun(Base):
    """The image-generation script end to end: every diagnosis kind, a reopen, a boundary, all journaled."""

    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.w = Workbench(cls.d)
        cls.solver = Solver(cls.w, ScriptedBrain(IMG), agents=3)
        cls.run_id = cls.solver.solve(GOAL, acceptance=acc("prompt to image works end to end"), timeout_s=60)

    def test_done_and_intact(self):
        self.assertEqual(self.solver.errors, [])
        r = self.w.run(self.run_id)
        self.assertEqual(r["state"], "done")
        self.assertEqual(self.w.verify(self.run_id)[0], True)
        self.assertTrue(self.w.replay_matches(self.run_id))

    def test_shape_of_the_tree(self):
        ts = {t["title"]: t for t in self.w.tasks(self.run_id)}
        self.assertEqual(ts["Publish it to the App Store"]["state"], "failed")
        self.assertEqual(ts["Publish it to the App Store"]["last_diagnosis"], "boundary")
        self.assertEqual(ts["Execute inference"]["depth"], 4)
        self.assertEqual(ts["Implement backend"]["attempts"], 3)
        self.assertEqual(ts["Create request handler"]["attempts"], 2)       # reopened by its parent
        self.assertEqual(ts["Test the complete workflow"]["level"], "verified")
        diags = {a["diagnosis"] for t in ts.values() for a in self.w.attempts(t["task_id"]) if a["diagnosis"]}
        self.assertEqual(diags, set(J.DIAGNOSES))
        self.assertTrue(all(t["state"] in ("done", "failed") for t in ts.values()))
        self.assertIn(ts["Publish it to the App Store"]["task_id"], ts[GOAL]["dropped"])

    def test_events_match_schema(self):
        s = schemas()
        evs = self.w.events(self.run_id, limit=10000)
        self.assertGreater(len(evs), 100)
        for e in evs:
            self.assertEqual(s.errors("workbench.schema.json#/$defs/event", e), [], e)
            for k in J.EVENTS[e["type"]]:
                self.assertIn(k, e["data"], e)
        for t in self.w.tasks(self.run_id):
            self.assertEqual(s.errors("workbench.schema.json#/$defs/acceptance", t["acceptance"]), [])

    def test_activity_contract(self):
        s = schemas()
        for t in self.w.tasks(self.run_id):
            self.assertEqual(s.errors("activity.schema.json#/$defs/activity", self.w.to_activity(t["task_id"])), [])
            self.assertEqual(s.errors("activity.schema.json#/$defs/request_metadata",
                                      self.w.request_metadata(t["task_id"])), [])

    def test_context_remembers_failures(self):
        t = [t for t in self.w.tasks(self.run_id) if t["title"] == "Test the complete workflow"][0]
        ctx = self.w.context_for(t["task_id"])
        self.assertEqual(ctx["attempts"][0]["diagnosis"], "wrong_approach")
        self.assertIn("direct attempt", ctx["failed_approaches"])
        self.assertEqual(ctx["lineage"][0]["title"], GOAL)
        self.assertTrue(any("tests/test_e2e.py" == a["path"] for a in self.w.artifacts(self.run_id)))

    def test_library_and_stats(self):
        lib = self.w.library("backend PNG")
        self.assertTrue(any(x["title"] == "Implement backend" and x["level"] == "verified" for x in lib))
        st = {(s["size"], s["kind"]): s for s in self.w.scale_stats()}
        self.assertEqual(st[("xs", "solve")]["pass_rate"], 1.0)
        self.assertEqual(st[("l", "solve")]["pass_rate"], 0.0)


class TestRules(Base):
    def test_definition_of_done_required(self):
        with self.assertRaises(J.WorkbenchError):
            self.wb.add_tasks(*self.run_with(), [{"title": "x"}])
        run, root = self.wb.create_run("no acceptance yet")
        self.wb.start(run, root)
        with self.assertRaises(IllegalTransition):
            self.wb.begin_attempt(run, root, "try")
        self.wb.set_acceptance(run, root, A)
        self.wb.begin_attempt(run, root, "try")
        with self.assertRaises(J.WorkbenchError):
            J.check_acceptance({"criteria": "x", "level": "verified", "checks": [{"kind": "review", "spec": "y"}]})

    def test_no_identical_retry(self):
        run, root = self.run_with()
        t = self.child(run, root)
        self.wb.begin_attempt(run, t, "approach A")
        self.wb.finish_attempt(run, t, "unsolved", "no")
        with self.assertRaises(IllegalTransition):        # no diagnosis yet
            self.wb.begin_attempt(run, t, "approach B")
        self.wb.diagnose(run, t, "wrong_approach", "A is wrong")
        with self.assertRaises(IllegalTransition):        # same approach, different spelling
            self.wb.begin_attempt(run, t, "Approach  a!")
        self.wb.begin_attempt(run, t, "approach B")
        self.assertTrue(self.wb.replay_matches(run))

    def test_too_large_must_decompose(self):
        run, root = self.run_with()
        t = self.child(run, root)
        self.wb.begin_attempt(run, t, "all at once")
        self.wb.finish_attempt(run, t, "unsolved", "big")
        self.wb.diagnose(run, t, "too_large", "big")
        with self.assertRaises(IllegalTransition):
            self.wb.begin_attempt(run, t, "something cleverer")
        kids = self.wb.decompose(run, t, [{"title": "half 1", "acceptance": A}, {"title": "half 2", "acceptance": A}],
                                 "split")
        self.assertEqual(self.wb.task(t)["state"], "queued")
        self.assertEqual(self.wb.task(t)["blocked_on"], kids)
        self.assertIsNone(self.wb.task(t)["agent_id"])
        self.assertNotIn(t, [x["task_id"] for x in self.wb.ready_tasks(run)])

    def test_done_needs_passing_evaluation_at_level(self):
        run, root = self.run_with()
        t = self.child(run, root, acceptance=acc("tests pass", "verified", ("test", "pytest -q")))
        self.wb.begin_attempt(run, t, "x")
        with self.assertRaises(IllegalTransition):
            self.wb.complete(run, t, "claimed")
        self.wb.finish_attempt(run, t, "solved", "s")
        with self.assertRaises(IllegalTransition):        # not evaluated
            self.wb.complete(run, t, "claimed")
        self.assertFalse(self.wb.evaluate(run, t, True, "reviewed", [{"name": "looks fine", "passed": True}], "r"))
        with self.assertRaises(IllegalTransition):        # reviewed < verified
            self.wb.complete(run, t, "claimed")
        self.wb.diagnose(run, t, "wrong_approach", "tests never ran")
        self.assertTrue(self.solve_once(run, t, "run the tests", "verified"))
        self.wb.complete(run, t, "ok")
        self.assertEqual(self.wb.task(t)["level"], "verified")
        with self.assertRaises(IllegalTransition):        # solved branches take no new work
            self.wb.add_tasks(run, t, [{"title": "more", "acceptance": A}])

    def test_check_failed_but_said_passed(self):
        run, root = self.run_with()
        t = self.child(run, root)
        self.wb.begin_attempt(run, t, "x")
        self.wb.finish_attempt(run, t, "solved", "s")
        with self.assertRaises(IllegalTransition):
            self.wb.evaluate(run, t, True, "reviewed", [{"name": "c", "passed": False}], "e")

    def test_boundary_ends_and_travels_up_only_as_far_as_it_reaches(self):
        run, root = self.run_with()
        mid = self.child(run, root, "mid")
        leaf = self.wb.decompose(run, mid, [{"title": "leaf", "acceptance": A}], "split")[0]
        a = self.wb.register_agent(run, "w")
        self.wb.assign(run, leaf, a)
        self.wb.start(run, leaf)
        self.wb.begin_attempt(run, leaf, "x")
        self.wb.finish_attempt(run, leaf, "unsolved", "needs a licence")
        with self.assertRaises(IllegalTransition):        # boundary failure needs the diagnosis
            self.wb.fail(run, leaf, "no")
        self.wb.diagnose(run, leaf, "boundary", "needs a paid licence", boundary="permission")
        with self.assertRaises(IllegalTransition):
            self.wb.begin_attempt(run, leaf, "try harder")
        self.wb.fail(run, leaf, "needs a paid licence")
        self.assertEqual(self.wb.task(mid)["failed_deps"], [leaf])
        with self.assertRaises(IllegalTransition):        # model failures are not retried
            self.wb.retry(run, leaf, "again")
        new = self.wb.replace(run, mid, leaf, [{"title": "free alternative", "acceptance": A}], "use a free one")
        t = self.wb.task(mid)
        self.assertEqual((t["failed_deps"], t["blocked_on"], t["dropped"]), ([], new, [leaf]))

    def test_infrastructure_retry(self):
        run, root = self.run_with()
        t = self.child(run, root)
        self.wb.begin_attempt(run, t, "x")
        self.wb.fail(run, t, "agent crashed", reason_kind="infrastructure")
        self.wb.retry(run, t, "agent crashed")
        self.assertEqual(self.wb.task(t)["state"], "queued")
        self.assertEqual(self.wb.attempts(t)[0]["claim"], "unsolved")

    def test_question_flow(self):
        run, root = self.run_with()
        t = self.child(run, root)
        self.wb.begin_attempt(run, t, "x")
        self.wb.finish_attempt(run, t, "unsolved", "which one?")
        with self.assertRaises(IllegalTransition):
            self.wb.ask(run, t, "which?")                 # needs the missing_information diagnosis
        self.wb.diagnose(run, t, "missing_information", "two options")
        self.wb.ask(run, t, "Web or phone?")
        self.assertEqual(self.wb.task(t)["state"], "paused")
        self.assertIn((t, "waiting_for_person"), self.wb.needs_attention(run))
        self.wb.answer(run, t, "web")
        self.assertEqual(self.wb.task(t)["state"], "queued")
        self.assertEqual(self.wb.context_for(t)["answers"], ["web"])
        self.assertEqual(self.wb.events(run, types=("question_answered",))[0]["actor"]["kind"], "person")

    def test_reopen_child_after_failed_integration(self):
        run, root = self.run_with()
        p = self.child(run, root, "parent")
        c1, c2 = self.wb.decompose(run, p, [{"title": "c1", "acceptance": A}, {"title": "c2", "acceptance": A}], "s")
        a = self.wb.register_agent(run, "w")
        for c in (c1, c2):
            self.wb.assign(run, c, a)
            self.wb.start(run, c)
            self.solve_once(run, c)
            self.wb.complete(run, c, "ok")
        self.assertEqual(self.wb.task(p)["blocked_on"], [])
        self.wb.assign(run, p, a)
        self.wb.start(run, p)
        self.wb.begin_attempt(run, p, "combine")
        self.assertEqual(self.wb.attempts(p)[0]["kind"], "integrate")
        self.wb.finish_attempt(run, p, "solved", "combined")
        self.wb.evaluate(run, p, False, "reviewed", [{"name": "fits", "passed": False}], "e")
        with self.assertRaises(IllegalTransition):        # failed_verification must name a child
            self.wb.diagnose(run, p, "failed_verification", "c2 wrong", child="act_wb_nope")
        self.wb.diagnose(run, p, "failed_verification", "c2 wrong", child=c2)
        self.wb.reopen_child(run, p, c2, "wrong format")
        self.assertEqual(self.wb.task(c2)["state"], "queued")
        self.assertEqual(self.wb.task(p)["blocked_on"], [c2])
        self.wb.assign(run, c2, a)
        self.wb.start(run, c2)
        self.solve_once(run, c2, "fix the format")
        self.wb.complete(run, c2, "fixed")
        self.wb.assign(run, p, a)
        self.wb.start(run, p)
        self.solve_once(run, p, "combine again")
        self.wb.complete(run, p, "ok")
        self.assertTrue(self.wb.replay_matches(run))

    def test_run_done_needs_root_done(self):
        run, root = self.run_with()
        with self.assertRaises(IllegalTransition):
            self.wb.finish_run(run, "done")
        self.solve_once(run, root)
        self.wb.complete(run, root, "ok")
        self.wb.finish_run(run, "done")
        with self.assertRaises(IllegalTransition):
            self.wb.intervene(run, "too late")

    def test_cancel_cascades(self):
        run, root = self.run_with()
        p = self.child(run, root, "p")
        kids = self.wb.decompose(run, p, [{"title": "k1", "acceptance": A}, {"title": "k2", "acceptance": A}], "s")
        sib = self.wb.add_tasks(run, root, [{"title": "uses p", "acceptance": A, "deps": [p]}])[0]
        self.wb.cancel(run, p, "not needed")
        self.assertEqual({self.wb.task(k)["state"] for k in kids + [p]}, {"cancelled"})
        self.assertEqual(self.wb.task(sib)["failed_deps"], [p])
        self.assertEqual(self.wb.events(run, types=("task_cancelled",))[0]["actor"]["kind"], "person")


class TestLimits(Base):
    def test_structure_limits_are_journaled(self):
        run, root = self.run_with(limits={"max_depth": 1, "max_children": 2, "max_agents": 1, "max_tasks": 10})
        t = self.wb.add_tasks(run, root, [{"title": "a", "acceptance": A}])[0]
        with self.assertRaises(LimitReached):
            self.wb.add_tasks(run, t, [{"title": "too deep", "acceptance": A}])
        with self.assertRaises(LimitReached):
            self.wb.add_tasks(run, root, [{"title": "b", "acceptance": A}, {"title": "c", "acceptance": A}])
        self.wb.register_agent(run, "w")
        with self.assertRaises(LimitReached):
            self.wb.register_agent(run, "w")
        hits = [e["data"]["limit"] for e in self.wb.events(run, types=("limit_reached",))]
        self.assertEqual(hits, ["max_depth", "max_children", "max_agents"])
        self.assertEqual(len(self.wb.tasks(run)), 2)
        self.assertTrue(self.wb.verify(run)[0])

    def test_attempt_and_token_budgets(self):
        run, root = self.run_with(limits={"max_attempts": 2, "max_tokens": 1000, "max_task_tokens": 500})
        t = self.child(run, root)
        for i in range(2):
            self.wb.begin_attempt(run, t, f"approach {i}")
            self.wb.record_model_call(run, t, f"req_wb_{i}aaaa", 300, 100)
            self.wb.finish_attempt(run, t, "unsolved", "no")
            self.wb.diagnose(run, t, "wrong_approach", "no")
        with self.assertRaises(LimitReached):
            self.wb.begin_attempt(run, t, "approach 3")
        hits = [e["data"]["limit"] for e in self.wb.events(run, types=("limit_reached",))]
        self.assertEqual(hits.count("max_task_tokens"), 1)  # reported once, not on every call
        self.assertIn(f"max_task_tokens:{t}", self.wb.run(run)["limits_hit"])
        self.assertIn("max_attempts", hits)
        self.assertEqual(self.wb.task(t)["tokens"], 800)
        self.assertEqual(self.wb.attempts(t)[1]["tokens"], 400)

    def test_stall_detection(self):
        clock = [1_000_000]
        wb = Workbench(tempfile.mkdtemp(), clock=lambda: clock[0])
        run, root = wb.create_run("g", acceptance=A)
        wb.start(run, root)
        clock[0] += 400_000
        self.assertEqual([e["type"] for e in wb.check(run, stall_s=300)], ["stall_detected"])
        self.assertEqual(wb.check(run, stall_s=300), [])          # once per idle spell
        self.assertIn((root, "stalled"), wb.needs_attention(run))
        wb.progress(run, root, "alive")
        self.assertEqual(wb.needs_attention(run), [])


class TestIntegrity(Base):
    def _run(self):
        run, root = self.run_with()
        self.wb.publish_finding(run, root, "a fact")
        self.wb.intervene(run, "keep going")
        return run

    def test_edit_detected(self):
        run = self._run()
        con = sqlite3.connect(os.path.join(self.dir, "workbench.sqlite"))
        con.execute("UPDATE events SET data=? WHERE run_id=? AND type='finding_published'",
                    (json.dumps({"finding_id": "fnd_x", "kind": "fact", "text": "a different fact"}), run))
        con.commit()
        self.assertFalse(self.wb.verify(run)[0])

    def test_dropped_tail_detected(self):
        run = self._run()
        con = sqlite3.connect(os.path.join(self.dir, "workbench.sqlite"))
        con.execute("DELETE FROM events WHERE run_id=? AND seq=(SELECT MAX(seq) FROM events WHERE run_id=?)",
                    (run, run))
        con.commit()
        self.assertFalse(self.wb.verify(run)[0])

    def test_failed_write_leaves_no_trace(self):
        run, root = self.run_with()
        n = len(self.wb.events(run))
        with self.assertRaises(IllegalTransition):
            self.wb.complete(run, root, "nope")
        self.assertEqual(len(self.wb.events(run)), n)
        self.assertTrue(self.wb.verify(run)[0])

    def test_artifact_paths(self):
        run, root = self.run_with()
        for bad in ("../x", "/etc/passwd", "a/../../b", ".git/config", "", "a\\b"):
            with self.assertRaises(J.WorkbenchError):
                self.wb.write_artifact(run, root, bad, "x")
        self.wb.write_artifact(run, root, "out/report.md", "v1")
        self.wb.write_artifact(run, root, "out/report.md", "v2")
        arts = self.wb.artifacts(run, latest=False)
        self.assertEqual([a["version"] for a in arts], [1, 2])
        self.assertEqual(self.wb.read_artifact(run, "out/report.md"), b"v2")
        self.assertTrue(self.wb.replay_matches(run))


def _writer(root, run, tid, n):
    wb = Workbench(root)
    for i in range(n):
        wb.publish_finding(run, tid, f"finding {i} from {os.getpid()}")


class TestConcurrency(Base):
    def test_threads_and_processes_share_one_chain(self):
        run, root = self.run_with(limits={"max_agents": 8})
        tids = [self.child(run, root, f"t{i}") for i in range(4)]
        ths = [threading.Thread(target=lambda t=t: [self.wb.progress(run, t, f"step {i}") for i in range(25)])
               for t in tids]
        ctx = multiprocessing.get_context("spawn")   # fork while threads hold SQLite locks can deadlock
        ps = [ctx.Process(target=_writer, args=(self.dir, run, t, 25)) for t in tids]
        for x in ths + ps:
            x.start()
        for x in ths + ps:
            x.join()
        self.assertTrue(all(p.exitcode == 0 for p in ps))
        ok, detail = self.wb.verify(run)
        self.assertTrue(ok, detail)
        self.assertEqual(len(self.wb.findings(run)), 100)
        self.assertTrue(self.wb.replay_matches(run))


class TestSolver(Base):
    def test_person_answers_while_it_runs(self):
        script = {"g": {"plan": {"decompose": [spec("ask me", "done")]}, "attempts": [ok("all done")]},
                  "ask me": {"attempts": [unsolved("?", {"kind": "missing_information", "explanation": "unclear",
                                                         "question": "Red or blue?"}), ok("blue it is")]}}
        s = Solver(self.wb, ScriptedBrain(script), agents=2)
        out = {}
        th = threading.Thread(target=lambda: out.setdefault("run", s.solve("g", acceptance=A, timeout_s=30)))
        th.start()
        deadline = time.time() + 20
        while time.time() < deadline:
            runs = self.wb.runs()
            if runs:
                need = self.wb.needs_attention(runs[0]["run_id"])
                if need:
                    self.wb.answer(runs[0]["run_id"], need[0][0], "blue")
                    break
            time.sleep(0.02)
        th.join(30)
        r = self.wb.run(out["run"])
        self.assertEqual(r["state"], "done", s.errors)

    def test_unrecoverable_boundary_fails_the_run_honestly(self):
        script = {"g": {"plan": {"decompose": [spec("impossible bit", "done")]}},
                  "impossible bit": {"attempts": [unsolved("no", {"kind": "boundary", "boundary": "physical",
                                                                  "explanation": "needs a second GPU"})]}}
        s = Solver(self.wb, ScriptedBrain(script), agents=1)
        run = s.solve("g", acceptance=A, timeout_s=30)
        r = self.wb.run(run)
        self.assertEqual(r["state"], "failed")
        root = self.wb.task(r["root_task_id"])
        self.assertEqual(root["reason_kind"], "dependency")
        self.assertIn("needs a second GPU", root["error"])


class TestAPI(Base):
    def test_tree_and_events(self):
        import api
        run, root = self.run_with()
        self.wb.publish_finding(run, root, "visible")
        srv = api.make_server(self.wb, port=0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            get = lambda p: json.loads(urllib.request.urlopen(base + p, timeout=5).read())  # noqa: E731
            self.assertEqual(get("/api/runs")[0]["run_id"], run)
            self.assertEqual(get(f"/api/runs/{run}/tree")["root"]["findings"][0]["text"], "visible")
            evs = get(f"/api/runs/{run}/events?after=2")
            self.assertEqual(evs[0]["seq"], 3)
            self.assertEqual(get(f"/api/tasks/{root}")["task"]["task_id"], root)
            with self.assertRaises(urllib.error.HTTPError):
                get("/api/runs/run_nope")
            req = urllib.request.Request(base + f"/api/runs/{run}/tree", method="POST")
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(req, timeout=5)
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
