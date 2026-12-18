"""The recursive solver loop over the Workbench journal (model-agnostic).

    request -> definition of done -> attempt or decompose -> verify -> pass: keep, unblock dependants
                                                                    -> fail: diagnose -> change the problem's shape
    children done -> integrate attempt on the parent -> verify against the parent's own definition of done
    root verified -> run done

The loop is code, not a model. Every judgement (how to split a task, how to attempt it, whether a result meets its
criteria, why an attempt failed) is a call on a Brain. Workbench (journal.py) enforces the rules, so a Brain that
tries an identical retry or completes an unverified task gets IllegalTransition, not a silent pass.

Brain interface (all take the task's context_for() dict; return plain dicts):
    define_done(ctx)            -> acceptance dict (only for a root created without one)
    plan(ctx)                   -> {"decompose": [spec, ...], "reason": str} or {"attempt": approach}
    attempt(ctx, kind, approach)-> {"claim": solved|unsolved, "summary", "findings": [str|{text,kind,refs}],
                                    "artifacts": {path: text}, "tokens": (in, out)}
    evaluate(ctx, result, read) -> {"passed": bool, "checks": [{name, passed, detail, kind}], "evaluator": str}
                                   the brain's JUDGEMENT only (review / editorial / feasibility / source_check);
                                   read(path) -> bytes of a workspace artifact. The objective checks of the
                                   definition of done are run by the runtime (checks.py), never by the brain, and
                                   only they can make a result 'verified'.
    diagnose(ctx, result, ev)   -> {"kind", "explanation", "boundary"?, "child"?, "specs"? (for decompose kinds),
                                    "question"? (missing_information), "approach"? (wrong_approach)}
    on_failed(ctx, failed_task) -> {"replace": [spec, ...], "reason"} or {"fail": reason}
    answer(ctx, question)       -> str or None (None: wait for a person, who answers through the journal)

A ScriptedBrain (sim.py) drives tests and demos without a model; the Bonsai brain (serve.py agents with JSON-schema
replies, request_metadata() per call, the coding sandbox for code checks) is stage 2.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import checks
from journal import (DIAGNOSES, RUNTIME, IllegalTransition, LimitReached, Workbench, WorkbenchError,
                     actor, new_id)

JUDGEMENT = ("review", "editorial", "feasibility", "source_check", "person")


class Solver:
    def __init__(self, wb: Workbench, brain, agents=3, stall_s=600, poll_s=0.02, log=None):
        self.wb, self.brain, self.n_agents = wb, brain, agents
        self.stall_s, self.poll_s = stall_s, poll_s
        self.log = log or (lambda *a: None)
        self.errors = []
        self.on_created = None        # callback(run_id, root_id) right after the run exists (the inbox records it)

    # ------------------------------------------------------------------ one run
    def solve(self, goal, acceptance=None, limits=None, timeout_s=None, seed_files=None):
        """seed_files: {path: text} a person puts in the run's workspace before work starts (a spec, a test the
        result must pass); journaled as the person's artifacts on the root task."""
        wb = self.wb
        run, root = wb.create_run(goal, acceptance=acceptance, limits=limits)
        for p, body in (seed_files or {}).items():
            wb.write_artifact(run, root, p, body, kind="seed", act=actor("person", "user"))
        if self.on_created:
            self.on_created(run, root)
        agents = [wb.register_agent(run, "worker") for _ in range(self.n_agents)]
        return self._drive(run, root, agents, timeout_s)

    def resume(self, run_id, timeout_s=None):
        """Continue a run whose process died (stress test 4). Everything is rebuilt from the journal: a task that was
        running when the process stopped had its attempt cut off, which is an infrastructure failure (aborted, not
        counted as a failed approach) and is requeued; a queued task still holding an agent releases it. Then the
        run's own idle agents (no new ones) carry on."""
        wb = self.wb
        r = wb.run(run_id)
        if r["state"] != "running":
            return run_id
        root = r["root_task_id"]
        for t in wb.tasks(run_id):
            if t["state"] == "running":
                self._guard(lambda: self._infra_failure(run_id, t["task_id"], "process restarted mid-step"))
            elif t["state"] in ("queued", "paused") and t["agent_id"]:
                self._guard(lambda: wb.release_agent(run_id, t["task_id"]))
        agents = [a["agent_id"] for a in wb.agents(run_id) if a["state"] == "idle"][:self.n_agents]
        while len(agents) < self.n_agents:
            try:
                agents.append(wb.register_agent(run_id, "worker"))
            except LimitReached:
                break
        return self._drive(run_id, root, agents, timeout_s)

    def _drive(self, run, root, agents, timeout_s=None):
        wb = self.wb
        self.run_id, self.root = run, root
        idle = list(agents)
        lock = threading.Lock()
        busy = {}                      # task_id -> future
        t0 = time.time()

        def release(aid):
            with lock:
                idle.append(aid)

        with ThreadPoolExecutor(max_workers=max(1, len(agents)) + 1) as pool:
            while True:
                r = wb.run(run)
                if r["state"] != "running":
                    break
                root_t = wb.task(root)
                if root_t["state"] == "done":
                    wb.finish_run(run, "done", root_t["summary"] or "", self._result_artifact(run))
                    break
                if root_t["state"] in ("failed", "cancelled"):
                    if wb.run(run)["state"] == "running":
                        wb.finish_run(run, "failed", root_t["error"] or root_t["cancel_reason"] or "")
                    break
                if timeout_s and time.time() - t0 > timeout_s:
                    wb.finish_run(run, "cancelled", "solver timeout")
                    break
                b = wb.budget(run)
                if b["exhausted"]:
                    # a hard limit: nothing new starts; steps in flight end at their next attempt boundary
                    if not [f for f in busy.values() if not f.done()]:
                        wb.finish_run(run, "failed", f"budget exhausted: {', '.join(b['exhausted'])}")
                        break
                    wb.check(run, stall_s=self.stall_s)
                    time.sleep(self.poll_s)
                    continue
                for f in [k for k, f in busy.items() if f.done()]:
                    exc = busy.pop(f).exception()
                    if exc:
                        self.errors.append((f, exc))
                        self.log(f"step error on {f}: {exc!r}")
                self._attention(run, busy)
                for t in wb.ready_tasks(run):
                    if t["task_id"] in busy:
                        continue
                    if t["depth"] == 0:
                        busy[t["task_id"]] = pool.submit(self._step, run, t["task_id"], None, release)
                        continue
                    with lock:
                        if not idle:
                            break
                        aid = idle.pop(0)
                    try:
                        wb.assign(run, t["task_id"], aid)
                    except IllegalTransition:
                        release(aid)
                        continue
                    busy[t["task_id"]] = pool.submit(self._step, run, t["task_id"], aid, release)
                if not busy and not wb.ready_tasks(run) and not self._waiting_for_person(run):
                    if not self._attention(run, busy):
                        # nothing can move: every open task waits on something that will never finish
                        wb.finish_run(run, "failed", "stuck: no runnable task")
                        break
                wb.check(run, stall_s=self.stall_s)
                time.sleep(self.poll_s)
        return run

    def _waiting_for_person(self, run):
        return any(k == "waiting_for_person" for _, k in self.wb.needs_attention(run))

    def _result_artifact(self, run):
        arts = self.wb.artifacts(run, task_id=self.root)
        return arts[-1]["path"] if arts else None

    def _attention(self, run, busy):
        """Failed dependencies/children: the waiting task's brain decides to replace the piece or fail in turn.
        Open questions: the brain may answer (e.g. from project files), else a person must. Returns True if it
        changed anything."""
        wb, moved = self.wb, False
        for tid, kind in wb.needs_attention(run):
            if tid in busy:
                continue
            t = wb.task(tid)
            if kind == "dependency_failed" and t["state"] in ("queued", "proposed"):
                for failed in list(t["failed_deps"]):
                    ctx = wb.context_for(tid)
                    dec = self.brain.on_failed(ctx, wb.task(failed))
                    if "replace" in dec:
                        parent = tid if failed in t["children"] else wb.task(failed)["parent_id"]
                        wb.replace(run, tid, failed, dec["replace"], dec.get("reason", ""), parent_id=parent)
                    elif dec.get("drop"):
                        wb.replace(run, tid, failed, (), dec.get("reason", "not needed"))
                    else:
                        wb.fail(run, tid, dec.get("fail", f"{failed} failed"), reason_kind="dependency")
                        break
                    moved = True
            elif kind == "stalled" and t["state"] == "running":
                # nothing is working on it (its step ended without finishing it): an infrastructure failure
                self._infra_failure(run, tid, "stalled with no worker attached")
                moved = True
            elif kind == "waiting_for_person":
                a = self.brain.answer(wb.context_for(tid), t["question"])
                if a:
                    wb.answer(run, tid, a, act=actor("model", "answerer"))
                    moved = True
        return moved

    # ------------------------------------------------------------------ one step of one task
    def _step(self, run, tid, aid, release):
        """One step of one task on one agent. Whatever happens, the task ends the step in a state the scheduler
        can act on, and the agent is released exactly once (journal and pool)."""
        try:
            self._work(run, tid)
        except LimitReached as e:
            why = f"limit reached: {e}"
            self._guard(lambda: self.wb.task(tid)["state"] in ("running", "queued", "paused")
                        and self.wb.fail(run, tid, why, reason_kind="limit"))
        except Exception as e:   # noqa: BLE001  a crash in the brain, the engine or this code
            if self._run_over(run):
                self.log(f"{tid}: stopped, run already finished ({e!r})"[:300])
                return
            self.errors.append((tid, e))
            why = f"worker crashed: {e!r}"[:900]
            self.log(f"worker crash on {tid}: {e!r}")
            self._guard(lambda: self._infra_failure(run, tid, why))
        finally:
            def release_db():
                t = self.wb.task(tid)
                if aid and t["agent_id"] == aid and t["state"] in ("queued", "paused"):
                    self.wb.release_agent(run, tid)
            self._guard(release_db)
            if aid:
                release(aid)

    def _run_over(self, run):
        """Work still in flight when the run ends (time limit, cancel) is stopped, not a crash."""
        try:
            return self.wb.run(run)["state"] not in ("running", "paused")
        except Exception:   # noqa: BLE001
            return False

    def _guard(self, fn):
        """Recovery steps must not raise (the run may have finished meanwhile); they are journaled when they work."""
        try:
            fn()
        except (WorkbenchError, LimitReached) as e:
            self.log(f"recovery step skipped: {e}")

    def _infra_failure(self, run, tid, why):
        """An attempt cut off by a crash or a stall is not a model failure: it is aborted (no diagnosis needed) and
        the task is requeued, up to max_attempts times; after that, whoever waits on it is told."""
        if self.wb.task(tid)["state"] not in ("queued", "running", "paused"):
            return
        self.wb.fail(run, tid, why, reason_kind="infrastructure")
        try:
            self.wb.retry(run, tid, why)
        except LimitReached:
            self.log(f"{tid}: gave up after repeated infrastructure failures")

    def _work(self, run, tid):
        wb, brain = self.wb, self.brain
        t = wb.task(tid)
        wb.start(run, tid, act=actor("model", t["agent_id"] or "coordinator"))
        ctx = wb.context_for(tid)
        if not ctx["acceptance"]:
            wb.set_acceptance(run, tid, brain.define_done(ctx))
            ctx = wb.context_for(tid)
        approach = None
        if t["attempts"] == 0 and not t["children"]:
            p = brain.plan(ctx)
            if "decompose" in p:
                wb.decompose(run, tid, p["decompose"], p.get("reason", "planned split"))
                return
            approach = p.get("attempt")
        while True:   # wrong_approach loops here; every other outcome returns
            wb.begin_attempt(run, tid, approach or self._default_approach(ctx))
            ctx = wb.context_for(tid)
            kind = ctx["attempts"][-1]["kind"]
            res = brain.attempt(ctx, kind, ctx["attempts"][-1]["approach"])
            tin, tout = res.get("tokens", (0, 0))
            if tin or tout:
                wb.record_model_call(run, tid, new_id("req_wb"), tin, tout, "stop")
            for f in res.get("findings", []):
                f = {"text": f} if isinstance(f, str) else f
                wb.publish_finding(run, tid, f["text"], f.get("kind", "fact"), f.get("refs", ()))
            outs = [wb.write_artifact(run, tid, p, body) for p, body in res.get("artifacts", {}).items()]
            wb.finish_attempt(run, tid, res["claim"], res.get("summary", ""), outs)
            ev = None
            if res["claim"] == "solved":
                ev = self._evaluate(run, tid, res)
                if ev["passed"]:
                    wb.complete(run, tid, res.get("summary", ""), outs)
                    return
                if ev["not_run"]:
                    # a required objective check could not run here: the result cannot be verified, so say so
                    wb.diagnose(run, tid, "boundary", "an objective check could not run: " + ev["not_run"][0],
                                boundary="capability")
                    wb.fail(run, tid, "cannot verify: " + ev["not_run"][0], reason_kind="boundary")
                    return
            d = brain.diagnose(wb.context_for(tid), res, ev)
            k = d["kind"]
            wb.diagnose(run, tid, k, d["explanation"], boundary=d.get("boundary"), child=d.get("child"),
                        failed_approach=d.get("failed_approach"))
            act = DIAGNOSES[k]
            if act == "decompose":
                wb.decompose(run, tid, d["specs"], f"{k}: {d['explanation']}")
                return
            if act == "ask":
                wb.ask(run, tid, d["question"])
                return
            if act == "reopen":
                wb.reopen_child(run, tid, d["child"], d["explanation"])
                return
            if act == "stop":
                wb.fail(run, tid, d["explanation"], reason_kind="boundary")
                return
            approach = d["approach"]      # wrong_approach: same task, a different approach (journal checks it)
            ctx = wb.context_for(tid)

    def _evaluate(self, run, tid, res):
        """Objective checks run by the runtime + the brain's judgement, recorded as one evaluation by the runtime.
        Level: verified only if the definition of done has objective checks and all of them ran and passed;
        reviewed if the judgement passed; the brain cannot raise it. Returns {passed, level, checks, not_run}."""
        wb = self.wb
        ctx = wb.context_for(tid)
        obj = checks.run_objective(wb, run, ctx["acceptance"])
        rev = self.brain.evaluate(ctx, res, lambda p: wb.read_artifact(run, p))
        judged = [{"name": str(c.get("name", "judgement")), "passed": bool(c.get("passed")),
                   "detail": str(c.get("detail", "")), "kind": c.get("kind") if c.get("kind") in JUDGEMENT
                   else "review"} for c in rev.get("checks", [])]   # any evidence a brain attaches is dropped
        if not judged:
            judged = [{"name": "judgement", "passed": bool(rev.get("passed")), "detail": "", "kind": "review"}]
        all_checks = obj + judged
        passed = bool(rev.get("passed")) and all(c["passed"] for c in all_checks)
        level = "verified" if obj and passed else "reviewed"
        counts = wb.evaluate(run, tid, passed, level, all_checks, f"runtime+{rev.get('evaluator', 'reviewer')}",
                             act=RUNTIME)
        not_run = [c["name"] for c in obj if c["evidence"]["runner"] == "none"]
        return {"passed": counts, "level": level, "checks": all_checks, "not_run": not_run}

    @staticmethod
    def _default_approach(ctx):
        if ctx["children"] and any(c["state"] == "done" for c in ctx["children"]):
            return "integrate the verified children and check the whole against this task's definition of done"
        if ctx["answers"]:
            return "attempt again with the person's answer: " + ctx["answers"][-1][:200]
        return "direct attempt"
