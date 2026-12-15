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
    evaluate(ctx, result, read) -> {"passed": bool, "level", "checks": [{name, passed, detail, kind}],
                                    "evaluator": str}       read(path) -> bytes of a workspace artifact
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

from journal import (DIAGNOSES, IllegalTransition, LimitReached, Workbench, actor, new_id)


class Solver:
    def __init__(self, wb: Workbench, brain, agents=3, stall_s=600, poll_s=0.02, log=None):
        self.wb, self.brain, self.n_agents = wb, brain, agents
        self.stall_s, self.poll_s = stall_s, poll_s
        self.log = log or (lambda *a: None)
        self.errors = []

    # ------------------------------------------------------------------ one run
    def solve(self, goal, acceptance=None, limits=None, timeout_s=None):
        wb = self.wb
        run, root = wb.create_run(goal, acceptance=acceptance, limits=limits)
        self.run_id, self.root = run, root
        agents = [wb.register_agent(run, "worker") for _ in range(self.n_agents)]
        idle = list(agents)
        lock = threading.Lock()
        busy = {}                      # task_id -> future
        t0 = time.time()

        def release(aid):
            with lock:
                idle.append(aid)

        with ThreadPoolExecutor(max_workers=self.n_agents + 1) as pool:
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
            elif kind == "waiting_for_person":
                a = self.brain.answer(wb.context_for(tid), t["question"])
                if a:
                    wb.answer(run, tid, a, act=actor("model", "answerer"))
                    moved = True
        return moved

    # ------------------------------------------------------------------ one step of one task
    def _step(self, run, tid, aid, release):
        try:
            self._work(run, tid)
        except LimitReached as e:
            t = self.wb.task(tid)
            if t["state"] in ("running", "queued", "paused"):
                self.wb.fail(run, tid, f"limit reached: {e}", reason_kind="limit")
        finally:
            t = self.wb.task(tid)
            if aid and t["agent_id"] == aid and t["state"] in ("queued", "paused"):
                self.wb.release_agent(run, tid)
            if aid:
                release(aid)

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
                ev = brain.evaluate(wb.context_for(tid), res, lambda p: wb.read_artifact(run, p))
                if wb.evaluate(run, tid, ev["passed"], ev["level"], ev["checks"], ev.get("evaluator", "evaluator")):
                    wb.complete(run, tid, res.get("summary", ""), outs)
                    return
                ev = {**ev, "passed": False}   # failed, or passed below the level the task requires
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

    @staticmethod
    def _default_approach(ctx):
        if ctx["children"] and any(c["state"] == "done" for c in ctx["children"]):
            return "integrate the verified children and check the whole against this task's definition of done"
        if ctx["answers"]:
            return "attempt again with the person's answer: " + ctx["answers"][-1][:200]
        return "direct attempt"
