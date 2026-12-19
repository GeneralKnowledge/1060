"""Workbench source: follows the Workbench journal through its read-only API (experiments/workbench/api.py).

Every broadcast event maps one journal event and carries ref "workbench:<run>#<seq>". Counts (tasks queued, workers,
progress) come from the run's task tree, read from the same API on each poll, never estimated. Tokens per second is
measured from the journal's model_call entries that carry a duration (ms): output tokens / call time over the calls
of the last minute; with no timed calls, there is no tok/s metric at all.
"""
from __future__ import annotations

import time
from collections import deque

import events as E
from sources import Source, get_json

LEVEL_LABEL = {"verified": "Verified", "reviewed": "Reviewed", "unverified": "Accepted unverified"}
ROLE_ICON = {"decomposer": "split", "worker": "work", "evaluator": "check", "integrator": "join"}


def _short(s, n=72):
    return E.clip(s or "", n)


class WorkbenchSource(Source):
    name = "workbench"
    interval = 1.0

    def __init__(self, hub, url="http://127.0.0.1:8091", recent_s=600):
        super().__init__(hub)
        self.url = url.rstrip("/")
        self.after = {}           # run -> last journal seq seen
        self.titles = {}          # task -> title
        self.calls = deque()      # (at, tokens_out, ms) of timed model calls
        self.recent_s = recent_s
        self.started = time.time()
        self.tree_at = 0.0

    # journal event -> (kind, level, text) or None for events that are bookkeeping only
    def describe(self, ev):
        t, d, tid = ev["type"], ev["data"], ev.get("task_id")
        title = _short(self.titles.get(tid, ""), 60)
        if t == "run_created":
            return "run_started", "start", f"New run: {_short(d['goal'], 110)}"
        if t == "run_finished":
            return "run_finished", "result" if d["outcome"] == "done" else "failed", \
                f"Run finished: {d['outcome']}" + (f", {_short(d.get('summary'), 90)}" if d.get("summary") else "")
        if t in ("task_created", "subtask_requested") and d.get("depth", 0) > 0:
            return "task", "info", f"New task: {_short(d['title'], 100)}"
        if t == "decomposed":
            return "split", "progress", f"Split “{title}” into {len(d['children'])} smaller tasks"
        if t == "attempt_started":
            what = "Assembling" if d["kind"] == "integrate" else f"Attempt {d['attempt']} on"
            return "attempt", "start", f"{what} “{title}”" + (f": {_short(d['approach'], 60)}" if d.get("approach") else "")
        if t == "evaluation":
            if d["passed"]:
                lvl = d.get("level", "reviewed")
                return "check", "verified" if lvl == "verified" else "reviewed", f"{LEVEL_LABEL.get(lvl, lvl)}: “{title}”"
            return "check", "failed", f"Check failed: “{title}”"
        if t == "diagnosis":
            return "diagnosis", "progress", f"Diagnosis on “{title}”: {d['kind'].replace('_', ' ')}"
        if t == "finding_published":
            return "finding", "finding", f"Finding: {_short(d['text'], 110)}"
        if t == "question_asked":
            return "question", "progress", f"Question for a person: {_short(d['question'], 100)}"
        if t == "task_reopened":
            return "task", "progress", f"Reopened “{title}”"
        if t == "limit_reached":
            return "status", "failed", f"Run limit reached: {d.get('limit', '')}"
        return None

    def poll(self):
        runs = get_json(f"{self.url}/api/runs")
        now = time.time()
        live = [r for r in runs if r["state"] == "running"
                or (r.get("ended_at_ms") or 0) / 1000 > now - self.recent_s
                or r["run_id"] in self.after]
        for r in live[:3]:
            self.follow(r)
        if live and now - self.tree_at > 2.0:
            self.tree_at = now
            self.publish_tree(live[0])

    def follow(self, run):
        rid = run["run_id"]
        if rid not in self.after:
            # a run already in progress when we start: catch up silently (no flood of old events)
            first = get_json(f"{self.url}/api/runs/{rid}/events?after=0&limit=2000")
            for ev in first:
                if ev["type"] in ("task_created", "subtask_requested"):
                    self.titles[ev.get("task_id")] = ev["data"]["title"]
            fresh = run["created_at_ms"] / 1000 >= self.started - 5
            self.after[rid] = 0 if fresh or not first else first[-1]["seq"]
        evs = get_json(f"{self.url}/api/runs/{rid}/events?after={self.after[rid]}&limit=300")
        for ev in evs:
            self.after[rid] = ev["seq"]
            if ev["type"] in ("task_created", "subtask_requested"):
                self.titles[ev.get("task_id")] = ev["data"]["title"]
            if ev["type"] == "model_call":
                self.model_call(rid, ev)
                continue
            out = self.describe(ev)
            if out:
                kind, level, text = out
                self.hub.try_publish(E.make("workbench", kind, text, f"workbench:{rid}#{ev['seq']}", level,
                                            {"run": rid, "task": ev.get("task_id"), "journal_type": ev["type"]},
                                            at=ev["at_ms"] / 1000))

    def model_call(self, rid, ev):
        d = ev["data"]
        at = ev["at_ms"] / 1000
        if d.get("ms"):
            self.calls.append((at, int(d["tokens_out"]), float(d["ms"])))
        while self.calls and self.calls[0][0] < at - 60:
            self.calls.popleft()
        toks = sum(c[1] for c in self.calls)
        ms = sum(c[2] for c in self.calls)
        metrics = {}
        if ms > 0 and toks > 0:
            metrics["tok_s"] = {"label": "TOKENS / SEC", "value": round(toks * 1000 / ms, 1), "unit": "tok/s",
                                "note": f"model output, {len(self.calls)} calls in the last minute"}
        self.hub.try_publish(E.make("workbench", "model", f"Model call: {d['tokens_out']} tokens out",
                                    f"workbench:{rid}#{ev['seq']}", "info",
                                    {"quiet": True, "metrics": metrics}, at=at))

    def publish_tree(self, run):
        rid = run["run_id"]
        tree = get_json(f"{self.url}/api/runs/{rid}/tree")
        flat = []

        def walk(t, depth):
            flat.append((depth, t))
            for c in t["children_tasks"]:
                walk(c, depth + 1)
        walk(tree["root"], 0)
        states = [t["state"] for _, t in flat]
        done = sum(s == "done" for s in states)
        queued = sum(s in ("proposed", "queued") for s in states)
        working = sum(a["state"] == "working" for a in tree["agents"])
        rows = [{"depth": dep, "title": _short(t["title"], 64), "state": t["state"], "level": t.get("level"),
                 "role": t["role"], "attempts": len(t["attempt_log"])} for dep, t in flat[:14]]
        root = tree["root"]
        panel = {"kind": "workbench", "run": rid, "goal": _short(run["goal"], 160), "run_state": run["state"],
                 "tasks": rows, "more": max(0, len(flat) - len(rows)),
                 "findings": [_short(f["text"], 120) for _, t in flat for f in t["findings"]][-3:]}
        headline = {"kicker": "CURRENT EXPERIMENT", "title": _short(run["goal"], 90),
                    "subtitle": f"Workbench run · {len(flat)} task{'' if len(flat) == 1 else 's'} · root {root['state']}",
                    "progress": {"done": done, "total": len(flat), "label": "tasks verified or done"}}
        metrics = {"queued": {"label": "TASKS QUEUED", "value": queued, "unit": "", "max_age": 10},
                   "workers": {"label": "WORKERS", "value": working, "unit": f"of {len(tree['agents'])}", "max_age": 10}}
        self.hub.try_publish(E.make("workbench", "status", f"Run {rid}: {done}/{len(flat)} tasks done",
                                    f"workbench:{rid}#{tree['run']['last_seq']}", "info",
                                    {"panel": panel, "headline": headline, "metrics": metrics}))
