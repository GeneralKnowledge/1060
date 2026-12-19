"""rw: the Research Workbench (RW1). One command for people, the same commands for agents and clients.

    python3 rw.py --root ~/rw project create "1060 results"
    python3 rw.py --root ~/rw docs add "1060 results" path/to/file-or-folder ...
    python3 rw.py --root ~/rw submit "1060 results" "Is the 27B practical for daily use? ..." [--background] [--due 2026-12-20]
    python3 rw.py --root ~/rw dispatch --url http://127.0.0.1:8196 [--once] [--max-runs 1] [--agents 3]
    python3 rw.py --root ~/rw inbox | show ITEM | report ITEM | diag PROJECT [--run RUN] | memory PROJECT [words]
    python3 rw.py --root ~/rw answer ITEM TASK "text" | cancel ITEM
    python3 rw.py --root ~/rw serve --port 8197          # read-only page + JSON; writes need RW_TOKEN

The dispatcher is the only thing that starts work: it takes inbox items in order (interactive first, then due
date, then arrival), runs each as a Workbench run in its project with the research brain, resumes runs a restart
left open, writes the report and the project memory entries when a run ends, and samples resources while it runs.
Inference goes to one OpenAI-compatible server (serve.py --agents N on the laptop; llama-server for a CPU stand-in).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import diag  # noqa: E402
import rwreport  # noqa: E402
from brain import Client  # noqa: E402
from journal import norm_approach  # noqa: E402
from project import RW, now_ms  # noqa: E402
from research import ResearchBrain, research_acceptance  # noqa: E402
from solver import Solver  # noqa: E402

DEFAULTS = {"k": 1, "agents": 3, "max_steps": 6, "max_out": 1536, "temperature": 0.7,
            "limits": {"max_tokens": 400_000, "max_task_tokens": 60_000, "max_runtime_s": 3 * 3600}}


def acceptance_for(item):
    s = item["settings"]
    if s.get("test_cmd"):
        return {"criteria": s.get("done_when") or item["objective"][:500],
                "checks": [{"kind": "test", "spec": s["test_cmd"]}], "level": "verified"}
    return research_acceptance(s.get("done_when") or ("Answer the objective, with every claim backed by a quoted "
                                                      "passage of the project's documents or a calculation: "
                                                      + item["objective"][:400]), scope=s.get("scope"))


def remember_run(project, item, run_id):
    """What later runs should know, written to project memory with provenance (no model involved): the outcome,
    answers a person gave (decisions), what could not be done (open questions), approaches that failed (lessons)."""
    wb, mem = project.wb, project.memory
    run = wb.run(run_id)
    root = wb.task(run["root_task_id"])
    src = {"app": "rw", "run_id": run_id, "item_id": item["item_id"]}
    summ = (root.get("summary") or run.get("outcome_summary") or "")[:500]
    mem.note("result", f"Objective: {item['objective'][:300]} -> {run['state']}"
             + (f" ({root.get('level')})" if root.get("level") else "") + (f": {summ}" if summ else ""), src,
             method="explicit", subject="run outcome", conditions=f"run {run_id}")
    for e in wb.events(run_id, types=("question_answered",), limit=100):
        t = wb.task(e["task_id"])
        mem.note("decision", f"{t.get('question') or t['title']}: {e['data']['answer'][:400]}",
                 {**src, "task_id": e["task_id"], "by": e["actor"]["id"]}, method="explicit")
    for t in wb.tasks(run_id):
        if t["state"] == "failed" and t.get("reason_kind") in ("boundary", "limit"):
            mem.note("open_question", f"Could not: {t['title'][:200]} ({(t.get('error') or '')[:200]})",
                     {**src, "task_id": t["task_id"]}, method="inferred")
        for fa in (t.get("failed_approaches") or [])[:2]:
            mem.note("fact", f"For '{t['title'][:120]}', this approach failed: {fa[:200]}",
                     {**src, "task_id": t["task_id"]}, method="inferred", subject="lesson")


class Dispatcher:
    def __init__(self, rw: RW, url, meta=True, max_runs=1, log=print, model="bonsai", sample_s=5.0):
        self.rw, self.url, self.meta, self.max_runs, self.log, self.model = rw, url, meta, max_runs, log, model
        self.threads = {}
        self.stop = threading.Event()
        self.sampler = diag.Sampler(str(rw.root / "resources.csv"), sample_s) if sample_s else None

    def brain_for(self, project, settings):
        s = {**DEFAULTS, **settings}
        client = Client(self.url, meta=self.meta, model=self.model)
        return ResearchBrain(project.wb, client, project, samples=int(s["k"]), temperature=float(s["temperature"]),
                             max_out=int(s["max_out"]), max_steps=int(s["max_steps"]),
                             log=lambda m: self.log(f"  [{project.name}] {m}"),
                             scope=s.get("scope"), book=bool(s.get("book")))

    def _run_item(self, item, resume=False):
        rw = self.rw
        project = rw.project(item["project_id"])
        s = {**DEFAULTS, **item["settings"]}
        brain = self.brain_for(project, s)
        solver = Solver(project.wb, brain, agents=int(s["agents"]), log=lambda m: self.log(f"  [{project.name}] {m}"))
        try:
            if resume:
                rw.set_item(item["item_id"], resumes=item["resumes"] + 1)
                rw.log("resumed", project.project_id, item["item_id"], run_id=item["run_id"])
                self.log(f"resume {item['item_id']} run {item['run_id']}")
                run_id = solver.resume(item["run_id"])
            else:
                def created(run_id, root):
                    if not rw.claim(item["item_id"], run_id):
                        raise RuntimeError("inbox item was taken by another dispatcher")
                    rw.log("started", project.project_id, item["item_id"], run_id=run_id)
                    self.log(f"start {item['item_id']} -> {run_id}: {item['objective'][:80]}")
                solver.on_created = created
                run_id = solver.solve(item["objective"], acceptance=acceptance_for(item),
                                      limits=s.get("limits"), seed_files=s.get("seed_files"))
            state = project.wb.run(run_id)["state"]
            if self.stop.is_set() and state == "running":
                return           # shutting down: the run stays open and is resumed next time
            rw.set_item(item["item_id"], state={"done": "done", "cancelled": "cancelled"}.get(state, "failed"),
                        run_id=run_id)
            remember_run(project, item, run_id)
            path, rep = rwreport.export(project, run_id, name=item["item_id"])
            rw.log("finished", project.project_id, item["item_id"], run_id=run_id, state=state, report=str(path))
            self.log(f"end {item['item_id']}: {state}; report {path}")
        except Exception as e:   # noqa: BLE001 - one item's failure never stops the dispatcher
            self.log(f"item {item['item_id']} crashed: {e!r}")
            rw.set_item(item["item_id"], state="failed", note=f"dispatcher error: {e!r}"[:500])
            rw.log("crashed", item["project_id"], item["item_id"], error=repr(e)[:500])

    def _spawn(self, item, resume=False):
        th = threading.Thread(target=self._run_item, args=(item, resume), daemon=True)
        self.threads[item["item_id"]] = th
        th.start()

    def loop(self, once=False, poll_s=1.0):
        if self.sampler:
            self.sampler.start()
        # runs a previous dispatcher left open (crash, kill, reboot) come first
        for it in self.rw.inbox(state=("running", "waiting")):
            if it["run_id"] and it["item_id"] not in self.threads:
                self._spawn(it, resume=True)
        try:
            while not self.stop.is_set():
                for k in [k for k, th in self.threads.items() if not th.is_alive()]:
                    self.threads.pop(k)
                free = self.max_runs - len(self.threads)
                queued = self.rw.inbox(state="queued")
                for it in queued[:max(0, free)]:
                    self._spawn(it)
                if once and not self.threads and not self.rw.inbox(state="queued"):
                    break
                time.sleep(poll_s)
        finally:
            if self.sampler:
                self.sampler.stop()

    def shutdown(self):
        self.stop.set()


# ---------------------------------------------------------------------------------------------- CLI
def _due(s):
    if not s:
        return None
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def _item_view(rw, it):
    p = rw.project(it["project_id"])
    v = {k: it[k] for k in ("item_id", "state", "priority", "objective", "run_id", "client", "note", "resumes")}
    v["project"] = p.name
    if it["run_id"]:
        try:
            v["tree"] = p.wb.tree(it["run_id"])
        except Exception:   # noqa: BLE001
            pass
    return v


def _print_tree(node, ind=0):
    t = node
    print(f"{'  ' * ind}- [{t['state']}{'/' + t['level'] if t.get('level') else ''}] {t['title'][:90]}"
          + (f"  ({t['error'][:80]})" if t.get("error") else ""))
    for c in t.get("children_tasks", []):
        _print_tree(c, ind + 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=os.environ.get("RW_ROOT", str(Path.home() / "rw")))
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("project")
    pr.add_argument("action", choices=["create", "list"])
    pr.add_argument("name", nargs="?")
    dp = sub.add_parser("docs")
    dp.add_argument("action", choices=["add", "list"])
    dp.add_argument("project")
    dp.add_argument("paths", nargs="*")
    sp = sub.add_parser("submit")
    sp.add_argument("project")
    sp.add_argument("objective")
    sp.add_argument("--background", action="store_true")
    sp.add_argument("--due", help="ISO date/time (UTC)")
    sp.add_argument("--settings", default="{}", help="JSON: k, agents, max_steps, test_cmd, done_when, limits, "
                    "scope ('upto=12 narrative': a reading position), book (true: book claim kinds) ...")
    sp.add_argument("--client", default="cli")
    sub.add_parser("inbox")
    sh = sub.add_parser("show")
    sh.add_argument("item")
    rp = sub.add_parser("report")
    rp.add_argument("item")
    dg = sub.add_parser("diag")
    dg.add_argument("project")
    dg.add_argument("--run")
    dg.add_argument("--json", action="store_true")
    mp = sub.add_parser("memory")
    mp.add_argument("project")
    mp.add_argument("words", nargs="*")
    an = sub.add_parser("answer")
    an.add_argument("item")
    an.add_argument("task")
    an.add_argument("text")
    cp = sub.add_parser("cancel")
    cp.add_argument("item")
    ds = sub.add_parser("dispatch")
    ds.add_argument("--url", required=True)
    ds.add_argument("--no-meta", action="store_true", help="server is not serve.py (no activity/1.0 fields)")
    ds.add_argument("--model", default="bonsai")
    ds.add_argument("--max-runs", type=int, default=1)
    ds.add_argument("--once", action="store_true", help="exit when the inbox is empty")
    ds.add_argument("--sample-s", type=float, default=5.0)
    sv = sub.add_parser("serve")
    sv.add_argument("--port", type=int, default=8197)
    sv.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    rw = RW(a.root)

    if a.cmd == "project":
        if a.action == "create":
            p = rw.create_project(a.name)
            print(json.dumps(p.info()))
        else:
            for p in rw.projects():
                print(json.dumps(rw.project(p["project_id"]).info()))
    elif a.cmd == "docs":
        p = rw.project(a.project)
        if a.action == "add":
            for path in a.paths:
                for r in p.corpus.add_path(path, source="cli"):
                    print(json.dumps(r))
        else:
            for d in p.corpus.docs():
                print(f"{d['doc_id']:>5} {d['status']:9} {d['chunks']:4} chunks  {d['name']}"
                      + (f"  ({d['note']})" if d["note"] else ""))
    elif a.cmd == "submit":
        iid = rw.submit(a.project, a.objective, "background" if a.background else "interactive", _due(a.due),
                        a.client, json.loads(a.settings))
        print(iid)
    elif a.cmd == "inbox":
        for it in rw.inbox():
            print(f"{it['item_id']} {it['state']:9} {it['priority']:11} {rw.project(it['project_id']).name[:20]:20} "
                  f"{it['objective'][:70]}")
    elif a.cmd == "show":
        v = _item_view(rw, rw.item(a.item))
        print(json.dumps({k: v[k] for k in v if k != "tree"}, indent=1))
        if v.get("tree"):
            _print_tree(v["tree"]["root"])
    elif a.cmd == "report":
        it = rw.item(a.item)
        if not it["run_id"]:
            sys.exit("no run yet")
        path, _ = rwreport.export(rw.project(it["project_id"]), it["run_id"], name=it["item_id"])
        print(path.read_text())
    elif a.cmd == "diag":
        p = rw.project(a.project)
        runs = [a.run] if a.run else [r["run_id"] for r in p.wb.runs()]
        for r in runs:
            d = diag.run_diag(p, r)
            print(json.dumps(d, indent=1, default=str) if a.json else diag.text(d))
        print(json.dumps({"resources": diag.resources(str(rw.root / "resources.csv"))}))
    elif a.cmd == "memory":
        p = rw.project(a.project)
        items = p.memory.recall(" ".join(a.words)) if a.words else p.memory.items()
        for i in items:
            print(f"#{i['id']} [{i['type']}] {i['text'][:200]}")
    elif a.cmd == "answer":
        it = rw.item(a.item)
        rw.project(it["project_id"]).wb.answer(it["run_id"], a.task, a.text)
        rw.log("answered", it["project_id"], a.item, task=a.task)
        print("answered")
    elif a.cmd == "cancel":
        print(rw.cancel(a.item))
    elif a.cmd == "dispatch":
        d = Dispatcher(rw, a.url, meta=not a.no_meta, max_runs=a.max_runs, model=a.model, sample_s=a.sample_s,
                       log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
        signal.signal(signal.SIGTERM, lambda *_: d.shutdown())
        try:
            d.loop(once=a.once)
        except KeyboardInterrupt:
            d.shutdown()
    elif a.cmd == "serve":
        import rwapi
        rwapi.serve(rw, a.port, a.host)


if __name__ == "__main__":
    main()

__all__ = ["Dispatcher", "acceptance_for", "remember_run", "norm_approach", "now_ms"]
