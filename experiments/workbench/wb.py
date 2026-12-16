"""Workbench command line: look at runs, follow their journal, and step in.

  python3 wb.py --root DIR runs                     list runs
  python3 wb.py --root DIR show [RUN]               the task tree now (latest run by default)
  python3 wb.py --root DIR task TASK                one task: definition of done, attempts, diagnoses, outputs
  python3 wb.py --root DIR events [RUN] [--after N] [--follow] [--json]
  python3 wb.py --root DIR verify [RUN]             hash chain intact + replay equals the live state
  python3 wb.py --root DIR answer RUN TASK "text"   answer a task's question
  python3 wb.py --root DIR say RUN "text" [--task TASK]
  python3 wb.py --root DIR cancel RUN TASK "reason" (or: cancel RUN --run "reason")
  python3 wb.py --root DIR library [words]          verified / reviewed solutions from every run
  python3 wb.py --root DIR stats                    pass rate by role, size and attempt kind
  python3 wb.py --root DIR serve [--port 8091]      read-only JSON API (api.py) on 127.0.0.1

The default root is ~/workbench-state. Standard library only."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from journal import PERSON, Workbench  # noqa: E402

MARK = {"proposed": "?", "queued": "·", "running": "▶", "paused": "‖", "done": "✓", "cancelled": "×",
        "failed": "✗"}


def latest(wb, run):
    if run:
        return run
    rs = wb.runs()
    if not rs:
        sys.exit("no runs")
    return rs[0]["run_id"]


def fmt_ms(ms):
    return time.strftime("%H:%M:%S", time.localtime(ms / 1000)) if ms else "--:--:--"


def show(wb, run_id):
    tr = wb.tree(run_id)
    r = tr["run"]
    print(f"{r['run_id']}  {r['state']}  tokens {r['tokens']}  {r['goal'][:100]}")
    if r["limits_hit"]:
        print(f"  limits hit: {', '.join(r['limits_hit'])}")
    if r["outcome_summary"]:
        print(f"  outcome: {r['outcome_summary'][:200]}")

    def walk(t, ind):
        extra = []
        if t["level"]:
            extra.append(t["level"])
        if t["attempts"]:
            extra.append(f"{t['attempts']} attempt{'s' if t['attempts'] > 1 else ''}")
        if t["last_diagnosis"] and t["state"] != "done":
            extra.append(f"diagnosed {t['last_diagnosis']}")
        if t["blocked_on"]:
            extra.append(f"waiting on {len(t['blocked_on'])}")
        if t["failed_deps"]:
            extra.append("a dependency failed")
        if t["question"]:
            extra.append(f"asks: {t['question'][:60]}")
        if t["agent_id"]:
            extra.append(t["agent_id"][-6:])
        print(f"{'  ' * ind}{MARK[t['state']]} {t['title'][:70]}" + (f"  [{'; '.join(extra)}]" if extra else ""))
        if t["state"] == "failed" and t["error"]:
            print(f"{'  ' * ind}    why: {t['error'][:120]}")
        if t["progress"] and t["state"] == "running":
            print(f"{'  ' * ind}    now: {t['progress'][:120]}")
        for a in t["artifacts"]:
            print(f"{'  ' * ind}    ▸ {a['path']} ({a['bytes']} B, v{a['version']})")
        for c in t["children_tasks"]:
            walk(c, ind + 1)
    walk(tr["root"], 0)


def show_task(wb, tid):
    t = wb.task(tid)
    ctx = wb.context_for(tid)
    print(f"{MARK[t['state']]} {t['title']}  ({t['state']}, {t['role']}, size {t['size'] or '?'}, depth {t['depth']})")
    if t["brief"]:
        print(f"  brief: {t['brief'][:300]}")
    if t["acceptance"]:
        a = t["acceptance"]
        print(f"  done when: {a['criteria']}  [needs {a['level']}]")
        for c in a["checks"]:
            print(f"    check ({c['kind']}): {c['spec']}")
    for a in ctx["attempts"]:
        res = {1: "passed", 0: "failed"}.get(a["passed"], a["claim"] or "open")
        print(f"  attempt {a['n']} ({a['kind']}): {a['approach'][:100]} -> {res}"
              + (f" at {a['level']}" if a["passed"] else ""))
        for c in a["checks"] or []:
            print(f"      {'✓' if c['passed'] else '✗'} {c['name'][:80]} {c['detail'][:60]}")
        if a["diagnosis"]:
            print(f"      diagnosis {a['diagnosis']}{'/' + a['boundary'] if a['boundary'] else ''}: "
                  f"{(a['explanation'] or '')[:120]}")
    if t["failed_approaches"]:
        print("  failed approaches: " + " | ".join(x[:60] for x in t["failed_approaches"]))
    for f in ctx["own_findings"]:
        print(f"  finding: {f[:140]}")
    for c in ctx["children"]:
        print(f"  child {MARK[c['state']]} {c['title'][:70]}")


def print_event(e, as_json):
    if as_json:
        print(json.dumps(e, ensure_ascii=False))
        return
    d = e["data"]
    brief = d.get("summary") or d.get("text") or d.get("title") or d.get("explanation") or d.get("reason") or \
        d.get("question") or d.get("answer") or d.get("approach") or d.get("path") or d.get("error") or ""
    if e["type"] == "evaluation":
        brief = f"{'passed' if d['passed'] else 'failed'} ({d['level']})"
    if e["type"] == "diagnosis":
        brief = f"{d['kind']}: {d['explanation']}"
    print(f"{e['seq']:>5} {fmt_ms(e['at_ms'])} {e['type']:<19} {e.get('task_id', '')[-8:]:>8}  "
          f"{e['actor']['kind']}:{e['actor']['id'][:12]}  {str(brief)[:90]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/workbench-state"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("runs")
    p = sub.add_parser("show"); p.add_argument("run", nargs="?")
    p = sub.add_parser("task"); p.add_argument("task")
    p = sub.add_parser("events"); p.add_argument("run", nargs="?"); p.add_argument("--after", type=int, default=0)
    p.add_argument("--follow", action="store_true"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("verify"); p.add_argument("run", nargs="?")
    p = sub.add_parser("answer"); p.add_argument("run"); p.add_argument("task"); p.add_argument("text")
    p = sub.add_parser("say"); p.add_argument("run"); p.add_argument("text"); p.add_argument("--task")
    p = sub.add_parser("cancel"); p.add_argument("run"); p.add_argument("task", nargs="?")
    p.add_argument("reason", nargs="?", default="cancelled by the person"); p.add_argument("--run-too", dest="whole",
                                                                                         action="store_true")
    p = sub.add_parser("library"); p.add_argument("words", nargs="*")
    sub.add_parser("stats")
    p = sub.add_parser("serve"); p.add_argument("--port", type=int, default=8091)
    a = ap.parse_args()
    wb = Workbench(a.root)

    if a.cmd == "runs":
        for r in wb.runs():
            print(f"{r['run_id']}  {r['state']:<9} {fmt_ms(r['created_at_ms'])}  {r['goal'][:90]}")
    elif a.cmd == "show":
        show(wb, latest(wb, a.run))
    elif a.cmd == "task":
        show_task(wb, a.task)
    elif a.cmd == "events":
        run, after = latest(wb, a.run), a.after
        while True:
            for e in wb.events(run, after=after):
                print_event(e, a.json)
                after = e["seq"]
            if not a.follow or wb.run(run)["state"] != "running":
                break
            sys.stdout.flush()
            time.sleep(0.5)
    elif a.cmd == "verify":
        run = latest(wb, a.run)
        ok, detail = wb.verify(run)
        same = wb.replay_matches(run)
        print(f"chain: {'ok' if ok else 'BROKEN'} ({detail}); replay equals live state: {same}")
        sys.exit(0 if ok and same else 1)
    elif a.cmd == "answer":
        wb.answer(a.run, a.task, a.text, act=PERSON)
    elif a.cmd == "say":
        print(wb.intervene(a.run, a.text, a.task, act=PERSON))
    elif a.cmd == "cancel":
        if a.whole or not a.task:
            wb.finish_run(a.run, "cancelled", a.reason, act=PERSON)
        else:
            wb.cancel(a.run, a.task, a.reason, act=PERSON)
    elif a.cmd == "library":
        for x in wb.library(" ".join(a.words) or None):
            print(f"[{x['level']}] {x['title'][:70]}  ({x['attempts']} attempts; worked: {(x['worked'] or '')[:60]})")
            if x["failed_approaches"]:
                print("    failed first: " + " | ".join(f[:50] for f in x["failed_approaches"]))
    elif a.cmd == "stats":
        print(f"{'role':<12}{'size':<6}{'kind':<10}{'attempts':>9}{'passed':>8}{'rate':>7}  diagnoses")
        for s in wb.scale_stats():
            print(f"{s['role']:<12}{s['size']:<6}{s['kind']:<10}{s['attempts']:>9}{s['passed']:>8}"
                  f"{s['pass_rate']:>7}  {s['diagnoses'] or ''}")
    elif a.cmd == "serve":
        import api
        api.serve(wb, a.port)


if __name__ == "__main__":
    main()
