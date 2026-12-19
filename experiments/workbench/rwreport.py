"""Reports (RW1): what a run found, with every claim labelled by what the runtime could check.

A report is built only from the journal, the run's workspace and the project's corpus, so it can be rebuilt at any
time and says nothing the run did not record. Labels per claim (claims.py decides them, never the model):

    source checked       the quote was found in the cited document passage
    calculation checked  the stated number re-computes from its expression
    unsupported          the model called it a fact or estimate, but its evidence did not check out
    guess                the model itself said it is a guess

Task results keep their Workbench level (verified / reviewed / unverified). Unknowns are listed, not hidden: failed
or cancelled tasks with their reason, unsupported claims, questions still waiting for a person.
"""
from __future__ import annotations

import json
import re

import claims as C

LABEL = {"supported": "checked", "unsupported": "unsupported", "guess": "guess", "unknown": "not in the text"}


def _claim_label(r):
    if r["status"] != "supported":
        return LABEL[r["status"]]
    if r["kind"] == "interpretation":
        return "interpretation (passage checked)"
    if r["kind"] == "inferred":
        return f"inferred ({len(set(r.get('chunks_ok') or []))} passages checked)"
    kinds = []
    if any(e.startswith("source") for e in r["evidence"]):
        kinds.append("source checked")
    if any(e.startswith("calculation") for e in r["evidence"]):
        kinds.append("calculation checked")
    return " + ".join(kinds)


def _latest(wb, run_id, task_id, prefix):
    arts = [a for a in wb.artifacts(run_id, task_id=task_id) if a["path"].startswith(prefix)]
    return arts[-1]["path"] if arts else None


def build(project, run_id):
    wb = project.wb
    run = wb.run(run_id)
    root = wb.task(run["root_task_id"])
    tasks = wb.tasks(run_id)
    out = {"run_id": run_id, "project": project.name, "goal": run["goal"], "outcome": run["state"],
           "summary": run.get("outcome_summary") or root.get("summary") or "", "root_level": root.get("level"),
           "answer": None, "claims": [], "claims_summary": None, "tasks": [], "unknowns": [], "stats": {},
           "left_the_laptop": "nothing: documents, model and tools are all local"}
    ans = _latest(wb, run_id, root["task_id"], "answers/")
    if ans:
        out["answer"] = wb.read_artifact(run_id, ans).decode("utf-8", "replace")
    cpath, scope = None, None
    for c in (root.get("acceptance") or {}).get("checks", []):
        m = re.fullmatch(C.SPEC_RX, c["spec"].strip())
        if m:
            cpath = m.group(1)
            scope = (m.group(2) or "").strip() or None
    if cpath:
        try:
            data = C.load(wb.read_artifact(run_id, cpath).decode("utf-8", "replace"))
        except (OSError, Exception):   # noqa: BLE001 - no claims file is reported as such
            data = None
        if data is not None:
            res, s = C.check(project.corpus, data, scope=scope)
            for r in res:
                r["label"] = _claim_label(r)
            out["claims"], out["claims_summary"] = res, s
    for t in tasks:
        out["tasks"].append({"task_id": t["task_id"], "title": t["title"], "depth": t["depth"], "state": t["state"],
                             "level": t["level"], "attempts": t["attempts"], "tokens": t["tokens"],
                             "error": t.get("error") or t.get("cancel_reason")})
        if t["state"] in ("failed", "cancelled"):
            out["unknowns"].append(f"{t['title']}: {t['state']} ({(t.get('error') or t.get('cancel_reason') or '')[:200]})")
        if t["state"] == "paused" and t.get("question"):
            out["unknowns"].append(f"{t['title']}: waiting for a person: {t['question'][:200]}")
    for r in out["claims"]:
        if r["status"] == "unsupported":
            out["unknowns"].append(f"claim not supported: {r['text'][:160]} ({'; '.join(r['problems'])[:120]})")
    evs = wb.events(run_id, limit=100000)
    mc = [e for e in evs if e["type"] == "model_call"]
    tc = [e for e in evs if e["type"] == "tool_call"]
    out["stats"] = {"tasks": len(tasks), "model_calls": len(mc), "tool_calls": len(tc),
                    "tokens_in": sum(e["data"]["tokens_in"] for e in mc),
                    "tokens_out": sum(e["data"]["tokens_out"] for e in mc),
                    "wall_s": round((evs[-1]["at_ms"] - evs[0]["at_ms"]) / 1000, 1) if evs else 0}
    return out


def markdown(rep):
    L = [f"# {rep['goal'][:160]}", "",
         f"Project: {rep['project']} · run {rep['run_id']} · outcome **{rep['outcome']}**"
         + (f" · result level **{rep['root_level']}**" if rep["root_level"] else ""), ""]
    if rep["answer"]:
        body = re.sub(r"^# .*\n+", "", rep["answer"]).split("\n## Claims")[0].strip()
        L += ["## Answer", "", body, ""]
    elif rep["summary"]:
        L += ["## Outcome", "", rep["summary"], ""]
    if rep["claims"]:
        s = rep["claims_summary"]
        L += ["## Claims", "", f"{s['supported']} of {s['claims']} checked by the runtime, {s['unsupported']} "
              f"unsupported, {s['guesses']} guesses.", "", "| # | Claim | Kind | Label | Evidence |", "|---|---|---|---|---|"]
        for r in rep["claims"]:
            ev = "; ".join(r["evidence"] or r["problems"])[:160].replace("|", "/")
            L.append(f"| {r['i'] + 1} | {r['text'][:200].replace('|', '/')} | {r['kind']} | {r['label']} | {ev} |")
        L.append("")
    L += ["## Tasks", "", "| Task | State | Level | Attempts | Tokens |", "|---|---|---|---|---|"]
    for t in rep["tasks"]:
        L.append(f"| {'  ' * t['depth']}{t['title'][:90].replace('|', '/')} | {t['state']} | {t['level'] or '-'} | "
                 f"{t['attempts']} | {t['tokens']} |")
    L.append("")
    if rep["unknowns"]:
        L += ["## Unknowns and gaps", ""] + [f"- {u}" for u in rep["unknowns"]] + [""]
    st = rep["stats"]
    L += ["## Cost", "", f"{st['tasks']} tasks, {st['model_calls']} model calls, {st['tool_calls']} tool calls, "
          f"{st['tokens_in']} prompt + {st['tokens_out']} generated tokens, {st['wall_s']} s.", "",
          f"Left the laptop: {rep['left_the_laptop']}.", ""]
    return "\n".join(L)


def export(project, run_id, name=None):
    rep = build(project, run_id)
    stem = name or run_id
    d = project.folder / "exports"
    (d / f"{stem}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    (d / f"{stem}.md").write_text(markdown(rep))
    return d / f"{stem}.md", rep
