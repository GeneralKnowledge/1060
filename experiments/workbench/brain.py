"""Stage 2: a real model in every solver role, through an OpenAI-compatible server (Bonsai's serve.py --agents N on
the laptop; any llama-server for a cloud stand-in).

One model plays every role with a different prompt and a JSON schema the server enforces while decoding:

  plan       attempt directly, or split into subtasks, each with a definition of done (and, where it can, a check
             the runtime can run: a file that must contain something, or a python test command)
  attempt    the worker. With --samples k > 1 it draws k candidates in parallel (temperature > 0, one agent slot
             each) and the RUNTIME picks one: the candidate that passes the most of the task's objective checks
             (checks.py, run on a staged copy of the workspace), ties broken by majority answer, then order. This is
             the capability study's finding (ZebraLogic dev 52.5% first sample -> 92.5% with a code checker over 8)
             turned into a worker strategy. The model never scores its own candidates.
  evaluate   an independent review (fresh conversation, temperature 0) of the chosen result against the criteria.
             Judgement only: 'verified' still needs the runtime's own checks (solver._evaluate).
  diagnose   one of the solver's failure kinds, with what the next step needs (subtasks, a question, a new
             approach, the failing child, the boundary). Validated here: an answer that cannot be carried out
             becomes the nearest honest one (e.g. a "new" approach equal to a failed one is a capability boundary).
  on_failed  replace a failed dependency, drop it, or fail.

Every request carries the task's activity/1.0 metadata (request_id, activity_id, priority background, class, rank,
conversation = task id, candidates on task id #k) and a max_tokens capped by the task's remaining budget, and is
journaled as a model_call. Thinking is off (structured replies); files reach the workspace only through the journal.
Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import checks
from journal import (BOUNDARIES, DIAGNOSES, SIZES, LimitReached, WorkbenchError, norm_approach,
                     safe_relpath)

FILE_CHARS = 6000          # per file in a reply
SHOW_FILE_CHARS = 2500     # per file shown in a prompt
SHOW_FILES = 8

S = lambda n: {"type": "string", "maxLength": n}  # noqa: E731
SUBTASK = {"type": "object", "properties": {
    "key": S(24), "title": S(120), "brief": S(600), "done_when": S(300), "size": {"enum": list(SIZES)},
    "after": {"type": "array", "items": S(24)}, "check_file": S(80), "check_contains": S(80),
    "test_command": S(120)},
    "required": ["key", "title", "brief", "done_when", "size", "after", "check_file", "check_contains",
                 "test_command"]}
PLAN = {"type": "object", "properties": {
    "decision": {"enum": ["attempt", "decompose"]}, "reason": S(300), "approach": S(300),
    "subtasks": {"type": "array", "items": SUBTASK}},
    "required": ["decision", "reason", "approach", "subtasks"]}
ATTEMPT = {"type": "object", "properties": {
    "summary": S(400), "claim": {"enum": ["solved", "unsolved"]}, "answer": S(3000),
    "files": {"type": "array", "items": {"type": "object", "properties": {"path": S(80), "content": S(FILE_CHARS)},
                                         "required": ["path", "content"]}},
    "findings": {"type": "array", "items": S(300)}},
    "required": ["summary", "claim", "answer", "files", "findings"]}
REVIEW = {"type": "object", "properties": {
    "problems": {"type": "array", "items": S(200)}, "verdict": S(300), "passed": {"type": "boolean"}},
    "required": ["problems", "verdict", "passed"]}
DIAGNOSIS = {"type": "object", "properties": {
    "kind": {"enum": list(DIAGNOSES)}, "explanation": S(400), "boundary": {"enum": list(BOUNDARIES) + ["none"]},
    "child_title": S(120), "question": S(300), "new_approach": S(300), "subtasks": {"type": "array", "items": SUBTASK}},
    "required": ["kind", "explanation", "boundary", "child_title", "question", "new_approach", "subtasks"]}
ON_FAILED = {"type": "object", "properties": {
    "decision": {"enum": ["replace", "drop", "fail"]}, "reason": S(300), "subtasks": {"type": "array", "items": SUBTASK}},
    "required": ["decision", "reason", "subtasks"]}
DONE = {"type": "object", "properties": {
    "done_when": S(300), "check_file": S(80), "check_contains": S(80), "test_command": S(120)},
    "required": ["done_when", "check_file", "check_contains", "test_command"]}

SYSTEM = ("You are one step of a problem-solving system that runs on a small local model. Big problems are split "
          "into small pieces that can each be finished and checked. Do only the step you are asked for. Be concrete "
          "and brief. Reply with the JSON object only.")


class Client:
    """POST /v1/chat/completions. meta=True sends the activity/1.0 fields (serve.py); off for other servers."""

    def __init__(self, url, meta=True, timeout=1800, model="bonsai"):
        self.url, self.meta, self.timeout, self.model = url.rstrip("/"), meta, timeout, model

    def chat(self, messages, schema, max_tokens, temperature=0.0, seed=1, metadata=None, tools=None):
        """schema: a JSON schema the server enforces while decoding, or None. tools: OpenAI tool definitions, passed
        to the model's own chat template (native tool calls; the reply's tool_calls are returned in the usage dict)."""
        body = {"model": self.model, "messages": messages, "max_tokens": int(max_tokens),
                "temperature": temperature, "seed": seed, "top_p": 0.95, "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False}}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}
        if tools:
            body["tools"] = tools
        if self.meta and metadata:
            body.update(metadata)
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read())
        ch = out["choices"][0]
        text = ch["message"].get("content") or ""
        u = out.get("usage") or {}
        if os.environ.get("RW_TRANSCRIPT"):     # every request and reply, for diagnosing model behaviour
            with open(os.environ["RW_TRANSCRIPT"], "a") as f:
                f.write(json.dumps({"at": round(t0, 3), "conversation": (metadata or {}).get("conversation"),
                                    "messages": messages, "schema": bool(schema), "tools": [t["function"]["name"]
                                    for t in tools or []], "reply": text, "tool_calls": ch["message"].get("tool_calls"),
                                    "finish": ch.get("finish_reason"), "usage": u,
                                    "ms": int((time.time() - t0) * 1000)}, ensure_ascii=False) + "\n")
        return text, {"prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0),
                      "finish_reason": ch.get("finish_reason"), "ms": int((time.time() - t0) * 1000),
                      "tool_calls": ch["message"].get("tool_calls")}


def prompt_sha256(messages, schema=None, tools=None):
    """Identity of a request for the repeated-work counter: same messages, schema and tools = the same call."""
    return hashlib.sha256(json.dumps([messages, schema, tools], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def parse_json(text):
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        m = re.search(r"\{.*\}", text or "", re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except ValueError:
                return None
    return None


def _short(x, n):
    x = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return x if len(x) <= n else x[:n - 1] + "…"


class BonsaiBrain:
    def __init__(self, wb, client, samples=1, temperature=0.7, max_out=1536, log=None):
        self.wb, self.client = wb, client
        self.samples, self.temperature, self.max_out = max(1, samples), temperature, max_out
        self.log = log or (lambda *a: None)
        self.selection = []      # (task_id, report) for the run summary
        self.workload = "workbench"   # tag on every model_call (diagnostics: tok/s per workload)
        self.stage_dir = None    # where best-of-k candidates are staged (None: the system temp folder)

    # ------------------------------------------------------------------ plumbing
    def _call(self, ctx, role, user, schema, temperature=0.0, seed=1, conv="", max_out=None):
        """One structured request for a task; journaled as a model_call. Returns (obj or None, raw text)."""
        b = ctx.get("budget") or self.wb.budget(ctx["run_id"], ctx["task_id"])
        cap = min(max_out or self.max_out, b["tokens_left"])
        if b["exhausted"] or cap < 64:
            raise LimitReached("max_task_tokens" if b["tokens_left"] < 64 else b["exhausted"][0], "exhausted", cap)
        meta = self.wb.request_metadata(ctx["task_id"])
        meta["conversation"] = (ctx["task_id"] + conv)[:128]
        # a one-shot structured call: its engine state is not worth protecting afterwards. Kept states block the next
        # background request from an agent slot for up to --agent-bg-max-wait-s (60 s): the RW1 gate's 65-80 s calls
        meta["keep"] = False
        msgs = [{"role": "system", "content": SYSTEM + f" Your role now: {role}."}, {"role": "user", "content": user}]
        text, u = self.client.chat(msgs, schema, cap, temperature=temperature, seed=seed, metadata=meta)
        self.wb.record_model_call(ctx["run_id"], ctx["task_id"], meta["request_id"], u["prompt_tokens"],
                                  u["completion_tokens"], u["finish_reason"], u["ms"],
                                  prompt_sha256=prompt_sha256(msgs, schema) + (f":{temperature}:{seed}" if temperature
                                                                                 else ""),
                                  role=role, workload=self.workload)
        obj = parse_json(text)
        if obj is None:
            self.log(f"{role}: unparseable reply ({u['finish_reason']}): {text[:120]!r}")
        return obj, text

    def _files_text(self, run_id, paths):
        out = []
        for p in list(dict.fromkeys(paths))[:SHOW_FILES]:
            try:
                body = self.wb.read_artifact(run_id, p).decode("utf-8", "replace")
            except (OSError, WorkbenchError):
                continue
            out.append(f"--- {p}\n{_short(body, SHOW_FILE_CHARS)}")
        return "\n".join(out)

    def _brief(self, ctx, with_files=True):
        """The task as the model sees it: goal, lineage, definition of done, what others produced, history."""
        acc = ctx["acceptance"] or {}
        lines = [f"OVERALL GOAL: {ctx['goal']}"]
        for i, p in enumerate(ctx["lineage"]):
            lines.append(f"{'  ' * i}part of: {p['title']}")
        lines += [f"THIS TASK: {ctx['title']}", f"Details: {ctx['brief'] or '-'}",
                  f"Done when: {acc.get('criteria', '-')}"]
        for c in acc.get("checks", []):
            lines.append(f"  checked by ({c['kind']}): {c['spec']}")
        files = []
        for label, group in (("Results of tasks it depends on", ctx["dependencies"]),
                             ("Results of its subtasks", ctx["children"])):
            if group:
                lines.append(label + ":")
                for d in group:
                    lines.append(f"- {d['title']} [{d['state']}{', ' + d['level'] if d['level'] else ''}]: "
                                 f"{_short(d['summary'] or '', 300)}")
                    for f in d["findings"][-3:]:
                        lines.append(f"    finding: {_short(f, 200)}")
                    files += d["artifacts"]
        if ctx["attempts"]:
            lines.append("Earlier attempts on this task:")
            for a in ctx["attempts"]:
                res = {1: "passed", 0: "failed"}.get(a["passed"], a["claim"] or "open")
                lines.append(f"- #{a['n']} ({a['kind']}) approach: {_short(a['approach'], 160)} -> {res}")
                for c in a["checks"] or []:
                    if not c["passed"]:
                        lines.append(f"    failed check: {_short(c['name'], 100)}: {_short(c['detail'], 160)}")
                if a["diagnosis"]:
                    lines.append(f"    diagnosis {a['diagnosis']}: {_short(a['explanation'] or '', 200)}")
        if ctx["failed_approaches"]:
            lines.append("Approaches that already failed (do not repeat): "
                         + " | ".join(_short(x, 100) for x in ctx["failed_approaches"]))
        for a in ctx["answers"]:
            lines.append(f"The person answered: {_short(a, 400)}")
        for n in ctx["notes"]:
            lines.append(f"Note from the person: {_short(n, 300)}")
        for p in ctx["prior_solutions"]:
            lines.append(f"A similar task was solved before ({p['level']}): {p['title']}: {_short(p['summary'] or '', 200)}"
                         + (f"; worked: {_short(p['worked'] or '', 120)}" if p["worked"] else ""))
        if with_files:
            arts = [a["path"] for a in self.wb.artifacts(ctx["run_id"])]
            seeded = [a["path"] for a in self.wb.artifacts(ctx["run_id"], task_id=self._root(ctx))]
            show = self._files_text(ctx["run_id"], seeded + files)
            lines.append("Files in the shared workspace: " + (", ".join(arts) if arts else "(none)"))
            if show:
                lines.append(show)
        return "\n".join(lines)

    def _root(self, ctx):
        return self.wb.run(ctx["run_id"])["root_task_id"]

    def _size_hint(self, ctx):
        ws = ctx.get("working_scale") or {}
        if "worker" in ws:
            return (f"Evidence so far: tasks of size '{ws['worker']}' are usually solved on the first try; make "
                    f"subtasks no bigger than that.")
        return "Prefer small subtasks (size xs or s) that one short reply can finish."

    def _specs(self, ctx, subtasks, limit=6):
        """Model subtasks -> Workbench specs. A check the runtime can run makes the subtask 'verified'."""
        specs, keys = [], set()
        for st in (subtasks or [])[:limit]:
            title = (st.get("title") or "").strip()
            crit = (st.get("done_when") or "").strip() or title
            if not title:
                continue
            chk = []
            f, c, t = (st.get("check_file") or "").strip(), (st.get("check_contains") or "").strip(), \
                (st.get("test_command") or "").strip()
            if f and c:
                try:
                    chk.append({"kind": "assert", "spec": f"artifact:{safe_relpath(f)} contains {c}"})
                except WorkbenchError:
                    pass
            if t:
                chk.append({"kind": "test", "spec": t})
            key = (st.get("key") or title)[:24]
            if key in keys:
                key = f"{key}_{len(keys)}"
            specs.append({"title": title, "brief": st.get("brief", ""), "key": key,
                          "size": st.get("size") if st.get("size") in SIZES else None,
                          "deps": [k for k in st.get("after") or [] if k in keys],   # earlier siblings only
                          "acceptance": {"criteria": crit, "checks": chk, "level": "verified" if chk else "reviewed"}})
            keys.add(key)
        return specs

    # ------------------------------------------------------------------ roles
    def define_done(self, ctx):
        o, _ = self._call(ctx, "define what finished looks like", self._brief(ctx, False) +
                          "\n\nWrite this task's definition of done: one sentence, plus (if a file can show it) "
                          "a file and a short text it must contain, or a python test command (arguments to python3, "
                          "e.g. 'test_x.py'); leave those empty otherwise.", DONE)
        o = o or {}
        spec = self._specs(ctx, [{**o, "title": ctx["title"], "key": "root", "size": "m", "after": []}])
        return spec[0]["acceptance"] if spec else {"criteria": ctx["title"], "checks": [], "level": "reviewed"}

    def plan(self, ctx):
        can_split = ctx["depth"] + 1 <= ctx["max_depth"]
        o, _ = self._call(ctx, "planner", self._brief(ctx) + "\n\n" +
                          ("Decide: can ONE short reply finish this task and pass its checks? If yes, decision "
                           "'attempt' with your approach. If not, decision 'decompose' into 2-6 subtasks in the "
                           "order they must be done ('after' lists keys of earlier subtasks it needs). Each subtask "
                           "needs a definition of done, and where possible a check: a file it writes and a short "
                           "text that file must contain, or a python test command. " + self._size_hint(ctx)
                           if can_split else "This task cannot be split further. Decision 'attempt' with your "
                           "approach; subtasks empty."), PLAN)
        if o and o.get("decision") == "decompose" and can_split:
            specs = self._specs(ctx, o.get("subtasks"))
            if len(specs) >= 2:
                return {"decompose": specs, "reason": o.get("reason") or "planned split"}
        return {"attempt": (o or {}).get("approach") or "direct attempt"}

    def attempt(self, ctx, kind, approach):
        user = (self._brief(ctx) + f"\n\nDo this task now ({kind}). Approach: {approach}\n"
                "Put any file you produce in 'files' (relative paths; full content). Put a written result in "
                "'answer'. 'claim' is 'solved' only if you finished it; otherwise 'unsolved' and say why in "
                "'summary'.")
        k = self.samples
        if k == 1:
            o, _ = self._call(ctx, "worker", user, ATTEMPT, max_out=self.max_out * 2)
            return self._result(ctx, o)
        seeds = [1000 * (i + 1) + ctx["attempts"][-1]["n"] for i in range(k)]
        with ThreadPoolExecutor(max_workers=k) as pool:
            futs = [pool.submit(self._call, ctx, "worker", user, ATTEMPT, self.temperature, seeds[i], f"#{i}",
                                self.max_out * 2) for i in range(k)]
            cands = []
            for f in futs:
                try:
                    cands.append(f.result()[0])
                except LimitReached:
                    cands.append(None)
        return self._select(ctx, [self._result(ctx, o) for o in cands])

    def _result(self, ctx, o):
        if not isinstance(o, dict):
            return {"claim": "unsolved", "summary": "the reply was not valid JSON (cut off or malformed)",
                    "findings": [], "artifacts": {}}
        arts = {}
        for f in o.get("files") or []:
            try:
                arts[safe_relpath(f.get("path", ""))] = f.get("content", "")
            except WorkbenchError:
                continue
        ans = (o.get("answer") or "").strip()
        if ans:
            arts[f"answers/{ctx['task_id'][-12:]}.md"] = f"# {ctx['title']}\n\n{ans}\n"
        return {"claim": o.get("claim") if o.get("claim") in ("solved", "unsolved") else "unsolved",
                "summary": o.get("summary") or "", "findings": [x for x in o.get("findings") or [] if x][:6],
                "artifacts": arts, "answer": ans}

    def _select(self, ctx, cands):
        """The runtime picks among k candidates: most objective checks passed on a staged workspace, then the
        majority answer, then the first. Records how many candidates passed (the evidence for best-of-k)."""
        acc = ctx["acceptance"]
        ws = self.wb.workspace(ctx["run_id"])
        scores = []
        for c in cands:
            if c["claim"] != "solved":
                scores.append(-1)
                continue
            if not any(x["kind"] in checks.OBJECTIVE for x in acc["checks"]):
                scores.append(0)
                continue
            with tempfile.TemporaryDirectory(dir=self.stage_dir) as d:
                stage = Path(d) / "ws"
                shutil.copytree(ws, stage)
                for p, body in c["artifacts"].items():
                    (stage / p).parent.mkdir(parents=True, exist_ok=True)
                    (stage / p).write_text(body)
                res = checks.run_objective_dir(stage, acc)
            scores.append(sum(r["passed"] for r in res))
        keyf = lambda c: hashlib.sha256((norm_approach(c.get("answer", "")) + json.dumps(  # noqa: E731
            sorted(c["artifacts"].items()))).encode()).hexdigest()
        votes = Counter(keyf(c) for c, s in zip(cands, scores) if s >= 0)
        best = max(range(len(cands)), key=lambda i: (scores[i], votes.get(keyf(cands[i]), 0), -i))
        n_obj = sum(1 for x in acc["checks"] if x["kind"] in checks.OBJECTIVE)
        full = sum(1 for s in scores if n_obj and s == n_obj)
        report = (f"best-of-{len(cands)}: picked #{best}; {sum(s >= 0 for s in scores)} claimed solved"
                  + (f", {full} passed all {n_obj} objective check(s)" if n_obj else ", no objective check: majority vote"))
        self.selection.append((ctx["task_id"], {"k": len(cands), "picked": best, "scores": scores,
                                                "full_pass": full, "n_objective": n_obj}))
        try:
            self.wb.progress(ctx["run_id"], ctx["task_id"], report)
        except WorkbenchError:
            pass
        return cands[best]

    def evaluate(self, ctx, result, read):
        files = "\n".join(f"--- {p}\n{_short(b, SHOW_FILE_CHARS)}" for p, b in list(result["artifacts"].items())[:6])
        acc = ctx["acceptance"]
        o, _ = self._call(ctx, "independent reviewer", f"OVERALL GOAL: {ctx['goal']}\nTASK: {ctx['title']}\n"
                          f"Done when: {acc['criteria']}\n\nThe worker's result:\nSummary: {result['summary']}\n"
                          f"{files or '(no files)'}\n\nYou did not write this. Check it strictly against 'Done when'. "
                          "List concrete problems; passed is true only if there are none that matter.",
                          REVIEW, conv="#review")
        o = o or {"passed": False, "problems": ["the review reply was not valid JSON"], "verdict": "no review"}
        detail = o.get("verdict", "") + ("; problems: " + "; ".join(o["problems"][:4]) if o.get("problems") else "")
        return {"passed": bool(o.get("passed")), "evaluator": "model reviewer",
                "checks": [{"name": acc["criteria"][:200], "passed": bool(o.get("passed")), "detail": detail[:600],
                            "kind": "review"}]}

    def diagnose(self, ctx, result, ev):
        why = result.get("summary", "")
        if ev:
            why += "\nFailed checks: " + "; ".join(f"{c['name'][:80]}: {c['detail'][:120]}"
                                                    for c in ev["checks"] if not c["passed"])
        kinds = ("too_large: split into smaller subtasks | missing_knowledge: a research subtask first | "
                 "missing_information: only a person can answer (give the question) | implementation_difficulty: "
                 "isolate the part that fails into subtasks | failed_verification: (only when combining subtasks) "
                 "one subtask's result is wrong (child_title) | wrong_approach: same task, a genuinely different "
                 "approach (new_approach) | boundary: cannot be done here at all (information, physical, "
                 "permission, capability, impossible)")
        o, _ = self._call(ctx, "diagnoser", self._brief(ctx, False) + f"\n\nThe latest attempt failed: {why}\n\n"
                          f"Why? Pick one kind: {kinds}. Fill only the fields that kind needs; leave the others "
                          f"empty ('none' for boundary). {self._size_hint(ctx)}", DIAGNOSIS, conv="#diag")
        return self._valid_diagnosis(ctx, o or {})

    def _valid_diagnosis(self, ctx, o):
        """Turn the model's diagnosis into one the solver can carry out, or the nearest honest one."""
        k, expl = o.get("kind"), (o.get("explanation") or "").strip() or "no explanation given"
        can_split = ctx["depth"] + 1 <= ctx["max_depth"]
        last_kind = ctx["attempts"][-1]["kind"] if ctx["attempts"] else "solve"
        if k in ("too_large", "implementation_difficulty", "missing_knowledge"):
            specs = self._specs(ctx, o.get("subtasks"))
            if can_split and len(specs) >= (1 if k == "missing_knowledge" else 2):
                return {"kind": k, "explanation": expl, "specs": specs}
            k = "wrong_approach"
        if k == "failed_verification":
            kids = {c["title"]: c["task_id"] for c in ctx["children"] if c["state"] == "done"}
            if last_kind == "integrate" and o.get("child_title") in kids:
                return {"kind": k, "explanation": expl, "child": kids[o["child_title"]]}
            k = "wrong_approach"
        if k == "missing_information" and (o.get("question") or "").strip():
            return {"kind": k, "explanation": expl, "question": o["question"].strip()}
        if k == "boundary":
            b = o.get("boundary") if o.get("boundary") in BOUNDARIES else "capability"
            return {"kind": "boundary", "boundary": b, "explanation": expl}
        new = (o.get("new_approach") or "").strip()
        tried = {norm_approach(x) for x in ctx["failed_approaches"] + [ctx["attempts"][-1]["approach"]]}
        if new and norm_approach(new) not in tried and ctx["attempts_left"] > 0:
            return {"kind": "wrong_approach", "explanation": expl, "approach": new}
        return {"kind": "boundary", "boundary": "capability",
                "explanation": f"no different approach or valid split found ({expl})"}

    def on_failed(self, ctx, failed):
        o, _ = self._call(ctx, "coordinator", self._brief(ctx, False) +
                          f"\n\nA piece this task needed failed: '{failed['title']}': {failed['error'] or failed['cancel_reason']}."
                          "\nDecide: 'replace' it with different subtasks that reach the same end another way, "
                          "'drop' it if this task can be finished without it, or 'fail' this task too.",
                          ON_FAILED, conv="#coord")
        o = o or {}
        if o.get("decision") == "replace":
            specs = self._specs(ctx, o.get("subtasks"), limit=3)
            if specs:
                return {"replace": specs, "reason": o.get("reason") or "replaced"}
        if o.get("decision") == "drop":
            return {"drop": True, "reason": o.get("reason") or "not needed"}
        return {"fail": f"needed '{failed['title']}', which failed: {failed['error'] or failed['cancel_reason']}"}

    def answer(self, ctx, question):
        return None    # only a person answers (wb.py answer RUN TASK "...")
