"""The research path of the Workbench brain (RW1): tasks that must cite the project's documents.

A research task is one whose definition of done carries `artifact:claims/<key>.json cites-sources` (claims.py). For
it, the worker is a short tool loop instead of one JSON reply:

    1. up to max_steps turns with native tool calls (the model's own chat-template format, which the tool-use study
       found far more reliable for small models than JSON-encoded calls); every call goes through the PR 39 runtime
       (rtools.TaskTools) and is journaled as a tool_call
    2. one final structured reply (JSON schema): summary, answer and claims, each claim with its kind and its
       evidence (chunk + exact quote, or a calculation)

The runtime then checks the claims (claims.py) as an objective check; the model never marks its own sources as
checked. Everything else (planning, review, diagnosis, failed-dependency decisions) is the stage 2 BonsaiBrain
unchanged, and a task with a test command (code) still takes the ordinary attempt.

Settings that are measured, not invented: samples (k) per task kind come from the capability study (Track 1:
several samples pay only where a code checker chooses; RW1 default k = 1); tools per kind likewise (the system arm
found the Python tool hurts instruction-following tasks), so python_run is not visible by default and has to be
found.
"""
from __future__ import annotations

import json
import re
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tooluse"))
from bench import parse_native  # noqa: E402  (the tool-use study's parser: tool_calls or <tool_call> blocks)

import claims as C  # noqa: E402
from brain import S, SYSTEM, BonsaiBrain, _short, prompt_sha256  # noqa: E402
from journal import LimitReached, safe_relpath  # noqa: E402
from rtools import TaskTools  # noqa: E402

CLAIM = {"type": "object", "properties": {
    "text": S(300), "kind": {"enum": list(C.KINDS)}, "chunk": S(20), "quote": S(300), "calc": S(160), "value": S(40)},
    "required": ["text", "kind", "chunk", "quote", "calc", "value"]}
RESEARCH = {"type": "object", "properties": {
    "summary": S(400), "claim": {"enum": ["solved", "unsolved"]}, "answer": S(2500),
    "claims": {"type": "array", "items": CLAIM, "maxItems": 10}},
    "required": ["summary", "claim", "answer", "claims"]}

RESEARCH_SYSTEM = (
    "You are one step of a research system that runs on a small local model. You work on ONE task. Use the tools to "
    "find evidence in the project's documents: doc_search finds passages, doc_read shows a passage's exact text, "
    "calculate does arithmetic exactly. Do not answer from memory when the documents can say it. Call one or two "
    "tools at a time. When you have enough evidence, or the documents do not contain it, reply in plain words "
    "without a tool call.")

FINAL = (
    "Now give your result as JSON. 'answer': the answer to this task in a few sentences. 'claims': up to 8 separate "
    "findings the answer rests on. For each claim: 'kind' is 'fact' (stated in a document), 'estimate' (worked out "
    "from facts) or 'guess' (neither); 'chunk' is the id of the passage you read it in (like D3:7) and 'quote' is "
    "a short phrase copied EXACTLY from that passage's text (at least four words, no changes); 'calc' is an "
    "arithmetic expression that produces an estimate's number and 'value' that number; leave unused fields empty. "
    "'claim' is 'solved' if the answer is complete, else 'unsolved' and say what is missing in 'summary'.")

CLAIMS_RX = re.compile(C.SPEC_RX)


def claims_path(acceptance):
    for c in (acceptance or {}).get("checks", []):
        m = CLAIMS_RX.fullmatch(c["spec"].strip()) if c["kind"] == "assert" else None
        if m:
            return m.group(1)
    return None


def research_acceptance(criteria, key="root"):
    return {"criteria": criteria, "checks": [{"kind": "assert", "spec": f"artifact:claims/{key}.json cites-sources"}],
            "level": "verified"}


class ResearchBrain(BonsaiBrain):
    def __init__(self, wb, client, project, samples=1, temperature=0.7, max_out=1536, max_steps=6,
                 tool_chars=2400, log=None):
        super().__init__(wb, client, samples=samples, temperature=temperature, max_out=max_out, log=log)
        self.project, self.max_steps, self.tool_chars = project, max_steps, tool_chars
        self.workload = "research"
        self.stage_dir = str(project.folder / "stage")
        Path(self.stage_dir).mkdir(exist_ok=True)
        C.install()

    # ------------------------------------------------------------------ what every task sees
    def _brief(self, ctx, with_files=True):
        out = super()._brief(ctx, with_files)
        docs = [d for d in self.project.corpus.docs() if d["status"] == "ingested"]
        lines = [f"Project documents ({len(docs)}): " + ", ".join(f"{d['doc_id']} {d['name']}" for d in docs[:30])
                 + (" ..." if len(docs) > 30 else "")]
        mem = self.project.memory.recall(" ".join([ctx["title"], ctx["goal"]])[:300], k=4)
        for m in mem:
            lines.append(f"Project memory ({m['type']}): {_short(m['text'], 240)}")
        return out + "\n" + "\n".join(lines)

    def _specs(self, ctx, subtasks, limit=6):
        """Subtasks without a runnable test must cite sources: their definition of done gets the claims check."""
        specs = super()._specs(ctx, subtasks, limit)
        research_run = claims_path(self.wb.task(self._root(ctx))["acceptance"]) is not None
        for s in specs:
            if research_run or not any(c["kind"] == "test" for c in s["acceptance"]["checks"]):
                # in a research run a planner's "test command" is not a program in the workspace (the stand-in
                # model wrote calls like calculate_x(85.6, 123)); evidence is the claims check
                key = re.sub(r"[^a-z0-9_]+", "_", s["key"].lower()).strip("_")[:20] or "part"
                path = f"claims/{key}_{uuid.uuid4().hex[:4]}.json"
                s["acceptance"]["checks"] = [{"kind": "assert", "spec": f"artifact:{path} cites-sources"}]
                s["acceptance"]["level"] = "verified"
        return specs

    def define_done(self, ctx):
        return research_acceptance(ctx["title"])

    # ------------------------------------------------------------------ the worker
    def attempt(self, ctx, kind, approach):
        path = claims_path(ctx["acceptance"])
        if not path:
            return super().attempt(ctx, kind, approach)
        tt = TaskTools(self.project, ctx["run_id"], ctx["task_id"])
        user = (self._brief(ctx) + f"\n\nDo this task now ({kind}). Approach: {approach}\n"
                + ("Its subtasks are done: build on their results above, and check anything you rely on.\n"
                   if kind == "integrate" else "")
                + "Start by searching the documents.")
        msgs = [{"role": "system", "content": RESEARCH_SYSTEM}, {"role": "user", "content": user}]
        steps, calls = 0, 0
        for steps in range(1, self.max_steps + 1):
            text, u = self._chat(ctx, "researcher", msgs, None, tt.specs(), f"#r{steps}")
            act, _err = parse_native(text, u.get("tool_calls"), tt.registry.tools)
            if not act or not act["calls"]:
                msgs.append({"role": "assistant", "content": (act or {}).get("text") or text or "(no reply)"})
                break
            cl = act["calls"][:3]
            msgs.append({"role": "assistant", "content": act.get("text") or "", "tool_calls": [
                {"id": f"call_{steps}_{i}", "type": "function",
                 "function": {"name": c["tool"], "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                for i, c in enumerate(cl)]})
            for i, c in enumerate(cl):
                res, _ = tt.call(c["tool"], c["args"], raw=c.get("raw"))
                calls += 1
                msgs.append({"role": "tool", "tool_call_id": f"call_{steps}_{i}",
                             "content": _short(json.dumps(res, ensure_ascii=False), self.tool_chars)})
        msgs.append({"role": "user", "content": FINAL})
        text, u = self._chat(ctx, "researcher (result)", msgs, RESEARCH, None, "#final")
        try:
            o = json.loads(text)
        except (TypeError, ValueError):
            o = None
        res = self._research_result(ctx, o, path)
        res["summary"] = (res["summary"] + f" [{steps} step(s), {calls} tool call(s)]").strip()
        return res

    def _chat(self, ctx, role, msgs, schema, tools, conv):
        """One request in the tool loop, journaled like every other model call (and charged to the task)."""
        b = self.wb.budget(ctx["run_id"], ctx["task_id"])
        cap = min(self.max_out, b["tokens_left"])
        if b["exhausted"] or cap < 64:
            raise LimitReached("max_task_tokens" if b["tokens_left"] < 64 else b["exhausted"][0], "exhausted", cap)
        meta = self.wb.request_metadata(ctx["task_id"])
        meta["conversation"] = (ctx["task_id"] + conv)[:128]
        text, u = self.client.chat(msgs, schema, cap, temperature=0.0, seed=1, metadata=meta, tools=tools)
        self.wb.record_model_call(ctx["run_id"], ctx["task_id"], meta["request_id"], u["prompt_tokens"],
                                  u["completion_tokens"], u["finish_reason"], u["ms"],
                                  prompt_sha256=prompt_sha256(msgs, schema, tools), role=role,
                                  workload=self.workload)
        return text or "", u

    def _research_result(self, ctx, o, path):
        if not isinstance(o, dict):
            return {"claim": "unsolved", "summary": "the result reply was not valid JSON (cut off or malformed)",
                    "findings": [], "artifacts": {}}
        cl = [c for c in (o.get("claims") or []) if isinstance(c, dict) and (c.get("text") or "").strip()][:10]
        ans = (o.get("answer") or "").strip()
        arts = {safe_relpath(path): json.dumps(cl, indent=1, ensure_ascii=False)}
        if ans:
            body = f"# {ctx['title']}\n\n{ans}\n\n## Claims\n\n" + "\n".join(
                f"- ({c.get('kind')}) {c.get('text')}" + (f" [{c['chunk']}: \"{c.get('quote', '')}\"]"
                                                          if c.get("chunk") else "")
                + (f" [calc: {c['calc']} = {c.get('value', '')}]" if c.get("calc") else "") for c in cl)
            arts[f"answers/{ctx['task_id'][-12:]}.md"] = body + "\n"
        return {"claim": o.get("claim") if o.get("claim") in ("solved", "unsolved") else "unsolved",
                "summary": o.get("summary") or "", "answer": ans, "artifacts": arts,
                "findings": [{"text": c["text"], "kind": "claim" if c.get("kind") != "fact" else "fact",
                              "refs": [c["chunk"]] if c.get("chunk") else []} for c in cl[:6]]}


# keep SYSTEM importable for callers that build their own prompts
__all__ = ["ResearchBrain", "research_acceptance", "claims_path", "SYSTEM"]
