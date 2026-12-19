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
from brain import REVIEW, S, SYSTEM, BonsaiBrain, _short, prompt_sha256  # noqa: E402
from journal import LimitReached, safe_relpath  # noqa: E402
from corpus import parse_scope, scope_str  # noqa: E402
from rtools import TaskTools  # noqa: E402

RESEARCH_KINDS = ["fact", "estimate", "guess"]
BOOK_KINDS = ["stated", "inferred", "interpretation", "unknown"]
SOURCE = {"type": "object", "properties": {"chunk": S(20), "quote": S(300)}, "required": ["chunk", "quote"]}


def research_schema(kinds):
    claim = {"type": "object", "properties": {
        "text": S(300), "kind": {"enum": list(kinds)}, "chunk": S(20), "quote": S(300),
        "sources": {"type": "array", "items": SOURCE, "maxItems": 3}, "calc": S(160), "value": S(40)},
        "required": ["text", "kind", "chunk", "quote", "sources", "calc", "value"]}
    return {"type": "object", "properties": {
        "summary": S(400), "claim": {"enum": ["solved", "unsolved"]}, "answer": S(2500),
        "claims": {"type": "array", "items": claim, "maxItems": 10}},
        "required": ["summary", "claim", "answer", "claims"]}


RESEARCH = research_schema(RESEARCH_KINDS)
BOOK = research_schema(BOOK_KINDS)

RESEARCH_SYSTEM = (
    "You are one step of a research system that runs on a small local model. You work on ONE task. Use the tools to "
    "find evidence in the project's documents: doc_search finds passages, doc_read shows a passage's exact text, "
    "calculate does arithmetic exactly. Do not answer from memory when the documents can say it. Call one or two "
    "tools at a time. When you have enough evidence, or the documents do not contain it, reply in plain words "
    "without a tool call.")

FINAL = (
    "Now give your result as JSON. 'answer': the answer to this task in a few sentences. 'claims': up to 8 separate "
    "findings the answer rests on. Write each claim's fields in this order: text, kind, chunk, quote, sources, calc, "
    "value. 'text' is the finding in one sentence; 'kind' is 'fact' (stated in a document), 'estimate' (worked out "
    "from facts) or 'guess' (neither); 'chunk' is the id of the passage you read it in (like D3:7) and 'quote' is "
    "a short phrase copied EXACTLY from that passage's text (at least four words, no changes); 'calc' is an "
    "arithmetic expression that produces an estimate's number and 'value' that number. An estimate cites the "
    "passages its input numbers come from ('chunk'/'quote', more in 'sources'); its calc uses only those numbers "
    "and unit constants. Leave unused fields empty. "
    "'claim' is 'solved' if the answer is complete, else 'unsolved' and say what is missing in 'summary'.")

FINAL_BOOK = (
    "Now give your result as JSON. 'answer': the answer to this task in a few sentences. 'claims': up to 8 separate "
    "findings the answer rests on. Write each claim's fields in this order: text, kind, chunk, quote, sources, calc, "
    "value. 'text' is the finding in one sentence; 'kind' is one of:\n"
    "- 'stated': the book says it. Give 'chunk' (the passage id, like D1:57) and 'quote' (words copied EXACTLY "
    "from that passage, at least four words).\n"
    "- 'inferred': it follows from two or more passages. Give the first in 'chunk' and 'quote', and the others in "
    "'sources' as {chunk, quote}.\n"
    "- 'interpretation': your reading of what the book means. Cite the passage it rests on.\n"
    "- 'unknown': the book does not say. This is a good answer when it is true, and needs no passage.\n"
    "What a character believes or suspects is not what happens: say 'X believes...' when only X's view supports it. "
    "Leave 'calc' and 'value' empty. 'claim' is 'solved' if the answer is complete, else 'unsolved' and say what "
    "is missing in 'summary'.")

CLAIMS_RX = re.compile(C.SPEC_RX)


def claims_path(acceptance):
    for c in (acceptance or {}).get("checks", []):
        m = CLAIMS_RX.fullmatch(c["spec"].strip()) if c["kind"] == "assert" else None
        if m:
            return m.group(1)
    return None


def cites_spec(path, scope=None):
    sc = scope_str(scope)
    return f"artifact:{path} cites-sources" + (f" {sc}" if sc else "")


def research_acceptance(criteria, key="root", scope=None):
    return {"criteria": criteria, "checks": [{"kind": "assert", "spec": cites_spec(f"claims/{key}.json", scope)}],
            "level": "verified"}


class ResearchBrain(BonsaiBrain):
    def __init__(self, wb, client, project, samples=1, temperature=0.7, max_out=1536, max_steps=6,
                 tool_chars=2400, log=None, scope=None, book=False):
        """scope: a reading position (corpus.parse_scope) every search, read and citation of the run is held to.
        book: claims use the book kinds (stated / inferred / interpretation / unknown)."""
        super().__init__(wb, client, samples=samples, temperature=temperature, max_out=max_out, log=log)
        self.project, self.max_steps, self.tool_chars = project, max_steps, tool_chars
        self.scope, self.book = parse_scope(scope), bool(book)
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
        if self.scope:
            sc = self.scope
            lines.append("Reading position: " + (f"you have read up to chapter {sc['upto']}; later chapters are hidden "
                                                 "and must not be used. " if sc.get("upto") is not None else "")
                         + ("The book's apparatus (cast list, notes, timeline) is hidden." if sc.get("narrative") else ""))
        mem = [] if self.scope else self.project.memory.recall(" ".join([ctx["title"], ctx["goal"]])[:300], k=4)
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
                s["acceptance"]["checks"] = [{"kind": "assert", "spec": cites_spec(path, self.scope)}]
                s["acceptance"]["level"] = "verified"
        return specs

    def define_done(self, ctx):
        return research_acceptance(ctx["title"], scope=self.scope)

    # ------------------------------------------------------------------ the worker
    def attempt(self, ctx, kind, approach):
        path = claims_path(ctx["acceptance"])
        if not path:
            return super().attempt(ctx, kind, approach)
        tt = TaskTools(self.project, ctx["run_id"], ctx["task_id"], scope=self.scope)
        user = (self._brief(ctx) + f"\n\nDo this task now ({kind}). Approach: {approach}\n"
                + ("Its subtasks are done: build on their results above, and check anything you rely on.\n"
                   if kind == "integrate" else "")
                + "Start by searching the documents.")
        msgs = [{"role": "system", "content": RESEARCH_SYSTEM}, {"role": "user", "content": user}]
        steps, calls = 0, 0
        for steps in range(1, self.max_steps + 1):
            text, u = self._chat(ctx, "researcher", msgs, None, tt.specs(), "#r", keep=True)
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
        msgs.append({"role": "user", "content": FINAL_BOOK if self.book else FINAL})
        text, u = self._chat(ctx, "researcher (result)", msgs, BOOK if self.book else RESEARCH, None, "#r", keep=False)
        try:
            o = json.loads(text)
        except (TypeError, ValueError):
            o = None
        res = self._research_result(ctx, o, path)
        res["summary"] = (res["summary"] + f" [{steps} step(s), {calls} tool call(s)]").strip()
        return res

    def evaluate(self, ctx, result, read):
        """The independent review of a research result. It sees what it needs to judge support: each claim with the
        runtime check's verdict and the text of the passages it cites (document, section, words around the quote), not
        the raw claims JSON (shown cut, which reviewers read as malformed). Its verdict still decides with the checks."""
        path = claims_path(ctx["acceptance"])
        if not path:
            return super().evaluate(ctx, result, read)
        try:
            cl = json.loads(read(path))
        except Exception:   # noqa: BLE001 - no claims file: the plain review
            return super().evaluate(ctx, result, read)
        res, _ = C.check(self.project.corpus, cl, scope=self.scope)
        cor = self.project.corpus
        lines = []
        for r in res[:8]:
            lines.append(f"Claim {r['i'] + 1} ({r['kind']}): {r['text']}\n  Runtime check: {r['status']}"
                         + (f" ({'; '.join(r['problems'])[:200]})" if r["problems"] else ""))
            for ch in (r["chunks_ok"] or ([r["chunk"]] if r["chunk"] else []))[:2]:
                c = cor.chunk(ch)
                if not c:
                    continue
                q = (r["quote"] or "").strip()
                k = c["text"].lower().find(q.lower()[:40]) if q else -1
                lo = max(0, (k if k >= 0 else 0) - 500)
                lines.append(f"  Passage {ch} from {c['name']}" + (f" ({c['where']})" if c.get("where") else "")
                             + f", section '{c['heading'][:120]}':\n  \"{c['text'][lo:lo + 1100].strip()}\"")
        acc = ctx["acceptance"]
        o, _ = self._call(ctx, "independent reviewer",
                          f"OVERALL GOAL: {ctx['goal']}\nTASK: {ctx['title']}\nDone when: {acc['criteria']}\n\n"
                          f"The worker's answer: {result.get('answer') or result['summary']}\n\n" + "\n".join(lines)
                          + "\n\nYou did not write this. The runtime has already checked that every quote is really in "
                          "its passage. Judge only two things: (1) does the answer address the task, and (2) does each "
                          "passage, read with its document name and section heading, support its claim? A passage "
                          "supports a claim when a careful reader of that document would accept it, even in other "
                          "words; do not demand that it repeats the task's wording. Do not judge formatting. List "
                          "concrete problems; passed is true only if there are none that matter.",
                          REVIEW, conv="#review")
        o = o or {"passed": False, "problems": ["the review reply was not valid JSON"], "verdict": "no review"}
        detail = o.get("verdict", "") + ("; problems: " + "; ".join(o["problems"][:4]) if o.get("problems") else "")
        return {"passed": bool(o.get("passed")), "evaluator": "model reviewer (with cited passages)",
                "checks": [{"name": acc["criteria"][:200], "passed": bool(o.get("passed")), "detail": detail[:600],
                            "kind": "review"}]}

    def _chat(self, ctx, role, msgs, schema, tools, conv, keep=True):
        """One request in the tool loop, journaled like every other model call (and charged to the task)."""
        b = self.wb.budget(ctx["run_id"], ctx["task_id"])
        cap = min(self.max_out, b["tokens_left"])
        if b["exhausted"] or cap < 64:
            raise LimitReached("max_task_tokens" if b["tokens_left"] < 64 else b["exhausted"][0], "exhausted", cap)
        meta = self.wb.request_metadata(ctx["task_id"])
        # one conversation for the whole tool loop (each step extends the last one, so the engine continues the
        # same agent state); the last call gives it up so it does not hold a slot from the next background request
        meta["conversation"] = (ctx["task_id"] + conv)[:128]
        meta["keep"] = keep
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
                "findings": [{"text": c["text"], "kind": "fact" if c.get("kind") in ("fact", "stated") else "claim",
                              "refs": [c["chunk"]] if c.get("chunk") else []} for c in cl[:6]]}


# keep SYSTEM importable for callers that build their own prompts
__all__ = ["ResearchBrain", "research_acceptance", "claims_path", "SYSTEM"]
