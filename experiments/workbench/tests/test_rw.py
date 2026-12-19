"""Research Workbench (RW1) tests: corpus, claims, tools, the research path, resume, dispatcher, API, diagnostics.
No model: a fake OpenAI-style client answers by role. CPU only, a few seconds."""
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
warnings.simplefilter("ignore", ResourceWarning)

import claims as C  # noqa: E402
import diag  # noqa: E402
import rw as RWM  # noqa: E402
import rwapi  # noqa: E402
import rwreport  # noqa: E402
from corpus import Corpus, chunk_text  # noqa: E402
from project import RW  # noqa: E402
from research import RESEARCH, ResearchBrain, research_acceptance  # noqa: E402
from rtools import TaskTools, safe_eval  # noqa: E402
from solver import Solver  # noqa: E402

DOC_A = """# Engine results

The no-CUDA engine decodes Bonsai-2-9B at 57.1 tok/s on the GTX 1060.

llama.cpp CUDA reaches 29.5 tok/s with the same file.
"""
DOC_B = """# Memory notes

Sixteen private 64K contexts would need 32 GiB of K/V, which does not fit.
"""
QUOTE_A = "decodes Bonsai-2-9B at 57.1 tok/s"
QUOTE_B = "llama.cpp CUDA reaches 29.5 tok/s"


class FakeClient:
    """Plans 'attempt', researches with one search + one read, then answers with the given claims."""

    def __init__(self, claims=None, plan=None, review=True, finish="stop", fail_on=None):
        self.claims = claims if claims is not None else [
            {"text": "The engine decodes the 9B at 57.1 tok/s", "kind": "fact", "chunk": "D1:1", "quote": QUOTE_A,
             "calc": "", "value": ""},
            {"text": "It is 1.94x llama.cpp", "kind": "estimate", "chunk": "D1:1", "quote": QUOTE_B,
             "calc": "57.1/29.5", "value": "1.94"}]
        self.plan, self.review, self.finish, self.fail_on = plan, review, finish, fail_on
        self.calls, self.lock = [], threading.Lock()

    def chat(self, messages, schema, max_tokens, temperature=0.0, seed=1, metadata=None, tools=None):
        with self.lock:
            self.calls.append({"schema": schema, "tools": bool(tools), "n": len(messages), "meta": dict(metadata or {}),
                               "system": messages[0]["content"], "user": messages[-1].get("content") or ""})
        u = {"prompt_tokens": 100, "completion_tokens": 20, "finish_reason": self.finish, "ms": 5, "tool_calls": None}
        sysmsg = messages[0]["content"]
        if self.fail_on and self.fail_on in sysmsg + json.dumps(schema or {}):
            raise ConnectionError("engine went away")
        if tools:   # research loop
            n_tool = sum(1 for m in messages if m["role"] == "tool")
            if n_tool == 0:
                u["tool_calls"] = [{"function": {"name": "doc_search", "arguments": json.dumps({"query": "9B tok/s"})}}]
                return "", u
            if n_tool == 1:
                u["tool_calls"] = [{"function": {"name": "doc_read", "arguments": json.dumps({"chunk": "D1:1"})}}]
                return "", u
            return "I have the numbers.", u
        if schema is RESEARCH:
            return json.dumps({"summary": "found it", "claim": "solved", "answer": "57.1 tok/s, 1.94x llama.cpp.",
                               "claims": self.claims}), u
        role = sysmsg.split("Your role now: ")[-1].rstrip(".")
        if role == "planner":
            return json.dumps(self.plan or {"decision": "attempt", "reason": "small", "approach": "search the docs",
                                             "subtasks": []}), u
        if role == "independent reviewer":
            return json.dumps({"problems": [], "verdict": "ok", "passed": self.review}), u
        if role == "diagnoser":
            return json.dumps({"kind": "boundary", "explanation": "cannot", "boundary": "information",
                               "child_title": "", "question": "", "new_approach": "", "subtasks": []}), u
        if role == "coordinator":
            return json.dumps({"decision": "fail", "reason": "x", "subtasks": []}), u
        return json.dumps({}), u


def make_rw():
    d = Path(tempfile.mkdtemp())
    rw = RW(d / "rw")
    p = rw.create_project("alpha")
    for name, body in (("engine.md", DOC_A), ("memory.md", DOC_B)):
        f = d / name
        f.write_text(body)
        p.corpus.add_file(f)
    return rw, p, d


class TestCorpus(unittest.TestCase):
    def test_chunks_cover_text_and_headings(self):
        t = "# A\n\npara one\n\n## B\n\npara two\n"
        ch = chunk_text(t)
        self.assertEqual([h for h, _, _ in ch], ["A", "A > B"])
        self.assertIn("para two", t[ch[1][1]:ch[1][2]])

    def test_search_quote_check_and_unchanged_reingest(self):
        rw, p, d = make_rw()
        hits = p.corpus.search("Bonsai 9B tok/s")
        self.assertEqual(hits[0]["chunk_id"], "D1:1")
        self.assertTrue(p.corpus.check_quote("D1:1", QUOTE_A)[0])
        self.assertTrue(p.corpus.check_quote("D1:1", "  DECODES bonsai-2-9b at 57.1   tok/s ")[0])
        self.assertFalse(p.corpus.check_quote("D1:1", "decodes Bonsai-2-9B at 75.1 tok/s")[0])
        self.assertFalse(p.corpus.check_quote("D2:1", QUOTE_A)[0])
        self.assertFalse(p.corpus.check_quote("D1:1", "57.1")[0])         # too short to prove anything
        self.assertTrue(p.corpus.check_quote("D1:1", "57.1 tok/s")[0])    # a number with its unit is enough
        # a real quote does not carry a claim about something else: its numbers must be in the source
        self.assertEqual(p.corpus.numbers_missing("D1:1", "The engine decodes the 9B at 57.1 tok/s"), [])
        self.assertEqual(p.corpus.numbers_missing("D1:1", "On an RTX 4090 it decodes at 57.1 tok/s"), ["4090"])
        self.assertEqual(p.corpus.numbers_missing("D1:1", "It decodes at 75.1 tok/s"), ["75.1"])
        r = p.corpus.add_file(d / "engine.md")
        self.assertEqual(r["status"], "unchanged")
        self.assertEqual(sum(x["outcome"] == "unchanged" for x in p.corpus.ingest_log()), 1)

    def test_same_file_name_in_two_folders_stays_two_documents(self):
        rw, p, d = make_rw()
        for sub, body in (("a", "# A\n\nalpha results 1.0\n"), ("b", "# B\n\nbeta results 2.0\n")):
            (d / sub).mkdir()
            (d / sub / "RESULTS.md").write_text(body)
        for sub in ("a", "b"):
            r = p.corpus.add_path(d / sub / "RESULTS.md", base=d)
            self.assertEqual(r[0]["status"], "ingested")
        names = {x["name"] for x in p.corpus.docs()}
        self.assertTrue({"a/RESULTS.md", "b/RESULTS.md"} <= names, names)

    def test_changed_document_is_a_new_version_and_old_citations_keep_their_text(self):
        rw, p, d = make_rw()
        f = d / "engine.md"
        old_text = p.corpus.chunk("D1:1")["text"]
        f.write_text(DOC_A.replace("57.1", "61.4"))
        r = p.corpus.add_file(f)
        self.assertEqual(r["status"], "ingested")
        self.assertNotEqual(r["doc_id"], "D1")
        self.assertEqual((r["version"], r["supersedes"]), (2, "D1"))
        self.assertEqual(p.corpus.chunk("D1:1")["text"], old_text)          # the cited text is unchanged
        ok, why = p.corpus.check_quote("D1:1", QUOTE_A)
        self.assertTrue(ok)
        self.assertIn("superseded by " + r["doc_id"], why)
        self.assertTrue(p.corpus.check_quote(f"{r['doc_id']}:1", "decodes Bonsai-2-9B at 61.4 tok/s")[0])
        self.assertEqual({h["chunk_id"].split(":")[0] for h in p.corpus.search("Bonsai 9B tok/s", k=5)} & {"D1"}, set())
        files = sorted(x.name for x in (p.corpus.root / "docs").iterdir() if x.name.endswith("engine.md"))
        self.assertEqual(len(files), 2)                                       # both originals kept
        cur = [x for x in p.corpus.docs() if x["name"] == "engine.md"]
        self.assertEqual(sorted((x["doc_id"], x["status"]) for x in cur),
                         sorted([("D1", "superseded"), (r["doc_id"], "ingested")]))

    def test_oversized_file_is_refused_before_reading(self):
        import corpus as CM
        rw, p, d = make_rw()
        f = d / "big.md"
        f.write_text("x" * 2000)
        old = CM.MAX_FILE_BYTES
        CM.MAX_FILE_BYTES = 1000
        try:
            with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("read before the size check")):
                r = p.corpus.add_file(f)
        finally:
            CM.MAX_FILE_BYTES = old
        self.assertEqual(r["status"], "too_large")

    def test_pdf_without_pdftotext_is_recorded_not_dropped(self):
        rw, p, d = make_rw()
        f = d / "x.pdf"
        f.write_bytes(b"%PDF-1.4 not really")
        r = p.corpus.add_file(f)
        self.assertIn(r["status"], ("ingested", "skipped"))
        self.assertTrue(any(x["name"] == "x.pdf" for x in p.corpus.docs()))


class TestBook(unittest.TestCase):
    """A book through the ingestion service: chapter locations, the reading-position scope, the book claim kinds."""

    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ingest" / "tests"))
        from test_ingest import make_docx
        self.rw, self.p, d = make_rw()
        make_docx(d / "book.docx")
        r = self.p.corpus.add_file(d / "book.docx")
        self.assertEqual(r["status"], "ingested")
        self.doc = r["doc_id"]

    def test_locations_and_scope(self):
        c = self.p.corpus
        hit = c.search("Antony Lupercalia", k=1)[0]
        self.assertEqual(hit["where"], "Ch 2, ¶1")
        self.assertEqual(c.search("Antony Lupercalia", k=3, scope="upto=1"), [])
        self.assertTrue(c.check_quote(hit["chunk_id"], "Antony liked the Lupercalia")[0])
        ok, why = c.check_quote(hit["chunk_id"], "Antony liked the Lupercalia", scope="upto=1")
        self.assertFalse(ok)
        self.assertIn("beyond the reading position", why)
        cast = c.search("Brutus praetor", k=1)[0]
        self.assertIn("not part of the story", cast["where"])
        self.assertEqual(c.search("Brutus praetor", k=1, scope="narrative"), [])
        self.assertTrue((self.p.corpus.root / "docs" / f"{self.doc}.canon.json").exists())

    def test_a_quote_cannot_run_into_a_hidden_chapter(self):
        c = self.p.corpus
        q = "a map of Rome] Chapter 2: Lupercalia Antony liked the Lupercalia"   # end of ch 1 + start of ch 2
        self.assertTrue(c.check_quote(f"{self.doc}:3", q)[0])
        ok, why = c.check_quote(f"{self.doc}:3", q, scope="upto=1")
        self.assertFalse(ok, why)
        self.assertTrue(c.check_quote(f"{self.doc}:3", "Cassius smiled with his teeth", scope="upto=1")[0])

    def test_book_claim_kinds(self):
        c = self.p.corpus
        ch1 = c.search("Cassius smiled teeth", k=1)[0]["chunk_id"]
        ch2 = c.search("Antony Lupercalia", k=1)[0]["chunk_id"]
        claims = [
            {"text": "Cassius smiled with his teeth.", "kind": "stated", "chunk": ch1,
             "quote": "Cassius smiled with his teeth"},
            {"text": "Cassius smiles before Antony's Lupercalia.", "kind": "inferred", "chunk": ch1,
             "quote": "Cassius smiled with his teeth", "sources": [{"chunk": ch2, "quote": "Antony liked the Lupercalia"}]},
            {"text": "The smile hides his anger.", "kind": "interpretation", "chunk": ch1,
             "quote": "smiled with his teeth"},
            {"text": "The book does not say how old Cassius is.", "kind": "unknown"},
            {"text": "Cassius smiles at Antony.", "kind": "inferred", "chunk": ch1, "quote": "Cassius smiled with his teeth"},
        ]
        res, s = C.check(c, claims)
        self.assertEqual([r["status"] for r in res], ["supported", "supported", "supported", "unknown", "unsupported"])
        self.assertIn("needs 2 checked passages", res[4]["problems"][-1])
        self.assertFalse(s["passed"])
        res, s = C.check(c, claims[:4], scope="upto=1")      # chapter 2 is beyond the reading position
        self.assertEqual(res[1]["status"], "unsupported")
        res, s = C.check(c, [claims[3]])
        self.assertTrue(s["passed"])                       # an honest "the book does not say" passes


class TestClaims(unittest.TestCase):
    def test_labels(self):
        rw, p, _ = make_rw()
        res, s = C.check(p.corpus, [
            {"text": "a", "kind": "fact", "chunk": "D1:1", "quote": QUOTE_A},
            {"text": "b", "kind": "fact", "chunk": "D1:1", "quote": "made up words that are not there"},
            {"text": "c", "kind": "estimate", "chunk": "D1:1", "quote": QUOTE_B, "calc": "57.1/29.5", "value": "1.94"},
            {"text": "d", "kind": "estimate", "chunk": "D1:1", "quote": QUOTE_B, "calc": "57.1/29.5", "value": "2.5"},
            {"text": "e", "kind": "guess"},
            {"text": "f", "kind": "fact", "calc": "1+1", "value": "2"}])
        self.assertEqual([r["status"] for r in res],
                         ["supported", "unsupported", "supported", "unsupported", "guess", "unsupported"])

    def test_calculation_must_be_tied_to_the_claim(self):
        rw, p, _ = make_rw()
        res, s = C.check(p.corpus, [
            # a valid sum with no cited inputs
            {"text": "It is 1.94x", "kind": "estimate", "calc": "57.1/29.5", "value": "1.94"},
            # cited passage, but an input that is not in it
            {"text": "It is 26x", "kind": "estimate", "chunk": "D1:1", "quote": QUOTE_B, "calc": "57.1/2.2",
             "value": "25.95"},
            # inputs sourced and the sum right, but the claim states another number
            {"text": "It is 3.1x llama.cpp", "kind": "estimate", "chunk": "D1:1", "quote": QUOTE_B,
             "calc": "57.1/29.5", "value": "1.94"},
            # unit constants are fine: percent faster
            {"text": "It is 93.6% faster", "kind": "estimate", "chunk": "D1:1", "quote": QUOTE_B,
             "calc": "(57.1-29.5)/29.5*100", "value": "93.6"}])
        self.assertEqual([r["status"] for r in res], ["unsupported", "unsupported", "unsupported", "supported"])
        self.assertIn("needs its input numbers", " ".join(res[0]["problems"]))
        self.assertIn("2.2", " ".join(res[1]["problems"]))
        self.assertIn("3.1", " ".join(res[2]["problems"]))
        self.assertFalse(s["passed"])
        self.assertTrue(C.check(p.corpus, [{"text": "a", "kind": "fact", "chunk": "D1:1", "quote": QUOTE_A}])[1]["passed"])
        self.assertFalse(C.check(p.corpus, [{"text": "e", "kind": "guess"}])[1]["passed"])
        self.assertFalse(C.check(p.corpus, [])[1]["passed"])

    def test_safe_eval_refuses_code(self):
        self.assertAlmostEqual(safe_eval("(20.3 - 8.3) / 8.3 * 100"), 144.578, places=2)
        for bad in ("__import__('os')", "open('x')", "a.b", "2**10000"):
            with self.assertRaises(Exception):
                safe_eval(bad)


class TestTools(unittest.TestCase):
    def test_calls_go_through_the_runtime_and_the_journal(self):
        rw, p, _ = make_rw()
        run, root = p.wb.create_run("x", acceptance={"criteria": "x"})
        p.wb.start(run, root)
        tt = TaskTools(p, run, root)
        self.assertEqual(tt.call("doc_search", {"query": "9B"})[0]["status"], "ok")
        self.assertEqual(tt.call("memory_note", {"text": "hidden until found"})[0]["error"]["code"], "not_visible")
        self.assertIn("memory_note", [f["tool"] for f in tt.call("find_tools", {"need": "store a note in memory"})[0]
                                      ["output"]["found"]])
        self.assertEqual(tt.call("memory_note", {"text": "the 9B is fast"})[0]["status"], "ok")
        self.assertEqual(tt.call("memory_note", {"text": "the 9B is fast"})[0]["status"], "duplicate")
        self.assertEqual(tt.call("doc_read", {"chunk": "nope"})[0]["status"], "invalid_args")
        evs = [e for e in p.wb.events(run) if e["type"] == "tool_call"]
        self.assertEqual(len(evs), 6)
        self.assertTrue(all(e["data"].get("args_sha256") for e in evs))


class TestResearchRuns(unittest.TestCase):
    def _run(self, client, p, objective="How fast is the 9B?", agents=1):
        br = ResearchBrain(p.wb, client, p)
        return Solver(p.wb, br, agents=agents).solve(objective, acceptance=research_acceptance(objective),
                                                     timeout_s=60), br

    def test_cited_claims_make_a_verified_result(self):
        rw, p, _ = make_rw()
        run, _ = self._run(FakeClient(), p)
        r = p.wb.run(run)
        self.assertEqual(r["state"], "done")
        root = p.wb.task(r["root_task_id"])
        self.assertEqual(root["level"], "verified")
        rep = rwreport.build(p, run)
        self.assertEqual([c["label"] for c in rep["claims"]], ["source checked", "source checked + calculation checked"])
        self.assertIn("1.94", rwreport.markdown(rep))
        d = diag.run_diag(p, run)
        self.assertEqual(d["tools"]["by_status"], {"ok": 2})
        self.assertEqual(d["retrieval"]["cited_checked"], 1)
        self.assertEqual(d["model"]["by_workload"]["research"]["calls"], 6)

    def test_engine_slots_are_released(self):
        """serve.py --agent-policy keeps a background request off a slot whose state is 'kept' for up to 60 s; the
        laptop gate's 65-80 s calls. One-shot calls give their state up, a tool loop is one conversation."""
        rw, p, _ = make_rw()
        fc = FakeClient()
        self._run(fc, p)
        research = [c["meta"] for c in fc.calls if c["tools"]]
        final = [c["meta"] for c in fc.calls if c["schema"] is RESEARCH]
        oneshot = [c["meta"] for c in fc.calls if not c["tools"] and c["schema"] is not RESEARCH]
        self.assertTrue(research and final and oneshot)
        self.assertEqual(len({m["conversation"] for m in research + final}), 1)
        self.assertTrue(all(m["keep"] for m in research))
        self.assertFalse(any(m["keep"] for m in final + oneshot))

    def test_reviewer_sees_the_cited_passages(self):
        rw, p, _ = make_rw()
        fc = FakeClient()
        self._run(fc, p)
        rev = [c["user"] for c in fc.calls if "independent reviewer" in c["system"]]
        self.assertTrue(rev)
        self.assertIn("Passage D1:1 from engine.md", rev[0])
        self.assertIn("decodes Bonsai-2-9B at 57.1 tok/s on the GTX 1060", rev[0])   # passage text, not just the quote
        self.assertIn("Runtime check: supported", rev[0])
        self.assertNotIn('"quote":', rev[0])                                         # no raw claims JSON

    def test_invented_quote_is_not_verified(self):
        rw, p, _ = make_rw()
        bad = [{"text": "57.1", "kind": "fact", "chunk": "D1:1", "quote": "the engine is the fastest ever built",
                "calc": "", "value": ""}]
        run, _ = self._run(FakeClient(claims=bad), p)
        r = p.wb.run(run)
        self.assertNotEqual(r["state"], "done")
        root = p.wb.task(r["root_task_id"])
        self.assertNotEqual(root["level"], "verified")
        d = diag.run_diag(p, run)
        self.assertGreaterEqual(d["faults"]["by_class"]["retrieval_failure"], 1)

    def test_truncated_replies_are_context_exhaustion(self):
        rw, p, _ = make_rw()
        bad = [{"text": "x", "kind": "fact", "chunk": "D1:1", "quote": "not in the text at all, sorry", "calc": "",
                "value": ""}]
        run, _ = self._run(FakeClient(claims=bad, finish="length"), p)
        d = diag.run_diag(p, run)
        self.assertGreaterEqual(d["faults"]["by_class"]["context_exhaustion"], 1)

    def test_resume_after_a_killed_process(self):
        rw, p, _ = make_rw()
        # the "killed" process: a run with its root task running and holding nothing, then nobody drives it
        run, root = p.wb.create_run("How fast is the 9B?", acceptance=research_acceptance("How fast is the 9B?"))
        p.wb.register_agent(run, "worker")
        p.wb.start(run, root)
        p.wb.begin_attempt(run, root, "half-done attempt")
        br = ResearchBrain(p.wb, FakeClient(), p)
        Solver(p.wb, br, agents=1).resume(run)
        r = p.wb.run(run)
        self.assertEqual(r["state"], "done")
        atts = p.wb.attempts(root)
        self.assertEqual(atts[0]["aborted"], 1)          # cut off: infrastructure, not a failed approach
        self.assertEqual(p.wb.task(root)["failed_approaches"], [])
        self.assertTrue(p.wb.verify(run)["ok"] if isinstance(p.wb.verify(run), dict) else p.wb.verify(run))
        self.assertTrue(p.wb.replay_matches(run))


class TestDispatcher(unittest.TestCase):
    def test_inbox_runs_reports_memory_and_isolation(self):
        rw, p, d = make_rw()
        q = rw.create_project("beta")
        (d / "canary.md").write_text("# Canary\n\nThe beta canary word is zebracorn-4417.\n")
        q.corpus.add_file(d / "canary.md")
        i1 = rw.submit("alpha", "How fast is the 9B?", "background")
        i2 = rw.submit("alpha", "Compare 9B speeds", "interactive")
        self.assertEqual([x["item_id"] for x in rw.inbox(state="queued")], [i2, i1])
        disp = RWM.Dispatcher(rw, "http://unused", sample_s=0, log=lambda *a: None, max_runs=2)
        disp.brain_for = lambda project, settings: ResearchBrain(project.wb, FakeClient(), project)
        disp.loop(once=True, poll_s=0.05)
        for i in (i1, i2):
            it = rw.item(i)
            self.assertEqual(it["state"], "done", it)
            self.assertTrue((p.folder / "exports" / f"{i}.md").exists())
        mem = p.memory.items("result")
        self.assertEqual(len(mem), 2)
        self.assertEqual(mem[0]["provenance"]["app"], "research-workbench")
        self.assertEqual(p.corpus.search("zebracorn"), [])             # project isolation
        self.assertEqual(p.memory.recall("zebracorn"), [])

    def test_engine_failure_is_reported_not_hidden(self):
        rw, p, _ = make_rw()
        i = rw.submit("alpha", "How fast is the 9B?")
        disp = RWM.Dispatcher(rw, "http://unused", sample_s=0, log=lambda *a: None)
        disp.brain_for = lambda project, settings: ResearchBrain(project.wb, FakeClient(fail_on="research system"), project)
        disp.loop(once=True, poll_s=0.05)
        it = rw.item(i)
        self.assertIn(it["state"], ("failed", "done"))
        d = diag.run_diag(p, it["run_id"])
        self.assertGreaterEqual(d["faults"]["by_class"]["runtime_or_hardware"], 1)

    def test_repeated_identical_calls_are_counted(self):
        rw, p, _ = make_rw()
        run, root = p.wb.create_run("x", acceptance={"criteria": "x"})
        for _ in range(3):
            p.wb.record_model_call(run, root, "req_1", 100, 10, "stop", 5, prompt_sha256="abc", workload="research")
        p.corpus.search("9B speed", run_id=run)
        p.corpus.search("speed 9B", run_id=run)
        d = diag.run_diag(p, run)
        self.assertEqual(d["repeats"]["model_calls"], 2)
        self.assertAlmostEqual(d["repeats"]["model_token_share"], 2 / 3, places=2)
        self.assertEqual(d["repeats"]["searches"], 1)


class TestAPI(unittest.TestCase):
    def test_reads_open_writes_need_token(self):
        rw, p, _ = make_rw()
        os.environ["RW_TOKEN"] = "s3cret"
        try:
            srv = rwapi.make_server(rw, 0)
        finally:
            os.environ.pop("RW_TOKEN")
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"
        self.assertIn(b"Research Workbench", urllib.request.urlopen(base + "/").read())
        self.assertEqual(json.loads(urllib.request.urlopen(base + "/api/projects").read())[0]["name"], "alpha")
        body = json.dumps({"project": "alpha", "objective": "q"}).encode()
        req = urllib.request.Request(base + "/api/submit", data=body, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req)
        self.assertEqual(cm.exception.code, 401)
        req = urllib.request.Request(base + "/api/submit", data=body, method="POST",
                                     headers={"Authorization": "Bearer s3cret"})
        iid = json.loads(urllib.request.urlopen(req).read())["item_id"]
        self.assertEqual(json.loads(urllib.request.urlopen(base + "/api/inbox").read())[0]["item_id"], iid)
        srv.shutdown()


if __name__ == "__main__":
    unittest.main()
