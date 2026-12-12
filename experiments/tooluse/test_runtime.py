"""Runtime and parser checks (no model). python3 -m unittest experiments/tooluse/test_runtime.py"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import parse_json_action, parse_native  # noqa: E402
from runtime import AuditLog, Journal, Policy, Registry, Runtime, Tool, ToolError, script_tool, validate  # noqa: E402
from world import build  # noqa: E402

OBJ = lambda props, req=(): {"type": "object", "properties": props, "required": list(req), "additionalProperties": False}  # noqa: E731


def rt_for(*tools, grants=("x",), mode="normal", **kw):
    reg = Registry()
    for t in tools:
        reg.register(t)
    return Runtime(reg, Policy(grants, mode=mode), ctx=None, **kw)


class Validation(unittest.TestCase):
    def test_types_and_ranges(self):
        s = OBJ({"n": {"type": "integer", "minimum": 0, "maximum": 10}, "c": {"type": "string", "pattern": r"^[a-z-]+$"}}, ["n"])
        self.assertEqual(validate(s, {"n": 3, "c": "ok-x"}), [])
        self.assertIn("expected integer", validate(s, {"n": "3"})[0])
        self.assertIn("expected integer", validate(s, {"n": 3.0})[0])   # no silent truncation
        self.assertIn("expected integer", validate(s, {"n": True})[0])
        self.assertIn("above the maximum", validate(s, {"n": 11})[0])
        self.assertIn("does not match", validate(s, {"n": 1, "c": "Bad Name"})[0])
        self.assertIn("required argument missing", validate(s, {})[0])
        self.assertIn("unknown argument", validate(s, {"n": 1, "zz": 1})[0])

    def test_arrays_enums(self):
        s = OBJ({"o": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}, "minItems": 1, "maxItems": 2}})
        self.assertEqual(validate(s, {"o": ["a"]}), [])
        self.assertTrue(validate(s, {"o": []}))
        self.assertTrue(validate(s, {"o": ["a", "b", "a"]}))
        self.assertIn("args.o[0]", validate(s, {"o": ["z"]})[0])


class Governance(unittest.TestCase):
    def test_permission_and_modes(self):
        w = Tool("wr", "write", OBJ({}), lambda c: 1, effect="write", permissions=("x",))
        r = Tool("rd", "read", OBJ({}), lambda c: 2, permissions=("y",))
        rt = rt_for(w, r)
        self.assertEqual(rt.execute("wr", {}).status, "ok")
        res = rt.execute("rd", {})
        self.assertEqual((res.status, res.error["code"]), ("denied", "missing_permission"))
        ro = rt_for(w, mode="read-only")
        self.assertEqual(ro.execute("wr", {}).error["code"], "read_only_mode")
        r = rt.execute("wrr", {})
        self.assertEqual((r.status, r.error["did_you_mean"]), ("unknown_tool", ["wr"]))

    def test_approval_binds_to_exact_args_and_is_used_once(self):
        n = []
        t = Tool("ban", "ban", OBJ({"who": {"type": "string"}}, ["who"]), lambda c, who: n.append(who) or who,
                 effect="write", approval=True, permissions=("x",))
        rt = rt_for(t)
        cid = rt.execute("ban", {"who": "a"}).call_id
        self.assertTrue(rt.approve(cid, "person"))
        self.assertEqual(rt.execute("ban", {"who": "b"}).status, "needs_approval")   # other args: not approved
        self.assertEqual(rt.execute("ban", {"who": "a"}).status, "ok")
        self.assertEqual(rt.execute("ban", {"who": "a"}).status, "needs_approval")   # used up
        self.assertEqual(n, ["a"])

    def test_two_pending_approvals_are_approved_one_by_one(self):
        n = []
        t = Tool("ban", "ban", OBJ({"who": {"type": "string"}}, ["who"]), lambda c, who: n.append(who) or who,
                 effect="write", approval=True, permissions=("x",))
        rt = rt_for(t)
        a = rt.execute("ban", {"who": "a"}).call_id
        b = rt.execute("ban", {"who": "b"}).call_id
        self.assertNotEqual(a, b)
        self.assertEqual(rt.execute("ban", {"who": "a"}).call_id, a)       # asking again: the same pending call
        self.assertEqual([p["call_id"] for p in rt.pending_approvals()], [a, b])
        self.assertIsNone(rt.approve("call_nope", "person"))
        ap = rt.approve(b, "person")
        self.assertEqual((ap["call_id"], ap["decision"], ap["single_use"]), (b, "approved", True))
        self.assertTrue(ap["approval_id"].startswith("apr_"))
        self.assertIsNone(rt.approve(b, "person"))                          # a call is decided once
        self.assertEqual([p["call_id"] for p in rt.pending_approvals()], [a])   # a is still waiting
        self.assertEqual(rt.execute("ban", {"who": "a"}).status, "needs_approval")
        r = rt.execute("ban", {"who": "b"})                                 # the model repeats b: it runs as call b
        self.assertEqual((r.status, r.call_id, r.approval_id), ("ok", b, ap["approval_id"]))
        self.assertEqual(rt.execute("ban", {"who": "b"}).status, "needs_approval")   # used up: a new ban needs a new yes
        self.assertEqual(rt.decline(a, "person")["decision"], "declined")
        self.assertEqual(rt.pending_approvals(), [rt.approvals.requests[k] for k in rt.approvals.requests])
        self.assertEqual(n, ["b"])
        ev = [(e["event"], e.get("call_id")) for e in rt.audit.events if e["event"] in ("approval", "decline")]
        self.assertEqual(ev, [("approval", "call_nope"), ("approval", b), ("approval", b), ("decline", a)])

    def test_authority_never_grows_without_a_person(self):
        p = Policy(("x",))
        with self.assertRaises(PermissionError):
            p.grant("admin", {"by": "model"})
        p.grant("admin", {"by": "Reuben", "human": True, "reason": "test"})
        self.assertIn("admin", p.grants)
        reg = Registry()
        exp = Tool("bulk_dm", "dm everyone", OBJ({}), lambda c: 0, effect="external", tier="experimental",
                   permissions=("community.dm",))
        with self.assertRaises(PermissionError):
            reg.register(exp)
        reg.register(exp, approved_permissions=("community.dm",))
        self.assertTrue(reg.tools["bulk_dm"].approval)   # experimental + changes something: approved every call
        self.assertEqual(reg.tools["bulk_dm"].contract()["approval"], "always")

    def test_duplicate_writes_and_journal_resume(self):
        d = tempfile.mkdtemp()
        cnt = []
        t = Tool("post", "post", OBJ({"t": {"type": "string"}}), lambda c, t: cnt.append(t) or len(cnt),
                 effect="external", idempotent=False, permissions=("x",))
        rt = rt_for(t, journal=Journal(os.path.join(d, "j.jsonl")))
        self.assertEqual(rt.execute("post", {"t": "hi"}).status, "ok")
        rt2 = rt_for(t, journal=Journal(os.path.join(d, "j.jsonl")))   # a new process after a crash
        r = rt2.execute("post", {"t": "hi"})
        self.assertEqual((r.status, r.output, cnt), ("duplicate", 1, ["hi"]))
        self.assertEqual(rt2.execute("post", {"t": "other"}).status, "ok")

    def test_write_timeout_is_outcome_unknown_until_reconciled(self):
        d = tempfile.mkdtemp()
        sent = []

        def slow_send(c, t):
            time.sleep(0.4)
            sent.append(t)
            return len(sent)
        t = Tool("send", "send", OBJ({"t": {"type": "string"}}), slow_send, effect="external", idempotent=False,
                 permissions=("x",), timeout_s=0.1)
        jp = os.path.join(d, "j.jsonl")
        rt = rt_for(t, journal=Journal(jp))
        r = rt.execute("send", {"t": "hi"})
        self.assertEqual((r.status, r.error["code"]), ("outcome_unknown", "outcome_unknown"))
        key = list(rt.journal.entries)[0]
        self.assertEqual(rt.journal.get(key)["state"], "uncertain")
        # no reconcile: the same call is refused, not repeated
        self.assertEqual(rt.execute("send", {"t": "hi"}).status, "outcome_unknown")
        time.sleep(0.5)
        self.assertEqual(sent, ["hi"])                                    # it did happen, once
        # with a reconcile check the runtime finds that it happened and records it
        t.reconcile = lambda c, t: (len(sent) if t in sent else None)
        r = rt.execute("send", {"t": "hi"})
        self.assertEqual((r.status, r.output, sent), ("duplicate", 1, ["hi"]))
        self.assertEqual(Journal(jp).get(key)["state"], "completed")

    def test_reconcile_not_found_or_person_says_no_allows_retry(self):
        sent = []
        t = Tool("send", "send", OBJ({"t": {"type": "string"}}), lambda c, t: sent.append(t) or len(sent),
                 effect="external", idempotent=False, permissions=("x",))
        rt = rt_for(t)
        rt.journal.mark("k0", "pending", tool="send", args="{}")
        from runtime import canonical, idem_key
        key = idem_key("send", canonical({"t": "a"}))
        rt.journal.mark(key, "uncertain", tool="send", args=canonical({"t": "a"}))
        self.assertEqual(rt.execute("send", {"t": "a"}).status, "outcome_unknown")
        self.assertTrue(rt.resolve_uncertain(key, happened=False, by="person"))
        self.assertEqual(rt.execute("send", {"t": "a"}).status, "ok")
        key2 = idem_key("send", canonical({"t": "b"}))
        rt.journal.mark(key2, "uncertain", tool="send", args=canonical({"t": "b"}))
        t.reconcile = lambda c, t: None                                   # checked: it did not happen
        self.assertEqual(rt.execute("send", {"t": "b"}).status, "ok")
        self.assertEqual(sent, ["a", "b"])

    def test_cooperative_cancel_means_it_stopped(self):
        steps = []

        def job(c, n, _cancel):
            for i in range(n):
                if _cancel.wait(0.05):
                    raise ToolError("cancelled", f"stopped before step {i}")   # nothing half-done (contract)
                steps.append(i)
            return len(steps)
        t = Tool("job", "job", OBJ({"n": {"type": "integer"}}), job, effect="write", idempotent=False,
                 permissions=("x",), timeout_s=0.12, cancellable=True)
        rt = rt_for(t)
        r = rt.execute("job", {"n": 100})
        self.assertEqual((r.status, r.error["code"]), ("timeout", "cancelled"))
        self.assertEqual(list(rt.journal.entries.values())[0]["state"], "failed")
        k = len(steps)
        time.sleep(0.2)
        self.assertEqual(len(steps), k)                                   # it really stopped
        self.assertEqual(rt.execute("job", {"n": 2}).status, "ok")

    def test_journal_pending_on_reload_is_uncertain(self):
        d = tempfile.mkdtemp()
        jp = os.path.join(d, "j.jsonl")
        Journal(jp).mark("k1", "pending", tool="post", args="{}")         # the process died here
        j = Journal(jp)
        self.assertEqual(j.get("k1")["state"], "uncertain")
        self.assertIn("OUTCOME UNKNOWN", j.summary()[0])

    def test_script_tool_idempotency_key_and_write_timeout(self):
        d = Path(tempfile.mkdtemp())
        (d / "k.py").write_text("import json,os,sys; json.load(sys.stdin); print(json.dumps(os.environ['TOOL_IDEMPOTENCY_KEY']))")
        (d / "slow.py").write_text("import time; time.sleep(2)")
        k = script_tool("keyed", d / "k.py", description="k", params=OBJ({"a": {"type": "integer"}}),
                        effect="write", permissions=("x",))
        s = script_tool("slowpost", d / "slow.py", description="s", params=OBJ({}), effect="external",
                        idempotent=False, permissions=("x",), timeout_s=0.3)
        rt = rt_for(k, s)
        r1, r2 = rt.execute("keyed", {"a": 1}), rt.execute("keyed", {"a": 1})
        self.assertEqual(r1.output, r2.output)                            # stable per (tool, arguments)
        self.assertEqual(len(r1.output), 20)
        self.assertNotEqual(r1.output, rt.execute("keyed", {"a": 2}).output)
        self.assertEqual(rt.execute("slowpost", {}).status, "outcome_unknown")

    def test_failures_are_results(self):
        def boom(c):
            raise ValueError("bad")

        def slow(c):
            time.sleep(2)

        def expected(c):
            raise ToolError("busy", "GPU busy", hint="wait", retryable=True)
        rt = rt_for(Tool("boom", "b", OBJ({}), boom), Tool("slow", "s", OBJ({}), slow, timeout_s=0.2),
                    Tool("exp", "e", OBJ({}), expected))
        self.assertEqual(rt.execute("boom", {}).error["code"], "tool_crashed")
        self.assertEqual(rt.execute("slow", {}).status, "timeout")
        r = rt.execute("exp", {})
        self.assertEqual((r.status, r.error["hint"], r.error["retryable"]), ("error", "wait", True))

    def test_audit_chain(self):
        rt = rt_for(Tool("rr", "r", OBJ({}), lambda c: 1, permissions=("x",)))
        rt.execute("rr", {})
        rt.execute("missing", {})
        ev = rt.audit.events
        self.assertTrue(AuditLog.verify(ev))
        kinds = [e["event"] for e in ev]
        self.assertEqual(kinds[:4], ["proposal", "check", "execute_start", "execute_end"])
        self.assertEqual(ev[0]["actor"]["kind"], "model")
        self.assertEqual(len(ev[0]["hash"]), 64)
        bad = [dict(e) for e in ev]
        bad[1]["detail"] = {**bad[1]["detail"], "decision": "deny"}
        self.assertFalse(AuditLog.verify(bad))
        self.assertFalse(AuditLog.verify(ev[:1] + ev[2:]))

    def test_audit_log_reopens_and_verifies(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "audit.jsonl")
        a1 = AuditLog(p)
        a1.write("issue", n=1)
        a1.write("issue", n=2)
        a2 = AuditLog(p)                                                  # a second instance (new process)
        self.assertEqual(len(a2.events), 2)
        a2.write("issue", n=3)
        a1.write("issue", n=4)                                                # the older instance continues the file
        with open(p) as f:
            evs = [json.loads(ln) for ln in f]
        self.assertTrue(AuditLog.verify(evs))
        self.assertEqual([e["seq"] for e in evs], [0, 1, 2, 3])
        evs[1]["detail"]["n"] = 99                                               # tampering
        with open(p, "w") as f:
            f.write("".join(json.dumps(e) + "\n" for e in evs))
        with self.assertRaises(ValueError):
            AuditLog(p)

    def test_script_tool_gets_arguments_literally(self):
        d = Path(tempfile.mkdtemp())
        (d / "echo.py").write_text("import json,sys; a=json.load(sys.stdin); print(json.dumps({'got': a['s']}))")
        t = script_tool("echo", d / "echo.py", description="echo", params=OBJ({"s": {"type": "string"}}, ["s"]))
        tricky = "it's $(rm -rf /) `x` \\n \"q\" !! \\\\"
        r = rt_for(t).execute("echo", {"s": tricky})
        self.assertEqual((r.status, r.output), ("ok", {"got": tricky}))


class Growth(unittest.TestCase):
    def test_requests_and_issues_never_grant(self):
        from runtime import CapabilityBook, meta_tools
        d = tempfile.mkdtemp()
        book = CapabilityBook(os.path.join(d, "book.jsonl"))
        reg = Registry()
        for t in meta_tools(book):
            reg.register(t)
        reg.register(Tool("admin_do", "x", OBJ({}), lambda c: 1, effect="write", permissions=("system.admin",)))
        rt = Runtime(reg, Policy(()), book=book)
        a = {"name": "chess_play", "purpose": "play chess", "why": "asked to play", "needs": ["system.admin"]}
        self.assertEqual(rt.execute("request_capability", a).output["status"], "pending_review")
        self.assertEqual(rt.execute("request_capability", a).output["times_asked"], 2)
        self.assertEqual(rt.execute("admin_do", {}).status, "denied")   # asking gave nothing
        rt.execute("no_such_tool", {})
        rt.execute("report_issue", {"summary": "search results look old"})
        book2 = CapabilityBook(os.path.join(d, "book.jsonl"))   # persisted
        self.assertEqual([r["asked"] for r in book2.requests], [2])
        self.assertEqual({e["code"] for e in book2.issues.values()}, {"missing_permission", "unknown_tool", "report"})


class Parsers(unittest.TestCase):
    def test_json_action(self):
        a, e = parse_json_action('noise {"action": "call", "calls": [{"tool": "x", "args": {"a": 1}}], "text": ""} tail')
        self.assertIsNone(e)
        self.assertEqual(a["calls"][0]["args"], {"a": 1})
        self.assertIsNotNone(parse_json_action("no json")[1])
        self.assertIsNotNone(parse_json_action('{"action": "call", "calls": [{"args": {}}]}')[1])

    def test_native_xml_converts_by_schema_only(self):
        reg, _, _, _ = build()
        txt = ("I'll check.\n<tool_call>\n<function=set_slowmode>\n<parameter=channel>\ngeneral\n</parameter>\n"
               "<parameter=seconds>\n120\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=create_channel>\n"
               "<parameter=name>\n123\n</parameter>\n<parameter=private>\ntrue\n</parameter>\n</function>\n</tool_call>")
        a, e = parse_native(txt, None, reg.tools)
        self.assertIsNone(e)
        self.assertEqual(a["calls"][0]["args"], {"channel": "general", "seconds": 120})
        self.assertEqual(a["calls"][1]["args"], {"name": "123", "private": True})   # string stays a string
        a, _ = parse_native('<tool_call>\n{"name": "get_time", "arguments": {}}\n</tool_call>', None, reg.tools)
        self.assertEqual(a["calls"][0]["tool"], "get_time")
        a, _ = parse_native("<think>hm</think>Just text.", None, reg.tools)
        self.assertEqual((a["calls"], a["text"]), ([], "Just text."))
        a, _ = parse_native("", [{"function": {"name": "get_time", "arguments": "{}"}}], reg.tools)
        self.assertEqual(a["calls"][0]["args"], {})


if __name__ == "__main__":
    unittest.main()
