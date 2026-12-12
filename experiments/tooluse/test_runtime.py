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
        self.assertEqual(rt.execute("ban", {"who": "a"}).status, "needs_approval")
        rt.approve_pending("person")
        self.assertEqual(rt.execute("ban", {"who": "b"}).status, "needs_approval")   # other args: not approved
        self.assertEqual(rt.execute("ban", {"who": "a"}).status, "ok")
        self.assertEqual(rt.execute("ban", {"who": "a"}).status, "needs_approval")   # used up
        self.assertEqual(n, ["a"])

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
        kinds = [e["kind"] for e in ev]
        self.assertEqual(kinds[:4], ["proposal", "decision", "start", "end"])
        bad = [dict(e) for e in ev]
        bad[1]["decision"] = "deny"
        self.assertFalse(AuditLog.verify(bad))
        self.assertFalse(AuditLog.verify(ev[:1] + ev[2:]))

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
