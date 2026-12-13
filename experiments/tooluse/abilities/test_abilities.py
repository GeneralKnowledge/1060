"""Ability Manager checks (no model). python3 -m unittest discover -s experiments/tooluse/abilities -p 'test_*.py'
Script abilities need the sandbox (run as a normal user); those tests skip without it."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent / "agent")]
import library as L  # noqa: E402
import sandbox  # noqa: E402
import world as W  # noqa: E402
from manager import Ability, AbilityLibrary  # noqa: E402
from runtime import AuditLog, Runtime  # noqa: E402

SANDBOX = sandbox.self_check()[0]


def session(extra_grants=()):
    reg, w, pol, _ = W.build(W.STANDARD, grants=L.GRANTS + tuple(extra_grants))
    L.setup(reg, w, pol)
    rt = Runtime(reg, pol, ctx=w, audit=AuditLog(), book=w.book)
    w.rt = rt
    return reg, w, rt


class Lifecycle(unittest.TestCase):
    def test_static_checks_reject(self):
        lib = L.library()
        bad = [{"name": "x", "kind": "script", "code": "def run(a, d): return 1", "tests": [{"args": {}}]},
               {"name": "file_read", "kind": "script", "code": "def run(a, d):\n return open('/etc/passwd').read()",
                "tests": [{"args": {}}]},
               {"name": "net_get", "kind": "script", "code": "import socket\ndef run(a, d): return 1", "tests": [{"args": {}}]},
               {"name": "chan_wipe", "kind": "steps", "steps": [{"tool": "rm_everything"}], "tests": [{"args": {}}]},
               {"name": "no_tests", "kind": "script", "code": "def run(a, d): return 1"},
               {"name": "data_bad", "kind": "script", "code": "def run(a, d): return 1", "data_from": "post_message",
                "tests": [{"args": {}}]}]
        for spec in bad:
            ab, problems = lib.propose(spec)
            self.assertIsNone(ab, spec["name"])
            self.assertTrue(problems)

    def test_steps_tests_use_a_scratch_world_and_publishing_needs_a_person(self):
        reg, w, rt = session()
        lib = w.abilities
        ab, p = lib.propose({"name": "news_digest", "kind": "steps", "purpose": "post and remember",
                             "args": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                             "steps": [{"tool": "post_message", "args": {"channel": "announcements", "text": "{text}"}},
                                       {"tool": "remember_event", "args": {"summary": "{text}"}}],
                             "tests": [{"args": {"text": "test one"}}]})
        self.assertEqual(p, [])
        self.assertEqual((ab.effect, ab.origin), ("external", "generated"))
        ok, fails = lib.test(ab, lambda: W.World())
        self.assertTrue(ok, fails)
        self.assertEqual(w.s["channels"]["announcements"]["messages"], [])   # tests never touch the live world
        with self.assertRaises(PermissionError):
            lib.approve("news_digest", {"by": "model"})
        lib.approve("news_digest", {"by": "Reuben", "human": True})
        reg.register(lib.as_tool(ab, w), approved_permissions=ab.needs)
        t = reg.tools["news_digest"]
        self.assertEqual((t.tier, t.approval), ("experimental", True))       # least approval: every call approved
        r = rt.execute("news_digest", {"text": "hello all"})
        self.assertEqual(r.status, "needs_approval")
        rt.approve(r.call_id, "Reuben")
        r = rt.execute("news_digest", {"text": "hello all"})
        self.assertEqual(r.status, "ok")
        self.assertEqual(w.s["channels"]["announcements"]["messages"][-1]["text"], "hello all")
        actors = {e["actor"]["id"] for e in rt.audit.events if e["event"] == "proposal"}
        self.assertIn("ability:news_digest", actors)                       # inner calls are audited as the ability's

    def test_rollback(self):
        lib = AbilityLibrary(tools=L.all_tools())
        spec = {"name": "lab_ping", "kind": "steps", "purpose": "gpu",
                "steps": [{"tool": "inspect_system", "args": {"component": "gpu"}}], "tests": [{"args": {}}]}
        for v in (1, 2):
            ab, _ = lib.propose(spec)
            self.assertTrue(lib.test(ab, lambda: W.World())[0])
            lib.approve("lab_ping", {"by": "Reuben", "human": True})
        self.assertEqual([a.state for a in lib.items["lab_ping"]], ["disabled", "available"])
        self.assertEqual(lib.rollback("lab_ping", "Reuben").version, 1)
        self.assertEqual([a.state for a in lib.items["lab_ping"]], ["available", "disabled"])

    @unittest.skipUnless(SANDBOX, "needs the sandbox (bwrap, normal user)")
    def test_script_runs_in_the_sandbox_only(self):
        lib = AbilityLibrary(tools=L.all_tools())
        ab, p = lib.propose({"name": "text_count", "kind": "script", "purpose": "count words",
                             "args": {"type": "object", "properties": {"text": {"type": "string"}}},
                             "code": "def run(args, data):\n    return {'words': len(args['text'].split())}",
                             "tests": [{"args": {"text": "a b"}, "expect": {"words": 2}},
                                       {"args": {"text": "a"}, "expect": {"words": 5}}]})
        ok, fails = lib.test(ab, lambda: W.World())
        self.assertFalse(ok)
        self.assertEqual(ab.state, "tested")
        self.assertIn("test 1", fails[0])


class Abilities(unittest.TestCase):
    def test_approval_inside_an_ability_waits_and_resumes_without_repeats(self):
        reg, w, rt = session(("community.moderate",))
        lib = w.abilities

        def tidy(ctx, person):
            ctx.call("post_message", channel="general", text="Cleaning up")
            mid = ctx.call("find_member", name=person)["matches"][0]["member_id"]
            return ctx.call("ban_member", member_id=mid, reason="spam")
        ab = Ability("community_tidy", "post then ban", {"type": "object", "properties": {"person": {"type": "string"}},
                                                         "required": ["person"], "additionalProperties": False},
                     "workflow", tidy, effect="external", uses=("post_message", "find_member", "ban_member"),
                     needs=("community.post", "community.moderate"))
        reg.register(lib.as_tool(lib.add(ab), w))
        r = rt.execute("community_tidy", {"person": "Spammy"})
        self.assertEqual(r.output["status"], "waiting_for_approval")
        self.assertEqual(r.output["waiting"]["tool"], "ban_member")
        pend = rt.pending_approvals()
        self.assertEqual([p["tool"] for p in pend], ["ban_member"])
        rt.approve(pend[0]["call_id"], "Reuben")
        r = rt.execute("community_tidy", {"person": "Spammy"})
        self.assertTrue(w.s["members"]["m_6"]["banned"])
        self.assertEqual(len(w.s["channels"]["general"]["messages"]), 1)    # the post was not repeated
        self.assertTrue(AuditLog.verify(rt.audit.events))

    def test_core_abilities_recover_and_ask(self):
        reg, w, rt = session()
        w.faults["post_message"] = [__import__("runtime").ToolError("rate_limited", "slow", retryable=True)]
        r = rt.execute("announce", {"text": "hi", "channels": ["#general", "announcements"]})
        self.assertEqual((r.status, r.output["posted"]), ("ok", ["general", "announcements"]))
        r = rt.execute("member_update", {"person": "Ada", "role": "researcher"})
        self.assertEqual(r.output["status"], "need_clarification")
        self.assertNotIn("researcher", w.s["members"]["m_2"]["roles"] + w.s["members"]["m_5"]["roles"])


if __name__ == "__main__":
    unittest.main()
