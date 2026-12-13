"""Conformance of this runtime with the shared contracts (tool/1.0 in experiments/contracts, PR 40).

Skipped when the contracts folder is absent (it lands with PR 40); CONTRACTS_DIR points at another copy.
python3 -m unittest experiments/tooluse/test_contracts.py"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "skills" / "chess"))
CDIR = Path(os.environ.get("CONTRACTS_DIR") or HERE.parent / "contracts")
HAVE = (CDIR / "schemas" / "tool.schema.json").exists()
if HAVE:
    sys.path.insert(0, str(CDIR))
    import reference  # noqa: E402
    from validator import Schemas  # noqa: E402

from runtime import Journal, Policy, Registry, Runtime, Tool, ToolError, args_sha256  # noqa: E402
import world  # noqa: E402
from tool import chess_tools  # noqa: E402

# Tools whose arguments need more than tool/1.0's portable subset (arrays, numbers): laptop-only until a later
# contract version adds them to both runtimes. The list may only shrink.
LAPTOP_ONLY = {"organise_discussion", "remember_event", "poll_create", "convert_currency", "request_capability"}

T = "tool.schema.json#/$defs/"


def all_tools():
    reg, _, _, _ = world.build(world.STANDARD)
    meta = [reg.tools[n] for n in ("request_capability", "report_issue")]
    return world.core_tools() + world.extra_tools() + world.library_tools() + chess_tools() + meta


@unittest.skipUnless(HAVE, f"no shared contracts at {CDIR}")
class ToolContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.S = Schemas(str(CDIR / "schemas"))

    def ok(self, ref, value):
        self.assertEqual(self.S.errors(T + ref, value), [], f"{ref}: {value}")

    def test_every_tool_has_a_portable_contract_or_is_listed(self):
        laptop = set()
        for t in all_tools():
            for p in t.params.get("properties", {}).values():
                self.assertIn("description", p, f"{t.name}: every argument is described")
            c = t.contract(portable=True)
            if c is None:
                laptop.add(t.name)
                continue
            self.ok("tool_contract", c)
        self.assertEqual(laptop, LAPTOP_ONLY)

    def test_hashing_matches_the_reference(self):
        for a in ({}, {"b": 1, "a": "é"}, {"x": [1, {"z": True, "y": None}]}):
            self.assertEqual(args_sha256(a), reference.args_sha256(a))

    def test_runtime_records_conform(self):
        ran = []

        def ban(c, who):
            ran.append(who)
            return {"banned": who}

        def flaky(c):
            raise ToolError("busy", "service busy", retryable=True)
        reg = Registry()
        reg.register(Tool("discord_ban", "ban", {"type": "object", "properties": {"who": {"type": "string", "description": "member"}},
                                                 "required": ["who"], "additionalProperties": False},
                          ban, effect="external", idempotent=False, approval=True, permissions=("community.moderate",)))
        reg.register(Tool("lab_flaky", "fails", {"type": "object", "properties": {}, "additionalProperties": False}, flaky))
        rt = Runtime(reg, Policy(("community.moderate",)), journal=Journal(os.path.join(tempfile.mkdtemp(), "j")))
        a = rt.execute("discord_ban", {"who": "m_6"})
        b = rt.execute("discord_ban", {"who": "m_5"})
        for r in rt.pending_approvals():
            self.ok("approval_request", r)
            self.assertEqual(r["args_sha256"], reference.args_sha256(r["args"]))
        ap = rt.approve(a.call_id, "Reuben")
        self.ok("approval", ap)
        self.ok("approval", rt.decline(b.call_id, "Reuben"))
        r = rt.execute("discord_ban", {"who": "m_6"})
        self.assertEqual((r.status, r.call_id, r.approval_id, ran), ("ok", a.call_id, ap["approval_id"], ["m_6"]))
        self.ok("execution", r.execution())
        self.assertEqual(r.execution()["effect_status"], "applied")
        self.assertEqual(rt.execute("discord_ban", {"who": "m_6"}).status, "needs_approval")   # an approved ban approves no other
        f = rt.execute("lab_flaky", {})
        self.ok("execution", f.execution())
        self.assertEqual((f.execution()["state"], f.execution()["effect_status"]), ("failed", "none"))
        for ev in rt.audit.events:
            self.ok("audit_record", ev)
        self.assertIsNone(reference.audit_verify(rt.audit.events))


if __name__ == "__main__":
    unittest.main()
