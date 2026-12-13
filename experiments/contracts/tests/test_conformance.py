"""Python conformance: every fixture validates (or is refused) as it says, every scenario gives its pinned answers,
and VERSIONS.json matches the schemas. Run: python3 -m unittest discover -s experiments/contracts/tests"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import reference as R  # noqa: E402
import stamp_versions  # noqa: E402
from validator import Schemas  # noqa: E402

FIX = os.path.join(HERE, "fixtures")
CASE_KINDS = {"valid", "invalid", "denied", "pending_approval", "cancel", "failure"}


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def schema_cases():
    for group in sorted(os.listdir(FIX)):
        if group == "scenarios":
            continue
        for f in sorted(os.listdir(os.path.join(FIX, group))):
            yield f"{group}/{f}", load(os.path.join(FIX, group, f))


def scenarios(kind):
    d = os.path.join(FIX, "scenarios")
    for f in sorted(os.listdir(d)):
        s = load(os.path.join(d, f))
        if s["kind"] == kind:
            yield f, s


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.S = Schemas(os.path.join(HERE, "schemas"))

    def test_versions_stamped(self):
        self.assertEqual(stamp_versions.problems(load(os.path.join(HERE, "VERSIONS.json"))), [])

    def test_every_case_kind_present(self):
        kinds = {c["case"] for _, c in schema_cases()}
        self.assertEqual(kinds, CASE_KINDS)
        for group in ("activity", "tool", "memory", "capability", "eval"):
            vs = {c["valid"] for n, c in schema_cases() if n.startswith(group + "/")}
            self.assertEqual(vs, {True, False}, f"{group} needs valid and invalid cases")

    def test_schema_cases(self):
        for name, c in schema_cases():
            with self.subTest(name):
                errs = self.S.errors(c["def"], c["value"])
                if c["valid"]:
                    self.assertEqual(errs, [], c["why"])
                else:
                    self.assertNotEqual(errs, [], f"should be refused: {c['why']}")

    def test_authority_scenarios(self):
        for name, s in scenarios("authority"):
            a = R.Authority(s["tools"])
            for c in s["tools"]:
                self.assertEqual(self.S.errors("tool.schema.json#/$defs/tool_contract", c), [])
            for i, st in enumerate(s["steps"]):
                with self.subTest(f"{name} step {i} {st['do']} {st.get('note', '')}"):
                    if st["do"] == "grant":
                        self.assertEqual(self.S.errors("tool.schema.json#/$defs/permission_grant", st["grant"]), [])
                        a.grant(st["grant"])
                    elif st["do"] == "revoke":
                        a.revoke(st["grant_id"])
                    elif st["do"] == "approve":
                        self.assertEqual(self.S.errors("tool.schema.json#/$defs/approval", st["approval"]), [])
                        a.approve(st["approval"])
                    elif st["do"] == "propose":
                        self.assertEqual(self.S.errors("tool.schema.json#/$defs/call_proposal", st["call"]), [])
                        self.assertEqual(a.check(st["call"], st["now_ms"]), st["expect"])
                    elif st["do"] == "execute":
                        self.assertEqual(a.execute(st["call"], st["now_ms"]), st["expect"])

    def test_cancel_scenarios(self):
        for name, s in scenarios("cancel"):
            b = R.CancelBook()
            for i, st in enumerate(s["steps"]):
                with self.subTest(f"{name} step {i}"):
                    r = getattr(b, st["do"])(*([st["request_id"]] + ([st["reason"]] if "reason" in st else [])))
                    if st["do"] == "cancel":
                        self.assertEqual(r, st["expect"])
                        self.assertEqual(self.S.errors("activity.schema.json#/$defs/cancel_response", r), [])
            self.assertEqual(b.events, s["final_events"])
            fin = {}
            for e in b.events:
                if e["event"] == "finished":
                    fin[e["request_id"]] = fin.get(e["request_id"], 0) + 1
            self.assertTrue(all(n == 1 for n in fin.values()), fin)
            self.assertEqual(set(fin), set(b.state) & {k for k, v in b.state.items() if v == "finished"})

    def test_audit_chains(self):
        for _, s in scenarios("audit"):
            for ch in s["chains"]:
                with self.subTest(ch["name"]):
                    for r in ch["records"]:
                        self.assertEqual(self.S.errors("tool.schema.json#/$defs/audit_record", r), [])
                    self.assertEqual(R.audit_verify(ch["records"]), ch["first_bad"])

    def test_hashing(self):
        for _, s in scenarios("hashing"):
            for c in s["cases"]:
                self.assertEqual(R.canonical_json(c["value"]), c["canonical"])
                self.assertEqual(R.sha256_hex(c["canonical"]), c["sha256"])

    def test_freshness(self):
        for _, s in scenarios("freshness"):
            for c in s["checks"]:
                self.assertEqual(R.profile_fresh(s["profile"], c["now_ms"]), c["fresh"])

    def test_eval_rule(self):
        for _, s in scenarios("eval"):
            for i, r in enumerate(s["reports"]):
                with self.subTest(i):
                    self.assertEqual(self.S.errors("eval.schema.json#/$defs/report", r["report"]), [])
                    self.assertEqual(R.eval_consistent(r["report"]) == [], r["consistent"])

    def test_validator_refuses_unknown_keywords(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "x.schema.json"), "w") as f:
                json.dump({"title": "x/1.0: t", "$defs": {"a": {"type": "string", "uniqueItems": True}}}, f)
            with self.assertRaises(ValueError):
                Schemas(d)


if __name__ == "__main__":
    unittest.main()
