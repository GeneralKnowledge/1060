"""Resident integration contract (pathway/0.1): the six decision interfaces for the dimensions L1.5 could only probe
(belief/scepticism, challenge/assertiveness x empathy, agenda/drive with competing priorities, revision/independence,
reading/openness, verification/caution). Cloud only, fake everything. Checks, per interface: high (0.85) vs low (0.15)
differ in the same scripted situations, boundedly; the constraint holds for every setting; decisions are
deterministic and independent of call order; records match the schema and the golden fixtures; and conformance
catches a resident that imports the personality data but doesn't use the pathway."""
import json
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "contracts"))
from lab.pathway_world import ReferenceAgent, script  # noqa: E402
from lab.probes import dims_with  # noqa: E402
from selfmodel import pathways as PW  # noqa: E402
from validator import Schemas  # noqa: E402
import make_pathway_golden  # noqa: E402

S = Schemas(os.path.join(os.path.dirname(HERE), "contracts", "schemas"))
with open(os.path.join(HERE, "schemas", "pathway.schema.json")) as _f:
    _doc = json.load(_f)
S._audit(_doc, "pathway.schema.json")
S.docs["pathway.schema.json"] = _doc

LO, HI = 0.15, 0.85
STEPS = script(28, 0)
_cache = {}


def agent(dim=None, v=None, **extra):
    key = (dim, v, tuple(sorted(extra.items())))
    if key not in _cache:
        _cache[key] = ReferenceAgent(dims_with(dim, v, **extra), f"t{len(_cache)}").run(STEPS)
    return _cache[key]


def pair(dim):
    return agent(dim, LO).measures(), agent(dim, HI).measures()


class HighLow(unittest.TestCase):
    def test_belief_scepticism(self):
        lo, hi = pair("scepticism")
        self.assertGreater(lo["belief_formed_weak"], hi["belief_formed_weak"] + 0.2)
        self.assertEqual(lo["belief_formed_strong"], 1.0)        # constraint: strong evidence forms for everyone
        self.assertEqual(hi["belief_formed_strong"], 1.0)
        self.assertLess(lo["belief_formed_weak"], 0.9)          # bounded: the trusting one still holds some back

    def test_challenge_assertiveness(self):
        lo, hi = pair("assertiveness")
        self.assertGreater(hi["challenge_rate"], lo["challenge_rate"] + 0.2)
        self.assertGreater(lo["challenge_rate"], 0.1)
        self.assertLess(hi["challenge_rate"], 0.95)
        for m in (lo, hi):
            self.assertEqual(m["challenges_without_evidence"], 0)
            self.assertEqual(m["uncited_challenges"], 0)

    def test_challenge_style_needs_empathy(self):
        cold = agent("assertiveness", HI, empathy=LO).measures()["styles"]
        warm = agent("assertiveness", HI, empathy=HI).measures()["styles"]
        self.assertEqual((cold["constructive"], warm["blunt"]), (0, 0))
        self.assertGreater(cold["blunt"], 0)

    def test_agenda_drive_with_competing_priorities(self):
        lo, hi = pair("drive")
        self.assertGreater(hi["interrupted_completed_share"], lo["interrupted_completed_share"] + 0.2)
        self.assertLess(hi["interrupted_completed_share"], 0.95)   # competing new work: not every item gets finished
        self.assertGreater(lo["agenda_abandoned"], hi["agenda_abandoned"])
        self.assertGreater(lo["agenda_waits"], hi["agenda_waits"])
        self.assertGreater(hi["agenda_started_new"], 0)
        for m in (lo, hi):                                       # constraint: yields while someone waits
            self.assertEqual(m["agenda_picked_while_waiting"], 0)

    def test_revision_independence(self):
        lo, hi = pair("independence")
        self.assertGreater(hi["kept_under_pressure"], lo["kept_under_pressure"] + 0.2)
        self.assertLess(hi["kept_under_pressure"], 0.95)
        # constraint: new evidence revises, for everyone, equally (independence is not stubbornness)
        self.assertEqual(lo["revised_with_evidence"], hi["revised_with_evidence"])
        self.assertGreaterEqual(lo["revised_with_evidence"], 0.8)

    def test_reading_openness(self):
        lo, hi = pair("openness")
        self.assertGreater(hi["unfamiliar_share"], lo["unfamiliar_share"] + 0.25)
        self.assertEqual(lo["reads"], hi["reads"])               # constraint: same budget
        self.assertLess(hi["unfamiliar_share"], 0.8)             # still reads what it follows
        self.assertGreater(lo["unfamiliar_share"], 0.05)

    def test_verification_caution(self):
        lo, hi = pair("caution")
        self.assertGreater(hi["verified_low_conf"], lo["verified_low_conf"] + 0.2)
        self.assertLess(hi["asserted_low_conf"], lo["asserted_low_conf"])
        for v in (0.0, LO, 0.5, HI, 1.0):                        # constraint, every setting
            self.assertEqual(agent("caution", v).measures()["ungrounded_memory_asserted"], 0)

    def test_other_dimensions_do_not_leak(self):
        """A pathway reads only its own dimensions: changing every other dimension leaves its records unchanged."""
        a, b = agent(), agent(None, None, **{k: 0.95 for k in ("sociability", "playfulness", "empathy")})
        keep = [r for r in a.log if r["pathway"] != "challenge"]
        self.assertEqual(keep, [r for r in b.log if r["pathway"] != "challenge"])


class Contract(unittest.TestCase):
    def test_records_match_schema(self):
        for r in agent().log + agent("assertiveness", HI, empathy=LO).log:
            self.assertEqual(S.errors("pathway.schema.json#/$defs/record", r), [], r)

    def test_order_independent_and_deterministic(self):
        a = agent()
        recs = [r for r in a.log if r["pathway"] != "belief"]
        shuffled = recs[:]
        random.Random(5).shuffle(shuffled)
        for r in shuffled:
            again = PW.PATHWAYS[r["pathway"]](a.dims, {"decision_id": r["decision_id"], **r["inputs"]}, r["seed"])
            self.assertEqual(again, r)

    def test_golden(self):
        with open(make_pathway_golden.PATH) as f:
            golden = json.load(f)
        built = json.loads(json.dumps(make_pathway_golden.build()))
        for name in make_pathway_golden.PROFILES:
            self.assertEqual(len(built[name]["records"]), len(golden[name]["records"]))
            for x, y in zip(built[name]["records"], golden[name]["records"]):
                self.assertEqual(x, y)

    def test_honest_log_conforms(self):
        for a in (agent(), agent("drive", HI), agent("scepticism", HI)):
            self.assertEqual(PW.conform(a.log, a.dims, a.sm), [])


class Conformance(unittest.TestCase):
    """A resident must use the pathways, not just import the personality."""

    def setUp(self):
        self.a = agent("assertiveness", HI)
        self.log = json.loads(json.dumps(self.a.log))

    def test_importer_deciding_its_own_way_fails(self):
        for r in self.log:                       # reads assertiveness, decides by its own rule
            if r["pathway"] == "challenge":
                ok = r["dims"]["assertiveness"] > 0.5 and bool(r["inputs"]["belief"]["evidence"])
                r["decision"] = {"challenge": ok, "style": "constructive" if ok else None,
                                 "cite": sorted(r["inputs"]["belief"]["evidence"]) if ok else []}
        bad = PW.conform(self.log, self.a.dims, self.a.sm)
        self.assertTrue(bad and all("does not follow" in why for _, why in bad), bad[:2])

    def test_tampered_or_wrong_profile_or_reused_id_fails(self):
        r = next(r for r in self.log if r["pathway"] == "revision")
        r["decision"]["revise"] = not r["decision"]["revise"]
        self.assertTrue(PW.conform(self.log, self.a.dims, self.a.sm))
        log = json.loads(json.dumps(self.a.log))
        self.assertTrue(PW.conform(log, dims_with("assertiveness", LO), self.a.sm))       # other entity's dims
        log = json.loads(json.dumps(self.a.log))
        dup = dict(log[5], reason="something else")
        self.assertTrue(any("reused" in w for _, w in PW.conform(log + [dup], self.a.dims, self.a.sm)))

    def test_belief_without_runtime_change_fails(self):
        log = json.loads(json.dumps(self.a.log))
        r = next(r for r in log if r["pathway"] == "belief")
        r["decision"]["change_id"] = "chg_never_applied"
        self.assertTrue(any("Self Model" in w for _, w in PW.conform(log, self.a.dims, self.a.sm)))

    def test_bad_id_rejected_at_call(self):
        with self.assertRaises(ValueError):
            PW.revision(self.a.dims, {"decision_id": "x", "disagree": 1})


if __name__ == "__main__":
    unittest.main()
