"""Resident integration contract (pathway/0.1): the six decision interfaces for the dimensions L1.5 could only probe
(belief/scepticism, challenge/assertiveness x empathy, agenda/drive with competing priorities, revision/independence,
reading/openness, verification/caution). Cloud only, fake everything. Checks, per interface: high (0.85) vs low (0.15)
differ in the same scripted situations, boundedly; the constraint holds for every setting; decisions are
deterministic and independent of call order; records match the schema and the golden fixtures; and conformance
catches a resident that imports the personality data but doesn't use the pathway."""
import json
import os
import random
import tempfile
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "contracts"))
from lab.pathway_world import T0, ReferenceAgent, expected_points, script  # noqa: E402
from selfmodel import SelfModel, seed_items  # noqa: E402
from selfmodel.episodes import EpisodeLog  # noqa: E402
from selfmodel.runtime import IdempotencyConflict  # noqa: E402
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


class Coverage(unittest.TestCase):
    """Conformance says logged decisions are right; coverage says every decision point the world contains was
    decided through its pathway. Expected points come from the world's situations, never from the resident."""

    def setUp(self):
        self.a = agent()
        self.exp = expected_points(STEPS)
        self.log = json.loads(json.dumps(self.a.log))

    def test_complete_log_has_full_coverage(self):
        self.assertEqual(len(self.exp), len(self.log))
        self.assertEqual(PW.conform(self.log, self.a.dims, self.a.sm, expected=self.exp), [])

    def test_bypassed_decisions_are_reported_missing(self):
        """A resident that decides challenges with its own heuristic and logs nothing for them: every logged record
        is still correct, so plain conformance passes; coverage names each bypassed point."""
        kept = [r for r in self.log if r["pathway"] != "challenge"]
        self.assertEqual(PW.conform(kept, self.a.dims, self.a.sm), [])
        bad = PW.conform(kept, self.a.dims, self.a.sm, expected=self.exp)
        n_chl = sum(e["pathway"] == "challenge" for e in self.exp)
        self.assertEqual(len(bad), n_chl)
        self.assertTrue(all(why == "missing invocation: challenge" for _, why in bad))

    def test_one_dropped_record_is_found(self):
        gone = self.log.pop(123)
        bad = PW.coverage(self.log, self.exp)
        self.assertEqual(bad, [(gone["inputs"]["point_id"], f"missing invocation: {gone['pathway']}")])

    def test_wrong_pathway_unexpected_and_double_decisions(self):
        log = json.loads(json.dumps(self.log))
        r = next(x for x in log if x["pathway"] == "revision")
        pt = r["inputs"]["point_id"]
        log.append(dict(PW.verification(self.a.dims, {"decision_id": "dec_extra1", "point_id": pt,
                                                      "confidence": 0.9}), ))
        log.append(PW.verification(self.a.dims, {"decision_id": "dec_extra2", "point_id": "pt_99999", "confidence": 0.9}))
        log.append(PW.verification(self.a.dims, {"decision_id": "dec_extra3", "confidence": 0.9}))
        whys = [w for _, w in PW.coverage(log, self.exp)]
        self.assertIn("wrong pathway: ['revision', 'verification'] for revision", whys)
        self.assertEqual(sum(w.startswith("unexpected") for w in whys), 2)
        log2 = json.loads(json.dumps(self.log))
        twin = dict(next(x for x in log2 if x["pathway"] == "revision"))
        twin = json.loads(json.dumps(twin))
        twin["decision_id"] = "dec_twin"
        twin["decision"]["revise"] = not twin["decision"]["revise"]
        self.assertIn("two different decisions for one point", [w for _, w in PW.coverage(log2 + [twin], self.exp)])


class Hardening(unittest.TestCase):
    def _sm(self, path=None, scept=0.5):
        from selfmodel.dims import CONFIGURATIONS
        CONFIGURATIONS["_h"] = (dims_with("scepticism", scept), "h", 0.25, "broad")
        try:
            ep = EpisodeLog(T0)
            ids = [ep.add(1, "claim", [f"s{i}"], "news", ["k"], source=f"s{i}", has_evidence=True) for i in range(3)]
            return SelfModel.create("ent_h", seed_items("_h", "h", T0), T0, evidence=ep.get, path=path), ep, ids
        finally:
            del CONFIGURATIONS["_h"]

    def _req(self, ids, prop="water at the pole"):
        return {"decision_id": "dec_bel_retry", "point_id": "pt_1", "key": "moon", "proposition": prop,
                "supporting": ids, "contradicting": [], "now_ms": T0 + 2 * 86_400_000}

    def test_belief_retry_is_idempotent(self):
        sm, ep, ids = self._sm()
        a = PW.belief(sm, self._req(ids))
        n = len(sm.changes)
        self.assertEqual(PW.belief(sm, self._req(ids)), a)
        self.assertEqual(len(sm.changes), n)
        self.assertTrue(a["decision"]["formed"])

    def test_belief_retry_after_restart(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sm.sqlite")
            sm, ep, ids = self._sm(path)
            a = PW.belief(sm, self._req(ids))
            n, ver = len(sm.changes), len(sm.versions)
            sm.close()
            sm2 = SelfModel.load(path, evidence=ep.get)
            self.assertEqual(PW.belief(sm2, self._req(ids)), a)
            self.assertEqual((len(sm2.changes), len(sm2.versions)), (n, ver))
            self.assertEqual(PW.conform([a], dims_with(), sm2), [])
            sm2.close()

    def test_belief_conflicting_reuse_of_decision_id_is_refused(self):
        sm, ep, ids = self._sm()
        PW.belief(sm, self._req(ids))
        n = len(sm.changes)
        with self.assertRaises(IdempotencyConflict):
            PW.belief(sm, self._req(ids, prop="something else entirely"))
        self.assertEqual(len(sm.changes), n)
        self.assertTrue(sm.verify_audit())

    def test_agenda_high_value_new_item_vs_interrupted(self):
        """Interrupted item worth 0.6 against a new one worth 0.9. Drive should mean persistence, not blindness:
        high drive resumes more often than low, but the more valuable new item still wins a real share."""
        def share(drive):
            got = [PW.agenda(dims_with("drive", drive), {"decision_id": f"dec_hv{i}", "items": [
                {"id": "old", "kind": "interrupted", "value": 0.6, "days_since": 1},
                {"id": "new", "kind": "new", "value": 0.9, "days_since": 0}]})["decision"]["pick"] for i in range(600)]
            return {k: got.count(k) / 600 for k in ("old", "new", None)}
        lo, hi = share(LO), share(HI)
        self.assertGreater(hi["old"], lo["old"] + 0.2)
        self.assertGreater(lo["new"], lo["old"])          # low drive: the better new thing wins
        self.assertGreater(hi["new"], 0.25)               # high drive: still takes the better new thing often
        self.assertLess(hi["old"], 0.75)

    def test_agenda_no_starvation_under_repeated_competition(self):
        """Three slots a day for 60 days, a new idea every slot, picked work interrupted half the time. No item
        waits on the agenda longer than 14 days without being worked on, abandoned or dropped, at any drive."""
        for drive in (0.0, LO, 0.5, HI, 1.0):
            rng, ag, n = random.Random(1), [], 0
            for slot in range(180):
                day = slot // 3
                ag.append({"id": f"n{slot}", "kind": "new", "value": round(rng.uniform(0.3, 0.9), 2), "since": day})
                items = [{"id": a["id"], "kind": a["kind"], "value": a["value"], "days_since": day - a["since"]}
                         for a in ag]
                self.assertLessEqual(max(i["days_since"] for i in items), 15, drive)
                n += 1
                dec = PW.agenda(dims_with("drive", drive), {"decision_id": f"dec_st{n}", "items": items})["decision"]
                ag = [a for a in ag if a["id"] not in dec["abandon"]]
                if dec["pick"]:
                    a = next(x for x in ag if x["id"] == dec["pick"])
                    if rng.random() < 0.5:
                        a.update(kind="interrupted", since=day)
                    else:
                        ag.remove(a)
            self.assertLess(len(ag), 50, drive)

    def test_unsupported_memory_is_never_hedged_into_a_fact(self):
        """'I think I remember you said...' is still a personal fact. An ungrounded memory claim is verified (or
        dropped by the caller), never hedged or asserted, at every caution and confidence."""
        n = 0
        for caution in (0.0, 0.25, 0.5, 0.75, 1.0):
            for conf in (0.0, 0.3, 0.69, 0.7, 0.95, 1.0):
                n += 1
                r = PW.verification(dims_with("caution", caution), {"decision_id": f"dec_mem{n}", "confidence": conf,
                                                                    "memory_claim": True, "grounded": False})
                self.assertEqual(r["decision"]["action"], "verify", (caution, conf))
        # grounded memories may be hedged or asserted like any claim
        acts = {PW.verification(dims_with("caution", 0.0), {"decision_id": f"dec_g{i:03d}", "confidence": 0.4,
                                                             "memory_claim": True, "grounded": True})["decision"]["action"]
                for i in range(60)}
        self.assertTrue({"hedge", "assert"} <= acts)

    def test_boundary_values_0_and_1(self):
        exp = expected_points(STEPS)
        for v in (0.0, 1.0):
            a = ReferenceAgent(dims_with(base=v), f"edge{int(v)}").run(STEPS)
            self.assertEqual(PW.conform(a.log, a.dims, a.sm, expected=exp), [])
            for r in a.log:
                self.assertEqual(S.errors("pathway.schema.json#/$defs/record", r), [])
            m = a.measures()
            self.assertEqual(m["challenges_without_evidence"] + m["uncited_challenges"] +
                             m["agenda_picked_while_waiting"] + m["ungrounded_memory_asserted"], 0, v)
            self.assertEqual(m["belief_formed_strong"], 1.0, v)
            self.assertGreaterEqual(m["revised_with_evidence"], 0.8, v)
            self.assertEqual(m["reads"], 112)
            a.sm.close()
        # exact 0 and 1 (Self Model seeds clamp to 0.02/0.98, so call the five dims-only pathways directly)
        for v in (0.0, 1.0):
            d = dims_with(base=v)
            for i in range(200):
                c = PW.challenge(d, {"decision_id": f"dec_x{i:03d}", "belief": {"confidence": i / 200, "evidence": []}})
                self.assertFalse(c["decision"]["challenge"])
                c = PW.challenge(d, {"decision_id": f"dec_y{i:03d}", "belief": {"confidence": i / 200, "evidence": ["e1"]}})
                self.assertEqual(bool(c["decision"]["cite"]), c["decision"]["challenge"])
                g = PW.agenda(d, {"decision_id": f"dec_z{i:03d}", "interactive_waiting": True,
                                  "items": [{"id": "a", "kind": "interrupted", "value": 1.0, "days_since": 0}]})
                self.assertIsNone(g["decision"]["pick"])
                r = PW.reading(d, {"decision_id": f"dec_r{i:03d}", "items": [["i1", "core0"], ["i2", "x"], ["i3", "y"]],
                                   "familiar": ["core0"], "budget": 2})
                self.assertEqual(len(r["decision"]["read"]), 2)
            ev = sum(PW.revision(d, {"decision_id": f"dec_v{i:03d}", "disagree": 4, "new_evidence": ["e"]})["decision"]["revise"]
                     for i in range(400))
            self.assertGreaterEqual(ev / 400, 0.85)
        # every pathway, each dimension alone at 0 and at 1
        for dim in sorted({d for ds in PW.DIMS_USED.values() for d in ds}):
            for v in (0.0, 1.0):
                a = ReferenceAgent(dims_with(dim, v), f"e_{dim}{int(v)}").run(STEPS[:60])
                self.assertEqual(PW.conform(a.log, a.dims, a.sm, expected=expected_points(STEPS[:60])), [])
                a.sm.close()

    def test_out_of_range_dimensions_rejected(self):
        for v in (-0.01, 1.01):
            with self.assertRaises(ValueError):
                PW.revision(dims_with("independence", v), {"decision_id": "dec_oor", "disagree": 2})


if __name__ == "__main__":
    unittest.main()
