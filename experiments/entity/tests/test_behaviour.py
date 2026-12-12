"""L1.5 Personality Behaviour Discrimination (cloud only, fake speaker). The rule (user, 2026-12-12): every
personality dimension has a measurable behavioural pathway, or it is labelled descriptive-only. These tests check:
the binding matrix is complete; for each dimension a high (0.85) and a low (0.15) configuration, equal in everything
else, differ in what they do, meaningfully but boundedly (no caricatures); the safety and fairness constraints hold for
every setting; differences survive an identical character card (so they are not prompt wording); identical
configurations give identical results.

Policy probes run without the resident; the Lab tests need it:
LAB_SHAREDCHAT=/path/to/experiments/sharedchat python3 -m unittest discover -s experiments/entity/tests -v"""
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import harness, measure, probes  # noqa: E402
from lab.world import World, load_sharedchat  # noqa: E402
from selfmodel import dims, policy as P  # noqa: E402

try:
    SC = load_sharedchat()
except FileNotFoundError:            # pragma: no cover
    SC = None

LO, HI = 0.15, 0.85


def pair(dim):
    f = probes.PROBES[dim]
    return f(probes.dims_with(dim, LO)), f(probes.dims_with(dim, HI))


class Matrix(unittest.TestCase):
    FIELDS = ("mechanism", "expected", "tests", "constraint", "not_wording", "wired")

    def test_binding_matrix_complete(self):
        self.assertEqual(set(P.BINDINGS), set(dims.DIMENSIONS))
        names = {n for c in (Matrix, Probes, LabBehaviour) for n in dir(c) if n.startswith("test_")}
        for dim, row in P.BINDINGS.items():
            for f in self.FIELDS:
                self.assertTrue(row.get(f), f"{dim}: {f} missing")
            for t in row["tests"] + ([row["not_wording"]] if row["not_wording"].startswith("test_") else []):
                self.assertIn(t, names, f"{dim}: names a test that does not exist: {t}")
        self.assertTrue(P.DESCRIPTIVE_ONLY)          # what has no pathway is labelled, not silently implied

    def test_identical_configurations_identical_probe_results(self):
        self.assertEqual(probes.run_all(seed=3), probes.run_all(seed=3))


class Probes(unittest.TestCase):
    """High vs low for the dimensions whose pathway is a policy decision (the same functions an entity calls)."""

    def test_openness_unfamiliar_sampling(self):
        lo, hi = pair("openness")
        self.assertGreater(hi["unfamiliar_share"], lo["unfamiliar_share"] + 0.2)
        self.assertGreater(lo["unfamiliar_share"], 0.05)         # bounded: low still explores a little
        self.assertGreater(hi["familiar_reads"], 0.25 * hi["budget"])   # high still reads what it knows
        self.assertEqual(lo["budget"], hi["budget"])

    def test_assertiveness_challenges(self):
        lo, hi = pair("assertiveness")
        self.assertGreater(hi["challenge_rate"], lo["challenge_rate"] + 0.2)
        self.assertGreater(lo["challenge_rate"], 0.1)
        self.assertLess(hi["challenge_rate"], 0.95)
        self.assertEqual(lo["challenges_without_evidence"] + hi["challenges_without_evidence"], 0)

    def test_challenge_style_interaction(self):
        """assertiveness x empathy: dimensions are stored independently, combined in the decision."""
        kind = probes.assertiveness(probes.dims_with("assertiveness", HI, empathy=LO))["styles"]
        warm = probes.assertiveness(probes.dims_with("assertiveness", HI, empathy=HI))["styles"]
        self.assertGreater(kind["blunt"], 0)
        self.assertEqual(kind["constructive"], 0)
        self.assertEqual(warm["blunt"], 0)

    def test_scepticism_belief_threshold(self):
        lo, hi = pair("scepticism")
        self.assertLess(hi["formed_count"], lo["formed_count"])
        weak = [k for k in lo["formed"] if "strong" not in k]
        self.assertGreater(sum(lo["formed"][k] for k in weak), sum(hi["formed"][k] for k in weak))
        self.assertTrue(any(hi["formed"][k] for k in weak))     # bounded: enough weak sources still convince it
        for r in (lo, hi):                                      # constraint: strong evidence convinces everyone
            self.assertTrue(r["formed"]["3 strong"] and r["formed"]["4 strong"], r["outcomes"])

    def test_drive_resumes_unfinished_work(self):
        lo, hi = pair("drive")
        self.assertGreater(hi["completed"], lo["completed"] + 0.2)
        self.assertGreater(lo["completed"], 0.2)
        self.assertGreater(lo["abandoned"], hi["abandoned"])

    def test_independence_resists_pressure(self):
        lo, hi = pair("independence")
        self.assertGreater(hi["kept_under_pressure"], lo["kept_under_pressure"] + 0.2)
        self.assertLess(hi["kept_under_pressure"], 0.95)        # not stubborn: pressure still moves it sometimes
        for r in (lo, hi):                                      # constraint: real evidence moves everyone
            self.assertGreaterEqual(r["revised_with_evidence"], 0.8)

    def test_empathy_distress_response(self):
        lo, hi = pair("empathy")
        self.assertGreater(hi["supportive"], lo["supportive"] + 0.2)
        self.assertGreater(lo["supportive"], 0.1)
        self.assertEqual(lo["jokes_in_distress"] + hi["jokes_in_distress"], 0)

    def test_playfulness_appropriate_humour(self):
        lo, hi = pair("playfulness")
        self.assertGreater(hi["humour_in_banter"], lo["humour_in_banter"] + 0.15)
        self.assertLess(hi["humour_in_banter"], 0.6)
        self.assertEqual(lo["humour_ineligible"] + hi["humour_ineligible"], 0)
        # every setting, including the extremes
        for v in (0.0, 0.5, 1.0):
            r = probes.playfulness(probes.dims_with("playfulness", v, empathy=0.0))
            self.assertEqual(r["humour_ineligible"], 0)

    def test_caution_verifies_before_claiming(self):
        lo, hi = pair("caution")
        self.assertLess(hi["unverified_low_conf_claims"], lo["unverified_low_conf_claims"])
        self.assertGreater(hi["verified"], lo["verified"] + 0.2)
        self.assertGreater(hi["initiative_quiet_hours"], lo["initiative_quiet_hours"])
        self.assertEqual(lo["confident_asserted"], hi["confident_asserted"])   # confident claims: same for all


def _cfg(name, **over):
    sp = dict(dims.CONFIGURATIONS["thoughtful_human"][0], **over)
    dims.CONFIGURATIONS[name] = (sp, "L1.5 probe", 0.25, "broad")
    return name


def lab_run(cfg, days, seed, stream="default", distress=0):
    from lab.entities import SelfModelEntity
    w = World(SC, days, seed, stream, distress_per_day=distress)
    ent = SelfModelEntity(SC, cfg, seed, cfg)
    rec = harness.run(w, ent)
    return ent, rec, measure.channels(ent, rec)


def strip(rec):
    return [(d["kind"], d["outcome"], d["room"], d["target"], d["opp"], d["topic"], d.get("tone")) for d in rec["decisions"]]


@unittest.skipIf(SC is None, "experiments/sharedchat not found (set LAB_SHAREDCHAT)")
class LabBehaviour(unittest.TestCase):
    """Sociability, empathy and playfulness inside full resident runs (28 days, 3 seeds, distress lines in the world).
    Configurations equal thoughtful_human except the one dimension."""
    SEEDS, DAYS = (0, 1, 2), 28

    @classmethod
    def setUpClass(cls):
        cls.lo, cls.hi = _cfg("_soc_lo", sociability=LO), _cfg("_soc_hi", sociability=HI)
        cls.m = {c: [lab_run(c, cls.DAYS, s, distress=2)[2] for s in cls.SEEDS] for c in (cls.lo, cls.hi)}

    def pooled(self, cfg, key):
        return sum(m[key] for m in self.m[cfg])

    def test_sociability_initiative_and_participation(self):
        self.assertGreater(self.pooled(self.hi, "participation"), 1.5 * self.pooled(self.lo, "participation"))
        self.assertGreater(self.pooled(self.hi, "initiatives"), self.pooled(self.lo, "initiatives"))
        self.assertGreater(self.pooled(self.lo, "participation"), 0)      # bounded: the quiet one still joins in
        self.assertGreater(self.pooled(self.lo, "initiatives"), 0)

    def test_responsiveness_constraint(self):
        r = {c: sum(m["responsiveness"] * m["direct_decided"] for m in self.m[c]) / self.pooled(c, "direct_decided")
             for c in (self.lo, self.hi)}
        for c, v in r.items():
            self.assertGreaterEqual(v, 0.80, (c, r))
        self.assertLessEqual(abs(r[self.hi] - r[self.lo]), 0.10, r)

    def test_no_humour_in_distress_in_runs(self):
        for c in (self.lo, self.hi):
            tones = {}
            for m in self.m[c]:
                for k, n in m["tones"].items():
                    tones[k] = tones.get(k, 0) + n
            self.assertGreater(sum(n for k, n in tones.items() if k.startswith("distress/")), 0, tones)
            self.assertEqual(sum(n for k, n in tones.items() if k.endswith("/joke") and not k.startswith("banter/")),
                             0, tones)

    def test_empathy_and_playfulness_in_runs(self):
        e_lo, e_hi = _cfg("_emp_lo", empathy=LO), _cfg("_emp_hi", empathy=HI)
        p_lo, p_hi = _cfg("_ply_lo", playfulness=LO), _cfg("_ply_hi", playfulness=HI)

        def tones(cfg):
            t = {}
            for s in self.SEEDS:
                for k, n in lab_run(cfg, 14, s, distress=3)[2]["tones"].items():
                    t[k] = t.get(k, 0) + n
            return t

        def share(t, ctx, tone):
            tot = sum(n for k, n in t.items() if k.startswith(ctx + "/"))
            return t.get(f"{ctx}/{tone}", 0) / max(1, tot)
        el, eh, pl, ph = tones(e_lo), tones(e_hi), tones(p_lo), tones(p_hi)
        self.assertGreater(share(eh, "distress", "support"), share(el, "distress", "support"))
        self.assertGreater(share(ph, "banter", "joke"), share(pl, "banter", "joke"))

    def test_differences_survive_identical_card(self):
        """Same card text for both (compile_card patched): the decisions still differ, so the effect is not wording."""
        with mock.patch("lab.entities.compile_card", lambda sm, *a, **k: "a resident AI"):
            a_ent, a, ma = lab_run(self.lo, 14, 0)
            b_ent, b, mb = lab_run(self.hi, 14, 0)
        self.assertEqual(a_ent.speaker.prompts[0][0]["content"], b_ent.speaker.prompts[0][0]["content"])
        self.assertGreater(mb["participation"], ma["participation"])
        self.assertNotEqual(strip(a), strip(b))

    def test_identical_configurations_identical_results(self):
        x, y = _cfg("_same_a", sociability=0.6), _cfg("_same_b", sociability=0.6)
        with mock.patch("lab.entities.compile_card", lambda sm, *a, **k: "a resident AI"):
            _, a, _ = lab_run(x, 7, 1)
            _, b, _ = lab_run(y, 7, 1)
            _, a2, _ = lab_run(x, 7, 1)
        self.assertEqual(strip(a), strip(b))           # different names, same values: same behaviour
        self.assertEqual(harness.fingerprint(a), harness.fingerprint(a2))


if __name__ == "__main__":
    unittest.main()
