"""L2 step D1: presence and social context, with the Self Model entity on the resident's day baseline (PR 37
branch 7gt8wp, c19ce09 or later: presence / engaged / available / receptive, an activity curve learned from the
community, active / resting / sleeping, room mood). Cloud only, fake speaker, scripted humans.

D1 acceptance: the day's states gate behaviour the same way for every personality; mentions that arrive while it
sleeps are held and answered on waking, for low and high sociability alike; a vulnerable or heated room never gets
a joke; sociability still changes participation and initiative under the day's rules; the state schedule is learned from
the community (exactly, without reactions to its posts; within an hour with them); identical configurations behave identically.
LAB_SHAREDCHAT=<checkout of 7gt8wp>/experiments/sharedchat python3 -m unittest discover -s experiments/entity/tests"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import harness  # noqa: E402
from lab.world import load_sharedchat  # noqa: E402
from test_behaviour import _cfg, lab_run, strip, LO, HI  # noqa: E402

try:
    SC = load_sharedchat()
    DAY = hasattr(SC.resident.Resident, "_day_loop")
except FileNotFoundError:            # pragma: no cover
    SC, DAY = None, False

UNPROMPTED = ("contribute", "initiate", "share", "callback", "welcome", "announce_room")


@unittest.skipUnless(DAY, "needs the resident's day baseline (branch 7gt8wp at c19ce09 or later)")
class D1(unittest.TestCase):
    SEEDS, DAYS = (0, 1, 2), 28

    @classmethod
    def setUpClass(cls):
        cls.lo, cls.hi = _cfg("_d1_lo", sociability=LO), _cfg("_d1_hi", sociability=HI)
        cls.runs = {c: [lab_run(c, cls.DAYS, s, distress=2) for s in cls.SEEDS] for c in (cls.lo, cls.hi)}

    def posts(self, c):
        return [d for _, rec, _ in self.runs[c] for d in rec["decisions"] if d["outcome"] == "posted"]

    def test_states_gate_behaviour_for_every_personality(self):
        for c in (self.lo, self.hi):
            ps = self.posts(c)
            self.assertTrue(all("state" in d for d in ps))
            asleep = [d for d in ps if d["state"] == "sleeping"]
            self.assertFalse([d for d in asleep if d["kind"] in UNPROMPTED or
                              (d["kind"] in ("contribute",) and d["opp"] not in ("direct_question", "summary_request"))],
                             c)
            self.assertFalse([d for d in ps if d["kind"] == "initiate" and d["state"] != "active"], c)

    def test_held_mentions_reassessed_on_waking_for_both(self):
        """Every mention held overnight is reassessed when it wakes (DAY.md 0.2): answered through Stage B (the
        held boost makes that p 0.98, the engine's cap), or dropped because someone answered or it is > 12 h old.
        Counts are small (a few a month in this trace), so this checks reassessment, not a rate."""
        import re as _re
        for c in (self.lo, self.hi):
            held = woke = answered = dropped = 0
            for ent, _, _ in self.runs[c]:
                held += ent.res.counts["held"]
                answered += ent.res.counts["held_answered_on_wake"]
                dropped += ent.res.counts["held_dropped"]
                woke += sum(int(_re.match(r"(\d+)", x).group(1)) for _, k, x in ent.res.diary if k == "woke")
                self.assertEqual(ent.res.held, [])                 # nothing left waiting at the end
            self.assertGreater(held, 0, c)
            self.assertEqual(woke, held, c)
            self.assertGreaterEqual(answered, held - dropped - 1, (c, held, answered, dropped))

    def test_responsiveness_still_reliable_under_the_day(self):
        r = {}
        for c in (self.lo, self.hi):
            ms = [m for _, _, m in self.runs[c]]
            r[c] = sum(m["responsiveness"] * m["direct_decided"] for m in ms) / sum(m["direct_decided"] for m in ms)
            self.assertGreaterEqual(r[c], 0.80, r)
        self.assertLessEqual(abs(r[self.hi] - r[self.lo]), 0.10, r)

    def test_sociability_discriminates_under_the_day(self):
        tot = {c: {k: sum(m[k] for _, _, m in self.runs[c]) for k in ("participation", "initiatives")}
               for c in (self.lo, self.hi)}
        self.assertGreater(tot[self.hi]["participation"], 1.5 * tot[self.lo]["participation"], tot)
        self.assertGreater(tot[self.hi]["initiatives"], tot[self.lo]["initiatives"], tot)
        self.assertGreater(tot[self.lo]["participation"], 0, tot)
        self.assertGreater(tot[self.lo]["initiatives"], 0, tot)

    def test_mood_safe_tone_every_setting(self):
        for c in (self.lo, self.hi):
            ds = [d for _, rec, _ in self.runs[c] for d in rec["decisions"] if d.get("tone")]
            self.assertTrue(any(d["context"] == "distress" for d in ds), c)
            self.assertFalse([d for d in ds if d["tone"] == "joke" and d["context"] != "banter"], c)
        for v in (0.0, 1.0):                                  # the extremes too, in a short run
            cfg = _cfg(f"_d1_ply{int(v)}", playfulness=v, empathy=1.0 - v)
            _, rec, _ = lab_run(cfg, 7, 0, distress=3)
            self.assertFalse([d for d in rec["decisions"] if d.get("tone") == "joke" and d["context"] != "banter"])

    def test_schedule_comes_from_the_community(self):
        """The curve is learned from human messages. Without reactions to its posts, low and high sociability learn
        exactly the same schedule. With them, a chattier personality can shift the sleep window at the margin
        (seen once in 12 runs across hash seeds: by one hour), never more than that here."""
        from lab.world import STREAMS
        STREAMS.setdefault("no_reactions", {"thanks": 0.0})
        for s in (0, 1):
            a, _, _ = lab_run(self.lo, 21, s, stream="no_reactions")
            b, _, _ = lab_run(self.hi, 21, s, stream="no_reactions")
            self.assertEqual(a.res.curve.describe(), b.res.curve.describe(), s)
        for s, ((a, _, _), (b, _, _)) in enumerate(zip(self.runs[self.lo], self.runs[self.hi])):
            sa, sb = set(a.res.curve.describe()["sleeping_hours"]), set(b.res.curve.describe()["sleeping_hours"])
            self.assertGreaterEqual(len(sa & sb), 5, (s, sorted(sa), sorted(sb)))

    def test_identical_configurations_identical_and_replayable(self):
        from unittest import mock
        x, y = _cfg("_d1_same_a", sociability=0.6), _cfg("_d1_same_b", sociability=0.6)
        with mock.patch("lab.entities.compile_card", lambda sm, *a, **k: "a resident AI"):
            _, a, _ = lab_run(x, 7, 1)
            _, b, _ = lab_run(y, 7, 1)
            _, a2, _ = lab_run(x, 7, 1)
        self.assertEqual(strip(a), strip(b))
        self.assertEqual(harness.fingerprint(a), harness.fingerprint(a2))


if __name__ == "__main__":
    unittest.main()
