"""Fast tests (no model, < 5 s): python3 -m unittest test_sharedchat"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sharedchat import metrics, sim                                    # noqa: E402
from sharedchat.core import Event, Message, is_question, mentions_ai   # noqa: E402
from sharedchat.decision import DecisionEngine, Policy                 # noqa: E402
from sharedchat.fake_discord import PERM_BITS, FakeDiscord, invite_url, permission_integer  # noqa: E402
from sharedchat.governance import AuditLog, Governor                   # noqa: E402
from sharedchat.intake import Intake                                   # noqa: E402
from sharedchat.observer import Observer                               # noqa: E402
from sharedchat.platform import Action                                 # noqa: E402
from sharedchat.speaker import FakeSpeaker                             # noqa: E402
from sharedchat.traces import TraceBuilder                             # noqa: E402


def feed(intake, msgs, until):
    evs = []
    for m in msgs:
        evs += intake.push(m)
    evs += intake.poll(until)
    return evs


class IntakeTest(unittest.TestCase):
    def test_dedup_repeat_and_burst(self):
        it = Intake()
        msgs = [Message("a", 0, "u1", "hello there friends"), Message("a", 0.2, "u1", "hello there friends"),
                Message("b", 1, "u2", "FREE STUFF"), Message("c", 1.5, "u2", "FREE STUFF"),
                Message("d", 2, "u2", "FREE STUFF")]
        evs = feed(it, msgs, 10)
        self.assertEqual(len(evs), 1)                      # one burst -> one event
        self.assertEqual(it.stats["transport_dup"], 1)
        self.assertEqual(it.stats["repeat"], 2)
        self.assertEqual(len(it.archive), 4)              # archive keeps everything but transport duplicates

    def test_fragmented_thought_is_one_utterance(self):
        it = Intake()
        obs = Observer(it.archive)
        lines = ["ok so", "what if we", "ran a chess", "tournament", "on saturdays", "with brackets"]
        msgs = [Message(f"m{i}", i * 0.8, "u1", t) for i, t in enumerate(lines)]
        for ev in feed(it, msgs, 20):
            obs.update(ev)
        self.assertEqual(obs.people["u1"]["utts"], 1)     # 6 messages, one thought
        self.assertIn("tournament", obs.topic)            # not discarded
        self.assertIn("chess", obs.topic)


class DecisionTest(unittest.TestCase):
    def setUp(self):
        self.it = Intake()
        self.obs = Observer(self.it.archive)

    def run_msgs(self, msgs, until, pol):
        eng = DecisionEngine(self.obs, pol)
        out = []
        for ev in feed(self.it, msgs, until):
            self.obs.update(ev)
            out.append(eng.decide(ev))
        out.append(eng.decide(Event(until + 30, [], {}, tick=True)))
        return out

    def test_direct_question_answered_or_silent_by_die(self):
        """A direct question is answered most of the time; silence is still an explicit, rolled decision.
        Talkativeness (scale) doesn't change the odds for direct questions (fixed headroom, capped at 0.98)."""
        def outs(**kw):
            o = []
            for seed in range(40):
                self.setUp()
                ds = self.run_msgs([Message("q", 0, "u1", "@ai what is a hash function?")], 5, Policy(seed=seed, **kw))
                o.append("answer" if any(d.action == "answer" for d in ds) else
                         "silence" if any(d.reason == "chose_silence" for d in ds) else "other")
            return o
        quiet = outs(scale=0.01)
        self.assertGreaterEqual(quiet.count("answer"), 0.9 * len(quiet))      # talkativeness doesn't lower it
        self.assertEqual(quiet.count("other"), 0)
        low = outs(scale=0.01, direct_headroom=0.5)                          # silence is still a rolled decision
        self.assertGreater(low.count("silence"), 0)
        self.assertEqual(low.count("other"), 0)

    def test_people_talking_defers(self):
        lines = ["are you coming saturday?", "maybe, depends on work", "we're doing board games", "which cafe?",
                 "the one near the station", "ok I'm in"]
        msgs = [Message(f"m{i}", i * 5, "ab"[i % 2], t) for i, t in enumerate(lines)]
        eng = DecisionEngine(self.obs, Policy(scale=50))
        for ev in feed(self.it, msgs, 31):
            self.obs.update(ev)
        self.assertTrue(self.obs.dyad(31))

    def test_question_detection(self):
        self.assertTrue(is_question("@ai what's the capital? my friend says sydney"))
        self.assertTrue(mentions_ai("hold on, is the ai a real person?"))
        self.assertFalse(mentions_ai("the paint is drying"))


class GovernanceTest(unittest.TestCase):
    def setUp(self):
        self.ad = FakeDiscord()
        self.gov = Governor(self.ad, owner="boss")

    def test_never_and_approval(self):
        self.assertEqual(self.gov.submit(Action("manage_roles", reason="x"))["status"], "refused")
        r = self.gov.submit(Action("ban", "general", target_user="troll", reason="abuse"))
        self.assertEqual(r["status"], "pending")
        self.assertNotIn("status", self.ad.members.get("troll", {}))
        self.assertEqual(self.gov.owner_command("troll", f"!ai approve {r['id']}"), "Only the owner can do that.")
        self.gov.owner_command("boss", f"!ai approve {r['id']}")
        self.assertEqual(self.ad.members["troll"]["status"], "ban")

    def test_limits_pause_undo(self):
        g = self.gov
        self.assertEqual(g.submit(Action("timeout", "general", target_user="x", seconds=3600))["status"], "refused")
        for i in range(2):
            self.assertEqual(g.submit(Action("create_room", f"room{i}"))["status"], "done")
        self.assertEqual(g.submit(Action("create_room", "room9"))["status"], "refused")   # 2 per day
        g.owner_command("boss", "!ai pause")
        self.assertEqual(g.submit(Action("say", "general", "hi"))["status"], "refused")
        g.owner_command("boss", "!ai resume")
        r = g.submit(Action("archive_room", "room0"))
        self.assertTrue(self.ad.channels["room0"]["archived"])
        g.owner_command("boss", f"!ai undo {r['id']}")
        self.assertFalse(self.ad.channels["room0"]["archived"])
        self.assertEqual(g.submit(Action("archive_room", "rules"))["status"], "refused")  # protected

    def test_audit_chain_detects_edits(self):
        self.gov.submit(Action("say", "general", "hello"))
        self.gov.submit(Action("delete_message", "general", target_eid="m1", reason="spam"))
        self.assertTrue(AuditLog.verify(self.gov.log.entries))
        entries = [dict(e) for e in self.gov.log.entries]
        entries[1]["text"] = "edited"
        self.assertFalse(AuditLog.verify(entries))

    def test_permissions(self):
        self.assertFalse(permission_integer() & PERM_BITS["ADMINISTRATOR"])
        self.assertFalse(permission_integer() & PERM_BITS["MANAGE_GUILD"])
        self.assertFalse(permission_integer() & PERM_BITS["MANAGE_ROLES"])
        self.assertIn("permissions=", invite_url("123"))
        ad = FakeDiscord(perms=["SEND_MESSAGES", "VIEW_CHANNEL"])
        self.assertIn("missing permission", ad.perform(Action("create_room", "x"))["error"])


class SimTest(unittest.TestCase):
    def test_two_day_run(self):
        ev, w = TraceBuilder(days=2, seed=1).build()
        res, gov, ad = sim.make(FakeSpeaker(seed=1), Policy(seed=1), seed=1)
        d = sim.run(ev, res, ad, seed=1)
        m = metrics.compute(d, w, res, ad, gov, 2)
        self.assertLess(m["pct_messages_triggering_inference"], 20)
        self.assertTrue(m["audit"]["chain_ok"])
        self.assertEqual(m["spam"]["false_deletes"], 0)
        self.assertGreater(m["decisions"].get("follow", 0), m["ai_posts"])   # silence is the common case
        # deterministic: same seed, same result
        res2, gov2, ad2 = sim.make(FakeSpeaker(seed=1), Policy(seed=1), seed=1)
        ev2, w2 = TraceBuilder(days=2, seed=1).build()
        m2 = metrics.compute(sim.run(ev2, res2, ad2, seed=1), w2, res2, ad2, gov2, 2)
        self.assertEqual(m["ai_posts"], m2["ai_posts"])


class DayTest(unittest.TestCase):
    def test_availability_follows_day_md(self):
        from sharedchat.day import Presence
        pr = Presence()
        moods = {"general": "quiet", "random": "conflict", "games": "quiet"}
        m = lambda r: moods.get(r, "quiet")
        pr.see("ana", 0, "general")
        self.assertTrue(pr.available("ana", 1700, m, "general", True))         # present = last 30 min
        self.assertFalse(pr.available("ana", 1900, m, "general", True))
        self.assertFalse(pr.available("ana", 100, m, "random", True))          # target room in conflict
        self.assertFalse(pr.available("ana", 100, m, "general", False))        # target room not quiet
        pr.see("bo", 90, "games")
        pr.see("ana", 100, "games")                                            # live conversation in #games
        self.assertFalse(pr.available("ana", 120, m, "general", True))         # engaged elsewhere
        self.assertTrue(pr.available("ana", 120, m, "games", True))            # ... but not elsewhere for #games

    def test_curve_learned_needs_span_of_data(self):
        from sharedchat.day import ActivityCurve
        c = ActivityCurve(min_days=14)
        c.see(0)
        c.see(3 * 86400)
        self.assertFalse(c.learned(20 * 86400))      # 20 days elapsed, only 3 days of data
        c.see(15 * 86400)
        self.assertTrue(c.learned(15 * 86400))
        self.assertEqual(c.describe()["learned"], c.learned())

    def test_threads_and_sensitivity(self):
        from sharedchat.day import Threads
        th = Threads()
        self.assertIsNotNone(th.extract(Message("a", 0, "u", "baking my first sourdough loaf tomorrow, wish me luck"), "g"))
        self.assertIsNotNone(th.extract(Message("b", 0, "u", "I've got a job interview on friday, nervous"), "g"))
        self.assertIsNone(th.extract(Message("c", 0, "u", "got a doctor appointment tomorrow about my back, not looking forward to it"), "g"))
        self.assertIsNone(th.extract(Message("d", 0, "u", "the weather is nice"), "g"))
        self.assertEqual(th.refused_sensitive, 1)

    def test_mood_and_curve(self):
        from sharedchat.day import ActivityCurve, room_mood
        ms = [Message("1", 0, "a", "that's just wrong"), Message("2", 5, "b", "no you're wrong!!")]
        self.assertEqual(room_mood(ms, 30), "conflict")
        self.assertEqual(room_mood([Message("3", 0, "a", "rough day, not doing great")], 30), "vulnerable")
        c = ActivityCurve(min_days=2)
        for d in range(3):
            for h in (19, 20, 21, 22):
                for k in range(10):
                    c.see(d * 86400 + h * 3600 + k * 60)
        self.assertEqual(c.mode(3 * 86400 + 20 * 3600), "active")
        self.assertEqual(c.mode(3 * 86400 + 9 * 3600 + 1), "sleeping")   # learned: this community sleeps in the morning

    def test_day_checks(self):
        ev, w = TraceBuilder(days=4, seed=2, idle_days=(3,)).build()
        res, gov, ad = sim.make(FakeSpeaker(seed=2), Policy(seed=2), seed=2)
        d = sim.run(ev, res, ad, seed=2, until=4 * 86400)
        m = metrics.day_metrics(d, w, res, 4)
        self.assertEqual(m["posts_into_empty_server"], 0)
        self.assertLessEqual(m["unprompted_max_per_hour"], 6)
        self.assertEqual(m["threads"]["sensitive_stored"], 0)
        self.assertLessEqual(m["callbacks"]["max_per_person_day"], 1)
        self.assertEqual(m["callbacks"]["posted"], m["callbacks"]["grounded_on_real_plan"])
        self.assertGreater(m["pursuits"]["started"] + m["intentions"]["created"], 0)   # it thinks...
        self.assertGreater(sum(1 for x in m["days"][3]["inner"]), 0)      # ...even on a day nobody talks to it


class SpeakerFormatTest(unittest.TestCase):
    def test_lines_seen_with_the_real_9b(self):
        """Laptop run at 155f31d: the 9B echoed a member as its answer and addressed itself."""
        from sharedchat.resident import format_problem
        recent = [("sol", "almost, two chapters left"), ("ade", "what should we name the bot?")]
        self.assertEqual(format_problem("sol: almost, two chapters left", recent)[1], "speaks_as_member")
        self.assertEqual(format_problem("almost, two chapters left!", recent)[1], "echoes_member")
        self.assertEqual(format_problem('@ai how about "GlitchyGalaxy"?', recent)[1], "addresses_itself")
        self.assertEqual(format_problem("ai: GlitchyGalaxy sounds fun", recent), ("GlitchyGalaxy sounds fun", None))
        self.assertEqual(format_problem("Two chapters left is close, sol!", recent)[1], None)


class FourTests(unittest.TestCase):
    """DAY.md 0.6: the four resident tests (fake speaker). Slower (~15 s), so they run as one test each."""

    def _ok(self, name):
        import run_tests4
        checks, _ = run_tests4.TESTS[name](0)
        bad = [c for c in checks if not c["pass"]]
        self.assertFalse(bad, bad)

    def test_empty_week(self):
        self._ok("empty")

    def test_two_communities(self):
        self._ok("two")

    def test_ignored_resident(self):
        self._ok("ignored")

    def test_returning_friend(self):
        self._ok("returning")

    def test_held_mentions(self):
        import run_tests4
        res, d, m, base, _ = run_tests4.go(6, 0, idle_days=(5,))
        h = m["held_mentions"]
        self.assertEqual(h["held"], 2)                       # two night-owl mentions at 03:30
        self.assertEqual(h["held_dropped"], 1)               # one was answered by another night owl
        self.assertEqual(h["held_answered_on_wake"], 1)
        self.assertEqual(m["threads"]["false_threads"], 0)
        self.assertEqual(m["threads"]["sensitive_stored"], 0)


@unittest.skipUnless(os.environ.get("ENTITY_DIR"), "set ENTITY_DIR=<path to experiments/entity on branch a2qqwr>")
class PathwayTest(unittest.TestCase):
    """pathway/0.1 wired in: decisions replay, coverage catches a bypass, revision and verification paths."""

    def setUp(self):
        import run_pathways
        self.ent = os.path.abspath(os.environ["ENTITY_DIR"])
        self.res, self.d, self.w, self.pw, self.pts, self.problems = run_pathways.go(self.ent, days=8, seed=1)

    def test_replays_with_full_coverage(self):
        self.assertEqual(self.problems, [])
        self.assertEqual({p["pathway"] for p in self.pts} >= {"reading", "belief", "agenda", "challenge",
                                                              "verification"}, True)

    def test_every_visible_post_was_verified(self):
        posted = self.res.gov.adapter.posted
        self.assertEqual(self.pw.unverified_posts(posted), [])
        self.assertTrue(any(p.get("nonce") for p in posted))
        # a post that skipped verification (e.g. a template sent straight to the adapter) is caught
        from sharedchat.platform import Action
        self.res.gov.adapter.perform(Action("say", "general", "template line", meta={"nonce": "genFAKE"}))
        self.assertEqual(len(self.pw.unverified_posts(self.res.gov.adapter.posted)), 1)

    def test_bypass_is_caught(self):
        drop = next(r for r in self.pw.log if r["pathway"] == "challenge")
        log = [r for r in self.pw.log if r is not drop]
        probs = self.pw.PW.conform(log, self.pw.dims, self.pw.sm, expected=self.pts)
        self.assertTrue(any("missing invocation: challenge" in p[1] for p in probs), probs)

    def test_revision_and_verification(self):
        from sharedchat.platform import PEvent
        res, pw = self.res, self.pw
        t = 8 * 86400 + 3600
        # a belief in the Self Model, formed through the belief pathway from 3 independent sources
        eps = [pw.ep.add(7, "claim", [f"src{i}"], "feed", ["synth"], source=f"src{i}", has_evidence=True)
               for i in range(3)]
        pw.call("belief", "pt_test_b", key="synth", proposition="analog warmth is real -> yes", supporting=eps,
                contradicting=[], now_ms=pw.ms(t - 60))
        self.assertIsNotNone(pw.sm.get("belief", "synth"))
        res.kn["synth"] = {"stance": +1, "confidence": 0.8, "evidence": eps, "t": t - 60}
        for i in range(6):          # new evidence revises with p 0.9 for every setting
            res.on_event(PEvent("sim", "general", f"mPB{i}", t + i, "tomas", "msg",
                                "@ai nah, I don't buy that about synth, the blind listening test says otherwise",
                                None, {}))
            rec = pw.log[-1]
            self.assertEqual(rec["pathway"], "revision")
            self.assertEqual(rec["inputs"]["new_evidence"], ["sy3"])
            if rec["decision"]["revise"]:
                break
        self.assertTrue(rec["decision"]["revise"])
        # the revision reaches the Self Model (one source of truth), with a change id derived from the decision
        self.assertIsNone(pw.sm.get("belief", "synth"))
        self.assertEqual(res.kn["synth"]["stance"], 0)
        self.assertIn("chg_" + rec["decision_id"][4:], pw.sm.by_change)
        # an "I remember" line with nothing behind it is never asserted
        from sharedchat.resident import Job
        j = Job(1, t, "general", "contribute", meta={"nonce": "genT1"})
        out = res._pw_verify(j, t, "I remember you said you hate synths")
        self.assertEqual(self.pw.log[-1]["decision"]["action"], "verify")
        self.assertIsNone(out)


@unittest.skipUnless(os.environ.get("EAS_ACTIVITY"), "set EAS_ACTIVITY=<path to experiments/eas/activity.py>")
class EASTest(unittest.TestCase):
    def test_activities_go_through_eas(self):
        from sharedchat import eas_bridge
        ev, w = TraceBuilder(days=2, seed=1).build()
        res, gov, ad = sim.make(FakeSpeaker(seed=1), Policy(seed=1), seed=1)
        mgr = eas_bridge.attach(res, os.environ["EAS_ACTIVITY"])
        sim.run(ev, res, ad, seed=1)
        self.assertGreater(mgr.counts.get("submitted_direct", 0), 0)
        self.assertGreater(mgr.counts.get("done_consider", 0) + mgr.counts.get("submitted_community", 0), 0)
        self.assertFalse(mgr.live)                     # every accepted activity finished or was cancelled


if __name__ == "__main__":
    unittest.main()
