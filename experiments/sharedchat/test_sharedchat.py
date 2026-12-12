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

    def test_direct_question_answered_when_die_allows(self):
        ds = self.run_msgs([Message("q", 0, "u1", "@ai what is a hash function?")], 5, Policy(scale=1.2))
        self.assertTrue(any(d.action == "answer" for d in ds))

    def test_direct_question_can_be_skipped(self):
        ds = self.run_msgs([Message("q", 0, "u1", "@ai what is a hash function?")], 5, Policy(scale=0.01))
        self.assertFalse(any(d.speaks for d in ds))
        self.assertTrue(any(d.reason == "chose_silence" for d in ds))   # silence is an explicit decision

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
