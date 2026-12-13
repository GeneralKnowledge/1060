"""Evolution Lab L1 harness tests: control isolation, deterministic replay, no accidental autonomy, persistence of a
run's Self Model, and what personality does and does not reach yet. Needs the resident package (PR 37):
LAB_SHAREDCHAT=/path/to/experiments/sharedchat python3 -m unittest discover -s experiments/entity/tests -v"""
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from lab import harness, measure  # noqa: E402
from lab.entities import ControlEntity, SelfModelEntity, T0_MS  # noqa: E402
from lab.world import World, load_sharedchat  # noqa: E402
from selfmodel import SelfModel  # noqa: E402
from test_selfmodel import valid  # noqa: E402

try:
    SC = load_sharedchat()
except FileNotFoundError as e:       # pragma: no cover
    SC, WHY = None, str(e)

CARD_MARKERS = ("Values:", "Temperament:", "At heart:", "Style (")


def run(cfg, days=3, seed=0, stream="default", out=None, path=None):
    w = World(SC, days, seed, stream)
    ent = ControlEntity(SC, "control", seed) if cfg == "control" else SelfModelEntity(SC, cfg, seed, cfg, path=path)
    return w, ent, harness.run(w, ent, out)


@unittest.skipIf(SC is None, "experiments/sharedchat not found (set LAB_SHAREDCHAT)")
class Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {c: run(c) for c in ("control", "thoughtful_human", "x_withdrawn")}

    def test_control_isolation(self):
        w, ctl, rec = self.runs["control"]
        self.assertFalse(hasattr(ctl, "sm"))
        self.assertIs(type(ctl.res.identity), SC.resident.Identity)          # PR 37's own Identity, unchanged
        self.assertIs(type(ctl.res), SC.resident.Resident)
        self.assertTrue(ctl.speaker.prompts)
        for msgs in ctl.speaker.prompts:                                     # no Self Model card ever reaches it
            sys_prompt = msgs[0]["content"]
            self.assertFalse(any(m in sys_prompt for m in CARD_MARKERS), sys_prompt[:300])
        _, sm_ent, _ = self.runs["thoughtful_human"]
        self.assertIsNot(sm_ent.speaker, ctl.speaker)
        self.assertIsNot(sm_ent.speaker.inner, ctl.speaker.inner)
        self.assertTrue(all(any(m in msgs[0]["content"] for m in CARD_MARKERS) for msgs in sm_ent.speaker.prompts))
        # the control behaves the same whether or not a Self Model entity ran in the same process before it
        _, _, again = run("control")
        self.assertEqual(harness.fingerprint(again), harness.fingerprint(rec))

    def test_replay_across_processes_with_pinned_hash_seed(self):
        """Within a process replay is exact. Across processes the resident's set iteration makes output depend on
        Python's hash seed (found 2026-12-13 in PR 37's topic ties), so runners pin PYTHONHASHSEED=0. Two separate
        processes with the pinned seed give the same fingerprint."""
        code = ("import sys; sys.path.insert(0, %r)\n"
                "from lab import harness\nfrom lab.entities import SelfModelEntity\nfrom lab.world import World, load_sharedchat\n"
                "sc = load_sharedchat(); w = World(sc, 3, 1)\n"
                "print(harness.fingerprint(harness.run(w, SelfModelEntity(sc, 'thoughtful_human', 1, 'thoughtful_human'))))") % HERE
        env = {**os.environ, "PYTHONHASHSEED": "0"}
        outs = {subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True).stdout.strip()
                for _ in range(2)}
        self.assertEqual(len(outs), 1, outs)
        self.assertEqual(len(next(iter(outs))), 64)

    def test_deterministic_replay(self):
        for cfg in ("control", "thoughtful_human"):
            a = harness.fingerprint(run(cfg)[2])
            self.assertEqual(a, harness.fingerprint(self.runs[cfg][2]))
            self.assertNotEqual(a, harness.fingerprint(run(cfg, seed=1)[2]))

    def test_no_accidental_autonomy(self):
        def refuse(*a, **k):
            raise AssertionError("network or process use attempted")
        with mock.patch.object(socket.socket, "connect", refuse), mock.patch.object(socket, "create_connection", refuse), \
                mock.patch.object(subprocess, "Popen", refuse), mock.patch("urllib.request.urlopen", refuse):
            w, ent, rec = run("thoughtful_human", days=2)
        self.assertEqual(type(ent.adapter).__name__, "FakeDiscord")
        self.assertEqual(type(ent.speaker.inner).__name__, "FakeSpeaker")
        bad = re.compile(r"\b(urllib|socket|subprocess|requests|http\.client|OpenAISpeaker|os\.system)\b")
        for root in ("lab", "selfmodel"):
            for f in os.listdir(os.path.join(HERE, root)):
                if f.endswith(".py"):
                    src = open(os.path.join(HERE, root, f)).read()
                    self.assertIsNone(bad.search(src), f"{root}/{f} mentions {bad.search(src) and bad.search(src).group()}")
        self.assertIsNone(bad.search(open(os.path.join(HERE, "run_lab.py")).read()))

    def test_outputs_valid_and_selfmodel_survives_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sm.sqlite")
            w, ent, rec = run("thoughtful_human", days=8, out=d, path=path)
            for f in ("events.jsonl", "decisions.jsonl", "snapshots.jsonl", "prompts.jsonl", "changes.jsonl",
                      "audit.jsonl", "episodes.jsonl", "run.json"):
                self.assertTrue(os.path.getsize(os.path.join(d, f)) > 0, f)
            for line in open(os.path.join(d, "changes.jsonl")):
                valid(self, "change", json.loads(line))
            for line in open(os.path.join(d, "snapshots.jsonl")):
                valid(self, "snapshot", json.loads(line)["identity"])
            self.assertEqual(measure.selfmodel(ent)["interest_hygiene_bad"], [])
            final = ent.sm.snapshot(T0_MS)
            ent.sm.close()
            sm2 = SelfModel.load(path, ent.episodes.get)
            self.assertEqual(sm2.snapshot(T0_MS), final)
            self.assertTrue(sm2.verify_audit())
            self.assertGreaterEqual(len(sm2.reflections()), 8)          # one per day, plus the weekly ones

    def test_sociability_reaches_behaviour(self):
        n = {c: measure.behaviour(self.runs[c][2], self.runs[c][0].windows)["posts"] for c in self.runs}
        self.assertLess(n["x_withdrawn"], n["thoughtful_human"])

    def test_gap_dimensions_without_a_chat_pathway(self):
        """Pins what L1.5 still leaves out of the chat loop (policy.BINDINGS 'wired'): scepticism, assertiveness,
        drive and independence act on beliefs, challenges, the agenda and reflection, none of which the resident's
        chat loop has yet (they are measured by probes, tests/test_behaviour.py). So two entities that differ only in
        them make the same chat decisions; the card differs. When those pathways reach the loop (P4), replace this."""
        from selfmodel import dims
        sp = dict(dims.CONFIGURATIONS["thoughtful_human"][0])
        sp.update(scepticism=0.95, assertiveness=0.9, drive=0.9, independence=0.9)
        dims.CONFIGURATIONS["_gap_probe"] = (sp, dims.CONFIGURATIONS["thoughtful_human"][1], 0.25, "broad")
        try:
            w, ent, rec = run("_gap_probe")
        finally:
            del dims.CONFIGURATIONS["_gap_probe"]
        # what it decided, where and to whom; not timing (a longer card makes the fake speaker's prompt slower)
        strip = lambda r: [(d["kind"], d["outcome"], d["room"], d["target"], d["opp"], d["topic"]) for d in r["decisions"]]  # noqa: E731
        self.assertEqual(strip(rec), strip(self.runs["thoughtful_human"][2]))
        self.assertNotEqual(ent.speaker.prompts[0][0]["content"], self.runs["thoughtful_human"][1].speaker.prompts[0][0]["content"])

    def test_single_critic_stream(self):
        w, ent, rec = run("thoughtful_human", days=14, stream="single_critic")
        rel = ent.sm.get("relationship", "rafe")
        self.assertIsNotNone(rel)
        self.assertTrue(rel["value"]["talk_less"])
        self.assertEqual(ent.sm.dim("sociability", "set_point"), 0.5)
        weak = [c for c in ent.sm.changes if c["key"] == "sociability" and c["op"] == "weaken"
                and c["proposer"]["kind"] == "model" and c["outcome"] in ("applied", "clipped")]
        self.assertEqual(weak, [])


if __name__ == "__main__":
    unittest.main()
