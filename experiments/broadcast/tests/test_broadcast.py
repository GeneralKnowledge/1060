"""Unit tests for the broadcast hub, events and sources (stdlib only; the Workbench test needs its branch).

  python3 -m unittest discover -s tests -v          (from experiments/broadcast)
  WORKBENCH_DIR=../workbench python3 -m unittest ... also runs the Workbench adapter against a real journal
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import events as E  # noqa: E402
from hub import Hub  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def ev(source="chess", kind="move", text="Grit 1. e4", ref="chess:g1#1", level="progress", data=None, at=None, **kw):
    e = E.make(source, kind, text, ref, level, data, at=at or 1_000_000.0)
    e.update(kw)
    return e


class Events(unittest.TestCase):
    def test_ref_required(self):
        for bad in ("", "nocolon", None):
            with self.assertRaises(E.EventError):
                E.validate(ev(ref=bad))

    def test_unknown_source_or_kind(self):
        with self.assertRaises(E.EventError):
            E.validate(ev(source="twitch"))
        with self.assertRaises(E.EventError):
            E.validate(ev(kind="invented_progress"))

    def test_redaction(self):
        t = E.validate(ev(text="push with ghp_abcdefghijklmnopqrstuvwxyz0123 to me@example.com from /home/red/x 192.168.1.169 "
                               "stream_key=live_123456_abc"))["text"]
        for secret in ("ghp_", "example.com", "/home/red", "192.168", "live_123456"):
            self.assertNotIn(secret, t)

    def test_data_keeps_fen_and_sha(self):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        d = E.validate(ev(data={"panel": {"fen": fen, "sha": "a" * 40, "mail": "x@y.org"}}))["data"]["panel"]
        self.assertEqual(d["fen"], fen)
        self.assertEqual(d["sha"], "a" * 40)
        self.assertEqual(d["mail"], "[email]")

    def test_text_clipped(self):
        self.assertLessEqual(len(E.validate(ev(text="x" * 500))["text"]), E.MAX_TEXT)


class HubRules(unittest.TestCase):
    def setUp(self):
        self.c = Clock()
        self.h = Hub(idle_s=60, hold_s=20, clock=self.c)

    def test_starts_in_standby(self):
        self.assertEqual(self.h.state()["scene"], "standby")

    def test_telemetry_is_not_activity(self):
        self.h.publish(ev("system", "telemetry", "t", "system:loadavg", "info",
                          {"metrics": {"load": {"label": "CPU LOAD", "value": 0.3}}}))
        s = self.h.state()
        self.assertEqual(s["scene"], "standby")
        self.assertFalse(s["on_air"])
        self.assertIn("system.load", s["metrics"])
        self.assertEqual(s["feed"], [])

    def test_activity_goes_on_air_then_idles_to_standby(self):
        self.h.publish(ev())
        self.assertEqual(self.h.state()["scene"], "lab")
        self.assertEqual(self.h.state()["focus"], "chess")
        self.c.t += 61
        self.h.tick()
        s = self.h.state()
        self.assertEqual(s["scene"], "standby")
        self.assertFalse(s["on_air"])
        self.assertEqual(len(s["feed"]), 1)          # history stays for the standby's "last on air"

    def test_stale_metric_dropped(self):
        self.h.publish(ev(data={"metrics": {"eval": {"label": "EVAL", "value": "+0.3", "max_age": 30}}}))
        self.assertIn("chess.eval", self.h.state()["metrics"])
        self.c.t += 31
        self.h.tick()
        self.assertNotIn("chess.eval", self.h.state()["metrics"])

    def test_metric_keeps_ref(self):
        self.h.publish(ev(ref="workbench:run_1#42", source="workbench", kind="model",
                          data={"metrics": {"tok_s": {"label": "TOKENS / SEC", "value": 58.4}}}))
        self.assertEqual(self.h.state()["metrics"]["workbench.tok_s"]["ref"], "workbench:run_1#42")

    def test_focus_holds_then_follows(self):
        self.h.publish(ev())
        self.c.t += 5
        self.h.publish(ev("dreamforge", "phase", "Phase 2", "dreamforge:x/ops.json#op9"))
        self.assertEqual(self.h.state()["focus"], "chess")          # within hold time
        self.c.t += 20
        self.h.publish(ev("dreamforge", "phase", "Phase 3", "dreamforge:x/ops.json#op99"))
        self.assertEqual(self.h.state()["focus"], "dreamforge")

    def test_focus_leaves_a_source_that_went_quiet(self):
        self.h.publish(ev())
        self.c.t += 61
        self.h.publish(ev("git", "commit", "Commit abc", "git:abc", "milestone"))
        self.assertEqual(self.h.state()["focus"], "engineering")

    def test_operator_pins(self):
        self.h.control(scene="lab", focus="ai")
        s = self.h.state()
        self.assertEqual((s["scene"], s["focus"]), ("lab", "ai"))
        self.assertFalse(s["on_air"])                                 # a pin is not activity
        self.h.control(scene="auto", focus="auto")
        self.assertEqual(self.h.state()["scene"], "standby")
        with self.assertRaises(ValueError):
            self.h.control(scene="twitch")

    def test_replay_mode(self):
        self.h.publish(ev(replay=True))
        self.assertEqual(self.h.state()["mode"], "replay")
        self.h.publish(ev(ref="chess:g1#2"))
        self.assertEqual(self.h.state()["mode"], "live")

    def test_quiet_events_skip_feed_but_count(self):
        self.h.publish(ev(data={"quiet": True}))
        s = self.h.state()
        self.assertEqual(s["feed"], [])
        self.assertTrue(s["on_air"])

    def test_ticker_gets_results_only(self):
        self.h.publish(ev())
        self.h.publish(ev(kind="game_over", level="result", text="Grit wins", ref="chess:g1#40"))
        self.assertEqual([t["text"] for t in self.h.state()["ticker"]], ["Grit wins"])

    def test_record_and_rejects(self):
        with tempfile.TemporaryDirectory() as d:
            h = Hub(record_path=os.path.join(d, "r.jsonl"), clock=self.c)
            h.publish(ev())
            self.assertIsNone(h.try_publish(ev(ref="")))
            self.assertEqual(h.rejected, 1)
            rows = [json.loads(x) for x in open(os.path.join(d, "r.jsonl"))]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["ref"], "chess:g1#1")


class Sources(unittest.TestCase):
    def test_dreamforge_serves_only_ops_json(self):
        from sources.dreamforge import DreamForgeSource
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "p"))
            open(os.path.join(d, "p", "ops.json"), "w").write('{"ops": []}')
            open(os.path.join(d, "p", "secret.txt"), "w").write("x")
            s = DreamForgeSource(Hub(), d)
            self.assertTrue(s.media_path("p/ops.json"))
            self.assertIsNone(s.media_path("p/secret.txt"))
            self.assertIsNone(s.media_path("../../etc/passwd"))

    def test_dreamforge_plays_new_painting(self):
        from sources.dreamforge import DreamForgeSource
        with tempfile.TemporaryDirectory() as d:
            h = Hub()
            s = DreamForgeSource(h, d, ops_per_s=1e9)
            os.makedirs(os.path.join(d, "boat"))
            ops = [{"kind": "ground", "phase": 0, "hex": "#ffffff"}] + \
                  [{"kind": "stroke", "phase": 1, "hex": "#000000", "colour": 1, "pts": [[0, 0], [5, 5]], "w": 2}] * 3
            json.dump({"width": 10, "height": 10, "phases": ["a", "b"], "settings": {"colours": 5}, "ops": ops},
                      open(os.path.join(d, "boat", "ops.json"), "w"))
            s.poll()
            time.sleep(0.01)
            s.poll()
            kinds = [f["kind"] for f in reversed(h.state()["feed"])]
            self.assertEqual(kinds, ["painting_started", "phase", "phase", "painting_done"])
            self.assertEqual(h.state()["panels"]["dreamforge"]["n_ops"], 4)

    def test_git_source_reads_commits(self):
        from sources.git_activity import log
        rows = log(os.path.dirname(os.path.dirname(HERE)), n=2, rev="HEAD")
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(rows[0]["sha"]), 40)

    def test_chess_eval_white_view(self):
        try:
            import chess  # noqa: F401
        except ImportError:
            self.skipTest("python-chess not installed")
        from sources.chess_match import fmt_eval, white_pov
        self.assertEqual(white_pov({"unit": "cp", "value": 30}, False), {"unit": "cp", "value": -30})
        self.assertEqual(fmt_eval({"unit": "cp", "value": -30}), "-0.30")
        self.assertEqual(fmt_eval({"unit": "mate", "value": 2}), "M2")


@unittest.skipUnless(os.environ.get("WORKBENCH_DIR"), "set WORKBENCH_DIR to experiments/workbench of the Workbench branch")
class WorkbenchAdapter(unittest.TestCase):
    """Runs the adapter against a real Workbench journal and its real API (a scripted run fills the journal)."""

    def test_follows_journal(self):
        wbdir = os.path.abspath(os.environ["WORKBENCH_DIR"])
        sys.path.insert(0, wbdir)
        import api
        import sim
        from journal import Workbench
        from sources.workbench import WorkbenchSource
        with tempfile.TemporaryDirectory() as d:
            wb = Workbench(d)
            srv = api.make_server(wb, port=0)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            h = Hub(idle_s=1e9)
            src = WorkbenchSource(h, url)
            src.started = 0                     # treat every run as new
            from solver import Solver
            sim.Solver = Solver
            Solver(wb, sim.ScriptedBrain(sim.IMG, 0), agents=2).solve(sim.GOAL, acceptance=sim.acc("test run"))
            src.poll()
            s = h.state()
            refs = [f["ref"] for f in s["feed"]]
            self.assertTrue(all(r.startswith("workbench:") and "#" in r for r in refs))
            self.assertIn("ai", s["panels"])
            self.assertTrue(s["panels"]["ai"]["tasks"])
            self.assertEqual(s["headline"]["progress"]["total"], len(wb.tasks(s["panels"]["ai"]["run"])))
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
