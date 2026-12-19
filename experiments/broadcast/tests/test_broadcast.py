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

    def test_ref_must_name_its_own_source(self):
        with self.assertRaises(E.EventError):
            E.validate(ev(source="chess", ref="workbench:run_1#3"))
        with self.assertRaises(E.EventError):
            E.validate(ev(ref="chess:"))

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

    def test_http_cannot_pose_as_an_adapter(self):
        with self.assertRaises(E.EventError):
            self.h.publish(ev(), external=True)
        e = self.h.publish(ev("results", "result", "9B 92.6 tok/s", "results:run_table@1", "result"), external=True)
        self.assertEqual(e["via"], "http")
        self.assertEqual(self.h.state()["feed"][0]["via"], "http")

    def test_panel_freshness(self):
        self.h.publish(ev(data={"panel": {"kind": "chess", "fen": "x"}, "headline": {"title": "Grit vs Bad"}}, at=999_990.0))
        s = self.h.state()
        self.assertTrue(s["panels"]["chess"]["live"])
        self.assertEqual(s["panels"]["chess"]["source_at"], 999_990.0)
        self.assertTrue(s["headline"]["live"])
        self.c.t += 61                       # source went quiet
        self.h.control(scene="lab", focus="chess")   # a person pins it anyway
        s = self.h.state()
        self.assertFalse(s["panels"]["chess"]["live"])
        self.assertFalse(s["headline"]["live"])
        self.assertGreater(s["panels"]["chess"]["age_s"], 60)
        self.c.t += 7 * 3600
        self.h.tick()
        self.assertNotIn("chess", self.h.state()["panels"])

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
            self.assertFalse(h.state()["feed"][0].get("archive"))
            # a painting already there at start is never live, even with include_existing
            h2 = Hub()
            s2 = DreamForgeSource(h2, d, ops_per_s=1e9, include_existing=True)
            s2.poll()
            time.sleep(0.01)
            s2.poll()
            self.assertTrue(all(f.get("archive") for f in h2.state()["feed"]))
            self.assertNotEqual(h2.state()["mode"], "live")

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


class ServerSecurity(unittest.TestCase):
    """Local-only server: loopback bind, loopback Host header, token on POST."""

    @classmethod
    def setUpClass(cls):
        import server
        cls.server = server
        cls.tmp = tempfile.TemporaryDirectory()
        cls.token = server.load_token(os.path.join(cls.tmp.name, "tok"))
        cls.hub = Hub()
        from http.server import ThreadingHTTPServer
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(cls.hub, [], cls.token))
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.port = cls.srv.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers or {})
        r = c.getresponse()
        out = r.status, r.read()
        c.close()
        return out

    def test_token_file_private(self):
        self.assertEqual(os.stat(os.path.join(self.tmp.name, "tok")).st_mode & 0o777, 0o600)

    def test_post_needs_token(self):
        self.assertEqual(self.req("POST", "/api/control", {"scene": "lab"})[0], 401)
        self.assertEqual(self.req("POST", "/api/control", {"scene": "lab"}, {"X-Broadcast-Token": "nope"})[0], 401)
        self.assertEqual(self.req("POST", "/api/control", {"scene": "auto"}, {"X-Broadcast-Token": self.token})[0], 200)

    def test_http_events_limited_to_external_sources(self):
        h = {"X-Broadcast-Token": self.token}
        self.assertEqual(self.req("POST", "/api/events", ev(), h)[0], 400)
        ok = ev("results", "result", "done", "results:x@1", "result")
        self.assertEqual(self.req("POST", "/api/events", ok, h)[0], 200)

    def test_foreign_host_refused(self):
        self.assertEqual(self.req("GET", "/api/state", headers={"Host": "evil.example:8095"})[0], 403)
        self.assertEqual(self.req("GET", "/api/state", headers={"Host": "localhost:8095"})[0], 200)
        self.assertEqual(self.req("GET", "/api/state", headers={"Host": "[::1]:8095"})[0], 200)

    def test_refuses_public_bind(self):
        with self.assertRaises(SystemExit):
            self.server.main(["--host", "0.0.0.0", "--token-file", os.path.join(self.tmp.name, "tok")])

    def test_hls_serves_only_stream_files(self):
        from http.server import ThreadingHTTPServer
        d = os.path.join(self.tmp.name, "hls")
        os.makedirs(d)
        for f, body in (("stream.m3u8", "#EXTM3U\n"), ("seg00001.ts", "x"), ("notes.txt", "secret")):
            open(os.path.join(d, f), "w").write(body)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), self.server.make_handler(self.hub, [], self.token, hls_dir=d))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port, self.port = self.port, srv.server_address[1]
        try:
            self.assertEqual(self.req("GET", "/hls/stream.m3u8"), (200, b"#EXTM3U\n"))
            self.assertEqual(self.req("GET", "/hls/seg00001.ts")[0], 200)
            for bad in ("/hls/notes.txt", "/hls/../hls/notes.txt", "/hls/seg1.ts", "/hls/%2e%2e/tok"):
                self.assertEqual(self.req("GET", bad)[0], 404, bad)
            self.assertEqual(self.req("GET", "/watch")[0], 200)
        finally:
            srv.shutdown()
            self.port = port
        self.assertEqual(self.req("GET", "/hls/stream.m3u8")[0], 404)      # no --hls-dir: nothing served


class Commentary(unittest.TestCase):
    """The commentary line must stay inside the events it was given."""

    def run_line(self, reply, items):
        import sources.commentary as C
        hub = Hub()
        for i, (text, extra) in enumerate(items, 1):
            e = ev(text=text, ref=f"chess:g1#{i}", at=time.time(), **extra)
            hub.publish(e)
        src = C.CommentarySource(hub, "http://unused", every_s=0)
        orig = C.get_json
        C.get_json = lambda *a, **k: {"choices": [{"message": {"content": reply}}]}
        try:
            src.poll()
        finally:
            C.get_json = orig
        return list(hub.state()["commentary"]), src

    def test_grounded_line_goes_on_air(self):
        out, src = self.run_line("<think>hmm</think>Grit keeps pushing the rook. Second sentence.",
                                 [("Grit 12. Rg7+ (grit_coup)", {})])
        self.assertEqual(out[-1]["text"], "Grit keeps pushing the rook.")
        self.assertTrue(out[-1]["ref"].startswith("commentary:"))
        self.assertEqual(src.written, 1)

    def test_invented_number_or_outcome_dropped(self):
        for reply in ("Grit is 300 points ahead.", "Grit delivers checkmate!", "Rebellion wins this one."):
            out, src = self.run_line(reply, [("Grit 12. Rg7+ (grit_coup)", {})])
            self.assertEqual(out, [], reply)
            self.assertEqual(src.dropped, 1)

    def test_archive_is_not_called_live(self):
        out, _ = self.run_line("Right now the painting is coming together.",
                               [("Painting phase 3 of 6", {"archive": True})])
        self.assertEqual(out, [])

    def test_commentary_is_not_activity(self):
        hub = Hub()
        hub.publish(E.make("commentary", "line", "A thought.", "commentary:m#1-2", "info", at=time.time()))
        self.assertEqual(hub.state()["scene"], "standby")


class Director(unittest.TestCase):
    """The director only asks real sources to show what they have, and steps aside for live work."""

    class Fake:
        def __init__(self, name, ok=True):
            self.name, self.ok, self.error, self.cards, self.busy, self.calls = name, ok, None, [1], False, 0
            self.allowed, self.in_game = threading.Event(), False

        def present(self, *a):
            self.calls += 1
            return self.ok
        play_archive = present_archive = present

    def make(self, programme, **kw):
        from director import Director as D
        hub = Hub()
        srcs = [self.Fake("chess"), self.Fake("results"), self.Fake("dreamforge"), self.Fake("git")]
        return hub, {s.name: s for s in srcs}, D(hub, srcs, programme, intermission_s=0, **kw)

    def test_rotation_pins_scene_and_marks_how(self):
        hub, s, d = self.make([{"kind": "results", "minutes": 1}, {"kind": "chess", "minutes": 1}])
        d.start_segment()
        st = hub.state()
        self.assertEqual((st["scene"], st["focus"]), ("lab", "results"))
        self.assertEqual(st["segment"]["how"], "archive")
        self.assertEqual(s["results"].calls, 1)
        self.assertFalse(s["chess"].allowed.is_set())
        d.end_segment()
        self.assertEqual(hub.state()["scene"], "standby")
        d.start_segment()
        self.assertTrue(s["chess"].allowed.is_set())
        self.assertEqual(hub.state()["segment"]["how"], "live")

    def test_skips_unavailable_and_failed_segments(self):
        hub, s, d = self.make([{"kind": "chess", "minutes": 1}, {"kind": "replay", "minutes": 1},
                               {"kind": "engineering", "minutes": 1}])
        s["chess"].error = "down"
        d.start_segment()
        self.assertEqual(d.seg["kind"], "engineering")
        s["git"].ok = False
        d.seg = None
        d.start_segment()
        self.assertIsNone(d.seg)                       # nothing to show: no pretend segment

    def test_chess_finishes_game_before_ending(self):
        hub, s, d = self.make([{"kind": "chess", "minutes": 1}], chess_overrun_s=60)
        d.start_segment()
        now = d.seg["ends"] + 1
        s["chess"].in_game = True
        self.assertFalse(d.segment_done(now))
        self.assertFalse(s["chess"].allowed.is_set())  # no new game after the slot
        s["chess"].in_game = False
        self.assertTrue(d.segment_done(now))

    def test_schedule_is_labelled_planned_items(self):
        hub, s, d = self.make([{"kind": "results", "minutes": 1}, {"kind": "dreamforge", "minutes": 1}])
        d.start_segment()
        sched = d.schedule(time.time())
        self.assertEqual([x["note"] for x in sched][:2], ["archive", "archive"])
        self.assertTrue(all(":" in x["when"] for x in sched))


class Results(unittest.TestCase):
    """Result cards must quote their file at the catalogue's rev, and carry only quoted numbers."""

    def setUp(self):
        import subprocess
        self.tmp = tempfile.TemporaryDirectory()
        r = self.tmp.name
        open(os.path.join(r, "R.md"), "w").write("| engine | 92.6 | 3.37x |\n| llama | 27.5 | 1.00x |\n")
        for c in (["init", "-q"], ["add", "R.md"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "r"]):
            subprocess.run(["git", "-C", r, *c], check=True)
        self.rev = subprocess.run(["git", "-C", r, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    def tearDown(self):
        self.tmp.cleanup()

    def cat(self, **card):
        c = {"title": "9B", "value": "92.6", "unit": "tok/s", "compare": "27.5 tok/s", "file": "R.md",
             "quote": ["| engine | 92.6 | 3.37x |", "| llama | 27.5 | 1.00x |"], "date": "2026-12-06",
             "detail": "engine run", "outcome": "win"}
        c.update(card)
        path = os.path.join(self.tmp.name, "cat.json")
        json.dump({"rev": self.rev, "cards": [c]}, open(path, "w"))
        return path

    def test_good_card_shown_as_archive(self):
        from sources.results import ResultsSource
        hub = Hub()
        src = ResultsSource(hub, self.cat(), self.tmp.name, card_s=0)
        self.assertEqual(len(src.cards), 1)
        self.assertTrue(src.present())
        src.poll()
        st = hub.state()
        self.assertEqual(st["panels"]["results"]["card"]["value"], "92.6")
        self.assertTrue(st["feed"][0]["archive"])
        self.assertTrue(st["feed"][0]["ref"].startswith("results:R.md@"))

    def test_bad_cards_dropped(self):
        from sources.results import ResultsSource
        for card in ({"value": "95.0"}, {"quote": ["| engine | 99 |"]}, {"file": "missing.md"},
                     {"compare": "llama 27.5 (4.00x)", "derived": {"4.00": "92.6/27.5"}}):
            src = ResultsSource(Hub(), self.cat(**card), self.tmp.name)
            self.assertEqual(src.cards, [], card)
            self.assertFalse(src.present())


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
